# gate_ai_agent.py
import ccxt
import numpy as np
import logging
from agent_base import Agent
from datetime import datetime
from collections import deque

logger = logging.getLogger(__name__)

class GateAIAgent(Agent):
    """
    Agente expandido que consulta a exchange Gate.io para obter dados macro e de microestrutura:
    - Order book imbalance, icebergs, spoofing
    - CVD (Cumulative Volume Delta) a partir de trades
    - Funding rate e open interest
    - Score de risco baseado em volatilidade e spread
    """
    def __init__(self, name="GateAI", weight=1.2, api_key=None, secret=None, testnet=True):
        super().__init__(name, weight)
        exchange_id = 'gateio'
        exchange_class = getattr(ccxt, exchange_id)
        self.exchange = exchange_class({
            'apiKey': api_key,
            'secret': secret,
            'enableRateLimit': True,
        })
        if testnet:
            self.exchange.set_sandbox_mode(True)

        # Cache para funding rate e open interest
        self.last_funding = {}
        self.last_oi = {}

        # Buffer para trades (para calcular CVD)
        self.trade_buffer = deque(maxlen=1000)

    def analyze(self, symbol, df, ob_data, **kwargs):
        """
        Retorna (pred, conf, analysis) baseado em múltiplas análises.
        """
        try:
            # Coletar dados
            order_book = self._fetch_order_book(symbol)
            trades = self._fetch_trades(symbol)
            ticker = self._fetch_ticker(symbol)
            funding_rate = self._get_funding_rate(symbol)
            oi_change = self._get_open_interest_change(symbol)

            # Análises
            book_score, book_analysis = self._analyze_order_book(order_book)
            trade_score, trade_analysis = self._analyze_trades(trades)
            funding_score = self._analyze_funding(funding_rate)
            oi_score = np.clip(oi_change * 2, -1, 1)  # escala
            risk_score = self._analyze_risk(ticker)

            # Combinar scores (pesos podem ser ajustados)
            total_score = (
                book_score * 0.3 +
                trade_score * 0.3 +
                funding_score * 0.2 +
                oi_score * 0.1 +
                risk_score * 0.1
            )
            total_score = np.clip(total_score, -1, 1)

            # Confiança baseada na disponibilidade dos dados
            confidence = 0.5
            if order_book:
                confidence += 0.1
            if trades:
                confidence += 0.1
            if funding_rate is not None:
                confidence += 0.1
            confidence = min(confidence, 0.9)

            # Decisão final
            if total_score > 0.2:
                pred = 'CALL'
                conf = confidence
                analysis = f"Gate: CALL (book:{book_score:.2f}, trades:{trade_score:.2f}, funding:{funding_score:.2f})"
            elif total_score < -0.2:
                pred = 'PUT'
                conf = confidence
                analysis = f"Gate: PUT (book:{book_score:.2f}, trades:{trade_score:.2f}, funding:{funding_score:.2f})"
            else:
                pred = 'HOLD'
                conf = 0.0
                analysis = "Gate: neutro"

            return pred, conf, analysis

        except Exception as e:
            logger.error(f"Erro no GateAIAgent: {e}")
            return 'HOLD', 0.0, "Erro GateAI"

    # ========== MÉTODOS DE COLETA ==========

    def _fetch_order_book(self, symbol, limit=20):
        """Retorna o livro de ordens (bids e asks)."""
        try:
            return self.exchange.fetch_order_book(symbol, limit)
        except Exception as e:
            logger.debug(f"Erro ao buscar order book: {e}")
            return None

    def _fetch_trades(self, symbol, limit=100):
        """Retorna trades recentes."""
        try:
            return self.exchange.fetch_trades(symbol, limit=limit)
        except Exception as e:
            logger.debug(f"Erro ao buscar trades: {e}")
            return None

    def _fetch_ticker(self, symbol):
        """Retorna ticker 24h."""
        try:
            return self.exchange.fetch_ticker(symbol)
        except Exception as e:
            logger.debug(f"Erro ao buscar ticker: {e}")
            return None

    def _get_funding_rate(self, symbol):
        """Obtém a taxa de funding atual (se o símbolo for futuro)."""
        try:
            markets = self.exchange.load_markets()
            if symbol not in markets:
                return None
            market = markets[symbol]
            if not market['swap']:
                return None
            funding = self.exchange.fetch_funding_rate(symbol)
            return funding['fundingRate'] * 100  # em percentual
        except Exception:
            return None

    def _get_open_interest_change(self, symbol):
        """Calcula a variação percentual do open interest nas últimas 4 horas."""
        try:
            now = datetime.now().timestamp() * 1000
            since = now - 4 * 60 * 60 * 1000
            oi_history = self.exchange.fetch_open_interest_history(symbol, since=since)
            if len(oi_history) < 2:
                return 0.0
            first = oi_history[0]['openInterestAmount']
            last = oi_history[-1]['openInterestAmount']
            if first == 0:
                return 0.0
            return (last - first) / first
        except Exception:
            return 0.0

    # ========== MÉTODOS DE ANÁLISE ==========

    def _analyze_order_book(self, order_book):
        """
        Analisa o livro de ordens:
        - Imbalance (bids vs asks)
        - Icebergs (detecção simples)
        - Spoofing (grandes ordens em níveis distantes)
        Retorna score (-1 a 1) e string de análise.
        """
        if not order_book:
            return 0.0, ""

        bids = order_book['bids']
        asks = order_book['asks']
        if len(bids) == 0 or len(asks) == 0:
            return 0.0, ""

        # Volume total nos primeiros 5 níveis
        bid_vol = sum([b[1] for b in bids[:5]])
        ask_vol = sum([a[1] for a in asks[:5]])
        total_vol = bid_vol + ask_vol
        if total_vol == 0:
            return 0.0, ""

        imbalance = (bid_vol - ask_vol) / total_vol
        score = imbalance * 2  # escala para -2 a 2, depois limitamos

        # Detectar icebergs (ordens grandes no mesmo preço)
        bid_prices = [b[0] for b in bids[:5]]
        ask_prices = [a[0] for a in asks[:5]]
        iceberg_bids = len(bid_prices) - len(set(bid_prices))
        iceberg_asks = len(ask_prices) - len(set(ask_prices))
        iceberg_score = (iceberg_bids - iceberg_asks) * 0.2
        score += iceberg_score

        # Detectar spoofing (ordens muito grandes em níveis distantes)
        # Exemplo: ordem de venda gigante a 10% acima do preço
        mid_price = (bids[0][0] + asks[0][0]) / 2
        for ask in asks[5:10]:  # olhar níveis mais fundo
            if ask[0] > mid_price * 1.05 and ask[1] > bid_vol * 2:
                score -= 0.5  # spoofing de venda
        for bid in bids[5:10]:
            if bid[0] < mid_price * 0.95 and bid[1] > ask_vol * 2:
                score += 0.5  # spoofing de compra

        score = np.clip(score, -1, 1)
        analysis = f"Book imbalance: {imbalance:.2f}"
        return score, analysis

    def _analyze_trades(self, trades):
        """
        Analisa trades recentes:
        - CVD (soma de volume comprador - vendedor)
        - Trades agressivos (takers)
        Retorna score (-1 a 1) e análise.
        """
        if not trades or len(trades) < 10:
            return 0.0, ""

        cvd = 0
        aggressive_buy = 0
        aggressive_sell = 0
        for t in trades[-100:]:  # últimos 100 trades
            volume = t['amount']
            price = t['price']
            side = t['side']  # 'buy' ou 'sell'
            if side == 'buy':
                cvd += volume
                # Trade agressivo: compra no ask (taker comprador)
                if 'taker' in t.get('info', {}):  # depende do exchange
                    aggressive_buy += volume
            else:
                cvd -= volume
                if 'taker' in t.get('info', {}):
                    aggressive_sell += volume

        total_vol = sum([t['amount'] for t in trades[-100:]])
        if total_vol == 0:
            return 0.0, ""

        cvd_norm = cvd / total_vol  # entre -1 e 1
        score = cvd_norm

        # Peso extra para trades agressivos
        if aggressive_buy + aggressive_sell > 0:
            aggressive_ratio = (aggressive_buy - aggressive_sell) / (aggressive_buy + aggressive_sell)
            score = score * 0.7 + aggressive_ratio * 0.3

        score = np.clip(score, -1, 1)
        analysis = f"CVD: {cvd_norm:.2f}"
        return score, analysis

    def _analyze_funding(self, funding_rate):
        """Analisa funding rate (0 se None)."""
        if funding_rate is None:
            return 0.0
        # Funding positivo -> mercado comprado (pode cair)
        # Funding negativo -> mercado vendido (pode subir)
        # Quanto maior o valor absoluto, mais extremo
        score = -np.tanh(funding_rate * 10)  # inverte sinal
        return np.clip(score, -1, 1)

    def _analyze_risk(self, ticker):
        """
        Analisa risco baseado em spread e volatilidade.
        Retorna score negativo para alto risco.
        """
        if not ticker:
            return 0.0
        spread = ticker.get('spread', 0)
        if spread > 0:
            spread_pct = spread / ticker['last'] * 100
            if spread_pct > 0.5:
                return -0.5
        # Volatilidade (usar high-low do dia)
        high = ticker.get('high', 0)
        low = ticker.get('low', 0)
        if high > 0 and low > 0:
            daily_range = (high - low) / low * 100
            if daily_range > 5:
                return -0.3
        return 0.0