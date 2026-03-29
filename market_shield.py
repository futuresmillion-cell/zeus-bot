"""
Módulo de Proteção de Mercado (Market Shield)
Monitora condições extremas e pode cancelar operações independentemente da IA
"""
import threading
import time
import numpy as np
from datetime import datetime, timedelta
from collections import deque
import logging

logger = logging.getLogger(__name__)

class MarketShield:
    """
    Camada de segurança independente que monitora o mercado em tempo real
    e pode intervir em situações de risco extremo.
    """
    def __init__(self, config):
        self.config = config
        self.is_running = False
        self.monitoring_thread = None

        # Limiares de risco
        self.max_volatility_1m = 2.0      # 2% em 1 minuto
        self.max_volatility_5m = 3.0      # 3% em 5 minutos
        self.max_spread_pct = 0.5         # 0.5% de spread
        self.max_price_jump = 1.5         # 1.5% em poucos segundos

        # Estado atual do mercado
        self.market_status = {}  # symbol -> {volatility, spread, alert_level}
        self.risk_level = 0      # 0=normal, 1=alerta, 2=perigo, 3=extremo

        # Histórico para detecção de flash crash
        self.price_history = {symbol: deque(maxlen=60) for symbol in config.SYMBOLS}

        # Callbacks para ações de emergência
        self.emergency_callbacks = []

    def start_monitoring(self):
        """Inicia thread de monitoramento"""
        self.is_running = True
        self.monitoring_thread = threading.Thread(target=self._monitor_loop)
        self.monitoring_thread.daemon = True
        self.monitoring_thread.start()
        logger.info("🛡️ Market Shield ativado - monitorando condições de risco")

    def _monitor_loop(self):
        """Loop principal de monitoramento"""
        while self.is_running:
            try:
                self._check_market_conditions()
                time.sleep(0.5)  # Verifica a cada 500ms
            except Exception as e:
                logger.error(f"⚠️ Erro no Market Shield: {e}")
                time.sleep(5)

    def update_price(self, symbol, price, timestamp):
        """Atualiza preço para detecção de movimentos bruscos"""
        if symbol in self.price_history:
            self.price_history[symbol].append({
                'price': price,
                'timestamp': timestamp
            })

    def update_order_book(self, symbol, bid, ask):
        """Atualiza dados de order book para cálculo de spread"""
        if bid > 0 and ask > 0:
            spread_pct = (ask - bid) / bid * 100
            if symbol not in self.market_status:
                self.market_status[symbol] = {}
            self.market_status[symbol]['spread'] = spread_pct
            self.market_status[symbol]['bid'] = bid
            self.market_status[symbol]['ask'] = ask

    def _check_market_conditions(self):
        """Verifica condições de mercado e atualiza nível de risco"""
        max_risk = 0

        for symbol, history in self.price_history.items():
            if len(history) < 10:
                continue

            # Calcular volatilidade recente
            prices = [h['price'] for h in list(history)[-10:]]
            returns = np.diff(prices) / prices[:-1]
            volatility = np.std(returns) * 100  # em percentual

            # Detectar movimento brusco
            if len(prices) >= 2:
                last_move = abs(prices[-1] - prices[-2]) / prices[-2] * 100
                if last_move > self.max_price_jump:
                    logger.warning(f"⚠️ Movimento brusco detectado em {symbol}: {last_move:.2f}%")
                    self._trigger_emergency(f"flash_crash", symbol, last_move)
                    max_risk = max(max_risk, 3)  # nível extremo

            # Verificar volatilidade
            if volatility > self.max_volatility_1m:
                logger.warning(f"⚠️ Volatilidade alta em {symbol}: {volatility:.2f}%")
                max_risk = max(max_risk, 2)
            elif volatility > self.max_volatility_1m * 0.7:
                max_risk = max(max_risk, 1)

            # Verificar spread
            if symbol in self.market_status:
                spread = self.market_status[symbol].get('spread', 0)
                if spread > self.max_spread_pct:
                    logger.warning(f"⚠️ Spread alto em {symbol}: {spread:.2f}%")
                    max_risk = max(max_risk, 2)

        self.risk_level = max_risk

    def _trigger_emergency(self, event_type, symbol, value):
        """Dispara ações de emergência quando detecta risco extremo"""
        logger.error(f"🚨 EMERGÊNCIA: {event_type} em {symbol} - {value:.2f}%")

        # Executar callbacks registrados
        for callback in self.emergency_callbacks:
            try:
                callback(event_type, symbol, value)
            except Exception as e:
                logger.error(f"⚠️ Erro em callback de emergência: {e}")

    def register_emergency_callback(self, callback):
        """Registra função para ser chamada em caso de emergência"""
        self.emergency_callbacks.append(callback)

    def can_trade(self, symbol=None):
        """
        Verifica se é seguro operar no momento
        Retorna: (bool, motivo)
        """
        if self.risk_level >= 3:
            return False, "Risco extremo de mercado - operações bloqueadas"

        if self.risk_level >= 2:
            return False, "Risco alto - aguardando estabilização"

        if symbol and symbol in self.market_status:
            spread = self.market_status[symbol].get('spread', 0)
            if spread > self.max_spread_pct * 1.5:
                return False, f"Spread muito alto para {symbol}: {spread:.2f}%"

        return True, "Condições normais"

    def get_risk_level_description(self):
        """Retorna descrição do nível de risco atual"""
        levels = {
            0: "🟢 Normal",
            1: "🟡 Atenção",
            2: "🟠 Risco alto",
            3: "🔴 PERIGO EXTREMO"
        }
        return levels.get(self.risk_level, "⚪ Desconhecido")

    def stop(self):
        """Para o monitoramento"""
        self.is_running = False
        if self.monitoring_thread:
            self.monitoring_thread.join(timeout=2)
        logger.info("🛡️ Market Shield desativado")