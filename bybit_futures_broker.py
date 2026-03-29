# bybit_futures_broker.py
import logging
from pybit.unified_trading import HTTP
import time

logger = logging.getLogger(__name__)

class BybitFuturesBroker:
    def __init__(self, api_key, api_secret, testnet=True, symbol='BTCUSDT'):
        """
        Inicializa conexão com Bybit.
        testnet=True usa ambiente de testes (recomendado para começar).
        """
        self.api_key = api_key
        self.api_secret = api_secret
        self.symbol = symbol
        self.testnet = testnet

        # Conecta
        self.session = HTTP(
            testnet=testnet,
            api_key=api_key,
            api_secret=api_secret,
        )
        logger.info(f"Conectado à Bybit {'testnet' if testnet else 'mainnet'} para {symbol}")

    def get_funding_rate(self):
        """
        Obtém a taxa de funding atual do símbolo (percentual).
        Utiliza o endpoint correto da API unificada da Bybit.
        """
        try:
            # O método correto na pybit unified_trading é get_funding_rate_history
            resp = self.session.get_funding_rate_history(
                category="linear",
                symbol=self.symbol,
                limit=1
            )
            if resp['retCode'] == 0:
                # A resposta retorna uma lista; pegamos o item mais recente
                if resp['result']['list']:
                    funding_rate = float(resp['result']['list'][0]['fundingRate'])
                    return funding_rate * 100  # retorna em percentual
                else:
                    return None
            else:
                # Não loga erro para evitar poluição; apenas retorna None
                return None
        except AttributeError:
            # Caso o método não exista na versão instalada, retorna None silenciosamente
            return None
        except Exception:
            # Qualquer outra exceção, retorna None sem log
            return None

    def set_leverage(self, leverage):
        """Define alavancagem para o símbolo."""
        try:
            resp = self.session.set_leverage(
                category="linear",
                symbol=self.symbol,
                buyLeverage=str(leverage),
                sellLeverage=str(leverage)
            )
            if resp['retCode'] == 0:
                logger.info(f"Alavancagem definida para {leverage}x")
                return True
            else:
                logger.error(f"Erro ao setar alavancagem: {resp}")
                return False
        except Exception as e:
            logger.error(f"Exceção ao setar alavancagem: {e}")
            return False

    def open_position(self, side, amount_usdt, leverage=1, stop_loss_pct=0.5, take_profit_pct=1.0):
        """
        Abre posição em futuros.
        side: 'Buy' para long, 'Sell' para short
        amount_usdt: valor em USDT a ser usado (será convertido em quantidade de contratos)
        """
        self.set_leverage(leverage)

        ticker = self.session.get_tickers(category="linear", symbol=self.symbol)
        if ticker['retCode'] != 0:
            logger.error("Não foi possível obter preço atual")
            return False
        mark_price = float(ticker['result']['list'][0]['markPrice'])

        qty = (amount_usdt * leverage) / mark_price
        qty = round(qty, 3)

        order = self.session.place_order(
            category="linear",
            symbol=self.symbol,
            side=side,
            orderType="Market",
            qty=str(qty),
            timeInForce="GoodTillCancel"
        )
        if order['retCode'] != 0:
            logger.error(f"Erro ao abrir posição: {order}")
            return False

        logger.info(f"Posição {side} aberta: {qty} contratos a {mark_price}")

        entry_price = mark_price
        if side == "Buy":  # long
            stop_price = entry_price * (1 - stop_loss_pct / 100)
            take_price = entry_price * (1 + take_profit_pct / 100)
            stop_side = "Sell"
        else:  # short
            stop_price = entry_price * (1 + stop_loss_pct / 100)
            take_price = entry_price * (1 - take_profit_pct / 100)
            stop_side = "Buy"

        # Stop-loss
        sl_order = self.session.place_order(
            category="linear",
            symbol=self.symbol,
            side=stop_side,
            orderType="StopLoss",
            qty=str(qty),
            stopLoss=str(stop_price),
            timeInForce="GoodTillCancel"
        )
        if sl_order['retCode'] == 0:
            logger.info(f"Stop-loss colocado em {stop_price:.2f}")
        else:
            logger.warning(f"Falha ao colocar stop-loss: {sl_order}")

        # Take-profit
        tp_order = self.session.place_order(
            category="linear",
            symbol=self.symbol,
            side=stop_side,
            orderType="TakeProfit",
            qty=str(qty),
            takeProfit=str(take_price),
            timeInForce="GoodTillCancel"
        )
        if tp_order['retCode'] == 0:
            logger.info(f"Take-profit colocado em {take_price:.2f}")
        else:
            logger.warning(f"Falha ao colocar take-profit: {tp_order}")

        return True

    def close_position(self):
        """Fecha toda a posição atual (se houver) a mercado."""
        try:
            positions = self.session.get_positions(category="linear", symbol=self.symbol)
            if positions['retCode'] != 0:
                logger.error("Erro ao obter posições")
                return False
            pos_list = positions['result']['list']
            if not pos_list or float(pos_list[0]['size']) == 0:
                logger.info("Nenhuma posição aberta")
                return True

            side = pos_list[0]['side']
            qty = pos_list[0]['size']
            close_side = "Sell" if side == "Buy" else "Buy"

            order = self.session.place_order(
                category="linear",
                symbol=self.symbol,
                side=close_side,
                orderType="Market",
                qty=str(qty),
                timeInForce="GoodTillCancel",
                reduceOnly=True
            )
            if order['retCode'] == 0:
                logger.info(f"Posição fechada: {qty} {side}")
                return True
            else:
                logger.error(f"Erro ao fechar posição: {order}")
                return False
        except Exception as e:
            logger.error(f"Exceção ao fechar posição: {e}")
            return False

    def get_account_balance(self):
        """Retorna saldo disponível em USDT."""
        try:
            wallet = self.session.get_wallet_balance(accountType="UNIFIED")
            if wallet['retCode'] == 0:
                for coin in wallet['result']['list'][0]['coin']:
                    if coin['coin'] == 'USDT':
                        return float(coin['walletBalance'])
            return 0.0
        except Exception as e:
            logger.error(f"Erro ao obter saldo: {e}")
            return 0.0