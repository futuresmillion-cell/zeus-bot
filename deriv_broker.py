# deriv_broker.py
import asyncio
import websockets
import json
import threading
import logging
import time
from datetime import datetime, timedelta
from collections import deque, defaultdict
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

class DerivBroker:
    """
    Broker para operar opções binárias na Deriv via WebSocket.
    Também coleta ticks em tempo real para construção de candles.
    """
    def __init__(self, app_id, token=None, symbol="R_100", duration=1, currency="USD", demo=True):
        self.app_id = app_id
        self.token = token
        self.symbol = symbol
        self.duration = duration  # em minutos
        self.currency = currency
        self.demo = demo

        self.ws_url = f"wss://ws.derivws.com/websockets/v3?app_id={self.app_id}"
        self.ws = None
        self.is_running = False
        self.thread = None
        self.loop = None

        # Callbacks e controle de requisições
        self.pending_requests = {}       # req_id -> callback
        self.contract_results = {}        # contract_id -> {'result': 'WIN'/'LOSS', 'profit': float}
        self.subscribed_contracts = set() # contract_ids para os quais já pedimos atualização
        self.req_to_contract = {}         # req_id -> contract_id

        # Dados de mercado em tempo real
        self.tick_buffer = deque(maxlen=10000)  # armazena os últimos 10000 ticks
        self.candle_cache = {}                  # minute_start -> candle (OHLC)
        self.subscribed_ticks = False           # se já assinou ticks do símbolo

    def start(self):
        """Inicia a conexão WebSocket em thread separada."""
        self.is_running = True
        self.thread = threading.Thread(target=self._run_loop)
        self.thread.daemon = True
        self.thread.start()
        logger.info("DerivBroker iniciado")

    def _run_loop(self):
        """Executa o loop asyncio principal."""
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        self.loop.run_until_complete(self._websocket_loop())
        self.loop.close()

    async def _websocket_loop(self):
        """Mantém a conexão WebSocket ativa e processa mensagens."""
        while self.is_running:
            try:
                async with websockets.connect(self.ws_url) as websocket:
                    self.ws = websocket
                    logger.info("Deriv WebSocket conectado")

                    # Autorizar se houver token
                    if self.token:
                        await self._send_request({"authorize": self.token})
                        logger.info("Autorização enviada")

                    # Inscrever para ticks do símbolo principal
                    await self._subscribe_ticks()

                    # Loop de recebimento de mensagens
                    async for message in websocket:
                        try:
                            data = json.loads(message)
                            await self._handle_message(data)
                        except Exception as e:
                            logger.error(f"Erro ao processar mensagem: {e}")

            except Exception as e:
                logger.error(f"Conexão WebSocket falhou: {e}")
                await asyncio.sleep(5)

    async def _send_request(self, request):
        """Envia uma requisição JSON via WebSocket."""
        if self.ws:
            await self.ws.send(json.dumps(request))
        else:
            logger.warning("WebSocket não conectado")

    async def _subscribe_ticks(self):
        """Inscreve para receber ticks do símbolo configurado."""
        if not self.subscribed_ticks:
            request = {
                "ticks": self.symbol,
                "subscribe": 1
            }
            await self._send_request(request)
            logger.info(f"Inscrito para ticks de {self.symbol}")
            self.subscribed_ticks = True

    async def _handle_message(self, data):
        """Processa mensagens recebidas da Deriv."""

        # Resposta de autorização
        if "authorize" in data:
            if data.get("authorize", {}).get("balance"):
                logger.info("Autorização bem-sucedida")
                balance = data["authorize"]["balance"]
                logger.info(f"Saldo: {balance} {self.currency}")
            else:
                logger.error(f"Falha na autorização: {data}")
            return

        # Tick recebido
        if "tick" in data:
            tick = data["tick"]
            tick_time = datetime.fromtimestamp(tick["epoch"])
            tick_price = float(tick["quote"])
            self.tick_buffer.append((tick_time, tick_price))
            self._update_candles(tick_time, tick_price)
            return

        # Resposta de compra (buy)
        if "buy" in data:
            buy_data = data.get("buy", {})
            req_id = data.get("req_id")
            contract_id = buy_data.get("contract_id")
            if contract_id:
                logger.info(f"Contrato comprado: {contract_id} (req_id: {req_id})")
                if req_id:
                    self.req_to_contract[req_id] = contract_id
                if req_id and req_id in self.pending_requests:
                    callback = self.pending_requests.pop(req_id)
                    callback(contract_id, buy_data)
                if contract_id not in self.subscribed_contracts:
                    self.subscribed_contracts.add(contract_id)
                    await self._send_request({
                        "proposal_open_contract": 1,
                        "contract_id": contract_id,
                        "subscribe": 1
                    })
            return

        # Atualização de contrato aberto
        if "proposal_open_contract" in data:
            contract = data.get("proposal_open_contract", {})
            contract_id = contract.get("contract_id")
            if contract_id:
                if contract.get("is_sold"):
                    profit = float(contract.get("profit", 0))
                    buy_price = float(contract.get("buy_price", 0))
                    sell_price = float(contract.get("sell_price", 0))
                    result = 'WIN' if profit > 0 else 'LOSS'
                    self.contract_results[contract_id] = {
                        'result': result,
                        'profit': profit,
                        'buy_price': buy_price,
                        'sell_price': sell_price,
                        'entry_tick': contract.get("entry_tick"),
                        'exit_tick': contract.get("exit_tick"),
                        'timestamp': datetime.now().isoformat()
                    }
                    logger.info(f"Contrato {contract_id} finalizado: {result} (profit={profit})")
            return

        # Outros
        if "ping" in data:
            await self._send_request({"ping": 1})

    def _update_candles(self, tick_time, tick_price):
        """Atualiza os candles de 1 minuto com base no tick recebido."""
        # Arredondar para o minuto mais próximo (início do candle)
        minute_start = tick_time.replace(second=0, microsecond=0)
        if minute_start not in self.candle_cache:
            # Iniciar novo candle
            self.candle_cache[minute_start] = {
                'open': tick_price,
                'high': tick_price,
                'low': tick_price,
                'close': tick_price,
                'volume': 1,  # podemos acumular volume se disponível
                'timestamp': minute_start
            }
        else:
            candle = self.candle_cache[minute_start]
            candle['high'] = max(candle['high'], tick_price)
            candle['low'] = min(candle['low'], tick_price)
            candle['close'] = tick_price
            candle['volume'] += 1

        # Remover candles mais antigos que 100 minutos (para economizar memória)
        cutoff = datetime.now() - timedelta(minutes=100)
        keys_to_delete = [k for k in self.candle_cache if k < cutoff]
        for k in keys_to_delete:
            del self.candle_cache[k]

    def get_candles(self, timeframe_minutes=1, limit=100):
        """
        Retorna os últimos `limit` candles de `timeframe_minutes` minutos.
        Retorna um DataFrame com colunas: timestamp, open, high, low, close, volume.
        """
        if timeframe_minutes != 1:
            # Por enquanto só suportamos 1 minuto
            logger.warning("Apenas timeframe de 1 minuto suportado atualmente")
            return None

        # Obter candles ordenados
        candles = list(self.candle_cache.values())
        candles.sort(key=lambda x: x['timestamp'])
        # Pegar os últimos `limit`
        candles = candles[-limit:]

        if not candles:
            return None

        df = pd.DataFrame(candles)
        df.set_index('timestamp', inplace=True)
        return df

    async def buy(self, contract_type, amount=None, symbol=None, duration=None, callback=None):
        """
        Compra um contrato binário.
        """
        if not self.ws:
            logger.error("WebSocket não conectado")
            return None

        if amount is None:
            logger.error("Amount não pode ser None.")
            return None

        params = {
            "amount": amount,
            "basis": "stake",
            "contract_type": contract_type.upper(),
            "currency": self.currency,
            "duration": duration if duration is not None else self.duration,
            "duration_unit": "m",
            "symbol": symbol if symbol is not None else self.symbol
        }

        req_id = str(int(time.time() * 1000)) + str(hash(threading.current_thread()))[-4:]

        request = {
            "buy": "1",
            "price": amount,
            "parameters": params,
            "req_id": req_id
        }

        if callback:
            self.pending_requests[req_id] = callback

        await self._send_request(request)
        logger.info(f"Ordem enviada: {contract_type} {symbol} valor {amount} duração {params['duration']}m (req_id: {req_id})")
        return req_id

    def get_contract_result(self, contract_id):
        return self.contract_results.get(contract_id)

    def get_contract_id_by_req(self, req_id):
        return self.req_to_contract.get(req_id)

    def stop(self):
        self.is_running = False
        if self.thread:
            self.thread.join(timeout=2)
        logger.info("DerivBroker parado")