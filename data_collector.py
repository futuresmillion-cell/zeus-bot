# data_collector.py (corrigido)
import ccxt
import pandas as pd
import time
from datetime import datetime, timedelta
from config_final import FinalConfig as Config
import os
import logging

# Importações opcionais
try:
    from pybit.unified_trading import HTTP
    PYBIT_AVAILABLE = True
except ImportError:
    PYBIT_AVAILABLE = False
    HTTP = None

logger = logging.getLogger(__name__)

class DataCollector:
    def __init__(self):
        self.config = Config()
        self.exchange = ccxt.binance({
            'enableRateLimit': True,
            'options': {
                'defaultType': 'future'
            },
            'timeout': 30000
        })
        self.max_retries = 3
        self.retry_delay = 2

        self.deriv_broker = None
        self.bybit_session = None
        if PYBIT_AVAILABLE:
            self.bybit_session = HTTP(testnet=True)
        else:
            logger.warning("pybit não instalado. Dados da Bybit não estarão disponíveis. Instale com: pip install pybit")

    def set_deriv_broker(self, deriv_broker):
        self.deriv_broker = deriv_broker

    def fetch_historical_data(self, symbol, timeframe, limit=20000, source='binance'):
        if source == 'binance':
            return self._fetch_binance_historical(symbol, timeframe, limit)
        elif source == 'bybit':
            return self._fetch_bybit_historical(symbol, timeframe, limit)
        elif source == 'deriv':
            return self._load_deriv_csv(symbol, timeframe)
        else:
            logger.error(f"Fonte desconhecida: {source}")
            return None

    def _fetch_binance_historical(self, symbol, timeframe, limit):
        for attempt in range(self.max_retries):
            try:
                logger.info(f"Buscando dados Binance para {symbol} - {timeframe} (tentativa {attempt+1})")
                all_candles = []
                since = self.exchange.parse8601((datetime.now() - timedelta(days=30)).isoformat())
                while len(all_candles) < limit:
                    try:
                        candles = self.exchange.fetch_ohlcv(symbol, timeframe, since=since, limit=1000)
                    except ccxt.NetworkError as e:
                        logger.error(f"Erro de rede: {e}")
                        time.sleep(5)
                        continue
                    except ccxt.ExchangeError as e:
                        logger.error(f"Erro da exchange: {e}")
                        break
                    except Exception as e:
                        logger.error(f"Erro inesperado: {e}")
                        break

                    if len(candles) == 0:
                        break
                    all_candles.extend(candles)
                    since = candles[-1][0] + 1
                    time.sleep(0.1)

                df = pd.DataFrame(all_candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                df.set_index('timestamp', inplace=True)
                df = df.tail(limit)
                os.makedirs(self.config.DATA_DIR, exist_ok=True)
                filename = self.config.DATA_DIR / f"{symbol}_{timeframe}.csv"
                df.to_csv(filename, encoding='utf-8')
                logger.info(f"Dados salvos em: {filename}")
                return df
            except Exception as e:
                logger.error(f"Erro ao buscar dados (tentativa {attempt+1}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    return None
        return None

    def _fetch_bybit_historical(self, symbol, interval_minutes, limit):
        if not PYBIT_AVAILABLE or self.bybit_session is None:
            logger.error("pybit não disponível. Não é possível buscar dados da Bybit.")
            return None

        interval_map = {
            '1m': '1', '5m': '5', '15m': '15', '30m': '30',
            '1h': '60', '4h': '240', '1d': 'D'
        }
        interval = interval_map.get(interval_minutes, '1')
        if interval == '1' and interval_minutes != '1m':
            logger.warning(f"Timeframe {interval_minutes} não mapeado, usando 1 minuto.")
            interval = '1'

        all_candles = []
        end_time = datetime.now()
        start_time = end_time - timedelta(days=min(limit * 1.5, 60))
        current_start = start_time

        try:
            while len(all_candles) < limit and current_start < end_time:
                current_end = min(current_start + timedelta(days=7), end_time)
                from_ts = int(current_start.timestamp() * 1000)
                to_ts = int(current_end.timestamp() * 1000)

                resp = self.bybit_session.get_kline(
                    category="linear",
                    symbol=symbol,
                    interval=interval,
                    start=from_ts,
                    end=to_ts,
                    limit=1000
                )
                if resp['retCode'] != 0:
                    logger.error(f"Erro na resposta da Bybit: {resp}")
                    break
                candles = resp['result']['list']
                if not candles:
                    break
                candles.reverse()
                all_candles.extend(candles)
                current_start = current_end
                time.sleep(0.2)

            df = pd.DataFrame(all_candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'turnover'])
            df['timestamp'] = pd.to_datetime(df['timestamp'].astype(float), unit='ms')
            df.set_index('timestamp', inplace=True)
            df = df.astype(float)
            df = df[['open', 'high', 'low', 'close', 'volume']]
            df = df.tail(limit)
            os.makedirs(self.config.DATA_DIR, exist_ok=True)
            filename = self.config.DATA_DIR / f"{symbol}_{interval_minutes}.csv"
            df.to_csv(filename)
            logger.info(f"Dados Bybit salvos em: {filename}")
            return df
        except Exception as e:
            logger.error(f"Erro ao buscar dados da Bybit: {e}")
            return None

    def _load_deriv_csv(self, symbol, timeframe):
        file_path = os.path.join(self.config.DATA_DIR, f"{symbol}_{timeframe}.csv")
        if not os.path.exists(file_path):
            logger.warning(f"Arquivo de dados Deriv não encontrado: {file_path}")
            return None
        try:
            df = pd.read_csv(file_path, index_col=0, parse_dates=True)
            logger.info(f"Dados Deriv carregados: {len(df)} candles de {symbol} {timeframe}")
            return df
        except Exception as e:
            logger.error(f"Erro ao carregar CSV Deriv: {e}")
            return None

    def get_live_data(self, symbol, timeframe, limit=100, source='binance'):
        if source == 'binance':
            return self._get_binance_live(symbol, timeframe, limit)
        elif source == 'bybit':
            return self._get_bybit_live(symbol, timeframe, limit)
        elif source == 'deriv':
            return self._get_deriv_live(symbol, timeframe, limit)
        else:
            logger.error(f"Fonte desconhecida: {source}")
            return None

    def _get_binance_live(self, symbol, timeframe, limit):
        for attempt in range(self.max_retries):
            try:
                candles = self.exchange.fetch_ohlcv(symbol, timeframe, limit=limit)
                df = pd.DataFrame(candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
                df['timestamp'] = pd.to_datetime(df['timestamp'], unit='ms')
                df.set_index('timestamp', inplace=True)
                return df
            except Exception as e:
                logger.warning(f"Erro ao buscar dados live Binance (tentativa {attempt+1}): {e}")
                if attempt < self.max_retries - 1:
                    time.sleep(self.retry_delay)
                else:
                    return None
        return None

    def _get_bybit_live(self, symbol, timeframe, limit):
        if not PYBIT_AVAILABLE or self.bybit_session is None:
            logger.warning("pybit não disponível. Não é possível buscar dados da Bybit.")
            return None

        interval_map = {
            '1m': '1', '5m': '5', '15m': '15', '30m': '30',
            '1h': '60', '4h': '240', '1d': 'D'
        }
        interval = interval_map.get(timeframe, '1')
        if interval == '1' and timeframe != '1m':
            logger.warning(f"Timeframe {timeframe} não mapeado para Bybit, usando 1 minuto.")
            interval = '1'

        try:
            resp = self.bybit_session.get_kline(
                category="linear",
                symbol=symbol,
                interval=interval,
                limit=limit
            )
            if resp['retCode'] == 0:
                candles = resp['result']['list']
                candles.reverse()
                df = pd.DataFrame(candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'turnover'])
                df['timestamp'] = pd.to_datetime(df['timestamp'].astype(float), unit='ms')
                df.set_index('timestamp', inplace=True)
                df = df.astype(float)
                return df[['open', 'high', 'low', 'close', 'volume']]
            else:
                logger.warning(f"Erro Bybit: {resp}")
                return None
        except Exception as e:
            logger.warning(f"Erro ao buscar dados Bybit: {e}")
            return None

    def _get_deriv_live(self, symbol, timeframe, limit):
        if not self.deriv_broker or not self.deriv_broker.is_running:
            logger.error("Deriv broker não disponível para dados ao vivo")
            return None
        if timeframe != '1m':
            logger.warning("Deriv live data só suporta timeframe 1m no momento")
            return None
        df = self.deriv_broker.get_candles(timeframe_minutes=1, limit=limit)
        if df is None or df.empty:
            logger.warning("Nenhum candle disponível do Deriv broker")
            return None
        return df