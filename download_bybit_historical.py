#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script para baixar dados históricos de candles da Bybit.
Uso: python download_bybit_historical.py --symbol BTCUSDT --interval 1 --days 30 --save_path data/
"""

import os
import time
import argparse
import pandas as pd
from datetime import datetime, timedelta
from pybit.unified_trading import HTTP
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

class BybitHistoryDownloader:
    def __init__(self, testnet=False):
        self.session = HTTP(testnet=testnet)
        self.interval_map = {
            '1': '1', '3': '3', '5': '5', '15': '15', '30': '30',
            '60': '60', '120': '120', '240': '240', '360': '360', '720': '720',
            'D': 'D', 'W': 'W', 'M': 'M'
        }

    def download_klines(self, symbol, interval, start_time, end_time, limit=200):
        """
        Baixa candles da Bybit.
        interval: string como '1' para 1 minuto, '5' para 5 minutos, 'D' para diário.
        start_time, end_time: datetime objects.
        Retorna lista de candles.
        """
        all_candles = []
        current_start = start_time
        while current_start < end_time:
            current_end = min(current_start + timedelta(days=7), end_time)  # limite de 200 candles por requisição
            from_timestamp = int(current_start.timestamp())
            to_timestamp = int(current_end.timestamp())

            try:
                resp = self.session.get_kline(
                    category="linear",
                    symbol=symbol,
                    interval=interval,
                    start=from_timestamp * 1000,
                    end=to_timestamp * 1000,
                    limit=limit
                )
                if resp['retCode'] == 0:
                    candles = resp['result']['list']
                    if not candles:
                        break
                    # A Bybit retorna do mais recente para o mais antigo? Vamos inverter para ordem cronológica
                    candles.reverse()
                    all_candles.extend(candles)
                    logger.info(f"Baixados {len(candles)} candles de {current_start} a {current_end}")
                else:
                    logger.error(f"Erro na requisição: {resp}")
                    break
            except Exception as e:
                logger.error(f"Exceção: {e}")
                break

            current_start = current_end
            time.sleep(0.5)  # evitar rate limit

        return all_candles

    def convert_to_df(self, candles):
        """Converte lista de candles da Bybit para DataFrame padrão."""
        df = pd.DataFrame(candles, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'turnover'])
        df['timestamp'] = pd.to_datetime(df['timestamp'].astype(float), unit='ms')
        df.set_index('timestamp', inplace=True)
        df = df.astype(float)
        return df[['open', 'high', 'low', 'close', 'volume']]

    def run(self, symbol, interval, days, save_path):
        end_time = datetime.now()
        start_time = end_time - timedelta(days=days)
        logger.info(f"Baixando {symbol} {interval} min de {start_time} a {end_time}")

        candles = self.download_klines(symbol, interval, start_time, end_time)
        if not candles:
            logger.error("Nenhum dado obtido.")
            return

        df = self.convert_to_df(candles)
        os.makedirs(save_path, exist_ok=True)
        filename = os.path.join(save_path, f"{symbol}_{interval}min.csv")
        df.to_csv(filename)
        logger.info(f"Dados salvos em {filename} com {len(df)} candles")

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--symbol', type=str, default='BTCUSDT', help='Símbolo (ex: BTCUSDT)')
    parser.add_argument('--interval', type=str, default='1', help='Intervalo em minutos (1,5,15,30,60,240,D)')
    parser.add_argument('--days', type=int, default=30, help='Número de dias para baixar')
    parser.add_argument('--save_path', type=str, default='data/', help='Pasta para salvar o CSV')
    parser.add_argument('--testnet', action='store_true', help='Usar testnet')
    args = parser.parse_args()

    downloader = BybitHistoryDownloader(testnet=args.testnet)
    downloader.run(args.symbol, args.interval, args.days, args.save_path)

if __name__ == "__main__":
    main()