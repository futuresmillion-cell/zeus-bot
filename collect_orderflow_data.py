#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script para coletar dados de order book em tempo real e salvar em CSV.
Uso: python collect_orderflow_data.py --symbol BTCUSDT --seconds 3600 --output data/orderflow_btc.csv
"""

import os
import time
import argparse
import threading
import pandas as pd
from datetime import datetime
import logging

from order_book_real import RealOrderBook

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

class OrderBookCollector:
    def __init__(self, symbol, output_file, collect_seconds):
        self.symbol = symbol
        self.output_file = output_file
        self.collect_seconds = collect_seconds
        self.order_book = RealOrderBook()
        self.data = []  # lista de dicionários
        self.is_running = False

    def _extract_features(self, ob_data):
        """Extrai as mesmas features do LOBERT."""
        if not ob_data:
            return None
        data = ob_data.get('data', ob_data)
        bids = data.get('bids', [])[:5]
        asks = data.get('asks', [])[:5]
        bid_vol = sum(b[1] for b in bids)
        ask_vol = sum(a[1] for a in asks)
        spread = data.get('spread', 0)
        imbalance = (bid_vol - ask_vol) / (bid_vol + ask_vol + 1e-8)
        best_bid = bids[0][0] if bids else 0
        best_ask = asks[0][0] if asks else 0
        mid_price = (best_bid + best_ask) / 2 if best_bid and best_ask else 0
        return {
            'timestamp': datetime.now().isoformat(),
            'symbol': self.symbol,
            'bid_vol': bid_vol,
            'ask_vol': ask_vol,
            'spread': spread,
            'imbalance': imbalance,
            'mid_price': mid_price
        }

    def _collect_loop(self):
        """Loop de coleta."""
        self.order_book.start([self.symbol])
        start_time = time.time()
        logger.info(f"Coletando dados de {self.symbol} por {self.collect_seconds} segundos...")
        while self.is_running and (time.time() - start_time) < self.collect_seconds:
            ob_data = self.order_book.get_order_book(self.symbol)
            if ob_data:
                features = self._extract_features(ob_data)
                if features:
                    self.data.append(features)
                    if len(self.data) % 100 == 0:
                        logger.info(f"Coletadas {len(self.data)} amostras...")
            time.sleep(0.1)  # 10 amostras por segundo
        self._save_data()
        logger.info(f"Coleta finalizada. {len(self.data)} amostras salvas em {self.output_file}")

    def _save_data(self):
        """Salva os dados em CSV."""
        os.makedirs(os.path.dirname(self.output_file), exist_ok=True)
        df = pd.DataFrame(self.data)
        df.to_csv(self.output_file, index=False)
        logger.info(f"Dados salvos em {self.output_file}")

    def start(self):
        """Inicia a coleta em thread separada."""
        self.is_running = True
        thread = threading.Thread(target=self._collect_loop)
        thread.daemon = True
        thread.start()
        try:
            thread.join()
        except KeyboardInterrupt:
            self.stop()
            thread.join()

    def stop(self):
        self.is_running = False
        self.order_book.stop()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--symbol', type=str, default='BTCUSDT', help='Símbolo (ex: BTCUSDT)')
    parser.add_argument('--seconds', type=int, default=3600, help='Duração da coleta em segundos')
    parser.add_argument('--output', type=str, default='data/orderflow_btc.csv', help='Arquivo de saída CSV')
    args = parser.parse_args()

    collector = OrderBookCollector(args.symbol, args.output, args.seconds)
    collector.start()

if __name__ == "__main__":
    main()