import asyncio
import websockets
import json
import threading
import time
import numpy as np
from datetime import datetime

class RealOrderBook:
    """
    Captura livro de ordens REAL da Binance Futures via WebSocket
    """
    
    def __init__(self):
        self.order_books = {}
        self.is_running = False
        self.threads = []
        
    def start(self, symbols):
        """Inicia streams para múltiplos símbolos"""
        self.is_running = True
        print("📡 Conectando ao livro de ordens REAL da Binance...")
        
        for symbol in symbols:
            thread = threading.Thread(target=self._run_stream, args=(symbol,))
            thread.daemon = True
            thread.start()
            self.threads.append(thread)
            time.sleep(0.5)
        print("✅ Livro de ordens REAL conectado!")
    
    def _run_stream(self, symbol):
        """Executa stream em thread separada"""
        asyncio.run(self._order_book_stream(symbol))
    
    async def _order_book_stream(self, symbol):
        """Stream WebSocket do livro de ordens"""
        symbol_lower = symbol.lower()
        uri = f"wss://fstream.binance.com/ws/{symbol_lower}@depth20@100ms"
        
        while self.is_running:
            try:
                async with websockets.connect(uri) as websocket:
                    while self.is_running:
                        data = await websocket.recv()
                        order_book = json.loads(data)
                        
                        # Processar dados
                        processed = self._process_order_book(order_book)
                        
                        # Armazenar no cache com timestamp
                        self.order_books[symbol] = {
                            'timestamp': datetime.now(),
                            'data': processed
                        }
                        
            except Exception as e:
                print(f"⚠️ Erro no stream {symbol}: {e}")
                await asyncio.sleep(5)
    
    def _process_order_book(self, raw_data):
        """Processa dados brutos do WebSocket"""
        bids = raw_data.get('b', [])
        asks = raw_data.get('a', [])
        
        # Converter para float
        bids_float = [[float(price), float(qty)] for price, qty in bids]
        asks_float = [[float(price), float(qty)] for price, qty in asks]
        
        # Calcular métricas
        total_bid_volume = sum([bid[1] for bid in bids_float])
        total_ask_volume = sum([ask[1] for ask in asks_float])
        
        # Order Flow Imbalance (OFI)
        if total_bid_volume + total_ask_volume > 0:
            ofi = (total_bid_volume - total_ask_volume) / (total_bid_volume + total_ask_volume)
        else:
            ofi = 0
        
        # Detectar Icebergs (mesmo preço aparecendo múltiplas vezes)
        bid_prices = [bid[0] for bid in bids_float]
        ask_prices = [ask[0] for ask in asks_float]
        
        iceberg_bids = len(bid_prices) - len(set(bid_prices))
        iceberg_asks = len(ask_prices) - len(set(ask_prices))
        
        # Depth Imbalance (primeiros 5 níveis)
        top5_bid_volume = sum([bid[1] for bid in bids_float[:5]])
        top5_ask_volume = sum([ask[1] for ask in asks_float[:5]])
        
        if top5_bid_volume + top5_ask_volume > 0:
            depth_imbalance = (top5_bid_volume - top5_ask_volume) / (top5_bid_volume + top5_ask_volume)
        else:
            depth_imbalance = 0
        
        # Bid-Ask Ratio
        bid_ask_ratio = total_bid_volume / total_ask_volume if total_ask_volume > 0 else 1
        
        # Melhor bid/ask e spread
        best_bid = bids_float[0][0] if bids_float else 0
        best_ask = asks_float[0][0] if asks_float else 0
        spread = best_ask - best_bid
        spread_pct = (spread / best_bid * 100) if best_bid > 0 else 0
        
        return {
            'ofi': ofi,
            'icebergs': iceberg_bids + iceberg_asks,
            'depth_imbalance': depth_imbalance,
            'bid_ask_ratio': bid_ask_ratio,
            'total_bid_volume': total_bid_volume,
            'total_ask_volume': total_ask_volume,
            'best_bid': best_bid,
            'best_ask': best_ask,
            'spread': spread,
            'spread_pct': spread_pct,
            'bids': bids_float[:5],
            'asks': asks_float[:5]
        }
    
    def get_order_book(self, symbol):
        """Retorna dados mais recentes do livro de ordens"""
        return self.order_books.get(symbol, None)
    
    def stop(self):
        """Para todos os streams"""
        self.is_running = False
        print("⏹ Livro de ordens REAL parado")