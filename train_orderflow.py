#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script para treinar o OrderFlowPredictor offline.
Modos de uso:
  python train_orderflow.py --collect   # coleta dados de order book (roda até Ctrl+C)
  python train_orderflow.py --train     # treina modelo com dados coletados
  python train_orderflow.py --collect --train  # coleta e depois treina
"""

import os
import sys
import time
import json
import argparse
import threading
import asyncio
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from datetime import datetime
from collections import deque
import logging

# Configurar logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

# Importar componentes do robô
from order_book_real import RealOrderBook
from order_flow_predictor import OrderFlowPredictor, OrderFlowLSTM

# ============================================
# Coletor de dados de order book
# ============================================
class OrderBookCollector:
    def __init__(self, symbols, output_file='data/orderflow_data.csv', max_samples=100000):
        self.symbols = symbols
        self.output_file = output_file
        self.max_samples = max_samples
        self.order_book = RealOrderBook()
        self.data_buffer = []  # lista de dicionários com timestamp, symbol, features
        self.is_running = False
        self.collector_thread = None

    def _extract_features(self, ob_data):
        """Extrai as mesmas features do OrderFlowPredictor."""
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
        return [bid_vol, ask_vol, spread, imbalance, mid_price]

    def _collect_loop(self):
        """Loop de coleta (chamado em thread)."""
        self.order_book.start(self.symbols)
        logger.info("Coletor de order book iniciado. Pressione Ctrl+C para parar.")
        while self.is_running and len(self.data_buffer) < self.max_samples:
            for symbol in self.symbols:
                ob_data = self.order_book.get_order_book(symbol)
                if ob_data:
                    features = self._extract_features(ob_data)
                    if features:
                        self.data_buffer.append({
                            'timestamp': datetime.now().isoformat(),
                            'symbol': symbol,
                            'bid_vol': features[0],
                            'ask_vol': features[1],
                            'spread': features[2],
                            'imbalance': features[3],
                            'mid_price': features[4]
                        })
                time.sleep(0.1)  # 10 amostras por segundo (ajustável)
            if len(self.data_buffer) % 100 == 0:
                logger.info(f"Coletadas {len(self.data_buffer)} amostras...")
        self._save_data()
        logger.info(f"Coleta finalizada. {len(self.data_buffer)} amostras salvas em {self.output_file}")

    def _save_data(self):
        """Salva os dados em CSV."""
        os.makedirs(os.path.dirname(self.output_file), exist_ok=True)
        df = pd.DataFrame(self.data_buffer)
        df.to_csv(self.output_file, index=False)
        logger.info(f"Dados salvos em {self.output_file}")

    def start_collection(self):
        """Inicia a coleta em thread separada."""
        self.is_running = True
        self.collector_thread = threading.Thread(target=self._collect_loop)
        self.collector_thread.daemon = True
        self.collector_thread.start()

    def stop_collection(self):
        self.is_running = False
        if self.collector_thread:
            self.collector_thread.join(timeout=2)
        self.order_book.stop()

# ============================================
# Preparação dos dados para treinamento
# ============================================
def prepare_data(csv_file, seq_len=10, forecast_horizon=10):
    """
    Carrega dados do CSV e cria sequências X, y.
    X: (n_amostras, seq_len, 5) - features
    y: (n_amostras,) - target (variação percentual do mid-price após forecast_horizon amostras)
    """
    df = pd.read_csv(csv_file)
    # Ordenar por timestamp (mas já deve estar em ordem)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp')

    # Agrupar por símbolo? Por simplicidade, vamos tratar todos os símbolos juntos
    # Mas o ideal é separar por símbolo. Vamos supor que há apenas um símbolo.
    features = df[['bid_vol', 'ask_vol', 'spread', 'imbalance', 'mid_price']].values

    X, y = [], []
    for i in range(len(features) - seq_len - forecast_horizon):
        X.append(features[i:i+seq_len])
        # Target: retorno percentual do mid-price após forecast_horizon passos
        future_price = features[i+seq_len+forecast_horizon, 4]
        current_price = features[i+seq_len-1, 4]
        target = (future_price - current_price) / (current_price + 1e-8)  # retorno percentual
        y.append(target)

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

# ============================================
# Treinamento
# ============================================
def train_model(X_train, y_train, X_val, y_val, epochs=50, batch_size=32, lr=0.001):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    input_size = X_train.shape[2]
    model = OrderFlowLSTM(input_size=input_size).to(device)
    optimizer = optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    train_dataset = torch.utils.data.TensorDataset(
        torch.FloatTensor(X_train), torch.FloatTensor(y_train)
    )
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

    if X_val is not None:
        val_dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(X_val), torch.FloatTensor(y_val)
        )
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=batch_size)

    best_val_loss = float('inf')
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            output = model(Xb).squeeze()
            loss = criterion(output, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        if X_val is not None:
            model.eval()
            val_loss = 0
            with torch.no_grad():
                for Xb, yb in val_loader:
                    Xb, yb = Xb.to(device), yb.to(device)
                    output = model(Xb).squeeze()
                    loss = criterion(output, yb)
                    val_loss += loss.item()
            val_loss /= len(val_loader)
            logger.info(f"Epoch {epoch+1}: train loss {train_loss:.6f}, val loss {val_loss:.6f}")
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(model.state_dict(), 'models/orderflow_best.pth')
                logger.info("  -> Melhor modelo salvo")
        else:
            logger.info(f"Epoch {epoch+1}: train loss {train_loss:.6f}")

    # Salvar modelo final
    torch.save(model.state_dict(), 'models/orderflow.pth')
    logger.info("Modelo final salvo em models/orderflow.pth")
    return model

# ============================================
# Main
# ============================================
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--collect', action='store_true', help='Coletar dados de order book')
    parser.add_argument('--train', action='store_true', help='Treinar modelo com dados coletados')
    parser.add_argument('--symbols', nargs='+', default=['BTCUSDT'], help='Símbolos para coleta')
    parser.add_argument('--data_file', type=str, default='data/orderflow_data.csv', help='Arquivo CSV de dados')
    parser.add_argument('--seq_len', type=int, default=10, help='Tamanho da sequência para LSTM')
    parser.add_argument('--forecast', type=int, default=10, help='Horizonte de previsão (em ticks)')
    parser.add_argument('--epochs', type=int, default=50, help='Número de épocas')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    args = parser.parse_args()

    if args.collect:
        collector = OrderBookCollector(symbols=args.symbols, output_file=args.data_file)
        try:
            collector.start_collection()
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            logger.info("Coleta interrompida pelo usuário.")
            collector.stop_collection()

    if args.train:
        logger.info("Preparando dados para treinamento...")
        X, y = prepare_data(args.data_file, seq_len=args.seq_len, forecast_horizon=args.forecast)
        logger.info(f"Total de amostras: {len(X)}")

        # Dividir treino/validação (80/20)
        split = int(0.8 * len(X))
        X_train, X_val = X[:split], X[split:]
        y_train, y_val = y[:split], y[split:]

        logger.info(f"Treino: {len(X_train)} amostras, Validação: {len(X_val)} amostras")
        train_model(X_train, y_train, X_val, y_val,
                    epochs=args.epochs, batch_size=args.batch_size)

if __name__ == "__main__":
    main()