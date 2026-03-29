#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script para treinar o PricePredictor (LSTM) com dados históricos e salvar parâmetros de normalização.
Uso: python train_price_predictor.py --symbol BTCUSDT --timeframe 1m --source bybit --days 60 --epochs 50
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import torch
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
import logging
import json

# Adicionar caminho do projeto
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data_collector import DataCollector
from price_predictor import PricePredictor

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def prepare_data(df, seq_len=10, forecast_horizon=1):
    """
    Prepara dados para treinamento do PricePredictor.
    Retorna X, y, mean, std.
    """
    prices = df['close'].values.reshape(-1, 1)

    # Normalização z-score
    mean = prices.mean()
    std = prices.std()
    if std < 1e-8:
        std = 1
    prices_norm = (prices - mean) / std

    X, y = [], []
    for i in range(len(prices_norm) - seq_len - forecast_horizon):
        X.append(prices_norm[i:i+seq_len].flatten())
        y.append(prices_norm[i+seq_len+forecast_horizon-1].item())

    return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32), mean, std

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--symbol', type=str, default='BTCUSDT', help='Símbolo (ex: BTCUSDT)')
    parser.add_argument('--timeframe', type=str, default='1m', help='Timeframe (1m, 5m, etc.)')
    parser.add_argument('--source', type=str, default='binance', choices=['binance', 'bybit'], help='Fonte dos dados')
    parser.add_argument('--days', type=int, default=60, help='Número de dias para treinar')
    parser.add_argument('--epochs', type=int, default=50, help='Número de épocas')
    parser.add_argument('--batch_size', type=int, default=64, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--seq_len', type=int, default=10, help='Tamanho da sequência de entrada')
    parser.add_argument('--save_path', type=str, default='models/price_predictor.pth', help='Caminho para salvar o modelo')
    parser.add_argument('--norm_path', type=str, default='models/price_predictor_norm.json', help='Caminho para salvar parâmetros de normalização')
    args = parser.parse_args()

    # Coletar dados
    collector = DataCollector()
    logger.info(f"Baixando dados para {args.symbol} {args.timeframe} ({args.source}) dos últimos {args.days} dias...")
    df = collector.fetch_historical_data(args.symbol, args.timeframe, limit=args.days * 24 * 60, source=args.source)
    if df is None or len(df) < 500:
        logger.error("Dados insuficientes")
        return

    logger.info(f"Total de candles: {len(df)}")

    # Preparar dados
    X, y, mean, std = prepare_data(df, seq_len=args.seq_len)
    logger.info(f"Amostras preparadas: {len(X)}")
    logger.info(f"Estatísticas de normalização: mean={mean:.2f}, std={std:.2f}")

    # Dividir treino/validação
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Criar DataLoaders
    train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
    val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val))
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

    # Inicializar modelo
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = PricePredictor(seq_len=args.seq_len, hidden_size=64, num_layers=2, device=device)
    model.model.to(device)
    optimizer = optim.Adam(model.model.parameters(), lr=args.lr)
    criterion = torch.nn.MSELoss()

    # Salvar parâmetros de normalização no modelo
    model.set_normalization(mean, std)

    best_val_loss = float('inf')
    for epoch in range(args.epochs):
        model.model.train()
        train_loss = 0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            output = model.model(Xb.unsqueeze(-1)).squeeze()
            loss = criterion(output, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # Validação
        model.model.eval()
        val_loss = 0
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                output = model.model(Xb.unsqueeze(-1)).squeeze()
                loss = criterion(output, yb)
                val_loss += loss.item()
        val_loss /= len(val_loader)

        logger.info(f"Epoch {epoch+1}/{args.epochs} - train loss: {train_loss:.6f}, val loss: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save_model(args.save_path, args.norm_path)
            logger.info(f"  -> Melhor modelo salvo em {args.save_path}")

    logger.info("Treinamento concluído!")

if __name__ == "__main__":
    main()