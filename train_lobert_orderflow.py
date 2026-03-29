#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script para treinar o LOBERTOrderFlowPredictor com dados de order book já coletados.
Uso: python train_lobert_orderflow.py --data_file data/orderflow_btc.csv --epochs 50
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

from lobert_orderflow_predictor import LOBERTOrderFlowPredictor
from lobert_inspired_tokenizer import LOBTokenizer

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def prepare_data_from_csv(csv_file, tokenizer, seq_len=20, forecast_horizon=1):
    """
    Carrega dados de order book de um CSV e prepara sequências de tokens e targets.
    O CSV deve ter colunas: timestamp, symbol, bid_vol, ask_vol, spread, imbalance, mid_price
    """
    df = pd.read_csv(csv_file)
    df['timestamp'] = pd.to_datetime(df['timestamp'])
    df = df.sort_values('timestamp')

    # Criar sequências de mensagens simuladas (a partir das features)
    messages = []
    for idx, row in df.iterrows():
        # Simular mensagens de bid e ask
        messages.append({
            'price': row['mid_price'],
            'volume': row['bid_vol'],
            'side': 0,
            'time': row['timestamp'].timestamp()
        })
        messages.append({
            'price': row['mid_price'],
            'volume': row['ask_vol'],
            'side': 1,
            'time': row['timestamp'].timestamp()
        })

    # Tokenizar sequências
    tokens = tokenizer.encode_sequence(messages)
    # Agrupar em blocos de seq_len
    X, y = [], []
    for i in range(0, len(tokens) - seq_len - forecast_horizon, seq_len):
        X.append(tokens[i:i+seq_len])
        # Target: variação percentual do mid-price após forecast_horizon
        future_price = df['mid_price'].iloc[min(i//2 + forecast_horizon, len(df)-1)]
        current_price = df['mid_price'].iloc[i//2]
        target = (future_price - current_price) / (current_price + 1e-8)
        y.append(target)

    return np.array(X, dtype=np.int64), np.array(y, dtype=np.float32)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--data_file', type=str, required=True, help='Arquivo CSV com dados de order book')
    parser.add_argument('--seq_len', type=int, default=20, help='Tamanho da sequência de entrada')
    parser.add_argument('--epochs', type=int, default=50, help='Número de épocas')
    parser.add_argument('--batch_size', type=int, default=32, help='Batch size')
    parser.add_argument('--lr', type=float, default=0.001, help='Learning rate')
    parser.add_argument('--save_path', type=str, default='models/lobert_orderflow.pth', help='Caminho para salvar o modelo')
    args = parser.parse_args()

    # Inicializar tokenizador
    tokenizer = LOBTokenizer()
    vocab_size = tokenizer.get_vocab_size()

    # Preparar dados
    logger.info(f"Carregando dados de {args.data_file}...")
    X, y = prepare_data_from_csv(args.data_file, tokenizer, seq_len=args.seq_len)
    logger.info(f"Total de amostras: {len(X)}")

    # Dividir treino/validação
    split = int(0.8 * len(X))
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Criar DataLoaders
    train_dataset = TensorDataset(torch.LongTensor(X_train), torch.FloatTensor(y_train))
    val_dataset = TensorDataset(torch.LongTensor(X_val), torch.FloatTensor(y_val))
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)

    # Inicializar modelo
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    predictor = LOBERTOrderFlowPredictor(vocab_size=vocab_size, device=device)
    predictor.model.to(device)
    optimizer = optim.Adam(predictor.model.parameters(), lr=args.lr)
    criterion = torch.nn.MSELoss()

    best_val_loss = float('inf')
    for epoch in range(args.epochs):
        predictor.model.train()
        train_loss = 0
        for Xb, yb in train_loader:
            Xb, yb = Xb.to(device), yb.to(device)
            optimizer.zero_grad()
            output = predictor.model(Xb).squeeze()
            loss = criterion(output, yb)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        train_loss /= len(train_loader)

        # Validação
        predictor.model.eval()
        val_loss = 0
        with torch.no_grad():
            for Xb, yb in val_loader:
                Xb, yb = Xb.to(device), yb.to(device)
                output = predictor.model(Xb).squeeze()
                loss = criterion(output, yb)
                val_loss += loss.item()
        val_loss /= len(val_loader)

        logger.info(f"Epoch {epoch+1}/{args.epochs} - train loss: {train_loss:.6f}, val loss: {val_loss:.6f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            torch.save(predictor.model.state_dict(), args.save_path)
            logger.info(f"  -> Melhor modelo salvo em {args.save_path}")

    logger.info("Treinamento concluído!")

if __name__ == "__main__":
    main()