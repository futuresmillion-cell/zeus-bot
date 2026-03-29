"""
Script para treinamento da GNN (Graph Neural Network) – Versão corrigida.
Treina a GNN para prever a direção do próximo candle para cada símbolo.
"""
import os
import time
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import torch
from gnn_model import GNNModel
from data_collector import DataCollector
from config_final import FinalConfig

def prepare_gnn_data(df_dict, lookback=50):
    """
    Prepara sequências de features e targets para todos os símbolos.
    Retorna:
        features_list: lista de dicionários {symbol: features}
        targets_list: lista de dicionários {symbol: target} (0 para PUT, 1 para CALL, -1 para doji)
    """
    symbols = list(df_dict.keys())
    common_idx = None
    for df in df_dict.values():
        if common_idx is None:
            common_idx = df.index
        else:
            common_idx = common_idx.intersection(df.index)
    if len(common_idx) < lookback + 10:
        raise ValueError("Dados insuficientes após alinhamento para GNN")

    features_list = []
    targets_list = []
    timestamps = []

    for i in range(lookback, len(common_idx) - 1):
        timestamp = common_idx[i]
        feat_dict = {}
        target_dict = {}
        for sym in symbols:
            df = df_dict[sym]
            window = df.loc[:timestamp].iloc[-lookback:]
            closes = window['close'].values
            volumes = window['volume'].values if 'volume' in window.columns else None

            # --- Features (16 dimensões) ---
            gains, losses = [], []
            for j in range(1, len(closes)):
                diff = closes[j] - closes[j-1]
                if diff > 0:
                    gains.append(diff)
                else:
                    losses.append(abs(diff))
            avg_gain = np.mean(gains) if gains else 0
            avg_loss = np.mean(losses) if losses else 1
            rs = avg_gain / avg_loss if avg_loss > 0 else 0
            features_0 = min(100, 100 - (100 / (1 + rs))) / 100

            if len(closes) >= 26:
                series = pd.Series(closes)
                ema12 = series.ewm(span=12).mean().iloc[-1]
                ema26 = series.ewm(span=26).mean().iloc[-1]
                macd = ema12 - ema26
                features_1 = np.tanh(macd / closes[-1] * 100) if closes[-1] != 0 else 0
            else:
                features_1 = 0

            if volumes is not None and len(volumes) >= 20:
                avg_vol = np.mean(volumes[-20:-1])
                if avg_vol > 0:
                    features_2 = min(3.0, volumes[-1] / avg_vol) / 3.0
                else:
                    features_2 = 0
            else:
                features_2 = 0

            features_3 = 0  # OFI

            if len(closes) >= 50:
                price_range = np.max(closes[-50:]) - np.min(closes[-50:])
                if price_range > 0:
                    features_4 = (closes[-1] - np.min(closes[-50:])) / price_range
                else:
                    features_4 = 0.5
            else:
                features_4 = 0.5

            if len(closes) >= 20:
                returns = np.diff(closes[-20:]) / closes[-20:-1]
                features_5 = min(0.1, np.std(returns)) * 10
            else:
                features_5 = 0

            rest = [0] * 10
            feat_dict[sym] = [features_0, features_1, features_2, features_3,
                               features_4, features_5] + rest[:10]

            # Target
            next_timestamp = common_idx[i+1]
            current_close = df_dict[sym].loc[timestamp, 'close']
            next_close = df_dict[sym].loc[next_timestamp, 'close']
            if abs(next_close - current_close) < 1e-8:
                target = -1
            else:
                target = 1 if next_close > current_close else 0
            target_dict[sym] = target

        features_list.append(feat_dict)
        targets_list.append(target_dict)
        timestamps.append(timestamp)

    return features_list, targets_list, timestamps

def train_gnn():
    config = FinalConfig()
    collector = DataCollector()
    os.makedirs('models', exist_ok=True)

    df_dict = {}
    for symbol in config.SYMBOLS:
        tf = '1m'
        print(f"📥 Coletando {symbol} {tf}...")
        df = collector.fetch_historical_data(symbol, tf, limit=5000)
        if df is not None and len(df) > 500:
            cutoff = datetime.now() - timedelta(days=60)
            df = df[df.index >= cutoff]
            if len(df) > 500:
                df_dict[symbol] = df
                print(f"   ✅ {len(df)} candles obtidos")
            else:
                print(f"   ⚠️ Dados insuficientes para {symbol}")
        else:
            print(f"   ❌ Falha na coleta para {symbol}")
        time.sleep(0.5)

    if len(df_dict) < 2:
        print("❌ Dados insuficientes para treinar GNN (pelo menos 2 símbolos necessários)")
        return

    print("🔄 Preparando dados para GNN...")
    features_list, targets_list, timestamps = prepare_gnn_data(df_dict)

    # Filtrar amostras onde algum símbolo é doji
    valid_indices = [i for i, td in enumerate(targets_list) if all(v != -1 for v in td.values())]
    features_list = [features_list[i] for i in valid_indices]
    targets_list = [targets_list[i] for i in valid_indices]
    timestamps = [timestamps[i] for i in valid_indices]

    if len(features_list) < 100:
        print("   ⚠️ Dados insuficientes após filtrar dojis (menos de 100 amostras)")
        return

    symbols = list(df_dict.keys())
    gnn = GNNModel(symbols)

    # Treinamento
    print(f"🧠 Treinando GNN com {len(features_list)} amostras...")
    epochs = 20
    batch_size = 32
    for epoch in range(epochs):
        total_loss = 0
        n_batches = 0
        indices = np.random.permutation(len(features_list))
        for i in range(0, len(indices), batch_size):
            batch_idx = indices[i:i+batch_size]
            batch_features = [features_list[j] for j in batch_idx]
            batch_targets = [targets_list[j] for j in batch_idx]

            # Para cada amostra, chamar train_step
            for feat_dict, target_dict in zip(batch_features, batch_targets):
                target_list = [target_dict[sym] for sym in symbols]
                loss = gnn.train_step(feat_dict, target_list)
                if loss:
                    total_loss += loss
                    n_batches += 1

        avg_loss = total_loss / n_batches if n_batches > 0 else 0
        print(f"Época {epoch+1}/{epochs} - Loss: {avg_loss:.4f}")
        gnn.save_model()
        print(f"   Modelo salvo em models/gnn.pth")

    print("✅ Treinamento da GNN concluído!")

if __name__ == "__main__":
    train_gnn()