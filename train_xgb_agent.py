# train_xgb_agent.py (versão com xgb.train)
import numpy as np
import pandas as pd
import joblib
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score
import os

from data_collector import DataCollector
from config_final import FinalConfig

def extract_features(df):
    closes = df['close'].values
    if len(closes) < 30:
        return None, None

    log_returns = np.log(closes[1:] / closes[:-1])
    last_returns = log_returns[-10:]

    delta = np.diff(closes)
    gain = np.where(delta > 0, delta, 0)
    loss = np.where(delta < 0, -delta, 0)
    avg_gain = np.mean(gain[-14:]) if len(gain) >= 14 else 0
    avg_loss = np.mean(loss[-14:]) if len(loss) >= 14 else 0
    if avg_loss == 0:
        rsi = 100
    else:
        rs = avg_gain / avg_loss
        rsi = 100 - (100 / (1 + rs))

    vol = np.std(log_returns[-20:]) if len(log_returns) >= 20 else 0
    ma20 = np.mean(closes[-20:]) if len(closes) >= 20 else closes[-1]
    price_norm = (closes[-1] - ma20) / ma20

    features = np.concatenate([last_returns, [rsi, vol, price_norm]])
    future_ret = (closes[-1] - closes[-2]) / closes[-2] if len(closes) >= 2 else 0
    if future_ret > 0.001:
        target = 2  # CALL
    elif future_ret < -0.001:
        target = 0  # PUT
    else:
        target = 1  # HOLD
    return features, target

def main():
    config = FinalConfig()
    collector = DataCollector()
    symbols = config.SYMBOLS
    timeframes = ["1m", "5m", "15m", "30m", "1h", "4h", "1d"]
    X_list = []
    y_list = []

    for symbol in symbols:
        for tf in timeframes:
            print(f"Coletando dados para {symbol} {tf}...")
            df = collector.fetch_historical_data(symbol, tf, limit=5000)
            if df is None or len(df) < 500:
                continue
            for i in range(100, len(df)-1):
                df_slice = df.iloc[:i+1]
                feats, target = extract_features(df_slice)
                if feats is not None:
                    X_list.append(feats)
                    y_list.append(target)
            print(f"   -> {len(X_list)} amostras até agora")

    if len(X_list) == 0:
        print("Nenhuma amostra coletada.")
        return

    X = np.array(X_list)
    y = np.array(y_list)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

    dtrain = xgb.DMatrix(X_train, label=y_train)
    dval = xgb.DMatrix(X_val, label=y_val)

    params = {
        'objective': 'multi:softprob',
        'num_class': 3,
        'max_depth': 6,
        'learning_rate': 0.05,
        'eval_metric': 'mlogloss'
    }

    evals = [(dtrain, 'train'), (dval, 'eval')]
    booster = xgb.train(
        params,
        dtrain,
        num_boost_round=200,
        evals=evals,
        early_stopping_rounds=10,
        verbose_eval=10
    )

    # Avaliar acurácia
    y_pred_proba = booster.predict(dval)
    y_pred = y_pred_proba.argmax(axis=1)
    acc = accuracy_score(y_val, y_pred)
    print(f"Acurácia na validação: {acc:.4f}")

    # Salvar o booster diretamente (é picklável)
    os.makedirs('models', exist_ok=True)
    joblib.dump(booster, 'models/xgb_agent.pkl')
    print("Modelo salvo em models/xgb_agent.pkl")

if __name__ == "__main__":
    main()