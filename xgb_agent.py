# xgb_agent.py
import numpy as np
import pandas as pd
import logging
import joblib
import os
import xgboost as xgb
from agent_base import Agent

logger = logging.getLogger(__name__)

class XGBoostAgent(Agent):
    """
    Agente que utiliza um modelo XGBoost treinado offline para gerar sinais.
    Suporta tanto XGBClassifier quanto xgb.Booster.
    """
    def __init__(self, name="XGBoost", weight=1.0, model_path="models/xgb_agent.pkl"):
        super().__init__(name, weight)
        self.model_path = model_path
        self.model = None
        self.is_loaded = False
        self._load_model()

    def _load_model(self):
        if os.path.exists(self.model_path):
            try:
                self.model = joblib.load(self.model_path)
                self.is_loaded = True
                logger.info(f"Modelo XGBoost carregado de {self.model_path}")
            except Exception as e:
                logger.error(f"Erro ao carregar modelo XGBoost: {e}")

    def _extract_features(self, df):
        closes = df['close'].values
        if len(closes) < 30:
            return None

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
        return features.reshape(1, -1)

    def analyze(self, symbol, df, ob_data, **kwargs):
        if not self.is_loaded:
            return 'HOLD', 0.0, "Modelo não carregado"

        features = self._extract_features(df)
        if features is None:
            return 'HOLD', 0.0, "Features insuficientes"

        try:
            # Verifica o tipo do modelo
            if isinstance(self.model, xgb.Booster):
                # Modelo é um booster (API nativa)
                dmatrix = xgb.DMatrix(features)
                proba = self.model.predict(dmatrix)  # shape (1, num_class)
                # Normalizar para probabilidades (softmax)
                exp_proba = np.exp(proba)
                proba = exp_proba / exp_proba.sum(axis=1, keepdims=True)
            else:
                # Assume que é um modelo com predict_proba (XGBClassifier, etc.)
                proba = self.model.predict_proba(features)

            pred_class = np.argmax(proba, axis=1)[0]
            confidence = np.max(proba, axis=1)[0]

            if pred_class == 0:
                pred = 'PUT'
            elif pred_class == 1:
                pred = 'HOLD'
            else:
                pred = 'CALL'

            return pred, confidence, f"XGB:{pred}({confidence:.2f})"
        except Exception as e:
            logger.error(f"Erro na inferência do XGBoost: {e}")
            return 'HOLD', 0.0, "Erro XGB"