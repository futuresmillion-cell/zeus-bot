"""
Agente de detecção de regimes usando Hidden Markov Model (HMM).
Classifica o mercado em regimes: TREND_UP, TREND_DOWN, SIDEWAYS, HIGH_VOL.
"""
import numpy as np
import pandas as pd
from hmmlearn import hmm
import joblib
import os
from datetime import datetime
from agent_base import Agent
import logging

logger = logging.getLogger(__name__)

class HMMRegimeAgent(Agent):
    def __init__(self, name="HMMRegime", weight=1.0, n_regimes=4, model_path="models/hmm_regime.pkl"):
        super().__init__(name, weight)
        self.n_regimes = n_regimes
        self.model_path = model_path
        self.model = None
        self.is_trained = False
        self.feature_scaler = None  # para normalizar as features de entrada

    def train(self, df_dict, lookback=50):
        """
        Treina o HMM usando dados históricos de múltiplos símbolos.
        As features usadas: retornos, volatilidade, volume relativo.
        """
        # Coletar features de todos os símbolos e concatenar
        all_features = []
        for symbol, df in df_dict.items():
            # Calcular retornos log
            log_returns = np.log(df['close'] / df['close'].shift(1)).dropna().values.reshape(-1,1)
            # Volatilidade (desvio padrão dos últimos 20 retornos)
            volatility = df['close'].pct_change().rolling(20).std().dropna().values.reshape(-1,1)
            # Volume relativo (volume / média dos últimos 20)
            if 'volume' in df.columns:
                vol_ratio = (df['volume'] / df['volume'].rolling(20).mean()).dropna().values.reshape(-1,1)
            else:
                vol_ratio = np.zeros((len(df),1))
            # Alinhar índices
            min_len = min(len(log_returns), len(volatility), len(vol_ratio))
            features = np.hstack([
                log_returns[-min_len:],
                volatility[-min_len:],
                vol_ratio[-min_len:]
            ])
            all_features.append(features)

        features = np.vstack(all_features)
        # Remover possíveis NaNs que ainda possam existir
        features = features[~np.isnan(features).any(axis=1)]
        if len(features) < 100:
            logger.warning("Poucos dados após remoção de NaNs. Treinamento do HMM pode ser instável.")

        # Normalizar features
        from sklearn.preprocessing import StandardScaler
        self.feature_scaler = StandardScaler()
        features_scaled = self.feature_scaler.fit_transform(features)

        # Treinar HMM
        self.model = hmm.GaussianHMM(n_components=self.n_regimes, covariance_type="full", n_iter=1000, random_state=42)
        self.model.fit(features_scaled)
        self.is_trained = True
        self._save_model()
        logger.info("HMMRegimeAgent treinado com sucesso")

    def _save_model(self):
        os.makedirs('models', exist_ok=True)
        joblib.dump({
            'model': self.model,
            'scaler': self.feature_scaler,
            'n_regimes': self.n_regimes
        }, self.model_path)

    def save_model(self):
        self._save_model()

    def load_model(self):
        if os.path.exists(self.model_path):
            data = joblib.load(self.model_path)
            self.model = data['model']
            self.feature_scaler = data['scaler']
            self.n_regimes = data['n_regimes']
            self.is_trained = True
            logger.info("HMMRegimeAgent carregado")
            return True
        return False

    def analyze(self, symbol, df, ob_data, **kwargs):
        """
        Retorna o regime atual como string e um score de confiança.
        """
        if not self.is_trained or self.model is None or self.feature_scaler is None:
            return 'UNKNOWN', 0.0, "HMM não treinado"

        # Calcular features para o último candle
        if len(df) < 30:
            return 'UNKNOWN', 0.0, "Dados insuficientes"

        # Retorno log
        try:
            log_return = np.log(df['close'].iloc[-1] / df['close'].iloc[-2]) if len(df) > 1 else 0
        except:
            log_return = 0

        # Volatilidade dos últimos 20
        vol_series = df['close'].pct_change().rolling(20).std()
        vol = vol_series.iloc[-1]
        if pd.isna(vol):
            vol = 0

        # Volume relativo
        if 'volume' in df.columns and len(df) >= 20:
            vol_ratio = df['volume'].iloc[-1] / (df['volume'].rolling(20).mean().iloc[-1] + 1e-8)
        else:
            vol_ratio = 1

        # Substituir NaNs e infinitos
        if np.isnan(log_return) or np.isinf(log_return):
            log_return = 0
        if np.isnan(vol) or np.isinf(vol):
            vol = 0
        if np.isnan(vol_ratio) or np.isinf(vol_ratio):
            vol_ratio = 1

        features = np.array([[log_return, vol, vol_ratio]])
        try:
            features_scaled = self.feature_scaler.transform(features)
        except Exception as e:
            logger.error(f"Erro ao transformar features: {e}. Retornando UNKNOWN.")
            return 'UNKNOWN', 0.0, "Erro na normalização"

        # Prever o regime mais provável
        state = self.model.predict(features_scaled)[0]
        state_probs = self.model.predict_proba(features_scaled)[0]

        # Mapear estados para nomes (baseado na média dos retornos)
        means = self.model.means_[:, 0]
        sorted_idx = np.argsort(means)
        if state == sorted_idx[0]:
            regime = 'STRONG_DOWN'
        elif state == sorted_idx[1]:
            regime = 'DOWN'
        elif state == sorted_idx[2]:
            regime = 'UP'
        else:
            regime = 'STRONG_UP'

        confidence = state_probs[state]
        return regime, confidence, f"HMM:{regime}({confidence:.2f})"