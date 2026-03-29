# multi_timeframe_integrator.py
import numpy as np
from agent_base import Agent
import logging

logger = logging.getLogger(__name__)

class MultiTimeframeIntegrator(Agent):
    """
    Agente que analisa a tendência em múltiplos timeframes e pondera os sinais.
    """
    def __init__(self, name="MultiTF", weight=1.0):
        super().__init__(name, weight)
        self.timeframes = ['1m', '5m', '15m', '1h']  # timeframes a considerar

    def analyze(self, symbol, df_dict, ob_data, **kwargs):
        """
        df_dict: dicionário com DataFrames para cada timeframe (chave: symbol_timeframe)
        """
        scores = []
        confidences = []
        reasons = []

        for tf in self.timeframes:
            key = f"{symbol}_{tf}"
            df = df_dict.get(key)
            if df is None or len(df) < 50:
                continue

            # Calcular indicador simples: média móvel exponencial de 20 períodos
            ema20 = df['close'].ewm(span=20).mean().iloc[-1]
            current_price = df['close'].iloc[-1]

            if current_price > ema20 * 1.01:  # 1% acima
                score = 2
                direction = "alta"
            elif current_price > ema20:
                score = 1
                direction = "levemente alta"
            elif current_price < ema20 * 0.99:
                score = -2
                direction = "baixa"
            elif current_price < ema20:
                score = -1
                direction = "levemente baixa"
            else:
                score = 0
                direction = "neutra"

            scores.append(score)
            # Confiança baseada na distância relativa
            conf = min(abs(current_price - ema20) / ema20 * 100, 10) / 10
            confidences.append(conf)
            reasons.append(f"{tf}:{direction}({conf:.2f})")

        if not scores:
            return 'HOLD', 0.0, "Sem dados multi-timeframe"

        # Ponderar por timeframe (maior peso para timeframes maiores)
        weights_map = {'1m': 1, '5m': 2, '15m': 3, '1h': 4}
        total_weight = 0
        weighted_score = 0
        for tf, score in zip(self.timeframes, scores):
            if f"{symbol}_{tf}" in df_dict:
                w = weights_map.get(tf, 1)
                weighted_score += score * w
                total_weight += w

        if total_weight == 0:
            return 'HOLD', 0.0, "Nenhum timeframe disponível"

        avg_score = weighted_score / total_weight
        avg_conf = np.mean(confidences) if confidences else 0

        if avg_score > 0.5:
            pred = 'CALL'
            conf = min(0.5 + abs(avg_score) * avg_conf, 0.9)
        elif avg_score < -0.5:
            pred = 'PUT'
            conf = min(0.5 + abs(avg_score) * avg_conf, 0.9)
        else:
            pred = 'HOLD'
            conf = 0.0

        analysis = " | ".join(reasons)
        return pred, conf, analysis