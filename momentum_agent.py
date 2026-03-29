# momentum_agent.py
import numpy as np
from agent_base import Agent
import logging

logger = logging.getLogger(__name__)

class MomentumAgent(Agent):
    """
    Agente que opera com base em momentum:
    - Entra quando o preço rompe uma máxima recente com volume alto.
    - Usa RSI para confirmação.
    """
    def __init__(self, name="Momentum", weight=1.0):
        super().__init__(name, weight)
        self.lookback = 20
        self.volume_threshold = 1.5

    def analyze(self, symbol, df, ob_data, **kwargs):
        if df is None or len(df) < self.lookback + 5:
            return 'HOLD', 0.0, "Dados insuficientes"

        closes = df['close'].values
        highs = df['high'].values
        volumes = df['volume'].values

        # Máxima recente
        recent_high = np.max(highs[-self.lookback:-1])
        current_high = highs[-1]
        current_close = closes[-1]
        current_volume = volumes[-1]
        avg_volume = np.mean(volumes[-self.lookback:-1])

        # RSI para confirmação (simplificado)
        delta = np.diff(closes)
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        avg_gain = np.mean(gain[-14:]) if len(gain) >= 14 else 0
        avg_loss = np.mean(loss[-14:]) if len(loss) >= 14 else 1
        rs = avg_gain / avg_loss if avg_loss > 0 else 0
        rsi = 100 - 100 / (1 + rs)

        score = 0
        reasons = []

        # Rompimento de máxima com volume
        if current_high > recent_high and current_volume > avg_volume * self.volume_threshold:
            score += 3
            reasons.append("Rompimento de máxima com volume")
            if rsi > 50 and rsi < 70:
                score += 1
                reasons.append("RSI confirmando")
        elif current_close < np.min(highs[-self.lookback:-1]) and current_volume > avg_volume * self.volume_threshold:
            score -= 3
            reasons.append("Rompimento de mínima com volume")
            if rsi < 50 and rsi > 30:
                score -= 1
                reasons.append("RSI confirmando")

        if score > 0:
            pred = 'CALL'
            conf = min(0.5 + abs(score) * 0.05, 0.95)
        elif score < 0:
            pred = 'PUT'
            conf = min(0.5 + abs(score) * 0.05, 0.95)
        else:
            pred = 'HOLD'
            conf = 0.0

        analysis = " | ".join(reasons[:3]) if reasons else "Neutro"
        return pred, conf, analysis