# mean_reversion_agent.py
import numpy as np
from agent_base import Agent
import logging

logger = logging.getLogger(__name__)

class MeanReversionAgent(Agent):
    """
    Agente que opera reversão à média:
    - Quando preço se afasta muito da média (BB, desvio padrão), espera reversão.
    - Usa RSI extremo como confirmação.
    """
    def __init__(self, name="MeanRev", weight=1.0):
        super().__init__(name, weight)
        self.bb_period = 20
        self.bb_std = 2
        self.rsi_period = 14

    def analyze(self, symbol, df, ob_data, **kwargs):
        if df is None or len(df) < self.bb_period + 5:
            return 'HOLD', 0.0, "Dados insuficientes"

        closes = df['close'].values

        # Bollinger Bands
        sma = np.mean(closes[-self.bb_period:])
        std = np.std(closes[-self.bb_period:])
        upper = sma + self.bb_std * std
        lower = sma - self.bb_std * std
        current = closes[-1]

        # RSI
        delta = np.diff(closes)
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        avg_gain = np.mean(gain[-self.rsi_period:]) if len(gain) >= self.rsi_period else 0
        avg_loss = np.mean(loss[-self.rsi_period:]) if len(loss) >= self.rsi_period else 1
        rs = avg_gain / avg_loss if avg_loss > 0 else 0
        rsi = 100 - 100 / (1 + rs)

        score = 0
        reasons = []

        # Preço muito acima da banda (sobrecomprado)
        if current > upper:
            score -= 2
            reasons.append("Acima da banda superior")
            if rsi > 70:
                score -= 1
                reasons.append("RSI sobrecomprado")
        # Preço muito abaixo da banda (sobrevendido)
        elif current < lower:
            score += 2
            reasons.append("Abaixo da banda inferior")
            if rsi < 30:
                score += 1
                reasons.append("RSI sobrevendido")

        # Preço próximo da média após desvio
        dist_from_ma = (current - sma) / sma
        if abs(dist_from_ma) < 0.005 and abs(dist_from_ma) > 0:
            # Está retornando à média
            if dist_from_ma > 0:
                score -= 1
                reasons.append("Retornando à média (de cima)")
            else:
                score += 1
                reasons.append("Retornando à média (de baixo)")

        if score > 2:
            pred = 'CALL'
            conf = min(0.5 + abs(score) * 0.05, 0.95)
        elif score < -2:
            pred = 'PUT'
            conf = min(0.5 + abs(score) * 0.05, 0.95)
        else:
            pred = 'HOLD'
            conf = 0.0

        analysis = " | ".join(reasons[:3]) if reasons else "Neutro"
        return pred, conf, analysis