# volume_agent.py
import numpy as np
from agent_base import Agent
import logging

logger = logging.getLogger(__name__)

class VolumeAgent(Agent):
    """
    Agente que analisa volume:
    - Volume crescente em tendência confirma força
    - Divergências volume-preço indicam reversão
    - Picos de volume em níveis chave (suporte/resistência)
    """
    def __init__(self, name="Volume", weight=1.0):
        super().__init__(name, weight)
        self.volume_period = 20

    def analyze(self, symbol, df, ob_data, **kwargs):
        if df is None or len(df) < self.volume_period + 5:
            return 'HOLD', 0.0, "Dados insuficientes"

        closes = df['close'].values
        volumes = df['volume'].values

        # Média de volume
        avg_volume = np.mean(volumes[-self.volume_period:])
        current_volume = volumes[-1]
        volume_ratio = current_volume / avg_volume if avg_volume > 0 else 1

        # Tendência de volume (crescente ou decrescente)
        vol_trend = np.polyfit(range(self.volume_period), volumes[-self.volume_period:], 1)[0]

        # Preço vs volume
        price_change = (closes[-1] - closes[-2]) / closes[-2] if closes[-2] != 0 else 0

        score = 0
        reasons = []

        # Volume alto confirmando movimento
        if volume_ratio > 1.5:
            if price_change > 0:
                score += 2
                reasons.append("Volume alto comprador")
            elif price_change < 0:
                score -= 2
                reasons.append("Volume alto vendedor")
            else:
                # Volume alto sem movimento pode ser exaustão
                if vol_trend > 0:
                    score += 1 if price_change > 0 else -1
                    reasons.append("Volume crescente")

        # Divergência: preço sobe, volume cai (possível reversão)
        if price_change > 0 and vol_trend < 0:
            score -= 1
            reasons.append("Divergência baixista (preço sobe, volume cai)")
        elif price_change < 0 and vol_trend > 0:
            score += 1
            reasons.append("Divergência altista (preço cai, volume sobe)")

        # Suporte/resistência com volume (simplificado)
        recent_high = np.max(closes[-20:])
        recent_low = np.min(closes[-20:])
        near_high = (recent_high - closes[-1]) / recent_high < 0.01
        near_low = (closes[-1] - recent_low) / recent_low < 0.01
        if near_high and volume_ratio > 1.2:
            score -= 1
            reasons.append("Volume em resistência")
        if near_low and volume_ratio > 1.2:
            score += 1
            reasons.append("Volume em suporte")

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