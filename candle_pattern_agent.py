# candle_pattern_agent.py
import numpy as np
from agent_base import Agent
import logging

logger = logging.getLogger(__name__)

class CandlePatternAgent(Agent):
    """
    Agente que detecta padrões de candlestick:
    - Doji, martelo, estrela cadente, engulfing, etc.
    - Retorna score baseado na força do padrão
    """
    def __init__(self, name="CandlePattern", weight=1.0):
        super().__init__(name, weight)

    def analyze(self, symbol, df, ob_data, **kwargs):
        if df is None or len(df) < 5:
            return 'HOLD', 0.0, "Dados insuficientes"

        # Extrair últimos candles
        last = df.iloc[-1]
        prev = df.iloc[-2]
        prev2 = df.iloc[-3] if len(df) >= 3 else None

        open_p = last['open']
        close_p = last['close']
        high_p = last['high']
        low_p = last['low']
        body = abs(close_p - open_p)
        range_candle = high_p - low_p
        if range_candle == 0:
            return 'HOLD', 0.0, "Range zero"

        upper_shadow = high_p - max(open_p, close_p)
        lower_shadow = min(open_p, close_p) - low_p

        score = 0
        reasons = []

        # Doji
        if body < (range_candle * 0.1):
            score += 0.5  # neutro, indica indecisão
            reasons.append("Doji")

        # Martelo (reversão de baixa para alta)
        if lower_shadow > body * 2 and upper_shadow < body * 0.3 and close_p > open_p:
            score += 2
            reasons.append("Martelo")

        # Martelo invertido (reversão de baixa para alta, mas em tendência de baixa)
        if upper_shadow > body * 2 and lower_shadow < body * 0.3 and close_p > open_p:
            score += 1.5
            reasons.append("Martelo invertido")

        # Estrela cadente (reversão de alta para baixa)
        if upper_shadow > body * 2 and lower_shadow < body * 0.3 and close_p < open_p:
            score -= 2
            reasons.append("Estrela cadente")

        # Engolfo de alta
        if prev is not None:
            prev_body = abs(prev['close'] - prev['open'])
            if close_p > open_p and prev['close'] < prev['open']:
                if body > prev_body * 1.2 and close_p > prev['open']:
                    score += 2
                    reasons.append("Engolfo de alta")

        # Engolfo de baixa
        if prev is not None:
            prev_body = abs(prev['close'] - prev['open'])
            if close_p < open_p and prev['close'] > prev['open']:
                if body > prev_body * 1.2 and close_p < prev['open']:
                    score -= 2
                    reasons.append("Engolfo de baixa")

        # Confirmação de tendência: candle longo na direção da tendência
        if prev2 is not None:
            # Três soldados brancos
            if (close_p > open_p and prev['close'] > prev['open'] and
                prev2['close'] > prev2['open'] and
                close_p > prev['close'] > prev2['close']):
                score += 3
                reasons.append("Três soldados brancos")
            # Três corvos negros
            if (close_p < open_p and prev['close'] < prev['open'] and
                prev2['close'] < prev2['open'] and
                close_p < prev['close'] < prev2['close']):
                score -= 3
                reasons.append("Três corvos negros")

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