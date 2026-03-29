# estrategia_classica_agent.py
import numpy as np
import pandas as pd
from agent_base import Agent
import logging

logger = logging.getLogger(__name__)

class EstrategiaClassicaAgent(Agent):
    """
    Agente que implementa a estratégia clássica do usuário:
    - MACD, RSI, média 20, pullback, suporte/resistência.
    """
    def __init__(self, name="Classica", weight=1.0):
        super().__init__(name, weight)
        self.ma_period = 20
        self.rsi_period = 14
        self.macd_fast = 12
        self.macd_slow = 26
        self.macd_signal = 9

    def analyze(self, symbol, df, ob_data, **kwargs):
        if df is None or len(df) < 50:
            return 'HOLD', 0.0, "Dados insuficientes"

        closes = df['close'].values
        highs = df['high'].values
        lows = df['low'].values

        ma20 = self._sma(closes, self.ma_period)
        rsi = self._rsi(closes, self.rsi_period)
        macd_line, signal_line, histogram = self._macd(closes, self.macd_fast, self.macd_slow, self.macd_signal)

        current_price = closes[-1]
        current_ma = ma20[-1]
        current_rsi = rsi[-1]
        prev_rsi = rsi[-2] if len(rsi) > 1 else current_rsi
        current_macd = macd_line[-1]
        prev_macd = macd_line[-2] if len(macd_line) > 1 else current_macd
        current_signal = signal_line[-1]
        prev_signal = signal_line[-2] if len(signal_line) > 1 else current_signal

        # Cruzamentos
        macd_cross_up = prev_macd <= prev_signal and current_macd > current_signal
        macd_cross_down = prev_macd >= prev_signal and current_macd < current_signal
        rsi_cross_up = prev_rsi <= 50 and current_rsi > 50
        rsi_cross_down = prev_rsi >= 50 and current_rsi < 50
        price_cross_up = closes[-2] <= ma20[-2] and current_price > current_ma
        price_cross_down = closes[-2] >= ma20[-2] and current_price < current_ma

        # Pullback
        dist_to_ma = (current_price - current_ma) / current_ma
        prev_dist = (closes[-2] - ma20[-2]) / ma20[-2]
        pullback_up = current_price > current_ma and abs(dist_to_ma) < abs(prev_dist) and dist_to_ma > 0
        pullback_down = current_price < current_ma and abs(dist_to_ma) < abs(prev_dist) and dist_to_ma < 0

        # S/R
        recent_high = np.max(highs[-20:])
        recent_low = np.min(lows[-20:])
        near_resistance = (recent_high - current_price) / current_price < 0.005
        near_support = (current_price - recent_low) / current_price < 0.005

        # RSI extremos
        rsi_oversold = current_rsi < 30
        rsi_overbought = current_rsi > 70

        score = 0
        reasons = []

        # Lógica CALL
        if macd_cross_up:
            score += 2
            reasons.append("MACD cruzou para cima")
        if rsi_cross_up:
            score += 2
            reasons.append("RSI cruzou 50 para cima")
        if price_cross_up:
            score += 2
            reasons.append("Preço cruzou média 20 para cima")
        if pullback_up and price_cross_up:
            score += 1
            reasons.append("Pullback após cruzamento")
        if rsi_oversold:
            score += 1
            reasons.append("RSI sobrevendido")
        if near_support:
            score += 1
            reasons.append("Próximo ao suporte")

        # Lógica PUT
        if macd_cross_down:
            score -= 2
            reasons.append("MACD cruzou para baixo")
        if rsi_cross_down:
            score -= 2
            reasons.append("RSI cruzou 50 para baixo")
        if price_cross_down:
            score -= 2
            reasons.append("Preço cruzou média 20 para baixo")
        if pullback_down and price_cross_down:
            score -= 1
            reasons.append("Pullback após cruzamento")
        if rsi_overbought:
            score -= 1
            reasons.append("RSI sobrecomprado")
        if near_resistance:
            score -= 1
            reasons.append("Próximo à resistência")

        if score >= 3:
            pred = 'CALL'
            conf = min(0.5 + abs(score) * 0.05, 0.95)
        elif score <= -3:
            pred = 'PUT'
            conf = min(0.5 + abs(score) * 0.05, 0.95)
        else:
            pred = 'HOLD'
            conf = 0.0
            reasons = ["Sinal fraco"]

        analysis = " | ".join(reasons[:5]) if reasons else "Neutro"
        return pred, conf, analysis

    def _sma(self, data, period):
        if len(data) < period:
            return np.array([data[-1]] * len(data))
        sma = np.convolve(data, np.ones(period)/period, mode='valid')
        pad = np.array([np.nan] * (period-1))
        return np.concatenate([pad, sma])

    def _rsi(self, data, period):
        if len(data) < period + 1:
            return np.array([50] * len(data))
        deltas = np.diff(data)
        seed = deltas[:period]
        up = seed[seed > 0].sum() / period
        down = -seed[seed < 0].sum() / period
        if down == 0:
            rs = 100
        else:
            rs = up / down
        rsi = np.zeros_like(data)
        rsi[:period] = 100 - 100 / (1 + rs)
        for i in range(period, len(data)-1):
            delta = deltas[i]
            if delta > 0:
                upval = delta
                downval = 0
            else:
                upval = 0
                downval = -delta
            up = (up * (period-1) + upval) / period
            down = (down * (period-1) + downval) / period
            if down == 0:
                rs = 100
            else:
                rs = up / down
            rsi[i+1] = 100 - 100 / (1 + rs)
        return rsi

    def _macd(self, data, fast, slow, signal):
        if len(data) < slow + signal:
            return np.array([0]*len(data)), np.array([0]*len(data)), np.array([0]*len(data))
        series = pd.Series(data)
        ema_fast = series.ewm(span=fast).mean()
        ema_slow = series.ewm(span=slow).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal).mean()
        histogram = macd_line - signal_line
        return macd_line.values, signal_line.values, histogram.values