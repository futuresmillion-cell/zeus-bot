"""
Agente Multi‑Timeframe baseado na estratégia pessoal do usuário:
SuperTrend no M5 define direção; indicadores no M1 confirmam entrada.
"""
import numpy as np
import pandas as pd
from datetime import datetime
from agent_base import Agent

class MultiTimeframeAgent(Agent):
    def __init__(self, name="MultiTF", weight=1.0):
        super().__init__(name, weight)
        self.supertrend_period = 10
        self.supertrend_multiplier = 3
        self.bb_period = 20
        self.bb_std = 2
        self.macd_fast = 12
        self.macd_slow = 26
        self.macd_signal = 9
        self.rsi_period = 14

    def analyze(self, symbol, df_dict, ob_data, **kwargs):
        """
        df_dict deve conter chaves f"{symbol}_5m" e f"{symbol}_1m".
        Retorna (pred, conf, analysis).
        """
        df_m5 = df_dict.get(f"{symbol}_5m")
        df_m1 = df_dict.get(f"{symbol}_1m")
        if df_m5 is None or df_m1 is None or len(df_m5) < 50 or len(df_m1) < 50:
            return 'HOLD', 0.0, "Dados insuficientes"

        st_trend = self._calculate_supertrend(
            df_m5['high'].values,
            df_m5['low'].values,
            df_m5['close'].values,
            self.supertrend_period,
            self.supertrend_multiplier
        )
        if st_trend is None:
            return 'HOLD', 0.0, "SuperTrend não disponível"

        allowed = {'UP': 'CALL', 'DOWN': 'PUT'}.get(st_trend)
        if not allowed:
            return 'HOLD', 0.0, "SuperTrend neutro"

        closes = df_m1['close'].values
        if len(closes) < self.bb_period + 1:
            return 'HOLD', 0.0, "M1 sem dados suficientes"

        bb_lower, bb_upper = self._calculate_bb(closes, self.bb_period, self.bb_std)
        macd_line, signal_line = self._calculate_macd(closes, self.macd_fast, self.macd_slow, self.macd_signal)
        rsi = self._calculate_rsi(closes, self.rsi_period)

        current_price = closes[-1]
        score = 0
        reasons = []

        if allowed == 'CALL':
            if current_price <= bb_lower:
                score += 2
                reasons.append("Preco abaixo BB inferior")
            if len(macd_line) >= 2 and macd_line[-1] > signal_line[-1] and macd_line[-2] <= signal_line[-2]:
                score += 2
                reasons.append("MACD cruzou para cima")
            elif macd_line[-1] > signal_line[-1]:
                score += 1
                reasons.append("MACD acima da linha de sinal")
            if rsi < 50:
                score += 1
                reasons.append(f"RSI {rsi:.1f} < 50")
            elif rsi < 30:
                score += 2
                reasons.append(f"RSI sobrevendido {rsi:.1f}")
        else:
            if current_price >= bb_upper:
                score += 2
                reasons.append("Preco acima BB superior")
            if len(macd_line) >= 2 and macd_line[-1] < signal_line[-1] and macd_line[-2] >= signal_line[-2]:
                score += 2
                reasons.append("MACD cruzou para baixo")
            elif macd_line[-1] < signal_line[-1]:
                score += 1
                reasons.append("MACD abaixo da linha de sinal")
            if rsi > 50:
                score += 1
                reasons.append(f"RSI {rsi:.1f} > 50")
            elif rsi > 70:
                score += 2
                reasons.append(f"RSI sobrecomprado {rsi:.1f}")

        if score >= 3:
            conf = min(0.6 + (score - 3) * 0.1, 0.95)
            return allowed, conf, " | ".join(reasons[:4])
        return 'HOLD', 0.0, "Score insuficiente"

    def _calculate_supertrend(self, high, low, close, period, multiplier):
        if len(close) < period + 1:
            return None
        tr = np.maximum(high[1:] - low[1:],
                        np.abs(high[1:] - close[:-1]),
                        np.abs(low[1:] - close[:-1]))
        atr = np.zeros(len(tr))
        atr[period-1] = np.mean(tr[:period])
        for i in range(period, len(tr)):
            atr[i] = (atr[i-1]*(period-1) + tr[i])/period
        hl_avg = (high + low) / 2
        upper = hl_avg[period:] + multiplier * atr[period-1:]
        lower = hl_avg[period:] - multiplier * atr[period-1:]
        close_vals = close[period:]
        trend = np.zeros(len(close_vals))
        for i in range(1, len(close_vals)):
            if close_vals[i] > upper[i-1]:
                trend[i] = 1
            elif close_vals[i] < lower[i-1]:
                trend[i] = -1
            else:
                trend[i] = trend[i-1]
        last_trend = trend[-1]
        if last_trend == 1:
            return 'UP'
        elif last_trend == -1:
            return 'DOWN'
        return 'NEUTRAL'

    def _calculate_bb(self, closes, period, std):
        if len(closes) < period:
            return closes[-1], closes[-1]
        sma = np.mean(closes[-period:])
        sd = np.std(closes[-period:])
        return sma - std*sd, sma + std*sd

    def _calculate_macd(self, closes, fast, slow, signal):
        if len(closes) < slow + signal:
            return np.array([0]), np.array([0])
        series = pd.Series(closes)
        ema_fast = series.ewm(span=fast).mean()
        ema_slow = series.ewm(span=slow).mean()
        macd_line = ema_fast - ema_slow
        signal_line = macd_line.ewm(span=signal).mean()
        return macd_line.values, signal_line.values

    def _calculate_rsi(self, closes, period):
        if len(closes) < period + 1:
            return 50
        deltas = np.diff(closes)
        seed = deltas[:period]
        up = seed[seed > 0].sum() / period
        down = -seed[seed < 0].sum() / period
        if down == 0:
            return 100
        rs = up / down
        rsi = 100 - 100/(1+rs)
        for i in range(period, len(deltas)):
            delta = deltas[i]
            if delta > 0:
                upval = delta
                downval = 0
            else:
                upval = 0
                downval = -delta
            up = (up*(period-1) + upval)/period
            down = (down*(period-1) + downval)/period
            if down != 0:
                rs = up/down
                rsi = 100 - 100/(1+rs)
        return rsi