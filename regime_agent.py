"""
Agente de Detecção de Regimes de Mercado.
Classifica o mercado em: TREND_UP, TREND_DOWN ou SIDEWAYS.
"""
import numpy as np
import pandas as pd
from agent_base import Agent

class RegimeAgent(Agent):
    def __init__(self, name="Regime", weight=1.0):
        super().__init__(name, weight)
        self.adx_period = 14
        self.bb_period = 20
        self.volatility_period = 20

    def analyze(self, symbol, df, ob_data, **kwargs):
        if df is None or len(df) < 50:
            return 'SIDEWAYS', 0.5, "Dados insuficientes"

        closes = df['close'].values
        highs = df['high'].values
        lows = df['low'].values

        # 1. ADX (força da tendência)
        adx = self._calculate_adx(highs, lows, closes, self.adx_period)

        # 2. Largura das Bandas de Bollinger (normalizada)
        sma = np.mean(closes[-self.bb_period:])
        std = np.std(closes[-self.bb_period:])
        bb_width = (std / sma) * 100 if sma > 0 else 0

        # 3. Volatilidade recente
        if len(closes) > self.volatility_period:
            returns = np.diff(closes[-self.volatility_period:]) / (closes[-self.volatility_period:-1] + 1e-10)
            volatility = np.std(returns) * 100
        else:
            volatility = 0

        # Determinar regime
        if adx > 25 and bb_width > 2.0:
            sma_short = np.mean(closes[-10:])
            sma_long = np.mean(closes[-30:])
            if sma_short > sma_long:
                regime = 'TREND_UP'
                conf = min(0.5 + (adx-25)/50, 0.9)
            else:
                regime = 'TREND_DOWN'
                conf = min(0.5 + (adx-25)/50, 0.9)
        elif volatility < 0.5 and bb_width < 1.0:
            regime = 'SIDEWAYS'
            conf = 0.7
        else:
            regime = 'SIDEWAYS'
            conf = 0.5

        return regime, conf, f"ADX:{adx:.1f} BB:{bb_width:.2f}% Vol:{volatility:.2f}%"

    def _calculate_adx(self, high, low, close, period):
        if len(high) < period + 1:
            return 0
        # True Range
        tr = np.zeros(len(high))
        for i in range(1, len(high)):
            hl = high[i] - low[i]
            hc = abs(high[i] - close[i-1])
            lc = abs(low[i] - close[i-1])
            tr[i] = max(hl, hc, lc)
        # ATR usando Wilder's Smoothing
        atr = np.zeros(len(high))
        atr[period] = np.mean(tr[1:period+1])
        for i in range(period+1, len(high)):
            atr[i] = (atr[i-1]*(period-1) + tr[i]) / period

        # +DM e -DM
        plus_dm = np.zeros(len(high))
        minus_dm = np.zeros(len(high))
        for i in range(1, len(high)):
            up_move = high[i] - high[i-1]
            down_move = low[i-1] - low[i]
            if up_move > down_move and up_move > 0:
                plus_dm[i] = up_move
            if down_move > up_move and down_move > 0:
                minus_dm[i] = down_move

        # Suavizar +DM e -DM
        plus_dm_smooth = np.zeros(len(high))
        minus_dm_smooth = np.zeros(len(high))
        plus_dm_smooth[period] = np.mean(plus_dm[1:period+1])
        minus_dm_smooth[period] = np.mean(minus_dm[1:period+1])
        for i in range(period+1, len(high)):
            plus_dm_smooth[i] = (plus_dm_smooth[i-1]*(period-1) + plus_dm[i]) / period
            minus_dm_smooth[i] = (minus_dm_smooth[i-1]*(period-1) + minus_dm[i]) / period

        # +DI e -DI (evitar divisão por zero)
        with np.errstate(divide='ignore', invalid='ignore'):
            plus_di = 100 * plus_dm_smooth / (atr + 1e-10)
            minus_di = 100 * minus_dm_smooth / (atr + 1e-10)

        # DX e ADX
        dx = 100 * np.abs(plus_di - minus_di) / (plus_di + minus_di + 1e-10)
        adx = np.mean(dx[-period:])
        return adx