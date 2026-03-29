# test_unit.py
import unittest
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

# Importar funções a serem testadas
from ai_model_final import TradingAIFinal
from regime_agent import RegimeAgent
from multi_timeframe_agent import MultiTimeframeAgent

class TestIndicators(unittest.TestCase):
    def setUp(self):
        # Criar dados de exemplo
        dates = pd.date_range(end=datetime.now(), periods=200, freq='1min')
        self.df = pd.DataFrame({
            'open': np.random.randn(200) + 50000,
            'high': np.random.randn(200) + 50000 + 10,
            'low': np.random.randn(200) + 50000 - 10,
            'close': np.random.randn(200) + 50000,
            'volume': np.random.randint(100, 1000, 200)
        }, index=dates)
        self.ai = TradingAIFinal()

    def test_rsi(self):
        closes = self.df['close'].values
        rsi = self.ai.calculate_rsi(closes)
        self.assertGreaterEqual(rsi, 0)
        self.assertLessEqual(rsi, 100)

    def test_macd(self):
        closes = self.df['close'].values
        macd, signal, hist = self.ai.calculate_macd(closes)
        self.assertIsInstance(macd, float)
        self.assertIsInstance(signal, float)
        self.assertIsInstance(hist, float)

    def test_bollinger(self):
        closes = self.df['close'].values
        upper, lower, pos, width = self.ai.calculate_bollinger(closes)
        self.assertGreater(upper, lower)

    def test_candle_patterns(self):
        patterns = self.ai.detect_candle_patterns(self.df)
        self.assertIsInstance(patterns, list)

class TestRegimeAgent(unittest.TestCase):
    def setUp(self):
        dates = pd.date_range(end=datetime.now(), periods=100, freq='1min')
        self.df = pd.DataFrame({
            'high': np.random.randn(100) + 100,
            'low': np.random.randn(100) + 90,
            'close': np.random.randn(100) + 95,
        }, index=dates)
        self.agent = RegimeAgent()

    def test_analyze(self):
        regime, conf, anal = self.agent.analyze('TEST', self.df, None)
        self.assertIn(regime, ['TREND_UP', 'TREND_DOWN', 'SIDEWAYS'])

if __name__ == '__main__':
    unittest.main()