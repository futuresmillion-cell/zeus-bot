# agent_base.py
import logging

logger = logging.getLogger(__name__)

class Agent:
    def __init__(self, name, weight=1.0):
        self.name = name
        self.weight = weight
        self.performance = []
        self.avg_confidence = 0.5

    def analyze(self, symbol, df, ob_data, **kwargs):
        raise NotImplementedError

    def update_performance(self, result, confidence=None):
        self.performance.append(1 if result == 'WIN' else 0)
        if len(self.performance) > 100:
            self.performance.pop(0)
        if confidence is not None:
            self.avg_confidence = 0.9 * self.avg_confidence + 0.1 * confidence

    def get_win_rate(self):
        if not self.performance:
            return 0.5
        return sum(self.performance) / len(self.performance)

    def negotiate(self, initial_opinion, context):
        return initial_opinion