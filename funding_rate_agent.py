# funding_rate_agent.py
import numpy as np
import logging
from agent_base import Agent
from datetime import datetime, timedelta

logger = logging.getLogger(__name__)

class FundingRateAgent(Agent):
    """
    Agente que analisa a taxa de funding de futuros perpétuos.
    Taxas positivas indicam que posições compradas pagam para vendidas (mercado comprado).
    Taxas negativas indicam o oposto (mercado vendido).
    Valores extremos podem sinalizar reversões.
    """
    def __init__(self, name="FundingRate", weight=1.2):
        super().__init__(name, weight)
        self.last_funding_rates = {}  # cache por símbolo

    def analyze(self, symbol, df, ob_data, **kwargs):
        """
        Espera receber em kwargs a taxa de funding atual e histórica.
        Se não disponível, retorna HOLD com confiança 0.
        """
        funding_rate = kwargs.get('funding_rate')
        if funding_rate is None:
            return 'HOLD', 0.0, "Sem funding rate"

        # Atualiza cache
        if symbol not in self.last_funding_rates:
            self.last_funding_rates[symbol] = []
        self.last_funding_rates[symbol].append(funding_rate)
        # Mantém apenas últimas 100 taxas
        if len(self.last_funding_rates[symbol]) > 100:
            self.last_funding_rates[symbol].pop(0)

        # Calcula média recente (últimas 10)
        recent = self.last_funding_rates[symbol][-10:]
        avg_funding = np.mean(recent) if recent else funding_rate

        # Lógica de decisão baseada em funding
        # Funding muito positivo (> 0.05%): mercado supercomprado, pode cair
        if funding_rate > 0.05:
            pred = 'PUT'  # espera queda
            conf = min(0.5 + abs(funding_rate)*5, 0.9)
            analysis = f"Funding alto positivo: {funding_rate:.4f}%"
        # Funding muito negativo (< -0.05%): mercado supervendido, pode subir
        elif funding_rate < -0.05:
            pred = 'CALL'
            conf = min(0.5 + abs(funding_rate)*5, 0.9)
            analysis = f"Funding alto negativo: {funding_rate:.4f}%"
        # Funding neutro, mas com tendência de aceleração
        else:
            # Verifica se funding está aumentando rapidamente
            if len(recent) >= 5:
                trend = recent[-1] - recent[-5]
                if trend > 0.01:
                    pred = 'PUT'
                    conf = 0.6
                    analysis = f"Funding subindo rápido: {trend:.4f}"
                elif trend < -0.01:
                    pred = 'CALL'
                    conf = 0.6
                    analysis = f"Funding caindo rápido: {trend:.4f}"
                else:
                    pred = 'HOLD'
                    conf = 0.0
                    analysis = f"Funding neutro: {funding_rate:.4f}%"
            else:
                pred = 'HOLD'
                conf = 0.0
                analysis = f"Funding neutro: {funding_rate:.4f}%"

        return pred, conf, analysis