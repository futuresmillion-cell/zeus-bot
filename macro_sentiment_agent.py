# macro_sentiment_agent.py
import numpy as np
import requests
from datetime import datetime, timedelta
from agent_base import Agent
import logging

logger = logging.getLogger(__name__)

class MacroSentimentAgent(Agent):
    """
    Agente que analisa sentimento macroeconômico e notícias.
    Usa APIs gratuitas (NewsAPI, FRED) para obter dados.
    """
    def __init__(self, name="MacroSent", weight=1.0, news_api_key=None):
        super().__init__(name, weight)
        self.news_api_key = news_api_key
        self.cache = {}
        self.last_fetch = {}

    def analyze(self, symbol, df, ob_data, **kwargs):
        """
        Retorna um score macro (-1 a 1) e análise.
        """
        # Extrair moeda base do símbolo (ex: BTCUSD -> BTC)
        base = symbol.replace('USD', '').replace('USDT', '')
        if base in ['BTC', 'ETH', 'SOL', 'ADA', 'XRP']:
            # Criptomoedas: sentimento de notícias
            score = self._crypto_sentiment(base)
        else:
            # Forex: dados macro (juros, inflação)
            score = self._macro_score(base)

        analysis = f"Macro: {score:.2f}"
        # Retornamos HOLD, mas o score será usado como feature
        return 'HOLD', score, analysis

    def _crypto_sentiment(self, coin):
        """Busca notícias sobre a criptomoeda e calcula sentimento."""
        if not self.news_api_key:
            return 0.0

        # Evitar chamadas muito frequentes
        now = datetime.now()
        if coin in self.last_fetch and (now - self.last_fetch[coin]).seconds < 3600:
            return self.cache.get(coin, 0.0)

        url = 'https://newsapi.org/v2/everything'
        params = {
            'q': coin,
            'language': 'en',
            'sortBy': 'relevancy',
            'pageSize': 10,
            'apiKey': self.news_api_key
        }
        try:
            response = requests.get(url, params=params, timeout=5)
            if response.status_code == 200:
                articles = response.json().get('articles', [])
                if not articles:
                    return 0.0
                # Análise simples de sentimento por palavra-chave
                text = ' '.join([a['title'] + ' ' + (a['description'] or '') for a in articles])
                positive = ['bull', 'bullish', 'surge', 'gain', 'rally', 'moon', 'adoption', 'partnership']
                negative = ['bear', 'bearish', 'crash', 'plunge', 'drop', 'fall', 'ban', 'crackdown', 'scam']
                pos = sum(1 for w in positive if w in text.lower())
                neg = sum(1 for w in negative if w in text.lower())
                total = pos + neg
                score = (pos - neg) / total if total > 0 else 0.0
                score = np.clip(score, -1, 1)
                self.cache[coin] = score
                self.last_fetch[coin] = now
                return score
        except Exception as e:
            logger.error(f"Erro ao buscar notícias para {coin}: {e}")
        return 0.0

    def _macro_score(self, currency):
        """
        Placeholder para dados macroeconômicos (juros, inflação).
        Poderia usar a API do FRED (Federal Reserve) ou similar.
        """
        # Por enquanto, retorna 0
        return 0.0