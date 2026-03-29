import requests
import json
import time
from datetime import datetime, timedelta
import numpy as np
import os
import logging
from web_sentiment import WebSentimentAnalyzer

logger = logging.getLogger(__name__)

class RealSentimentAnalyzer:
    def __init__(self, news_api_key=None, openai_api_key=None, symbols=None):
        self.news_api_key = news_api_key or os.getenv('NEWS_API_KEY', '')
        self.openai_api_key = openai_api_key or os.getenv('OPENAI_API_KEY', '')
        self.symbols = symbols or []
        self.cache = {}
        self.last_fetch = {}
        self.openai_last_call = 0
        self.openai_min_interval = 1.0  # 1 segundo entre chamadas

        self.web_sentiment = WebSentimentAnalyzer(self.symbols)

        self.search_terms = {
            'BTCUSDT': 'bitcoin OR btc',
            'ETHUSDT': 'ethereum OR eth',
            'SOLUSDT': 'solana OR sol',
            'ADAUSDT': 'cardano OR ada',
            'XRPUSDT': 'xrp OR ripple'
        }

    def start_web_collection(self):
        self.web_sentiment.start()

    def fetch_crypto_news(self, symbol, hours=24):
        if not self.news_api_key or self.news_api_key == 'sua_chave_newsapi_aqui':
            return self._simulate_news(symbol)

        query = self.search_terms.get(symbol, symbol.replace('USDT', ''))
        from_date = (datetime.now() - timedelta(hours=hours)).strftime('%Y-%m-%d')
        url = 'https://newsapi.org/v2/everything'
        params = {
            'q': query,
            'from': from_date,
            'language': 'en',
            'sortBy': 'relevancy',
            'pageSize': 10,
            'apiKey': self.news_api_key
        }

        try:
            response = requests.get(url, params=params, timeout=10)
            if response.status_code == 200:
                data = response.json()
                articles = data.get('articles', [])
                if articles:
                    return self._analyze_news_batch(articles, symbol)
                else:
                    return 0.0
            else:
                logger.warning(f"Erro NewsAPI {response.status_code} - usando simulação")
                return self._simulate_news(symbol)
        except Exception as e:
            logger.warning(f"Erro ao buscar notícias: {e} - usando simulação")
            return self._simulate_news(symbol)

    def _analyze_news_batch(self, articles, symbol):
        if not articles:
            return 0.0
        texts = []
        for article in articles[:5]:
            title = article.get('title', '')
            description = article.get('description', '')
            if title and description:
                texts.append(f"Título: {title}\nDescrição: {description}")
            elif title:
                texts.append(f"Título: {title}")
        if not texts:
            return 0.0
        combined_text = "\n\n".join(texts)
        sentiment = self._analyze_with_openai(combined_text, symbol)
        return sentiment

    def _analyze_with_openai(self, text, symbol):
        if not self.openai_api_key or self.openai_api_key == 'sua_chave_openai_aqui':
            return self._simple_sentiment(text)

        # Rate limiting simples
        now = time.time()
        if now - self.openai_last_call < self.openai_min_interval:
            time.sleep(self.openai_min_interval - (now - self.openai_last_call))
        self.openai_last_call = time.time()

        prompt = f"""Analise o sentimento das seguintes notícias sobre {symbol} e criptomoedas.
        Retorne APENAS um número entre -1 (muito negativo) e 1 (muito positivo).
        Notícias:
        {text}
        Sentimento (apenas o número):"""

        headers = {
            'Authorization': f'Bearer {self.openai_api_key}',
            'Content-Type': 'application/json'
        }
        data = {
            'model': 'gpt-3.5-turbo',
            'messages': [{'role': 'user', 'content': prompt}],
            'temperature': 0,
            'max_tokens': 10
        }

        try:
            response = requests.post(
                'https://api.openai.com/v1/chat/completions',
                headers=headers,
                json=data,
                timeout=15
            )
            if response.status_code == 200:
                result = response.json()
                content = result['choices'][0]['message']['content']
                import re
                match = re.search(r'(-?\d+\.?\d*)', content)
                if match:
                    val = float(match.group(1))
                    return max(-1, min(1, val))
            elif response.status_code == 429:
                logger.warning(f"OpenAI rate limit (429) - usando simulação")
                return self._simple_sentiment(text)
            else:
                logger.warning(f"Erro OpenAI {response.status_code} - usando simulação")
                return self._simple_sentiment(text)
        except Exception as e:
            logger.warning(f"Erro OpenAI: {e} - usando simulação")
            return self._simple_sentiment(text)

    def _simple_sentiment(self, text):
        text_lower = text.lower()
        positive = ['bull', 'bullish', 'up', 'gain', 'surge', 'rally', 'moon']
        negative = ['bear', 'bearish', 'down', 'drop', 'crash', 'dump', 'fud']
        pos = sum(1 for w in positive if w in text_lower)
        neg = sum(1 for w in negative if w in text_lower)
        if pos + neg == 0:
            return 0.0
        return (pos - neg) / (pos + neg)

    def _simulate_news(self, symbol):
        hour = datetime.now().hour
        base = {
            'BTCUSDT': 0.2,
            'ETHUSDT': 0.15,
            'SOLUSDT': 0.3,
            'ADAUSDT': 0.1,
            'XRPUSDT': -0.1
        }
        base_sent = base.get(symbol, 0.0)
        variation = np.sin(hour / 24 * 2 * np.pi) * 0.2
        simulated = base_sent + variation + np.random.randn() * 0.1
        simulated = max(-1, min(1, simulated))
        return simulated

    def get_market_sentiment(self, symbol):
        now = datetime.now()
        if symbol in self.last_fetch:
            if (now - self.last_fetch[symbol]).total_seconds() < 43200:
                news_sentiment = self.cache.get(symbol, 0.0)
            else:
                news_sentiment = self.fetch_crypto_news(symbol)
                self.cache[symbol] = news_sentiment
                self.last_fetch[symbol] = now
        else:
            news_sentiment = self.fetch_crypto_news(symbol)
            self.cache[symbol] = news_sentiment
            self.last_fetch[symbol] = now

        web_sentiment = self.web_sentiment.get_sentiment_feature(symbol)
        combined = news_sentiment * 0.7 + web_sentiment * 0.3
        return combined

    def stop(self):
        self.web_sentiment.stop()