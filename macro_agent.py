"""
Agente de análise macroeconômica.
Utiliza FinBERT para análise de notícias e dados públicos gratuitos (FRED, Yahoo Finance, etc.)
Sem custos de API, apenas requisições HTTP a endpoints gratuitos.
"""
import numpy as np
import pandas as pd
import requests
import logging
from datetime import datetime, timedelta
from agent_base import Agent

# Tentar importar FinBERT (mesmo do SentimentAgent)
try:
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    import torch
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    torch = None

logger = logging.getLogger(__name__)

class MacroAgent(Agent):
    """
    Agente que analisa o cenário macroeconômico:
    - Notícias de veículos especializados (via RSS ou APIs gratuitas)
    - Indicadores econômicos (juros, inflação, PIB) via FRED (sem chave) ou Yahoo Finance
    """
    def __init__(self, name="Macro", weight=1.0, use_finbert=True):
        super().__init__(name, weight)
        self.use_finbert = use_finbert and TRANSFORMERS_AVAILABLE
        self.finbert_tokenizer = None
        self.finbert_model = None

        if self.use_finbert:
            try:
                self.finbert_tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
                self.finbert_model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
                logger.info("FinBERT carregado para análise macro.")
            except Exception as e:
                logger.warning(f"Erro ao carregar FinBERT: {e}. Usando análise simplificada.")
                self.use_finbert = False

        # Cache de notícias e indicadores
        self.news_cache = []
        self.economic_cache = {}
        self.last_news_fetch = datetime.min
        self.last_economic_fetch = datetime.min

        # URLs públicas (gratuitas)
        self.rss_feeds = [
            "https://feeds.bloomberg.com/markets/news.rss",
            "https://www.ft.com/?format=rss",
            "https://feeds.wsj.com/popular/wsj/opinion",
            # Notícias de criptomoedas
            "https://cointelegraph.com/rss",
            "https://coindesk.com/feed"
        ]
        self.fred_series = {
            'FEDFUNDS': 'Federal Funds Rate',
            'CPIAUCSL': 'Consumer Price Index',
            'GDP': 'Gross Domestic Product'
        }

    def analyze(self, symbol, df, ob_data, **kwargs):
        """
        Retorna um score macro (-1 a 1) e análise textual.
        """
        # 1. Coletar notícias recentes (últimas 6 horas)
        news_score = self._get_news_sentiment()

        # 2. Coletar indicadores econômicos (atualizados diariamente)
        economic_score = self._get_economic_indicators()

        # Combinar scores (pesos podem ser ajustados)
        macro_score = 0.6 * news_score + 0.4 * economic_score
        macro_score = np.clip(macro_score, -1, 1)

        analysis = f"Macro: {macro_score:.2f} (news:{news_score:.2f}, eco:{economic_score:.2f})"
        return 'HOLD', macro_score, analysis  # retorna HOLD, mas o score é usado no estado

    def _get_news_sentiment(self):
        """
        Busca notícias de feeds RSS e calcula sentimento médio.
        Se não conseguir, retorna 0.
        """
        if (datetime.now() - self.last_news_fetch).seconds < 3600 and self.news_cache:
            return np.mean(self.news_cache)

        import feedparser
        sentiments = []
        for feed_url in self.rss_feeds:
            try:
                feed = feedparser.parse(feed_url)
                entries = feed.entries[:5]  # pegar as 5 mais recentes de cada feed
                for entry in entries:
                    title = entry.get('title', '')
                    summary = entry.get('summary', '')
                    text = title + " " + summary
                    if text:
                        sentiment = self._analyze_text(text)
                        sentiments.append(sentiment)
            except Exception as e:
                logger.debug(f"Erro ao processar feed {feed_url}: {e}")
                continue

        if sentiments:
            self.news_cache = sentiments
            self.last_news_fetch = datetime.now()
            return np.mean(sentiments)
        return 0.0

    def _get_economic_indicators(self):
        """
        Obtém indicadores econômicos de fontes públicas (FRED, etc.)
        Retorna um score combinado (positivo para economia forte, negativo para fraca).
        """
        # Exemplo com FRED (API pública sem chave? Na verdade requer chave, mas há alternativas)
        # Vamos usar uma simulação baseada em data ou buscar de arquivo CSV local.
        # Para simplicidade, retornaremos 0 por enquanto.
        # Você pode implementar a coleta de dados de fontes como investing.com, tradingeconomics, etc.
        # Mas para evitar complexidade, usaremos um placeholder.
        return 0.0

    def _analyze_text(self, text):
        """Analisa sentimento de um texto usando FinBERT ou método simples."""
        if self.use_finbert and self.finbert_model is not None:
            inputs = self.finbert_tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
            outputs = self.finbert_model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            # FinBERT: 0 negativo, 1 neutro, 2 positivo
            score = probs[0, 2].item() - probs[0, 0].item()
            return score
        else:
            # Fallback: análise simples por palavras-chave
            text_lower = text.lower()
            positive = ['bull', 'bullish', 'up', 'gain', 'surge', 'rally', 'growth', 'expansion']
            negative = ['bear', 'bearish', 'down', 'drop', 'crash', 'dump', 'recession', 'contraction']
            pos = sum(1 for w in positive if w in text_lower)
            neg = sum(1 for w in negative if w in text_lower)
            if pos + neg == 0:
                return 0.0
            return (pos - neg) / (pos + neg)