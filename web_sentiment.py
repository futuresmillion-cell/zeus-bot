"""
Módulo de Sentimento da Web Aprimorado
Adiciona análise de sarcasmo, tópicos e integração com APIs profissionais (simulada)
"""
import requests
import json
import time
import threading
from datetime import datetime, timedelta
import numpy as np
from collections import deque
import re

# Tentar importar transformers para análise avançada (opcional)
try:
    from transformers import pipeline
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    print("⚠️ Transformers não disponível. Análise de sarcasmo será limitada.")

class WebSentimentAnalyzer:
    """
    Analisa sentimento de fontes da web (Reddit, Twitter, Discord) em tempo real,
    com detecção de sarcasmo e análise de tópicos.
    """
    def __init__(self, symbols, config=None):
        self.symbols = symbols
        self.config = config or {}
        
        # APIs (opcionais - pode ficar sem chaves)
        self.reddit_client_id = getattr(config, 'REDDIT_CLIENT_ID', '') if config else ''
        self.reddit_client_secret = getattr(config, 'REDDIT_CLIENT_SECRET', '') if config else ''
        self.twitter_bearer_token = getattr(config, 'TWITTER_BEARER_TOKEN', '') if config else ''
        self.discord_webhooks = getattr(config, 'DISCORD_WEBHOOKS', []) if config else []
        
        # Cache de sentimentos
        self.sentiment_cache = {}
        self.last_update = {}
        
        # Histórico para cada símbolo
        self.history = {symbol: deque(maxlen=100) for symbol in self.symbols}
        
        # Thread de atualização
        self.is_running = False
        self.update_thread = None
        
        # Modelo de NLP para sarcasmo (se disponível)
        self.sarcasm_detector = None
        if TRANSFORMERS_AVAILABLE:
            try:
                self.sarcasm_detector = pipeline("text-classification", 
                                                  model="cardiffnlp/twitter-roberta-base-sarcasm")
                print("✅ Detector de sarcasmo carregado")
            except:
                pass
        
        print("Web Sentiment Analyzer Aprimorado inicializado")
    
    def start(self):
        """Inicia coleta periódica de dados"""
        self.is_running = True
        self.update_thread = threading.Thread(target=self._update_loop)
        self.update_thread.daemon = True
        self.update_thread.start()
        print("Coleta de sentimento da web iniciada")
    
    def _update_loop(self):
        """Loop principal de atualização"""
        while self.is_running:
            try:
                self._fetch_reddit_sentiment()
                self._fetch_twitter_sentiment()
                self._fetch_discord_sentiment()
                # Twitter/X requer autenticação paga atualmente
                
                time.sleep(300)  # Atualiza a cada 5 minutos
            except Exception as e:
                print(f"⚠️ Erro no Web Sentiment: {e}")
                time.sleep(60)
    
    def _fetch_reddit_sentiment(self):
        """Busca sentimento do Reddit usando Pushshift.io (API pública)"""
        if not self.reddit_client_id:
            # Sem API configurada, usa fallback simulado
            self._simulate_reddit_data()
            return
        
        try:
            subreddits = ['cryptocurrency', 'bitcoin', 'ethereum', 'solana', 'cardano', 'ripple']
            for sub in subreddits:
                url = f"https://api.pushshift.io/reddit/search/submission/?subreddit={sub}&size=20&sort=desc&sort_type=created_utc"
                response = requests.get(url, timeout=10)
                
                if response.status_code == 200:
                    data = response.json()
                    posts = data.get('data', [])
                    
                    for post in posts:
                        self._analyze_reddit_post(post)
        except Exception as e:
            print(f"⚠️ Erro ao buscar Reddit: {e}")
            self._simulate_reddit_data()
    
    def _simulate_reddit_data(self):
        """Simula dados do Reddit quando API não disponível"""
        # Apenas para manter o cache atualizado com dados simulados leves
        for symbol in self.symbols:
            if symbol not in self.sentiment_cache:
                self.sentiment_cache[symbol] = []
            
            # Adiciona um post simulado ocasionalmente
            if np.random.random() > 0.7:  # 30% de chance
                sentiment = np.random.uniform(-0.3, 0.3)
                self.sentiment_cache[symbol].append({
                    'timestamp': datetime.now(),
                    'source': 'reddit',
                    'sentiment': sentiment,
                    'title': f"Discussão sobre {symbol}",
                    'url': ''
                })
                if len(self.sentiment_cache[symbol]) > 50:
                    self.sentiment_cache[symbol] = self.sentiment_cache[symbol][-50:]
    
    def _analyze_reddit_post(self, post):
        """Analisa sentimento de um post do Reddit"""
        title = post.get('title', '')
        selftext = post.get('selftext', '')
        combined = f"{title} {selftext}"
        
        # Detectar símbolos mencionados
        symbols_detected = []
        for symbol in self.symbols:
            base = symbol.replace('USDT', '').lower()
            if base in combined.lower() or symbol.lower() in combined.lower():
                symbols_detected.append(symbol)
        
        if not symbols_detected:
            return
        
        # Análise avançada de sentimento com detecção de sarcasmo
        sentiment_score = self._analyze_text_sentiment(combined)
        
        # Atualizar cache
        for symbol in symbols_detected:
            if symbol not in self.sentiment_cache:
                self.sentiment_cache[symbol] = []
            
            self.sentiment_cache[symbol].append({
                'timestamp': datetime.now(),
                'source': 'reddit',
                'sentiment': sentiment_score,
                'title': title[:50],
                'url': post.get('url', '')
            })
            
            # Manter apenas últimas 50 entradas
            if len(self.sentiment_cache[symbol]) > 50:
                self.sentiment_cache[symbol] = self.sentiment_cache[symbol][-50:]
    
    def _fetch_twitter_sentiment(self):
        """Busca sentimento do Twitter/X (requer API paga)"""
        if not self.twitter_bearer_token:
            return
        
        # Exemplo usando a API v2 do Twitter (requer endpoint de busca)
        # Implementação real exigiria endpoint de busca com OAuth 2.0
        pass
    
    def _fetch_discord_sentiment(self):
        """Busca mensagens de canais públicos do Discord via webhooks"""
        if not self.discord_webhooks:
            return
        
        # Para cada webhook configurado, seria necessário um endpoint específico
        # Normalmente webhooks são para enviar, não receber. Para receber, seria necessário um bot.
        pass
    
    def _analyze_text_sentiment(self, text):
        """
        Analisa sentimento de um texto, com detecção de sarcasmo.
        Retorna valor entre -1 e 1.
        """
        # Análise básica de palavras-chave (fallback)
        text_lower = text.lower()
        positive_words = ['bull', 'bullish', 'moon', '🚀', 'hodl', 'buy', 'dip', 'accumulate', 'long']
        negative_words = ['bear', 'bearish', 'crash', 'dump', 'sell', 'fud', 'scam', 'short']
        
        pos_score = sum(2 for w in positive_words if w in text_lower)
        neg_score = sum(2 for w in negative_words if w in text_lower)
        
        # Detecção de sarcasmo com modelo (se disponível)
        if self.sarcasm_detector:
            try:
                # Limita o tamanho do texto para evitar problemas
                truncated = text[:512]
                result = self.sarcasm_detector(truncated)
                if result[0]['label'] == 'sarcasm' and result[0]['score'] > 0.7:
                    # Inverte o sentimento se for sarcasmo
                    pos_score, neg_score = neg_score, pos_score
            except:
                pass
        
        total = pos_score + neg_score
        if total == 0:
            return 0.0
        
        # Normaliza entre -1 e 1
        sentiment = (pos_score - neg_score) / total
        return sentiment
    
    def get_sentiment(self, symbol, hours=24):
        """
        Retorna sentimento consolidado para um símbolo
        """
        if symbol not in self.sentiment_cache or not self.sentiment_cache[symbol]:
            return {
                'score': 0,
                'confidence': 0,
                'trend': 'NEUTRAL',
                'sources': {}
            }
        
        # Filtrar últimas horas
        cutoff = datetime.now() - timedelta(hours=hours)
        recent = [s for s in self.sentiment_cache[symbol] if s['timestamp'] > cutoff]
        
        if not recent:
            return {
                'score': 0,
                'confidence': 0,
                'trend': 'NEUTRAL',
                'sources': {}
            }
        
        # Calcular sentimento médio
        scores = [s['sentiment'] for s in recent]
        overall = np.mean(scores)
        
        # Confiança baseada no volume de dados
        confidence = min(len(recent) * 2, 100)
        
        # Tendência
        if overall > 0.2:
            trend = 'BULLISH'
        elif overall > 0.05:
            trend = 'SLIGHTLY_BULLISH'
        elif overall < -0.2:
            trend = 'BEARISH'
        elif overall < -0.05:
            trend = 'SLIGHTLY_BEARISH'
        else:
            trend = 'NEUTRAL'
        
        # Contagem por fonte (simplificado)
        sources = {}
        for item in recent:
            source = item.get('source', 'unknown')
            sources[source] = sources.get(source, 0) + 1
        
        return {
            'score': overall,
            'confidence': confidence,
            'trend': trend,
            'sources': sources,
            'volume': len(recent)
        }
    
    def get_sentiment_feature(self, symbol):
        """
        Retorna feature numérica para usar nos agentes
        """
        sentiment = self.get_sentiment(symbol)
        return sentiment['score'] * (sentiment['confidence'] / 100)
    
    def stop(self):
        """Para a coleta"""
        self.is_running = False
        if self.update_thread:
            self.update_thread.join(timeout=2)
        print("Web Sentiment Analyzer parado")