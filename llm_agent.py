import requests
import json
import time
from datetime import datetime
import numpy as np
import os

class ClaudeOpusAgent:
    """
    Agente LLM usando Claude Opus 4.6 para análise macro e fundamentalista.
    Integra-se ao sistema multi-agente como um "analista sênior".
    """
    def __init__(self, api_key=None, model="claude-opus-4-6"):
        self.api_key = api_key or os.getenv('ANTHROPIC_API_KEY', '')
        self.model = model
        self.cache = {}
        self.last_call = {}
        self.daily_limit = 100  # limite para não estourar custo
        self.calls_today = 0
        self.last_reset = datetime.now().date()

        # Preços (aproximados)
        self.input_price_per_mtok = 5.0   # $5 por milhão de tokens
        self.output_price_per_mtok = 25.0 # $25 por milhão de tokens

        if self.api_key:
            print(f"✅ Claude Opus 4.6 configurado (modelo: {self.model})")
        else:
            print("⚠️ Claude Opus 4.6 não configurado (sem API key)")

    def _check_limit(self):
        """Verifica limite diário de chamadas."""
        today = datetime.now().date()
        if today != self.last_reset:
            self.calls_today = 0
            self.last_reset = today
        return self.calls_today < self.daily_limit

    def analyze_symbol(self, symbol, price_data=None, news_headlines=None, context=""):
        """
        Analisa um símbolo usando Claude Opus.
        Retorna: dict com análise, sentimento, confiança.
        """
        if not self.api_key:
            return self._fallback_analysis(symbol)

        if not self._check_limit():
            print(f"⚠️ Limite diário de {self.daily_limit} chamadas excedido")
            return self._fallback_analysis(symbol)

        # Construir prompt
        prompt = self._build_prompt(symbol, price_data, news_headlines, context)

        # Chamar API
        try:
            response = self._call_claude(prompt)
            self.calls_today += 1

            # Parse da resposta
            analysis = self._parse_response(response)
            return analysis

        except Exception as e:
            print(f"⚠️ Erro na chamada Claude: {e}")
            return self._fallback_analysis(symbol)

    def _build_prompt(self, symbol, price_data, news_headlines, context):
        """Constrói prompt estruturado para o Claude."""
        prompt = f"""Você é um analista financeiro sênior especializado em criptomoedas.
Analise o ativo {symbol} para trading de curto prazo (próximos 1-5 minutos).

"""

        if price_data:
            prompt += f"DADOS DE PREÇO (últimos candles):\n{price_data}\n\n"

        if news_headlines:
            prompt += f"NOTÍCIAS RECENTES:\n{news_headlines}\n\n"

        if context:
            prompt += f"CONTEXTO ADICIONAL:\n{context}\n\n"

        prompt += """Com base nos dados fornecidos, responda APENAS com um JSON no seguinte formato:
{
    "sentiment": float (entre -1 e 1, onde -1=extremamente baixista, 1=extremamente altista),
    "confidence": float (entre 0 e 1, confiança na análise),
    "directional_bias": "CALL" ou "PUT" ou "NEUTRAL",
    "reasoning": "breve explicação (máx 100 caracteres)",
    "risk_factors": ["fator1", "fator2"],
    "timeframe_horizon": "curto" ou "muito curto"
}

Não inclua nenhum texto além do JSON.
"""
        return prompt

    def _call_claude(self, prompt):
        """Faz a chamada HTTP para a API da Anthropic."""
        headers = {
            "x-api-key": self.api_key,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json"
        }

        # Claude Opus 4.6 suporta adaptive thinking [citation:1]
        data = {
            "model": self.model,
            "max_tokens": 300,
            "messages": [
                {"role": "user", "content": prompt}
            ],
            "thinking": {"type": "adaptive"},  # adaptive thinking
            "temperature": 0.1
        }

        response = requests.post(
            "https://api.anthropic.com/v1/messages",
            headers=headers,
            json=data,
            timeout=30
        )

        if response.status_code == 200:
            return response.json()
        else:
            raise Exception(f"API error {response.status_code}: {response.text}")

    def _parse_response(self, response):
        """Extrai o JSON da resposta do Claude."""
        try:
            content = response['content'][0]['text']
            # Encontrar JSON entre ```json ... ``` ou diretamente
            import re
            json_match = re.search(r'```json\n(.*?)\n```', content, re.DOTALL)
            if json_match:
                json_str = json_match.group(1)
            else:
                # tentar parse direto
                json_str = content

            result = json.loads(json_str)
            return {
                'sentiment': result.get('sentiment', 0),
                'confidence': result.get('confidence', 0.5),
                'direction': result.get('directional_bias', 'NEUTRAL'),
                'reasoning': result.get('reasoning', ''),
                'risk_factors': result.get('risk_factors', []),
                'source': 'claude'
            }
        except Exception as e:
            print(f"Erro parse: {e}")
            return self._fallback_analysis("")

    def _fallback_analysis(self, symbol):
        """Fallback quando API não disponível."""
        return {
            'sentiment': 0.0,
            'confidence': 0.3,
            'direction': 'NEUTRAL',
            'reasoning': 'fallback',
            'risk_factors': [],
            'source': 'fallback'
        }

    def get_market_context(self, symbols, df_dict):
        """
        Obtém contexto macro para múltiplos símbolos.
        Útil para o agente de risco.
        """
        # Pega preços atuais
        prices = {}
        for symbol in symbols:
            if symbol in df_dict and df_dict[symbol] is not None:
                df = df_dict[symbol]
                if len(df) > 0:
                    prices[symbol] = df['close'].iloc[-1]

        context = f"Preços atuais: {prices}\n"
        # Pode adicionar mais informações macro
        return context