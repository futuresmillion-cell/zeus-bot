# shashguru_explainer.py
import requests
import json
import logging
import numpy as np
from agent_base import Agent

logger = logging.getLogger(__name__)

class ShashGuruExplainer(Agent):
    """
    Explicador estratégico inspirado no ShashGuru.
    Combina dados do mercado e opiniões dos agentes para gerar explicações detalhadas.
    """
    def __init__(self, name="ShashGuru", weight=0.0, ollama_url="http://localhost:11434", model="llama3.1:8b"):
        super().__init__(name, weight)
        self.ollama_url = ollama_url
        self.model = model
        self.prompt_template = """
Você é um trader especialista explicando decisões de trading, como um comentarista profissional.

CONTEXTO DO MERCADO:
- Símbolo: {symbol}
- Preço atual: {current_price:.2f}
- Volatilidade: {volatility:.2%}
- Spread: {spread:.2f}
- Sentimento: {sentiment:.2f}

OPINIÕES DOS AGENTES ESPECIALISTAS:
{agent_signals}

DECISÃO FINAL: {final_decision}
CONFIANÇA: {confidence:.1f}%

Com base nessas informações, gere uma explicação de trading detalhada e profissional (3-5 frases) que:
1. Identifique os principais fatores técnicos que influenciaram a decisão
2. Contextualize com o cenário atual do mercado
3. Dê uma perspectiva sobre os próximos passos esperados

A explicação deve soar natural, como se fosse dada por um trader experiente em uma sala de operações.
"""
        self.is_available = self._check_ollama()
    
    def _check_ollama(self):
        """Verifica disponibilidade do Ollama."""
        try:
            response = requests.get(f"{self.ollama_url}/api/tags", timeout=2)
            if response.status_code == 200:
                models = response.json().get('models', [])
                for m in models:
                    if self.model in m['name']:
                        logger.info(f"Modelo {self.model} encontrado")
                        return True
                logger.warning(f"Modelo {self.model} não encontrado")
                return False
            return False
        except Exception as e:
            logger.warning(f"Ollama não disponível: {e}")
            return False
    
    def generate_explanation(self, symbol, df, ob_data, agent_scores, final_decision, confidence):
        """
        Gera explicação estratégica.
        """
        if not self.is_available:
            return "Explicação não disponível (LLM offline)."
        
        # Extrair contexto
        current_price = df['close'].iloc[-1] if df is not None else 0
        volatility = 0.0
        spread = 0.0
        sentiment = 0.0
        
        if df is not None and len(df) > 20:
            closes = df['close'].values[-20:]
            returns = np.diff(closes) / (closes[:-1] + 1e-8)
            volatility = np.std(returns)
        
        if ob_data:
            data = ob_data.get('data', ob_data)
            spread = data.get('spread_pct', 0.0)
            sentiment = data.get('ofi', 0.0)  # simplificação
        
        # Filtrar agentes com opinião relevante
        relevant = []
        for name, (score, conf) in agent_scores.items():
            if name in ["Memory", "Explainer", "ShashGuru"]:
                continue
            if score != 0 and conf > 0:
                direction = "CALL" if score > 0 else "PUT" if score < 0 else "NEUTRO"
                relevant.append(f"- {name}: {direction} (confiança {conf:.0%})")
        
        agent_signals = "\n".join(relevant) if relevant else "Nenhum agente com sinal forte"
        
        prompt = self.prompt_template.format(
            symbol=symbol,
            current_price=current_price,
            volatility=volatility,
            spread=spread,
            sentiment=sentiment,
            agent_signals=agent_signals,
            final_decision=final_decision,
            confidence=confidence
        )
        
        try:
            response = requests.post(
                f"{self.ollama_url}/api/generate",
                json={"model": self.model, "prompt": prompt, "stream": False, "temperature": 0.3},
                timeout=15
            )
            if response.status_code == 200:
                result = response.json()
                return result.get('response', '').strip()
            else:
                logger.error(f"Erro no Ollama: {response.status_code}")
                return "Erro ao gerar explicação."
        except Exception as e:
            logger.error(f"Erro ao chamar Ollama: {e}")
            return "Erro na geração de explicação."
    
    def analyze(self, symbol, df, ob_data, **kwargs):
        # Não gera opinião direcional
        return 'HOLD', 0.0, "Agente de explicação"