# memory_agent.py
import numpy as np
from datetime import datetime, timedelta
import logging
from agent_base import Agent

logger = logging.getLogger(__name__)

class MemoryAgent(Agent):
    """
    Agente responsável por armazenar memórias de trades e ajustar a personalidade
    com base na performance recente.
    """
    def __init__(self, name="Memory", weight=0.0, db=None):
        super().__init__(name, weight)
        self.db = db
        # Personalidade inicial (pode ser ajustada com o tempo)
        self.personality = {
            'risk_aversion': 0.3,        # 0 = nenhuma aversão, 1 = extremamente avesso
            'confidence_bias': 0.5,       # 0 = subconfiante, 1 = superconfiante
            'memory_influence': 0.5,      # quanto as memórias afetam a confiança
        }

    def add_memory(self, memory_type, content, importance=0.5):
        """
        Adiciona uma memória ao banco de dados.
        memory_type: 'trade', 'news', etc.
        content: dicionário com informações
        importance: 0 a 1
        """
        if self.db is None:
            return
        try:
            # Salvar no banco em uma tabela de memórias (vamos criar se não existir)
            self.db.save_memory({
                'timestamp': datetime.now().isoformat(),
                'type': memory_type,
                'content': content,
                'importance': importance
            })
        except Exception as e:
            logger.error(f"Erro ao salvar memória: {e}")

    def recall_relevant_memories(self, context, top_k=5):
        """
        Recupera memórias relevantes baseado no contexto atual.
        context: dicionário com chaves como 'symbol', 'action', 'volatility'
        top_k: número máximo de memórias
        Retorna lista de memórias (dicionários com 'content', 'importance', etc.)
        """
        if self.db is None:
            return []
        try:
            # Aqui podemos implementar uma busca mais sofisticada (similaridade, etc.)
            # Por simplicidade, vamos pegar as últimas memórias do símbolo
            memories = self.db.get_memories_by_symbol(context.get('symbol', ''), limit=top_k*2)
            # Filtrar por relevância (ex: mesmo tipo de ação)
            relevant = []
            for mem in memories:
                if mem['content'].get('prediction') == context.get('action'):
                    relevant.append(mem)
                if len(relevant) >= top_k:
                    break
            return relevant
        except Exception as e:
            logger.error(f"Erro ao recuperar memórias: {e}")
            return []

    def adjust_personality(self, performance_metrics):
        """
        Ajusta a personalidade com base nos resultados recentes.
        performance_metrics: dict com 'win_rate', 'avg_return', 'volatility'
        """
        win_rate = performance_metrics.get('win_rate', 0.5)
        avg_return = performance_metrics.get('avg_return', 0)
        volatility = performance_metrics.get('volatility', 0)

        # Se win rate alto, podemos aumentar a confiança e diminuir aversão a risco
        if win_rate > 0.6:
            self.personality['confidence_bias'] = min(1.0, self.personality['confidence_bias'] + 0.02)
            self.personality['risk_aversion'] = max(0.0, self.personality['risk_aversion'] - 0.01)
        elif win_rate < 0.4:
            self.personality['confidence_bias'] = max(0.0, self.personality['confidence_bias'] - 0.02)
            self.personality['risk_aversion'] = min(1.0, self.personality['risk_aversion'] + 0.01)

        # Se volatilidade alta, aumenta aversão a risco
        if volatility > 0.1:  # 10% de volatilidade
            self.personality['risk_aversion'] = min(1.0, self.personality['risk_aversion'] + 0.02)

        # Se retorno médio positivo, aumenta influência da memória
        if avg_return > 0:
            self.personality['memory_influence'] = min(1.0, self.personality['memory_influence'] + 0.01)
        else:
            self.personality['memory_influence'] = max(0.0, self.personality['memory_influence'] - 0.01)

        logger.debug(f"Personalidade ajustada: {self.personality}")

    def analyze(self, symbol, df, ob_data, **kwargs):
        # Este agente não gera sinais direcionais, apenas influencia a confiança
        return 'HOLD', 0.0, "Agente de memória"