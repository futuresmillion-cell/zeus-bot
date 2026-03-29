# allie_agent.py
import torch
import numpy as np
from agent_base import Agent
import logging
import os
import sys

# Adicionar o caminho da Allie ao path
sys.path.append(os.path.join(os.path.dirname(__file__), 'models/allie'))

from src.modeling.model import AllieModel
from src.evaluation.decode import adaptive_mcts_decode

logger = logging.getLogger(__name__)

class AllieAgent(Agent):
    """
    Agente baseado na Allie (CMU):
    - Allie-Policy: gera probabilidades de movimentos (CALL/PUT/HOLD)
    - Allie-Adaptive-Search: simula cenários futuros com MCTS adaptativo
    """
    def __init__(self, name="Allie", weight=1.0, model_path="models/allie/models/medium"):
        super().__init__(name, weight)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.model_path = model_path
        self._load_model()
        
        # Mapeamento: nosso estado do mercado -> representação estilo "tabuleiro"
        # Precisamos converter candles + order book em uma sequência de "movimentos"
        self.seq_len = 50  # número de "movimentos" (candles) que a Allie espera
        
    def _load_model(self):
        """Carrega o modelo Allie pré-treinado."""
        try:
            # Configuração do modelo (igual ao medium.yaml)
            config = {
                'n_layer': 24,
                'n_head': 16,
                'n_embd': 1024,
                'vocab_size': 4096,  # adaptado para nosso vocabulário
                'block_size': 512,
            }
            self.model = AllieModel(config)
            checkpoint = torch.load(os.path.join(self.model_path, 'pytorch_model.bin'))
            self.model.load_state_dict(checkpoint)
            self.model.to(self.device)
            self.model.eval()
            logger.info("Allie model loaded successfully")
        except Exception as e:
            logger.error(f"Failed to load Allie model: {e}")
            self.model = None
    
    def _encode_state(self, df, ob_data):
        """
        Codifica o estado atual do mercado em uma sequência de tokens.
        Returns:
            tokens: tensor (1, seq_len) de inteiros
        """
        # Implementar a codificação: candles + order book -> sequência de tokens
        # Por enquanto, usaremos uma versão simplificada
        closes = df['close'].values[-self.seq_len:]
        volumes = df['volume'].values[-self.seq_len:]
        
        # Normalizar e discretizar em 4096 categorias
        price_range = (closes.max() - closes.min())
        if price_range > 0:
            price_tokens = ((closes - closes.min()) / price_range * 4095).astype(int)
        else:
            price_tokens = np.zeros_like(closes, dtype=int)
        
        # Intercalar com tokens de volume
        tokens = []
        for p, v in zip(price_tokens, volumes):
            tokens.append(p)
            tokens.append(int(v) % 4096)  # simplificação
        
        # Garantir tamanho fixo
        if len(tokens) < self.seq_len:
            tokens = [0] * (self.seq_len - len(tokens)) + tokens
        else:
            tokens = tokens[-self.seq_len:]
        
        return torch.tensor(tokens, device=self.device).unsqueeze(0)
    
    def analyze(self, symbol, df, ob_data, **kwargs):
        """
        Retorna (pred, conf, analysis) baseado na Allie.
        """
        if self.model is None:
            return 'HOLD', 0.0, "Allie model not loaded"
        
        try:
            # Codificar estado
            tokens = self._encode_state(df, ob_data)
            
            # Forward pass (Allie-Policy)
            with torch.no_grad():
                logits = self.model(tokens)  # (1, seq_len, vocab_size)
                # Pegar o último token de saída
                probs = torch.softmax(logits[0, -1, :3], dim=-1)  # só CALL/PUT/HOLD
                
            # Converter para score
            call_prob = probs[2].item()
            put_prob = probs[0].item()
            hold_prob = probs[1].item()
            
            score = call_prob - put_prob
            conf = max(call_prob, put_prob, hold_prob)
            
            if score > 0.2:
                pred = 'CALL'
                conf = min(conf * 1.5, 0.95)
            elif score < -0.2:
                pred = 'PUT'
                conf = min(conf * 1.5, 0.95)
            else:
                pred = 'HOLD'
                conf = 0.0
                
            return pred, conf, f"Allie: CALL={call_prob:.2f}, PUT={put_prob:.2f}, HOLD={hold_prob:.2f}"
            
        except Exception as e:
            logger.error(f"Error in AllieAgent: {e}")
            return 'HOLD', 0.0, "Allie error"
    
    def adaptive_search(self, initial_state, time_budget_ms=1000):
        """
        Allie-Adaptive-Search: MCTS com tempo adaptativo.
        Usado para verificar a decisão antes da execução.
        Returns:
            bool: True se a ação original for confirmada
        """
        if self.model is None:
            return True
        
        try:
            # Configurar busca adaptativa
            result = adaptive_mcts_decode(
                model=self.model,
                initial_state=initial_state,
                time_budget=time_budget_ms,
                device=self.device
            )
            # result contém a árvore de busca e a melhor ação encontrada
            # Comparar com a ação original
            return result['best_action'] == self.last_action
        except Exception as e:
            logger.error(f"Adaptive search failed: {e}")
            return True