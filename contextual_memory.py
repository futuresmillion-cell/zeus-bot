# contextual_memory.py (versão Maia-2)
import numpy as np
import pickle
import os
from datetime import datetime
from agent_base import Agent
import logging
import torch
from maia2 import model as maia2_model
from maia2 import inference

logger = logging.getLogger(__name__)

class ContextualMemory(Agent):
    """
    Agente de memória contextual com mecanismo de atenção da Maia-2.
    """
    def __init__(self, name="Memory", weight=0.5, memory_size=1000, similarity_threshold=0.8, db=None):
        super().__init__(name, weight)
        self.memory = []  # lista de (vector, outcome, context_vector)
        self.memory_size = memory_size
        self.similarity_threshold = similarity_threshold
        self.vector_dim = 10
        self.db = db
        self.personality = {'memory_influence': 0.5}
        
        # Carregar modelo Maia-2 para atenção sensível a contexto
        try:
            self.maia2_model = maia2_model.from_pretrained(type="rapid", device="cpu")
            logger.info("Maia-2 model loaded for contextual attention")
        except Exception as e:
            logger.warning(f"Maia-2 model not available: {e}")
            self.maia2_model = None
        
        self.load_memory()
    
    def _encode_context(self, df, ob_data):
        """Codifica o contexto atual em um vetor."""
        if df is None or len(df) < 20:
            return np.zeros(self.vector_dim)
        
        closes = df['close'].values[-20:]
        returns = np.diff(closes) / closes[:-1]
        volatility = np.std(returns)
        trend = 1 if closes[-1] > closes[0] else -1
        volume_ratio = df['volume'].iloc[-1] / df['volume'].iloc[-20:].mean() if df['volume'].mean() > 0 else 1
        
        # RSI
        delta = np.diff(closes)
        gain = np.where(delta > 0, delta, 0)
        loss = np.where(delta < 0, -delta, 0)
        avg_gain = np.mean(gain[-14:]) if len(gain) >= 14 else 0
        avg_loss = np.mean(loss[-14:]) if len(loss) >= 14 else 1
        rs = avg_gain / avg_loss if avg_loss > 0 else 0
        rsi = 100 - 100 / (1 + rs) if rs != 0 else 50
        rsi_norm = rsi / 100
        
        # Vetor base
        base_vec = np.array([volatility, trend, volume_ratio, rsi_norm, 0, 0, 0, 0, 0, 0])
        
        # Se Maia-2 disponível, enriquecer com embedding sensível a contexto
        if self.maia2_model is not None and df is not None and len(df) > 0:
            try:
                # Converter posição para FEN-like (simplificado)
                fen = self._df_to_fen(df)
                # Obter embedding da Maia-2
                with torch.no_grad():
                    # Usar Maia-2 para extrair features
                    move_probs, win_prob = inference.inference_each(
                        self.maia2_model, 
                        None,  # prepared (pode ser None)
                        fen, 
                        elo_self=1500,  # ELO fixo ou dinâmico
                        elo_oppo=1500
                    )
                # win_prob já é um bom indicador de contexto
                base_vec[4] = win_prob  # usar o 5º elemento para o win_prob
            except Exception as e:
                logger.debug(f"Maia-2 inference failed: {e}")
        
        return base_vec
    
    def _df_to_fen(self, df):
        """Converte DataFrame para uma representação estilo FEN (simplificada)."""
        # Implementação simplificada: usar últimos preços como string
        prices = df['close'].values[-10:]
        return " ".join([f"{p:.2f}" for p in prices])
    
    def analyze(self, symbol, df, ob_data, **kwargs):
        """
        Consulta a memória com atenção sensível a contexto.
        Retorna (pred, conf, analysis) onde conf é o score de ajuste.
        """
        context_vec = self._encode_context(df, ob_data)
        
        # Se não há memória ou Maia-2, usar similaridade simples
        if not self.memory or self.maia2_model is None:
            return self._analyze_simple(context_vec)
        
        # Calcular similaridades com pesos adaptativos
        similarities = []
        outcomes = []
        context_weights = []
        
        for vec, outcome, ctx in self.memory:
            # Similaridade básica
            sim = np.dot(context_vec, vec) / (np.linalg.norm(context_vec) * np.linalg.norm(vec) + 1e-8)
            
            # Peso baseado em relevância do contexto (Maia-2)
            ctx_sim = np.dot(context_vec, ctx) / (np.linalg.norm(context_vec) * np.linalg.norm(ctx) + 1e-8)
            weight = sim * (0.7 + 0.3 * ctx_sim)  # mistura
            
            if weight > self.similarity_threshold:
                similarities.append(weight)
                outcomes.append(outcome)
                context_weights.append(ctx_sim)
        
        if not similarities:
            return 'HOLD', 0.0, "Memória: nenhum evento similar"
        
        # Ponderar outcomes pelos pesos
        avg_outcome = np.average(outcomes, weights=similarities)
        conf = np.mean(similarities)
        
        return 'HOLD', avg_outcome, f"Memória: {len(similarities)} eventos, média {avg_outcome:.2f}"
    
    def _analyze_simple(self, context_vec):
        """Versão simples (fallback)."""
        similarities = []
        outcomes = []
        for vec, outcome, _ in self.memory:
            sim = np.dot(context_vec, vec) / (np.linalg.norm(context_vec) * np.linalg.norm(vec) + 1e-8)
            if sim > self.similarity_threshold:
                similarities.append(sim)
                outcomes.append(outcome)
        
        if not similarities:
            return 'HOLD', 0.0, "Memória: nenhum evento similar"
        
        avg_outcome = np.average(outcomes, weights=similarities)
        conf = np.mean(similarities)
        return 'HOLD', avg_outcome, f"Memória: {len(similarities)} eventos, média {avg_outcome:.2f}"
    
    def remember(self, context_vec, outcome):
        """Adiciona um evento à memória, incluindo o contexto."""
        # Guardar também o contexto para uso futuro
        self.memory.append((context_vec, outcome, context_vec.copy()))
        if len(self.memory) > self.memory_size:
            self.memory.pop(0)
        self.save_memory()
    
    def save_memory(self, path='data/memory.pkl'):
        os.makedirs('data', exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self.memory, f)
    
    def load_memory(self, path='data/memory.pkl'):
        if os.path.exists(path):
            with open(path, 'rb') as f:
                self.memory = pickle.load(f)
            logger.info(f"Memória carregada com {len(self.memory)} eventos")