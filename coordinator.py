# coordinator.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class MultiAgentCoordinator(nn.Module):
    """
    Módulo de atenção que combina as opiniões dos agentes com o contexto de mercado.
    Saída: vetor de features ponderadas (mesma dimensão da entrada de opiniões)
    """
    def __init__(self, num_agents, agent_feat_dim=2, context_dim=3, hidden_dim=64):
        """
        num_agents: número de agentes
        agent_feat_dim: cada agente contribui com (score, confiança) → 2
        context_dim: dimensão das features globais (volatilidade, spread, sentimento) → 3
        """
        super().__init__()
        self.num_agents = num_agents
        self.agent_feat_dim = agent_feat_dim
        self.context_dim = context_dim

        # Projeção do contexto para gerar os pesos de atenção
        self.context_proj = nn.Sequential(
            nn.Linear(context_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, num_agents)  # um peso por agente
        )

        # Camada para combinar as features após atenção (opcional)
        self.combine = nn.Linear(num_agents * agent_feat_dim, num_agents * agent_feat_dim)

    def forward(self, agent_features, context):
        """
        agent_features: tensor (batch, num_agents * agent_feat_dim) – opiniões concatenadas
        context: tensor (batch, context_dim) – contexto global
        Retorna: tensor (batch, num_agents * agent_feat_dim) – features ponderadas
        """
        batch_size = agent_features.shape[0]
        # Separa as features por agente
        agent_feats = agent_features.view(batch_size, self.num_agents, self.agent_feat_dim)

        # Calcula pesos de atenção a partir do contexto
        attn_weights = self.context_proj(context)  # (batch, num_agents)
        attn_weights = F.softmax(attn_weights, dim=-1)  # normaliza

        # Aplica atenção: multiplica cada feature do agente pelo seu peso
        # Expande os pesos para multiplicar cada uma das 2 features
        attn_weights_exp = attn_weights.unsqueeze(-1).expand(-1, -1, self.agent_feat_dim)
        weighted_feats = agent_feats * attn_weights_exp

        # Reorganiza para vetor plano
        weighted_flat = weighted_feats.reshape(batch_size, -1)

        # Passa por uma camada linear opcional
        output = self.combine(weighted_flat)
        return output

    def get_attention_weights(self, context):
        """Retorna os pesos de atenção para um contexto (útil para debug)"""
        with torch.no_grad():
            attn = self.context_proj(context)
            attn = F.softmax(attn, dim=-1)
        return attn.cpu().numpy()