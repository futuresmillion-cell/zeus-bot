# rl_agent_advanced.py (PPO com suporte a Transformer Policy)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
import random
import logging
import os

logger = logging.getLogger(__name__)

class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-np.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:x.size(0), :]

class TransformerPolicyNetwork(nn.Module):
    """Política baseada em Transformer para PPO."""
    def __init__(self, input_dim, action_dim=3, d_model=128, nhead=8, num_layers=4, dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                    dim_feedforward=dim_feedforward,
                                                    dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.fc_actor = nn.Linear(d_model, action_dim)
        self.fc_critic = nn.Linear(d_model, 1)
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden=None, dropout_active=True):
        # x: (batch, seq_len, input_dim)
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        if dropout_active:
            x = self.dropout(x)
        x = self.transformer_encoder(x)
        last_out = x[:, -1, :]
        action_logits = self.fc_actor(last_out)
        action_probs = self.softmax(action_logits)
        state_value = self.fc_critic(last_out)
        return action_probs, state_value, None

class LSTMPolicyNetwork(nn.Module):
    """Política LSTM para PPO (base)."""
    def __init__(self, input_dim, action_dim=3, hidden_dim=128, lstm_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_dim, hidden_dim, lstm_layers, batch_first=True, dropout=dropout)
        self.fc_actor = nn.Linear(hidden_dim, action_dim)
        self.fc_critic = nn.Linear(hidden_dim, 1)
        self.softmax = nn.Softmax(dim=-1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, hidden=None, dropout_active=True):
        if dropout_active:
            self.lstm.dropout = self.lstm.dropout
        else:
            self.lstm.dropout = 0
        lstm_out, hidden = self.lstm(x, hidden)
        last_out = lstm_out[:, -1, :]
        if dropout_active:
            last_out = self.dropout(last_out)
        action_logits = self.fc_actor(last_out)
        action_probs = self.softmax(action_logits)
        state_value = self.fc_critic(last_out)
        return action_probs, state_value, hidden

class PPOAgentWithCoordinator:
    """
    Agente PPO que integra um coordenador de atenção multi‑agente,
    com penalidade KL e Monte Carlo Dropout para estimativa de incerteza.
    Agora suporta escolha entre LSTM e Transformer.
    """
    def __init__(self, input_dim, action_dim, seq_len, coordinator,
                 candle_len, ob_len, agent_len, global_len,
                 lr=1e-4, gamma=0.99, lam=0.95, clip_epsilon=0.2,
                 epochs=10, batch_size=64, entropy_coef=0.01, value_coef=0.5,
                 kl_coef=0.01, mc_dropout_samples=10,
                 policy_type='lstm',  # 'lstm' ou 'transformer'
                 d_model=128, nhead=8, transformer_layers=4):
        self.input_dim = input_dim
        self.action_dim = action_dim
        self.seq_len = seq_len
        self.gamma = gamma
        self.lam = lam
        self.clip_epsilon = clip_epsilon
        self.epochs = epochs
        self.batch_size = batch_size
        self.entropy_coef = entropy_coef
        self.value_coef = value_coef
        self.kl_coef = kl_coef
        self.mc_dropout_samples = mc_dropout_samples

        self.candle_len = candle_len
        self.ob_len = ob_len
        self.agent_len = agent_len
        self.global_len = global_len

        self.coordinator = coordinator

        # Escolher a política
        if policy_type == 'transformer':
            self.policy = TransformerPolicyNetwork(
                input_dim, action_dim,
                d_model=d_model, nhead=nhead, num_layers=transformer_layers
            )
            logger.info(f"Usando Transformer Policy com d_model={d_model}, nhead={nhead}, layers={transformer_layers}")
        else:
            self.policy = LSTMPolicyNetwork(input_dim, action_dim)
            logger.info("Usando LSTM Policy")

        self.optimizer = optim.Adam(
            list(self.policy.parameters()) + list(self.coordinator.parameters()),
            lr=lr
        )

        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.next_states = []
        self.dones = []
        self.values = []
        self.old_probs = []
        self.td_errors = []

        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.policy.to(self.device)
        self.coordinator.to(self.device)

    def _apply_coordinator(self, state_seq):
        batch_size, seq_len, _ = state_seq.shape

        candle_part = state_seq[:, :, :self.candle_len]
        ob_part = state_seq[:, :, self.candle_len:self.candle_len+self.ob_len]
        agent_part = state_seq[:, :, self.candle_len+self.ob_len:self.candle_len+self.ob_len+self.agent_len]
        global_part = state_seq[:, :, -self.global_len:]

        new_agent_parts = []
        for t in range(seq_len):
            agent_t = agent_part[:, t, :]
            global_t = global_part[:, t, :]
            weighted_agent = self.coordinator(agent_t, global_t)
            new_agent_parts.append(weighted_agent.unsqueeze(1))

        new_agent_part = torch.cat(new_agent_parts, dim=1)
        new_state = torch.cat([candle_part, ob_part, new_agent_part, global_part], dim=-1)
        return new_state

    def get_action(self, state_seq, use_mc_dropout=False):
        if state_seq.ndim == 2:
            state_seq = np.expand_dims(state_seq, axis=0)

        state_tensor = torch.FloatTensor(state_seq).to(self.device)
        state_tensor = self._apply_coordinator(state_tensor)

        if use_mc_dropout:
            probs_list = []
            for _ in range(self.mc_dropout_samples):
                with torch.no_grad():
                    probs, _, _ = self.policy(state_tensor, dropout_active=True)
                    probs_list.append(probs.cpu().numpy())
            probs_mean = np.mean(probs_list, axis=0)
            probs_std = np.std(probs_list, axis=0)
            action = np.random.choice(self.action_dim, p=probs_mean[0])
            log_prob = np.log(probs_mean[0][action] + 1e-10)
            return action, log_prob, None, probs_mean[0], probs_std[0]
        else:
            with torch.no_grad():
                probs, value, hidden = self.policy(state_tensor, dropout_active=False)
                dist = torch.distributions.Categorical(probs)
                action = dist.sample()
                log_prob = dist.log_prob(action)
            return action.item(), log_prob.item(), hidden, probs.squeeze().cpu().numpy(), None

    def get_value(self, state_seq, hidden=None):
        if state_seq.ndim == 2:
            state_seq = np.expand_dims(state_seq, axis=0)
        state_tensor = torch.FloatTensor(state_seq).to(self.device)
        state_tensor = self._apply_coordinator(state_tensor)
        with torch.no_grad():
            _, value, _ = self.policy(state_tensor, hidden, dropout_active=False)
        return value.item()

    def compute_td_error(self, state, reward, next_state, done):
        state_t = torch.FloatTensor(state).unsqueeze(0).to(self.device)
        next_state_t = torch.FloatTensor(next_state).unsqueeze(0).to(self.device)
        state_t = self._apply_coordinator(state_t)
        next_state_t = self._apply_coordinator(next_state_t)
        with torch.no_grad():
            _, value, _ = self.policy(state_t, dropout_active=False)
            _, next_value, _ = self.policy(next_state_t, dropout_active=False)
        target = reward + self.gamma * next_value * (1 - done)
        td_error = target - value
        return td_error.item()

    def store_transition(self, state, action, log_prob, reward, next_state, done, value, old_probs, td_error):
        self.states.append(state)
        self.actions.append(action)
        self.log_probs.append(log_prob)
        self.rewards.append(reward)
        self.next_states.append(next_state)
        self.dones.append(done)
        self.values.append(value)
        self.old_probs.append(old_probs)
        self.td_errors.append(td_error)

    def _compute_gae(self, rewards, values, dones, next_value):
        advantages = []
        gae = 0
        values = values + [next_value]
        for t in reversed(range(len(rewards))):
            delta = rewards[t] + self.gamma * values[t+1] * (1 - dones[t]) - values[t]
            gae = delta + self.gamma * self.lam * (1 - dones[t]) * gae
            advantages.insert(0, gae)
        returns = [adv + val for adv, val in zip(advantages, values[:-1])]
        return advantages, returns

    def update(self):
        if len(self.states) < self.batch_size:
            return None

        states = np.array(self.states)
        actions = np.array(self.actions)
        old_log_probs = np.array(self.log_probs)
        rewards = np.array(self.rewards)
        next_states = np.array(self.next_states)
        dones = np.array(self.dones)
        values = np.array(self.values)
        old_probs = np.array(self.old_probs)

        td_errors_clean = []
        for e in self.td_errors:
            if isinstance(e, torch.Tensor):
                td_errors_clean.append(e.detach().cpu().item())
            else:
                td_errors_clean.append(float(e))
        td_errors_np = np.array(td_errors_clean, dtype=np.float32)

        with torch.no_grad():
            last_state_t = torch.FloatTensor(next_states[-1]).unsqueeze(0).to(self.device)
            last_state_t = self._apply_coordinator(last_state_t)
            _, last_value, _ = self.policy(last_state_t, dropout_active=False)
            last_value = last_value.item()

        advantages, returns = self._compute_gae(rewards, values.tolist(), dones, last_value)
        advantages = np.array(advantages)
        returns = np.array(returns)
        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        probs = np.abs(td_errors_np) + 1e-6
        probs /= probs.sum()
        if not isinstance(probs, np.ndarray):
            probs = np.array(probs)
        probs = probs.flatten()

        dataset_size = len(states)
        indices = np.arange(dataset_size)

        total_loss = 0
        for _ in range(self.epochs):
            batch_idx = np.random.choice(indices, size=self.batch_size, p=probs, replace=True)
            batch_states = states[batch_idx]
            batch_actions = actions[batch_idx]
            batch_old_log_probs = old_log_probs[batch_idx]
            batch_returns = returns[batch_idx]
            batch_advantages = advantages[batch_idx]
            batch_old_probs = old_probs[batch_idx]

            state_t = torch.FloatTensor(batch_states).to(self.device)
            action_t = torch.LongTensor(batch_actions).to(self.device)
            old_log_prob_t = torch.FloatTensor(batch_old_log_probs).to(self.device)
            return_t = torch.FloatTensor(batch_returns).to(self.device)
            advantage_t = torch.FloatTensor(batch_advantages).to(self.device)
            old_probs_t = torch.FloatTensor(batch_old_probs).to(self.device)

            state_t = self._apply_coordinator(state_t)

            policy_probs, values_pred, _ = self.policy(state_t, dropout_active=False)
            values_pred = values_pred.squeeze()

            dist = torch.distributions.Categorical(policy_probs)
            log_probs = dist.log_prob(action_t)
            entropy = dist.entropy().mean()

            ratio = torch.exp(log_probs - old_log_prob_t)

            surr1 = ratio * advantage_t
            surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * advantage_t
            actor_loss = -torch.min(surr1, surr2).mean()

            kl = (old_log_prob_t - log_probs).mean()
            actor_loss += self.kl_coef * kl

            critic_loss = nn.MSELoss()(values_pred, return_t)
            entropy_loss = -entropy * self.entropy_coef

            loss = actor_loss + self.value_coef * critic_loss + entropy_loss

            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(), max_norm=0.5)
            torch.nn.utils.clip_grad_norm_(self.coordinator.parameters(), max_norm=0.5)
            self.optimizer.step()

            total_loss += loss.item()

        self.states = []
        self.actions = []
        self.log_probs = []
        self.rewards = []
        self.next_states = []
        self.dones = []
        self.values = []
        self.old_probs = []
        self.td_errors = []

        return total_loss / self.epochs

    def save(self, path="models/ppo_agent.pth"):
        torch.save({
            'policy': self.policy.state_dict(),
            'coordinator': self.coordinator.state_dict(),
            'optimizer': self.optimizer.state_dict()
        }, path)
        logger.info(f"Modelo PPO salvo em {path}")

    def load(self, path="models/ppo_agent.pth"):
        if not os.path.exists(path):
            logger.warning(f"Arquivo {path} não encontrado. Usando pesos aleatórios.")
            return
        checkpoint = torch.load(path, map_location=self.device)
        self.policy.load_state_dict(checkpoint['policy'])
        self.coordinator.load_state_dict(checkpoint['coordinator'])
        self.optimizer.load_state_dict(checkpoint['optimizer'])
        logger.info(f"Modelo PPO carregado de {path}")