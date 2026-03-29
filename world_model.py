# world_model.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class MarketWorldModel(nn.Module):
    """
    Modelo de mundo que aprende a dinâmica do mercado.
    Inspirado no DreamerV3 e no DAFE Dreamer.
    """
    def __init__(self, state_dim, action_dim=3, hidden_dim=256, latent_dim=64):
        super().__init__()
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.latent_dim = latent_dim

        # Encoder: estado -> representação latente
        self.encoder = nn.Sequential(
            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, latent_dim)
        )

        # Transition model: (latente + ação) -> próximo latente
        self.transition = nn.GRUCell(latent_dim + action_dim, latent_dim)

        # Reward model: latente -> recompensa prevista
        self.reward = nn.Linear(latent_dim, 1)

        # Decoder: latente -> próximo estado (para visualização)
        self.decoder = nn.Linear(latent_dim, state_dim)

        self.optimizer = optim.Adam(self.parameters(), lr=1e-4)
        self.loss_fn = nn.MSELoss()

    def encode(self, state):
        return self.encoder(state)

    def forward(self, state, action, hidden=None):
        """
        state: tensor (batch, state_dim)
        action: tensor (batch,) com valores 0,1,2 (CALL, HOLD, PUT)
        hidden: tensor (batch, latent_dim) ou None
        Retorna: next_state_pred, reward_pred, next_hidden
        """
        z = self.encode(state)
        if hidden is None:
            hidden = torch.zeros_like(z)
        # Codificar ação como one-hot
        action_one_hot = torch.nn.functional.one_hot(action, num_classes=self.action_dim).float()
        z_action = torch.cat([z, action_one_hot], dim=-1)
        next_hidden = self.transition(z_action, hidden)
        reward_pred = self.reward(next_hidden)
        next_state_pred = self.decoder(next_hidden)
        return next_state_pred, reward_pred, next_hidden

    def train_step(self, state, action, reward, next_state):
        """
        state, next_state: numpy arrays (batch, state_dim)
        action: numpy array (batch,) inteiros
        reward: numpy array (batch,)
        """
        state_t = torch.FloatTensor(state)
        action_t = torch.LongTensor(action)
        reward_t = torch.FloatTensor(reward).unsqueeze(1)
        next_state_t = torch.FloatTensor(next_state)

        self.optimizer.zero_grad()

        # Forward
        z = self.encode(state_t)
        action_one_hot = torch.nn.functional.one_hot(action_t, num_classes=self.action_dim).float()
        z_action = torch.cat([z, action_one_hot], dim=-1)
        # Para simplificar, usamos hidden zero
        next_hidden = self.transition(z_action, torch.zeros_like(z))
        reward_pred = self.reward(next_hidden)
        next_state_pred = self.decoder(next_hidden)

        # Losses
        loss_reward = self.loss_fn(reward_pred, reward_t)
        loss_state = self.loss_fn(next_state_pred, next_state_t)
        loss = loss_reward + loss_state

        loss.backward()
        self.optimizer.step()

        return loss.item()

    def imagine_step(self, state, action, hidden):
        """
        Usado durante a imaginação.
        state, hidden: tensores (1, state_dim) e (1, latent_dim)
        action: inteiro
        Retorna: next_state_pred, reward_pred, next_hidden
        """
        with torch.no_grad():
            z = self.encode(state)
            action_one_hot = torch.nn.functional.one_hot(torch.tensor([action]), num_classes=self.action_dim).float()
            z_action = torch.cat([z, action_one_hot], dim=-1)
            next_hidden = self.transition(z_action, hidden)
            reward_pred = self.reward(next_hidden)
            next_state_pred = self.decoder(next_hidden)
        return next_state_pred, reward_pred.item(), next_hidden