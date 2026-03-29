# gnn_model.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import GATConv
from torch_geometric.data import Data
import numpy as np
import os

class GNNTrader(nn.Module):
    """
    Graph Attention Network para aprender relações entre ativos.
    Cada nó = um par (BTC, ETH, etc.). Features = indicadores técnicos + OFI.
    Saída: (num_nodes, 3) – probabilidades para cada nó.
    """
    def __init__(self, in_channels=16, hidden_channels=64, out_channels=3):
        super().__init__()
        self.conv1 = GATConv(in_channels, hidden_channels, heads=4, concat=True)
        self.conv2 = GATConv(hidden_channels * 4, hidden_channels, heads=4, concat=True)
        self.conv3 = GATConv(hidden_channels * 4, hidden_channels, heads=1, concat=False)
        self.lin = nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index, batch=None):
        # batch não será usado, mantemos para compatibilidade
        x = F.elu(self.conv1(x, edge_index))
        x = F.elu(self.conv2(x, edge_index))
        x = F.elu(self.conv3(x, edge_index))
        # Agora x tem shape (num_nodes, hidden_channels)
        x = self.lin(x)  # shape (num_nodes, out_channels)
        return F.softmax(x, dim=-1)

class GNNModel:
    def __init__(self, symbols, model_path="models/gnn.pth"):
        self.symbols = symbols
        self.model_path = model_path
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = None
        self.optimizer = None
        self.criterion = nn.CrossEntropyLoss()

    def build_graph(self, features_dict):
        """
        Constrói o grafo a partir das features de cada símbolo.
        features_dict: { 'BTCUSDT': [rsi, macd, volume_ratio, ofi, ...], ... }
        Retorna x, edge_index.
        """
        node_features = []
        for sym in self.symbols:
            if sym in features_dict:
                feat = features_dict[sym]
                # Garantir que a lista tenha exatamente 16 elementos
                if len(feat) != 16:
                    # Se for menor, completa com zeros; se maior, trunca
                    feat = feat[:16] + [0.0] * (16 - len(feat))
                node_features.append(feat)
            else:
                node_features.append([0.0] * 16)
        x = torch.tensor(node_features, dtype=torch.float)

        num_nodes = len(self.symbols)
        # Grafo completo (todos conectados) – pode ser melhorado com correlações reais
        edge_index = []
        for i in range(num_nodes):
            for j in range(num_nodes):
                if i != j:
                    edge_index.append([i, j])
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        return x, edge_index

    def predict(self, features_dict):
        if self.model is None:
            self.load_model()
            if self.model is None:
                # fallback: retorna probabilidades uniformes
                return torch.ones(len(self.symbols), 3) / 3

        self.model.eval()
        with torch.no_grad():
            x, edge_index = self.build_graph(features_dict)
            x, edge_index = x.to(self.device), edge_index.to(self.device)
            out = self.model(x, edge_index)  # shape (num_nodes, 3)
        return out.cpu()

    def train_step(self, features_dict, targets):
        """
        Treina o modelo com uma única amostra (features_dict e targets para todos os símbolos).
        targets: lista de inteiros (0,1,2) para cada nó, na ordem de self.symbols.
        """
        if self.model is None:
            # Obtém número de features de um símbolo qualquer
            sample_feat = next(iter(features_dict.values()))
            in_channels = len(sample_feat) if len(sample_feat) == 16 else 16
            self.model = GNNTrader(in_channels=in_channels).to(self.device)
            self.optimizer = torch.optim.Adam(self.model.parameters(), lr=0.001)

        self.model.train()
        x, edge_index = self.build_graph(features_dict)
        x, edge_index = x.to(self.device), edge_index.to(self.device)
        out = self.model(x, edge_index)  # shape (num_nodes, 3)

        # targets deve ser tensor de shape (num_nodes,)
        target_tensor = torch.tensor(targets, dtype=torch.long, device=self.device)
        loss = self.criterion(out, target_tensor)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def save_model(self):
        os.makedirs('models', exist_ok=True)
        torch.save(self.model.state_dict(), self.model_path)

    def load_model(self):
        if os.path.exists(self.model_path):
            # Primeiro criamos um modelo com a mesma arquitetura (in_channels=16)
            self.model = GNNTrader(in_channels=16).to(self.device)
            self.model.load_state_dict(torch.load(self.model_path, map_location=self.device))
            self.model.eval()
            return True
        return False