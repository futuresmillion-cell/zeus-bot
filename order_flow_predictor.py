# order_flow_predictor.py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from collections import deque
from agent_base import Agent
import logging
import os

logger = logging.getLogger(__name__)

class OrderFlowLSTM(nn.Module):
    """Rede LSTM para prever fluxo de ordens."""
    def __init__(self, input_size=5, hidden_size=64, num_layers=2, output_size=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_out = lstm_out[:, -1, :]
        return self.fc(last_out)

class OrderFlowPredictor(Agent):
    """
    Agente que prevê a direção do fluxo de ordens usando LSTM treinada em dados do livro.
    """
    def __init__(self, name="OrderFlow", weight=1.0, seq_len=10, retrain_interval=1000):
        super().__init__(name, weight)
        self.seq_len = seq_len
        self.retrain_interval = retrain_interval
        self.buffer = deque(maxlen=10000)  # armazena (features, target)
        self.model = None
        self.optimizer = None
        self.criterion = nn.MSELoss()
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.step_counter = 0

    def _extract_features(self, ob_data):
        """Extrai features do livro de ordens para um instante."""
        if not ob_data:
            return None
        data = ob_data.get('data', ob_data)
        bids = data.get('bids', [])[:5]
        asks = data.get('asks', [])[:5]
        # Calcular algumas features simples
        bid_vol = sum(b[1] for b in bids)
        ask_vol = sum(a[1] for a in asks)
        spread = data.get('spread', 0)
        imbalance = (bid_vol - ask_vol) / (bid_vol + ask_vol + 1e-8)
        best_bid = bids[0][0] if bids else 0
        best_ask = asks[0][0] if asks else 0
        mid_price = (best_bid + best_ask) / 2 if best_bid and best_ask else 0
        return [bid_vol, ask_vol, spread, imbalance, mid_price]

    def analyze(self, symbol, df, ob_data, **kwargs):
        """
        Usa o modelo para prever o fluxo futuro.
        Retorna CALL se fluxo comprador esperado, PUT se vendedor.
        """
        # Se não temos modelo ou dados suficientes, HOLD
        if self.model is None:
            return 'HOLD', 0.0, "Modelo não treinado"

        # Coletar sequência recente de features (últimos seq_len ticks)
        history = kwargs.get('orderflow_history', [])
        if len(history) < self.seq_len:
            return 'HOLD', 0.0, "Histórico insuficiente"

        # Preparar entrada
        X = np.array(history[-self.seq_len:], dtype=np.float32)
        X_tensor = torch.FloatTensor(X).unsqueeze(0).to(self.device)  # (1, seq_len, features)

        with torch.no_grad():
            pred = self.model(X_tensor).item()

        # O alvo é a variação do mid-price? Vamos interpretar: pred > 0 => compra, <0 => venda
        if pred > 0.001:
            pred_dir = 'CALL'
            conf = min(0.5 + abs(pred)*100, 0.95)
        elif pred < -0.001:
            pred_dir = 'PUT'
            conf = min(0.5 + abs(pred)*100, 0.95)
        else:
            pred_dir = 'HOLD'
            conf = 0.0

        analysis = f"Fluxo previsto: {pred:.4f}"
        return pred_dir, conf, analysis

    def train_step(self, X, y):
        """Treina o modelo com um batch (X, y)."""
        if self.model is None:
            self.model = OrderFlowLSTM(input_size=X.shape[2]).to(self.device)
            self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)
        self.model.train()
        X_t = torch.FloatTensor(X).to(self.device)
        y_t = torch.FloatTensor(y).to(self.device)
        self.optimizer.zero_grad()
        outputs = self.model(X_t)
        loss = self.criterion(outputs.squeeze(), y_t)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def update(self, ob_data, target):
        """
        Adiciona uma nova amostra ao buffer e treina periodicamente.
        target: variação futura do mid-price (por exemplo).
        """
        features = self._extract_features(ob_data)
        if features is None:
            return
        self.buffer.append((features, target))
        self.step_counter += 1
        if self.step_counter % self.retrain_interval == 0 and len(self.buffer) >= 100:
            self._train_on_buffer()

    def _train_on_buffer(self):
        """Treina o modelo com todo o buffer."""
        if len(self.buffer) < 100:
            return
        data = list(self.buffer)
        X = np.array([d[0] for d in data], dtype=np.float32)
        y = np.array([d[1] for d in data], dtype=np.float32)
        # Criar sequências de tamanho seq_len
        X_seq, y_seq = [], []
        for i in range(len(X) - self.seq_len):
            X_seq.append(X[i:i+self.seq_len])
            y_seq.append(y[i+self.seq_len])  # prever a próxima variação
        if len(X_seq) < 10:
            return
        X_seq = np.array(X_seq)
        y_seq = np.array(y_seq)
        # Treinar por algumas épocas
        for epoch in range(5):
            loss = self.train_step(X_seq, y_seq)
            logger.debug(f"Treinamento OrderFlow: loss {loss:.6f}")

    def save_model(self, path='models/orderflow.pth'):
        if self.model:
            torch.save(self.model.state_dict(), path)
            logger.info(f"Modelo OrderFlow salvo em {path}")

    def load_model(self, path='models/orderflow.pth'):
        if not os.path.exists(path):
            logger.warning(f"Arquivo {path} não encontrado. Modelo não carregado.")
            return
        # Precisamos definir input_size antes de carregar? Vamos usar um valor padrão 5.
        self.model = OrderFlowLSTM(input_size=5).to(self.device)
        self.model.load_state_dict(torch.load(path, map_location=self.device))
        self.model.eval()
        logger.info(f"Modelo OrderFlow carregado de {path}")