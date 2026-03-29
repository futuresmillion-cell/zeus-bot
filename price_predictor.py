# price_predictor.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import os
import logging

logger = logging.getLogger(__name__)

class PricePredictorLSTM(nn.Module):
    def __init__(self, input_size=1, hidden_size=64, num_layers=2, output_size=1):
        super().__init__()
        self.lstm = nn.LSTM(input_size, hidden_size, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        last_out = lstm_out[:, -1, :]
        return self.fc(last_out)

class PricePredictor:
    """
    Modelo LSTM para previsão de preço.
    Suporta normalização/desnormalização automática.
    """
    def __init__(self, seq_len=10, hidden_size=64, num_layers=2, device='cpu'):
        self.device = device
        self.seq_len = seq_len
        self.model = PricePredictorLSTM(input_size=1, hidden_size=hidden_size,
                                         num_layers=num_layers, output_size=1).to(device)
        self.optimizer = None
        self.criterion = nn.MSELoss()
        self.is_trained = False
        self.mean = None
        self.std = None

    def set_normalization(self, mean, std):
        """Define os parâmetros de normalização (para desnormalizar previsões)."""
        self.mean = mean
        self.std = std

    def train_step(self, sequences, targets):
        """Treina um passo com sequências e alvos (já normalizados)."""
        if self.optimizer is None:
            self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)

        self.model.train()
        X = torch.tensor(sequences, dtype=torch.float32).unsqueeze(-1).to(self.device)
        y = torch.tensor(targets, dtype=torch.float32).to(self.device)

        self.optimizer.zero_grad()
        pred = self.model(X).squeeze()
        loss = self.criterion(pred, y)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def predict_next(self, sequence):
        """
        Recebe uma sequência de preços (lista) e retorna o próximo preço previsto.
        A sequência pode estar em escala original; a normalização será aplicada se self.mean estiver definido.
        """
        self.model.eval()
        # Aplicar normalização se disponível
        if self.mean is not None and self.std is not None:
            norm_seq = [(x - self.mean) / self.std for x in sequence]
        else:
            norm_seq = sequence

        # Ajustar tamanho da sequência
        if len(norm_seq) < self.seq_len:
            norm_seq = [0]*(self.seq_len - len(norm_seq)) + norm_seq
        else:
            norm_seq = norm_seq[-self.seq_len:]

        X = torch.tensor([norm_seq], dtype=torch.float32).unsqueeze(-1).to(self.device)
        with torch.no_grad():
            pred_norm = self.model(X).item()

        # Desnormalizar
        if self.mean is not None and self.std is not None:
            pred = pred_norm * self.std + self.mean
        else:
            pred = pred_norm
        return pred

    def save_model(self, path='models/price_predictor.pth', norm_path='models/price_predictor_norm.json'):
        """Salva o modelo e os parâmetros de normalização."""
        os.makedirs('models', exist_ok=True)
        torch.save(self.model.state_dict(), path)
        # Salvar mean e std em JSON
        if self.mean is not None and self.std is not None:
            import json
            with open(norm_path, 'w') as f:
                json.dump({'mean': self.mean, 'std': self.std}, f)
        logger.info(f"Modelo PricePredictor salvo em {path}")

    def load_model(self, path='models/price_predictor.pth', norm_path='models/price_predictor_norm.json'):
        """Carrega o modelo e os parâmetros de normalização."""
        if os.path.exists(path):
            self.model.load_state_dict(torch.load(path, map_location=self.device))
            self.model.eval()
            self.is_trained = True
            logger.info(f"Modelo PricePredictor carregado de {path}")
        else:
            logger.warning(f"Arquivo {path} não encontrado")

        if os.path.exists(norm_path):
            import json
            with open(norm_path, 'r') as f:
                norm = json.load(f)
            self.mean = norm['mean']
            self.std = norm['std']
            logger.info(f"Parâmetros de normalização carregados: mean={self.mean:.2f}, std={self.std:.2f}")