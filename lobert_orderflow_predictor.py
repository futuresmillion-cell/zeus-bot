# lobert_orderflow_predictor.py
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from lobert_model import LOBERTModel
from lobert_inspired_tokenizer import LOBTokenizer
import logging
import os

logger = logging.getLogger(__name__)

class LOBERTOrderFlowPredictor:
    """
    Preditor de fluxo de ordens baseado no modelo LOBERT.
    """
    def __init__(self, vocab_size=None, d_model=128, nhead=8, num_layers=4, device='cpu'):
        self.device = device
        if vocab_size is None:
            self.tokenizer = LOBTokenizer()
            vocab_size = self.tokenizer.get_vocab_size()
        else:
            self.tokenizer = None

        self.model = LOBERTModel(vocab_size, d_model, nhead, num_layers).to(device)
        self.optimizer = None
        self.criterion = nn.MSELoss()
        self.is_trained = False

    def train_step(self, sequences, targets):
        if self.optimizer is None:
            self.optimizer = optim.Adam(self.model.parameters(), lr=0.001)

        self.model.train()
        max_len = max(len(seq) for seq in sequences)
        padded = [seq + [0]*(max_len - len(seq)) for seq in sequences]
        X = torch.tensor(padded, dtype=torch.long).to(self.device)
        y = torch.tensor(targets, dtype=torch.float32).to(self.device)

        self.optimizer.zero_grad()
        pred = self.model(X).squeeze()
        loss = self.criterion(pred, y)
        loss.backward()
        self.optimizer.step()
        return loss.item()

    def predict_next(self, sequence):
        """
        Recebe uma sequência de tokens e retorna a variação prevista.
        """
        self.model.eval()
        X = torch.tensor([sequence], dtype=torch.long).to(self.device)
        with torch.no_grad():
            pred = self.model(X).item()
        return pred

    def save_model(self, path='models/lobert_orderflow.pth'):
        os.makedirs('models', exist_ok=True)
        torch.save(self.model.state_dict(), path)
        logger.info(f"Modelo LOBERT salvo em {path}")

    def load_model(self, path='models/lobert_orderflow.pth'):
        if os.path.exists(path):
            self.model.load_state_dict(torch.load(path, map_location=self.device))
            self.model.eval()
            self.is_trained = True
            logger.info(f"Modelo LOBERT carregado de {path}")
        else:
            logger.warning(f"Arquivo {path} não encontrado")