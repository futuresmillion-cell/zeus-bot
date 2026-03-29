"""
EnhancedNeuralProphet com Transformer em vez de LSTM.
Usa a arquitetura Transformer para séries temporais.
"""
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
import joblib
import os
import logging
from datetime import datetime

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

class TimeSeriesTransformer(nn.Module):
    """
    Transformer para previsão de séries temporais.
    """
    def __init__(self, input_dim, d_model=128, nhead=8, num_layers=4, dim_feedforward=256, dropout=0.1):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.pos_encoder = PositionalEncoding(d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                                    dim_feedforward=dim_feedforward,
                                                    dropout=dropout, batch_first=True)
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.decoder = nn.Linear(d_model, 1)

    def forward(self, x):
        x = self.input_proj(x)
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x)
        out = self.decoder(x[:, -1, :])
        return out

class EnhancedNeuralProphetTransformer:
    """
    Versão com Transformer do EnhancedNeuralProphet.
    Mantém a mesma interface para compatibilidade.
    """
    def __init__(self, symbol, timeframe, model_path=None, lookback=100, n_models=3):
        self.symbol = symbol
        self.timeframe = timeframe
        self.lookback = lookback
        self.n_models = n_models
        self.model_path = model_path or f"models/transformer_np_{symbol}_{timeframe}.pkl"
        self.models = []
        self.scalers = []
        self.is_trained = False
        self.last_train_time = None
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.feature_columns = ['close', 'volume', 'rsi', 'macd', 'ofi']

    def _prepare_features(self, df, order_book_data=None):
        features = pd.DataFrame(index=df.index)
        features['close'] = df['close']
        if 'volume' in df.columns:
            features['volume'] = np.log1p(df['volume'])
        else:
            features['volume'] = 0
        features['returns'] = df['close'].pct_change().fillna(0)
        features['returns_5'] = df['close'].pct_change(5).fillna(0)
        features['returns_10'] = df['close'].pct_change(10).fillna(0)
        features['volatility'] = features['returns'].rolling(20).std().fillna(0)
        delta = df['close'].diff()
        gain = (delta.where(delta > 0, 0)).rolling(14).mean()
        loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
        rs = gain / loss
        features['rsi'] = 100 - (100 / (1 + rs)).fillna(50)
        ema12 = df['close'].ewm(span=12).mean()
        ema26 = df['close'].ewm(span=26).mean()
        features['macd'] = (ema12 - ema26).fillna(0)
        sma20 = df['close'].rolling(20).mean()
        std20 = df['close'].rolling(20).std()
        features['bb_position'] = ((df['close'] - sma20) / (2 * std20)).fillna(0)
        if order_book_data and 'ofi' in order_book_data:
            features['ofi'] = order_book_data['ofi']
        else:
            features['ofi'] = 0
        scaler = StandardScaler()
        features_scaled = pd.DataFrame(
            scaler.fit_transform(features),
            columns=features.columns,
            index=features.index
        )
        return features_scaled, scaler

    def _create_sequences(self, data, target_col='close'):
        X, y = [], []
        values = data.values
        for i in range(self.lookback, len(data)):
            X.append(values[i-self.lookback:i])
            y.append(values[i, data.columns.get_loc(target_col)])
        return np.array(X), np.array(y)

    def train(self, df, order_book_data=None, epochs=100, validation_split=0.2, batch_size=64):
        try:
            logger.info(f"Preparando features para {self.symbol} {self.timeframe}...")
            features, scaler = self._prepare_features(df, order_book_data)
            X, y = self._create_sequences(features)
            if len(X) < 100:
                logger.error(f"Dados insuficientes: {len(X)} sequencias")
                return False
            split = int(len(X) * (1 - validation_split))
            X_train, X_val = X[:split], X[split:]
            y_train, y_val = y[:split], y[split:]
            train_dataset = TensorDataset(torch.FloatTensor(X_train), torch.FloatTensor(y_train))
            val_dataset = TensorDataset(torch.FloatTensor(X_val), torch.FloatTensor(y_val))
            train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
            val_loader = DataLoader(val_dataset, batch_size=batch_size)

            self.models = []
            self.scalers = []
            for i in range(self.n_models):
                logger.info(f"Treinando modelo Transformer {i+1}/{self.n_models}...")
                model = TimeSeriesTransformer(input_dim=features.shape[1]).to(self.device)
                optimizer = optim.Adam(model.parameters(), lr=0.001)
                criterion = nn.MSELoss()
                best_val_loss = float('inf')
                patience = 15
                patience_counter = 0
                for epoch in range(epochs):
                    model.train()
                    train_loss = 0
                    for Xb, yb in train_loader:
                        Xb, yb = Xb.to(self.device), yb.to(self.device)
                        optimizer.zero_grad()
                        pred = model(Xb).squeeze()
                        loss = criterion(pred, yb)
                        loss.backward()
                        optimizer.step()
                        train_loss += loss.item()
                    model.eval()
                    val_loss = 0
                    with torch.no_grad():
                        for Xb, yb in val_loader:
                            Xb, yb = Xb.to(self.device), yb.to(self.device)
                            pred = model(Xb).squeeze()
                            val_loss += criterion(pred, yb).item()
                    val_loss /= len(val_loader)
                    if (epoch+1) % 10 == 0:
                        logger.debug(f"Epoch {epoch+1}: train loss {train_loss/len(train_loader):.6f}, val loss {val_loss:.6f}")
                    if val_loss < best_val_loss:
                        best_val_loss = val_loss
                        patience_counter = 0
                    else:
                        patience_counter += 1
                        if patience_counter >= patience:
                            logger.info(f"Early stopping na epoca {epoch+1}")
                            break
                logger.info(f"Modelo {i+1} treinado - Melhor val loss: {best_val_loss:.6f}")
                self.models.append(model.cpu())
                self.scalers.append(scaler)
            self.is_trained = True
            self.last_train_time = datetime.now()
            self._save_model()
            direcao, conf = self.predict(df.tail(200))
            logger.info(f"Previsao de teste: {'ALTA' if direcao>0 else 'BAIXA'} (confianca: {conf:.1f}%)")
            return True
        except Exception as e:
            logger.error(f"Erro no treinamento: {e}", exc_info=True)
            return False

    def predict(self, df, order_book_data=None):
        if not self.is_trained or len(self.models) == 0:
            return 0, 0
        try:
            features, _ = self._prepare_features(df, order_book_data)
            if len(features) < self.lookback:
                return 0, 0
            last_seq = features.values[-self.lookback:].reshape(1, self.lookback, -1)
            last_seq_t = torch.FloatTensor(last_seq)
            predictions = []
            for model in self.models:
                model.eval()
                with torch.no_grad():
                    pred = model(last_seq_t).item()
                predictions.append(pred)
            mean_pred = np.mean(predictions)
            last_normalized = features['close'].iloc[-1]
            direcao = 1 if mean_pred > last_normalized else -1
            agreement = sum(1 for p in predictions if (p > last_normalized) == (mean_pred > last_normalized))
            confianca = (agreement / len(predictions)) * 100
            if 'close' in df.columns:
                volatility = df['close'].pct_change().std() * 100
                if volatility > 2:
                    confianca *= 0.8
            return direcao, confianca
        except Exception as e:
            logger.error(f"Erro na previsao: {e}")
            return 0, 0

    def _save_model(self):
        os.makedirs('models', exist_ok=True)
        try:
            model_data = {
                'models': self.models,
                'scalers': self.scalers,
                'lookback': self.lookback,
                'n_models': self.n_models,
                'symbol': self.symbol,
                'timeframe': self.timeframe,
                'last_train': self.last_train_time
            }
            joblib.dump(model_data, self.model_path)
            logger.info(f"Modelo salvo em: {self.model_path}")
        except Exception as e:
            logger.error(f"Erro ao salvar modelo: {e}")

    def load_model(self):
        if os.path.exists(self.model_path):
            try:
                data = joblib.load(self.model_path)
                self.models = data['models']
                self.scalers = data['scalers']
                self.lookback = data['lookback']
                self.n_models = data['n_models']
                self.symbol = data['symbol']
                self.timeframe = data['timeframe']
                self.last_train_time = data['last_train']
                self.is_trained = True
                logger.info(f"Modelo carregado para {self.symbol} {self.timeframe}")
                return True
            except Exception as e:
                logger.error(f"Erro ao carregar modelo: {e}")
                return False
        return False