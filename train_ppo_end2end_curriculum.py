#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Treinamento do PPO End‑to‑End com dados da Deriv.
- Carrega arquivos CSV da pasta data/ no formato {symbol}_{timeframe}.csv
- Suporta múltiplos símbolos (ex: cryBTCUSD, cryETHUSD, etc.)
- Curriculum learning: começa com timeframes maiores e períodos calmos.
- Inclui sistema autoajustável (Adaptive PPO) que monitora performance e adapta hiperparâmetros.
- Salva o modelo treinado em models/ppo_agent.pth.
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import time
import logging
import random
from tqdm import tqdm

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/train_ppo.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# Importar nossos módulos
from config_final import FinalConfig
from ai_hybrid_final import AIHybridFinal
from data_collector import DataCollector
from adaptive_ppo_trainer import AdaptivePPOTrainer, AdaptivePPOCallback

class PPOTrainer:
    def __init__(self, symbols, timeframes, data_path="data/"):
        self.symbols = symbols
        self.timeframes = timeframes
        self.data_path = data_path

        # Carregar configuração
        self.config = FinalConfig()

        # Instanciar a IA híbrida (já contém PPO com coordenador)
        # Importante: não carregar best_config para não filtrar agentes
        self.ai = AIHybridFinal(
            symbols=self.symbols,
            config=self.config,
            arbitrage_integrator=None,
            load_best_config=False,
            use_openai=False,
            start_market_shield=False  # Não precisamos do shield no treinamento
        )

        # Coletor de dados (para ler CSVs)
        self.collector = DataCollector()

        # Para controle do curriculum
        self.curriculum_stage = 0

        # Sistema autoajustável
        self.adaptive_trainer = AdaptivePPOTrainer(
            ppo_agent=self.ai.ppo,
            config=self.config,
            window_size=500,      # janela para calcular performance
            patience=3            # número de janelas sem melhora antes de adaptar
        )
        self.adaptive_callback = AdaptivePPOCallback(
            trainer=self.adaptive_trainer,
            check_interval=100    # verifica a cada 100 batches
        )

    def load_historical_data(self, symbol, timeframe, start_date=None, end_date=None, limit=20000):
        """Carrega dados históricos de um arquivo CSV na pasta data_path."""
        file_path = os.path.join(self.data_path, f"{symbol}_{timeframe}.csv")
        if not os.path.exists(file_path):
            logger.warning(f"Arquivo não encontrado: {file_path}")
            return None

        try:
            df = pd.read_csv(file_path, index_col=0, parse_dates=True, encoding='utf-8')
        except UnicodeDecodeError:
            df = pd.read_csv(file_path, index_col=0, parse_dates=True, encoding='latin1')
        if start_date:
            df = df[df.index >= start_date]
        if end_date:
            df = df[df.index <= end_date]
        if len(df) > limit:
            df = df.iloc[-limit:]
        logger.info(f"Carregados {len(df)} candles de {symbol} {timeframe}")
        return df

    def calculate_reward(self, entry_price, exit_price, prediction):
        """
        Recompensa granular baseada na variação percentual.
        - Se acertou a direção: recompensa = 1.0 + (variação% * 0.5), limitada a 2.0
        - Se errou: recompensa = -1.0 - (variação% * 0.3), limitada a -2.0
        """
        if entry_price <= 0 or exit_price <= 0:
            return 0.0
        price_change_pct = abs(exit_price - entry_price) / entry_price * 100
        if (prediction == 'CALL' and exit_price > entry_price) or \
           (prediction == 'PUT' and exit_price < entry_price):
            return 1.0 + min(price_change_pct * 0.5, 1.0)  # máximo 2.0
        else:
            return -1.0 - min(price_change_pct * 0.3, 1.0)  # mínimo -2.0

    def run_episode(self, symbol, timeframe, df, max_steps=None):
        """Executa um episódio de treinamento em um DataFrame."""
        if df is None or len(df) < 200:
            return 0, 0.0

        self.ai.state_buffer.clear()
        self.ai.last_state = None
        self.ai.last_action = None
        self.ai.last_log_prob = None
        self.ai.last_probs = None
        self.ai.last_hidden = None

        trades = 0
        total_reward = 0.0
        step = 0
        max_steps = max_steps or (len(df) - 100)

        last_loss = 0.0

        for i in range(100, len(df) - 1):
            if step >= max_steps:
                break

            current_df = df.iloc[:i+1]
            df_dict = {symbol: current_df}
            try:
                decisions = self.ai.analyze_candles(df_dict, order_book_dict={})
            except Exception as e:
                logger.error(f"Erro na análise: {e}")
                continue

            if symbol not in decisions:
                continue

            dec = decisions[symbol]
            if dec['prediction'] == 'HOLD':
                continue

            entry_price = df['open'].iloc[i+1]
            exit_price = df['close'].iloc[i+1]

            reward = self.calculate_reward(entry_price, exit_price, dec['prediction'])
            result = 'WIN' if reward > 0 else 'LOSS'

            try:
                self.ai.update_with_result(
                    symbol=symbol,
                    prediction=dec['prediction'],
                    result=result,
                    timeframe=timeframe,
                    entry_second=0,
                    action=dec.get('action'),
                    log_prob=dec.get('log_prob'),
                    probs=dec.get('probs'),
                    entry_price=entry_price,
                    exit_price=exit_price
                )
            except Exception as e:
                logger.error(f"Erro ao atualizar com resultado: {e}")
                continue

            trades += 1
            total_reward += reward
            step += 1

            if trades % 10 == 0:
                win_rate_global = (self.ai.wins / max(self.ai.total_trades, 1))
                avg_reward = total_reward / trades
                if hasattr(self.ai.ppo, 'last_loss'):
                    last_loss = self.ai.ppo.last_loss
                self.adaptive_callback.on_batch_end(
                    reward=avg_reward,
                    win_rate=win_rate_global,
                    loss=last_loss
                )

            if trades % 50 == 0:
                logger.debug(f"   ... {trades} trades, reward acumulado: {total_reward:.2f}")

        return trades, total_reward

    def train_curriculum(self, epochs=200, steps_per_epoch=20000):
        """Treina o modelo com curriculum learning."""
        logger.info("Iniciando treinamento com curriculum learning...")
        best_reward = -float('inf')

        for epoch in range(1, epochs + 1):
            logger.info(f"======= Época {epoch}/{epochs} =======")

            # Estágios: 0 = apenas 5m, 1 = 5m + 1m
            stage = min(epoch // 40, 1)  # como só temos 1m e 5m, só dois estágios
            if stage != self.curriculum_stage:
                self.curriculum_stage = stage
                logger.info(f"Curriculum avançou para estágio {stage}")

            allowed_timeframes = ['5m']
            if stage >= 1:
                allowed_timeframes.append('1m')

            total_steps = 0
            epoch_reward = 0.0
            epoch_trades = 0

            random.shuffle(self.symbols)

            for symbol in self.symbols:
                if total_steps >= steps_per_epoch:
                    break

                for tf in allowed_timeframes:
                    if total_steps >= steps_per_epoch:
                        break

                    logger.info(f"Carregando {symbol} {tf}...")
                    df = self.load_historical_data(symbol, tf, limit=steps_per_epoch * 2)
                    if df is None or len(df) < 500:
                        continue

                    # Estágio 0: filtrar períodos de baixa volatilidade
                    if stage == 0:
                        df['volatility'] = df['close'].pct_change().rolling(50).std()
                        median_vol = df['volatility'].median()
                        df_calm = df[df['volatility'] <= median_vol]
                        if len(df_calm) < 200:
                            df_calm = df
                        df_episode = df_calm
                    else:
                        df_episode = df

                    chunk_size = 5000
                    for start in range(100, len(df_episode), chunk_size):
                        if total_steps >= steps_per_epoch:
                            break
                        end = min(start + chunk_size, len(df_episode))
                        df_chunk = df_episode.iloc[start:end].copy()
                        if len(df_chunk) < 200:
                            continue

                        trades, reward = self.run_episode(symbol, tf, df_chunk,
                                                           max_steps=steps_per_epoch - total_steps)
                        epoch_trades += trades
                        epoch_reward += reward
                        total_steps += trades
                        logger.info(f"   {symbol} {tf} chunk: {trades} trades, reward {reward:.2f}")

            avg_reward = epoch_reward / max(epoch_trades, 1)
            logger.info(f"Época {epoch} concluída: {epoch_trades} trades, reward médio {avg_reward:.4f}")

            self.adaptive_callback.on_epoch_end(epoch, epochs)

            if avg_reward > best_reward:
                best_reward = avg_reward
                self.ai.save_all_models()
                logger.info(f"Novo melhor modelo salvo (reward médio {best_reward:.4f})")

            if epoch % 10 == 0:
                self.run_quick_backtest()

        logger.info("Treinamento concluído!")

    def run_quick_backtest(self, symbol='cryBTCUSD', tf='5m', num_candles=1000):
        """Executa um mini backtest para avaliar o modelo atual."""
        logger.info("Executando quick backtest...")
        df = self.load_historical_data(symbol, tf, limit=num_candles+200)
        if df is None or len(df) < num_candles:
            return

        self.ai.state_buffer.clear()
        self.ai.last_state = None

        correct = 0
        total = 0
        for i in range(100, len(df)-1, 5):
            current_df = df.iloc[:i+1]
            df_dict = {symbol: current_df}
            try:
                decisions = self.ai.analyze_candles(df_dict, {})
            except Exception as e:
                logger.error(f"Erro no backtest: {e}")
                continue
            if symbol not in decisions:
                continue
            dec = decisions[symbol]
            if dec['prediction'] == 'HOLD':
                continue

            entry = df['open'].iloc[i+1]
            exit_ = df['close'].iloc[i+1]
            if (dec['prediction'] == 'CALL' and exit_ > entry) or \
               (dec['prediction'] == 'PUT' and exit_ < entry):
                correct += 1
            total += 1

        if total > 0:
            acc = correct / total * 100
            logger.info(f"Quick backtest: {correct}/{total} = {acc:.2f}%")

def main():
    # Defina aqui os símbolos que você quer treinar
    # Exemplo: apenas cryBTCUSD, ou adicione outros como cryETHUSD, cryLTCUSD, etc.
    symbols = ["cryBTCUSD", "cryETHUSD", "frxAUDUSD", "frxAUDJPY"]
    timeframes = ["1m", "5m"]
    data_path = "data/"
    os.makedirs("logs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    trainer = PPOTrainer(symbols, timeframes, data_path)
    trainer.train_curriculum(epochs=200, steps_per_epoch=20000)

if __name__ == "__main__":
    main()