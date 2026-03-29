#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Treinamento do PPO para futuros com dados da Bybit.
Carrega arquivos CSV da pasta data/ no formato {symbol}_{timeframe}.csv
(onde timeframe pode ser '1m' ou '1min', '5m' ou '5min').
"""

import os
import sys
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import time
import logging
import random

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/train_ppo_futures.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

from config_final import FinalConfig
from ai_hybrid_final import AIHybridFinal
from data_collector import DataCollector
from adaptive_ppo_trainer import AdaptivePPOTrainer, AdaptivePPOCallback

class FuturesPPOTrainer:
    def __init__(self, symbols, timeframes, data_path="data/"):
        self.symbols = symbols
        self.timeframes = timeframes
        self.data_path = data_path

        self.config = FinalConfig()
        self.ai = AIHybridFinal(
            symbols=self.symbols,
            config=self.config,
            arbitrage_integrator=None,
            load_best_config=False,
            use_openai=False,
            start_market_shield=False
        )

        self.collector = DataCollector()
        self.curriculum_stage = 0

        self.adaptive_trainer = AdaptivePPOTrainer(
            ppo_agent=self.ai.ppo,
            config=self.config,
            window_size=200,
            patience=1
        )
        self.adaptive_callback = AdaptivePPOCallback(
            trainer=self.adaptive_trainer,
            check_interval=20
        )

    def load_historical_data(self, symbol, timeframe, limit=20000):
        """Carrega dados de um arquivo CSV, tentando diferentes extensões."""
        # Possíveis nomes de arquivo
        possible_names = [
            f"{symbol}_{timeframe}.csv",
            f"{symbol}_{timeframe.replace('m','min')}.csv",
            f"{symbol}_{timeframe.replace('m','')}.csv"
        ]
        for fname in possible_names:
            file_path = os.path.join(self.data_path, fname)
            if os.path.exists(file_path):
                try:
                    df = pd.read_csv(file_path, index_col=0, parse_dates=True)
                    logger.info(f"Carregados {len(df)} candles de {symbol} {timeframe} de {file_path}")
                    if len(df) > limit:
                        df = df.iloc[-limit:]
                    return df
                except Exception as e:
                    logger.warning(f"Erro ao ler {file_path}: {e}")
        logger.warning(f"Arquivo não encontrado para {symbol} {timeframe}")
        return None

    def calculate_reward(self, entry_price, exit_price, direction, stop_loss, take_profit):
        """
        Recompensa baseada no P&L percentual, considerando stops e takes.
        """
        if direction == 'CALL':
            if exit_price >= take_profit:
                pnl = (take_profit - entry_price) / entry_price
            elif exit_price <= stop_loss:
                pnl = (stop_loss - entry_price) / entry_price
            else:
                pnl = (exit_price - entry_price) / entry_price
        else:  # PUT
            if exit_price <= take_profit:
                pnl = (entry_price - take_profit) / entry_price
            elif exit_price >= stop_loss:
                pnl = (entry_price - stop_loss) / entry_price
            else:
                pnl = (entry_price - exit_price) / entry_price

        # Normalizar para algo entre -2 e 2 (exemplo)
        reward = np.clip(pnl * 100, -2.0, 2.0)
        return reward

    def _calculate_stop_take(self, entry_price, direction, confidence, atr):
        confidence_factor = 0.5 + (confidence / 100) * 1.0
        stop_distance = atr * 1.5 / confidence_factor
        take_distance = atr * 3.0 * confidence_factor
        if direction == 'CALL':
            stop_loss = entry_price - stop_distance
            take_profit = entry_price + take_distance
        else:
            stop_loss = entry_price + stop_distance
            take_profit = entry_price - take_distance
        return stop_loss, take_profit

    def run_episode(self, symbol, timeframe, df, max_steps=None):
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

        # ATR aproximado
        df['atr'] = df['close'].rolling(14).std()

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

            direction = dec['prediction']
            confidence = dec['confidence']
            entry_price = df['open'].iloc[i+1]
            atr = df['atr'].iloc[i] if not np.isnan(df['atr'].iloc[i]) else entry_price * 0.005

            stop_loss, take_profit = self._calculate_stop_take(entry_price, direction, confidence, atr)

            high = df['high'].iloc[i+1]
            low = df['low'].iloc[i+1]
            close = df['close'].iloc[i+1]

            exit_price = close
            if direction == 'CALL':
                if high >= take_profit:
                    exit_price = take_profit
                elif low <= stop_loss:
                    exit_price = stop_loss
            else:
                if low <= take_profit:
                    exit_price = take_profit
                elif high >= stop_loss:
                    exit_price = stop_loss

            reward = self.calculate_reward(entry_price, exit_price, direction, stop_loss, take_profit)
            result = 'WIN' if reward > 0 else 'LOSS'

            try:
                self.ai.update_with_result(
                    symbol=symbol,
                    prediction=direction,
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
                    loss=last_loss if 'last_loss' in locals() else 0
                )

            if trades % 50 == 0:
                logger.debug(f"   ... {trades} trades, reward acumulado: {total_reward:.2f}")

        return trades, total_reward

    def train_curriculum(self, epochs=200, steps_per_epoch=20000):
        logger.info("Iniciando treinamento para futuros com curriculum learning...")
        best_reward = -float('inf')

        for epoch in range(1, epochs + 1):
            logger.info(f"======= Época {epoch}/{epochs} =======")
            stage = min(epoch // 40, 1)
            allowed_timeframes = ['5m'] if stage == 0 else ['1m', '5m']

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

                    # Dividir em chunks
                    chunk_size = 1000
                    for start in range(100, len(df), chunk_size):
                        if total_steps >= steps_per_epoch:
                            break
                        end = min(start + chunk_size, len(df))
                        df_chunk = df.iloc[start:end].copy()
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

    def run_quick_backtest(self, symbol='BTCUSDT', tf='5m', num_candles=1000):
        logger.info("Executando quick backtest...")
        df = self.load_historical_data(symbol, tf, limit=num_candles+200)
        if df is None or len(df) < num_candles:
            return
        # Implementação simplificada (opcional)
        pass

def main():
    # Lista de símbolos para treinar (use os que você baixou)
    symbols = ["BTCUSDT", "ETHUSDT", "ADAUSDT", "SOLUSDT", "XRPUSDT"]
    timeframes = ["1m", "5m"]
    data_path = "data/"
    os.makedirs("logs", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    trainer = FuturesPPOTrainer(symbols, timeframes, data_path)
    trainer.train_curriculum(epochs=200, steps_per_epoch=20000)

if __name__ == "__main__":
    main()