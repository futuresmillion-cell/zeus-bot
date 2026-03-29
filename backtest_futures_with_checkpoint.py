#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Backtest para futuros com checkpointing (salvamento periódico).
Uso: python backtest_futures_with_checkpoint.py --symbol BTCUSDT --timeframe 1m --start 2026-01-01 --end 2026-03-01 --initial_balance 1000 --risk_percent 1.0 --checkpoint_interval 1000
Para retomar: python backtest_futures_with_checkpoint.py --resume backtest_checkpoint.pkl
"""

import os
import sys
import argparse
import pickle
import signal
import numpy as np
import pandas as pd
import torch
from datetime import datetime, timedelta
import logging
import matplotlib.pyplot as plt

# Adicionar caminho do projeto
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config_final import FinalConfig
from ai_hybrid_final import AIHybridFinal
from data_collector import DataCollector
from risk_manager_pro import RiskManagerPro
from database import TradeDatabase

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

# Flag global para interrupção suave
running = True

def signal_handler(sig, frame):
    global running
    logger.info("Interrupção recebida. Finalizando gracefully...")
    running = False

signal.signal(signal.SIGINT, signal_handler)

class FuturesBacktestCheckpoint:
    def __init__(self, symbol, timeframe, config, ai_model, data_file=None,
                 start_date=None, end_date=None, checkpoint_interval=1000,
                 resume_file=None):
        self.symbol = symbol
        self.timeframe = timeframe
        self.config = config
        self.ai_model = ai_model
        self.data_file = data_file
        self.start_date = start_date
        self.end_date = end_date
        self.checkpoint_interval = checkpoint_interval
        self.resume_file = resume_file

        # Estado para checkpoint
        self.checkpoint = {
            'trades': [],
            'equity': [1000],  # valor inicial será substituído
            'timestamps': [],
            'last_index': 100,  # índice inicial (100 para ter histórico)
            'balance': 1000,
            'wins': 0,
            'losses': 0
        }

        # Se for retomada, carregar estado
        if resume_file and os.path.exists(resume_file):
            self._load_checkpoint()

        # Carregar dados
        self.df = self._load_data()
        if self.df is None or len(self.df) < 200:
            logger.error("Dados insuficientes para backtest")
            sys.exit(1)

        # Calcular ATR (para stops)
        self.df['atr'] = self.df['close'].rolling(14).std()

    def _load_checkpoint(self):
        """Carrega estado do checkpoint."""
        with open(self.resume_file, 'rb') as f:
            self.checkpoint = pickle.load(f)
        logger.info(f"Checkpoint carregado: {len(self.checkpoint['trades'])} trades realizados, último índice {self.checkpoint['last_index']}")

    def _save_checkpoint(self):
        """Salva estado atual."""
        filename = self.resume_file if self.resume_file else 'backtest_checkpoint.pkl'
        with open(filename, 'wb') as f:
            pickle.dump(self.checkpoint, f)
        logger.info(f"Checkpoint salvo em {filename}")

    def _load_data(self):
        """Carrega dados históricos."""
        collector = DataCollector()
        if self.data_file and os.path.exists(self.data_file):
            logger.info(f"Carregando dados de {self.data_file}")
            df = pd.read_csv(self.data_file, index_col=0, parse_dates=True)
            if self.start_date:
                df = df[df.index >= self.start_date]
            if self.end_date:
                df = df[df.index <= self.end_date]
            return df
        else:
            logger.info(f"Baixando dados da Bybit para {self.symbol} {self.timeframe}")
            df = collector.fetch_historical_data(
                self.symbol, self.timeframe, limit=20000, source='bybit'
            )
            if df is not None and self.start_date:
                df = df[df.index >= self.start_date]
            if df is not None and self.end_date:
                df = df[df.index <= self.end_date]
            return df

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

    def run(self, initial_balance=1000, risk_percent=0.01):
        balance = self.checkpoint['balance']
        equity = self.checkpoint['equity']
        timestamps = self.checkpoint['timestamps']
        start_i = self.checkpoint['last_index']
        trades_so_far = len(self.checkpoint['trades'])

        # Se começando do zero, ajusta equity inicial
        if len(equity) == 1:
            equity = [balance]
            timestamps = [self.df.index[100]]

        logger.info(f"Iniciando processamento do índice {start_i} até {len(self.df)-1}")
        logger.info(f"Saldo atual: ${balance:.2f} | Trades já realizados: {trades_so_far}")

        for i in range(start_i, len(self.df) - 1):
            if not running:
                logger.info("Backtest interrompido pelo usuário.")
                break

            # Dados até o momento
            current_df = self.df.iloc[:i+1]
            df_dict = {self.symbol: current_df}

            # Obter decisão do robô (sem order book real)
            decisions = self.ai_model.analyze_candles(df_dict, order_book_dict={})

            if self.symbol not in decisions:
                continue

            dec = decisions[self.symbol]
            if dec['prediction'] == 'HOLD':
                continue

            direction = dec['prediction']
            confidence = dec['confidence']
            entry_price = self.df['open'].iloc[i+1]
            atr = self.df['atr'].iloc[i] if not np.isnan(self.df['atr'].iloc[i]) else entry_price * 0.005

            stop_loss, take_profit = self._calculate_stop_take(entry_price, direction, confidence, atr)

            # Tamanho da posição (risco percentual)
            position_size = balance * risk_percent / (abs(entry_price - stop_loss) / entry_price + 1e-8)
            position_size = min(position_size, balance * 0.1)

            # Simular onde o preço tocou primeiro
            high = self.df['high'].iloc[i+1]
            low = self.df['low'].iloc[i+1]
            close = self.df['close'].iloc[i+1]

            exit_price = close
            if direction == 'CALL':
                if high >= take_profit:
                    exit_price = take_profit
                elif low <= stop_loss:
                    exit_price = stop_loss
            else:  # PUT
                if low <= take_profit:
                    exit_price = take_profit
                elif high >= stop_loss:
                    exit_price = stop_loss

            # Calcular P&L
            if direction == 'CALL':
                pnl_pct = (exit_price - entry_price) / entry_price
            else:
                pnl_pct = (entry_price - exit_price) / entry_price

            pnl = pnl_pct * position_size
            balance += pnl

            # Registrar trade
            trade = {
                'timestamp': self.df.index[i+1],
                'direction': direction,
                'entry': entry_price,
                'exit': exit_price,
                'pnl': pnl,
                'pnl_pct': pnl_pct * 100,
                'balance': balance,
                'confidence': confidence,
                'stop_loss': stop_loss,
                'take_profit': take_profit
            }
            self.checkpoint['trades'].append(trade)
            self.checkpoint['equity'].append(balance)
            self.checkpoint['timestamps'].append(self.df.index[i+1])
            self.checkpoint['last_index'] = i + 1
            self.checkpoint['balance'] = balance

            # Atualizar wins/losses
            if pnl > 0:
                self.checkpoint['wins'] += 1
            else:
                self.checkpoint['losses'] += 1

            # Checkpoint periódico
            if len(self.checkpoint['trades']) % self.checkpoint_interval == 0:
                self._save_checkpoint()
                logger.info(f"Processados {len(self.checkpoint['trades'])} trades. Saldo atual: ${balance:.2f}")

            if i % 1000 == 0:
                logger.info(f"Processado até índice {i}, saldo: {balance:.2f}")

        # Ao final (ou interrupção), salva estado final
        self._save_checkpoint()
        logger.info(f"Backtest finalizado. Total de trades: {len(self.checkpoint['trades'])}")
        return self._report()

    def _report(self):
        """Gera relatório de performance."""
        if not self.checkpoint['trades']:
            logger.warning("Nenhum trade realizado")
            return

        df_trades = pd.DataFrame(self.checkpoint['trades'])
        total_trades = len(df_trades)
        wins = df_trades[df_trades['pnl'] > 0]
        losses = df_trades[df_trades['pnl'] < 0]
        win_rate = len(wins) / total_trades * 100
        avg_win = wins['pnl'].mean() if len(wins) > 0 else 0
        avg_loss = losses['pnl'].mean() if len(losses) > 0 else 0
        profit_factor = abs(wins['pnl'].sum() / losses['pnl'].sum()) if len(losses) > 0 and losses['pnl'].sum() != 0 else np.inf
        max_drawdown = self._calculate_max_drawdown()

        returns = df_trades['pnl'] / (df_trades['balance'].shift(1) - df_trades['pnl']).fillna(1000)
        sharpe = returns.mean() / returns.std() * np.sqrt(252*24*60) if returns.std() > 0 else 0

        logger.info("="*60)
        logger.info("RESULTADOS DO BACKTEST (FUTUROS COM SIMULAÇÃO)")
        logger.info("="*60)
        logger.info(f"Total de trades: {total_trades}")
        logger.info(f"Wins: {len(wins)} | Losses: {len(losses)}")
        logger.info(f"Win Rate: {win_rate:.2f}%")
        logger.info(f"Lucro médio: ${avg_win:.2f} | Perda média: ${avg_loss:.2f}")
        logger.info(f"Profit Factor: {profit_factor:.2f}")
        logger.info(f"Max Drawdown: {max_drawdown:.2f}%")
        logger.info(f"Sharpe Ratio: {sharpe:.2f}")
        logger.info(f"Saldo final: ${self.checkpoint['balance']:.2f}")
        logger.info("="*60)

        # Salvar trades em CSV
        df_trades.to_csv('backtest_trades.csv', index=False)
        logger.info("Trades salvos em backtest_trades.csv")

        return {
            'trades': df_trades,
            'equity': self.checkpoint['equity'],
            'stats': {
                'total_trades': total_trades,
                'wins': len(wins),
                'losses': len(losses),
                'win_rate': win_rate,
                'avg_win': avg_win,
                'avg_loss': avg_loss,
                'profit_factor': profit_factor,
                'max_drawdown': max_drawdown,
                'sharpe': sharpe,
                'final_balance': self.checkpoint['balance']
            }
        }

    def _calculate_max_drawdown(self):
        if len(self.checkpoint['equity']) < 2:
            return 0
        equity_series = pd.Series(self.checkpoint['equity'])
        peak = equity_series.expanding().max()
        drawdown = (equity_series - peak) / peak * 100
        return abs(drawdown.min())

    def plot(self):
        equity_series = pd.Series(self.checkpoint['equity'], index=self.checkpoint['timestamps'])
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8))
        ax1.plot(equity_series.index, equity_series.values)
        ax1.set_title('Equity Curve')
        ax1.set_ylabel('Balance ($)')
        ax1.grid(True)

        df_trades = pd.DataFrame(self.checkpoint['trades'])
        ax2.plot(df_trades['timestamp'], df_trades['pnl'].cumsum(), label='Cumulative P&L')
        ax2.axhline(y=0, color='gray', linestyle='--')
        ax2.set_title('Cumulative P&L')
        ax2.set_ylabel('Cumulative P&L ($)')
        ax2.grid(True)

        plt.tight_layout()
        plt.show()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--symbol', type=str, default='BTCUSDT', help='Símbolo (ex: BTCUSDT)')
    parser.add_argument('--timeframe', type=str, default='1m', help='Timeframe (1m, 5m, etc.)')
    parser.add_argument('--data_file', type=str, help='Arquivo CSV com dados (opcional)')
    parser.add_argument('--start', type=str, help='Data de início (YYYY-MM-DD)')
    parser.add_argument('--end', type=str, help='Data de fim (YYYY-MM-DD)')
    parser.add_argument('--initial_balance', type=float, default=1000, help='Saldo inicial em USD')
    parser.add_argument('--risk_percent', type=float, default=1.0, help='Percentual de risco por operação')
    parser.add_argument('--checkpoint_interval', type=int, default=1000, help='Salvar checkpoint a cada N trades')
    parser.add_argument('--resume', type=str, help='Arquivo de checkpoint para retomar')
    args = parser.parse_args()

    # Carregar configuração
    config = FinalConfig()

    # Inicializar o robô (carrega modelos treinados)
    logger.info("Inicializando AIHybridFinal...")
    ai_model = AIHybridFinal(
        symbols=[args.symbol],
        config=config,
        arbitrage_integrator=None,
        load_best_config=False,
        use_openai=False,
        start_market_shield=False
    )

    # Executar backtest
    bt = FuturesBacktestCheckpoint(
        symbol=args.symbol,
        timeframe=args.timeframe,
        config=config,
        ai_model=ai_model,
        data_file=args.data_file,
        start_date=args.start,
        end_date=args.end,
        checkpoint_interval=args.checkpoint_interval,
        resume_file=args.resume
    )

    results = bt.run(
        initial_balance=args.initial_balance,
        risk_percent=args.risk_percent / 100.0
    )

    # Plotar resultados
    bt.plot()

if __name__ == "__main__":
    main()