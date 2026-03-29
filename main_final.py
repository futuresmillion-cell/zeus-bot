#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
ROBÔ TRADER FINAL - PAINEL DE CONTROLE UNIFICADO
"""

import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
import warnings
warnings.filterwarnings('ignore')

import sys
import threading
import subprocess
import time
import numpy as np
from datetime import datetime
import tkinter as tk
from tkinter import ttk

# Configurar logging ANTES de qualquer outra importação
from logging_config import setup_logging
logger = setup_logging()

from config_final import FinalConfig
from data_collector import DataCollector
from ai_hybrid_final import AIHybridFinal
from live_trader import LiveTrader
from order_book_real import RealOrderBook
from dashboard_visual import VisualDashboard
from arbitrage_max import ArbitrageIntegrator

class FinalTradingBot:
    def __init__(self):
        print("="*60)
        print("🤖 ZEUS - PAINEL DE CONTROLE 2026")
        print("="*60)

        self.config = FinalConfig()
        self.is_running = True
        self.backtest_running = False
        self.live_running = False
        self.best_accuracy = 0

        self.ai_final = AIHybridFinal(
            self.config.SYMBOLS,
            self.config,
            arbitrage_integrator=None,
            load_best_config=True
        )

        self.data_collector = DataCollector()
        self.arbitrage = ArbitrageIntegrator(self.config, self.ai_final)
        self.order_book = RealOrderBook()
        self.order_book.start(self.config.SYMBOLS)

        # Cria a janela principal ANTES de qualquer variável Tkinter
        self.root = tk.Tk()
        self.dashboard = VisualDashboard(self.root, config=self.config)

        # === HABILITAR BOTÃO LIVE PARA TESTES ===
        self.dashboard.btn_live.config(state='normal')

        # Agora podemos criar a variável de controle (com a raiz já existente)
        self.market_type = tk.StringVar(value="opcoes")

        # Passa o valor atual da variável e a configuração para o LiveTrader (CORRIGIDO)
        self.live_trader = LiveTrader(
            dashboard=self.dashboard,
            ai_model=self.ai_final,
            config=self.config,
            market_type=self.market_type.get()   # agora dinâmico
        )

        self._setup_control_buttons()
        self.active_tasks = {}

        print("✅ Componentes inicializados")
        print("📊 Dashboard abrindo...\n")

        threading.Thread(target=self._update_data, daemon=True).start()

    def _setup_control_buttons(self):
        control_frame = ttk.LabelFrame(self.root, text="🎮 Controle de Operações")
        control_frame.pack(pady=10, fill='x', padx=10)

        # ===== Opções Binárias =====
        ob_frame = ttk.LabelFrame(control_frame, text="📉 Opções Binárias")
        ob_frame.pack(side='left', padx=5, pady=5, fill='y', expand=True)

        ttk.Button(ob_frame, text="📈 Treinar OB",
                   command=lambda: self.start_task('train', 'opcoes')).pack(padx=5, pady=2, fill='x')
        ttk.Button(ob_frame, text="📊 Backtest OB",
                   command=lambda: self.start_task('backtest', 'opcoes')).pack(padx=5, pady=2, fill='x')
        ttk.Button(ob_frame, text="🔴 Live OB",
                   command=lambda: self.start_task('live', 'opcoes')).pack(padx=5, pady=2, fill='x')

        # ===== Futuros =====
        fut_frame = ttk.LabelFrame(control_frame, text="📈 Futuros")
        fut_frame.pack(side='left', padx=5, pady=5, fill='y', expand=True)

        ttk.Button(fut_frame, text="📈 Treinar Futuros",
                   command=lambda: self.start_task('train', 'futures')).pack(padx=5, pady=2, fill='x')
        ttk.Button(fut_frame, text="📊 Backtest Futuros",
                   command=lambda: self.start_task('backtest', 'futures')).pack(padx=5, pady=2, fill='x')
        ttk.Button(fut_frame, text="🔴 Live Futuros",
                   command=lambda: self.start_task('live', 'futures')).pack(padx=5, pady=2, fill='x')

        # ===== Seletor de Mercado e Botões de sistema =====
        system_frame = ttk.Frame(control_frame)
        system_frame.pack(side='right', padx=10)

        # Seletor de mercado
        market_label = ttk.Label(system_frame, text="Mercado para Live:")
        market_label.pack(pady=2)
        market_combo = ttk.Combobox(system_frame, textvariable=self.market_type,
                                    values=["opcoes", "futures"], state="readonly", width=10)
        market_combo.pack(pady=2)
        market_combo.bind('<<ComboboxSelected>>', self.on_market_change)

        ttk.Button(system_frame, text="💾 Backup",
                   command=self.start_backup).pack(pady=2, fill='x')
        ttk.Button(system_frame, text="⏹️ Parar Tudo",
                   command=self.stop_all_tasks).pack(pady=2, fill='x')

    def on_market_change(self, event):
        self.live_trader.market_type = self.market_type.get()
        self.dashboard.log_event(f"Mercado alterado para: {self.market_type.get()}")

    def start_backup(self):
        task_id = f"backup_{datetime.now().strftime('%H%M%S')}"
        thread = threading.Thread(target=self._run_backup, args=(task_id,), daemon=True)
        thread.start()
        self.active_tasks[task_id] = thread
        self.dashboard.log_event(f"💾 Backup iniciado (ID: {task_id})")

    def _run_backup(self, task_id):
        try:
            script_path = os.path.join(os.path.dirname(__file__), "backup_robot.py")

            if not os.path.exists(script_path):
                self.dashboard.log_event("⚠️ Script backup_robot.py não encontrado. Executando backup interno...")
                self._backup_internal()
            else:
                process = subprocess.Popen(
                    [sys.executable, script_path],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    universal_newlines=True,
                    bufsize=1,
                    encoding='utf-8'
                )
                for line in iter(process.stdout.readline, ''):
                    if line:
                        self.dashboard.log_event(f"[backup] {line.strip()}")
                process.wait()
                if process.returncode == 0:
                    self.dashboard.log_event(f"✅ Backup concluído com sucesso (ID: {task_id})")
                else:
                    self.dashboard.log_event(f"❌ Backup falhou com código {process.returncode}")
        except Exception as e:
            self.dashboard.log_event(f"❌ Erro no backup: {str(e)}")
        finally:
            if task_id in self.active_tasks:
                del self.active_tasks[task_id]

    def _backup_internal(self):
        import shutil
        import zipfile
        from datetime import datetime

        backup_name = f"backup_robot_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        backup_dir = f"C:/RoboTrader_Backups/{backup_name}"
        os.makedirs(backup_dir, exist_ok=True)

        shutil.copytree(".", backup_dir, ignore=shutil.ignore_patterns(
            "__pycache__", "*.pyc", ".git", "venv", ".venv", "data/*.csv"
        ))

        zip_path = f"{backup_dir}.zip"
        with zipfile.ZipFile(zip_path, 'w', zipfile.ZIP_DEFLATED) as zipf:
            for root, dirs, files in os.walk(backup_dir):
                for file in files:
                    zipf.write(os.path.join(root, file),
                               os.path.relpath(os.path.join(root, file), backup_dir))

        self.dashboard.log_event(f"✅ Backup interno salvo em: {zip_path}")

    def start_task(self, task_type, market):
        task_id = f"{task_type}_{market}_{datetime.now().strftime('%H%M%S')}"

        if task_type == 'train':
            target = self._run_training
        elif task_type == 'backtest':
            target = self._run_backtest
        elif task_type == 'live':
            target = self._run_live
        else:
            self.dashboard.log_event(f"❌ Tipo de tarefa inválido: {task_type}")
            return

        thread = threading.Thread(target=target, args=(task_id, market), daemon=True)
        thread.start()
        self.active_tasks[task_id] = thread
        self.dashboard.log_event(f"✅ Tarefa iniciada: {task_type} {market} (ID: {task_id})")

    def _run_training(self, task_id, market):
        self.dashboard.log_event(f"📈 Iniciando treinamento para {market}...")
        script = "train_ppo_end2end_curriculum.py"
        cmd = [sys.executable, script, "--market", market]

        try:
            process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                bufsize=1,
                universal_newlines=False,  # não decodificar automaticamente
            )
            for line in iter(process.stdout.readline, b''):
                try:
                    decoded = line.decode('utf-8', errors='replace').rstrip()
                    if decoded:
                        self.dashboard.log_event(f"[{market} treino] {decoded}")
                except Exception as e:
                    self.dashboard.log_event(f"[{market} treino] [erro decodificação]")
            process.wait()
            if process.returncode == 0:
                self.dashboard.log_event(f"🏁 Treinamento {market} concluído (ID: {task_id})")
            else:
                self.dashboard.log_event(f"❌ Treinamento {market} falhou com código {process.returncode}")
        except Exception as e:
            self.dashboard.log_event(f"❌ Erro no treinamento {market}: {str(e)}")
        finally:
            if task_id in self.active_tasks:
                del self.active_tasks[task_id]

    def _run_backtest(self, task_id, market):
        if self.backtest_running:
            self.dashboard.log_event("⚠️ Já existe um backtest em execução. Aguarde.")
            return

        self.backtest_running = True
        self.dashboard.log_event(f"📊 Iniciando backtest para {market}...")

        try:
            self._run_backtest_logic(market)
        except Exception as e:
            self.dashboard.log_event(f"❌ Erro no backtest: {str(e)}")
        finally:
            self.backtest_running = False
            if task_id in self.active_tasks:
                del self.active_tasks[task_id]

    def _run_backtest_logic(self, market):
        total_loops = 5000
        saldo_acumulado = 0.0
        total_trades_global = 0
        wins_global = 0
        losses_global = 0
        self.best_accuracy = 0

        for loop in range(1, total_loops + 1):
            if not self.backtest_running:
                break

            self.dashboard.update_backtest_progress(loop, total_loops, 0)
            self.dashboard.log_event(f"📊 Loop {loop}/{total_loops} iniciado...")

            all_data = []
            selected_tfs = self.dashboard.get_selected_timeframes()
            for symbol in self.config.SYMBOLS:
                for tf in selected_tfs:
                    self.dashboard.log_event(f"📥 Coletando {symbol} {tf}...")
                    try:
                        df = self.data_collector.fetch_historical_data(symbol, tf, limit=1000)
                    except Exception as e:
                        self.dashboard.log_event(f"❌ Erro ao coletar {symbol} {tf}: {e}")
                        continue
                    if df is not None and len(df) > 100:
                        if len(df) < 200:
                            self.dashboard.log_event(f"⚠️ Dados limitados para {symbol} {tf}: apenas {len(df)} candles")
                        df['symbol'] = symbol
                        df['timeframe'] = tf
                        all_data.append(df)
                    else:
                        self.dashboard.log_event(f"❌ Falha ao coletar dados para {symbol} {tf}")
                    time.sleep(0.5)

            if not all_data:
                self.dashboard.log_event("❌ Erro ao coletar dados")
                return

            self.dashboard.log_event("🧪 Testando estratégia...")
            total_trades_loop = 0
            correct_trades_loop = 0
            wins_loop = 0
            losses_loop = 0

            for df in all_data:
                symbol = df['symbol'].iloc[0]
                timeframe = df['timeframe'].iloc[0]
                self.dashboard.log_event(f"   Analisando {symbol} {timeframe}...")
                for i in range(100, len(df)-1, 10):
                    current_data = df.iloc[:i]
                    df_dict = {symbol: current_data}
                    try:
                        decisions = self.ai_final.analyze_candles(df_dict, {})
                    except Exception as e:
                        self.dashboard.log_event(f"   Erro na análise: {e}")
                        continue
                    if symbol in decisions:
                        dec = decisions[symbol]
                        if dec['prediction'] != 'HOLD' and dec['confidence'] >= 65:
                            total_trades_loop += 1
                            entry = df['open'].iloc[i+1]
                            exit_ = df['close'].iloc[i+1]
                            if (dec['prediction'] == 'CALL' and exit_ > entry) or \
                               (dec['prediction'] == 'PUT' and exit_ < entry):
                                result = 'WIN'
                                correct_trades_loop += 1
                                wins_loop += 1
                            else:
                                result = 'LOSS'
                                losses_loop += 1

                            try:
                                self.ai_final.update_with_result(
                                    symbol=symbol,
                                    prediction=dec['prediction'],
                                    result=result,
                                    timeframe=timeframe,
                                    entry_second=0,
                                    action=dec.get('action'),
                                    log_prob=dec.get('log_prob'),
                                    probs=dec.get('probs'),
                                    entry_price=entry,
                                    exit_price=exit_
                                )
                            except Exception as e:
                                self.dashboard.log_event(f"   Erro ao atualizar resultado: {e}")

                            if total_trades_loop % 50 == 0 and total_trades_loop > 0:
                                current_acc_loop = (correct_trades_loop / total_trades_loop) * 100
                                self.dashboard.log_event(f"      📈 Acurácia parcial no loop: {current_acc_loop:.1f}% ({correct_trades_loop}/{total_trades_loop})")
                                self.dashboard.update_backtest_progress(loop, total_loops, current_acc_loop)
                    if i % 500 == 0:
                        time.sleep(0.1)

            total_trades_global += total_trades_loop
            wins_global += wins_loop
            losses_global += losses_loop
            saldo_acumulado = wins_global * 0.80 - losses_global * 1.00
            accuracy_global = (wins_global / total_trades_global * 100) if total_trades_global > 0 else 0

            if accuracy_global > self.best_accuracy:
                self.best_accuracy = accuracy_global

            self.dashboard.update_from_ai({
                'best_accuracy': self.best_accuracy,
                'stats': {
                    'total': total_trades_global,
                    'wins': wins_global,
                    'losses': losses_global,
                    'win_rate': accuracy_global,
                    'balance': saldo_acumulado
                }
            })
            self.dashboard.update_backtest_progress(loop, total_loops, accuracy_global)

            self.dashboard.log_event(f"📊 Loop {loop}: acurácia global {accuracy_global:.1f}% (acumulado {total_trades_global} trades) | Saldo: R$ {saldo_acumulado:.2f}")
            self.dashboard.log_event(f"🏆 Melhor acurácia até agora: {self.best_accuracy:.1f}%")

            if accuracy_global >= self.config.BACKTEST_TARGET:
                self.dashboard.log_event(f"🎯 META DE {self.config.BACKTEST_TARGET}% ATINGIDA!")
                self.dashboard.backtest_complete(True)
                self.ai_final.save_all_models()
                return

            time.sleep(2)

        self.dashboard.log_event(f"⏹ Backtest finalizado. Melhor taxa: {self.best_accuracy:.1f}%")
        self.dashboard.backtest_complete(False)
        self.ai_final.save_all_models()

    def _run_live(self, task_id, market):
        if self.live_running:
            self.dashboard.log_event("⚠️ Já existe um live trading em execução. Pare-o primeiro.")
            return

        self.live_running = True
        self.live_trader.market_type = market
        self.dashboard.log_event(f"🔴 Live {market} iniciado (ID: {task_id})")

        try:
            self.live_trader.start()
        except Exception as e:
            self.dashboard.log_event(f"❌ Erro no live {market}: {str(e)}")
        finally:
            self.live_running = False
            if task_id in self.active_tasks:
                del self.active_tasks[task_id]

    def stop_all_tasks(self):
        self.backtest_running = False
        self.live_running = False
        if hasattr(self.live_trader, 'stop'):
            self.live_trader.stop()
        self.dashboard.log_event("⏹️ Parada solicitada para todas as tarefas.")
        self.active_tasks.clear()

    def _update_data(self):
        while self.is_running:
            try:
                for symbol in self.config.SYMBOLS:
                    try:
                        df = self.data_collector.get_live_data(symbol, '1m', limit=2)
                    except Exception as e:
                        logger.error(f"Erro ao obter dados live para {symbol}: {e}")
                        df = None
                    if df is not None and len(df) > 1:
                        price = df['close'].iloc[-1]
                        prev_price = df['close'].iloc[-2]
                        change = ((price - prev_price) / prev_price) * 100
                        ob_data = self.order_book.get_order_book(symbol)
                        # CORRIGIDO: verificar se ob_data e 'data' existem
                        ofi = 0
                        icebergs = 0
                        if ob_data and 'data' in ob_data:
                            ofi = ob_data['data'].get('ofi', 0)
                            icebergs = ob_data['data'].get('icebergs', 0)
                        self.dashboard.update_from_ai({
                            'symbol_data': {
                                symbol: {
                                    'price': price,
                                    'change': change,
                                    'ofi': ofi,
                                    'icebergs': icebergs,
                                    'spoofing': 0
                                }
                            }
                        })
                    time.sleep(0.5)
            except Exception as e:
                logger.error(f"Erro no loop de atualização de dados: {e}")
                time.sleep(2)

    def stop(self):
        print("\n⏹ Parando todos os sistemas...")
        self.is_running = False
        self.backtest_running = False
        self.live_running = False

        if hasattr(self, 'live_trader'):
            self.live_trader.stop()
        if hasattr(self, 'arbitrage'):
            self.arbitrage.stop()
            print("   ✅ Arbitragem parada")
        if hasattr(self, 'order_book'):
            self.order_book.stop()
        if hasattr(self, 'dashboard'):
            self.dashboard.stop()
        if hasattr(self, 'ai_final'):
            self.ai_final.save_all_models()
            print("   ✅ Modelos salvos")

        print("✅ Todos sistemas parados")

    def run(self):
        try:
            self.root.mainloop()
        except KeyboardInterrupt:
            self.stop()
        except Exception as e:
            print(f"❌ Erro: {e}")
            import traceback
            traceback.print_exc()
            self.stop()

if __name__ == "__main__":
    bot = FinalTradingBot()
    bot.run()