# live_trader.py (versão com correções para dados ao vivo)

import threading
import time
from datetime import datetime, timedelta, timezone
import winsound
import pandas as pd
import numpy as np
import requests
import logging
import asyncio
import subprocess
import sys
import os
from collections import deque

from data_collector import DataCollector
from order_book_real import RealOrderBook
from risk_manager_pro import RiskManagerPro
from database import TradeDatabase

try:
    from bybit_futures_broker import BybitFuturesBroker
except ImportError:
    BybitFuturesBroker = None

# Telegram (opcional)
try:
    import telegram
    TELEGRAM_AVAILABLE = True
except ImportError:
    TELEGRAM_AVAILABLE = False

logger = logging.getLogger(__name__)

class LiveTrader:
    def __init__(self, dashboard, ai_model, config, market_type='futures'):
        self.config = config
        self.data_collector = DataCollector()
        self.ai_model = ai_model
        self.dashboard = dashboard
        self.is_running = False
        self.waiting_result = False
        self.current_position = None
        self.pending_signals = []
        self.total_trades = 0
        self.wins = 0
        self.losses = 0
        self.saldo_acumulado = 0.0

        self.order_book = RealOrderBook()
        self.risk_manager = RiskManagerPro(self.config)
        self.account_balance = 1000.0

        self.last_valid_signals = {}
        self.binance_offset = 0.0
        self.last_sync = None
        self.sync_lock = threading.Lock()
        self.waiting_lock = threading.Lock()
        self.MANUAL_OFFSET_ADJUST = 0

        self.market_type = market_type
        self.trading_paused = False

        # Configuração de horário
        self.trading_start = getattr(config, 'TRADING_HOURS_START', 9)
        self.trading_end = getattr(config, 'TRADING_HOURS_END', 21)

        # Telegram
        self.telegram_bot = None
        self.telegram_chat_id = None
        if TELEGRAM_AVAILABLE and hasattr(config, 'TELEGRAM_BOT_TOKEN') and config.TELEGRAM_BOT_TOKEN:
            try:
                self.telegram_bot = telegram.Bot(token=config.TELEGRAM_BOT_TOKEN)
                self.telegram_chat_id = config.TELEGRAM_CHAT_ID
                logger.info("🤖 Telegram bot inicializado")
            except Exception as e:
                logger.error(f"Erro ao inicializar Telegram: {e}")

        # Broker de futuros
        self.futures_broker = None
        if BybitFuturesBroker:
            self.futures_broker = BybitFuturesBroker(
                api_key=self.config.BYBIT_API_KEY,
                api_secret=self.config.BYBIT_SECRET_KEY,
                testnet=True
            )
            logger.info("BybitFuturesBroker inicializado")

        # Referência para o agente OrderFlow
        self.orderflow_agent = None
        for agent in self.ai_model.agents:
            if agent.name == "OrderFlow":
                self.orderflow_agent = agent
                logger.info("OrderFlowPredictor encontrado no ai_model")
                break

        self.duration_map = {
            '1m': 60, '5m': 300, '15m': 900, '30m': 1800,
            '1h': 3600, '4h': 14400, '1d': 86400
        }

        self.execution_timeframes = ['1m', '5m']
        self.analysis_threads = {}
        self.threads_lock = threading.Lock()

        self.virtual_balance = getattr(config, 'VIRTUAL_BALANCE_INITIAL', 100.0)
        self.virtual_risk_percent = getattr(config, 'VIRTUAL_RISK_PERCENT', 1.0) / 100.0
        self.initial_balance = self.virtual_balance

        self.daily_loss_limit_percent = getattr(config, 'DAILY_LOSS_LIMIT_PERCENT', 5.0)
        self.daily_gain_limit_percent = getattr(config, 'DAILY_GAIN_LIMIT_PERCENT', 10.0)
        self.daily_start_balance = self.virtual_balance
        self.last_reset_day = datetime.now().date()

        self.timeframe_stats = {}
        self.db = TradeDatabase()

        # Buffer para histórico de features do order book
        self.orderflow_history = deque(maxlen=100)

        # Threads
        self.position_check_thread = None
        self.time_check_thread = None

        # Controle do treinamento offline
        self.training_process = None
        self.training_lock_file = "data/training.lock"

    def _send_telegram(self, message):
        if self.telegram_bot and self.telegram_chat_id:
            try:
                self.telegram_bot.send_message(chat_id=self.telegram_chat_id, text=message)
            except Exception as e:
                logger.error(f"Erro ao enviar Telegram: {e}")

    def _check_daily_reset(self):
        today = datetime.now().date()
        if today != self.last_reset_day:
            self.daily_start_balance = self.virtual_balance
            self.last_reset_day = today
            msg = f"🔄 Limites diários resetados. Saldo inicial do dia: $ {self.daily_start_balance:.2f}"
            logger.info(msg)
            self.dashboard.log_event(msg)
            self._send_telegram(msg)

    def _check_daily_limits(self):
        if self.daily_start_balance == 0:
            return False
        current_change = ((self.virtual_balance - self.daily_start_balance) / self.daily_start_balance) * 100
        if current_change <= -self.daily_loss_limit_percent:
            msg = f"⛔ Limite diário de perda de {self.daily_loss_limit_percent}% ATINGIDO! Perda atual: {current_change:.2f}%"
            logger.warning(msg)
            self._send_telegram(msg)
            return True
        if current_change >= self.daily_gain_limit_percent:
            msg = f"🎯 Limite diário de ganho de {self.daily_gain_limit_percent}% ATINGIDO! Ganho atual: {current_change:.2f}%"
            logger.info(msg)
            self._send_telegram(msg)
            return True
        return False

    def _time_monitor(self):
        """Monitora o horário de operação, stop diário e inicia treinamento offline."""
        while self.is_running:
            now = datetime.now()
            current_hour = now.hour

            is_trading_hours = self.trading_start <= current_hour < self.trading_end

            if not is_trading_hours:
                with self.waiting_lock:
                    if not self.waiting_result:
                        self.trading_paused = True
                        logger.info(f"Fora do horário de operação ({self.trading_start}h-{self.trading_end}h). Zeus em modo de espera.")

                        # Iniciar treinamento offline se habilitado
                        if getattr(self.config, 'ENABLE_OFFLINE_TRAINING', False):
                            if self.training_process is None or self.training_process.poll() is not None:
                                if not os.path.exists(self.training_lock_file):
                                    logger.info("Iniciando treinamento offline em background...")
                                    with open(self.training_lock_file, 'w') as f:
                                        f.write(str(datetime.now()))

                                    cmd = [
                                        sys.executable, "auto_train.py",
                                        "--symbol", "BTCUSDT",
                                        "--days", "60",
                                        "--epochs", "30"
                                    ]
                                    creationflags = subprocess.CREATE_NO_WINDOW if os.name == 'nt' else 0
                                    self.training_process = subprocess.Popen(
                                        cmd,
                                        stdout=subprocess.PIPE,
                                        stderr=subprocess.PIPE,
                                        creationflags=creationflags
                                    )
                                    logger.info(f"Processo de treinamento iniciado (PID: {self.training_process.pid})")
                                else:
                                    logger.debug("Treinamento já está em execução (lock file presente).")
                time.sleep(60)
                continue
            else:
                self.trading_paused = False

            if self._check_daily_limits():
                self.trading_paused = True
                next_start = (now + timedelta(days=1)).replace(hour=self.trading_start, minute=0, second=0, microsecond=0)
                sleep_seconds = (next_start - now).total_seconds()
                logger.info(f"Limite diário atingido. Aguardando até {next_start.strftime('%d/%m %H:%M')} para reativar...")
                time.sleep(sleep_seconds)
                continue

            time.sleep(5)

    def _notify_trade(self, signal, result, pnl, balance):
        direction = signal['operacao']
        symbol = signal['par']
        entry = signal.get('preco_abertura', 'N/A')
        exit_ = signal.get('preco_fechamento', 'N/A')
        conf = signal['confianca']
        emoji = "✅" if result == 'WIN' else "❌"
        msg = (
            f"{emoji} *Trade Fechado*\n"
            f"Par: {symbol}\n"
            f"Direção: {direction}\n"
            f"Entrada: {entry}\n"
            f"Saída: {exit_}\n"
            f"Resultado: {result}\n"
            f"P&L: ${pnl:.2f}\n"
            f"Confiança: {conf:.1f}%\n"
            f"Saldo: ${balance:.2f}"
        )
        self._send_telegram(msg)

    def start(self):
        self.is_running = True
        logger.info("Iniciando Live Trading (Futuros)...")
        self.dashboard.log_event("LIVE TRADING (FUTUROS) INICIADO")
        self._send_telegram("🚀 Zeus iniciou o Live Trading!")

        self.order_book.start(self.config.SYMBOLS)

        self.time_check_thread = threading.Thread(target=self._time_monitor, daemon=True)
        self.time_check_thread.start()

        selected_tfs = self.dashboard.get_selected_timeframes()
        active_tfs = []

        for tf in self.config.TIMEFRAMES:
            if tf not in selected_tfs:
                logger.info(f"   Timeframe {tf} nao selecionado - ignorando")
                continue
            active_tfs.append(tf)
            self._start_analysis_thread(tf)

        if active_tfs:
            self.dashboard.log_event(f"Monitorando timeframes: {', '.join(active_tfs)}")
            self.dashboard.log_event(f"Execução permitida apenas em: {', '.join(self.execution_timeframes)}")
        else:
            self.dashboard.log_event("⚠️ Nenhum timeframe selecionado para live trading!")

        self.position_check_thread = threading.Thread(target=self._monitor_positions, daemon=True)
        self.position_check_thread.start()

        def sync_loop():
            while self.is_running:
                time.sleep(30)
                pass
        threading.Thread(target=sync_loop, daemon=True).start()

        def watchdog():
            while self.is_running:
                time.sleep(5)
                with self.threads_lock:
                    for tf, thread in list(self.analysis_threads.items()):
                        if not thread.is_alive():
                            logger.warning(f"Thread do timeframe {tf} morreu. Reiniciando...")
                            self._start_analysis_thread(tf)
        threading.Thread(target=watchdog, daemon=True).start()

        while self.is_running:
            time.sleep(1)

        logger.info("Live Trading finalizado.")

    def _start_analysis_thread(self, timeframe):
        thread = threading.Thread(target=self._analyze_timeframe, args=(timeframe,))
        thread.daemon = True
        thread.start()
        with self.threads_lock:
            self.analysis_threads[timeframe] = thread
        logger.info(f"Thread para timeframe {timeframe} iniciada.")

    def _get_order_book_dict(self):
        order_book_dict = {}
        for symbol in self.config.SYMBOLS:
            try:
                ob_data = self.order_book.get_order_book(symbol)
                if ob_data:
                    order_book_dict[symbol] = ob_data
            except Exception as e:
                logger.error(f"Erro ao obter order book para {symbol}: {e}")
        return order_book_dict

    def _get_candle_start(self, now_utc, timeframe):
        duration = self.duration_map.get(timeframe, 300)
        ts = int(now_utc.timestamp())
        start_ts = (ts // duration) * duration
        return datetime.fromtimestamp(start_ts, tz=timezone.utc)

    def _analyze_timeframe(self, timeframe):
        logger.info(f"   Analisando timeframe {timeframe}...")
        self.last_valid_signals[timeframe] = []

        while self.is_running:
            if self.trading_paused:
                time.sleep(1)
                continue

            try:
                with self.waiting_lock:
                    if self.current_position is not None:
                        time.sleep(0.5)
                        continue

                now_utc = datetime.now(timezone.utc)
                local_time = now_utc - timedelta(hours=3)

                candle_start_utc = self._get_candle_start(now_utc, timeframe)
                candle_end_utc = candle_start_utc + timedelta(seconds=self.duration_map[timeframe])

                seconds_to_end = (candle_end_utc - now_utc).total_seconds()
                analyzing_period = (seconds_to_end > 10)
                send_moment = (seconds_to_end <= 30) and (seconds_to_end > 0)  # aumentado para 30 segundos

                if analyzing_period:
                    df_dict = {}
                    for symbol in self.config.SYMBOLS:
                        # Forçando fonte 'binance' para dados reais (mais estável)
                        source = 'binance'  # <-- ALTERADO: usar binance para todos (também funciona para futuros)
                        # Se preferir Bybit, use 'bybit' – mas certifique-se de que a API está funcionando

                        try:
                            df = self.data_collector.get_live_data(symbol, timeframe, limit=500, source=source)  # aumentado para 500 candles
                            if df is not None and len(df) > 100:
                                df_dict[symbol] = df
                                # Log para ver o último timestamp
                                logger.debug(f"Dados {symbol} {timeframe}: último candle {df.index[-1]} (UTC)")
                        except Exception as e:
                            logger.error(f"Erro ao obter dados live para {symbol} {timeframe} (fonte={source}): {e}")

                    order_book_dict = self._get_order_book_dict()

                    if self.orderflow_agent and order_book_dict:
                        for symbol, ob_data in order_book_dict.items():
                            self._process_orderbook_tick(symbol, ob_data)

                    if df_dict:
                        selected_timeframes = None
                        if hasattr(self.dashboard, 'get_selected_timeframes'):
                            selected_timeframes = self.dashboard.get_selected_timeframes()

                        try:
                            decisions = self.ai_model.analyze_candles(df_dict, order_book_dict, selected_timeframes=selected_timeframes)
                        except Exception as e:
                            logger.error(f"Erro na análise de candles: {e}")
                            decisions = {}

                        for symbol, decision in decisions.items():
                            pred = decision['prediction']
                            conf = decision['confidence']
                            if pred != 'HOLD' and conf >= 65:
                                self.last_valid_signals[timeframe].append((symbol, decision))
                                logger.info(f"Sinal detectado: {timeframe} as {now_utc.strftime('%H:%M:%S')} UTC / {local_time.strftime('%H:%M:%S')} BR {symbol} {pred} conf {conf:.1f}")

                if send_moment and self.last_valid_signals.get(timeframe):
                    if timeframe not in self.execution_timeframes:
                        logger.info(f"Sinal ignorado para execução: timeframe {timeframe} não permitido para trades")
                        self.last_valid_signals[timeframe] = []
                        continue

                    with self.waiting_lock:
                        if self.current_position is not None:
                            self.last_valid_signals[timeframe] = []
                            continue

                    best_signal = max(self.last_valid_signals[timeframe], key=lambda x: x[1]['confidence'])
                    symbol, decision = best_signal
                    pred = decision['prediction']
                    conf = decision['confidence']
                    analysis = decision['analysis']
                    patterns = decision.get('patterns', [])
                    action = decision.get('action')
                    log_prob = decision.get('log_prob')
                    probs = decision.get('probs')
                    explicacao = decision.get('explicacao', '')
                    context_vec = decision.get('context_vec', None)

                    if patterns:
                        self.dashboard.update_from_ai({'patterns': patterns})

                    next_candle_start_utc = candle_end_utc

                    logger.info(f"Enviando sinal {timeframe} as {now_utc.strftime('%H:%M:%S')} UTC / {local_time.strftime('%H:%M:%S')} BR para entrada em {next_candle_start_utc.strftime('%H:%M:%S')} UTC")

                    local_time_signal = next_candle_start_utc - timedelta(hours=3)
                    signal = {
                        'par': symbol,
                        'operacao': pred,
                        'entrada': local_time_signal.strftime('%H:%M:%S'),
                        'entrada_utc': next_candle_start_utc.strftime('%H:%M:%S'),
                        'timeframe': timeframe.upper(),
                        'analise': analysis,
                        'confianca': conf,
                        'resultado': 'Aguardando...',
                        'timestamp': local_time.strftime('%H:%M:%S'),
                        'action': action,
                        'log_prob': log_prob,
                        'probs': probs,
                        'explicacao': explicacao,
                        'context_vec': context_vec
                    }

                    self._send_signal_formatted(signal)
                    self.current_signal = signal

                    time_to_entry = (next_candle_start_utc - datetime.now(timezone.utc)).total_seconds()
                    if time_to_entry > 0:
                        logger.info(f"Aguardando {time_to_entry:.1f}s para entrada no próximo candle...")
                        time.sleep(time_to_entry)

                    self._execute_order(signal)

                    self.last_valid_signals[timeframe] = []

                time.sleep(0.1)

            except Exception as e:
                logger.error(f"Erro na thread de análise do timeframe {timeframe}: {e}", exc_info=True)
                time.sleep(1)

    def _send_signal_formatted(self, signal):
        som_ativado = True
        if hasattr(self.dashboard, 'get_som_status'):
            som_ativado = self.dashboard.get_som_status()

        if som_ativado:
            try:
                winsound.Beep(1000, 300)
                winsound.Beep(1200, 200)
                logger.info("Som do sinal ATIVADO")
            except:
                logger.warning("Erro ao emitir som (continua sem som)")
        else:
            logger.info("Som do sinal DESATIVADO (silencioso)")

        risk_amount = round(self.virtual_balance * self.virtual_risk_percent, 2)
        signal['tamanho'] = risk_amount

        logger.info(f"\n{'='*70}")
        logger.info(f"NOVO SINAL!")
        logger.info(f"PAR: {signal['par']}")
        logger.info(f"OPERACAO: {signal['operacao']}")
        logger.info(f"ENTRADA: {signal['entrada']} (proximo candle) - Brasilia")
        logger.info(f"TIMEFRAME: {signal['timeframe']}")
        logger.info(f"RISCO: $ {risk_amount:.2f} ({self.virtual_risk_percent*100:.1f}% da banca)")
        logger.info(f"{'-'*70}")
        logger.info(f"ANALISE COMPLETA:")
        analise_parts = signal['analise'].split(' | ')
        for part in analise_parts:
            logger.info(f"   {part}")
        if signal.get('explicacao'):
            logger.info(f"   EXPLICAÇÃO: {signal['explicacao']}")
        logger.info(f"{'-'*70}")
        logger.info(f"CONFIANCA: {signal['confianca']:.1f}%")
        logger.info(f"{'='*70}\n")

        self.dashboard.add_signal_formatted(signal)

    def _calculate_stop_take(self, entry_price, direction, confidence, atr=None):
        if atr is None or atr == 0:
            atr = entry_price * 0.005
        confidence_factor = 0.5 + (confidence / 100) * 1.0
        stop_distance = atr * 1.5 / confidence_factor
        take_distance = atr * 3.0 * confidence_factor
        if direction == 'CALL':
            stop_loss = entry_price - stop_distance
            take_profit = entry_price + take_distance
        else:
            stop_loss = entry_price + stop_distance
            take_profit = entry_price - take_distance
        return round(stop_loss, 2), round(take_profit, 2)

    def _execute_order(self, signal):
        if self.futures_broker is None:
            logger.error("Broker de futuros não disponível.")
            return

        # LOG EXPLÍCITO SOBRE O AMBIENTE DE EXECUÇÃO
        if self.futures_broker.testnet:
            logger.info(f"🟡 BYBIT TESTNET: Enviando ordem {signal['operacao']} {signal['par']} "
                        f"tamanho {signal['tamanho']} USD (confiança {signal['confianca']:.1f}%)")
        else:
            logger.warning(f"🔴 BYBIT MAINNET (REAL): Enviando ordem {signal['operacao']} {signal['par']} "
                           f"tamanho {signal['tamanho']} USD - VERIFIQUE SE É MESMO O QUE DESEJA!")

        self._check_daily_reset()
        if self._check_daily_limits():
            logger.warning("Limite diário atingido. Operação bloqueada.")
            return

        direction = signal['operacao']
        symbol = signal['par']
        size = signal['tamanho']
        confidence = signal['confianca']

        side = 'Buy' if direction == 'CALL' else 'Sell'
        leverage = max(1, int(confidence / 10))

        ticker = self.futures_broker.session.get_tickers(category="linear", symbol=symbol)
        if ticker['retCode'] != 0:
            logger.error("Não foi possível obter preço atual")
            return
        current_price = float(ticker['result']['list'][0]['markPrice'])

        atr = current_price * 0.005
        stop_loss, take_profit = self._calculate_stop_take(current_price, direction, confidence, atr)

        logger.info(f"Abrindo posição: {side} {symbol} {size} USD, alavancagem {leverage}x, SL: {stop_loss}, TP: {take_profit}")

        try:
            self.futures_broker.set_leverage(leverage)
            order = self.futures_broker.session.place_order(
                category="linear",
                symbol=symbol,
                side=side,
                orderType="Market",
                qty=str(round(size / current_price, 3)),
                timeInForce="GoodTillCancel",
                positionIdx=0
            )
            if order['retCode'] != 0:
                logger.error(f"Erro ao abrir posição: {order}")
                return

            stop_side = "Sell" if side == "Buy" else "Buy"
            sl_order = self.futures_broker.session.place_order(
                category="linear",
                symbol=symbol,
                side=stop_side,
                orderType="StopLoss",
                qty=str(round(size / current_price, 3)),
                stopLoss=str(stop_loss),
                timeInForce="GoodTillCancel",
                reduceOnly=True,
                positionIdx=0
            )
            if sl_order['retCode'] != 0:
                logger.warning(f"Falha ao colocar stop-loss: {sl_order}")

            tp_order = self.futures_broker.session.place_order(
                category="linear",
                symbol=symbol,
                side=stop_side,
                orderType="TakeProfit",
                qty=str(round(size / current_price, 3)),
                takeProfit=str(take_profit),
                timeInForce="GoodTillCancel",
                reduceOnly=True,
                positionIdx=0
            )
            if tp_order['retCode'] != 0:
                logger.warning(f"Falha ao colocar take-profit: {tp_order}")

            self.current_position = {
                'symbol': symbol,
                'side': side,
                'entry_price': current_price,
                'size': size,
                'stop_loss': stop_loss,
                'take_profit': take_profit,
                'position_idx': 0,
                'open_time': datetime.now()
            }
            logger.info(f"Posição aberta com sucesso: {self.current_position}")

        except Exception as e:
            logger.error(f"Exceção ao abrir posição: {e}")

    def _monitor_positions(self):
        while self.is_running:
            try:
                if self.current_position is not None:
                    positions = self.futures_broker.session.get_positions(
                        category="linear",
                        symbol=self.current_position['symbol']
                    )
                    if positions['retCode'] == 0:
                        pos_list = positions['result']['list']
                        if pos_list and float(pos_list[0]['size']) != 0:
                            pass
                        else:
                            self._close_position()
            except Exception as e:
                logger.error(f"Erro no monitoramento de posições: {e}")
            time.sleep(2)

    def _close_position(self):
        if self.current_position is None:
            return

        pos = self.current_position
        symbol = pos['symbol']
        side = pos['side']
        entry = pos['entry_price']
        size = pos['size']

        try:
            trades = self.futures_broker.session.get_executions(
                category="linear",
                symbol=symbol,
                limit=1
            )
            if trades['retCode'] == 0 and trades['result']['list']:
                last_trade = trades['result']['list'][0]
                exit_price = float(last_trade['execPrice'])
            else:
                ticker = self.futures_broker.session.get_tickers(category="linear", symbol=symbol)
                exit_price = float(ticker['result']['list'][0]['markPrice'])
        except Exception as e:
            logger.error(f"Erro ao obter preço de saída: {e}")
            exit_price = entry

        if side == 'Buy':
            profit_loss = (exit_price - entry) / entry * size
        else:
            profit_loss = (entry - exit_price) / entry * size

        result = 'WIN' if profit_loss > 0 else 'LOSS'

        self.total_trades += 1
        if result == 'WIN':
            self.wins += 1
            self.saldo_acumulado += profit_loss
            self.virtual_balance += profit_loss
        else:
            self.losses += 1
            self.saldo_acumulado += profit_loss
            self.virtual_balance += profit_loss

        win_rate = (self.wins / self.total_trades * 100) if self.total_trades > 0 else 0

        tf_key = 'unknown'
        if tf_key not in self.timeframe_stats:
            self.timeframe_stats[tf_key] = {'wins': 0, 'losses': 0, 'total': 0}
        self.timeframe_stats[tf_key]['total'] += 1
        if result == 'WIN':
            self.timeframe_stats[tf_key]['wins'] += 1
        else:
            self.timeframe_stats[tf_key]['losses'] += 1

        self.risk_manager.record_result(result, profit_loss)

        try:
            trade_data = {
                'timestamp': datetime.now().isoformat(),
                'symbol': symbol,
                'direction': 'CALL' if side == 'Buy' else 'PUT',
                'entry_price': entry,
                'exit_price': exit_price,
                'result': result,
                'confidence': 0,
                'timeframe': '1m',
                'market': self.market_type,
                'entry_second': pos['open_time'].second,
                'size': size,
                'profit_loss': profit_loss
            }
            self.db.insert_trade(trade_data)
        except Exception as e:
            logger.error(f"Erro ao inserir trade no banco: {e}")

        try:
            self.ai_model.update_with_result(
                symbol=symbol,
                prediction='CALL' if side == 'Buy' else 'PUT',
                result=result,
                timeframe='1m',
                entry_second=pos['open_time'].second,
                action=None,
                log_prob=None,
                probs=None,
                entry_price=entry,
                exit_price=exit_price,
                context_vec=self.current_signal.get('context_vec') if self.current_signal else None
            )
        except Exception as e:
            logger.error(f"Erro ao atualizar IA com resultado: {e}")

        if self.current_signal:
            self._notify_trade(self.current_signal, result, profit_loss, self.virtual_balance)

        self.dashboard.update_from_ai({
            'stats': {
                'total': self.total_trades,
                'wins': self.wins,
                'losses': self.losses,
                'win_rate': win_rate,
                'balance': self.virtual_balance
            },
            'timeframe_stats': self.timeframe_stats
        })

        logger.info(f"\n{'='*70}")
        logger.info(f"POSIÇÃO FECHADA")
        logger.info(f"PAR: {symbol}")
        logger.info(f"DIREÇÃO: {side}")
        logger.info(f"ENTRADA: {entry:.2f} | SAÍDA: {exit_price:.2f}")
        logger.info(f"RESULTADO: {result} | P&L: {profit_loss:.2f} USD")
        logger.info(f"SALDO VIRTUAL ATUAL: $ {self.virtual_balance:.2f}")
        logger.info(f"TAXA DE ACERTO ATUAL: {win_rate:.1f}%")
        logger.info(f"{'='*70}\n")

        self.current_position = None
        self.current_signal = None

    def _process_orderbook_tick(self, symbol, ob_data):
        if self.orderflow_agent is None:
            return
        try:
            features = self.orderflow_agent._extract_features(ob_data)
            if features:
                self.orderflow_history.append(features)
        except Exception as e:
            logger.error(f"Erro ao processar order book tick: {e}")

    def stop(self):
        self.is_running = False
        self.order_book.stop()
        if self.current_position is not None and self.futures_broker:
            try:
                self.futures_broker.close_position()
            except Exception as e:
                logger.error(f"Erro ao fechar posição no stop: {e}")

        if self.training_process and self.training_process.poll() is None:
            logger.info("Encerrando processo de treinamento...")
            self.training_process.terminate()
            self.training_process = None
        if os.path.exists(self.training_lock_file):
            os.remove(self.training_lock_file)

        self._send_telegram("⏹️ Zeus foi parado.")
        logger.info("Live Trading parado")
        self.dashboard.log_event("Live Trading parado")