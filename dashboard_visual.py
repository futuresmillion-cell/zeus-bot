# dashboard_visual.py (com explicação)

import tkinter as tk
from tkinter import ttk
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
import numpy as np
from datetime import datetime
import queue
from collections import deque
import os

class VisualDashboard:
    """
    Dashboard profissional com scroll horizontal e vertical
    AGORA COM FUNDO PRETO EM TODAS AS ÁREAS e SALDO FINANCEIRO DINÂMICO
    """

    def __init__(self, root, config=None):
        self.root = root
        self.root.title("⚡ ZEUS - PAINEL COMPLETO")
        self.root.geometry("1400x850")
        self.root.configure(bg='#1f1f1f')

        # Tentar carregar ícone personalizado (se existir)
        icon_path = os.path.join(os.path.dirname(__file__), 'zeus.ico')
        if os.path.exists(icon_path):
            try:
                self.root.iconbitmap(icon_path)
            except:
                pass

        # Guardar configuração para acessar timeframes
        self.config = config

        # Timeframes disponíveis (vem da config ou padrão)
        if config and hasattr(config, 'TIMEFRAMES'):
            self.available_timeframes = config.TIMEFRAMES
        else:
            self.available_timeframes = ['1m', '5m']

        # Dicionário para armazenar variáveis dos checkboxes de timeframe
        self.timeframe_vars = {}
        # Inicialmente, todos selecionados
        for tf in self.available_timeframes:
            self.timeframe_vars[tf] = tk.BooleanVar(value=True)

        # Timeframes selecionados (atualizado dinamicamente)
        self.selected_timeframes = self.available_timeframes.copy()

        # Controle de som
        self.som_ativado = tk.BooleanVar(value=True)

        # Sinal atual
        self.current_signal_frame = None
        self.current_signal_data = None
        self.aguardando_label = None

        # Dados
        self.price_history = deque(maxlen=100)
        self.imbalance_history = deque(maxlen=50)
        self.sentiment_history = deque(maxlen=50)
        self.patterns_history = []
        self.learning_history = []

        self.wins = 0
        self.losses = 0
        self.total_trades = 0
        self.backtest_progress = 0
        self.current_accuracy = 0
        self.current_loop = 0
        self.best_accuracy = 0

        # Saldo financeiro e valores de entrada
        self.balance = 0.0
        self.risk_percent = 1.0   # percentual padrão, será atualizado pelo live_trader

        # Estatísticas por timeframe
        self.timeframe_stats = {}

        # Queue para atualizações
        self.update_queue = queue.Queue()

        # Configurar estilo escuro para ttk
        self._setup_styles()

        # Setup UI
        self.setup_ui()
        self.start_updates()

    def _setup_styles(self):
        """Configura o estilo escuro para todos os widgets ttk"""
        style = ttk.Style()
        style.theme_use('clam')

        # Cores
        bg_color = '#1f1f1f'
        fg_color = '#FFFFFF'
        highlight_color = '#FFD700'

        # Configuração geral
        style.configure('.', background=bg_color, foreground=fg_color, fieldbackground=bg_color)
        style.configure('TLabel', background=bg_color, foreground=fg_color)
        style.configure('TFrame', background=bg_color)
        style.configure('TLabelframe', background=bg_color, foreground=highlight_color)
        style.configure('TLabelframe.Label', background=bg_color, foreground=highlight_color)
        style.configure('TButton', background='#333333', foreground=fg_color)
        style.map('TButton', background=[('active', '#555555')])
        style.configure('TCheckbutton', background=bg_color, foreground=fg_color)
        style.map('TCheckbutton', background=[('active', bg_color)])

    def setup_ui(self):
        """Configura interface completa com scroll"""
        container = ttk.Frame(self.root)
        container.pack(fill=tk.BOTH, expand=True)

        self.canvas = tk.Canvas(container, bg='#1f1f1f', highlightthickness=0)
        self.v_scrollbar = ttk.Scrollbar(container, orient=tk.VERTICAL, command=self.canvas.yview)
        self.h_scrollbar = ttk.Scrollbar(container, orient=tk.HORIZONTAL, command=self.canvas.xview)

        self.canvas.configure(yscrollcommand=self.v_scrollbar.set, xscrollcommand=self.h_scrollbar.set)
        self.canvas.grid(row=0, column=0, sticky='nsew')
        self.v_scrollbar.grid(row=0, column=1, sticky='ns')
        self.h_scrollbar.grid(row=1, column=0, sticky='ew')

        container.grid_rowconfigure(0, weight=1)
        container.grid_columnconfigure(0, weight=1)

        self.main_frame = ttk.Frame(self.canvas)
        self.canvas.create_window((0, 0), window=self.main_frame, anchor='nw')
        self.main_frame.bind('<Configure>', self._on_frame_configure)

        # ========== TOPO ==========
        top_frame = ttk.Frame(self.main_frame)
        top_frame.pack(fill=tk.X, pady=5)

        title = ttk.Label(top_frame, text="⚡ ZEUS", 
                          font=('Arial', 18, 'bold'), foreground='#FFD700')
        title.pack(side=tk.LEFT, padx=10)

        self.clock_label = ttk.Label(top_frame, text=datetime.now().strftime('%H:%M:%S'),
                                      font=('Arial', 16, 'bold'), foreground='#FFD700')
        self.clock_label.pack(side=tk.RIGHT, padx=10)

        # ========== CONTROLES ==========
        button_frame = ttk.LabelFrame(self.main_frame, text="🎮 CONTROLES", padding="10")
        button_frame.pack(fill=tk.X, pady=10)

        btn_container = ttk.Frame(button_frame)
        btn_container.pack()

        self.btn_backtest = ttk.Button(btn_container, text="▶ INICIAR BACKTEST", 
                                        command=self.start_backtest, width=20)
        self.btn_backtest.pack(side=tk.LEFT, padx=5)

        self.btn_live = ttk.Button(btn_container, text="🔴 INICIAR LIVE", 
                                    command=self.start_live, width=20, state='disabled')
        self.btn_live.pack(side=tk.LEFT, padx=5)

        self.btn_stop = ttk.Button(btn_container, text="⏹ PARAR", 
                                    command=self.stop, width=20, state='disabled')
        self.btn_stop.pack(side=tk.LEFT, padx=5)

        # Som
        som_frame = ttk.Frame(button_frame)
        som_frame.pack(pady=5)

        self.chk_som = ttk.Checkbutton(som_frame, text="🔊 Som do sinal", 
                                       variable=self.som_ativado,
                                       command=self._on_som_change)
        self.chk_som.pack(side=tk.LEFT, padx=10)

        self.som_status = ttk.Label(som_frame, text="(ativado)", foreground='#00FF00')
        self.som_status.pack(side=tk.LEFT, padx=5)

        # Timeframes dinâmicos
        tf_frame = ttk.Frame(button_frame)
        tf_frame.pack(pady=5)

        ttk.Label(tf_frame, text="Timeframes para análise:", font=('Arial', 10, 'bold')).pack(side=tk.LEFT, padx=5)

        for tf in self.available_timeframes:
            cb = ttk.Checkbutton(tf_frame, text=tf.upper(), 
                                 variable=self.timeframe_vars[tf],
                                 command=self._on_tf_change)
            cb.pack(side=tk.LEFT, padx=5)

        self.tf_status = ttk.Label(tf_frame, text="", foreground='#FFD700')
        self.tf_status.pack(side=tk.LEFT, padx=10)
        self._on_tf_change()

        self.status_label = ttk.Label(button_frame, text="⚪ AGUARDANDO - Clique em INICIAR BACKTEST",
                                       font=('Arial', 11, 'bold'), foreground='#FFA500')
        self.status_label.pack(pady=5)

        # ========== PROGRESSO ==========
        progress_frame = ttk.LabelFrame(self.main_frame, text="📊 PROGRESSO DO BACKTEST", padding="5")
        progress_frame.pack(fill=tk.X, pady=5)

        self.progress_bar = ttk.Progressbar(progress_frame, length=1200, mode='determinate', maximum=100)
        self.progress_bar.pack(pady=5)

        self.progress_label = ttk.Label(progress_frame, text="Loop 0/5 - 0% - Meta: 80%")
        self.progress_label.pack()

        self.backtest_status_label = ttk.Label(progress_frame, text="Aguardando início do backtest")
        self.backtest_status_label.pack()

        # ========== PAINEL DE INFORMAÇÕES ==========
        info_container = ttk.Frame(self.main_frame)
        info_container.pack(fill=tk.X, pady=10)

        # === PARES MONITORADOS ===
        pairs_frame = ttk.LabelFrame(info_container, text="📌 PARES MONITORADOS", padding="5")
        pairs_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)

        # Cabeçalho
        header = ttk.Frame(pairs_frame)
        header.pack(fill=tk.X)
        ttk.Label(header, text="PAR", width=8, font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=2)
        ttk.Label(header, text="PREÇO", width=10, font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=2)
        ttk.Label(header, text="VAR", width=7, font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=2)
        ttk.Label(header, text="OFI", width=8, font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=2)
        ttk.Label(header, text="ICE", width=5, font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=2)
        ttk.Label(header, text="SPF", width=5, font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=2)
        ttk.Label(header, text="SINAL", width=5, font=('Arial', 9, 'bold')).pack(side=tk.LEFT, padx=2)

        self.pair_labels = {}
        symbols = ['BTCUSDT', 'ETHUSDT', 'SOLUSDT', 'ADAUSDT', 'XRPUSDT']

        for symbol in symbols:
            frame = ttk.Frame(pairs_frame)
            frame.pack(fill=tk.X, pady=2)

            self.pair_labels[symbol] = {
                'price': ttk.Label(frame, text="0.00", width=10, foreground='#FFD700'),
                'change': ttk.Label(frame, text="0.00%", width=7),
                'ofi': ttk.Label(frame, text="0.00", width=8),
                'icebergs': ttk.Label(frame, text="0", width=5),
                'spoofing': ttk.Label(frame, text="0", width=5),
                'signal': ttk.Label(frame, text="⚪", font=('Arial', 14), width=4)
            }

            ttk.Label(frame, text=symbol, width=8).pack(side=tk.LEFT, padx=2)
            self.pair_labels[symbol]['price'].pack(side=tk.LEFT, padx=2)
            self.pair_labels[symbol]['change'].pack(side=tk.LEFT, padx=2)
            self.pair_labels[symbol]['ofi'].pack(side=tk.LEFT, padx=2)
            self.pair_labels[symbol]['icebergs'].pack(side=tk.LEFT, padx=2)
            self.pair_labels[symbol]['spoofing'].pack(side=tk.LEFT, padx=2)
            self.pair_labels[symbol]['signal'].pack(side=tk.LEFT, padx=2)

        # === INDICADORES ===
        indicators_frame = ttk.LabelFrame(info_container, text="📊 INDICADORES", padding="5")
        indicators_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)

        self.indicators = {}
        indicators_list = [
            ('OFI Médio', '0.00'),
            ('Micro-price', '0'),
            ('Icebergs', '0'),
            ('Spoofing', '0'),
            ('Sentimento', '0.00'),
            ('Confiança', '0%'),
            ('Volatilidade', '0.00'),
            ('Volume Rel.', '0.00')
        ]

        for name, value in indicators_list:
            frame = ttk.Frame(indicators_frame)
            frame.pack(fill=tk.X, pady=2)
            ttk.Label(frame, text=f"{name}:", width=12).pack(side=tk.LEFT)
            self.indicators[name] = ttk.Label(frame, text=value, width=8, foreground='#FFD700')
            self.indicators[name].pack(side=tk.LEFT, padx=5)

        # === ESTATÍSTICAS ===
        stats_frame = ttk.LabelFrame(info_container, text="📈 ESTATÍSTICAS", padding="5")
        stats_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=2)

        stats_grid = ttk.Frame(stats_frame)
        stats_grid.pack(fill=tk.X, padx=2, pady=2)

        # Linha 1
        row1 = ttk.Frame(stats_grid)
        row1.pack(fill=tk.X, pady=2)
        ttk.Label(row1, text="Total:", width=6).pack(side=tk.LEFT)
        self.stats_total = ttk.Label(row1, text="0", width=5, foreground='#FFD700')
        self.stats_total.pack(side=tk.LEFT)

        ttk.Label(row1, text="Wins:", width=6).pack(side=tk.LEFT, padx=(5,0))
        self.stats_wins = ttk.Label(row1, text="0", width=5, foreground='#00FF00')
        self.stats_wins.pack(side=tk.LEFT)

        ttk.Label(row1, text="Losses:", width=6).pack(side=tk.LEFT, padx=(5,0))
        self.stats_losses = ttk.Label(row1, text="0", width=5, foreground='#FF5555')
        self.stats_losses.pack(side=tk.LEFT)

        # Linha 2
        row2 = ttk.Frame(stats_grid)
        row2.pack(fill=tk.X, pady=2)
        ttk.Label(row2, text="Win Rate:", width=6).pack(side=tk.LEFT)
        self.stats_winrate = ttk.Label(row2, text="0%", width=5, foreground='#FFD700')
        self.stats_winrate.pack(side=tk.LEFT)

        ttk.Label(row2, text="Meta:", width=6).pack(side=tk.LEFT, padx=(5,0))
        self.stats_meta = ttk.Label(row2, text="❌", width=3, font=('Arial', 10, 'bold'), foreground='#FF5555')
        self.stats_meta.pack(side=tk.LEFT)

        ttk.Label(row2, text="Acertos:", width=6).pack(side=tk.LEFT, padx=(5,0))
        self.stats_acertos = ttk.Label(row2, text="0/0", width=6)
        self.stats_acertos.pack(side=tk.LEFT)

        # Linha 3 - Melhor acurácia
        row3 = ttk.Frame(stats_grid)
        row3.pack(fill=tk.X, pady=2)
        ttk.Label(row3, text="Melhor:", width=6).pack(side=tk.LEFT)
        self.stats_best = ttk.Label(row3, text="0%", width=5, foreground='#FFD700')
        self.stats_best.pack(side=tk.LEFT)
        ttk.Label(row3, text="(acumulado)").pack(side=tk.LEFT, padx=5)

        # Linha 4 - Saldo Financeiro (agora com valores dinâmicos)
        row4 = ttk.Frame(stats_grid)
        row4.pack(fill=tk.X, pady=2)
        ttk.Label(row4, text="Saldo (R$):", width=8).pack(side=tk.LEFT)
        self.stats_balance = ttk.Label(row4, text="0.00", width=8, foreground='#FFD700')
        self.stats_balance.pack(side=tk.LEFT)
        self.stats_detalhes = ttk.Label(row4, text="", foreground='#FFD700')
        self.stats_detalhes.pack(side=tk.LEFT, padx=5)

        # Linha 5 - Estatísticas por timeframe
        row5 = ttk.Frame(stats_grid)
        row5.pack(fill=tk.X, pady=2)
        ttk.Label(row5, text="Timeframes:", width=10).pack(side=tk.LEFT)
        self.timeframe_stats_labels = {}
        for tf in self.available_timeframes:
            lbl = ttk.Label(row5, text=f"{tf}:0%", width=8)
            lbl.pack(side=tk.LEFT, padx=2)
            self.timeframe_stats_labels[tf] = lbl

        # ===== NOVO: GESTÃO DE RISCO =====
        risk_frame = ttk.LabelFrame(self.main_frame, text="⚙️ Gestão de Risco", padding="5")
        risk_frame.pack(fill=tk.X, pady=10)

        # Percentual de risco por operação
        risk_percent_frame = ttk.Frame(risk_frame)
        risk_percent_frame.pack(fill=tk.X, pady=2)
        ttk.Label(risk_percent_frame, text="Risco por operação (%):").pack(side=tk.LEFT)
        self.risk_percent_var = tk.StringVar(value="1.0")
        self.risk_percent_entry = ttk.Entry(risk_percent_frame, textvariable=self.risk_percent_var, width=5)
        self.risk_percent_entry.pack(side=tk.LEFT, padx=5)
        self.risk_percent_entry.bind('<Return>', self._on_risk_change)

        # Limite diário de perda
        daily_loss_frame = ttk.Frame(risk_frame)
        daily_loss_frame.pack(fill=tk.X, pady=2)
        ttk.Label(daily_loss_frame, text="Limite diário de perda (%):").pack(side=tk.LEFT)
        self.daily_loss_var = tk.StringVar(value="5.0")
        self.daily_loss_entry = ttk.Entry(daily_loss_frame, textvariable=self.daily_loss_var, width=5)
        self.daily_loss_entry.pack(side=tk.LEFT, padx=5)
        self.daily_loss_entry.bind('<Return>', self._on_daily_loss_change)

        # Limite diário de ganho
        daily_gain_frame = ttk.Frame(risk_frame)
        daily_gain_frame.pack(fill=tk.X, pady=2)
        ttk.Label(daily_gain_frame, text="Limite diário de ganho (%):").pack(side=tk.LEFT)
        self.daily_gain_var = tk.StringVar(value="10.0")
        self.daily_gain_entry = ttk.Entry(daily_gain_frame, textvariable=self.daily_gain_var, width=5)
        self.daily_gain_entry.pack(side=tk.LEFT, padx=5)
        self.daily_gain_entry.bind('<Return>', self._on_daily_gain_change)

        # Label para mostrar status diário
        self.daily_status_label = ttk.Label(risk_frame, text="Hoje: 0.0% (perda) / 0.0% (ganho)", foreground='#FFD700')
        self.daily_status_label.pack(pady=2)

        # Botão para reset manual
        self.reset_daily_btn = ttk.Button(risk_frame, text="Resetar limites diários", command=self._reset_daily)
        self.reset_daily_btn.pack(pady=2)

        # ========== PADRÕES DETECTADOS ==========
        patterns_frame = ttk.LabelFrame(self.main_frame, text="🎯 PADRÕES DETECTADOS", padding="5")
        patterns_frame.pack(fill=tk.X, pady=10)

        self.fig_patterns = Figure(figsize=(14, 2), facecolor='#1f1f1f')
        self.ax_patterns = self.fig_patterns.add_subplot(111)
        self.ax_patterns.set_facecolor('#1f1f1f')
        self.ax_patterns.tick_params(colors='#FFFFFF', labelsize=8)
        self.canvas_patterns = FigureCanvasTkAgg(self.fig_patterns, master=patterns_frame)
        self.canvas_patterns.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # ========== GRÁFICO DE APRENDIZADO ==========
        learning_frame = ttk.LabelFrame(self.main_frame, text="📈 EVOLUÇÃO DO APRENDIZADO", padding="5")
        learning_frame.pack(fill=tk.X, pady=10)

        self.fig_learning = Figure(figsize=(14, 2.5), facecolor='#1f1f1f')
        self.ax_learning = self.fig_learning.add_subplot(111)
        self.ax_learning.set_facecolor('#1f1f1f')
        self.ax_learning.set_title('Win Rate ao longo do tempo', color='#FFFFFF', fontsize=9)
        self.ax_learning.tick_params(colors='#FFFFFF', labelsize=7)
        self.ax_learning.set_ylabel('Win Rate (%)', color='#FFFFFF')
        self.ax_learning.set_xlabel('Número de trades', color='#FFFFFF')
        self.ax_learning.grid(True, alpha=0.3)
        self.canvas_learning = FigureCanvasTkAgg(self.fig_learning, master=learning_frame)
        self.canvas_learning.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        # ========== PESOS DOS INDICADORES ==========
        weights_frame = ttk.LabelFrame(self.main_frame, text="⚖️ PESOS DOS INDICADORES (aprendizado interno)", padding="5")
        weights_frame.pack(fill=tk.X, pady=10)

        self.weights_labels = {}
        indicators = [
            ('RSI', 'rsi'), ('MACD', 'macd'), ('Bollinger', 'bollinger'),
            ('Médias (curto)', 'moving_averages_short'), ('Médias (longo)', 'moving_averages_long'),
            ('Volume', 'volume'), ('ATR', 'atr'), ('Padrões', 'candle_patterns'),
            ('S/R', 'support_resistance'), ('Livro Ordens', 'order_book')
        ]

        for i, (label, key) in enumerate(indicators):
            lbl = ttk.Label(weights_frame, text=f"{label}:")
            lbl.grid(row=i//3, column=(i%3)*2, padx=5, pady=2, sticky='w')
            val = ttk.Label(weights_frame, text="1.0", foreground='#FFD700')
            val.grid(row=i//3, column=(i%3)*2+1, padx=5, pady=2, sticky='w')
            self.weights_labels[key] = val

        # ========== SINAL ATUAL ==========
        signals_frame = ttk.LabelFrame(self.main_frame, text="🚨 SINAL ATUAL", padding="10")
        signals_frame.pack(fill=tk.X, pady=10)
        self.signal_container = ttk.Frame(signals_frame)
        self.signal_container.pack(fill=tk.X, expand=True)
        self._show_aguardando()

        # ========== LOG DE EVENTOS ==========
        log_frame = ttk.LabelFrame(self.main_frame, text="📝 LOG DE EVENTOS", padding="5")
        log_frame.pack(fill=tk.X, pady=10)
        self.log_text = tk.Text(log_frame, height=6, bg='#1f1f1f', fg='#FFFFFF', 
                                font=('Consolas', 9), wrap=tk.WORD)
        self.log_text.pack(fill=tk.X, expand=True)
        log_scroll = ttk.Scrollbar(log_frame, orient=tk.VERTICAL, command=self.log_text.yview)
        log_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.log_text.configure(yscrollcommand=log_scroll.set)

        self.canvas.bind_all("<MouseWheel>", self._on_mousewheel)
        self.canvas.bind_all("<Shift-MouseWheel>", self._on_shift_mousewheel)

        self.log_event("⚡ Sistema Zeus iniciado. Clique em INICIAR BACKTEST para começar.")

    def _on_risk_change(self, event):
        try:
            new_val = float(self.risk_percent_var.get())
            if 0.1 <= new_val <= 100:
                self.update_queue.put({'config_update': {'risk_percent': new_val}})
                self.log_event(f"⚙️ Percentual de risco alterado para {new_val:.1f}%")
                self.risk_percent = new_val
                self._atualizar_detalhes_saldo()
            else:
                self.risk_percent_var.set("1.0")
                self.log_event("⚠️ Valor inválido para risco. Usando 1.0%")
        except ValueError:
            self.risk_percent_var.set("1.0")
            self.log_event("⚠️ Valor inválido para risco. Usando 1.0%")

    def _on_daily_loss_change(self, event):
        try:
            new_val = float(self.daily_loss_var.get())
            if 0 <= new_val <= 100:
                self.update_queue.put({'config_update': {'daily_loss_limit': new_val}})
                self.log_event(f"⚙️ Limite diário de perda alterado para {new_val:.1f}%")
            else:
                self.daily_loss_var.set("5.0")
                self.log_event("⚠️ Valor inválido para limite de perda. Usando 5.0%")
        except ValueError:
            self.daily_loss_var.set("5.0")
            self.log_event("⚠️ Valor inválido para limite de perda. Usando 5.0%")

    def _on_daily_gain_change(self, event):
        try:
            new_val = float(self.daily_gain_var.get())
            if 0 <= new_val <= 100:
                self.update_queue.put({'config_update': {'daily_gain_limit': new_val}})
                self.log_event(f"⚙️ Limite diário de ganho alterado para {new_val:.1f}%")
            else:
                self.daily_gain_var.set("10.0")
                self.log_event("⚠️ Valor inválido para limite de ganho. Usando 10.0%")
        except ValueError:
            self.daily_gain_var.set("10.0")
            self.log_event("⚠️ Valor inválido para limite de ganho. Usando 10.0%")

    def _reset_daily(self):
        self.update_queue.put({'reset_daily': True})
        self.log_event("🔄 Reset manual dos limites diários solicitado.")

    def _atualizar_detalhes_saldo(self):
        """Atualiza o texto com entrada, win e loss baseados no saldo atual e percentual de risco."""
        if self.balance <= 0:
            entrada = 0
        else:
            entrada = self.balance * (self.risk_percent / 100)
            entrada = round(entrada, 2)
        win_valor = round(entrada * 0.80, 2)
        loss_valor = round(entrada, 2)
        self.stats_detalhes.config(text=f"(Entrada: R$ {entrada:.2f}, Win: R$ {win_valor:.2f}, Loss: R$ {loss_valor:.2f})")

    def update_daily_status(self, daily_loss_pct, daily_gain_pct):
        self.daily_status_label.config(
            text=f"Hoje: {daily_loss_pct:.1f}% (perda) / {daily_gain_pct:.1f}% (ganho)",
            foreground='#FFD700'
        )

    def _show_aguardando(self):
        if self.current_signal_frame:
            self.current_signal_frame.destroy()
            self.current_signal_frame = None
        self.aguardando_frame = ttk.Frame(self.signal_container)
        self.aguardando_frame.pack(fill=tk.X, pady=20)
        ttk.Label(self.aguardando_frame, text="⏳ AGUARDANDO PRÓXIMO SINAL...", 
                  font=('Arial', 14, 'bold'), foreground='#FFD700').pack()
        self.current_signal_data = None

    def _on_som_change(self):
        if self.som_ativado.get():
            self.som_status.config(text="(ativado)", foreground='#00FF00')
            self.log_event("🔊 Som do sinal ATIVADO")
        else:
            self.som_status.config(text="(desativado)", foreground='#FF5555')
            self.log_event("🔇 Som do sinal DESATIVADO")

    def get_som_status(self):
        return self.som_ativado.get()

    def _on_tf_change(self):
        self.selected_timeframes = []
        for tf, var in self.timeframe_vars.items():
            if var.get():
                self.selected_timeframes.append(tf)
        if not self.selected_timeframes:
            first_tf = self.available_timeframes[0]
            self.timeframe_vars[first_tf].set(True)
            self.selected_timeframes = [first_tf]
        status_text = f"Analisando: {', '.join(self.selected_timeframes)}"
        self.tf_status.config(text=status_text)
        self.log_event(f"⚙️ Timeframes alterados: {status_text}")

    def get_selected_timeframes(self):
        return self.selected_timeframes.copy()

    def add_signal_formatted(self, signal):
        if hasattr(self, 'aguardando_frame') and self.aguardando_frame:
            self.aguardando_frame.destroy()
            self.aguardando_frame = None
        if self.current_signal_frame:
            self.current_signal_frame.destroy()
            self.current_signal_frame = None

        signal_frame = ttk.LabelFrame(self.signal_container, text=f"⏰ Sinal - {signal['timestamp']}", padding="10")
        signal_frame.pack(fill=tk.X, pady=5, padx=5)
        signal_frame.columnconfigure(1, weight=1)

        row = 0
        ttk.Label(signal_frame, text="PAR:", font=('Arial', 10, 'bold')).grid(row=row, column=0, sticky='w', padx=5, pady=2)
        ttk.Label(signal_frame, text=signal['par'], font=('Arial', 10, 'bold'), foreground='#FFD700').grid(row=row, column=1, sticky='w', padx=5, pady=2)
        row+=1
        ttk.Label(signal_frame, text="OPERAÇÃO:", font=('Arial', 10, 'bold')).grid(row=row, column=0, sticky='w', padx=5, pady=2)
        op_label = ttk.Label(signal_frame, text=signal['operacao'], font=('Arial', 10, 'bold'))
        op_label.grid(row=row, column=1, sticky='w', padx=5, pady=2)
        if signal['operacao'] == 'CALL':
            op_label.config(foreground='#00FF00')
        else:
            op_label.config(foreground='#FF5555')
        row+=1
        ttk.Label(signal_frame, text="ENTRADA:", font=('Arial', 10, 'bold')).grid(row=row, column=0, sticky='w', padx=5, pady=2)
        ttk.Label(signal_frame, text=f"{signal['entrada']} (próximo candle)", font=('Arial', 10), foreground='#FFFF88').grid(row=row, column=1, sticky='w', padx=5, pady=2)
        row+=1
        ttk.Label(signal_frame, text="TIMEFRAME:", font=('Arial', 10, 'bold')).grid(row=row, column=0, sticky='w', padx=5, pady=2)
        ttk.Label(signal_frame, text=signal['timeframe'], font=('Arial', 10), foreground='#FFA500').grid(row=row, column=1, sticky='w', padx=5, pady=2)
        row+=1
        ttk.Label(signal_frame, text="ANÁLISE:", font=('Arial', 10, 'bold')).grid(row=row, column=0, sticky='w', padx=5, pady=2)
        ttk.Label(signal_frame, text=signal['analise'], font=('Arial', 10), wraplength=600).grid(row=row, column=1, sticky='w', padx=5, pady=2)
        row+=1
        ttk.Label(signal_frame, text="CONFIANÇA:", font=('Arial', 10, 'bold')).grid(row=row, column=0, sticky='w', padx=5, pady=2)
        conf_label = ttk.Label(signal_frame, text=f"{signal['confianca']:.1f}%", font=('Arial', 10, 'bold'))
        conf_label.grid(row=row, column=1, sticky='w', padx=5, pady=2)
        if signal['confianca'] >= 80:
            conf_label.config(foreground='#00FF00')
        elif signal['confianca'] >= 70:
            conf_label.config(foreground='#88FF88')
        elif signal['confianca'] >= 60:
            conf_label.config(foreground='#FFFF00')
        else:
            conf_label.config(foreground='#FFA500')
        row+=1
        ttk.Label(signal_frame, text="EXPLICAÇÃO:", font=('Arial', 10, 'bold')).grid(row=row, column=0, sticky='w', padx=5, pady=2)
        explicacao_label = ttk.Label(signal_frame, text=signal.get('explicacao', ''), font=('Arial', 10), wraplength=600, justify='left')
        explicacao_label.grid(row=row, column=1, sticky='w', padx=5, pady=2)
        row+=1
        ttk.Label(signal_frame, text="RESULTADO:", font=('Arial', 10, 'bold')).grid(row=row, column=0, sticky='w', padx=5, pady=2)
        self.result_label = ttk.Label(signal_frame, text="⏳ AGUARDANDO...", font=('Arial', 10, 'bold'), foreground='#FFFF00')
        self.result_label.grid(row=row, column=1, sticky='w', padx=5, pady=2)

        self.current_signal_frame = signal_frame
        self.current_signal_data = signal
        self.current_signal_data['result_label'] = self.result_label
        self.log_event(f"🚨 NOVO SINAL: {signal['par']} - {signal['operacao']} às {signal['entrada']} ({signal['timeframe']})")

        if signal['par'] in self.pair_labels:
            if signal['operacao'] == 'CALL':
                self.pair_labels[signal['par']]['signal'].config(text="🟢", foreground='#00FF00')
            else:
                self.pair_labels[signal['par']]['signal'].config(text="🔴", foreground='#FF5555')
        self.root.update_idletasks()

    def update_signal_result_formatted(self, signal, result):
        print(f"🔍 DEBUG: Atualizando resultado para {signal['par']} - {result}")
        if self.current_signal_data and self.current_signal_frame:
            if signal['par'] in ['XRPUSDT', 'ADAUSDT']:
                if 'preco_abertura' in signal and 'preco_fechamento' in signal:
                    preco_texto = f"{signal['preco_abertura']} → {signal['preco_fechamento']}"
                else:
                    preco_texto = f"{float(signal.get('preco_abertura', 0)):.4f} → {float(signal.get('preco_fechamento', 0)):.4f}"
            else:
                if 'preco_abertura' in signal and 'preco_fechamento' in signal:
                    preco_texto = f"{signal['preco_abertura']} → {signal['preco_fechamento']}"
                else:
                    preco_texto = f"{float(signal.get('preco_abertura', 0)):.2f} → {float(signal.get('preco_fechamento', 0)):.2f}"

            if hasattr(self, 'result_label') and self.result_label:
                self.result_label.config(text=result)
                if result == 'WIN':
                    self.result_label.config(foreground='#00FF00')
                else:
                    self.result_label.config(foreground='#FF5555')

            self.log_event(f"📊 RESULTADO: {signal['par']} - {result} ({preco_texto})")

            if result == 'WIN':
                self.wins += 1
            else:
                self.losses += 1
            self.total_trades = self.wins + self.losses
            win_rate = (self.wins / self.total_trades * 100) if self.total_trades > 0 else 0
            self.learning_history.append(win_rate)
            if len(self.learning_history) > 50:
                self.learning_history = self.learning_history[-50:]
            self._update_learning_chart()

            if signal['par'] in self.pair_labels:
                self.pair_labels[signal['par']]['signal'].config(text="⚪", foreground='#FFFFFF')

            self.root.after(3000, self._show_aguardando)
        else:
            print(f"   ❌ Nenhum sinal ativo para atualizar!")
        self.root.update_idletasks()

    def _update_learning_chart(self):
        try:
            self.ax_learning.clear()
            self.ax_learning.set_facecolor('#1f1f1f')
            if len(self.learning_history) > 1:
                trades = list(range(1, len(self.learning_history) + 1))
                self.ax_learning.plot(trades, self.learning_history, color='#00FF00', linewidth=2)
                self.ax_learning.fill_between(trades, self.learning_history, 0, alpha=0.2, color='#00FF00')
                self.ax_learning.axhline(y=70, color='#FFFF00', linestyle='--', alpha=0.5, label='Meta 70%')
                self.ax_learning.axhline(y=80, color='#FFA500', linestyle='--', alpha=0.5, label='Meta 80%')
                self.ax_learning.legend(facecolor='#1f1f1f', labelcolor='white', fontsize=7)
            self.ax_learning.set_title('Evolução do Win Rate', color='white', fontsize=9)
            self.ax_learning.tick_params(colors='white', labelsize=7)
            self.ax_learning.set_ylabel('Win Rate (%)', color='white')
            self.ax_learning.set_xlabel('Trades', color='white')
            self.ax_learning.set_ylim(0, 100)
            self.ax_learning.grid(True, alpha=0.3)
            self.canvas_learning.draw()
        except Exception as e:
            print(f"Erro ao atualizar gráfico de aprendizado: {e}")

    def _on_frame_configure(self, event):
        self.canvas.configure(scrollregion=self.canvas.bbox('all'))

    def _on_mousewheel(self, event):
        self.canvas.yview_scroll(int(-1*(event.delta/120)), "units")

    def _on_shift_mousewheel(self, event):
        self.canvas.xview_scroll(int(-1*(event.delta/120)), "units")

    def start_updates(self):
        def update():
            self.clock_label.config(text=datetime.now().strftime('%H:%M:%S'))
            try:
                while True:
                    data = self.update_queue.get_nowait()
                    self._process_data(data)
            except queue.Empty:
                pass
            self._update_learning_chart()
            self.root.after(500, update)
        update()

    def _process_data(self, data):
        if 'price' in data:
            self.price_history.append(data['price'])
        if 'imbalance' in data:
            self.imbalance_history.append(data['imbalance'])
        if 'sentiment' in data:
            self.sentiment_history.append(data['sentiment'])
        if 'symbol_data' in data:
            for symbol, info in data['symbol_data'].items():
                if symbol in self.pair_labels:
                    if symbol in ['XRPUSDT', 'ADAUSDT']:
                        preco_formatado = f"{info['price']:.4f}"
                    else:
                        preco_formatado = f"{info['price']:.2f}"
                    self.pair_labels[symbol]['price'].config(text=preco_formatado)
                    change = info.get('change', 0)
                    color = '#00FF00' if change > 0 else '#FF5555' if change < 0 else '#FFFFFF'
                    self.pair_labels[symbol]['change'].config(text=f"{change:+.2f}%", foreground=color)
                    ofi = info.get('ofi', 0)
                    ofi_color = '#00FF00' if ofi > 0 else '#FF5555' if ofi < 0 else '#FFFFFF'
                    self.pair_labels[symbol]['ofi'].config(text=f"{ofi:+.3f}", foreground=ofi_color)
                    self.pair_labels[symbol]['icebergs'].config(text=str(info.get('icebergs', 0)))
                    self.pair_labels[symbol]['spoofing'].config(text=str(info.get('spoofing', 0)))

        if 'indicators' in data:
            for name, value in data['indicators'].items():
                if name in self.indicators:
                    self.indicators[name].config(text=value)

        if 'patterns' in data:
            if isinstance(data['patterns'], list):
                for pattern in data['patterns']:
                    if isinstance(pattern, dict) and 'type' in pattern:
                        self.patterns_history.append(pattern)
                if len(self.patterns_history) > 50:
                    self.patterns_history = self.patterns_history[-50:]

        if 'log' in data:
            self.log_text.insert(tk.END, f"[{datetime.now().strftime('%H:%M:%S')}] {data['log']}\n")
            self.log_text.see(tk.END)

        if 'stats' in data:
            self._update_stats(data['stats'])
            win_rate = data['stats'].get('win_rate', 0)
            self.learning_history.append(win_rate)
            if len(self.learning_history) > 50:
                self.learning_history = self.learning_history[-50:]

        if 'timeframe_stats' in data:
            self.timeframe_stats = data['timeframe_stats']
            for tf, lbl in self.timeframe_stats_labels.items():
                stats = self.timeframe_stats.get(tf, {})
                w = stats.get('wins', 0)
                t = stats.get('total', 0)
                win_rate = (w / t * 100) if t > 0 else 0
                lbl.config(text=f"{tf}:{win_rate:.0f}%")

        if 'best_accuracy' in data:
            self.best_accuracy = data['best_accuracy']
            self.stats_best.config(text=f"{self.best_accuracy:.1f}%")

        if 'progress' in data:
            self._update_progress(data['progress'])

        if 'weights' in data:
            for key, value in data['weights'].items():
                if key in self.weights_labels:
                    self.weights_labels[key].config(text=f"{value:.2f}")

        if 'daily_status' in data:
            self.update_daily_status(data['daily_status']['loss'], data['daily_status']['gain'])

        self.root.update_idletasks()

    def _update_stats(self, stats):
        total = stats.get('total', self.total_trades)
        wins = stats.get('wins', self.wins)
        losses = stats.get('losses', self.losses)
        win_rate = stats.get('win_rate', 0)
        balance = stats.get('balance', (wins * 0.80) - (losses * 1.00))

        self.stats_total.config(text=str(total))
        self.stats_wins.config(text=str(wins))
        self.stats_losses.config(text=str(losses))
        self.stats_winrate.config(text=f"{win_rate:.1f}%")
        self.stats_acertos.config(text=f"{wins}/{total}")
        self.stats_balance.config(text=f"{balance:.2f}")

        # Atualizar o saldo interno e os detalhes
        self.balance = balance
        self._atualizar_detalhes_saldo()

        if win_rate >= 80:
            self.stats_winrate.config(foreground='#00FF00')
            self.stats_meta.config(text="✅", foreground='#00FF00')
        elif win_rate >= 70:
            self.stats_winrate.config(foreground='#FFFF00')
            self.stats_meta.config(text="✅", foreground='#FFFF00')
        elif win_rate >= 50:
            self.stats_winrate.config(foreground='#FFA500')
            self.stats_meta.config(text="⚠️", foreground='#FFA500')
        else:
            self.stats_winrate.config(foreground='#FF5555')
            self.stats_meta.config(text="❌", foreground='#FF5555')

        self.wins = wins
        self.losses = losses
        self.total_trades = total

    def _update_progress(self, progress):
        loop = progress.get('loop', 1)
        total = progress.get('total', 5)
        accuracy = progress.get('accuracy', 0)
        percent = (loop / total) * 100
        self.progress_bar['value'] = percent
        self.progress_label.config(text=f"Loop {loop}/{total} - Taxa: {accuracy:.1f}% - Meta: 80%")
        if loop < total:
            self.backtest_status_label.config(text=f"Backtest {loop}/{total} em andamento...")
        else:
            self.backtest_status_label.config(text="Backtest concluído")
        self.current_accuracy = accuracy
        self.current_loop = loop
        self.update_queue.put({'indicators': {'Confiança': f"{accuracy:.1f}%"}})
        if accuracy >= 80:
            self.progress_label.config(foreground='#00FF00')
        elif accuracy >= 70:
            self.progress_label.config(foreground='#FFFF00')
        elif accuracy >= 50:
            self.progress_label.config(foreground='#FFA500')
        else:
            self.progress_label.config(foreground='#FF5555')
        self.root.update_idletasks()

    def update_from_ai(self, data):
        for key in ['price', 'imbalance', 'sentiment', 'symbol_data', 'indicators', 'patterns', 'log', 'stats', 'timeframe_stats', 'progress', 'weights', 'best_accuracy']:
            if key in data:
                self.update_queue.put({key: data[key]})

    def log_event(self, message):
        self.update_queue.put({'log': message})

    def update_backtest_progress(self, loop, total_loops, accuracy):
        self.update_queue.put({'progress': {'loop': loop, 'total': total_loops, 'accuracy': accuracy}})
        self.root.update_idletasks()

    def start_backtest(self):
        self.status_label.config(text="🟡 BACKTEST EM ANDAMENTO - 5000 iterações", foreground='#FFA500')
        self.btn_backtest.config(state='disabled')
        self.btn_live.config(state='disabled')
        self.btn_stop.config(state='normal')
        self.log_event("🚀 BACKTEST INICIADO - Buscando dados históricos da Binance...")
        self.progress_bar['value'] = 0
        self.progress_label.config(text="Loop 0/5 - 0% - Meta: 80%")
        self.backtest_status_label.config(text="Backtest 1/5 em andamento...")
        self.best_accuracy = 0
        self.stats_best.config(text="0%")
        self.root.update_idletasks()

    def backtest_complete(self, success):
        if success:
            self.status_label.config(text="✅ BACKTEST CONCLUÍDO - META DE 80% ATINGIDA!", foreground='#00FF00')
            self.btn_live.config(state='normal')
            self.log_event("🎯 META ATINGIDA! Clique em INICIAR LIVE")
            self.progress_bar['value'] = 100
            self.progress_label.config(text="Meta de 80% atingida! ✅", foreground='#00FF00')
            self.backtest_status_label.config(text="Meta atingida! Pronto para LIVE.")
        else:
            self.status_label.config(text="❌ BACKTEST FALHOU - Não atingiu 80%", foreground='#FF5555')
            self.btn_backtest.config(state='normal')
            self.btn_live.config(state='normal')
            self.log_event("⚠️ Backtest não atingiu meta. Ajustando estratégia...")
            self.backtest_status_label.config(text="Backtest falhou. Tente novamente.")
        self.root.update_idletasks()

    def start_live(self):
        self.status_label.config(text="🔴 LIVE - Analisando Mercado", foreground='#00FF00')
        self.btn_backtest.config(state='disabled')
        self.btn_live.config(state='disabled')
        self.btn_stop.config(state='normal')
        tf_text = f"Timeframes: {', '.join(self.selected_timeframes)}"
        self.log_event(f"🔴 MODO LIVE ATIVADO - {tf_text}")
        self.root.update_idletasks()

    def stop(self):
        self.status_label.config(text="⏹ SISTEMA PARADO", foreground='#FF5555')
        self.btn_backtest.config(state='normal')
        self.btn_live.config(state='disabled')
        self.btn_stop.config(state='disabled')
        self.log_event("⏹ Sistema parado")
        if self.current_signal_frame:
            self.current_signal_frame.destroy()
            self.current_signal_frame = None
        self._show_aguardando()
        for symbol in self.pair_labels:
            self.pair_labels[symbol]['signal'].config(text="⚪", foreground='#FFFFFF')
        self.root.update_idletasks()