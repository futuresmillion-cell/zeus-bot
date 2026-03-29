# config_final.py
import os
from pathlib import Path

class FinalConfig:
    # Diretórios
    BASE_DIR = Path(__file__).parent
    DATA_DIR = BASE_DIR / "data"
    MODELS_DIR = BASE_DIR / "models"
    LOGS_DIR = BASE_DIR / "logs"
    BACKTEST_DIR = BASE_DIR / "backtest"
    SIGNALS_DIR = BASE_DIR / "signals"

    # Meta de performance
    BACKTEST_TARGET = 75

    # Timeframes e símbolos
    TIMEFRAMES = ["1m", "5m", "15m", "30m", "1h", "4h", "1d"]
    SYMBOLS = ["BTCUSDT", "ETHUSDT", "SOLUSDT", "ADAUSDT", "XRPUSDT", "BNBUSDT", "DOGEUSDT"]

    # Chaves de API (opcionais) - Recomenda-se usar variáveis de ambiente
    NEWS_API_KEY = "4c0dbfaf7e1e442783a906a6f1334565"
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
    ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")

    # Reddit, Twitter, Discord (opcionais)
    REDDIT_CLIENT_ID = ""
    REDDIT_CLIENT_SECRET = ""
    TWITTER_BEARER_TOKEN = "AAAAAAAAAAAAAAAAAAAAAPeM7wEAAAAAy1NLnRFQzRj2kZXSWjmD%2BneULto%3DxUhH2hYFZ3ua2nEuPpVJjC462T2QcdYas0hlJ6lXanMLU8b2wa"
    DISCORD_WEBHOOKS = ["https://discord.com/api/webhooks/1476721108764983306/qrrtoJ59SkebSfXCMv2Ggy9z6i-LHy-mzfJNemXNNZUlIH6dtCSl4s0UTP2Ww9Mci3JU"]

    # Bybit (futuros)
    BYBIT_API_KEY = "4ljtFTccGPRf1wZrd9"
    BYBIT_SECRET_KEY = "F7SDvgvAc3R7gigff7xjSerbg7juB3STSKg9"
    ENABLE_FUTURES = True

    # Risk Manager
    MAX_EXPOSURE_PER_SYMBOL = 0.20
    MAX_TOTAL_EXPOSURE = 0.50
    STOP_LOSS_ATR_MULTIPLIER = 1.5
    TRAILING_STOP_ACTIVATION = 0.5
    MAX_CONSECUTIVE_LOSSES = 3
    RISK_REWARD_RATIO = 2.0

    # Market Shield
    MAX_VOLATILITY_1M = 2.0
    MAX_VOLATILITY_5M = 3.0
    MAX_SPREAD_PCT = 0.5
    MAX_PRICE_JUMP = 1.5

    # Neural Prophet
    NP_EPOCHS = 100
    NP_FORECAST_STEPS = 10
    NP_LOOKBACK = 100
    NP_N_MODELS = 3

    # PPO (aprendizado por reforço)
    RL_STATE_DIM = 10
    RL_ACTION_DIM = 12
    RL_LEARNING_RATE = 0.00003
    RL_GAMMA = 0.99
    PPO_SEQ_LEN = 30
    KL_COEF = 0.02
    ENTROPY_COEF = 0.05
    CLIP_EPSILON = 0.3
    PPO_EPOCHS = 15
    BATCH_SIZE = 128

    # Caminhos dos modelos
    NEURAL_PROPHET_PATH = "models/neural_prophet_{symbol}_{timeframe}.pkl"
    GNN_MODEL_PATH = "models/gnn.pth"
    RL_AGENT_PATH = "models/ppo_agent.pth"
    XGB_MODEL_PATH = "models/xgb_agent.pkl"

    # Flags diversas
    USE_MC_DROPOUT = False
    MC_DROPOUT_SAMPLES = 5

    # Banca virtual
    VIRTUAL_BALANCE_INITIAL = 100.0
    VIRTUAL_RISK_PERCENT = 1.0

    # Limites diários
    DAILY_LOSS_LIMIT_PERCENT = 5.0
    DAILY_GAIN_LIMIT_PERCENT = 10.0

    # Configurações Deriv
    DERIV_APP_ID = 1089
    DERIV_TOKEN = "1898equsKXPaGkz"  # seu token
    DERIV_SYMBOL = "cryBTCUSD"
    DERIV_DURATION = 1
    DERIV_CURRENCY = "USD"
    DERIV_DEMO = True

    # ===== CONFIGURAÇÕES DE HORÁRIO E NOTIFICAÇÕES =====
    # Horário de operação (formato 24h). Fora desse horário, o robô não executa trades.
    TRADING_HOURS_START = 0  # 10:00
    TRADING_HOURS_END = 24    # 18:00

    # Telegram (opcional)
    TELEGRAM_BOT_TOKEN = "SEU_TOKEN_AQUI"  # Obtenha com @BotFather
    TELEGRAM_CHAT_ID = "SEU_CHAT_ID"      # Seu ID (pode ser obtido com @userinfobot)

    # Treinamento offline fora do horário
    ENABLE_OFFLINE_TRAINING = True   # se False, apenas pausa
    OFFLINE_TRAINING_SCRIPT = "train_offline.py"
    # Máximo de tempo de treinamento (em minutos) – para não exceder o período fora do horário
    OFFLINE_TRAINING_MAX_MINUTES = 120

    # Número de simulações por trade (reduz para acelerar backtest)
    SIMULATIONS_PER_TRADE = 10

    # ===== GATE.IO API =====
    GATE_API_KEY = "5bbf37aae7e7184aa760b3cc02647939"      # substitua pela sua chave
    GATE_SECRET = "136db9e70128d2f1167396c822672565a123cce4a4b6ee8a6003140f729d70e9"          # substitua pelo seu secret
    GATE_TESTNET = True                      # True para testnet, False para mainnet

    # ===== GATE.IO SKILLS =====
    GATE_CLI_PATH = "gate"  # caminho para o executável 'gate' (se estiver no PATH)
    GATE_SKILLS_ENABLED = True  # ativar uso de skills

    # ===== GATE.IO SKILLS VIA MCP =====
    GATE_SKILLS_MCP_ENABLED = True   # ativar o agente MCP