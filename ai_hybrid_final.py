# ============================================
# ai_hybrid_final.py (PPO end‑to‑end com coordenador de atenção,
#                     todos os agentes estratégicos, MarketGraph, OrderFlow,
#                     MultiTimeframeIntegrator, ContextualMemory, ShashGuru,
#                     e integração com ScenarioSimulator (LOBERT + price predictor))
# ============================================
import numpy as np
import pandas as pd
from datetime import datetime
import json
import os
import torch
import logging
from collections import deque

from ai_model_final import TradingAIFinal
from neural_prophet_transformer import EnhancedNeuralProphetTransformer as EnhancedNeuralProphet
from rl_agent_advanced import PPOAgentWithCoordinator
from sentiment_real import RealSentimentAnalyzer
from gnn_model import GNNModel
from llm_agent import ClaudeOpusAgent
from market_shield import MarketShield
from agent_base import Agent

from multi_timeframe_agent import MultiTimeframeAgent
from regime_agent import RegimeAgent
from regime_agent_hmm import HMMRegimeAgent
from macro_agent import MacroAgent
from coordinator import MultiAgentCoordinator

# NOVOS AGENTES
from funding_rate_agent import FundingRateAgent
from xgb_agent import XGBoostAgent
from estrategia_classica_agent import EstrategiaClassicaAgent
from momentum_agent import MomentumAgent
from mean_reversion_agent import MeanReversionAgent
from volume_agent import VolumeAgent
from candle_pattern_agent import CandlePatternAgent
from macro_sentiment_agent import MacroSentimentAgent
from market_graph_agent import MarketGraphAgent
from order_flow_predictor import OrderFlowPredictor
from multi_timeframe_integrator import MultiTimeframeIntegrator as MultiTFIntegrator  # renomeado
from contextual_memory import ContextualMemory
from shashguru_explainer import ShashGuruExplainer
from gate_ai_agent import GateAIAgent

# Gate Skills Agent MCP (via OpenClaw)
try:
    from gate_skills_agent_mcp import GateSkillsAgentMCP
    GATE_SKILLS_MCP_AVAILABLE = True
except ImportError:
    GATE_SKILLS_MCP_AVAILABLE = False
    logger = logging.getLogger(__name__)
    logger.warning("GateSkillsAgentMCP não disponível (gate_skills_agent_mcp.py não encontrado)")

# NOVOS IMPORTS PARA SIMULAÇÃO
from scenario_simulator import ScenarioSimulator
from lobert_orderflow_predictor import LOBERTOrderFlowPredictor
from price_predictor import PricePredictor

# Importar banco de dados
from database import TradeDatabase

# ===== NOVOS IMPORTS PARA IMAGINATION ENGINE =====
from world_model import MarketWorldModel
from imagination_engine import ImaginationEngine
# =================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/ai_hybrid.log"),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ============================================
# AGENTES ESPECIALIZADOS (idênticos aos anteriores)
# ============================================
class TechnicalAgent(Agent):
    def __init__(self, base_model):
        super().__init__("Tecnico", weight=1.2)
        self.base_model = base_model

    def analyze(self, symbol, df, ob_data, **kwargs):
        try:
            pred, conf, anal, _ = self.base_model.analyze_candles(df, ob_data)
            return pred, conf / 100.0, anal
        except Exception as e:
            logger.error(f"Erro no TechnicalAgent: {e}")
            return 'HOLD', 0.0, "Erro"

class OrderFlowAgent(Agent):
    def __init__(self):
        super().__init__("Fluxo", weight=1.5)

    def analyze(self, symbol, df, ob_data, **kwargs):
        if not ob_data:
            return 'HOLD', 0.0, "Sem dados de order book"
        try:
            score = 0
            reasons = []
            if isinstance(ob_data, dict) and 'data' in ob_data:
                data = ob_data['data']
            else:
                data = ob_data

            ofi = data.get('ofi', 0)
            if abs(ofi) > 0.5:
                score += 3 if ofi > 0 else -3
                reasons.append(f"OFI {'+' if ofi>0 else '-'}{ofi:.2f}")
            elif abs(ofi) > 0.3:
                score += 2 if ofi > 0 else -2
                reasons.append(f"OFI {'+' if ofi>0 else '-'}{ofi:.2f}")

            icebergs = data.get('icebergs', 0)
            if icebergs > 2:
                score += 2 if ofi > 0 else -2
                reasons.append(f"Icebergs {icebergs}")

            depth_imb = data.get('depth_imbalance', 0)
            if abs(depth_imb) > 0.5:
                score += 2 if depth_imb > 0 else -2
                reasons.append(f"Depth {'compra' if depth_imb>0 else 'venda'}")

            bid_ask_ratio = data.get('bid_ask_ratio', 1.0)
            if bid_ask_ratio > 1.5:
                score += 1
                reasons.append("Mais bids")
            elif bid_ask_ratio < 0.7:
                score -= 1
                reasons.append("Mais asks")

            tape_data = kwargs.get('tape_data')
            if tape_data and 'trades' in tape_data:
                trades = tape_data['trades']
                cvd = 0
                for t in trades:
                    if t.get('side') == 'buy':
                        cvd += t.get('volume', 0)
                    else:
                        cvd -= t.get('volume', 0)
                cvd_score = np.tanh(cvd / 100)
                score += cvd_score * 2
                reasons.append(f"CVD {cvd:+.0f}")

            if score > 3:
                pred = 'CALL'
                conf = min(0.5 + abs(score) * 0.05, 0.95)
            elif score < -3:
                pred = 'PUT'
                conf = min(0.5 + abs(score) * 0.05, 0.95)
            else:
                pred = 'HOLD'
                conf = 0.0

            analysis = " | ".join(reasons[:3])
            return pred, conf, analysis
        except Exception as e:
            logger.error(f"Erro no OrderFlowAgent: {e}")
            return 'HOLD', 0.0, "Erro"

class NeuralProphetAgent(Agent):
    def __init__(self, neural_prophet_models):
        super().__init__("NP", weight=0.8)
        self.models = neural_prophet_models

    def analyze(self, symbol, df, ob_data, **kwargs):
        tf = kwargs.get('timeframe', '5m')
        key = f"{symbol}_{tf}"
        if key in self.models and self.models[key].is_trained:
            try:
                direcao, conf = self.models[key].predict(df)
                pred = 'CALL' if direcao > 0 else 'PUT' if direcao < 0 else 'HOLD'
                return pred, conf / 100.0, f"NP:{'alta' if direcao>0 else 'baixa'}({conf:.0f}%)"
            except:
                pass
        return 'HOLD', 0.0, "NP indisponivel"

class GNNCorrelationAgent(Agent):
    def __init__(self, gnn_model, symbols):
        super().__init__("GNN", weight=1.0)
        self.gnn = gnn_model
        self.symbols = symbols

    def analyze(self, symbol, df, ob_data, **kwargs):
        if not hasattr(self, 'gnn') or self.gnn is None:
            return 'HOLD', 0.0, "GNN indisponivel"
        features_dict = kwargs.get('gnn_features', {})
        if not features_dict:
            return 'HOLD', 0.0, "Sem features GNN"
        try:
            probs = self.gnn.predict(features_dict)
            idx = self.symbols.index(symbol)
            prob = probs[idx].numpy() if isinstance(probs[idx], torch.Tensor) else probs[idx]
            pred_idx = np.argmax(prob)
            pred = ['PUT', 'HOLD', 'CALL'][pred_idx]
            conf = prob[pred_idx]
            analysis = f"GNN:{pred}({conf*100:.0f}%)"
            return pred, conf, analysis
        except Exception as e:
            return 'HOLD', 0.0, f"Erro GNN"

class SentimentAgent(Agent):
    def __init__(self, sentiment_analyzer, use_openai=True):
        super().__init__("Sentimento", weight=0.7)
        self.sentiment = sentiment_analyzer
        self.use_openai = use_openai
        self.use_finbert = False
        try:
            from transformers import AutoTokenizer, AutoModelForSequenceClassification
            self.tokenizer = AutoTokenizer.from_pretrained("ProsusAI/finbert")
            self.model = AutoModelForSequenceClassification.from_pretrained("ProsusAI/finbert")
            self.use_finbert = True
            logger.info("FinBERT carregado para analise de sentimento.")
        except ImportError:
            logger.warning("transformers nao instalado. Usando analise simples.")
        except Exception as e:
            logger.warning(f"Erro ao carregar FinBERT: {e}")

    def analyze(self, symbol, df, ob_data, **kwargs):
        try:
            if self.use_openai:
                news = kwargs.get('news', '')
            else:
                news = ''

            if news:
                if self.use_finbert:
                    score = self._analyze_with_finbert(news)
                else:
                    score = self._simple_sentiment(news)
            else:
                if self.use_openai:
                    score = self.sentiment.get_market_sentiment(symbol)
                else:
                    score = self._simple_sentiment("")

            if score > 0.3:
                pred = 'CALL'
                conf = min(0.5 + abs(score), 0.9)
            elif score < -0.3:
                pred = 'PUT'
                conf = min(0.5 + abs(score), 0.9)
            else:
                pred = 'HOLD'
                conf = 0.0
            analysis = f"Sentimento:{score:+.2f}"
            return pred, conf, analysis
        except Exception as e:
            logger.error(f"Erro no SentimentAgent: {e}")
            return 'HOLD', 0.0, "Erro"

    def _analyze_with_finbert(self, text):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        outputs = self.model(**inputs)
        probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        return probs[0,2].item() - probs[0,0].item()

    def _simple_sentiment(self, text):
        text_lower = text.lower()
        positive = ['bull', 'bullish', 'up', 'gain', 'surge', 'rally', 'moon']
        negative = ['bear', 'bearish', 'down', 'drop', 'crash', 'dump', 'fud']
        pos = sum(1 for w in positive if w in text_lower)
        neg = sum(1 for w in negative if w in text_lower)
        if pos + neg == 0:
            return 0.0
        return (pos - neg) / (pos + neg)

class TimingAgent(Agent):
    def __init__(self, timing_performance, timing_minute):
        super().__init__("Timing", weight=0.5)
        self.timing = timing_performance
        self.timing_minute = timing_minute

    def analyze(self, symbol, df, ob_data, **kwargs):
        now = datetime.now()
        minute_of_day = now.hour * 60 + now.minute
        second = now.second

        stats_sec = self.timing.get(second, {'wins': 0, 'losses': 0, 'total': 0})
        stats_min = self.timing_minute.get(minute_of_day, {'wins': 0, 'losses': 0, 'total': 0})

        if stats_sec['total'] < 5 and stats_min['total'] < 5:
            return 'HOLD', 0.0, "Timing: poucos dados"

        if stats_sec['total'] > stats_min['total']:
            win_rate = stats_sec['wins'] / stats_sec['total'] if stats_sec['total'] > 0 else 0.5
            total = stats_sec['total']
        else:
            win_rate = stats_min['wins'] / stats_min['total'] if stats_min['total'] > 0 else 0.5
            total = stats_min['total']

        if win_rate > 0.7:
            return 'HOLD', win_rate, f"Bom timing {second}s/min {minute_of_day}"
        elif win_rate < 0.4 and total > 10:
            return 'HOLD', -win_rate, f"Evitar {second}s/min {minute_of_day}"
        else:
            return 'HOLD', 0.0, ""

class StructuralAgent(Agent):
    def __init__(self):
        super().__init__("Estrutura", weight=1.1)

    def analyze(self, symbol, df, ob_data, **kwargs):
        if df is None or len(df) < 50:
            return 'HOLD', 0.0, "Dados insuficientes"
        try:
            closes = df['close'].values
            highs = df['high'].values
            lows = df['low'].values
            current_price = closes[-1]

            reasons = []
            score = 0

            if len(closes) >= 200:
                sma_200 = np.mean(closes[-200:])
                if current_price > sma_200:
                    score += 2
                    reasons.append("Acima media 200")
                else:
                    score -= 2
                    reasons.append("Abaixo media 200")
            else:
                sma_50 = np.mean(closes[-50:])
                if current_price > sma_50:
                    score += 1
                    reasons.append("Acima media 50")
                else:
                    score -= 1
                    reasons.append("Abaixo media 50")

            if len(closes) >= 100:
                recent_high = np.max(highs[-100:])
                recent_low = np.min(lows[-100:])
                dist_to_high = (recent_high - current_price) / current_price * 100
                dist_to_low = (current_price - recent_low) / current_price * 100

                if dist_to_high < 1.0:
                    score -= 2
                    reasons.append(f"Proximo a resistencia ({dist_to_high:.2f}%)")
                elif dist_to_low < 1.0:
                    score += 2
                    reasons.append(f"Proximo ao suporte ({dist_to_low:.2f}%)")

            if len(closes) >= 20:
                price_20_ago = closes[-20]
                if current_price > price_20_ago * 1.05:
                    score += 2
                    reasons.append("Alta de 5% em 20 candles")
                elif current_price < price_20_ago * 0.95:
                    score -= 2
                    reasons.append("Queda de 5% em 20 candles")

            if score > 3:
                pred = 'CALL'
                conf = min(0.5 + abs(score) * 0.05, 0.9)
            elif score < -3:
                pred = 'PUT'
                conf = min(0.5 + abs(score) * 0.05, 0.9)
            else:
                pred = 'HOLD'
                conf = 0.0

            analysis = " | ".join(reasons[:3]) if reasons else "Neutro"
            return pred, conf, analysis
        except Exception as e:
            logger.error(f"Erro no StructuralAgent: {e}")
            return 'HOLD', 0.0, "Erro"

class MarketShieldAgent(Agent):
    def __init__(self, market_shield):
        super().__init__("MarketShield", weight=1.5)
        self.shield = market_shield

    def analyze(self, symbol, df, ob_data, **kwargs):
        try:
            can_trade, reason = self.shield.can_trade(symbol)
            if not can_trade:
                return 0.0, 0.0, f"Bloqueado: {reason}"
            return 1.0, 1.0, f"Shield: {self.shield.get_risk_level_description()}"
        except Exception as e:
            logger.error(f"Erro no MarketShieldAgent: {e}")
            return 1.0, 0.5, ""

class RiskAgent(Agent):
    def __init__(self):
        super().__init__("Risco", weight=1.3)

    def analyze(self, symbol, df, ob_data, **kwargs):
        risk_factor = 1.0
        reasons = []

        if df is not None and len(df) > 20:
            closes = df['close'].values[-20:]
            returns = np.diff(closes) / closes[:-1]
            volatility = np.std(returns)
            if volatility > 0.02:
                risk_factor *= 0.8
                reasons.append(f"Alta vol {volatility:.3f}")

        if ob_data:
            if isinstance(ob_data, dict) and 'data' in ob_data:
                data = ob_data['data']
            else:
                data = ob_data
            spread = data.get('spread_pct', 0)
            if spread > 0.1:
                risk_factor *= 0.9
                reasons.append(f"Spread {spread:.2f}%")

            bids = data.get('bids', [])[:5]
            asks = data.get('asks', [])[:5]
            total_liquidity = sum(b[1] for b in bids) + sum(a[1] for a in asks)
            if total_liquidity < 10:
                risk_factor *= 0.5
                reasons.append("Baixa liquidez")

        sentiment_score = kwargs.get('sentiment_score', 0)
        if sentiment_score < -0.5:
            risk_factor *= 0.7
            reasons.append("Noticias muito negativas")

        return risk_factor, reasons

class SocialSentimentAgent(Agent):
    def __init__(self, web_sentiment):
        super().__init__("Social", weight=0.8)
        self.web = web_sentiment

    def analyze(self, symbol, df, ob_data, **kwargs):
        try:
            score = self.web.get_sentiment_feature(symbol)
            if score > 0.3:
                pred = 'CALL'
                conf = min(0.5 + abs(score), 0.9)
            elif score < -0.3:
                pred = 'PUT'
                conf = min(0.5 + abs(score), 0.9)
            else:
                pred = 'HOLD'
                conf = 0.0
            return pred, conf, f"Social:{score:.2f}"
        except Exception as e:
            logger.error(f"Erro no SocialSentimentAgent: {e}")
            return 'HOLD', 0.0, "Erro"

class VolatilityHarvestAgent(Agent):
    def __init__(self):
        super().__init__("Volatilidade", weight=0.9)

    def analyze(self, symbol, df, ob_data, **kwargs):
        if df is None or len(df) < 20:
            return 'HOLD', 0.0, "Dados insuficientes"
        try:
            closes = df['close'].values[-20:]
            returns = np.diff(closes) / closes[:-1]
            volatility = np.std(returns)
            mean_return = np.mean(returns)

            if volatility < 0.01 and mean_return > 0.001:
                pred = 'CALL'
                conf = 0.7
                analysis = "Vol baixa + tendencia +"
            elif volatility < 0.01 and mean_return < -0.001:
                pred = 'PUT'
                conf = 0.7
                analysis = "Vol baixa + tendencia -"
            else:
                pred = 'HOLD'
                conf = 0.0
                analysis = "Vol normal"

            return pred, conf, analysis
        except Exception as e:
            logger.error(f"Erro no VolatilityHarvestAgent: {e}")
            return 'HOLD', 0.0, "Erro"

    def negotiate(self, initial_opinion, context):
        score, conf = initial_opinion
        if 'volatility' in context and context['volatility'] > 0.02:
            conf *= 0.8
        return score, conf

class ArbitrageAgent(Agent):
    def __init__(self, arbitrage_integrator):
        super().__init__("Arbitragem", weight=0.8)
        self.arb = arbitrage_integrator

    def analyze(self, symbol, df, ob_data, **kwargs):
        try:
            data = self.arb.get_arbitrage_data()
            if not data or 'opportunities' not in data:
                return 'HOLD', 0.0, "Sem dados de arbitragem"
            opps = [o for o in data['opportunities'] if o['symbol'] == symbol]
            if not opps:
                return 'HOLD', 0.0, ""
            best = max(opps, key=lambda x: x['confidence'])
            direction = best['direction']
            conf = best['confidence'] / 100.0
            return direction, conf, f"Arb:{best['type']}"
        except Exception as e:
            logger.error(f"Erro no ArbitrageAgent: {e}")
            return 'HOLD', 0.0, "Erro"

# ============================================
# ORQUESTRADOR PRINCIPAL
# ============================================
class AIHybridFinal:
    def __init__(self, symbols, config, arbitrage_integrator=None, load_best_config=False, use_openai=False, start_market_shield=True):
        self.symbols = symbols
        self.config_obj = config
        self.timeframes = getattr(config, 'TIMEFRAMES', ["1m", "5m"])
        self.news_api_key = getattr(config, 'NEWS_API_KEY', '')
        self.openai_api_key = getattr(config, 'OPENAI_API_KEY', '')
        self.anthropic_api_key = getattr(config, 'ANTHROPIC_API_KEY', '')
        self.arbitrage_integrator = arbitrage_integrator
        self.use_openai = use_openai

        self.db = TradeDatabase()
        self.base_model = TradingAIFinal()

        self.neural_prophet_models = {}
        for symbol in symbols:
            for tf in self.timeframes:
                key = f"{symbol}_{tf}"
                model_path = f"models/transformer_np_{symbol}_{tf}.pkl"
                self.neural_prophet_models[key] = EnhancedNeuralProphet(
                    symbol, tf, model_path=model_path, lookback=100, n_models=3
                )

        self.gnn = GNNModel(symbols)
        self.use_gnn = True
        self.gnn_scores_cache = {}

        self.sentiment = RealSentimentAnalyzer(
            news_api_key=self.news_api_key,
            openai_api_key=self.openai_api_key,
            symbols=self.symbols
        )

        self.timing_performance = {second: {'wins': 0, 'losses': 0, 'total': 0}
                                   for second in range(0, 60)}
        self.timing_minute = {}

        self.market_shield = MarketShield(config)
        if start_market_shield:
            self.market_shield.start_monitoring()

        from web_sentiment import WebSentimentAnalyzer
        self.web_sentiment = WebSentimentAnalyzer(symbols, config)

        # Lista de agentes base
        self.base_agents = [
            TechnicalAgent(self.base_model),
            OrderFlowAgent(),
            NeuralProphetAgent(self.neural_prophet_models),
            GNNCorrelationAgent(self.gnn, self.symbols),
            SentimentAgent(self.sentiment, use_openai=self.use_openai),
            TimingAgent(self.timing_performance, self.timing_minute),
            StructuralAgent(),
            MarketShieldAgent(self.market_shield),
            RiskAgent(),
            SocialSentimentAgent(self.web_sentiment),
            VolatilityHarvestAgent(),
            MultiTimeframeAgent(),
            RegimeAgent(),
            MacroAgent(),
        ]
        self.agents = self.base_agents.copy()

        # Adiciona HMMRegimeAgent
        self.hmm_agent = HMMRegimeAgent()
        if self.hmm_agent.load_model():
            logger.info("HMMRegimeAgent carregado")
        else:
            logger.warning("HMMRegimeAgent não treinado – será treinado offline depois")
        self.agents.append(self.hmm_agent)

        if self.arbitrage_integrator is not None:
            from arbitrage_max import ArbitrageAgent
            self.agents.append(ArbitrageAgent(self.arbitrage_integrator))

        self.funding_agent = FundingRateAgent()
        self.agents.append(self.funding_agent)

        self.xgb_agent = XGBoostAgent(model_path=getattr(config, 'XGB_MODEL_PATH', 'models/xgb_agent.pkl'))
        self.agents.append(self.xgb_agent)

        # NOVOS AGENTES ESTRATÉGICOS
        self.agents.append(EstrategiaClassicaAgent())
        self.agents.append(MomentumAgent())
        self.agents.append(MeanReversionAgent())
        self.agents.append(VolumeAgent())
        self.agents.append(CandlePatternAgent())
        self.agents.append(MacroSentimentAgent(news_api_key=self.news_api_key))

        # SHASHGURU EXPLAINER (substitui ExplainerAgent)
        self.shashguru = ShashGuruExplainer()
        self.agents.append(self.shashguru)

        # FASE 3 AGENTS
        self.agents.append(MarketGraphAgent())
        self.orderflow_agent = OrderFlowPredictor()
        self.orderflow_agent.load_model()
        self.agents.append(self.orderflow_agent)
        self.agents.append(MultiTFIntegrator())  # renomeado
        self.memory_agent = ContextualMemory(db=self.db)
        self.agents.append(self.memory_agent)

        # Gate.io AI Agent (via ccxt)
        self.gate_agent = GateAIAgent(
            api_key=getattr(config, 'GATE_API_KEY', ''),
            secret=getattr(config, 'GATE_SECRET', ''),
            testnet=getattr(config, 'GATE_TESTNET', True)
        )
        self.agents.append(self.gate_agent)

        # ========== Gate Skills Agent MCP (via OpenClaw) ==========
        if getattr(config, 'GATE_SKILLS_MCP_ENABLED', False) and GATE_SKILLS_MCP_AVAILABLE:
            self.gate_skills_mcp = GateSkillsAgentMCP()
            self.agents.append(self.gate_skills_mcp)
            logger.info("GateSkillsAgentMCP adicionado à lista de agentes")
        else:
            logger.info("GateSkillsAgentMCP não ativado (verifique GATE_SKILLS_MCP_ENABLED e disponibilidade)")
        # =================================================================

        if load_best_config:
            self._load_best_config()

        # Lista de agentes que produzem opiniões direcionais
        self.agent_list = [a for a in self.agents if a.name not in ["MarketShield", "Risco", "ShashGuru", "Memory", "MultiTFIntegrator"]]
        self.num_agents = len(self.agent_list)
        self.agent_feat_dim = 2
        self.context_dim = 3

        self.coordinator = MultiAgentCoordinator(
            num_agents=self.num_agents,
            agent_feat_dim=self.agent_feat_dim,
            context_dim=self.context_dim,
            hidden_dim=64
        )

        self.use_mc_dropout = getattr(config, 'USE_MC_DROPOUT', False)
        self.mc_dropout_samples = getattr(config, 'MC_DROPOUT_SAMPLES', 10)
        self.uncertainty_threshold = 0.1

        self.seq_len = 20
        self.candle_features = 5
        self.book_features = 5
        self._create_ppo_with_coordinator()

        self.state_buffer = deque(maxlen=self.seq_len)

        self.total_trades = 0
        self.wins = 0
        self.losses = 0
        self.last_agent_scores = {}
        self.last_state = None
        self.last_action = None
        self.last_log_prob = None
        self.last_hidden = None
        self.last_probs = None

        # Broker de futuros
        self.futures_broker = None
        if getattr(config, 'ENABLE_FUTURES', False):
            try:
                from bybit_futures_broker import BybitFuturesBroker
                self.futures_broker = BybitFuturesBroker(
                    api_key=self.config_obj.BYBIT_API_KEY,
                    api_secret=self.config_obj.BYBIT_SECRET_KEY,
                    testnet=True
                )
                logger.info("Broker de futuros Bybit inicializado para funding rate")
            except Exception as e:
                logger.error(f"Erro ao iniciar broker de futuros: {e}")

        # ================= NOVOS MODELOS PARA SIMULAÇÃO =================
        # Inicializar preditores para simulação
        self.price_predictor = PricePredictor(device=self.ppo.device if hasattr(self, 'ppo') else 'cpu')
        self.price_predictor.load_model()  # tentar carregar modelo treinado

        self.orderflow_predictor_lobert = LOBERTOrderFlowPredictor(device=self.ppo.device if hasattr(self, 'ppo') else 'cpu')
        self.orderflow_predictor_lobert.load_model()

        # Inicializar simulador de cenários
        self.scenario_simulator = ScenarioSimulator(
            price_model=self.price_predictor,
            orderflow_model=self.orderflow_predictor_lobert,
            num_simulations=getattr(config, 'SIMULATIONS_PER_TRADE', 10),  # valor reduzido e configurável
            horizon=10
        )
        # =================================================================

        # ===== NOVO: INICIALIZAR IMAGINATION ENGINE =====
        input_dim = self.candle_part_len + self.ob_part_len + self.agent_part_len + self.global_part_len
        self.world_model = MarketWorldModel(state_dim=input_dim, action_dim=3)
        self.imagination_engine = ImaginationEngine(
            world_model=self.world_model,
            policy_net=self.ppo.policy,
            horizon=20,
            num_simulations=50
        )
        logger.info("Imagination Engine inicializado")
        # ================================================

        self._load_all_models()
        self.web_sentiment.start()
        logger.info("IA Multi-Agente com Coordenador de Atenção ativo")
        self._load_persisted_state()

    def _create_ppo_with_coordinator(self):
        self.candle_part_len = self.candle_features * self.seq_len
        self.ob_part_len = self.book_features
        self.agent_part_len = self.num_agents * self.agent_feat_dim
        self.global_part_len = self.context_dim

        input_dim = self.candle_part_len + self.ob_part_len + self.agent_part_len + self.global_part_len

        lr = getattr(self.config_obj, 'RL_LEARNING_RATE', 0.0001)
        kl_coef = getattr(self.config_obj, 'KL_COEF', 0.01)
        entropy_coef = getattr(self.config_obj, 'ENTROPY_COEF', 0.01)
        clip_epsilon = getattr(self.config_obj, 'CLIP_EPSILON', 0.2)
        epochs = getattr(self.config_obj, 'PPO_EPOCHS', 10)
        batch_size = getattr(self.config_obj, 'BATCH_SIZE', 64)

        self.ppo = PPOAgentWithCoordinator(
            input_dim=input_dim,
            action_dim=3,
            seq_len=self.seq_len,
            coordinator=self.coordinator,
            candle_len=self.candle_part_len,
            ob_len=self.ob_part_len,
            agent_len=self.agent_part_len,
            global_len=self.global_part_len,
            lr=lr,
            kl_coef=kl_coef,
            entropy_coef=entropy_coef,
            clip_epsilon=clip_epsilon,
            epochs=epochs,
            batch_size=batch_size,
            mc_dropout_samples=self.mc_dropout_samples,
            policy_type='transformer',
            d_model=512,
            nhead=8,
            transformer_layers=8
        )
        logger.info(f"PPO com coordenador criado, input_dim={input_dim} (agentes: {self.num_agents}, policy=transformer)")

    def _load_best_config(self):
        import json
        best_file = 'data/best_config.json'
        if not os.path.exists(best_file):
            logger.warning("Arquivo de melhor configuracao nao encontrado. Usando configuracao padrao.")
            return
        with open(best_file, 'r') as f:
            best = json.load(f)
        logger.info(f"Carregando melhor configuracao: {best['name']}")
        enabled_names = best.get('agents_enabled')
        if enabled_names:
            self.agents = [agent for agent in self.agents if agent.name in enabled_names]

    def _extract_gnn_features(self, df_dict, order_book_dict):
        """
        Extrai 16 features para cada símbolo.
        Retorna um dicionário com vetores de 16 floats para cada símbolo.
        """
        features_dict = {}
        for symbol in self.symbols:
            df = df_dict.get(symbol)
            ob = order_book_dict.get(symbol) if order_book_dict else None

            # Inicializa um vetor de 16 zeros
            features = [0.0] * 16

            if df is None or len(df) < 50:
                features_dict[symbol] = features
                continue

            try:
                closes = df['close'].values
                highs = df['high'].values
                lows = df['low'].values
                volumes = df['volume'].values if 'volume' in df.columns else None

                # 1. RSI (normalizado 0-1)
                rsi = self._calculate_rsi(closes) / 100.0
                features[0] = rsi

                # 2. MACD (normalizado tanh)
                macd = self._calculate_macd(closes)
                macd_norm = float(np.tanh(macd / (np.std(closes[-50:]) + 1e-8)))
                features[1] = macd_norm

                # 3. Volume ratio
                if volumes is not None and len(volumes) > 20:
                    avg_vol = np.mean(volumes[-20:-1])
                    vol_ratio = volumes[-1] / (avg_vol + 1e-8)
                    vol_ratio = min(vol_ratio, 3.0) / 3.0
                else:
                    vol_ratio = 0.5
                features[2] = vol_ratio

                # 4. OFI
                if ob:
                    data = ob.get('data', ob)
                    ofi = data.get('ofi', 0)
                else:
                    ofi = 0.0
                features[3] = float(ofi)

                # 5. Price position (0-1)
                if len(closes) >= 50:
                    min_price = np.min(closes[-50:])
                    max_price = np.max(closes[-50:])
                    price_pos = (closes[-1] - min_price) / (max_price - min_price + 1e-8)
                else:
                    price_pos = 0.5
                features[4] = price_pos

                # 6. Volatilidade normalizada
                if len(closes) > 20:
                    returns = np.diff(closes[-21:]) / (closes[-21:-1] + 1e-8)
                    vol = np.std(returns)
                    vol_norm = min(vol * 100, 5.0) / 5.0
                else:
                    vol_norm = 0.5
                features[5] = vol_norm

                # 7. Bid-ask ratio
                if ob:
                    bid_ask_ratio = data.get('bid_ask_ratio', 1.0)
                    bid_ask_norm = min(bid_ask_ratio, 3.0) / 3.0
                else:
                    bid_ask_norm = 0.5
                features[6] = bid_ask_norm

                # 8. Depth imbalance
                if ob:
                    depth_imb = data.get('depth_imbalance', 0)
                else:
                    depth_imb = 0.0
                features[7] = float(depth_imb)

                # 9. Spread percentual
                if ob:
                    spread_pct = data.get('spread_pct', 0)
                    spread_norm = min(spread_pct, 1.0) / 1.0
                else:
                    spread_norm = 0.0
                features[8] = spread_norm

                # 10. Retorno 5 candles
                if len(closes) >= 6:
                    ret5 = (closes[-1] - closes[-6]) / (closes[-6] + 1e-8)
                    ret5_norm = float(np.tanh(ret5 * 10))
                else:
                    ret5_norm = 0.0
                features[9] = ret5_norm

                # 11. Retorno 10 candles
                if len(closes) >= 11:
                    ret10 = (closes[-1] - closes[-11]) / (closes[-11] + 1e-8)
                    ret10_norm = float(np.tanh(ret10 * 10))
                else:
                    ret10_norm = 0.0
                features[10] = ret10_norm

                # 12. Variação de volume
                if volumes is not None and len(volumes) > 10:
                    vol_change = (volumes[-1] - volumes[-10]) / (volumes[-10] + 1e-8)
                    vol_change_norm = float(np.tanh(vol_change))
                else:
                    vol_change_norm = 0.0
                features[11] = vol_change_norm

                # 13. Força da tendência (ADX simplificado - versão corrigida)
                if len(closes) > 20:
                    # Calcular True Range
                    high_14 = highs[-14:]
                    low_14 = lows[-14:]
                    close_14 = closes[-15:-1]
                    # Calcular TR para cada período
                    tr = np.zeros(14)
                    for i in range(14):
                        tr[i] = max(high_14[i] - low_14[i],
                                    abs(high_14[i] - close_14[i]),
                                    abs(low_14[i] - close_14[i]))
                    atr = np.mean(tr)
                    # Calcular +DM e -DM
                    plus_dm = np.zeros(14)
                    minus_dm = np.zeros(14)
                    up_move = np.diff(highs[-15:])
                    down_move = -np.diff(lows[-15:])
                    for i in range(13):
                        if up_move[i] > down_move[i] and up_move[i] > 0:
                            plus_dm[i] = up_move[i]
                        if down_move[i] > up_move[i] and down_move[i] > 0:
                            minus_dm[i] = down_move[i]
                    # Smooth
                    plus_dm_smooth = np.mean(plus_dm)
                    minus_dm_smooth = np.mean(minus_dm)
                    di_plus = 100 * plus_dm_smooth / (atr + 1e-8)
                    di_minus = 100 * minus_dm_smooth / (atr + 1e-8)
                    dx = 100 * abs(di_plus - di_minus) / (di_plus + di_minus + 1e-8)
                    adx = dx
                    trend_strength = min(adx / 100, 1.0)
                else:
                    trend_strength = 0.5
                features[12] = trend_strength

                # 14. Posição nas Bandas de Bollinger
                if len(closes) >= 20:
                    sma = np.mean(closes[-20:])
                    std = np.std(closes[-20:])
                    upper = sma + 2 * std
                    lower = sma - 2 * std
                    bb_pos = (closes[-1] - lower) / (upper - lower + 1e-8)
                    bb_pos = np.clip(bb_pos, 0, 1)
                else:
                    bb_pos = 0.5
                features[13] = bb_pos

                # 15. Funding rate (normalizado)
                funding_rate = 0.0
                if self.futures_broker is not None:
                    try:
                        fr = self.futures_broker.get_funding_rate()
                        if fr is not None:
                            funding_rate = float(fr) / 100
                    except:
                        pass
                funding_norm = float(np.tanh(funding_rate * 10))
                features[14] = funding_norm

                # 16. Open interest change (placeholder)
                features[15] = 0.0

                # Garantia extra: se por algum motivo o tamanho não for 16, corrige
                if len(features) != 16:
                    logger.warning(f"Feature size mismatch for {symbol}: got {len(features)}. Padding with zeros.")
                    features = features[:16] + [0.0] * (16 - len(features))

                features_dict[symbol] = [float(f) for f in features]

            except Exception as e:
                logger.error(f"Erro extraindo features GNN para {symbol}: {e}")
                features_dict[symbol] = [0.0] * 16

        return features_dict

    # Métodos auxiliares para cálculos
    def _calculate_rsi(self, closes, period=14):
        if len(closes) < period + 1:
            return 50.0
        deltas = np.diff(closes)
        gain = np.where(deltas > 0, deltas, 0)
        loss = np.where(deltas < 0, -deltas, 0)
        avg_gain = np.mean(gain[-period:])
        avg_loss = np.mean(loss[-period:])
        if avg_loss == 0:
            return 100.0
        rs = avg_gain / avg_loss
        rsi = 100 - 100 / (1 + rs)
        return rsi

    def _calculate_macd(self, closes, fast=12, slow=26, signal=9):
        if len(closes) < slow + signal:
            return 0.0
        series = pd.Series(closes)
        ema_fast = series.ewm(span=fast).mean()
        ema_slow = series.ewm(span=slow).mean()
        macd = ema_fast - ema_slow
        return macd.iloc[-1]

    def _get_agent_scores(self, symbol, df, ob_data, gnn_features, current_tf, df_dict_extended, context, **extra_kwargs):
        agent_scores = {}
        for agent in self.agent_list:
            try:
                if agent.name == "MultiTF":
                    pred, conf, _ = agent.analyze(symbol, df_dict_extended, ob_data, **extra_kwargs)
                elif agent.name == "GNN":
                    pred, conf, _ = agent.analyze(symbol, df, ob_data, gnn_features=gnn_features, **extra_kwargs)
                elif agent.name == "NP":
                    pred, conf, _ = agent.analyze(symbol, df, ob_data, timeframe=current_tf, **extra_kwargs)
                elif agent.name == "Claude":
                    pred, conf, _ = agent.analyze(symbol, df, ob_data, **extra_kwargs)
                elif agent.name == "MarketGraph":
                    pred, conf, _ = agent.analyze(symbol, df, ob_data, all_data=df_dict_extended, **extra_kwargs)
                else:
                    pred, conf, _ = agent.analyze(symbol, df, ob_data, **extra_kwargs)

                # Garantir que conf seja float
                try:
                    conf = float(conf)
                except:
                    conf = 0.0
                    logger.warning(f"Agente {agent.name} retornou conf não numérico: {conf}")

                score_val = 1 if pred == 'CALL' else -1 if pred == 'PUT' else 0
                agent_scores[agent.name] = (score_val, conf)
            except Exception as e:
                logger.error(f"Erro no agente {agent.name}: {e}")
                agent_scores[agent.name] = (0, 0.5)
        return agent_scores

    def _build_state(self, symbol, df, ob_data, agent_scores, context):
        if len(df) < self.seq_len:
            pad = self.seq_len - len(df)
            window = df[['open', 'high', 'low', 'close', 'volume']].values
            if pad > 0:
                window = np.pad(window, ((pad,0),(0,0)), mode='edge')
            else:
                window = window[-self.seq_len:]
        else:
            window = df[['open', 'high', 'low', 'close', 'volume']].values[-self.seq_len:]
        closes = window[:, 3]
        mean_close = np.mean(closes)
        if mean_close == 0:
            mean_close = 1e-8
        norm_window = (window - mean_close) / mean_close
        candle_features = norm_window.flatten().astype(np.float32)

        ob_features = np.zeros(self.book_features, dtype=np.float32)
        if ob_data:
            data = ob_data.get('data', ob_data)
            ob_features = np.array([
                data.get('ofi', 0),
                data.get('depth_imbalance', 0),
                data.get('bid_ask_ratio', 1.0),
                data.get('icebergs', 0),
                data.get('spread_pct', 0)
            ], dtype=np.float32)

        agent_names = sorted([name for name in agent_scores.keys()])
        agent_features = []
        for name in agent_names:
            score, conf = agent_scores.get(name, (0, 0.5))
            agent_features.extend([score, conf])
        agent_features = np.array(agent_features, dtype=np.float32)

        volatility = context.get('volatility', {}).get(symbol, 0.0)
        spread = ob_features[4]
        sentiment = self.sentiment.get_market_sentiment(symbol)
        global_features = np.array([volatility, spread, sentiment], dtype=np.float32)

        state = np.concatenate([candle_features, ob_features, agent_features, global_features])
        return state

    def analyze_candles(self, df_dict, order_book_dict=None, selected_timeframes=None):
        decisions = {}
        if selected_timeframes is None:
            selected_timeframes = self.timeframes

        df_dict_extended = {}
        for symbol in self.symbols:
            if symbol in df_dict:
                df = df_dict[symbol]
                tf = self._detect_timeframe(df)
                df_dict_extended[f"{symbol}_{tf}"] = df
                df_dict_extended[symbol] = df

        gnn_features = self._extract_gnn_features(df_dict, order_book_dict)
        self.gnn_scores_cache = gnn_features

        context = {'volatility': {}, 'trend': {}}

        funding_rate = None
        if self.futures_broker is not None:
            try:
                funding_rate = self.futures_broker.get_funding_rate()
            except Exception:
                if not hasattr(self, '_funding_error_logged'):
                    logger.debug("Funding rate não disponível (ignorado)")
                    self._funding_error_logged = True
                funding_rate = None
        extra_kwargs = {'funding_rate': funding_rate}

        for symbol in self.symbols:
            if symbol not in df_dict:
                decisions[symbol] = {'prediction': 'HOLD', 'confidence': 0, 'analysis': 'Sem dados', 'patterns': []}
                continue

            df = df_dict[symbol]
            current_tf = self._detect_timeframe(df)
            if current_tf not in selected_timeframes:
                decisions[symbol] = {'prediction': 'HOLD', 'confidence': 0,
                                      'analysis': f'Timeframe {current_tf} nao selecionado', 'patterns': []}
                continue

            ob_data = order_book_dict.get(symbol) if order_book_dict else None

            shield_agent = next((a for a in self.agents if a.name == "MarketShield"), None)
            if shield_agent:
                try:
                    shield_factor, shield_conf, shield_msg = shield_agent.analyze(symbol, df, ob_data)
                    if shield_factor == 0:
                        decisions[symbol] = {'prediction': 'HOLD', 'confidence': 0,
                                              'analysis': f"Bloqueado: {shield_msg}", 'patterns': []}
                        continue
                except Exception as e:
                    logger.error(f"Erro no MarketShield: {e}")

            if df is not None and len(df) > 20:
                closes = df['close'].values[-20:]
                returns = np.diff(closes) / closes[:-1]
                context['volatility'][symbol] = np.std(returns)
                context['trend'][symbol] = 1 if closes[-1] > closes[0] else -1

            agent_scores = self._get_agent_scores(symbol, df, ob_data, gnn_features, current_tf,
                                                   df_dict_extended, context, **extra_kwargs)

            current_state = self._build_state(symbol, df, ob_data, agent_scores, context)

            if len(self.state_buffer) < self.seq_len:
                self.state_buffer.append(current_state)
                decisions[symbol] = {'prediction': 'HOLD', 'confidence': 0,
                                      'analysis': 'Aguardando buffer', 'patterns': []}
                continue

            state_seq = np.array(list(self.state_buffer))

            if self.use_mc_dropout:
                action, log_prob, hidden, probs, probs_std = self.ppo.get_action(state_seq, use_mc_dropout=True)
                uncertainty = probs_std.mean()
                if uncertainty > self.uncertainty_threshold:
                    decisions[symbol] = {
                        'prediction': 'HOLD',
                        'confidence': 0,
                        'analysis': f"Incerteza alta ({uncertainty:.3f})",
                        'patterns': [],
                        'scores': agent_scores,
                        'action': 1,
                        'log_prob': 0,
                        'probs': probs,
                        'uncertainty': uncertainty
                    }
                    self.state_buffer.append(current_state)
                    continue
                confidence = 70.0 * (1 - uncertainty)
            else:
                action, log_prob, hidden, probs, _ = self.ppo.get_action(state_seq, use_mc_dropout=False)
                probs_std = None
                uncertainty = 0.0
                confidence = 70.0

            self.last_hidden = hidden
            self.last_probs = probs

            if action == 0:
                prediction = 'PUT'
            elif action == 1:
                prediction = 'HOLD'
            else:
                prediction = 'CALL'

            # ===== Imagination Engine =====
            if hasattr(self, 'imagination_engine'):
                try:
                    # Ajustar o estado para a dimensão esperada pelo world model
                    if current_state.shape[0] != self.imagination_engine.world_model.state_dim:
                        logger.warning(f"Dimensão do estado ({current_state.shape[0]}) diferente da esperada ({self.imagination_engine.world_model.state_dim}). Ajustando...")
                        if current_state.shape[0] < self.imagination_engine.world_model.state_dim:
                            # Completar com zeros
                            padded = np.zeros(self.imagination_engine.world_model.state_dim)
                            padded[:current_state.shape[0]] = current_state
                            current_state_adj = padded
                        else:
                            # Truncar
                            current_state_adj = current_state[:self.imagination_engine.world_model.state_dim]
                    else:
                        current_state_adj = current_state

                    best_traj, sharpe = self.imagination_engine.imagine_trajectories(current_state_adj)
                    if sharpe < 0.5:  # Se a melhor trajetória imaginada for ruim
                        action = 1  # HOLD
                        confidence = 0
                        prediction = 'HOLD'
                        logger.info(f"Imagination Engine: Sharpe {sharpe:.2f} < 0.5, ação alterada para HOLD")
                except Exception as e:
                    logger.error(f"Erro no Imagination Engine: {e}")
            # =============================

            # Ajuste por memória contextual
            try:
                _, memory_score, _ = self.memory_agent.analyze(symbol, df, ob_data)
                memory_score = float(memory_score) if memory_score is not None else 0.0
            except Exception as e:
                logger.error(f"Erro na análise de memória: {e}")
                memory_score = 0.0

            # Influência da memória (valor fixo por enquanto)
            memory_influence = 0.5
            if memory_score != 0:
                confidence += memory_score * 50 * memory_influence
                confidence = np.clip(confidence, 0, 100)

            # ================= SIMULAÇÃO DE CENÁRIOS =================
            if hasattr(self, 'scenario_simulator') and action != 1:
                entry_price = df['close'].iloc[-1]
                # Estimar ATR para stops (simplificado)
                atr = context['volatility'].get(symbol, 0.01) * entry_price
                if prediction == 'CALL':
                    stop_loss = entry_price - atr * 1.5
                    take_profit = entry_price + atr * 3.0
                else:  # PUT
                    stop_loss = entry_price + atr * 1.5
                    take_profit = entry_price - atr * 3.0

                # Estado atual para simulação (simplificado)
                sim_state = {'price': entry_price, 'orderflow': None}

                win_rate, new_confidence = self.scenario_simulator.simulate_action(
                    current_state=sim_state,
                    action=action,
                    confidence=confidence,
                    entry_price=entry_price,
                    stop_loss=stop_loss,
                    take_profit=take_profit
                )

                logger.info(f"Simulação para {symbol}: win_rate={win_rate:.3f}, new_conf={new_confidence:.1f}")

                if win_rate < 0.4:
                    action = 1
                    confidence = 0
                    prediction = 'HOLD'
                else:
                    confidence = new_confidence
            # =========================================================

            self.last_state = state_seq
            self.last_action = action
            self.last_log_prob = log_prob
            self.last_agent_scores = agent_scores

            self.state_buffer.append(current_state)

            # Gerar explicação com ShashGuru
            explanation = ""
            try:
                explanation = self.shashguru.generate_explanation(
                    symbol, df, ob_data, agent_scores, prediction, confidence
                )
            except Exception as e:
                logger.warning(f"Erro ao gerar explicação com ShashGuru: {e}")
                explanation = "Explicação indisponível."

            # Vetor de contexto para memória
            context_vec = self.memory_agent._encode_context(df, ob_data)

            decisions[symbol] = {
                'prediction': prediction,
                'confidence': confidence,
                'analysis': f"PPO acao {action}" + (f" (inc:{uncertainty:.3f})" if self.use_mc_dropout else ""),
                'patterns': [],
                'scores': agent_scores,
                'action': action,
                'log_prob': log_prob,
                'probs': probs,
                'uncertainty': uncertainty if self.use_mc_dropout else None,
                'explicacao': explanation,
                'context_vec': context_vec.tolist()
            }

        return decisions

    def update_with_result(self, symbol, prediction, result, timeframe, entry_second=None, action=None, log_prob=None, probs=None, entry_price=None, exit_price=None, context_vec=None):
        self.total_trades += 1
        if entry_second is None:
            entry_second = datetime.now().second

        if entry_price is not None and exit_price is not None and entry_price > 0:
            price_change_pct = abs(exit_price - entry_price) / entry_price * 100
            if result == 'WIN':
                reward = 1.0 + min(price_change_pct, 5.0) * 0.2
            else:
                reward = -0.5 - min(price_change_pct, 5.0) * 0.1
        else:
            reward = 1.0 if result == 'WIN' else -1.0

        if result == 'WIN':
            self.wins += 1
        else:
            self.losses += 1

        if entry_second in self.timing_performance:
            self.timing_performance[entry_second]['total'] += 1
            if result == 'WIN':
                self.timing_performance[entry_second]['wins'] += 1
            else:
                self.timing_performance[entry_second]['losses'] += 1

        now = datetime.now()
        minute_of_day = now.hour * 60 + now.minute
        if minute_of_day not in self.timing_minute:
            self.timing_minute[minute_of_day] = {'wins': 0, 'losses': 0, 'total': 0}
        self.timing_minute[minute_of_day]['total'] += 1
        if result == 'WIN':
            self.timing_minute[minute_of_day]['wins'] += 1
        else:
            self.timing_minute[minute_of_day]['losses'] += 1

        self.base_model.update_with_result(symbol, prediction, result, timeframe)

        if self.last_state is not None and self.last_action is not None and self.last_log_prob is not None and self.last_probs is not None:
            next_state = self.last_state
            td_error = self.ppo.compute_td_error(self.last_state, reward, next_state, done=True)
            value = self.ppo.get_value(self.last_state, self.last_hidden)
            self.ppo.store_transition(
                state=self.last_state,
                action=self.last_action,
                log_prob=self.last_log_prob,
                reward=reward,
                next_state=next_state,
                done=True,
                value=value,
                old_probs=self.last_probs,
                td_error=td_error
            )

        if self.total_trades % 20 == 0:
            loss = self.ppo.update()
            if loss:
                logger.info(f"PPO atualizado, loss: {loss:.4f}")

        # Salvar memória contextual se disponível
        if context_vec is not None and entry_price is not None:
            outcome = 1 if result == 'WIN' else -1
            self.memory_agent.remember(np.array(context_vec), outcome)

        # Salvar estado periodicamente
        if self.total_trades % 10 == 0:
            self._save_persisted_state()

        win_rate = (self.wins / self.total_trades) * 100 if self.total_trades > 0 else 0
        return win_rate

    def _detect_timeframe(self, df):
        if len(df) < 2:
            return '5m'
        delta = (df.index[1] - df.index[0]).total_seconds()
        if delta == 60:
            return '1m'
        elif delta == 300:
            return '5m'
        else:
            return '5m'

    def _load_all_models(self):
        logger.info("Carregando modelos treinados...")
        for key, model in self.neural_prophet_models.items():
            try:
                if model.load_model():
                    logger.info(f"   OK {key}")
                else:
                    logger.warning(f"   {key} nao encontrado")
            except Exception as e:
                logger.error(f"   Erro ao carregar {key}: {e}")
        try:
            self.gnn.load_model()
            logger.info("   OK GNN carregada")
        except Exception as e:
            logger.error(f"   Erro ao carregar GNN: {e}")
        try:
            self.ppo.load()
            logger.info("   OK Agente PPO carregado")
        except Exception as e:
            logger.warning(f"   Erro ao carregar PPO, usando novos pesos: {e}")
        logger.info("Carregamento concluido")

    def save_all_models(self):
        for key, model in self.neural_prophet_models.items():
            try:
                model._save_model()
            except Exception as e:
                logger.error(f"Erro ao salvar NeuralProphet {key}: {e}")
        try:
            self.gnn.save_model()
        except Exception as e:
            logger.error(f"Erro ao salvar GNN: {e}")
        try:
            self.ppo.save()
        except Exception as e:
            logger.error(f"Erro ao salvar PPO: {e}")
        self.base_model.save_performance()
        self._save_persisted_state()

    def get_weights(self):
        return {}

    def _load_persisted_state(self):
        try:
            saved_weights = self.db.load_ai_state('indicator_weights')
            if saved_weights:
                self.base_model.weights.update(saved_weights)
                logger.info("Pesos dos indicadores carregados do banco.")
            saved_perf = self.db.load_ai_state('performance_history')
            if saved_perf:
                self.base_model.performance_history = saved_perf
                logger.info("Histórico de performance carregado.")
            saved_timing = self.db.load_ai_state('timing_performance')
            if saved_timing:
                self.timing_performance.update(saved_timing)
            saved_timing_min = self.db.load_ai_state('timing_minute')
            if saved_timing_min:
                self.timing_minute.update(saved_timing_min)
        except Exception as e:
            logger.error(f"Erro ao carregar estado persistido: {e}")

    def _save_persisted_state(self):
        try:
            self.db.save_ai_state('indicator_weights', self.base_model.weights)
            perf_to_save = self.base_model.performance_history[-1000:] if len(self.base_model.performance_history) > 1000 else self.base_model.performance_history
            self.db.save_ai_state('performance_history', perf_to_save)
            self.db.save_ai_state('timing_performance', self.timing_performance)
            self.db.save_ai_state('timing_minute', self.timing_minute)
            logger.info("Estado da IA salvo no banco.")
        except Exception as e:
            logger.error(f"Erro ao salvar estado persistido: {e}")