# adk_integration.py
from google.adk.agents import Agent as ADKAgent
from google.adk.callbacks import CallbackContext
import logging

logger = logging.getLogger(__name__)

# Exemplo de funções que podem ser usadas como ferramentas
def get_technical_indicators(symbol: str) -> dict:
    """Retorna indicadores técnicos simulados."""
    return {"rsi": 45, "macd": 0.5}

def calculate_position_size(symbol: str, confidence: float) -> float:
    """Calcula o tamanho da posição baseado na confiança."""
    return 100.0 * confidence

def check_daily_limits() -> bool:
    """Verifica se os limites diários foram atingidos."""
    return False

def is_kyc_verified(user_id: str) -> bool:
    """Verifica se o usuário passou no KYC."""
    return True

def kyc_check(callback_context: CallbackContext, llm_request):
    """Callback para verificar KYC antes da execução."""
    user_id = callback_context.state.get("user_id")
    if not is_kyc_verified(user_id):
        return "Usuário não verificou KYC. Operação bloqueada."
    return None

def load_user_profile(callback_context: CallbackContext, agent):
    """Callback antes de invocar sub-agentes para carregar perfil."""
    user_id = callback_context.state.get("user_id", "default")
    callback_context.state["profile"] = {"risk_tolerance": 0.5}
    return None

def create_zeus_adk_agents():
    """Cria agentes usando Google ADK."""
    # Agente de análise técnica
    technical_agent = ADKAgent(
        name="technical_analyst",
        model="gemini-2.5-flash",
        description="Analisa indicadores técnicos",
        instruction="Você é um analista técnico especializado em criptomoedas. Use a ferramenta get_technical_indicators para obter dados e responda com um score entre -1 e 1.",
        tools=[get_technical_indicators]
    )

    # Agente de risco com callbacks de compliance
    risk_agent = ADKAgent(
        name="risk_manager",
        before_model_callback=kyc_check,
        description="Gerencia risco e compliance",
        tools=[calculate_position_size, check_daily_limits]
    )

    # Agente raiz que orquestra
    root_agent = ADKAgent(
        name="zeus_trading_assistant",
        sub_agents=[technical_agent, risk_agent],
        before_agent_callback=load_user_profile
    )

    return root_agent