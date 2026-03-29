# langgraph_workflow.py
from typing import TypedDict, List
from langgraph.graph import StateGraph, END

class TradingState(TypedDict):
    symbol: str
    technical_signals: dict
    sentiment_scores: dict
    macro_forecast: dict
    risk_level: float
    recommendation: str
    confidence: float

def create_trading_workflow(agents):
    """
    Cria um grafo de workflow com agentes especialistas.
    agents: dicionário com os agentes do Zeus (precisam ter método analyze_state)
    """
    workflow = StateGraph(TradingState)

    # Definir nós
    workflow.add_node("technical_analyst", agents["technical"])
    workflow.add_node("sentiment_analyst", agents["sentiment"])
    workflow.add_node("macro_forecaster", agents["macro"])
    workflow.add_node("risk_manager", agents["risk"])
    workflow.add_node("coordinator", coordinate_decision)

    # Definir arestas (execução paralela)
    workflow.add_edge("technical_analyst", "coordinator")
    workflow.add_edge("sentiment_analyst", "coordinator")
    workflow.add_edge("macro_forecaster", "coordinator")
    workflow.add_edge("risk_manager", "coordinator")
    workflow.add_edge("coordinator", END)

    # Definir ponto de entrada
    workflow.set_entry_point("technical_analyst")
    # Para executar em paralelo, adicionamos arestas para iniciar todos juntos
    workflow.add_edge("technical_analyst", "sentiment_analyst")
    workflow.add_edge("technical_analyst", "macro_forecaster")
    workflow.add_edge("technical_analyst", "risk_manager")

    return workflow.compile()

def coordinate_decision(state: TradingState) -> TradingState:
    """Agente coordenador que sintetiza todas as análises."""
    # Pesos (podem ser aprendidos ou fixos)
    weights = {
        'technical': 0.3,
        'sentiment': 0.2,
        'macro': 0.2,
        'risk': -0.3  # risco negativo
    }

    total_score = (
        state['technical_signals'].get('score', 0) * weights['technical'] +
        state['sentiment_scores'].get('score', 0) * weights['sentiment'] +
        state['macro_forecast'].get('score', 0) * weights['macro'] +
        (1 - state['risk_level']) * abs(weights['risk'])
    )

    if total_score > 0.2:
        state['recommendation'] = 'CALL'
        state['confidence'] = min(abs(total_score) * 2, 0.95)
    elif total_score < -0.2:
        state['recommendation'] = 'PUT'
        state['confidence'] = min(abs(total_score) * 2, 0.95)
    else:
        state['recommendation'] = 'HOLD'
        state['confidence'] = 0.0

    return state