# market_graph_agent.py
import numpy as np
import networkx as nx
from agent_base import Agent
import logging

logger = logging.getLogger(__name__)

class MarketGraphAgent(Agent):
    """
    Agente que constrói um grafo de correlações entre ativos e usa métricas de centralidade
    para influenciar a decisão.
    """
    def __init__(self, name="MarketGraph", weight=1.0, window=50, correlation_threshold=0.7):
        super().__init__(name, weight)
        self.window = window  # janela para calcular correlações
        self.correlation_threshold = correlation_threshold
        self.graph = None
        self.symbols = None

    def analyze(self, symbol, df, ob_data, **kwargs):
        """
        Recebe o símbolo atual e o dicionário de dados de todos os símbolos (via kwargs['all_data']).
        Retorna um score baseado na posição do ativo no grafo.
        """
        all_data = kwargs.get('all_data', {})
        if not all_data or len(all_data) < 2:
            return 'HOLD', 0.0, "Dados insuficientes para grafo"

        # Atualizar o grafo com os dados mais recentes
        self._build_graph(all_data)

        if self.graph is None or symbol not in self.graph.nodes:
            return 'HOLD', 0.0, "Símbolo não encontrado no grafo"

        # Calcular métricas de centralidade
        degree_centrality = nx.degree_centrality(self.graph).get(symbol, 0)
        betweenness_centrality = nx.betweenness_centrality(self.graph).get(symbol, 0)
        eigenvector_centrality = nx.eigenvector_centrality(self.graph, max_iter=1000).get(symbol, 0)

        # Lógica de decisão: se o ativo é central, tende a puxar o mercado
        # Quanto maior a centralidade, mais influente
        score = (degree_centrality + betweenness_centrality + eigenvector_centrality) / 3

        # Direção: se o preço do ativo está subindo e ele é central, tendência de alta
        if df is not None and len(df) > 1:
            price_change = (df['close'].iloc[-1] - df['close'].iloc[-2]) / df['close'].iloc[-2]
            if price_change > 0:
                score = abs(score)  # positivo para alta
            elif price_change < 0:
                score = -abs(score)  # negativo para baixa
            else:
                score = 0

        if score > 0.1:
            pred = 'CALL'
            conf = min(0.5 + abs(score), 0.9)
        elif score < -0.1:
            pred = 'PUT'
            conf = min(0.5 + abs(score), 0.9)
        else:
            pred = 'HOLD'
            conf = 0.0

        analysis = f"Centralidade: grau={degree_centrality:.2f}, inter={betweenness_centrality:.2f}, autovetor={eigenvector_centrality:.2f}"
        return pred, conf, analysis

    def _build_graph(self, all_data):
        """
        Constrói um grafo onde nós são símbolos e arestas representam correlação acima do limiar.
        all_data: dicionário {symbol: df} com dados históricos (pelo menos window candles).
        """
        # Extrair retornos diários (ou por candle) para cada símbolo
        returns = {}
        for sym, df in all_data.items():
            if df is not None and len(df) >= self.window:
                # Usar retornos logarítmicos
                ret = np.log(df['close'] / df['close'].shift(1)).dropna().values[-self.window:]
                if len(ret) == self.window:
                    returns[sym] = ret

        if len(returns) < 2:
            self.graph = None
            return

        # Calcular matriz de correlação
        symbols = list(returns.keys())
        ret_matrix = np.array([returns[s] for s in symbols])
        corr_matrix = np.corrcoef(ret_matrix)

        # Construir grafo
        G = nx.Graph()
        G.add_nodes_from(symbols)
        for i in range(len(symbols)):
            for j in range(i+1, len(symbols)):
                corr = corr_matrix[i, j]
                if abs(corr) >= self.correlation_threshold:
                    G.add_edge(symbols[i], symbols[j], weight=corr)

        self.graph = G
        self.symbols = symbols
        logger.debug(f"Grafo construído com {G.number_of_nodes()} nós e {G.number_of_edges()} arestas")