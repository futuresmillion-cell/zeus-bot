# mcp_agent.py
from agent_base import Agent
import asyncio
import logging
from mcp_client_advanced import MCPClientAdvanced

logger = logging.getLogger(__name__)

class MCPAgent(Agent):
    """
    Agente que se conecta a servidores MCP e usa suas ferramentas para gerar scores.
    """
    def __init__(self, name="MCP", weight=1.0, server_configs=None):
        super().__init__(name, weight)
        self.client = MCPClientAdvanced()
        self.server_configs = server_configs or []  # lista de (nome, comando)
        self.loop = None
        self._init_client()

    def _init_client(self):
        self.loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self.loop)
        for name, cmd in self.server_configs:
            self.loop.run_until_complete(self.client.connect_server(name, cmd))

    def analyze(self, symbol, df, ob_data, **kwargs):
        """
        Exemplo: chama a ferramenta 'get_order_book' do servidor 'market'
        e calcula um score baseado no imbalance.
        """
        if not self.client.servers:
            return 'HOLD', 0.0, "Nenhum servidor MCP conectado"

        # Usar o servidor 'market' (precisa estar configurado)
        if 'market' not in self.client.servers:
            return 'HOLD', 0.0, "Servidor market não disponível"

        # Chamar ferramenta get_order_book
        result = self.loop.run_until_complete(
            self.client.call_tool('market', 'get_order_book', {'symbol': symbol, 'limit': 10})
        )

        if result and 'result' in result:
            ob = result['result']
            bids = ob.get('bids', [])
            asks = ob.get('asks', [])
            if bids and asks:
                bid_vol = sum(b[1] for b in bids[:5])
                ask_vol = sum(a[1] for a in asks[:5])
                total = bid_vol + ask_vol
                if total > 0:
                    imbalance = (bid_vol - ask_vol) / total
                    score = imbalance
                    conf = min(abs(score) * 2, 0.9)
                    if score > 0.2:
                        return 'CALL', conf, f"MCP imbalance: {score:.2f}"
                    elif score < -0.2:
                        return 'PUT', conf, f"MCP imbalance: {score:.2f}"
        return 'HOLD', 0.0, "Sem sinal MCP"

    def __del__(self):
        if self.loop:
            self.loop.run_until_complete(self.client.close())
            self.loop.close()