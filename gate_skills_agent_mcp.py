# gate_skills_agent_mcp.py
from agent_base import Agent
from mcp_client import MCPClient
import logging

logger = logging.getLogger(__name__)

class GateSkillsAgentMCP(Agent):
    """
    Agente que usa o OpenClaw via MCP para executar skills da Gate.
    """
    def __init__(self, name="GateSkillsMCP", weight=1.5):
        super().__init__(name, weight)
        self.client = MCPClient()
        try:
            self.client.start()
            self.available_skills = self._list_skills()
        except Exception as e:
            logger.error(f"Falha ao inicializar MCP: {e}")
            self.available_skills = []

    def _list_skills(self):
        """Obtém a lista de skills instaladas."""
        if not self.client.process:
            return []
        result = self.client._send_request("list_skills", {})
        if result and 'result' in result:
            return result['result']
        return []

    def analyze(self, symbol, df, ob_data, **kwargs):
        """
        Usa a skill gate-info-coinanalysis para gerar um score.
        """
        if "gate-info-coinanalysis" not in self.available_skills:
            return 'HOLD', 0.0, "Skill coinanalysis não disponível"

        result = self.client.call_skill("gate-info-coinanalysis", {"symbol": symbol})
        if result and 'result' in result:
            data = result['result']
            # Tenta extrair um score numérico (pode ser um dicionário com 'score' ou um número)
            score = 0.0
            if isinstance(data, dict):
                score = data.get('score', data.get('sentiment', 0.0))
            elif isinstance(data, (int, float)):
                score = data
            else:
                try:
                    score = float(str(data))
                except:
                    pass

            confidence = 0.7  # valor padrão
            if abs(score) > 0.2:
                if score > 0:
                    pred = 'CALL'
                else:
                    pred = 'PUT'
                return pred, confidence, f"Gate: {score:.2f}"
            else:
                return 'HOLD', 0.0, "Gate neutro"
        return 'HOLD', 0.0, "Falha na skill"

    def __del__(self):
        if hasattr(self, 'client'):
            self.client.stop()