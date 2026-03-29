# gate_skills_agent.py
import subprocess
import json
import logging
from agent_base import Agent

logger = logging.getLogger(__name__)

class GateSkillsAgent(Agent):
    """
    Agente que invoca Skills prontas da Gate for AI via CLI.
    Requer a ferramenta 'gate' instalada e configurada.
    """
    def __init__(self, name="GateSkills", weight=1.5, cli_path="gate"):
        super().__init__(name, weight)
        self.cli_path = cli_path
        self.available_skills = self._list_skills()

    def _list_skills(self):
        """Lista as skills disponíveis (ex: arbitrage, grid, sentiment)."""
        try:
            result = subprocess.run(
                [self.cli_path, "skill", "list"],
                capture_output=True, text=True, timeout=5
            )
            if result.returncode == 0:
                skills = json.loads(result.stdout)
                return skills.get('skills', [])
            else:
                logger.warning("Não foi possível listar skills da Gate")
                return []
        except Exception as e:
            logger.error(f"Erro ao listar skills: {e}")
            return []

    def invoke_skill(self, skill_name, params):
        """
        Invoca uma skill específica com parâmetros.
        Retorna o resultado (dict) ou None em caso de erro.
        """
        try:
            cmd = [self.cli_path, "skill", "run", skill_name, json.dumps(params)]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode == 0:
                return json.loads(result.stdout)
            else:
                logger.error(f"Erro na skill {skill_name}: {result.stderr}")
                return None
        except Exception as e:
            logger.error(f"Exceção ao invocar skill {skill_name}: {e}")
            return None

    def analyze(self, symbol, df, ob_data, **kwargs):
        """
        Usa skills para gerar um score.
        Por exemplo, invoca a skill de arbitragem ou sentimento.
        """
        # Exemplo: usar skill de sentimento on-chain
        if "sentiment" in self.available_skills:
            params = {"symbol": symbol, "timeframe": "1h"}
            result = self.invoke_skill("sentiment", params)
            if result and 'score' in result:
                score = result['score']
                confidence = result.get('confidence', 0.7)
                if score > 0.3:
                    return 'CALL', confidence, f"Skill sentiment: {score:.2f}"
                elif score < -0.3:
                    return 'PUT', confidence, f"Skill sentiment: {score:.2f}"
                else:
                    return 'HOLD', 0.0, "Skill sentiment neutro"

        # Fallback: se não houver skills, retorna HOLD
        return 'HOLD', 0.0, "Sem skills disponíveis"