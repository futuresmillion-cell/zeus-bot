# gate_skills_agent.py
import subprocess
import json
import logging
import os
from agent_base import Agent

logger = logging.getLogger(__name__)

class GateSkillsAgent(Agent):
    """
    Agente que executa skills da Gate for AI diretamente via Node.js.
    """
    def __init__(self, name="GateSkills", weight=1.5):
        super().__init__(name, weight)
        self.skills_dir = os.path.expanduser("~/.agents/skills")
        self.node_path = "node"  # ou o caminho completo do node.exe

    def _run_skill(self, skill_name, params):
        """
        Executa uma skill com parâmetros e retorna a saída JSON.
        """
        skill_path = os.path.join(self.skills_dir, skill_name, "index.js")
        if not os.path.exists(skill_path):
            logger.error(f"Skill {skill_name} não encontrada em {skill_path}")
            return None

        # Converte params para argumentos de linha de comando
        # Exemplo: --symbol BTC
        args = [self.node_path, skill_path]
        for key, value in params.items():
            args.append(f"--{key}")
            args.append(str(value))

        try:
            result = subprocess.run(args, capture_output=True, text=True, timeout=30)
            if result.returncode == 0:
                return json.loads(result.stdout)
            else:
                logger.error(f"Erro na skill {skill_name}: {result.stderr}")
                return None
        except Exception as e:
            logger.error(f"Exceção ao executar skill {skill_name}: {e}")
            return None

    def analyze(self, symbol, df, ob_data, **kwargs):
        """
        Usa a skill gate-info-coinanalysis para gerar um score.
        """
        params = {"symbol": symbol}
        result = self._run_skill("gate-info-coinanalysis", params)

        if result and 'score' in result:
            score = result['score']
            confidence = result.get('confidence', 0.7)
            if score > 0.3:
                return 'CALL', confidence, f"Gate: {score:.2f}"
            elif score < -0.3:
                return 'PUT', confidence, f"Gate: {score:.2f}"
            else:
                return 'HOLD', 0.0, "Gate neutro"
        return 'HOLD', 0.0, "Falha na skill"