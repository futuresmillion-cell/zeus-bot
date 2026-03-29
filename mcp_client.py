# mcp_client.py
import subprocess
import json
import logging
import os

logger = logging.getLogger(__name__)

class MCPClient:
    def __init__(self):
        # Comando para iniciar o OpenClaw em modo stdio via WSL
        self.wsl_command = ["wsl", "openclaw", "--stdio"]
        self.process = None
        self.request_id = 0

    def start(self):
        """Inicia o processo OpenClaw em modo stdio."""
        try:
            self.process = subprocess.Popen(
                self.wsl_command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                bufsize=1
            )
            logger.info("MCP client started")
        except Exception as e:
            logger.error(f"Falha ao iniciar MCP client: {e}")
            raise

    def _send_request(self, method, params):
        self.request_id += 1
        request = {
            "jsonrpc": "2.0",
            "id": self.request_id,
            "method": method,
            "params": params
        }
        self.process.stdin.write(json.dumps(request) + "\n")
        self.process.stdin.flush()
        # Lê a resposta (linha por linha)
        response_line = self.process.stdout.readline()
        if response_line:
            try:
                return json.loads(response_line)
            except json.JSONDecodeError:
                logger.error(f"Resposta não JSON: {response_line}")
                return None
        return None

    def call_skill(self, skill_name, params):
        """
        Chama uma skill. O método pode variar; usaremos 'run_skill'.
        """
        return self._send_request("run_skill", {
            "skill": skill_name,
            "params": params
        })

    def stop(self):
        if self.process:
            self.process.terminate()
            self.process.wait()
            logger.info("MCP client stopped")