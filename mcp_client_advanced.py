# mcp_client_advanced.py
import asyncio
import subprocess
import json
import logging

logger = logging.getLogger(__name__)

class MCPClientAdvanced:
    """
    Cliente MCP avançado que gerencia múltiplas conexões com servidores MCP.
    """
    def __init__(self):
        self.servers = {}  # nome -> processo, leitor, escritor
        self.request_id = 0

    async def connect_server(self, name, command):
        """
        Conecta a um servidor MCP via subprocesso (stdio).
        command: lista de strings, ex: ["python", "mcp_market_server.py"]
        """
        process = await asyncio.create_subprocess_exec(
            *command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE
        )
        reader = asyncio.StreamReader(process.stdout)
        writer = process.stdin
        self.servers[name] = {
            'process': process,
            'reader': reader,
            'writer': writer
        }
        logger.info(f"Conectado ao servidor MCP: {name}")
        # Inicializar (handshake)
        init_msg = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": "initialize",
            "params": {}
        }
        await self._send(name, init_msg)
        response = await self._receive(name)
        if response and 'result' in response:
            logger.info(f"Servidor {name} inicializado: {response['result']}")
        return True

    def _next_id(self):
        self.request_id += 1
        return self.request_id

    async def _send(self, server_name, request):
        writer = self.servers[server_name]['writer']
        data = json.dumps(request) + "\n"
        writer.write(data.encode())
        await writer.drain()

    async def _receive(self, server_name):
        reader = self.servers[server_name]['reader']
        line = await reader.readline()
        if line:
            return json.loads(line.decode())
        return None

    async def call_tool(self, server_name, tool_name, arguments):
        request = {
            "jsonrpc": "2.0",
            "id": self._next_id(),
            "method": "tools/call",
            "params": {
                "name": tool_name,
                "arguments": arguments
            }
        }
        await self._send(server_name, request)
        response = await self._receive(server_name)
        return response

    async def close(self):
        for name, srv in self.servers.items():
            srv['process'].terminate()
            await srv['process'].wait()
        logger.info("Todos os servidores MCP encerrados.")