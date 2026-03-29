# mcp_market_server.py
import asyncio
import json
from mcp.server import Server, NotificationOptions
from mcp.server.models import InitializationOptions
import ccxt

class MarketMCPServer:
    """
    Servidor MCP que expõe ferramentas de mercado (order book, ticker, etc.)
    """
    def __init__(self, exchange_id='binance'):
        self.exchange = getattr(ccxt, exchange_id)()
        self.server = Server("market-mcp-server")

    async def run(self):
        @self.server.list_tools()
        async def handle_list_tools():
            return [
                {
                    "name": "get_order_book",
                    "description": "Get order book for a symbol",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "symbol": {"type": "string"},
                            "limit": {"type": "integer", "default": 10}
                        }
                    }
                },
                {
                    "name": "get_ticker",
                    "description": "Get current ticker (price, volume, etc.)",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "symbol": {"type": "string"}
                        }
                    }
                },
                {
                    "name": "get_funding_rate",
                    "description": "Get funding rate for perpetual swap",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "symbol": {"type": "string"}
                        }
                    }
                }
            ]

        @self.server.call_tool()
        async def handle_call_tool(name: str, arguments: dict):
            try:
                if name == "get_order_book":
                    ob = self.exchange.fetch_order_book(arguments["symbol"], arguments.get("limit", 10))
                    return {"result": ob}
                elif name == "get_ticker":
                    ticker = self.exchange.fetch_ticker(arguments["symbol"])
                    return {"result": ticker}
                elif name == "get_funding_rate":
                    # Para funding rate, precisamos de um exchange que suporte futuros
                    if hasattr(self.exchange, 'fetch_funding_rate'):
                        fr = self.exchange.fetch_funding_rate(arguments["symbol"])
                        return {"result": fr}
                    else:
                        return {"error": "Exchange does not support funding rate"}
                else:
                    return {"error": f"Unknown tool {name}"}
            except Exception as e:
                return {"error": str(e)}

        async with self.server.run(
            initialization_options=InitializationOptions(
                server_name="market-mcp-server",
                server_version="0.1.0"
            )
        ) as server:
            await server.wait_for_shutdown()

if __name__ == "__main__":
    server = MarketMCPServer()
    asyncio.run(server.run())