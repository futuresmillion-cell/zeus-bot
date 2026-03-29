#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script para baixar dados históricos de ticks da Deriv e converter para candles.
Suporta múltiplos símbolos e timeframes.

Uso:
  python download_deriv_historical.py --symbols cryBTCUSD cryETHUSD --days 60 --timeframe 1m
  python download_deriv_historical.py --symbols cryBTCUSD --days 30 --timeframe 5m
"""

import asyncio
import websockets
import json
import argparse
import pandas as pd
from datetime import datetime, timedelta
import os
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class DerivHistoryDownloader:
    def __init__(self, app_id=1089):
        self.app_id = app_id
        self.ws_url = f"wss://ws.derivws.com/websockets/v3?app_id={self.app_id}"
        self.ticks = []  # será resetado para cada símbolo

    async def get_active_symbols(self):
        """Obtém lista de símbolos ativos para verificar o correto."""
        async with websockets.connect(self.ws_url) as ws:
            request = {"active_symbols": "brief", "product_type": "basic"}
            await ws.send(json.dumps(request))
            response = await ws.recv()
            data = json.loads(response)
            if "active_symbols" in data:
                symbols = data["active_symbols"]
                return {s["symbol"]: s["display_name"] for s in symbols}
            else:
                logger.error("Erro ao obter símbolos: %s", data)
                return None

    async def download_ticks(self, symbol, start_time, end_time):
        """Baixa ticks de um período usando a API ticks_history com count máximo."""
        async with websockets.connect(self.ws_url) as ws:
            request = {
                "ticks_history": symbol,
                "adjust_start_time": 1,
                "start": int(start_time.timestamp()),
                "end": int(end_time.timestamp()),
                "style": "ticks",
                "count": 5000  # máximo permitido pela API
            }
            await ws.send(json.dumps(request))
            response = await ws.recv()
            data = json.loads(response)
            if "error" in data:
                logger.error(f"Erro para {symbol}: {data['error']}")
                return False
            if "history" in data:
                times = data['history']['times']
                prices = data['history']['prices']
                for t, p in zip(times, prices):
                    self.ticks.append({
                        'epoch': int(t),
                        'quote': float(p)
                    })
                logger.info(f"Baixados {len(times)} ticks para {symbol} de {start_time} a {end_time}")
                return True
            else:
                logger.warning("Resposta inesperada: %s", data)
                return False

    def ticks_to_candles(self, timeframe_minutes=1):
        """Converte ticks para candles de timeframe_minutes minutos."""
        if not self.ticks:
            return None
        df = pd.DataFrame(self.ticks)
        df['datetime'] = pd.to_datetime(df['epoch'], unit='s')
        df.set_index('datetime', inplace=True)
        # Define a regra de resample
        rule = f'{timeframe_minutes}min'
        ohlc = df['quote'].resample(rule).ohlc()
        volume = df['quote'].resample(rule).count()
        ohlc['volume'] = volume
        ohlc = ohlc.dropna()
        return ohlc

    async def download_symbol(self, symbol, days, timeframe):
        """Baixa dados para um único símbolo e salva em CSV."""
        logger.info(f"Iniciando download para {symbol}...")

        # Reset ticks para este símbolo
        self.ticks = []

        # Verificar símbolo (opcional, mas útil)
        symbols_dict = await self.get_active_symbols()
        if symbols_dict and symbol not in symbols_dict:
            logger.warning(f"Símbolo {symbol} não encontrado na lista ativa. Tentando mesmo assim...")
            # não aborta, pois pode ser um símbolo válido não listado

        end_time = datetime.now()
        start_time = end_time - timedelta(days=days)
        chunk = timedelta(days=1)  # dividir em pedaços de 1 dia
        current_start = start_time
        total_chunks = 0

        while current_start < end_time:
            current_end = min(current_start + chunk, end_time)
            success = await self.download_ticks(symbol, current_start, current_end)
            if not success:
                break
            total_chunks += 1
            current_start = current_end
            await asyncio.sleep(1)  # pausa para evitar rate limit

        if total_chunks == 0:
            logger.error(f"Nenhum dado obtido para {symbol}.")
            return

        logger.info(f"Total de ticks baixados para {symbol}: {len(self.ticks)}")
        tf_minutes = int(timeframe.replace('m',''))
        candles = self.ticks_to_candles(tf_minutes)
        if candles is not None and len(candles) > 0:
            filename = f"data/{symbol}_{timeframe}.csv"
            os.makedirs("data", exist_ok=True)
            candles.to_csv(filename)
            logger.info(f"Candles salvos em {filename} com {len(candles)} candles")
        else:
            logger.error(f"Falha ao gerar candles para {symbol}.")

    async def run(self, symbols, days, timeframe):
        """Executa o download para uma lista de símbolos."""
        for symbol in symbols:
            await self.download_symbol(symbol, days, timeframe)
            # pequena pausa entre símbolos para não sobrecarregar
            await asyncio.sleep(2)
        logger.info("Download concluído para todos os símbolos.")

def main():
    parser = argparse.ArgumentParser(description='Baixa dados históricos da Deriv.')
    parser.add_argument('--symbols', nargs='+', required=True,
                        help='Lista de símbolos (ex: cryBTCUSD cryETHUSD frxAUDUSD)')
    parser.add_argument('--days', type=int, default=30, help='Número de dias para baixar (padrão: 30)')
    parser.add_argument('--timeframe', type=str, default='1m', help='Timeframe (ex: 1m, 5m) (padrão: 1m)')
    args = parser.parse_args()

    downloader = DerivHistoryDownloader()
    asyncio.run(downloader.run(args.symbols, args.days, args.timeframe))

if __name__ == "__main__":
    main()