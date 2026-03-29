"""
Treinamento do HMM para detecção de regimes de mercado.
"""
import os
import logging
import numpy as np
import pandas as pd
from datetime import datetime, timedelta
from data_collector import DataCollector
from config_final import FinalConfig
from regime_agent_hmm import HMMRegimeAgent

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(message)s')
logger = logging.getLogger(__name__)

def train_hmm(symbols=None, timeframe='1m', days=60):
    config = FinalConfig()
    collector = DataCollector()
    if symbols is None:
        symbols = config.SYMBOLS

    # Coletar dados para todos os símbolos
    df_dict = {}
    for symbol in symbols:
        logger.info(f"Coletando {symbol} {timeframe}...")
        df = collector.fetch_historical_data(symbol, timeframe, limit=10000)
        if df is not None and len(df) > 500:
            cutoff = datetime.now() - timedelta(days=days)
            df = df[df.index >= cutoff]
            if len(df) > 500:
                df_dict[symbol] = df
            else:
                logger.warning(f"Dados insuficientes para {symbol} após filtro")
        else:
            logger.warning(f"Falha na coleta para {symbol}")

    if not df_dict:
        logger.error("Nenhum dado coletado. Abortando.")
        return

    # Criar e treinar agente HMM
    agent = HMMRegimeAgent()
    agent.train(df_dict)
    logger.info("Treinamento concluído e modelo salvo.")

if __name__ == "__main__":
    train_hmm()