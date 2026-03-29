#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script de auto-treinamento para ser executado fora do horário de operação.
Uso: python auto_train.py --symbol BTCUSDT --days 60 --epochs 50
"""

import os
import sys
import argparse
import logging
import subprocess
from datetime import datetime

# Configurar logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(message)s',
    handlers=[
        logging.FileHandler("logs/auto_train.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

def run_command(cmd):
    """Executa um comando e loga a saída."""
    logger.info(f"Executando: {cmd}")
    process = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in iter(process.stdout.readline, ''):
        if line:
            logger.info(f"   {line.strip()}")
    process.wait()
    return process.returncode

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--symbol', type=str, default='BTCUSDT', help='Símbolo principal')
    parser.add_argument('--days', type=int, default=60, help='Número de dias de dados para treinar')
    parser.add_argument('--epochs', type=int, default=50, help='Número de épocas para cada treinamento')
    parser.add_argument('--skip_lobert', action='store_true', help='Pular treinamento do LOBERT (se não houver dados)')
    args = parser.parse_args()

    logger.info("="*60)
    logger.info("🚀 INICIANDO AUTO-TREINAMENTO FORA DO HORÁRIO")
    logger.info(f"Símbolo: {args.symbol} | Dias: {args.days} | Épocas: {args.epochs}")
    logger.info("="*60)

    # 1. Treinar PricePredictor
    logger.info("\n📈 Treinando PricePredictor...")
    cmd = (
        f"python train_price_predictor.py "
        f"--symbol {args.symbol} "
        f"--timeframe 1m "
        f"--source bybit "
        f"--days {args.days} "
        f"--epochs {args.epochs} "
        f"--save_path models/price_predictor.pth "
        f"--norm_path models/price_predictor_norm.json"
    )
    ret = run_command(cmd)
    if ret != 0:
        logger.error("❌ Falha no treinamento do PricePredictor")
    else:
        logger.info("✅ PricePredictor treinado com sucesso")

    # 2. Treinar LOBERT (se não pular)
    if not args.skip_lobert:
        # Verificar se existe arquivo de order book
        orderflow_file = f"data/orderflow_{args.symbol}.csv"
        if os.path.exists(orderflow_file):
            logger.info("\n📊 Treinando LOBERT...")
            cmd = (
                f"python train_lobert_orderflow.py "
                f"--data_file {orderflow_file} "
                f"--epochs {args.epochs} "
                f"--save_path models/lobert_orderflow.pth"
            )
            ret = run_command(cmd)
            if ret != 0:
                logger.error("❌ Falha no treinamento do LOBERT")
            else:
                logger.info("✅ LOBERT treinado com sucesso")
        else:
            logger.warning(f"Arquivo {orderflow_file} não encontrado. Pulando LOBERT.")

    logger.info("\n" + "="*60)
    logger.info("🏁 AUTO-TREINAMENTO CONCLUÍDO")
    logger.info("="*60)

if __name__ == "__main__":
    main()