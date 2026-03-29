#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Script para atualizar automaticamente a lista de símbolos da Bybit no config_final.py,
selecionando apenas os pares com maior volume de negociação (mais líquidos).
Uso: python update_symbols_top_volume.py --top 20
"""

import os
import re
import argparse
from pybit.unified_trading import HTTP

def fetch_top_symbols(limit=20, testnet=False):
    """
    Busca os símbolos com maior volume de negociação nas últimas 24h.
    Retorna uma lista de strings no formato 'BTCUSDT'.
    """
    session = HTTP(testnet=testnet)
    try:
        # Obter tickers de todos os símbolos lineares
        response = session.get_tickers(category='linear')
        if response['retCode'] != 0:
            print(f"Erro na API: {response}")
            return None

        # Lista de tickers
        tickers = response['result']['list']
        # Filtrar apenas os que têm volume 24h e são USDT pairs
        usdt_tickers = [t for t in tickers if t.get('symbol', '').endswith('USDT')]
        # Ordenar por volume decrescente (volume24h é string, converter para float)
        sorted_tickers = sorted(
            usdt_tickers,
            key=lambda x: float(x.get('volume24h', 0)),
            reverse=True
        )
        # Pegar os top N
        top_tickers = sorted_tickers[:limit]
        symbols = [t['symbol'] for t in top_tickers]
        return symbols
    except Exception as e:
        print(f"Erro ao buscar tickers: {e}")
        return None

def update_config_file(symbols, config_path='config_final.py'):
    """Atualiza a lista SYMBOLS no arquivo de configuração."""
    if not symbols:
        print("Lista de símbolos vazia. Nada a atualizar.")
        return False

    # Ler o arquivo atual
    with open(config_path, 'r', encoding='utf-8') as f:
        content = f.read()

    # Construir a nova linha SYMBOLS
    new_symbols_line = f"SYMBOLS = {symbols}"

    # Procurar a linha que define SYMBOLS (pode estar em várias linhas)
    pattern = r'(SYMBOLS\s*=\s*)\[.*?\]'
    replacement = f"SYMBOLS = {symbols}"

    if re.search(pattern, content, re.DOTALL):
        new_content = re.sub(pattern, replacement, content, flags=re.DOTALL)
        with open(config_path, 'w', encoding='utf-8') as f:
            f.write(new_content)
        print(f"✅ Arquivo {config_path} atualizado com {len(symbols)} símbolos (top por volume).")
        return True
    else:
        print("❌ Padrão SYMBOLS não encontrado no arquivo.")
        return False

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--top', type=int, default=20, help='Número de top símbolos por volume (padrão: 20)')
    parser.add_argument('--testnet', action='store_true', help='Usar testnet (padrão: mainnet)')
    args = parser.parse_args()

    print(f"🔄 Buscando top {args.top} símbolos da Bybit (por volume 24h)...")
    symbols = fetch_top_symbols(limit=args.top, testnet=args.testnet)

    if symbols:
        print(f"📊 Top {len(symbols)} símbolos encontrados:")
        for i, sym in enumerate(symbols, 1):
            print(f"  {i:2d}. {sym}")
        if update_config_file(symbols):
            print("✅ Configuração atualizada com sucesso!")
        else:
            print("❌ Falha ao atualizar configuração.")
    else:
        print("❌ Não foi possível obter a lista de símbolos.")

if __name__ == "__main__":
    main()