from regime_agent_hmm import HMMRegimeAgent
from data_collector import DataCollector
import pandas as pd

# Defina os símbolos e timeframes que você usa no robô
symbols = ["BTCUSDT", "ETHUSDT", "ADAUSDT", "SOLUSDT", "XRPUSDT"]
timeframes = ["1m", "5m"]

agent = HMMRegimeAgent(n_regimes=4)  # número de regimes (pode ajustar)
collector = DataCollector()
df_dict = {}

for symbol in symbols:
    for tf in timeframes:
        print(f"Buscando dados para {symbol} - {tf}")
        df = collector.fetch_historical_data(symbol, tf, limit=10000)  # aumentei o limite
        if df is not None and len(df) > 1000:
            # Chave única para cada par símbolo+timeframe
            key = f"{symbol}_{tf}"
            df_dict[key] = df
        else:
            print(f"  -> Dados insuficientes para {symbol} {tf}")

print(f"Total de datasets carregados: {len(df_dict)}")
if len(df_dict) > 0:
    agent.train(df_dict)
    agent.save_model()
    print("✅ Modelo HMM treinado e salvo com sucesso!")
else:
    print("❌ Nenhum dado suficiente para treinar.")