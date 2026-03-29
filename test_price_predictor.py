# test_price_predictor.py
from price_predictor import PricePredictor
import numpy as np

def main():
    # Carregar o modelo treinado
    model = PricePredictor()
    model.load_model('models/price_predictor.pth')
    
    # Criar uma sequência de preços de exemplo (substitua por dados reais se quiser)
    # Aqui usamos uma pequena tendência de alta
    prices = [50000, 50100, 50200, 50300, 50400, 50500, 50600, 50700, 50800, 50900]
    
    # Fazer a previsão do próximo preço
    pred = model.predict_next(prices)
    
    print(f"Sequência de preços: {prices}")
    print(f"Próximo preço previsto: {pred:.2f}")
    
    # Testar com uma sequência aleatória para ver se há variação
    random_prices = np.random.normal(50000, 100, 10).tolist()
    pred2 = model.predict_next(random_prices)
    print(f"\nSequência aleatória: {[round(p,2) for p in random_prices]}")
    print(f"Previsão para aleatória: {pred2:.2f}")

if __name__ == "__main__":
    main()