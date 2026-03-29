# scenario_simulator.py
import numpy as np
import torch
import logging

logger = logging.getLogger(__name__)

class ScenarioSimulator:
    """
    Simula múltiplos cenários futuros de preço usando modelos generativos.
    Inspirado no Adaptive MCTS da Allie.
    """
    def __init__(self, price_model, orderflow_model, num_simulations=100, horizon=10):
        """
        Args:
            price_model: instância de PricePredictor (com método predict_next)
            orderflow_model: instância de LOBERTOrderFlowPredictor (com método predict_next)
            num_simulations: número de simulações por ação
            horizon: número de passos à frente simulados
        """
        self.price_model = price_model
        self.orderflow_model = orderflow_model
        self.num_simulations = num_simulations
        self.horizon = horizon

    def simulate_action(self, current_state, action, confidence, entry_price, stop_loss, take_profit):
        """
        Simula o resultado de uma ação em múltiplos cenários.

        Args:
            current_state: dicionário com 'price', 'orderflow' (lista de tokens)
            action: 0 (PUT), 1 (HOLD), 2 (CALL)
            confidence: confiança original da ação (0-100)
            entry_price: preço de entrada
            stop_loss: preço de stop loss
            take_profit: preço de take profit

        Returns:
            win_rate: fração de simulações que resultaram em lucro
            adjusted_confidence: confiança ajustada (win_rate * confidence)
        """
        if action == 1:  # HOLD não precisa simular
            return 1.0, confidence

        wins = 0
        losses = 0

        for sim in range(self.num_simulations):
            # Cópia do estado atual para simulação
            sim_price = current_state.get('price', entry_price)
            sim_flow = current_state.get('orderflow', None)

            # Simula horizonte passos à frente
            for step in range(self.horizon):
                # 1. Prever próximo fluxo de ordens (se disponível)
                if self.orderflow_model is not None and sim_flow is not None:
                    next_flow = self.orderflow_model.predict_next(sim_flow)
                    # Atualizar sim_flow (simplificado: adicionar e remover primeiro)
                    sim_flow = sim_flow[1:] + [next_flow]

                # 2. Prever próximo preço baseado no preço atual
                # O price_model.predict_next espera uma sequência de preços
                # Vamos usar uma janela dos últimos preços (aqui simplificado)
                price_seq = [sim_price] * self.price_model.seq_len
                next_price = self.price_model.predict_next(price_seq)
                sim_price = next_price

                # 3. Verificar se atingiu stop ou take
                if action == 2:  # CALL
                    if sim_price >= take_profit:
                        wins += 1
                        break
                    elif sim_price <= stop_loss:
                        losses += 1
                        break
                elif action == 0:  # PUT
                    if sim_price <= take_profit:
                        wins += 1
                        break
                    elif sim_price >= stop_loss:
                        losses += 1
                        break
            else:
                # Não atingiu stop/take, avaliar pelo preço final
                if action == 2 and sim_price > entry_price:
                    wins += 1
                elif action == 0 and sim_price < entry_price:
                    wins += 1
                else:
                    losses += 1

        total = wins + losses
        win_rate = wins / total if total > 0 else 0.5
        adjusted_confidence = confidence * win_rate
        return win_rate, adjusted_confidence

    def adaptive_search(self, current_state, action, confidence, entry_price, stop_loss, take_profit,
                        time_budget_ms=1000):
        """
        Versão com tempo adaptativo: executa quantas simulações couberem no tempo dado.
        """
        import time
        start = time.time()
        wins = 0
        losses = 0
        sim_count = 0

        while (time.time() - start) * 1000 < time_budget_ms:
            win, _ = self.simulate_action(current_state, action, confidence,
                                          entry_price, stop_loss, take_profit)
            if win:
                wins += 1
            else:
                losses += 1
            sim_count += 1

        total = wins + losses
        win_rate = wins / total if total > 0 else 0.5
        adjusted_confidence = confidence * win_rate
        logger.info(f"Adaptive search: {sim_count} sims, win_rate={win_rate:.3f}")
        return win_rate, adjusted_confidence