# imagination_engine.py
import torch
import numpy as np

class ImaginationEngine:
    """
    Motor de imaginação que usa o world model para simular trajetórias futuras.
    """
    def __init__(self, world_model, policy_net, horizon=20, num_simulations=50):
        self.world_model = world_model
        self.policy = policy_net  # policy_net deve ter método get_action(state) -> ação
        self.horizon = horizon
        self.num_simulations = num_simulations
        self.device = next(world_model.parameters()).device

    def imagine_trajectories(self, initial_state):
        """
        Gera num_simulations trajetórias imaginadas de horizon passos.
        Retorna a trajetória com melhor Sharpe Ratio e o valor do Sharpe.
        """
        initial_state_t = torch.FloatTensor(initial_state).unsqueeze(0).to(self.device)
        best_sharpe = -float('inf')
        best_trajectory = None

        for _ in range(self.num_simulations):
            state = initial_state_t
            hidden = torch.zeros(1, self.world_model.latent_dim).to(self.device)
            rewards = []
            states = [state.cpu().numpy()]

            for t in range(self.horizon):
                # Política age no estado atual
                action_probs = self.policy(state)[0]  # assume que policy retorna probabilidades
                action = torch.multinomial(action_probs, 1).item()

                # World model prevê próximo estado e recompensa
                next_state_pred, reward, hidden = self.world_model.imagine_step(state, action, hidden)

                rewards.append(reward)
                states.append(next_state_pred.cpu().numpy())
                state = next_state_pred

            # Calcular Sharpe Ratio da trajetória
            returns = np.array(rewards)
            if len(returns) > 1 and returns.std() > 0:
                sharpe = returns.mean() / (returns.std() + 1e-8)
            else:
                sharpe = 0.0

            if sharpe > best_sharpe:
                best_sharpe = sharpe
                best_trajectory = (states, rewards)

        return best_trajectory, best_sharpe

    def evaluate_action(self, initial_state, action):
        """
        Avalia uma ação específica imaginando N trajetórias a partir dela.
        Retorna o Sharpe médio e a confiança.
        """
        initial_state_t = torch.FloatTensor(initial_state).unsqueeze(0).to(self.device)
        all_sharpes = []

        for _ in range(self.num_simulations):
            state = initial_state_t
            hidden = torch.zeros(1, self.world_model.latent_dim).to(self.device)
            rewards = []

            # Primeiro passo com a ação dada
            next_state_pred, reward, hidden = self.world_model.imagine_step(state, action, hidden)
            rewards.append(reward)
            state = next_state_pred

            # Depois, continua com a política
            for t in range(1, self.horizon):
                action_probs = self.policy(state)[0]
                action = torch.multinomial(action_probs, 1).item()
                next_state_pred, reward, hidden = self.world_model.imagine_step(state, action, hidden)
                rewards.append(reward)
                state = next_state_pred

            returns = np.array(rewards)
            if len(returns) > 1 and returns.std() > 0:
                sharpe = returns.mean() / (returns.std() + 1e-8)
            else:
                sharpe = 0.0
            all_sharpes.append(sharpe)

        mean_sharpe = np.mean(all_sharpes)
        std_sharpe = np.std(all_sharpes)
        confidence = 1.0 / (1.0 + std_sharpe)  # quanto menor o desvio, maior a confiança
        return mean_sharpe, confidence