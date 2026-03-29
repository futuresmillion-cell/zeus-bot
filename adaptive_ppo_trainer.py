# adaptive_ppo_trainer.py
import numpy as np
import torch
import logging
from collections import deque
import optuna
import json
import os
from datetime import datetime

logger = logging.getLogger(__name__)

class AdaptivePPOTrainer:
    def __init__(self, ppo_agent, config, window_size=1000, patience=5):
        self.ppo = ppo_agent
        self.config = config
        self.window_size = window_size
        self.patience = patience

        self.reward_history = deque(maxlen=window_size * 2)
        self.win_rate_history = deque(maxlen=window_size * 2)
        self.loss_history = deque(maxlen=window_size)

        self.baseline_reward = None
        self.stagnation_counter = 0
        self.adaptation_count = 0
        self.last_adaptation = datetime.now()

        self.current_params = {
            'entropy_coef': getattr(config, 'ENTROPY_COEF', 0.05),
            'lr': getattr(config, 'RL_LEARNING_RATE', 0.00003),
            'clip_epsilon': getattr(config, 'CLIP_EPSILON', 0.3),
            'kl_coef': getattr(config, 'KL_COEF', 0.02),
        }

        self.param_ranges = {
            'entropy_coef': (0.01, 0.2),
            'lr': (1e-6, 1e-4),
            'clip_epsilon': (0.1, 0.5),
            'kl_coef': (0.01, 0.1),
        }

        logger.info("Sistema autoajustável inicializado")

    def update_metrics(self, reward, win_rate, loss):
        self.reward_history.append(reward)
        self.win_rate_history.append(win_rate)
        self.loss_history.append(loss)

        if len(self.reward_history) >= self.window_size and \
           len(self.reward_history) % 100 == 0:
            self._check_and_adapt()

    def _check_and_adapt(self):
        recent_rewards = list(self.reward_history)[-self.window_size:]
        older_rewards = list(self.reward_history)[-self.window_size*2:-self.window_size]

        if len(older_rewards) < self.window_size // 2:
            return

        recent_mean = np.mean(recent_rewards)
        older_mean = np.mean(older_rewards)

        x = np.arange(len(recent_rewards))
        slope = np.polyfit(x, recent_rewards, 1)[0]

        improvement = recent_mean - older_mean
        is_stagnant = abs(improvement) < 0.01 * abs(older_mean) and abs(slope) < 0.001
        is_degrading = recent_mean < older_mean * 0.95

        if is_stagnant or is_degrading:
            self.stagnation_counter += 1
            logger.warning(f"Detectada estagnação/degradacão ({self.stagnation_counter}/{self.patience})")
            logger.warning(f"  Melhoria: {improvement:.4f}, Tendência: {slope:.6f}")

            if self.stagnation_counter >= self.patience:
                self._adapt_hyperparameters()
                self.stagnation_counter = 0
        else:
            self.stagnation_counter = max(0, self.stagnation_counter - 1)

    def _adapt_hyperparameters(self):
        self.adaptation_count += 1
        logger.info(f"=== ADAPTAÇÃO #{self.adaptation_count} ===")

        recent_win_rate = np.mean(list(self.win_rate_history)[-100:])

        if recent_win_rate < 0.5:
            new_entropy = min(self.current_params['entropy_coef'] * 1.5, 
                              self.param_ranges['entropy_coef'][1])
            logger.info(f"Win rate baixo ({recent_win_rate:.2f}) -> Aumentando entropia para {new_entropy:.4f}")
        else:
            new_entropy = max(self.current_params['entropy_coef'] * 0.9,
                              self.param_ranges['entropy_coef'][0])
            logger.info(f"Win rate OK ({recent_win_rate:.2f}) -> Reduzindo entropia para {new_entropy:.4f}")

        self.current_params['entropy_coef'] = new_entropy

        recent_loss = np.mean(list(self.loss_history)[-100:])
        loss_std = np.std(list(self.loss_history)[-100:])

        if loss_std > abs(recent_loss) * 0.5:
            new_lr = max(self.current_params['lr'] * 0.5, self.param_ranges['lr'][0])
            logger.info(f"Perda instável (std={loss_std:.4f}) -> Reduzindo LR para {new_lr:.6f}")
            self.current_params['lr'] = new_lr

        if recent_win_rate < 0.45:
            new_clip = min(self.current_params['clip_epsilon'] * 1.2,
                           self.param_ranges['clip_epsilon'][1])
            logger.info(f"Performance fraca -> Aumentando clip_epsilon para {new_clip:.3f}")
            self.current_params['clip_epsilon'] = new_clip

        self._apply_parameters()
        self._log_adaptation()

    def _apply_parameters(self):
        if hasattr(self.ppo, 'entropy_coef'):
            self.ppo.entropy_coef = self.current_params['entropy_coef']
        if hasattr(self.ppo, 'clip_epsilon'):
            self.ppo.clip_epsilon = self.current_params['clip_epsilon']
        if hasattr(self.ppo, 'kl_coef'):
            self.ppo.kl_coef = self.current_params['kl_coef']
        if hasattr(self.ppo, 'optimizer'):
            for param_group in self.ppo.optimizer.param_groups:
                param_group['lr'] = self.current_params['lr']
        logger.info(f"Parâmetros aplicados: {self.current_params}")

    def _log_adaptation(self):
        log_entry = {
            'timestamp': datetime.now().isoformat(),
            'adaptation': self.adaptation_count,
            'params': self.current_params.copy(),
            'metrics': {
                'recent_win_rate': float(np.mean(list(self.win_rate_history)[-100:])),
                'recent_reward': float(np.mean(list(self.reward_history)[-100:])),
                'recent_loss': float(np.mean(list(self.loss_history)[-100:])),
            }
        }
        os.makedirs('logs/adaptations', exist_ok=True)
        filename = f"logs/adaptations/adaptation_{datetime.now().strftime('%Y%m%d')}.json"
        try:
            with open(filename, 'a') as f:
                f.write(json.dumps(log_entry) + '\n')
        except Exception as e:
            logger.error(f"Erro ao salvar log de adaptação: {e}")

    def optimize_hyperparameters(self, study_name="ppo_optimization", n_trials=20):
        def objective(trial):
            entropy = trial.suggest_float('entropy_coef', 0.01, 0.2)
            lr = trial.suggest_float('lr', 1e-6, 1e-4, log=True)
            clip = trial.suggest_float('clip_epsilon', 0.1, 0.5)
            kl = trial.suggest_float('kl_coef', 0.01, 0.1)

            old_params = self.current_params.copy()
            self.current_params.update({
                'entropy_coef': entropy,
                'lr': lr,
                'clip_epsilon': clip,
                'kl_coef': kl,
            })
            self._apply_parameters()

            score = np.mean(list(self.win_rate_history)[-50:])

            self.current_params = old_params
            self._apply_parameters()
            return score

        study = optuna.create_study(
            study_name=study_name,
            direction='maximize',
            storage=f"sqlite:///{study_name}.db",
            load_if_exists=True
        )
        study.optimize(objective, n_trials=n_trials)

        best_params = study.best_params
        logger.info(f"Melhores parâmetros encontrados: {best_params}")
        logger.info(f"Melhor win rate: {study.best_value:.4f}")

        for key, value in best_params.items():
            if key in self.current_params:
                self.current_params[key] = value
        self._apply_parameters()
        self.last_adaptation = datetime.now()
        return study.best_value

class AdaptivePPOCallback:
    def __init__(self, trainer, check_interval=100):
        self.trainer = trainer
        self.check_interval = check_interval
        self.step = 0
        self.rewards = []
        self.win_rates = []
        self.losses = []

    def on_batch_end(self, reward, win_rate, loss):
        self.step += 1
        self.rewards.append(reward)
        self.win_rates.append(win_rate)
        self.losses.append(loss)

        if self.step % self.check_interval == 0:
            avg_reward = np.mean(self.rewards[-self.check_interval:])
            avg_win_rate = np.mean(self.win_rates[-self.check_interval:])
            avg_loss = np.mean(self.losses[-self.check_interval:])
            self.trainer.update_metrics(avg_reward, avg_win_rate, avg_loss)
            self.rewards = []
            self.win_rates = []
            self.losses = []

    def on_epoch_end(self, epoch, epochs):
        if epoch > epochs * 0.8:
            recent_win = np.mean(self.win_rates[-100:]) if self.win_rates else 0
            if recent_win < 0.55:
                logger.info("Iniciando otimização Bayesiana para ajuste fino")
                self.trainer.optimize_hyperparameters(n_trials=10)