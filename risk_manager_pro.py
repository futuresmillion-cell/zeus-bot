# risk_manager_pro.py
import numpy as np
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class RiskManagerPro:
    """
    Gerenciador de risco profissional para futuros:
    - Cálculo de posição baseado em risco (R)
    - Stops dinâmicos (ATR, percentual)
    - Limite de exposição por símbolo e total
    - Trailing stop
    - Controle de perdas consecutivas
    - Limite diário de perda/ganho
    """
    def __init__(self, config):
        self.config = config
        self.max_exposure_per_symbol = 0.20      # 20% da banca
        self.max_total_exposure = 0.50            # 50% da banca
        self.stop_loss_atr_multiplier = 1.5
        self.trailing_stop_activation = 0.5       # ativa após 0.5% de lucro
        self.max_consecutive_losses = 3
        self.daily_loss_limit = 0.05               # 5% da banca
        self.risk_per_trade = 0.01                  # 1% da banca por trade (R)

        self.loss_history = []
        self.consecutive_losses = 0
        self.current_positions = {}  # symbol -> size (exposição)
        self.daily_loss = 0
        self.daily_gain = 0
        self.last_reset_day = datetime.now().day

    def _reset_daily(self):
        today = datetime.now().day
        if today != self.last_reset_day:
            self.daily_loss = 0
            self.daily_gain = 0
            self.last_reset_day = today
            logger.info("Limites diários resetados.")

    def calculate_position_size(self, symbol, confidence, atr_percent, account_balance):
        """
        Calcula o tamanho da posição em USD com base no risco por trade (R).
        confidence: 0-100
        atr_percent: ATR percentual (ex: 0.5 para 0.5%)
        """
        self._reset_daily()

        # Verificar limites diários
        if self.daily_loss >= account_balance * self.daily_loss_limit:
            logger.warning("Limite diário de perda atingido. Não abrindo posição.")
            return 0
        if self.daily_gain >= account_balance * getattr(self.config, 'DAILY_GAIN_LIMIT_PERCENT', 10) / 100:
            logger.info("Limite diário de ganho atingido. Não abrindo posição.")
            return 0

        # Ajustar risco com base em perdas consecutivas
        if self.consecutive_losses > 0:
            risk_reduction = 0.5 ** self.consecutive_losses
        else:
            risk_reduction = 1.0

        risk_amount = account_balance * self.risk_per_trade * risk_reduction

        # Ajustar por confiança
        confidence_multiplier = 0.5 + (confidence / 100) * 1.0  # 0.5 a 1.5
        risk_amount *= confidence_multiplier

        # Verificar exposição
        current_exposure = sum(self.current_positions.values())
        if current_exposure >= self.max_total_exposure * account_balance:
            logger.warning("Exposição total máxima atingida.")
            return 0

        if symbol in self.current_positions:
            symbol_exposure = self.current_positions[symbol]
            if symbol_exposure >= self.max_exposure_per_symbol * account_balance:
                logger.warning(f"Exposição máxima para {symbol} atingida.")
                return 0

        # Tamanho final (considerando ATR para determinar o risco em USD)
        if atr_percent > 0:
            position_size = risk_amount / (atr_percent / 100)
        else:
            position_size = risk_amount * 100
        position_size = min(position_size, account_balance * 0.10)  # limite de 10% da banca
        return round(position_size, 2)

    def calculate_stop_loss(self, entry_price, direction, atr):
        """Calcula stop loss baseado em ATR."""
        stop_distance = atr * self.stop_loss_atr_multiplier
        if direction == 'CALL':
            return entry_price - stop_distance
        else:
            return entry_price + stop_distance

    def calculate_take_profit(self, entry_price, direction, atr, risk_reward=2.0):
        """Calcula take profit baseado em risco (R)."""
        risk = atr * self.stop_loss_atr_multiplier
        reward = risk * risk_reward
        if direction == 'CALL':
            return entry_price + reward
        else:
            return entry_price - reward

    def update_trailing_stop(self, symbol, current_price, current_stop, entry_price, direction):
        """Atualiza trailing stop se o lucro atingir o nível de ativação."""
        if direction == 'CALL':
            profit_pct = (current_price - entry_price) / entry_price * 100
            if profit_pct > self.trailing_stop_activation:
                new_stop = entry_price + (current_price - entry_price) * 0.5
                return max(current_stop, new_stop)
        else:
            profit_pct = (entry_price - current_price) / entry_price * 100
            if profit_pct > self.trailing_stop_activation:
                new_stop = entry_price - (entry_price - current_price) * 0.5
                return min(current_stop, new_stop)
        return current_stop

    def record_result(self, result, pnl):
        """Registra resultado de um trade."""
        if result == 'LOSS':
            self.consecutive_losses += 1
            self.daily_loss += abs(pnl)
        else:
            self.consecutive_losses = 0
            self.daily_gain += pnl
        self.loss_history.append(pnl)
        if len(self.loss_history) > 100:
            self.loss_history.pop(0)

    def should_cooldown(self):
        """Indica se deve parar de operar devido a perdas consecutivas."""
        return self.consecutive_losses >= self.max_consecutive_losses

    def get_cooldown_minutes(self):
        """Retorna minutos de pausa baseado em perdas consecutivas."""
        if self.consecutive_losses >= 5:
            return 60
        elif self.consecutive_losses >= 3:
            return 30
        elif self.consecutive_losses >= 2:
            return 15
        return 0

    def open_position(self, symbol, size):
        """Registra abertura de posição."""
        self.current_positions[symbol] = size

    def close_position(self, symbol):
        """Registra fechamento de posição."""
        if symbol in self.current_positions:
            del self.current_positions[symbol]