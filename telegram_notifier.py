# telegram_notifier.py
import requests
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

class TelegramNotifier:
    """
    Envia notificações para um chat do Telegram via Bot.
    """
    def __init__(self, bot_token, chat_id):
        """
        Inicializa o notificador.
        :param bot_token: Token do Bot (fornecido pelo BotFather)
        :param chat_id: ID do chat (pode ser seu ID pessoal ou de um grupo)
        """
        self.bot_token = bot_token
        self.chat_id = chat_id
        self.base_url = f"https://api.telegram.org/bot{self.bot_token}/sendMessage"
        self.enabled = bool(bot_token and chat_id)
        if self.enabled:
            logger.info("TelegramNotifier inicializado e ativo.")
        else:
            logger.warning("TelegramNotifier não configurado (token ou chat_id ausente).")

    def send_message(self, text, parse_mode='HTML'):
        """
        Envia uma mensagem de texto para o chat.
        """
        if not self.enabled:
            return
        try:
            payload = {
                'chat_id': self.chat_id,
                'text': text,
                'parse_mode': parse_mode
            }
            response = requests.post(self.base_url, data=payload, timeout=5)
            if response.status_code != 200:
                logger.error(f"Erro ao enviar mensagem Telegram: {response.text}")
        except Exception as e:
            logger.error(f"Falha na comunicação com Telegram: {e}")

    def format_signal(self, signal):
        """Formata um sinal para envio."""
        emoji = "🟢" if signal['operacao'] == 'CALL' else "🔴"
        return f"""
{emoji} <b>NOVO SINAL</b>
Par: {signal['par']}
Operação: {signal['operacao']}
Entrada: {signal['entrada']}
Timeframe: {signal['timeframe']}
Confiança: {signal['confianca']:.1f}%
Tamanho: $ {signal.get('tamanho', 0):.2f}
"""

    def format_trade_result(self, signal, result, balance):
        """Formata o resultado de um trade."""
        emoji = "✅" if result == 'WIN' else "❌"
        return f"""
{emoji} <b>RESULTADO</b>
Par: {signal['par']}
Operação: {signal['operacao']}
Resultado: {result}
Preço: {signal.get('preco_abertura', 'N/A')} → {signal.get('preco_fechamento', 'N/A')}
Saldo atual: $ {balance:.2f}
"""

    def format_daily_limit(self, limit_type, current_change, limit_percent):
        """Formata alerta de limite diário."""
        emoji = "⛔" if limit_type == 'loss' else "🎯"
        return f"""
{emoji} <b>LIMITE DIÁRIO ATINGIDO</b>
Tipo: {'Perda' if limit_type == 'loss' else 'Ganho'}
Limite: {limit_percent}%
Variação atual: {current_change:.2f}%
Operações pausadas até amanhã.
"""

    def format_pause(self, reason):
        """Formata mensagem de pausa (horário, etc.)."""
        return f"""
⏸️ <b>ZEUS EM PAUSA</b>
Motivo: {reason}
Horário: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}
"""

    def format_resume(self):
        """Formata mensagem de retomada."""
        return f"""
▶️ <b>ZEUS RETOMOU OPERAÇÕES</b>
Horário: {datetime.now().strftime('%d/%m/%Y %H:%M:%S')}
"""