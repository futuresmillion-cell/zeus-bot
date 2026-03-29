import numpy as np
import pandas as pd
from datetime import datetime
import random
import json
import os
import logging

logger = logging.getLogger(__name__)

class TradingAIFinal:
    """
    IA COMPLETA com todos os indicadores técnicos + Livro de Ordens
    Inclui análise de SUPORTE E RESISTÊNCIA (S/R) - CORRIGIDO
    """

    def __init__(self):
        self.performance_history = []
        self.total_trades = 0
        self.wins = 0
        self.losses = 0
        self.consecutive_wins = 0
        self.max_consecutive_wins = 0
        self.performance_file = "data/performance.json"
        self.load_performance()

        # Pesos dos indicadores (ajustáveis por aprendizado)
        self.weights = {
            'rsi': 1.0,
            'macd': 1.2,
            'bollinger': 1.1,
            'moving_averages_short': 1.0,
            'moving_averages_long': 0.8,
            'volume': 1.3,
            'atr': 0.8,
            'candle_patterns': 1.4,
            'support_resistance': 1.2,
            'order_book': 1.5
        }

    def load_performance(self):
        """Carrega histórico de performance"""
        try:
            if os.path.exists(self.performance_file):
                with open(self.performance_file, 'r') as f:
                    data = json.load(f)
                    self.wins = data.get('wins', 0)
                    self.losses = data.get('losses', 0)
                    self.total_trades = self.wins + self.losses
                    self.max_consecutive_wins = data.get('max_consecutive_wins', 0)
                    self.weights.update(data.get('weights', self.weights))
                    logger.info(f"📊 Performance carregada: {self.wins}W / {self.losses}L")
        except:
            pass

    def save_performance(self):
        """Salva performance"""
        try:
            os.makedirs('data', exist_ok=True)
            data = {
                'wins': self.wins,
                'losses': self.losses,
                'max_consecutive_wins': self.max_consecutive_wins,
                'weights': self.weights,
                'last_update': datetime.now().isoformat()
            }
            with open(self.performance_file, 'w') as f:
                json.dump(data, f, indent=2)
        except:
            pass

    # ========== INDICADORES TÉCNICOS ==========

    def calculate_rsi(self, closes, period=14):
        """Calcula RSI"""
        if len(closes) < period + 1:
            return 50

        gains = []
        losses = []
        for i in range(1, len(closes)):
            diff = closes[i] - closes[i-1]
            if diff > 0:
                gains.append(diff)
                losses.append(0)
            else:
                gains.append(0)
                losses.append(abs(diff))

        avg_gain = np.mean(gains[-period:]) if len(gains) >= period else 0
        avg_loss = np.mean(losses[-period:]) if len(losses) >= period else 1
        rs = avg_gain / avg_loss if avg_loss > 0 else 0
        rsi = 100 - (100 / (1 + rs))
        return rsi

    def calculate_macd(self, closes):
        """Calcula MACD"""
        if len(closes) < 26:
            return 0, 0, 0

        series = pd.Series(closes)
        ema12 = series.ewm(span=12).mean().iloc[-1]
        ema26 = series.ewm(span=26).mean().iloc[-1]
        macd = ema12 - ema26
        signal = series.ewm(span=9).mean().iloc[-1]
        histogram = macd - signal
        return macd, signal, histogram

    def calculate_bollinger(self, closes, period=20):
        """Calcula Bandas de Bollinger"""
        if len(closes) < period:
            return 0, 0, 0.5, 0

        sma = np.mean(closes[-period:])
        std = np.std(closes[-period:])
        upper = sma + (std * 2)
        lower = sma - (std * 2)
        current = closes[-1]

        if upper != lower:
            position = (current - lower) / (upper - lower)
        else:
            position = 0.5

        width = (upper - lower) / sma * 100 if sma > 0 else 0
        return upper, lower, position, width

    def calculate_atr(self, highs, lows, closes, period=14):
        """Calcula ATR (Average True Range)"""
        if len(highs) < period + 1:
            return 0, 0

        tr = []
        for i in range(1, len(highs)):
            high_low = highs[i] - lows[i]
            high_close = abs(highs[i] - closes[i-1])
            low_close = abs(lows[i] - closes[i-1])
            tr.append(max(high_low, high_close, low_close))

        atr = np.mean(tr[-period:]) if len(tr) >= period else 0
        atr_percent = (atr / closes[-1]) * 100 if closes[-1] > 0 else 0
        return atr, atr_percent

    def detect_candle_patterns(self, df):
        """Detecta padrões de candles"""
        patterns = []

        if len(df) < 3:
            return patterns

        last = df.iloc[-1]
        prev = df.iloc[-2]
        prev2 = df.iloc[-3] if len(df) >= 3 else None

        open_p = last['open']
        close_p = last['close']
        high_p = last['high']
        low_p = last['low']

        body = abs(close_p - open_p)
        range_candle = high_p - low_p
        if range_candle == 0:
            return patterns

        upper_shadow = high_p - max(open_p, close_p)
        lower_shadow = min(open_p, close_p) - low_p

        # Doji (corpo muito pequeno)
        if body < (range_candle * 0.1) and range_candle > 0:
            patterns.append(('doji', 0.6))

        # Martelo (sombra inferior longa)
        if lower_shadow > body * 2 and upper_shadow < body * 0.3 and close_p > open_p:
            patterns.append(('hammer', 0.9))

        # Martelo invertido (sombra superior longa)
        if upper_shadow > body * 2 and lower_shadow < body * 0.3 and close_p > open_p:
            patterns.append(('inverted_hammer', 0.8))

        # Estrela cadente (sombra superior longa, corpo pequeno)
        if upper_shadow > body * 2 and lower_shadow < body * 0.3 and close_p < open_p:
            patterns.append(('shooting_star', 0.9))

        # Engolfo de alta
        if prev is not None:
            prev_body = abs(prev['close'] - prev['open'])
            if close_p > open_p and prev['close'] < prev['open']:
                if body > prev_body * 1.2 and close_p > prev['open']:
                    patterns.append(('bullish_engulfing', 1.0))

        # Engolfo de baixa
        if prev is not None:
            prev_body = abs(prev['close'] - prev['open'])
            if close_p < open_p and prev['close'] > prev['open']:
                if body > prev_body * 1.2 and close_p < prev['open']:
                    patterns.append(('bearish_engulfing', 1.0))

        # Três soldados brancos
        if prev2 is not None:
            if (close_p > open_p and prev['close'] > prev['open'] and 
                prev2['close'] > prev2['open']):
                if close_p > prev['close'] > prev2['close']:
                    patterns.append(('three_white_soldiers', 1.2))

        # Três corvos negros
        if prev2 is not None:
            if (close_p < open_p and prev['close'] < prev['open'] and 
                prev2['close'] < prev2['open']):
                if close_p < prev['close'] < prev2['close']:
                    patterns.append(('three_black_crows', 1.2))

        return patterns

    # ========== ANÁLISE DO LIVRO DE ORDENS ==========

    def analyze_order_book(self, order_book_data):
        """
        Analisa livro de ordens em tempo real
        """
        if not order_book_data:
            return 0, []

        score = 0
        reasons = []

        # 1. Order Flow Imbalance (OFI)
        ofi = order_book_data.get('ofi', 0)
        if abs(ofi) > 0.5:
            if ofi > 0:
                score += 3
                reasons.append(f"OFI muito positivo ({ofi:.2f})")
            else:
                score -= 3
                reasons.append(f"OFI muito negativo ({ofi:.2f})")
        elif abs(ofi) > 0.3:
            if ofi > 0:
                score += 2
                reasons.append(f"OFI positivo ({ofi:.2f})")
            else:
                score -= 2
                reasons.append(f"OFI negativo ({ofi:.2f})")
        elif abs(ofi) > 0.1:
            if ofi > 0:
                score += 1
                reasons.append(f"OFI levemente positivo ({ofi:.2f})")
            else:
                score -= 1
                reasons.append(f"OFI levemente negativo ({ofi:.2f})")

        # 2. Iceberg Orders
        icebergs = order_book_data.get('icebergs', 0)
        if icebergs > 3:
            if ofi > 0:
                score += 3
                reasons.append(f"Múltiplos icebergs COMPRADORES")
            else:
                score -= 3
                reasons.append(f"Múltiplos icebergs VENDEDORES")
        elif icebergs > 1:
            if ofi > 0:
                score += 2
                reasons.append(f"Icebergs COMPRADORES")
            else:
                score -= 2
                reasons.append(f"Icebergs VENDEDORES")
        elif icebergs > 0:
            if ofi > 0:
                score += 1
                reasons.append("Possível iceberg COMPRADOR")
            else:
                score -= 1
                reasons.append("Possível iceberg VENDEDOR")

        # 3. Spoofing Detection
        spoofing = order_book_data.get('spoofing', 0)
        if spoofing > 2:
            score -= 4
            reasons.append("ALTO SPOOFING")
        elif spoofing > 1:
            score -= 2
            reasons.append("Spoofing detectado")
        elif spoofing > 0:
            score -= 1
            reasons.append("Suspeita spoofing")

        # 4. Depth Imbalance
        depth_imb = order_book_data.get('depth_imbalance', 0)
        if abs(depth_imb) > 0.6:
            if depth_imb > 0:
                score += 3
                reasons.append("Forte concentração COMPRA")
            else:
                score -= 3
                reasons.append("Forte concentração VENDA")
        elif abs(depth_imb) > 0.4:
            if depth_imb > 0:
                score += 2
                reasons.append("Concentração COMPRA")
            else:
                score -= 2
                reasons.append("Concentração VENDA")

        # 5. Bid-Ask Ratio
        bid_ask_ratio = order_book_data.get('bid_ask_ratio', 1.0)
        if bid_ask_ratio > 2.0:
            score += 2
            reasons.append("Muito mais bids")
        elif bid_ask_ratio > 1.5:
            score += 1
            reasons.append("Mais bids")
        elif bid_ask_ratio < 0.5:
            score -= 2
            reasons.append("Muito mais asks")
        elif bid_ask_ratio < 0.7:
            score -= 1
            reasons.append("Mais asks")

        return score, reasons

    # ========== MÉTODO PRINCIPAL ==========

    def analyze_candles(self, df, order_book_data=None):
        """
        MÉTODO PRINCIPAL - Analisa candles com TODOS os indicadores + Livro de Ordens
        Retorna: prediction, confidence, analysis, patterns_list
        """
        # Valores padrão para retorno em caso de erro
        prediction = 'HOLD'
        confidence = 0
        reason_str = "Erro na análise"
        patterns_list = []

        if df is None or len(df) < 50:
            return 'HOLD', 0, "Dados insuficientes", []

        try:
            # Extrair dados
            closes = df['close'].values
            highs = df['high'].values
            lows = df['low'].values
            volumes = df['volume'].values

            current_price = closes[-1]

            # ========== 1. RSI ==========
            rsi = self.calculate_rsi(closes)
            rsi_score = 0
            if rsi < 30:
                rsi_score = 3
            elif rsi < 40:
                rsi_score = 2
            elif rsi > 70:
                rsi_score = -3
            elif rsi > 60:
                rsi_score = -2

            # ========== 2. MACD ==========
            macd, signal, hist = self.calculate_macd(closes)
            macd_score = 0
            if macd > signal and hist > 0:
                macd_score = 2
            elif macd < signal and hist < 0:
                macd_score = -2

            # ========== 3. Bollinger Bands ==========
            bb_upper, bb_lower, bb_position, bb_width = self.calculate_bollinger(closes)
            bb_score = 0
            if bb_position < 0.2:
                bb_score = 2
            elif bb_position > 0.8:
                bb_score = -2

            # ========== 4. Médias Móveis ==========
            sma_20 = np.mean(closes[-20:]) if len(closes) >= 20 else current_price
            sma_50 = np.mean(closes[-50:]) if len(closes) >= 50 else current_price

            ma_score = 0
            if current_price > sma_20 and sma_20 > sma_50:
                ma_score = 2
            elif current_price < sma_20 and sma_20 < sma_50:
                ma_score = -2
            elif current_price > sma_20:
                ma_score = 1
            elif current_price < sma_20:
                ma_score = -1

            # ========== 5. Volume ==========
            avg_volume = np.mean(volumes[-20:]) if len(volumes) >= 20 else 1
            volume_ratio = volumes[-1] / avg_volume if avg_volume > 0 else 1
            volume_score = 0
            if volume_ratio > 2.0:
                volume_score = 3
            elif volume_ratio > 1.5:
                volume_score = 2
            elif volume_ratio > 1.2:
                volume_score = 1

            # ========== 6. ATR (Volatilidade) ==========
            atr, atr_percent = self.calculate_atr(highs, lows, closes)
            atr_score = 0
            if atr_percent > 2.0:
                atr_score = -1
            elif atr_percent < 0.5:
                atr_score = 1

            # ========== 7. Padrões de Candles ==========
            patterns = self.detect_candle_patterns(df)
            pattern_score = 0
            pattern_reasons = []
            patterns_list = []

            for pattern, strength in patterns:
                pattern_name = pattern.replace('_', ' ').title()
                confidence_pct = strength * 100
                patterns_list.append({
                    'type': pattern_name,
                    'confidence': min(confidence_pct, 100)
                })

                if 'bullish' in pattern or 'hammer' in pattern or 'doji' in pattern:
                    pattern_score += strength
                    pattern_reasons.append(pattern_name)
                elif 'bearish' in pattern or 'shooting' in pattern:
                    pattern_score -= strength
                    pattern_reasons.append(pattern_name)

            # ========== 8. SUPORTE E RESISTÊNCIA (CORRIGIDO) ==========
            recent_high = np.max(highs[-20:]) if len(highs) >= 20 else current_price
            recent_low = np.min(lows[-20:]) if len(lows) >= 20 else current_price

            near_support_pct = (current_price - recent_low) / recent_low * 100 if recent_low > 0 else 100
            near_resistance_pct = (recent_high - current_price) / current_price * 100 if current_price > 0 else 100

            sr_score = 0
            sr_reason = ""

            # Lógica CORRETA: só um dos dois pode ser verdade
            if near_resistance_pct < 0.5:  # Menos de 0.5% da resistência
                sr_score = -2
                sr_reason = "Resistência"
                # logger.debug(f"   🔴 Preço próximo à RESISTÊNCIA: {near_resistance_pct:.2f}%")  # removido
            elif near_support_pct < 0.5:    # Menos de 0.5% do suporte
                sr_score = 2
                sr_reason = "Suporte"
                # logger.debug(f"   🟢 Preço próximo ao SUPORTE: {near_support_pct:.2f}%")  # removido

            # ========== 9. LIVRO DE ORDENS ==========
            ob_score = 0
            ob_reasons = []
            if order_book_data:
                ob_score, ob_reasons = self.analyze_order_book(order_book_data)

            # ========== PONTUAÇÃO FINAL PONDERADA ==========
            total_score = (
                rsi_score * self.weights['rsi'] +
                macd_score * self.weights['macd'] +
                bb_score * self.weights['bollinger'] +
                ma_score * self.weights['moving_averages_short'] +
                volume_score * self.weights['volume'] +
                atr_score * self.weights['atr'] +
                pattern_score * self.weights['candle_patterns'] +
                sr_score * self.weights['support_resistance'] +
                ob_score * self.weights['order_book']
            )

            # ========== MONTAR RAZÕES ==========
            reasons = []

            if rsi_score > 0:
                reasons.append(f"RSI sobrevenda ({rsi:.1f})")
            elif rsi_score < 0:
                reasons.append(f"RSI sobrecompra ({rsi:.1f})")

            if macd_score > 0:
                reasons.append("MACD altista")
            elif macd_score < 0:
                reasons.append("MACD baixista")

            if bb_score > 0:
                reasons.append("Banda inferior")
            elif bb_score < 0:
                reasons.append("Banda superior")

            if ma_score > 0:
                reasons.append("Tendência alta")
            elif ma_score < 0:
                reasons.append("Tendência baixa")

            if volume_score > 0:
                reasons.append(f"Volume alto ({volume_ratio:.1f}x)")

            if pattern_reasons:
                reasons.append(f"{pattern_reasons[0]}")

            # Adicionar S/R apenas se existir
            if sr_reason:
                reasons.append(sr_reason)

            reasons.extend(ob_reasons[:2])

            # ========== DECISÃO FINAL ==========
            confidence = min(abs(total_score) * 8 + 55, 95)

            if total_score > 3:
                prediction = 'CALL'
            elif total_score < -3:
                prediction = 'PUT'
            else:
                prediction = 'HOLD'
                confidence = 0
                reasons = ["Mercado lateral"]

            reason_str = " | ".join(reasons[:5]) if reasons else "Análise técnica"

            return prediction, confidence, reason_str, patterns_list

        except Exception as e:
            logger.error(f"Erro na análise: {e}")
            import traceback
            traceback.print_exc()
            return 'HOLD', 0, "Erro na análise", []

    def update_with_result(self, symbol, prediction, result, timeframe):
        """Atualiza IA com resultado da operação"""
        self.total_trades += 1

        if result == 'WIN':
            self.wins += 1
            self.consecutive_wins += 1
            if self.consecutive_wins > self.max_consecutive_wins:
                self.max_consecutive_wins = self.consecutive_wins
        else:
            self.losses += 1
            self.consecutive_wins = 0

        self.performance_history.append({
            'timestamp': datetime.now().isoformat(),
            'symbol': symbol,
            'prediction': prediction,
            'result': result,
            'timeframe': timeframe
        })

        win_rate = (self.wins / self.total_trades * 100) if self.total_trades > 0 else 0
        self.save_performance()

        # A cada 10 trades, mostrar estatísticas
        if self.total_trades % 10 == 0:
            logger.info(f"\n📊 ESTATÍSTICAS APÓS {self.total_trades} TRADES:")
            logger.info(f"   Wins: {self.wins} | Losses: {self.losses}")
            logger.info(f"   Taxa de acerto: {win_rate:.1f}%")
            logger.info(f"   Máxima sequência: {self.max_consecutive_wins} wins")

        return win_rate

    def get_statistics(self):
        """Retorna estatísticas atuais"""
        win_rate = (self.wins / self.total_trades * 100) if self.total_trades > 0 else 0
        return {
            'total': self.total_trades,
            'wins': self.wins,
            'losses': self.losses,
            'win_rate': round(win_rate, 1),
            'consecutive_wins': self.consecutive_wins,
            'max_consecutive_wins': self.max_consecutive_wins,
            'meta_70': win_rate >= 70
        }

    def get_weights(self):
        """Retorna os pesos atuais dos indicadores"""
        return self.weights