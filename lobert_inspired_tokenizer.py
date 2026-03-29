# lobert_inspired_tokenizer.py
import numpy as np

class LOBTokenizer:
    """
    Tokenizador inspirado no LOBERT para livro de ordens.
    Cada mensagem (bid/ask) é convertida em um token com embeddings contínuos.
    """
    def __init__(self, price_bins=1000, volume_bins=100):
        self.price_bins = price_bins
        self.volume_bins = volume_bins

    def encode_message(self, price, volume, side, timestamp):
        """
        Codifica uma mensagem do LOB em um token.

        Args:
            price: preço da ordem
            volume: volume da ordem
            side: 0 = bid (compra), 1 = ask (venda)
            timestamp: timestamp em ms (não usado no token, mas pode ser usado para posição)

        Returns:
            token_id: inteiro único representando a mensagem
        """
        price_idx = int(price % self.price_bins)
        volume_idx = int(np.log1p(volume) * 10) % self.volume_bins
        token_id = (side * self.price_bins * self.volume_bins +
                    price_idx * self.volume_bins + volume_idx)
        return token_id

    def encode_sequence(self, messages):
        """
        Codifica uma sequência de mensagens.

        Args:
            messages: lista de dicionários com chaves 'price', 'volume', 'side', 'time'

        Returns:
            lista de token_ids
        """
        return [self.encode_message(m['price'], m['volume'], m['side'], m['time'])
                for m in messages]

    def decode_token(self, token_id):
        total = self.price_bins * self.volume_bins
        side = token_id // total
        rest = token_id % total
        price_idx = rest // self.volume_bins
        volume_idx = rest % self.volume_bins
        return {'side': side, 'price_idx': price_idx, 'volume_idx': volume_idx}

    def get_vocab_size(self):
        return 2 * self.price_bins * self.volume_bins