# database.py
import sqlite3
import json
import pickle
import os
from datetime import datetime
import logging

logger = logging.getLogger(__name__)

class TradeDatabase:
    def __init__(self, db_path='trades.db'):
        self.db_path = db_path
        self._create_tables()

    def _create_tables(self):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        # Tabela de trades
        c.execute('''
            CREATE TABLE IF NOT EXISTS trades (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                symbol TEXT,
                direction TEXT,
                entry_price REAL,
                exit_price REAL,
                result TEXT,
                confidence REAL,
                timeframe TEXT,
                market TEXT,
                entry_second INTEGER,
                size REAL,
                profit_loss REAL
            )
        ''')
        # Tabela para estado da IA (pesos, etc.)
        c.execute('''
            CREATE TABLE IF NOT EXISTS ai_state (
                key TEXT PRIMARY KEY,
                value BLOB,
                updated_at TEXT
            )
        ''')
        # Tabela para memórias
        c.execute('''
            CREATE TABLE IF NOT EXISTS memories (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                timestamp TEXT,
                type TEXT,
                content TEXT,
                importance REAL,
                symbol TEXT
            )
        ''')
        conn.commit()
        conn.close()
        logger.info("Banco de dados SQLite inicializado com tabela de memórias.")

    def insert_trade(self, trade_data):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''
            INSERT INTO trades 
            (timestamp, symbol, direction, entry_price, exit_price, result, confidence, timeframe, market, entry_second, size, profit_loss)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ''', (
            trade_data.get('timestamp', datetime.now().isoformat()),
            trade_data.get('symbol'),
            trade_data.get('direction'),
            trade_data.get('entry_price'),
            trade_data.get('exit_price'),
            trade_data.get('result'),
            trade_data.get('confidence'),
            trade_data.get('timeframe'),
            trade_data.get('market', 'opcoes'),
            trade_data.get('entry_second', 0),
            trade_data.get('size', 0),
            trade_data.get('profit_loss', 0)
        ))
        conn.commit()
        conn.close()

    def get_recent_trades(self, limit=100):
        """Retorna os últimos trades."""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''
            SELECT timestamp, symbol, direction, entry_price, exit_price, result, confidence, timeframe, profit_loss
            FROM trades
            ORDER BY id DESC
            LIMIT ?
        ''', (limit,))
        rows = c.fetchall()
        conn.close()
        return rows

    def save_memory(self, memory_data):
        """Salva uma memória."""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        content_json = json.dumps(memory_data.get('content', {}))
        symbol = memory_data.get('content', {}).get('symbol', '')
        c.execute('''
            INSERT INTO memories (timestamp, type, content, importance, symbol)
            VALUES (?, ?, ?, ?, ?)
        ''', (
            memory_data.get('timestamp', datetime.now().isoformat()),
            memory_data.get('type', 'general'),
            content_json,
            memory_data.get('importance', 0.5),
            symbol
        ))
        conn.commit()
        conn.close()

    def get_memories_by_symbol(self, symbol, limit=20):
        """Recupera memórias de um símbolo específico."""
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('''
            SELECT timestamp, type, content, importance
            FROM memories
            WHERE symbol = ?
            ORDER BY id DESC
            LIMIT ?
        ''', (symbol, limit))
        rows = c.fetchall()
        conn.close()
        memories = []
        for row in rows:
            memories.append({
                'timestamp': row[0],
                'type': row[1],
                'content': json.loads(row[2]),
                'importance': row[3]
            })
        return memories

    def save_ai_state(self, key, value):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        blob = pickle.dumps(value)
        c.execute('''
            INSERT OR REPLACE INTO ai_state (key, value, updated_at)
            VALUES (?, ?, ?)
        ''', (key, blob, datetime.now().isoformat()))
        conn.commit()
        conn.close()

    def load_ai_state(self, key):
        conn = sqlite3.connect(self.db_path)
        c = conn.cursor()
        c.execute('SELECT value FROM ai_state WHERE key = ?', (key,))
        row = c.fetchone()
        conn.close()
        if row:
            return pickle.loads(row[0])
        return None