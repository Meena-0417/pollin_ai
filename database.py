import sqlite3
import os

DB_PATH = os.path.join(os.path.dirname(__file__), 'scans.db')

def init_db():
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        CREATE TABLE IF NOT EXISTS scan_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT NOT NULL,
            predicted_class TEXT NOT NULL,
            confidence REAL NOT NULL,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    try:
        cursor.execute("ALTER TABLE scan_history ADD COLUMN crop_type TEXT;")
    except sqlite3.OperationalError:
        pass
    try:
        cursor.execute("ALTER TABLE scan_history ADD COLUMN is_pollinated BOOLEAN;")
    except sqlite3.OperationalError:
        pass
    conn.commit()
    conn.close()

def save_scan(filename, predicted_class, confidence, crop_type, is_pollinated):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        INSERT INTO scan_history (filename, predicted_class, confidence, crop_type, is_pollinated)
        VALUES (?, ?, ?, ?, ?)
    ''', (filename, predicted_class, confidence, crop_type, is_pollinated))
    conn.commit()
    scan_id = cursor.lastrowid
    conn.close()
    return scan_id

def get_history(limit=10):
    conn = sqlite3.connect(DB_PATH)
    cursor = conn.cursor()
    cursor.execute('''
        SELECT id, filename, predicted_class, confidence, timestamp, crop_type, is_pollinated
        FROM scan_history
        ORDER BY timestamp DESC
        LIMIT ?
    ''', (limit,))
    rows = cursor.fetchall()
    conn.close()
    
    history = []
    for row in rows:
        history.append({
            'id': row[0],
            'filename': row[1],
            'predicted_class': row[2],
            'confidence': row[3],
            'timestamp': row[4],
            'crop_type': row[5],
            'is_pollinated': bool(row[6]) if row[6] is not None else False
        })
    return history
