import sqlite3
from pathlib import Path
from contextlib import contextmanager

DB_PATH = Path(__file__).resolve().parent.parent / "studio.db"

@contextmanager
def connect():
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()

def init_db():
    with connect() as c:
        c.execute("""CREATE TABLE IF NOT EXISTS workers (
            worker_id TEXT PRIMARY KEY, name TEXT NOT NULL,
            capabilities TEXT NOT NULL DEFAULT '[]',
            last_seen REAL NOT NULL, status TEXT NOT NULL DEFAULT 'online')""")
        c.execute("""CREATE TABLE IF NOT EXISTS tasks (
            task_id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT NOT NULL,
            payload TEXT NOT NULL, status TEXT NOT NULL DEFAULT 'queued',
            worker_id TEXT, result TEXT, error TEXT,
            created_at REAL NOT NULL, updated_at REAL NOT NULL)""")
