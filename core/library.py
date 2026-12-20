"""Only completed, explicitly registered uploads are visible to API clients."""
import sqlite3
from core import config
from contextlib import closing, contextmanager
from hashlib import sha256


def owner_id(key):
    return sha256(key.bytes).hexdigest()


@contextmanager
def catalog():
    with closing(sqlite3.connect(config.DB_DIR / "library.sqlite3", timeout=3)) as db, db:
        db.execute("""CREATE TABLE IF NOT EXISTS papers (
            owner TEXT NOT NULL, id TEXT NOT NULL, name TEXT NOT NULL,
            PRIMARY KEY(owner, id)
        )""")
        yield db


def register(owner, paper_id, name):
    with catalog() as db:
        db.execute("INSERT OR IGNORE INTO papers VALUES (?, ?, ?)", (owner, paper_id, name))


def names_for(owner):
    with catalog() as db:
        return dict(db.execute("SELECT id, name FROM papers WHERE owner=?", (owner,)))


def owns(owner, paper_id):
    with catalog() as db:
        return db.execute("SELECT 1 FROM papers WHERE owner=? AND id=?",
                          (owner, paper_id)).fetchone() is not None
