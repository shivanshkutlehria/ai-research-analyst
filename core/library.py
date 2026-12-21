"""Only completed, explicitly registered uploads are visible to API clients."""
import sqlite3
from core import config
from core import archive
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


def remove(owner, paper_id):
    """Serialized with ingestion. Roll back ownership on cleanup failure for retry."""
    from core.storage import get_client

    with catalog() as db:
        deleted = db.execute("DELETE FROM papers WHERE owner=? AND id=?", (owner, paper_id))
        if not deleted.rowcount:
            return False
        if not db.execute("SELECT 1 FROM papers WHERE id=? LIMIT 1", (paper_id,)).fetchone():
            collection = get_client().get_collection("papers")
            where = {"paper_id": paper_id}
            collection.delete(where=where)
            if collection.get(where=where, include=[], limit=1)["ids"]:
                raise RuntimeError("Vector deletion incomplete")
            (config.PAPERS_DIR / f"{paper_id}.pdf").unlink(missing_ok=True)
        archive.discard(owner, paper_id)
        return True
