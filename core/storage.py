"""Keep one embedded Chroma client alive across concurrent API requests."""
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock

import chromadb

from core import config
_lock = Lock()
_clients = {}


def get_client():
    path = str(Path(config.DB_DIR).resolve())
    with _lock:
        if path not in _clients:
            _clients[path] = chromadb.PersistentClient(path=path)
        return _clients[path]


_cache = None


def prepare_storage():
    """Create the API cache once per process, never during module import."""
    global _cache
    if config.ARCHIVE_DIR is not None and _cache is None:
        config.DATA_DIR.mkdir(exist_ok=True, parents=True)
        _cache = TemporaryDirectory(dir=config.DATA_DIR)
        config.DB_DIR = Path(_cache.name) / "db"
        config.PAPERS_DIR = Path(_cache.name) / "papers"
    for directory in (config.DB_DIR, config.PAPERS_DIR):
        directory.mkdir(parents=True, exist_ok=True)
