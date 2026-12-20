"""Keep one embedded Chroma client alive across concurrent API requests."""
from pathlib import Path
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
