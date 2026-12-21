"""One immutable bucket object per library membership. Local databases are caches."""
import hashlib
import io
import json
import logging
import re
from zipfile import ZipFile

import numpy as np

from core import config


def check_mount():
    root = config.ARCHIVE_DIR
    if root is not None and (root / "analyst-version").read_bytes() != b"analyst-v1":
        raise RuntimeError("Invalid archive volume")


def location(owner, paper_id):
    if not re.fullmatch(r"[0-9a-f]{64}-[0-9a-f]{64}", f"{owner}-{paper_id}"):
        raise ValueError("Invalid archive identifier")
    return config.ARCHIVE_DIR / f"{owner}-{paper_id}.zip"


def save(owner, paper_id, name):
    if config.ARCHIVE_DIR is None:
        return
    from core.storage import get_client
    from core.library import owns

    check_mount()
    path = location(owner, paper_id)
    if owns(owner, paper_id) and path.exists():
        return
    rows = get_client().get_collection("papers").get(
        where={"paper_id": paper_id}, include=["documents", "embeddings", "metadatas"])
    if not rows["ids"]:
        raise RuntimeError("Missing vectors")
    vectors = io.BytesIO()
    np.save(vectors, np.asarray(rows["embeddings"], dtype=np.float32), allow_pickle=False)
    buf = io.BytesIO()
    with ZipFile(buf, "w") as z:
        z.write(config.PAPERS_DIR / f"{paper_id}.pdf", "paper.pdf")
        z.writestr("vectors.npy", vectors.getvalue())
        z.writestr("index.json", json.dumps({
            "name": name, "ids": rows["ids"], "documents": rows["documents"],
            "metadatas": [dict(m, source=name) for m in rows["metadatas"]],
        }))
    # Sequential write only. Never open a live SQLite database on the bucket.
    path.write_bytes(buf.getvalue())
    if path.read_bytes() != buf.getvalue():
        raise IOError("Archive verification failed")


def discard(owner, paper_id):
    if config.ARCHIVE_DIR is not None:
        check_mount()
        location(owner, paper_id).unlink(missing_ok=True)


def restore():
    if config.ARCHIVE_DIR is None:
        return
    from core.library import catalog
    from core.storage import get_client

    check_mount()
    seen = set()
    count = 0
    with catalog() as db:
        collection = get_client().get_or_create_collection("papers", embedding_function=None)
        for path in config.ARCHIVE_DIR.iterdir():
            if path.suffix != ".zip":
                continue
            owner, pid = path.stem.split("-")
            with ZipFile(io.BytesIO(location(owner, pid).read_bytes())) as z:
                pdf = z.read("paper.pdf")
                index = json.loads(z.read("index.json"))
                vectors = np.load(io.BytesIO(z.read("vectors.npy")), allow_pickle=False)
            ids = index["ids"]
            if (hashlib.sha256(pdf).hexdigest() != pid or not ids
                    or len(ids) != len(vectors) or vectors.ndim != 2
                    or set(ids) != {f"{pid}:{i}" for i in range(len(ids))}
                    or any(m["paper_id"] != pid for m in index["metadatas"])):
                raise ValueError("Invalid paper archive")
            if pid not in seen:
                collection.upsert(ids=ids, embeddings=vectors, documents=index["documents"],
                                  metadatas=index["metadatas"])
                (config.PAPERS_DIR / f"{pid}.pdf").write_bytes(pdf)
                seen.add(pid)
                count += len(ids)
            db.execute("INSERT OR REPLACE INTO papers VALUES (?, ?, ?)", (owner, pid, index["name"]))
    logging.getLogger("uvicorn.error").info("Restored %d papers and %d saved vectors", len(seen), count)
