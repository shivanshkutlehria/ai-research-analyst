"""Single-process rolling quotas. Never trust a client-supplied forwarding header."""
from collections import deque
from time import monotonic

from starlette.responses import JSONResponse

from core.config import MAX_BYTES

# Per peer and across the entire instance, per minute.
LIMITS = {"/ingest": (6, 20), "/ask": (30, 120), "/papers": (60, 300)}
events = {path: deque() for path in LIMITS}


def admit(path, peer):
    queue = events[path]
    now = monotonic()
    while queue and queue[0][0] <= now - 60:
        queue.popleft()
    per_peer, total = LIMITS[path]
    if len(queue) >= total or sum(host == peer for _, host in queue) >= per_peer:
        return False
    queue.append((now, peer))
    return True


async def guard(request, call_next):
    path = request.url.path
    if path == "/compare":
        path = "/ask"  # Share the same inference budget.
    if request.method == "DELETE" and path.startswith("/papers/"):
        path = "/papers"
    if path in LIMITS and request.method != "OPTIONS":
        if not request.headers.get("Authorization"):
            return JSONResponse({"detail": "Sign in to continue."}, 401)
        peer = request.client.host if request.client else "unknown"
        if not admit(path, peer):
            return JSONResponse({"detail": "Too many requests. Retry in one minute."},
                                429, headers={"Retry-After": "60"})
        # Reject oversized bodies before multipart parsing and temporary spooling.
        if request.method == "POST":
            length = request.headers.get("content-length", "")
            if not length.isdecimal() or len(length) > 12:
                return JSONResponse({"detail": "Content-Length required."}, 411)
            maximum = MAX_BYTES + 65536 if path == "/ingest" else 65536
            if int(length) > maximum:
                return JSONResponse({"detail": "Request too large."}, 413)
    return await call_next(request)
