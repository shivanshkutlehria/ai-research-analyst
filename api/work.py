"""Offload blocking providers without accumulating an unbounded work queue."""
import asyncio
from concurrent.futures import ThreadPoolExecutor
from threading import BoundedSemaphore

from fastapi import HTTPException


class Workers:
    def __init__(self, size, seconds):
        self.pool = ThreadPoolExecutor(max_workers=size)
        self.capacity = BoundedSemaphore(size)
        self.seconds = seconds

    async def run(self, fn, *args):
        if not self.capacity.acquire(blocking=False):
            raise HTTPException(503, "Service busy. Retry shortly.", headers={"Retry-After": "5"})
        try:
            job = self.pool.submit(fn, *args)
        except Exception:
            self.capacity.release()
            raise
        # Timing out the waiter cannot stop a running native call.
        job.add_done_callback(lambda _: self.capacity.release())
        try:
            return await asyncio.wait_for(asyncio.wrap_future(job), self.seconds)
        except TimeoutError as exc:
            raise HTTPException(504, "Processing timed out. Please retry.") from exc


ingestion = Workers(1, 105)  # PyMuPDF must not parse concurrently in threads.
questions = Workers(3, 50)
