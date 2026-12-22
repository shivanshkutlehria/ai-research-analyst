"""Share Groq backoff across comparisons in the current server process."""
import math
import time
from email.utils import parsedate_to_datetime
from threading import Lock

from groq import RateLimitError

_lock = Lock()
_until = 0.0


class ComparisonLimited(Exception):
    def __init__(self, seconds):
        self.seconds = seconds
        super().__init__("Comparison rate limited")


def retry_seconds(value):
    try:
        delay = float(value)
    except (TypeError, ValueError):
        try:
            delay = parsedate_to_datetime(value).timestamp() - time.time()
        except (TypeError, ValueError, OverflowError, AttributeError):
            return 60
    return max(1, math.ceil(delay)) if math.isfinite(delay) else 60


def check_cooldown():
    with _lock:
        remaining = math.ceil(_until - time.monotonic())
    if remaining > 0:
        raise ComparisonLimited(remaining)


def invoke_once(model, messages):
    global _until
    check_cooldown()
    try:
        return model.invoke(messages)
    except RateLimitError as exc:
        delay = retry_seconds(exc.response.headers.get("retry-after"))
        with _lock:
            now = time.monotonic()
            _until = max(_until, now + delay)
            remaining = math.ceil(_until - now)
        raise ComparisonLimited(remaining) from None
