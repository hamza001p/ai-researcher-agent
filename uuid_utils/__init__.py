import threading
import time
import uuid

__version__ = "project-python-compat"

_lock = threading.Lock()
_last_ms = -1
_last_random = 0
_RANDOM_MASK = (1 << 74) - 1


def uuid7(timestamp=None, nanos=None):
    """Generate a monotonic RFC 9562 UUIDv7."""

    global _last_ms, _last_random

    if timestamp is None:
        if nanos is not None:
            raise ValueError("nanos requires timestamp")
        timestamp_ms = time.time_ns() // 1_000_000
    else:
        timestamp_ms = (
            int(timestamp * 1000)
            + (int(nanos or 0) // 1_000_000)
        )

    if not 0 <= timestamp_ms < (1 << 48):
        raise ValueError("UUIDv7 timestamp is out of range")

    with _lock:
        if timestamp_ms > _last_ms:
            _last_ms = timestamp_ms
            _last_random = uuid.uuid4().int & _RANDOM_MASK
        else:
            timestamp_ms = _last_ms
            _last_random = (_last_random + 1) & _RANDOM_MASK

            if _last_random == 0:
                _last_ms += 1
                timestamp_ms = _last_ms

        rand_a = _last_random >> 62
        rand_b = _last_random & ((1 << 62) - 1)

        value = (
            (timestamp_ms << 80)
            | (0x7 << 76)
            | (rand_a << 64)
            | (0b10 << 62)
            | rand_b
        )

    return uuid.UUID(int=value)


__all__ = ["uuid7"]
