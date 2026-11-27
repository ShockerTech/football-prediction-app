import asyncio
import time


class RateLimiter:
    """Spaces calls evenly so we never exceed N per minute."""

    def __init__(self, per_minute: int) -> None:
        self._interval = 60.0 / per_minute + 0.2
        self._lock = asyncio.Lock()
        self._next = 0.0

    async def wait(self) -> None:
        async with self._lock:
            delay = self._next - time.monotonic()
            if delay > 0:
                await asyncio.sleep(delay)
            self._next = time.monotonic() + self._interval
