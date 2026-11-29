"""The build's heartbeat: done/total and an ETA at least every interval (Contract B, `build`)."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable


class _Progress:
    def __init__(
        self, total: int, emit: Callable[[str], None], interval_seconds: float = 30.0
    ) -> None:
        self.total = total
        self.emit = emit
        self.interval_seconds = interval_seconds
        self.started = time.monotonic()
        self.last = self.started
        self.done = 0
        self._lock = threading.Lock()
        self._closed = threading.Event()
        self.emit(f"progress done=0/{total} rate=0.00 papers/s ETA=unknown")
        self._thread = threading.Thread(target=self._heartbeat_loop, daemon=True)
        self._thread.start()

    def tick(self, *, force: bool = False) -> None:
        with self._lock:
            self.done += 1
            now = time.monotonic()
            if not (
                force or self.done == 100 or now - self.last >= self.interval_seconds
            ):
                return
            self._emit_at(now)

    def heartbeat(self) -> None:
        with self._lock:
            now = time.monotonic()
            if now - self.last < self.interval_seconds:
                return
            self._emit_at(now)

    def _emit_at(self, now: float) -> None:
        elapsed = max(now - self.started, 1e-9)
        rate = self.done / elapsed
        eta = (self.total - self.done) / rate if rate else float("inf")
        eta_text = f"{eta:.1f}s" if eta != float("inf") else "unknown"
        self.emit(
            f"progress done={self.done}/{self.total} rate={rate:.2f} papers/s ETA={eta_text}"
        )
        self.last = now

    def _heartbeat_loop(self) -> None:
        while not self._closed.wait(min(self.interval_seconds, 1.0)):
            self.heartbeat()

    def close(self) -> None:
        self._closed.set()
        self._thread.join(timeout=2.0)
