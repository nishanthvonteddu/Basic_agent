"""Cross-process Gemini API rate-limit throttle.

Both agent.py and server.py call into here so the *combined* call rate stays under
the free-tier limit, regardless of which process is making the call. State is
stored in a small file on disk, guarded with fcntl.flock for atomic check-and-set.
"""
from __future__ import annotations

import asyncio
import fcntl
import time
from pathlib import Path

# 5 RPM (free-tier gemini-2.5-flash) means one call per 12s. Use 15s for a buffer.
DELAY = 15.0

_FILE = Path(__file__).parent / ".gemini_throttle"


def _try_claim(delay: float) -> float:
    """Atomically check & stamp. Returns 0.0 if we claimed the slot,
    else seconds to wait before retrying."""
    with open(_FILE, "a+") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        f.seek(0)
        try:
            last = float(f.read().strip())
        except ValueError:
            last = 0.0
        now = time.time()
        elapsed = now - last
        if elapsed >= delay:
            f.seek(0)
            f.truncate()
            f.write(str(now))
            return 0.0
        return delay - elapsed


def throttle_sync() -> None:
    while True:
        wait = _try_claim(DELAY)
        if wait == 0.0:
            return
        time.sleep(wait)


async def throttle_async() -> None:
    announced = False
    while True:
        wait = _try_claim(DELAY)
        if wait == 0.0:
            return
        if not announced:
            print(f"  (waiting {wait:.1f}s for shared Gemini rate limit)")
            announced = True
        await asyncio.sleep(wait)
