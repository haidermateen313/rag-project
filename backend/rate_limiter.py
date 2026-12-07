"""SQLite-backed sliding-window rate limiter (5 agent queries per 10 minutes)."""

import time
from dataclasses import dataclass

from backend.config import settings
from backend.database import get_conn


@dataclass
class RateLimitStatus:
    """Current quota status for the global agent rate limit."""

    allowed: bool
    limit: int
    used: int
    remaining: int
    reset_in_seconds: int


def get_quota_status() -> RateLimitStatus:
    """Read current rate-limit status without mutating logs or consuming a query."""
    now = time.time()
    limit = settings.rate_limit_max_requests
    window = settings.rate_limit_window_seconds
    window_start = now - window

    with get_conn() as conn:
        cur = conn.execute(
            "SELECT created_at FROM rate_limit_logs WHERE created_at >= ? ORDER BY created_at ASC",
            (window_start,),
        )
        timestamps = [float(row["created_at"]) for row in cur.fetchall()]

    used = len(timestamps)
    remaining = max(0, limit - used)
    reset_in = 0
    if used >= limit and timestamps:
        oldest = timestamps[0]
        reset_in = max(1, int((oldest + window) - now) + 1)

    return RateLimitStatus(
        allowed=used < limit,
        limit=limit,
        used=used,
        remaining=remaining,
        reset_in_seconds=reset_in,
    )


def consume_quota(client_id: str, mode: str) -> RateLimitStatus:
    """Atomically check if a query is allowed; if so, record it and return updated status."""
    limit = settings.rate_limit_max_requests
    window = settings.rate_limit_window_seconds

    with get_conn(immediate=True) as conn:
        now = time.time()
        window_start = now - window
        conn.execute("DELETE FROM rate_limit_logs WHERE created_at < ?", (window_start,))
        cur = conn.execute(
            "SELECT created_at FROM rate_limit_logs WHERE created_at >= ? ORDER BY created_at ASC",
            (window_start,),
        )
        timestamps = [float(row["created_at"]) for row in cur.fetchall()]
        used = len(timestamps)

        if used >= limit:
            oldest = timestamps[0]
            reset_in = max(1, int((oldest + window) - now) + 1)
            return RateLimitStatus(
                allowed=False,
                limit=limit,
                used=used,
                remaining=0,
                reset_in_seconds=reset_in,
            )

        conn.execute(
            "INSERT INTO rate_limit_logs (client_id, mode, created_at) VALUES (?, ?, ?)",
            (client_id, mode, now),
        )
        new_used = used + 1
        remaining = max(0, limit - new_used)
        reset_in = 0
        if new_used >= limit:
            oldest_after = timestamps[0] if timestamps else now
            reset_in = max(1, int((oldest_after + window) - now) + 1)

        return RateLimitStatus(
            allowed=True,
            limit=limit,
            used=new_used,
            remaining=remaining,
            reset_in_seconds=reset_in,
        )
