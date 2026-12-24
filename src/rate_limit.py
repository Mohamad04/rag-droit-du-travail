from collections import defaultdict, deque


class RateLimiter:
    """Allow at most `limit` requests per visitor in a sliding time window."""

    def __init__(self, limit: int, window_seconds: float):
        self.limit = limit
        self.window_seconds = window_seconds
        self.requests: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, visitor: str, now: float) -> bool:
        times = self.requests[visitor]
        if times and now > times[0] + self.window_seconds:
            times.popleft()
        if self.limit == len(times):
            return False
        times.append(now)
        return True
