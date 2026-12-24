from rate_limit import RateLimiter


def test_refuses_when_limit_is_reached():
    limiter = RateLimiter(limit=2, window_seconds=60)
    assert limiter.allow("ali", 0)
    assert limiter.allow("ali", 10)
    assert not limiter.allow("ali", 20)


def test_visitors_are_independent():
    limiter = RateLimiter(limit=1, window_seconds=60)
    assert limiter.allow("ali", 0)
    assert not limiter.allow("ali", 10)
    assert limiter.allow("sara", 10)


def test_uses_window_seconds():
    limiter = RateLimiter(limit=1, window_seconds=10)
    assert limiter.allow("ali", 0)
    assert limiter.allow("ali", 15)
