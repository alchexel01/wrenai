"""
Daily web-search limits per user, enforced on the server.

Change them in Render > Environment (the service restarts by itself):
    FREE_SEARCH_PER_DAY      default 10
    PREMIUM_SEARCH_PER_DAY   default 50   (abuse cap)
0 turns web search off for that plan.

Counts are kept in Postgres when DATABASE_URL is set, so they survive
restarts. Without it they are kept in memory and reset on every deploy.
The day rolls over at midnight Nigeria time (UTC+1).
"""
import os
import logging
import datetime as dt

log = logging.getLogger("wren-backend")


def _env_int(name, default):
    try:
        return max(0, int(os.environ.get(name, "").strip() or default))
    except ValueError:
        log.warning(f"[search_limits] {name} is not a number, using {default}")
        return default


FREE_PER_DAY = _env_int("FREE_SEARCH_PER_DAY", 10)
PREMIUM_PER_DAY = _env_int("PREMIUM_SEARCH_PER_DAY", 50)

_pool = None
_mem = {}


def _today():
    return dt.datetime.now(dt.timezone(dt.timedelta(hours=1))).date()


async def init_db():
    global _pool
    url = os.environ.get("DATABASE_URL", "").strip()
    if url:
        try:
            import asyncpg
            _pool = await asyncpg.create_pool(url, min_size=0, max_size=2)
            await _pool.execute(
                "CREATE TABLE IF NOT EXISTS search_usage ("
                "user_key TEXT NOT NULL, day DATE NOT NULL, n INTEGER NOT NULL, "
                "PRIMARY KEY (user_key, day))")
        except Exception as e:
            log.error(f"[search_limits] database unavailable: {e}")
            _pool = None
    log.info(f"[search_limits] free={FREE_PER_DAY}/day premium={PREMIUM_PER_DAY}/day "
             f"storage={'postgres' if _pool else 'memory'}")


async def close_db():
    if _pool is not None:
        await _pool.close()


async def take(user_key: str, is_premium: bool) -> bool:
    """Uses up one search. False when today's limit is already reached."""
    limit = PREMIUM_PER_DAY if is_premium else FREE_PER_DAY
    if limit <= 0:
        return False
    day = _today()
    if _pool is not None:
        try:
            n = await _pool.fetchval(
                "INSERT INTO search_usage AS s (user_key, day, n) VALUES ($1, $2, 1) "
                "ON CONFLICT (user_key, day) DO UPDATE SET n = s.n + 1 "
                "WHERE s.n < $3 RETURNING n", str(user_key), day, limit)
            return n is not None
        except Exception as e:
            log.error(f"[search_limits] count failed, using memory: {e}")
    for k in [k for k in _mem if k[1] != day]:
        del _mem[k]
    used = _mem.get((user_key, day), 0)
    if used >= limit:
        return False
    _mem[(user_key, day)] = used + 1
    return True
