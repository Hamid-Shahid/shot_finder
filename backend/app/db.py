"""Database access."""

from contextlib import contextmanager
from functools import lru_cache
from pathlib import Path

from pgvector.psycopg import register_vector
from psycopg.rows import dict_row
from psycopg_pool import ConnectionPool

from .config import get_settings

SCHEMA = Path(__file__).with_name("schema.sql")


@lru_cache(maxsize=1)
def _pool() -> ConnectionPool:
    return ConnectionPool(
        get_settings().database_url,
        min_size=1,
        max_size=8,
        kwargs={"row_factory": dict_row},
        configure=register_vector,
        open=True,
    )


@contextmanager
def connect():
    """One transaction: saved if the block finishes, undone if it fails."""
    with _pool().connection() as conn:
        yield conn


def close() -> None:
    if _pool.cache_info().currsize:
        _pool().close()
        _pool.cache_clear()


def default_user_id(conn) -> int:
    """There is no login yet, so everything belongs to one local user."""
    return conn.execute("SELECT id FROM users WHERE name = 'local'").fetchone()["id"]
