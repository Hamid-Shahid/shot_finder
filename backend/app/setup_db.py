"""Creates the tables. Safe to run again. Usage: python -m app.setup_db"""

import asyncio

import psycopg

from .config import get_settings
from .db import SCHEMA
from .jobs import queue


async def _setup_queue() -> None:
    async with queue.open_async():
        await queue.schema_manager.apply_schema_async()


def main() -> None:
    with psycopg.connect(get_settings().database_url) as conn:
        conn.execute(SCHEMA.read_text())
        conn.execute("INSERT INTO users (name) VALUES ('local') ON CONFLICT DO NOTHING")
        has_queue = conn.execute("SELECT to_regclass('procrastinate_jobs')").fetchone()[0]
    if not has_queue:
        asyncio.run(_setup_queue())
    print("Database is ready")


if __name__ == "__main__":
    main()
