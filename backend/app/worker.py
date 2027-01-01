"""Takes jobs from the list and does them, one at a time. Usage: python -m app.worker"""

import asyncio
import logging
import shutil

import psycopg

from . import indexer
from .config import get_settings
from .jobs import queue

log = logging.getLogger(__name__)


async def _run() -> None:
    async with queue.open_async():
        await queue.run_worker_async(concurrency=1, install_signal_handlers=True)


def _clean_up(conn) -> None:
    """Deletes what a killed worker left behind, but not while another worker is using it. Each
    worker shares this lock for as long as it runs, so only the first one gets it alone."""
    alone = conn.execute("SELECT pg_try_advisory_lock(hashtext('worker'))").fetchone()[0]
    if alone:
        shutil.rmtree(get_settings().temp_dir, ignore_errors=True)
        indexer.remove_leftovers()
    else:
        log.warning("Another worker is running too")
    conn.execute("SELECT pg_advisory_lock_shared(hashtext('worker'))")
    if alone:
        conn.execute("SELECT pg_advisory_unlock(hashtext('worker'))")


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    with psycopg.connect(get_settings().database_url, autocommit=True) as conn:
        _clean_up(conn)
        asyncio.run(_run())
