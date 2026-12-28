"""Takes jobs from the list and does them, one at a time. Usage: python -m app.worker"""

import asyncio
import logging
import shutil

from .config import get_settings
from .jobs import queue


async def _run() -> None:
    async with queue.open_async():
        await queue.run_worker_async(concurrency=1, install_signal_handlers=True)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s"
    )
    # A worker that was killed could not delete its temporary audio.
    shutil.rmtree(get_settings().temp_dir, ignore_errors=True)
    asyncio.run(_run())
