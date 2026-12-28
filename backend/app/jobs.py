"""The background job list. This is the only file that knows about Procrastinate.

The rest of the app calls add_scan() and add_index(). To move to Celery later,
change this file.
"""

import logging
from functools import lru_cache

from procrastinate import App, PsycopgConnector, RetryStrategy, SyncPsycopgConnector
from procrastinate.exceptions import AlreadyEnqueued

from .config import get_settings

log = logging.getLogger(__name__)

queue = App(connector=PsycopgConnector(conninfo=get_settings().database_url))


@queue.task(name="scan_source")
def _scan_source(source_id: int) -> None:
    from . import indexer

    for video_id in indexer.scan_source(source_id):
        add_index(video_id)


@queue.task(
    name="index_video",
    pass_context=True,
    retry=RetryStrategy(max_attempts=3, exponential_wait=10),
)
def _index_video(context, video_id: int) -> None:
    from . import indexer

    last_try = context.job.attempts >= 2
    indexer.index_video(video_id, last_try=last_try)


@queue.periodic(cron="*/2 * * * *")
@queue.task(name="retry_stalled", queueing_lock="retry_stalled", pass_context=True)
async def _retry_stalled(context, timestamp: int) -> None:
    """If the worker was killed in the middle of a video, put that video back on the list."""
    for job in await queue.job_manager.get_stalled_jobs():
        log.warning("Restarting interrupted job %s", job.id)
        await queue.job_manager.retry_job(job)


@lru_cache(maxsize=1)
def _sender() -> App:
    """Adds jobs from normal (non-async) code, in the API and in the worker."""
    app = App(connector=SyncPsycopgConnector(conninfo=get_settings().database_url))
    app.open()
    return app


def _add(task_name: str, lock: str, **kwargs) -> None:
    try:
        # The lock stops the same work from being on the list twice.
        _sender().configure_task(task_name, queueing_lock=lock).defer(**kwargs)
    except AlreadyEnqueued:
        log.info("%s is already on the list", lock)


def add_scan(source_id: int) -> None:
    _add("scan_source", f"scan-{source_id}", source_id=source_id)


def add_index(video_id: int) -> None:
    _add("index_video", f"index-{video_id}", video_id=video_id)


def close() -> None:
    if _sender.cache_info().currsize:
        _sender().close()
        _sender.cache_clear()
