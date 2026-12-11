"""Bound concurrent model jobs and propagate the submitting workspace identity."""
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from threading import BoundedSemaphore

from fastapi import HTTPException

from config import get_settings


class JobQueue:
    def __init__(self, workers, pending):
        self._executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="mlforge-job")
        self._slots = BoundedSemaphore(workers + pending)

    def submit(self, operation, *args, **kwargs):
        if not self._slots.acquire(blocking=False):
            raise HTTPException(429, "The model job queue is full. Try again later.")
        context = copy_context()
        try:
            future = self._executor.submit(context.run, operation, *args, **kwargs)
        except BaseException:
            self._slots.release()
            raise
        future.add_done_callback(lambda _: self._slots.release())
        return future


settings = get_settings()
job_queue = JobQueue(settings.max_job_workers, settings.max_pending_jobs)
