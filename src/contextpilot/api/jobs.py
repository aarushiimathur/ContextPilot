import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from dataclasses import dataclass, field
from threading import Event, RLock
from uuid import uuid4

from contextpilot.api.errors import ApiError
from contextpilot.api.public import owner
from contextpilot.api.schemas import JobResponse


log = logging.getLogger(__name__)
TERMINAL = {"succeeded", "failed", "cancelled"}


class Cancelled(Exception):
    pass


@dataclass
class Job:
    state: JobResponse
    owner: bytes | None = None
    cancel: Event = field(default_factory=Event)
    finished: float = 0
    created: float = field(default_factory=time.monotonic)


class Jobs:
    def __init__(self, settings):
        self.settings = settings
        self.pool = ThreadPoolExecutor(max_workers=settings.job_workers, thread_name_prefix="comparison")
        self.items = {}
        self.lock = RLock()

    def submit(self, fn):
        with self.lock:
            self.cleanup()
            if len(self.items) >= self.settings.max_jobs:
                oldest = next((key for key, job in self.items.items() if job.state.state in TERMINAL), None)
                if oldest is None:
                    raise ApiError(429, "queue_full", "The comparison queue is full. Try again shortly.")
                self.items.pop(oldest)
            identifier = uuid4()
            job = Job(JobResponse(id=identifier, state="queued", progress="Waiting for a worker"), owner.get())
            self.items[identifier] = job
            self.pool.submit(copy_context().run, self._run, job, fn)
            return job.state.model_copy()

    def _run(self, job, fn):
        def progress(stage):
            with self.lock:
                if job.cancel.is_set():
                    raise Cancelled
                if self.settings.public_mode and time.monotonic() - job.created >= self.settings.request_timeout:
                    raise ApiError(504, "job_timeout", "The comparison exceeded the demo time limit.")
                job.state.state = "running"
                job.state.progress = stage

        try:
            progress("Preparing context")
            result = fn(progress)
            with self.lock:
                if job.cancel.is_set():
                    raise Cancelled
                if self.settings.public_mode and time.monotonic() - job.created >= self.settings.request_timeout:
                    raise ApiError(504, "job_timeout", "The comparison exceeded the demo time limit.")
                job.state.state = "succeeded"
                job.state.result = result
                job.state.progress = "Comparison complete"
        except Cancelled:
            self._finish(job, "cancelled", "Comparison cancelled")
        except ApiError as error:
            self._finish(job, "failed", "Comparison failed", error.as_dict())
        except Exception as error:
            log.error("comparison_failed job_id=%s error_type=%s", job.state.id, type(error).__name__)
            self._finish(job, "failed", "Comparison failed",
                         {"code": "internal_error", "message": "The comparison could not be completed."})
        finally:
            with self.lock:
                job.finished = time.monotonic()

    def _finish(self, job, state, progress, error=None):
        with self.lock:
            job.state.state = state
            job.state.progress = progress
            job.state.error = error

    def get(self, identifier):
        with self.lock:
            self.cleanup()
            if identifier not in self.items or self.items[identifier].owner != owner.get():
                raise ApiError(404, "job_not_found", "The comparison job is missing or expired.")
            return self.items[identifier].state.model_copy()

    def cancel(self, identifier):
        with self.lock:
            self.get(identifier)
            job = self.items[identifier]
            if job.state.state not in TERMINAL:
                job.cancel.set()
                job.state.progress = "Cancellation requested"
            return job.state.model_copy()

    def cleanup(self):
        with self.lock:
            now = time.monotonic()
            for identifier, job in list(self.items.items()):
                if job.finished and now - job.finished >= self.settings.job_ttl:
                    self.items.pop(identifier)

    def close(self):
        with self.lock:
            for job in self.items.values():
                job.cancel.set()
        self.pool.shutdown(wait=True, cancel_futures=True)
