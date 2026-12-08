"""In-memory photo library and a single GPU worker that runs jobs in order."""

import logging
import queue
import threading
import time
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from enum import StrEnum

from photo_studio.imaging import Image

logger = logging.getLogger(__name__)


class JobState(StrEnum):
    QUEUED = "queued"
    RUNNING = "running"
    DONE = "done"
    FAILED = "failed"


@dataclass(frozen=True)
class Job:
    id: str
    photo_id: str
    kind: str
    state: JobState
    created: float
    started: float | None
    finished: float | None
    error: str | None


@dataclass
class Photo:
    """Edit history: versions[0] is the upload, each operation appends a new version."""

    id: str
    name: str
    versions: list[Image] = field(default_factory=list)


Operation = Callable[[Image], Image]


class Studio:
    """Thread-safe store of photos and jobs plus the worker thread that executes operations."""

    def __init__(self) -> None:
        self._photos: dict[str, Photo] = {}
        self._jobs: dict[str, Job] = {}
        self._lock = threading.Lock()
        self._queue: queue.Queue[tuple[str, Operation]] = queue.Queue()
        self._worker = threading.Thread(target=self._run, name="gpu-worker", daemon=True)
        self._worker.start()

    def add_photo(self, name: str, image: Image) -> Photo:
        photo = Photo(id=uuid.uuid4().hex[:12], name=name, versions=[image])
        with self._lock:
            self._photos[photo.id] = photo
        return photo

    def photo(self, photo_id: str) -> Photo:
        with self._lock:
            found = self._photos.get(photo_id)
        if found is None:
            raise KeyError(f"Unknown photo id: {photo_id}")
        return found

    def remove_photo(self, photo_id: str) -> None:
        with self._lock:
            if self._photos.pop(photo_id, None) is None:
                raise KeyError(f"Unknown photo id: {photo_id}")

    def undo(self, photo_id: str) -> int:
        photo = self.photo(photo_id)
        with self._lock:
            if len(photo.versions) > 1:
                _ = photo.versions.pop()
            return len(photo.versions) - 1

    def job(self, job_id: str) -> Job:
        with self._lock:
            found = self._jobs.get(job_id)
        if found is None:
            raise KeyError(f"Unknown job id: {job_id}")
        return found

    def submit(self, photo_id: str, kind: str, operation: Operation) -> Job:
        _ = self.photo(photo_id)
        job = Job(
            id=uuid.uuid4().hex[:12],
            photo_id=photo_id,
            kind=kind,
            state=JobState.QUEUED,
            created=time.time(),
            started=None,
            finished=None,
            error=None,
        )
        with self._lock:
            self._jobs[job.id] = job
        self._queue.put((job.id, operation))
        return job

    def _update(self, job_id: str, **changes: object) -> Job:
        with self._lock:
            updated = replace(self._jobs[job_id], **changes)  # pyright: ignore[reportArgumentType] -- fields validated by dataclass
            self._jobs[job_id] = updated
            return updated

    def _run(self) -> None:
        while True:
            job_id, operation = self._queue.get()
            job = self._update(job_id, state=JobState.RUNNING, started=time.time())
            try:
                photo = self.photo(job.photo_id)
                result = operation(photo.versions[-1])
                with self._lock:
                    photo.versions.append(result)
                done = self._update(job_id, state=JobState.DONE, finished=time.time())
                logger.info(
                    "job done",
                    extra={
                        "job": job_id,
                        "kind": job.kind,
                        "seconds": round((done.finished or 0) - (done.started or 0), 2),
                    },
                )
            except Exception as error:  # the worker must survive; the error is reported on the job
                logger.exception("job failed", extra={"job": job_id, "kind": job.kind})
                _ = self._update(
                    job_id, state=JobState.FAILED, finished=time.time(), error=f"{type(error).__name__}: {error}"
                )
