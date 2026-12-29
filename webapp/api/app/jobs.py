"""In-memory job queue with one worker thread (enough for a single small instance; see docs for scaling)."""

from __future__ import annotations

import logging
import queue
import shutil
import tempfile
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path

log = logging.getLogger("jobs")


@dataclass
class Job:
    id: str
    dir: Path
    status: str = "queued"  # queued | running | done | error
    stage: str = "waiting in queue"
    progress: float = 0.0
    result: dict | None = None
    error: str | None = None
    created: float = field(default_factory=time.time)
    finished: float | None = None
    probe: object = None

    @property
    def input(self) -> Path:
        return self.dir / "input"

    @property
    def output(self) -> Path:
        return self.dir / "summary.mp4"

    def public(self, position: int | None = None) -> dict:
        d = {"id": self.id, "status": self.status, "stage": self.stage, "progress": round(self.progress, 3),
             "result": self.result, "error": self.error}
        if position is not None:
            d["queue_position"] = position
        return d


class JobStore:
    def __init__(self, process, max_queue: int = 5, ttl_seconds: int = 3600, workdir: str | None = None) -> None:
        self.process = process  # callable(job) -> result dict
        self.jobs: dict[str, Job] = {}
        self.lock = threading.Lock()
        self.queue: queue.Queue[str] = queue.Queue()
        self.max_queue = max_queue
        self.ttl = ttl_seconds
        self.root = Path(workdir or tempfile.mkdtemp(prefix="prlvs-jobs-"))
        self.root.mkdir(parents=True, exist_ok=True)
        threading.Thread(target=self._worker, daemon=True, name="worker").start()
        threading.Thread(target=self._janitor, daemon=True, name="janitor").start()

    def new_job(self) -> Job:
        with self.lock:
            waiting = sum(1 for j in self.jobs.values() if j.status in ("queued", "running"))
            if waiting >= self.max_queue:
                raise OverflowError("queue full")
            jid = uuid.uuid4().hex[:16]
            job = Job(jid, self.root / jid)
            job.dir.mkdir()
            self.jobs[jid] = job
            return job

    def submit(self, job: Job) -> None:
        self.queue.put(job.id)

    def discard(self, job: Job) -> None:
        with self.lock:
            self.jobs.pop(job.id, None)
        shutil.rmtree(job.dir, ignore_errors=True)

    def get(self, jid: str) -> Job | None:
        with self.lock:
            return self.jobs.get(jid)

    def position(self, job: Job) -> int | None:
        if job.status != "queued":
            return None
        with self.lock:
            return sum(1 for j in self.jobs.values() if j.status == "queued" and j.created < job.created) + 1

    def _worker(self) -> None:
        while True:
            jid = self.queue.get()
            job = self.get(jid)
            if job is None:
                continue
            job.status, job.stage, job.progress = "running", "starting", 0.0
            try:
                job.result = self.process(job)
                job.status, job.stage, job.progress = "done", "done", 1.0
            except Exception as e:  # report to the user, keep the worker alive
                log.exception("job %s failed", jid)
                job.status, job.error = "error", str(e) or e.__class__.__name__
            finally:
                job.finished = time.time()
                job.input.unlink(missing_ok=True)

    def _janitor(self) -> None:
        while True:
            time.sleep(60)
            cutoff = time.time() - self.ttl
            with self.lock:
                old = [j for j in self.jobs.values() if j.finished and j.finished < cutoff]
                for j in old:
                    self.jobs.pop(j.id, None)
            for j in old:
                shutil.rmtree(j.dir, ignore_errors=True)
