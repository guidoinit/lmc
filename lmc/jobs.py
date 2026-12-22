"""Gestione job in background (addestramento, conversione, download) con log e avanzamento."""
from __future__ import annotations

import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

MAX_JOBS = 40
MAX_LOGS = 400


class JobCancelled(Exception):
    """Sollevata dal job quando ne viene richiesta l'annullamento."""


@dataclass
class Job:
    id: str
    kind: str
    title: str
    status: str = "queued"          # queued | running | completed | failed | cancelled
    created_at: float = field(default_factory=time.time)
    started_at: float | None = None
    finished_at: float | None = None
    progress: float = 0.0           # 0..1
    progress_text: str = ""
    logs: list[str] = field(default_factory=list)
    result: dict | None = None
    error: str | None = None
    meta: dict = field(default_factory=dict)
    cancel_event: threading.Event = field(default_factory=threading.Event, repr=False)

    def to_dict(self, with_logs: bool = True) -> dict:
        elapsed = None
        if self.started_at:
            end = self.finished_at or time.time()
            elapsed = round(end - self.started_at, 1)
        d = {
            "id": self.id, "kind": self.kind, "title": self.title, "status": self.status,
            "created_at": self.created_at, "started_at": self.started_at, "finished_at": self.finished_at,
            "elapsed_seconds": elapsed, "progress": round(self.progress, 4),
            "progress_text": self.progress_text, "result": self.result, "error": self.error,
            "meta": self.meta,
        }
        if with_logs:
            d["logs"] = self.logs[-120:]
        return d


class JobContext:
    """Oggetto passato alla funzione del job per loggare, avanzare e controllare l'annullamento."""

    def __init__(self, manager: "JobManager", job: Job):
        self._manager = manager
        self._job = job

    @property
    def job(self) -> Job:
        return self._job

    def log(self, message: str) -> None:
        self._manager._log(self._job, message)

    def set_progress(self, fraction: float, text: str = "") -> None:
        self._manager._set_progress(self._job, fraction, text)

    def check_cancel(self) -> None:
        if self._job.cancel_event.is_set():
            raise JobCancelled()

    def cancelled(self) -> bool:
        return self._job.cancel_event.is_set()


class JobManager:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._jobs: dict[str, Job] = {}
        self._order: list[str] = []

    # -- operazioni interne ---------------------------------------------------
    def _log(self, job: Job, message: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {message}"
        with self._lock:
            job.logs.append(line)
            if len(job.logs) > MAX_LOGS:
                del job.logs[: len(job.logs) - MAX_LOGS]

    def _set_progress(self, job: Job, fraction: float, text: str = "") -> None:
        with self._lock:
            job.progress = max(0.0, min(1.0, float(fraction)))
            if text:
                job.progress_text = text

    def _run(self, job: Job, fn: Callable[[JobContext], dict | None]) -> None:
        ctx = JobContext(self, job)
        with self._lock:
            job.status = "running"
            job.started_at = time.time()
        try:
            result = fn(ctx)
            if job.cancel_event.is_set():
                raise JobCancelled()
            with self._lock:
                job.status = "completed"
                job.result = result or {}
                job.progress = 1.0
                job.finished_at = time.time()
                job.progress_text = "Completato"
            self._log(job, "Job completato.")
        except JobCancelled:
            with self._lock:
                job.status = "cancelled"
                job.error = "Annullato dall'utente"
                job.finished_at = time.time()
                job.progress_text = "Annullato"
            self._log(job, "Job annullato.")
        except Exception as e:  # noqa: BLE001
            tb = traceback.format_exc(limit=6)
            with self._lock:
                job.status = "failed"
                job.error = f"{type(e).__name__}: {e}"
                job.finished_at = time.time()
                job.progress_text = "Errore"
            self._log(job, f"ERRORE: {type(e).__name__}: {e}")
            for line in tb.strip().splitlines()[-4:]:
                self._log(job, "  " + line)

    # -- API pubblica ----------------------------------------------------------
    def create_job(self, kind: str, title: str, fn: Callable[[JobContext], dict | None],
                   meta: dict | None = None) -> Job:
        job = Job(id=uuid.uuid4().hex[:10], kind=kind, title=title, meta=meta or {})
        with self._lock:
            self._jobs[job.id] = job
            self._order.append(job.id)
            while len(self._order) > MAX_JOBS:
                old = self._order.pop(0)
                old_job = self._jobs.get(old)
                if old_job and old_job.status in ("running", "queued"):
                    self._order.append(old)
                    break
                self._jobs.pop(old, None)
        thread = threading.Thread(target=self._run, args=(job, fn), daemon=True, name=f"lmc-job-{job.id}")
        thread.start()
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self, with_logs: bool = False) -> list[dict]:
        with self._lock:
            jobs = [self._jobs[j] for j in reversed(self._order) if j in self._jobs]
            return [j.to_dict(with_logs=with_logs) for j in jobs]

    def cancel(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
        if job is None or job.status not in ("queued", "running"):
            return False
        job.cancel_event.set()
        return True


jobs = JobManager()
