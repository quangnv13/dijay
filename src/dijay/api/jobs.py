"""Thread-safe async JobManager with event replay buffer and WebSocket fanout."""

from __future__ import annotations

import asyncio
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any, Callable, Literal

from dijay.models import utc_now

JobType = Literal["ingest", "enhance", "analyze", "preview", "render", "export"]
JobStatus = Literal["queued", "running", "completed", "failed"]


@dataclass
class JobRecord:
    """In-memory state, replayable event buffer, and live subscriber queues for one job."""

    job_id: str
    project_name: str
    job_type: JobType
    status: JobStatus = "queued"
    progress: float = 0.0
    stage: str = "queued"
    message: str = "Queued"
    result: Any = None
    error: str | None = None
    created_at: str = field(default_factory=lambda: utc_now().isoformat())
    updated_at: str = field(default_factory=lambda: utc_now().isoformat())
    _events: list[dict[str, Any]] = field(default_factory=list, repr=False)
    _subscribers: set[asyncio.Queue[dict[str, Any] | None]] = field(
        default_factory=set, repr=False
    )
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def to_summary(self) -> dict[str, Any]:
        with self._lock:
            return {
                "job_id": self.job_id,
                "project_name": self.project_name,
                "job_type": self.job_type,
                "status": self.status,
                "progress": self.progress,
                "stage": self.stage,
                "step": self.stage,
                "message": self.message,
                "error": self.error,
                "created_at": self.created_at,
                "updated_at": self.updated_at,
                "ws_url": f"/ws/jobs/{self.job_id}",
            }

    def to_detail(self) -> dict[str, Any]:
        with self._lock:
            return {
                "job_id": self.job_id,
                "project_name": self.project_name,
                "job_type": self.job_type,
                "status": self.status,
                "progress": self.progress,
                "stage": self.stage,
                "step": self.stage,
                "message": self.message,
                "result": self.result,
                "error": self.error,
                "created_at": self.created_at,
                "updated_at": self.updated_at,
                "ws_url": f"/ws/jobs/{self.job_id}",
                "events": list(self._events),
            }


class JobManager:
    """Executes background jobs on a bounded ThreadPoolExecutor and broadcasts WS events."""

    def __init__(self, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="dijay-job")
        self._jobs: dict[str, JobRecord] = {}
        self._lock = threading.Lock()
        self._shutdown = False
        self._loop: asyncio.AbstractEventLoop | None = None

    def attach_loop(self, loop: asyncio.AbstractEventLoop) -> None:
        self._loop = loop

    def _emit(
        self,
        job: JobRecord,
        loop: asyncio.AbstractEventLoop | None,
        payload: dict[str, Any],
        *,
        close_subscribers: bool = False,
    ) -> None:
        with job._lock:
            job._events.append(payload)
            subscribers = list(job._subscribers)
        if loop is None:
            return
        for q in subscribers:
            try:
                loop.call_soon_threadsafe(q.put_nowait, payload)
                if close_subscribers:
                    loop.call_soon_threadsafe(q.put_nowait, None)
            except RuntimeError:
                # Event loop already closed during shutdown.
                pass

    def submit(
        self,
        project_name: str,
        job_type: JobType,
        fn: Callable[[Callable[[float, str, str], None]], Any],
    ) -> JobRecord:
        """Schedule `fn(emit_progress)` on the worker pool and return the JobRecord."""
        try:
            loop: asyncio.AbstractEventLoop | None = asyncio.get_running_loop()
            self._loop = loop
        except RuntimeError:
            loop = self._loop
        job_id = uuid.uuid4().hex[:12]
        now_iso = utc_now().isoformat()
        job = JobRecord(
            job_id=job_id,
            project_name=project_name,
            job_type=job_type,
            status="queued",
            progress=0.0,
            stage="queued",
            message="Job queued",
            created_at=now_iso,
            updated_at=now_iso,
        )
        initial_event: dict[str, Any] = {
            "type": "status",
            "job_id": job_id,
            "project_name": project_name,
            "job_type": job_type,
            "status": "queued",
            "progress": 0.0,
            "stage": "queued",
            "step": "queued",
            "message": "Job queued",
            "timestamp": now_iso,
        }
        with job._lock:
            job._events.append(initial_event)

        with self._lock:
            self._jobs[job_id] = job

        def emit_progress(progress: float, stage: str, message: str) -> None:
            pct = max(0.0, min(100.0, float(progress)))
            ts = utc_now().isoformat()
            with job._lock:
                job.progress = pct
                job.stage = stage
                job.message = message
                job.updated_at = ts
                status_val = job.status
            self._emit(
                job,
                loop,
                {
                    "type": "progress",
                    "job_id": job_id,
                    "project_name": project_name,
                    "job_type": job_type,
                    "status": status_val,
                    "progress": pct,
                    "stage": stage,
                    "step": stage,
                    "message": message,
                    "timestamp": ts,
                },
            )

        def _runner() -> None:
            ts_start = utc_now().isoformat()
            with job._lock:
                job.status = "running"
                job.progress = 5.0
                job.stage = "running"
                job.message = f"Running {job_type}"
                job.updated_at = ts_start
            self._emit(
                job,
                loop,
                {
                    "type": "status",
                    "job_id": job_id,
                    "project_name": project_name,
                    "job_type": job_type,
                    "status": "running",
                    "progress": 5.0,
                    "stage": "running",
                    "step": "running",
                    "message": f"Running {job_type}",
                    "timestamp": ts_start,
                },
            )
            try:
                res = fn(emit_progress)
            except Exception as exc:
                ts_err = utc_now().isoformat()
                err_msg = str(exc)
                with job._lock:
                    job.status = "failed"
                    job.stage = "failed"
                    job.message = err_msg
                    job.error = err_msg
                    job.updated_at = ts_err
                    cur_progress = job.progress
                self._emit(
                    job,
                    loop,
                    {
                        "type": "error",
                        "job_id": job_id,
                        "project_name": project_name,
                        "job_type": job_type,
                        "status": "failed",
                        "progress": cur_progress,
                        "stage": "failed",
                        "step": "failed",
                        "message": err_msg,
                        "error": err_msg,
                        "timestamp": ts_err,
                    },
                    close_subscribers=True,
                )
                return

            ts_done = utc_now().isoformat()
            with job._lock:
                job.status = "completed"
                job.progress = 100.0
                job.stage = "completed"
                job.message = f"Completed {job_type}"
                job.result = res
                job.updated_at = ts_done
            self._emit(
                job,
                loop,
                {
                    "type": "completed",
                    "job_id": job_id,
                    "project_name": project_name,
                    "job_type": job_type,
                    "status": "completed",
                    "progress": 100.0,
                    "stage": "completed",
                    "step": "completed",
                    "message": f"Completed {job_type}",
                    "result": res,
                    "timestamp": ts_done,
                },
                close_subscribers=True,
            )

        self._executor.submit(_runner)
        return job

    def get(self, job_id: str) -> JobRecord | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list_for_project(self, project_name: str) -> list[dict[str, Any]]:
        with self._lock:
            matching = [j for j in self._jobs.values() if j.project_name == project_name]
        matching.sort(key=lambda j: j.created_at, reverse=True)
        return [j.to_summary() for j in matching]

    def subscribe_and_snapshot(
        self,
        job_id: str,
    ) -> tuple[JobRecord | None, list[dict[str, Any]], asyncio.Queue[dict[str, Any] | None] | None]:
        """Atomically snapshot buffered events and register a live queue if not terminal."""
        job = self.get(job_id)
        if job is None:
            return None, [], None
        with job._lock:
            past = list(job._events)
            if job.status in {"completed", "failed"}:
                return job, past, None
            q: asyncio.Queue[dict[str, Any] | None] = asyncio.Queue()
            job._subscribers.add(q)
            return job, past, q

    def unsubscribe(
        self,
        job_id: str,
        q: asyncio.Queue[dict[str, Any] | None],
    ) -> None:
        job = self.get(job_id)
        if job is None:
            return
        with job._lock:
            job._subscribers.discard(q)

    def shutdown(self) -> None:
        if not self._shutdown:
            self._shutdown = True
            self._executor.shutdown(wait=False, cancel_futures=True)
