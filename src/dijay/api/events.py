"""Lightweight real-time project event watcher and cross-process agent activity tracker."""

from __future__ import annotations

import itertools
import json
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from dijay.models import atomic_write_json, utc_now

AGENT_ACTIVITY_FILENAME = ".agent_activity.json"
_SEQ_COUNTER = itertools.count(1)


def agent_activity_path(project_root: Path) -> Path:
    """Return the path to the per-project transient agent activity file."""
    return project_root / AGENT_ACTIVITY_FILENAME


def read_agent_activity(project_root: Path) -> dict[str, Any] | None:
    """Read the current agent activity state for a project, or None if unavailable."""
    path = agent_activity_path(project_root)
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return data
    except Exception:
        return None
    return None


def write_agent_activity(
    project_root: Path,
    *,
    active: bool,
    tool: str,
    action: str,
    message: str,
    status: str = "running",
    transition_index: int | None = None,
    error: str | None = None,
    started_at: str | None = None,
) -> dict[str, Any]:
    """Atomically persist agent activity metadata (best-effort)."""
    now = utc_now().isoformat()
    payload: dict[str, Any] = {
        "active": active,
        "status": status,
        "tool": tool,
        "action": action,
        "message": message,
        "transition_index": transition_index,
        "started_at": started_at or now,
        "updated_at": now,
        "seq": next(_SEQ_COUNTER),
        "pid": os.getpid(),
    }
    if not active:
        payload["finished_at"] = now
    if error:
        payload["error"] = error
    try:
        if project_root.is_dir():
            atomic_write_json(agent_activity_path(project_root), payload)
    except Exception:
        pass
    return payload


@contextmanager
def track_agent_activity(
    project_root: Path,
    *,
    tool: str,
    action: str,
    message: str,
    transition_index: int | None = None,
) -> Iterator[None]:
    """Context manager that publishes active/completed/failed agent status for Web Studio."""
    started_at = utc_now().isoformat()
    write_agent_activity(
        project_root,
        active=True,
        tool=tool,
        action=action,
        message=message,
        status="running",
        transition_index=transition_index,
        started_at=started_at,
    )
    try:
        yield
    except Exception as exc:
        write_agent_activity(
            project_root,
            active=False,
            tool=tool,
            action=action,
            message=f"{message} (failed)",
            status="failed",
            transition_index=transition_index,
            error=str(exc)[:240],
            started_at=started_at,
        )
        raise
    else:
        write_agent_activity(
            project_root,
            active=False,
            tool=tool,
            action=action,
            message=f"{message} — done",
            status="completed",
            transition_index=transition_index,
            started_at=started_at,
        )


def _file_sig(path: Path) -> tuple[int, int] | None:
    try:
        st = path.stat()
        return (st.st_mtime_ns, st.st_size)
    except OSError:
        return None


def _dir_sig(directory: Path, suffixes: tuple[str, ...]) -> tuple[tuple[str, int, int], ...]:
    if not directory.is_dir():
        return ()
    entries: list[tuple[str, int, int]] = []
    try:
        for child in directory.iterdir():
            if not child.is_file():
                continue
            if child.suffix.lower() not in suffixes:
                continue
            try:
                st = child.stat()
            except OSError:
                continue
            entries.append((child.name, st.st_mtime_ns, st.st_size))
    except OSError:
        return ()
    entries.sort()
    return tuple(entries)


def compute_project_snapshot(project_root: Path) -> dict[str, Any]:
    """Compute a cheap stat-based fingerprint for real-time project change detection."""
    return {
        "project": _file_sig(project_root / "project.json"),
        "plan": _file_sig(project_root / "mix_plan.json"),
        "previews": _dir_sig(project_root / "previews", (".wav", ".json", ".png")),
        "samples": _dir_sig(project_root / "samples", (".wav",)),
        "export": _dir_sig(
            project_root / "exports", (".wav", ".flac", ".mp3", ".cue", ".txt", ".json")
        ),
        "activity": _file_sig(agent_activity_path(project_root)),
    }


def diff_project_snapshots(
    prev: dict[str, Any],
    curr: dict[str, Any],
) -> tuple[list[str], bool]:
    """Return (changed_data_scopes, activity_changed) between two snapshots."""
    scopes: list[str] = []
    for key in ("project", "plan", "previews", "samples", "export"):
        if prev.get(key) != curr.get(key):
            scopes.append(key)
    activity_changed = prev.get("activity") != curr.get("activity")
    return scopes, activity_changed
