"""Tests for real-time project event watcher, agent activity helper, and WS endpoint."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient

from dijay.api.events import (
    agent_activity_path,
    compute_project_snapshot,
    diff_project_snapshots,
    read_agent_activity,
    track_agent_activity,
)
from dijay.api.server import create_app


def test_track_agent_activity_lifecycle(tmp_path: Path) -> None:
    proj = tmp_path / "demo"
    proj.mkdir()

    with track_agent_activity(
        proj,
        tool="dijay_render_preview",
        action="preview_render",
        message="Rendering preview #2",
        transition_index=1,
    ):
        active = read_agent_activity(proj)
        assert active is not None
        assert active["active"] is True
        assert active["status"] == "running"
        assert active["tool"] == "dijay_render_preview"
        assert active["transition_index"] == 1

    done = read_agent_activity(proj)
    assert done is not None
    assert done["active"] is False
    assert done["status"] == "completed"
    assert done["transition_index"] == 1
    assert "finished_at" in done


def test_track_agent_activity_records_failure(tmp_path: Path) -> None:
    proj = tmp_path / "demo_err"
    proj.mkdir()

    try:
        with track_agent_activity(
            proj,
            tool="dijay_qc_transition",
            action="qc_check",
            message="Running QC",
            transition_index=0,
        ):
            raise RuntimeError("boom")
    except RuntimeError:
        pass

    failed = read_agent_activity(proj)
    assert failed is not None
    assert failed["active"] is False
    assert failed["status"] == "failed"
    assert "boom" in failed["error"]


def test_snapshot_diff_detects_plan_and_activity(tmp_path: Path) -> None:
    proj = tmp_path / "demo_snap"
    (proj / "previews").mkdir(parents=True)
    snap0 = compute_project_snapshot(proj)

    (proj / "mix_plan.json").write_text(json.dumps({"ok": True}), encoding="utf-8")
    agent_activity_path(proj).write_text(json.dumps({"active": True}), encoding="utf-8")

    snap1 = compute_project_snapshot(proj)
    scopes, activity_changed = diff_project_snapshots(snap0, snap1)
    assert "plan" in scopes
    assert activity_changed is True


def test_ws_project_events_streams_changes(tmp_path: Path) -> None:
    proj = tmp_path / "live_set"
    proj.mkdir(parents=True)
    (proj / "project.json").write_text("{}", encoding="utf-8")

    app = create_app(open_browser=False, projects_dir=tmp_path)
    client = TestClient(app)

    with client.websocket_connect("/ws/projects/live_set/events") as ws:
        hello = ws.receive_json()
        assert hello["type"] == "connected"
        assert hello["project"] == "live_set"

        time.sleep(0.05)
        (proj / "mix_plan.json").write_text(json.dumps({"v": 1}), encoding="utf-8")

        msg = ws.receive_json()
        assert msg["type"] == "project_changed"
        assert "plan" in msg["scopes"]
