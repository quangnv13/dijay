"""Tests for Stage LED 3-Screen Visualizer config, logo upload, and real-time WebSocket hub."""

from __future__ import annotations

from pathlib import Path
import struct

import numpy as np
import soundfile as sf
from fastapi.testclient import TestClient

from dijay.api.server import create_app


def _make_client(tmp_path: Path) -> TestClient:
    app = create_app(open_browser=False, projects_dir=tmp_path)
    return TestClient(app)


def test_global_stage_config_and_logo_lifecycle(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # Default config
    res = client.get("/api/stage/config")
    assert res.status_code == 200
    body = res.json()
    assert body["project_name"] is None
    assert body["logo_url"] is None
    assert body["config"]["style"] == "triple_rings"
    assert body["config"]["layoutPreset"] == "auditorium_25_50_25"

    # Update config
    updated = dict(body["config"])
    updated["style"] = "cyber_vortex"
    updated["paletteId"] = "royal_gold"
    updated["logoPlacement"] = "all"
    put_res = client.put("/api/stage/config", json={"config": updated})
    assert put_res.status_code == 200
    assert put_res.json()["config"]["style"] == "cyber_vortex"
    assert put_res.json()["config"]["paletteId"] == "royal_gold"

    # Persisted on reload
    reloaded = client.get("/api/stage/config").json()
    assert reloaded["config"]["style"] == "cyber_vortex"
    assert reloaded["config"]["logoPlacement"] == "all"

    # Upload SVG logo
    svg_bytes = b'<svg xmlns="http://www.w3.org/2000/svg" width="64" height="64"></svg>'
    up_res = client.post(
        "/api/stage/logo",
        files={"file": ("club_logo.svg", svg_bytes, "image/svg+xml")},
    )
    assert up_res.status_code == 201
    assert up_res.json()["logo_url"].startswith("/api/stage/logo")

    # Serve logo
    get_logo = client.get("/api/stage/logo")
    assert get_logo.status_code == 200
    assert get_logo.content == svg_bytes
    assert "image/svg+xml" in get_logo.headers["content-type"]

    # Reject unsupported extension
    bad_res = client.post(
        "/api/stage/logo",
        files={"file": ("bad.exe", b"nope", "application/octet-stream")},
    )
    assert bad_res.status_code == 422

    # Delete logo
    del_res = client.delete("/api/stage/logo")
    assert del_res.status_code == 204
    assert client.get("/api/stage/logo").status_code == 404


def test_project_stage_config_and_logo_lifecycle(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    # Create project
    p_res = client.post("/api/projects", json={"project_name": "gala_2026"})
    assert p_res.status_code == 201

    res = client.get("/api/projects/gala_2026/stage/config")
    assert res.status_code == 200
    assert res.json()["project_name"] == "gala_2026"

    put_res = client.put(
        "/api/projects/gala_2026/stage/config",
        json={"config": {"style": "laser_stage", "eventTitle": "GALA NIGHT"}},
    )
    assert put_res.status_code == 200
    assert put_res.json()["config"]["style"] == "laser_stage"
    assert put_res.json()["config"]["eventTitle"] == "GALA NIGHT"

    png_bytes = b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    up_res = client.post(
        "/api/projects/gala_2026/stage/logo",
        files={"file": ("brand.png", png_bytes, "image/png")},
    )
    assert up_res.status_code == 201
    assert "/api/projects/gala_2026/stage/logo" in up_res.json()["logo_url"]

    fetched = client.get("/api/projects/gala_2026/stage/logo")
    assert fetched.status_code == 200
    assert fetched.content == png_bytes


def test_stage_websocket_realtime_sync_global_and_project(tmp_path: Path) -> None:
    client = _make_client(tmp_path)

    with (
        client.websocket_connect("/ws/projects/club_set/stage?role=deck") as ws_deck,
        client.websocket_connect("/ws/stage?role=stage") as ws_global_stage,
    ):
        deck_hello = ws_deck.receive_json()
        assert deck_hello["type"] == "stage_connected"
        assert deck_hello["active_project"] == "club_set"

        stage_hello = ws_global_stage.receive_json()
        assert stage_hello["type"] == "stage_connected"
        assert stage_hello["active_project"] == "club_set"
        assert stage_hello["deck_clients"] == 1

        # Deck streams telemetry -> global /stage receives it immediately
        telemetry = {
            "type": "telemetry",
            "seq": 1,
            "ts": 123456,
            "project": "club_set",
            "isPlaying": True,
            "bpm": 138.0,
            "bass": 0.82,
            "bins": [120] * 64,
        }
        ws_deck.send_json(telemetry)
        received = ws_global_stage.receive_json()
        assert received["type"] == "telemetry"
        assert received["project"] == "club_set"
        assert received["bpm"] == 138.0

        # Stage sends state update back to Deck
        ws_global_stage.send_json(
            {
                "type": "stage_state",
                "project": "club_set",
                "config": {"style": "emblem_wings"},
            }
        )
        deck_got = ws_deck.receive_json()
        assert deck_got["type"] == "stage_state"
        assert deck_got["config"]["style"] == "emblem_wings"


def test_stage_preanalyzed_envelope_separates_bass_kicks_from_mid(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    p_res = client.post("/api/projects", json={"project_name": "env_test"})
    assert p_res.status_code == 201

    exports_dir = tmp_path / "env_test" / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)

    # 4 seconds at 44100 Hz:
    # 0.0s - 2.0s: 4 strong 60 Hz club bass kicks (0.25s, 0.75s, 1.25s, 1.75s)
    # 2.0s - 4.0s: 800 Hz mid-only synth pulses (zero sub-bass)
    sr = 44100
    n = sr * 4
    t = np.arange(n, dtype=np.float32) / sr
    sig = np.zeros(n, dtype=np.float32)

    for kick_t in (0.25, 0.75, 1.25, 1.75):
        dt = t - kick_t
        mask = (dt >= 0.0) & (dt < 0.14)
        env = np.exp(-dt[mask] * 28.0)
        sig[mask] += 0.9 * env * np.sin(2.0 * np.pi * 60.0 * dt[mask])

    for mid_t in (2.25, 2.75, 3.25, 3.75):
        dt = t - mid_t
        mask = (dt >= 0.0) & (dt < 0.18)
        env = np.exp(-dt[mask] * 18.0)
        sig[mask] += 0.85 * env * np.sin(2.0 * np.pi * 800.0 * dt[mask])

    stereo = np.stack([sig, sig], axis=1)
    sf.write(str(exports_dir / "set_final_pa.wav"), stereo, sr, subtype="PCM_16")

    # First call computes & caches
    res1 = client.get("/api/projects/env_test/stage/envelope")
    assert res1.status_code == 200
    assert res1.headers["x-stage-envelope-cache"] == "miss"
    raw = res1.content
    magic, version, fps, frame_count, duration_ms = struct.unpack("<4sHHII", raw[:16])
    assert magic == b"DJEV"
    assert version == 1
    assert fps == 60
    assert frame_count == 240
    assert abs(duration_ms - 4000) <= 20
    assert len(raw) == 16 + frame_count * 4

    frames = np.frombuffer(raw[16:], dtype=np.uint8).reshape(frame_count, 4)
    bass_part = frames[:120]   # 0..2s
    mid_part = frames[120:]    # 2..4s

    # Kicks detected cleanly in 0..2s, ZERO false kicks in 800 Hz mid-only 2..4s
    assert int(np.sum(bass_part[:, 3] == 255)) >= 3
    assert int(np.sum(mid_part[:, 3] == 255)) == 0
    assert float(np.max(bass_part[:, 0])) >= 200
    assert float(np.max(mid_part[:, 1])) >= 200
    assert float(np.mean(mid_part[:, 0])) < 20

    # Second call hits disk cache
    res2 = client.get("/api/projects/env_test/stage/envelope")
    assert res2.status_code == 200
    assert res2.headers["x-stage-envelope-cache"] == "hit"
    assert res2.content == raw
