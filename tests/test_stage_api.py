"""Tests for Stage LED 3-Screen Visualizer config, logo upload, and real-time WebSocket hub."""

from __future__ import annotations

from pathlib import Path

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
