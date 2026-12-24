"""Unit and integration tests for M6 FastAPI backend, CLI `serve`, and Web Studio UI."""

from __future__ import annotations

import hashlib
import json
import re
import struct
import sys
import time
import zlib
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect
from typer.testing import CliRunner

from dijay import SAMPLE_RATE
from dijay.api.server import create_app
from dijay.cli import app as cli_app
from dijay.config import DijaySettings, ProjectPaths
from dijay.ingest.downloader import compute_sha256
from dijay.models import (
    BaseTransitionType,
    CueCandidate,
    FxOverlayType,
    MasteringProfile,
    MixPlan,
    PlannerMode,
    PreviewMetadata,
    ProjectState,
    SegmentInfo,
    SourceTier,
    SourceType,
    TrackAudit,
    TrackDossier,
    TrackMeta,
    TrackRecord,
    TrackStatus,
    TransitionQCResult,
    TransitionSpec,
    atomic_write_json,
    save_project,
)


def _minimal_png_bytes() -> bytes:
    """Create a valid 1x1 RGB PNG byte payload."""

    def _chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", 1, 1, 8, 2, 0, 0, 0)
    idat = zlib.compress(b"\x00\x00\xff\xaa")
    return b"\x89PNG\r\n\x1a\n" + _chunk(b"IHDR", ihdr) + _chunk(b"IDAT", idat) + _chunk(b"IEND", b"")


def _synth_stereo_audio(duration_sec: float = 4.0, sr: int = SAMPLE_RATE, freq_hz: float = 110.0) -> np.ndarray:
    """Deterministic `(2, N)` float32 synthetic club-style audio with kick + tone."""
    n = int(round(duration_sec * sr))
    t = np.arange(n, dtype=np.float64) / float(sr)
    beat_period = 60.0 / 136.0
    beat_phase = np.mod(t, beat_period)
    kick = 0.45 * np.exp(-beat_phase * 25.0) * np.sin(2.0 * np.pi * (55.0 + 80.0 * np.exp(-beat_phase * 40.0)) * beat_phase)
    tone = 0.22 * np.sin(2.0 * np.pi * freq_hz * t) + 0.12 * np.sin(2.0 * np.pi * 1000.0 * t)
    mono = (kick + tone).astype(np.float32)
    return np.stack([mono, mono], axis=0)


def _sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_dossier(track_id: str, title: str, bpm: float = 136.0, camelot: str = "8A") -> TrackDossier:
    bar_sec = 4.0 * 60.0 / bpm
    total_bars = 32
    return TrackDossier(
        track_id=track_id,
        title=title,
        bpm=bpm,
        raw_bpm=bpm,
        camelot=camelot,
        musical_key="A minor",
        key_strength=0.82,
        duration_sec=round(total_bars * bar_sec, 4),
        energy_avg_db=-14.5,
        energy_peak_db=-8.0,
        source_tier=SourceTier.LOSSY_STREAM,
        segments=[
            SegmentInfo(label="intro", start_sec=0.0, end_sec=8 * bar_sec, start_bar=1, end_bar=8),
            SegmentInfo(label="drop", start_sec=8 * bar_sec, end_sec=24 * bar_sec, start_bar=9, end_bar=24),
            SegmentInfo(label="outro", start_sec=24 * bar_sec, end_sec=32 * bar_sec, start_bar=25, end_bar=32),
        ],
        clean_exit_cues=[
            CueCandidate(
                bar=25,
                time_sec=round(24 * bar_sec, 4),
                segment_label="outro",
                vocal_active=False,
                score=0.9,
                reason="Clean outro downbeat",
            )
        ],
        clean_entry_cues=[
            CueCandidate(
                bar=1,
                time_sec=0.0,
                segment_label="intro",
                vocal_active=False,
                score=0.95,
                reason="Clean intro bar 1",
            )
        ],
    )


def _seed_project(
    projects_dir: Path,
    project_name: str,
    *,
    num_tracks: int = 3,
    with_plan: bool = True,
    with_previews: bool = True,
) -> tuple[ProjectPaths, MixPlan | None]:
    cfg = DijaySettings(projects_dir=projects_dir)
    paths = cfg.get_project_paths(project_name)
    paths.ensure_dirs()

    tracks: dict[str, TrackRecord] = {}
    dossiers: dict[str, TrackDossier] = {}
    track_ids: list[str] = []

    for i in range(num_tracks):
        tid = f"t{i}"
        track_ids.append(tid)
        audio = _synth_stereo_audio(duration_sec=4.0, freq_hz=110.0 + 30.0 * i)
        raw_path = paths.raw_dir / f"{tid}.wav"
        sf.write(str(raw_path), audio.T, SAMPLE_RATE, subtype="FLOAT")
        sha = compute_sha256(raw_path)

        decoded_path = paths.decoded_wav_for(tid)
        sf.write(str(decoded_path), (audio * 0.5).T, SAMPLE_RATE, subtype="FLOAT")

        spec_path = paths.spectrogram_for(sha)
        spec_path.parent.mkdir(parents=True, exist_ok=True)
        spec_path.write_bytes(_minimal_png_bytes())

        stems_dir = paths.stems_dir_for(sha)
        stems_dir.mkdir(parents=True, exist_ok=True)
        for sname in ("drums", "bass", "vocals", "other"):
            sf.write(str(stems_dir / f"{sname}.wav"), (audio * 0.25).T, SAMPLE_RATE, subtype="FLOAT")

        bpm = 136.0 + i * 0.5
        camelot = ["8A", "9A", "10A", "11A"][i % 4]
        dossier = _make_dossier(tid, f"Track {i + 1}", bpm=bpm, camelot=camelot)
        dossiers[tid] = dossier
        dossier_path = paths.analysis_json_for(sha, "dossier")
        dossier_path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_json(dossier_path, dossier)

        bar_sec = 4.0 * 60.0 / bpm
        structure_doc = {
            "track_id": tid,
            "bpm": bpm,
            "beats": [round(k * bar_sec / 4.0, 4) for k in range(32 * 4)],
            "downbeats": [round(k * bar_sec, 4) for k in range(32)],
            "segments": [{"label": s.label, "start": s.start_sec, "end": s.end_sec} for s in dossier.segments],
        }
        atomic_write_json(paths.analysis_json_for(sha, "structure"), structure_doc)

        meta = TrackMeta(
            track_id=tid,
            source_url_or_path=str(raw_path),
            source_type=SourceType.YOUTUBE,
            extractor="youtube",
            format_id="251",
            acodec="opus",
            abr_kbps=145.0,
            asr_hz=48000,
            original_ext="wav",
            title=f"Track {i + 1}",
            duration_sec=dossier.duration_sec,
            sha256=sha,
            raw_path=f"raw/{tid}.wav",
        )
        audit = TrackAudit(
            track_id=tid,
            sha256=sha,
            source_type=SourceType.YOUTUBE,
            source_tier=SourceTier.LOSSY_STREAM,
            needs_apollo=True,
            codec="opus",
            container_ext="webm",
            format_id="251",
            sample_rate_hz=SAMPLE_RATE,
            channels=2,
            bitrate_kbps=145.0,
            duration_sec=dossier.duration_sec,
            spectral_cutoff_hz=17800.0,
            integrated_lufs=-9.5,
            true_peak_dbtp=0.8,
            headroom_gain_db=-4.8,
            decoded_true_peak_dbtp=-4.0,
            decoded_sample_rate_hz=SAMPLE_RATE,
            decoded_subtype="FLOAT",
            raw_path=f"raw/{tid}.wav",
            decoded_path=f"decoded/{tid}.wav",
            spectrogram_path=f"cache/{sha}/spectrogram.png",
        )
        tracks[tid] = TrackRecord(
            track_id=tid,
            status=TrackStatus.ANALYZED,
            meta=meta,
            audit=audit,
            analysis_sha256=sha,
        )

    plan: MixPlan | None = None
    if with_plan and num_tracks >= 2:
        transitions: list[TransitionSpec] = []
        base_choices = [
            BaseTransitionType.BASS_SWAP,
            BaseTransitionType.VIRTUAL_EXTENDED_MIX,
            BaseTransitionType.VOCAL_BRIDGE_MASHUP,
        ]
        fx_choices = [
            [FxOverlayType.FILTER_SWEEP],
            [FxOverlayType.VOCAL_ECHO_OUT],
            [FxOverlayType.RISER_BUILD],
        ]
        for idx in range(num_tracks - 1):
            transitions.append(
                TransitionSpec(
                    index=idx,
                    track_a_id=track_ids[idx],
                    track_b_id=track_ids[idx + 1],
                    base_transition=base_choices[idx % len(base_choices)],
                    fx_overlays=fx_choices[idx % len(fx_choices)],
                    cue_out_bar=24,
                    cue_in_bar=1,
                    transition_bars=8,
                    target_bpm=136.5,
                    bpm_stretch_a_pct=round((136.5 - dossiers[track_ids[idx]].bpm) / dossiers[track_ids[idx]].bpm * 100.0, 2),
                    bpm_stretch_b_pct=round((136.5 - dossiers[track_ids[idx + 1]].bpm) / dossiers[track_ids[idx + 1]].bpm * 100.0, 2),
                    camelot_distance=1,
                    notes="Seeded transition",
                )
            )
        plan = MixPlan(
            project_name=project_name,
            mode=PlannerMode.PEAK_PARTY,
            track_order=track_ids,
            transitions=transitions,
            mastering_profile=MasteringProfile.PA_CLUB,
        )
        atomic_write_json(paths.mix_plan_json, plan)

        if with_previews:
            prev_audio = _synth_stereo_audio(duration_sec=2.0)  # > 350 KB WAV
            for tr in transitions:
                stem = f"noi_{tr.index + 1:02d}_{tr.index + 2:02d}"
                wav_p = paths.previews_dir / f"{stem}.wav"
                sf.write(str(wav_p), prev_audio.T, SAMPLE_RATE, subtype="FLOAT")
                meta_obj = PreviewMetadata(
                    index=tr.index,
                    track_a_id=tr.track_a_id,
                    track_b_id=tr.track_b_id,
                    duration_sec=2.0,
                    transition_start_sec=0.5,
                    transition_end_sec=1.5,
                    downbeat_times_sec=[0.5, 1.0, 1.5],
                    wav_path=f"previews/{stem}.wav",
                )
                atomic_write_json(paths.previews_dir / f"{stem}.json", meta_obj)
                qc_obj = TransitionQCResult(
                    index=tr.index,
                    track_a_id=tr.track_a_id,
                    track_b_id=tr.track_b_id,
                    beat_offset_ms=1.2,
                    bass_clash_db=-18.0,
                    bass_swap_attenuation_db=36.0,
                    vocal_clash_score=0.05,
                    energy_dip_db=1.8,
                    true_peak_dbtp=-2.5,
                    passed=True,
                    issues=[],
                    preview_wav_path=f"previews/{stem}.wav",
                    preview_meta_path=f"previews/{stem}.json",
                    plot_path=f"previews/{stem}_plot.png",
                )
                atomic_write_json(paths.previews_dir / f"{stem}_qc.json", qc_obj)
                (paths.previews_dir / f"{stem}_plot.png").write_bytes(_minimal_png_bytes())

    state = ProjectState(
        project_name=project_name,
        tracks=tracks,
        mix_plan_path=str(paths.mix_plan_json) if plan is not None else None,
    )
    save_project(paths.project_json, state)
    return paths, plan


# ---------------------------------------------------------------------------
# 1. Health & UI Static Serving
# ---------------------------------------------------------------------------


def test_health_and_ui_static_serving(tmp_path: Path) -> None:
    app = create_app(open_browser=False, projects_dir=tmp_path)
    with TestClient(app) as client:
        r_health = client.get("/health")
        assert r_health.status_code == 200
        assert r_health.json()["status"] == "ok"
        assert r_health.json()["projects_dir"] == str(tmp_path)

        r_openapi = client.get("/openapi.json")
        assert r_openapi.status_code == 200
        paths = r_openapi.json()["paths"]
        assert "/api/projects" in paths
        assert "/api/projects/{project_name}/tracks" in paths
        assert "/api/projects/{project_name}/plan" in paths
        assert "/api/projects/{project_name}/previews/{preview_id}/audio" in paths
        assert "/api/projects/{project_name}/export" in paths

        r_index = client.get("/")
        assert r_index.status_code == 200
        assert "text/html" in r_index.headers.get("content-type", "").lower()
        assert len(r_index.text.strip()) > 50
        assert "<html" in r_index.text.lower() or "<!doctype html" in r_index.text.lower()

        asset_urls = re.findall(r'(?:src|href)=["\'](/assets/[^"\']+)["\']', r_index.text)
        assert len(asset_urls) >= 1, "Built web/dist/index.html must reference /assets/* bundles"
        for asset_url in asset_urls:
            r_asset = client.get(asset_url)
            assert r_asset.status_code == 200
            assert len(r_asset.content) > 0

        # SPA fallback for non-API client routes, 404 for unknown API paths
        r_spa = client.get("/studio/deck")
        assert r_spa.status_code == 200
        assert "text/html" in r_spa.headers.get("content-type", "").lower()
        assert client.get("/api/does-not-exist").status_code == 404
        assert client.get("/assets/..%2F..%2Fpyproject.toml").status_code in {400, 403, 404}


# ---------------------------------------------------------------------------
# 2. Projects CRUD, Tracks, Spectrogram & Dossier
# ---------------------------------------------------------------------------


def test_projects_crud_and_tracks_audit(tmp_path: Path) -> None:
    _seed_project(tmp_path, "pilot_demo", num_tracks=2)
    app = create_app(open_browser=False, projects_dir=tmp_path)
    with TestClient(app) as client:
        r_create = client.post("/api/projects", json={"project_name": "fresh_set"})
        assert r_create.status_code == 201
        assert r_create.json()["project_name"] == "fresh_set"

        # Duplicate & invalid names rejected
        assert client.post("/api/projects", json={"project_name": "fresh_set"}).status_code == 409
        assert client.post("/api/projects", json={"project_name": "../bad"}).status_code == 400

        r_list = client.get("/api/projects")
        assert r_list.status_code == 200
        names = [p["project_name"] for p in r_list.json()["projects"]]
        assert "pilot_demo" in names and "fresh_set" in names

        r_detail = client.get("/api/projects/pilot_demo")
        assert r_detail.status_code == 200
        assert r_detail.json()["track_count"] == 2

        r_tracks = client.get("/api/projects/pilot_demo/tracks")
        assert r_tracks.status_code == 200
        t_list = r_tracks.json()["tracks"]
        assert len(t_list) == 2
        assert t_list[0]["bpm"] == pytest.approx(136.0)
        assert t_list[0]["camelot"] == "8A"

        r_spec = client.get("/api/projects/pilot_demo/tracks/t0/spectrogram")
        assert r_spec.status_code == 200
        assert r_spec.content.startswith(b"\x89PNG\r\n\x1a\n")

        r_dos = client.get("/api/projects/pilot_demo/tracks/t0/dossier")
        assert r_dos.status_code == 200
        assert r_dos.json()["track_id"] == "t0"

        assert client.get("/api/projects/unknown_proj_999/tracks").status_code == 404
        assert client.get("/api/projects/pilot_demo/tracks/missing_track/spectrogram").status_code == 404

        r_del_t = client.delete("/api/projects/pilot_demo/tracks/t1")
        assert r_del_t.status_code == 200
        assert len(client.get("/api/projects/pilot_demo/tracks").json()["tracks"]) == 1

        r_del_p = client.delete("/api/projects/fresh_set")
        assert r_del_p.status_code == 200
        assert client.get("/api/projects/fresh_set").status_code == 404


# ---------------------------------------------------------------------------
# 3. Upload & Path Traversal Guards
# ---------------------------------------------------------------------------


def test_upload_tracks_and_path_traversal_guard(tmp_path: Path) -> None:
    _seed_project(tmp_path, "upload_proj", num_tracks=1, with_plan=False, with_previews=False)

    # Create a real local WAV upload payload (hot 0 dBFS so headroom reduction triggers)
    wav_src = tmp_path / "hot_club_track.wav"
    audio = _synth_stereo_audio(duration_sec=2.0, freq_hz=120.0)
    peak = float(np.max(np.abs(audio)))
    audio = (audio / peak * 0.99).astype(np.float32)
    sf.write(str(wav_src), audio.T, SAMPLE_RATE, subtype="FLOAT")

    app = create_app(open_browser=False, projects_dir=tmp_path)
    with TestClient(app) as client:
        with wav_src.open("rb") as fh:
            r_up = client.post(
                "/api/projects/upload_proj/tracks/upload",
                files=[("files", ("hot_club_track.wav", fh, "audio/wav"))],
                data={"audit": "true", "decode": "true"},
            )
        assert r_up.status_code == 202
        job_data = r_up.json()
        assert "job_id" in job_data

        with client.websocket_connect(job_data["ws_url"]) as ws:
            events: list[dict[str, Any]] = []
            while True:
                try:
                    ev = ws.receive_json()
                except WebSocketDisconnect:
                    break
                events.append(ev)
                if ev.get("status") in {"completed", "failed"}:
                    break
        assert any(e.get("status") == "completed" for e in events)

        r_tracks = client.get("/api/projects/upload_proj/tracks")
        assert r_tracks.status_code == 200
        assert r_tracks.json()["track_count"] == 2
        uploaded = [t for t in r_tracks.json()["tracks"] if t["track_id"] != "t0"][0]
        assert uploaded["audit"]["decoded_true_peak_dbtp"] <= -3.95

        # Unsupported extension rejected
        r_bad_ext = client.post(
            "/api/projects/upload_proj/tracks/upload",
            files=[("files", ("malware.exe", b"MZ", "application/octet-stream"))],
        )
        assert r_bad_ext.status_code == 422

        # Traversal upload filename rejected
        r_trav_up = client.post(
            "/api/projects/upload_proj/tracks/upload",
            files=[("files", ("../evil.wav", b"RIFF0000", "audio/wav"))],
        )
        assert r_trav_up.status_code in {400, 403, 422}

        # Path traversal guards on previews & exports
        for bad_url in (
            "/api/projects/upload_proj/previews/..%2F..%2Fproject.json/audio",
            "/api/projects/upload_proj/previews/..%2F..%2Fproject.json/plot",
            "/api/projects/upload_proj/exports/..%2F..%2Fproject.json",
        ):
            r_trav = client.get(bad_url)
            assert r_trav.status_code in {400, 403, 404, 422}
            assert "schema_version" not in r_trav.text


# ---------------------------------------------------------------------------
# 4. Plan GET / PUT / PATCH & 422 Atomicity
# ---------------------------------------------------------------------------


def test_plan_get_put_patch_and_422_atomicity(tmp_path: Path) -> None:
    paths, _plan = _seed_project(tmp_path, "plan_proj", num_tracks=4, with_previews=False)
    app = create_app(open_browser=False, projects_dir=tmp_path)

    with TestClient(app) as client:
        r_get = client.get("/api/projects/plan_proj/plan")
        assert r_get.status_code == 200
        plan_json = r_get.json()
        assert plan_json["project_name"] == "plan_proj"
        assert len(plan_json["transitions"]) == 3

        # Check pair compatibility endpoint
        r_pair = client.post(
            "/api/projects/plan_proj/plan/check-pair",
            json={"track_a_id": "t0", "track_b_id": "t1"},
        )
        assert r_pair.status_code == 200
        assert "compatible" in r_pair.json()

        # Valid PATCH updates mix_plan.json
        r_patch = client.patch(
            "/api/projects/plan_proj/plan/transitions/0",
            json={
                "base_transition": "drop_cut",
                "fx_overlays": ["filter_sweep"],
                "cue_out_shift_bars": -4,
            },
        )
        assert r_patch.status_code == 200
        assert r_patch.json()["transition"]["base_transition"] == "drop_cut"
        assert r_patch.json()["transition"]["cue_out_bar"] == 20

        # Valid PUT updates mix_plan.json
        updated_plan = client.get("/api/projects/plan_proj/plan").json()
        updated_plan["transitions"][0]["notes"] = "Updated via PUT"
        r_put = client.put("/api/projects/plan_proj/plan", json=updated_plan)
        assert r_put.status_code == 200
        assert r_put.json()["transitions"][0]["notes"] == "Updated via PUT"

        # Snapshot exact disk bytes BEFORE invalid requests
        before_bytes = paths.mix_plan_json.read_bytes()

        # Case A: >2 fx_overlays + >6% stretch -> 422, disk untouched
        r_bad_patch = client.patch(
            "/api/projects/plan_proj/plan/transitions/0",
            json={
                "fx_overlays": ["filter_sweep", "riser_build", "reverb_wash"],
                "bpm_stretch_a_pct": 12.0,
            },
        )
        assert r_bad_patch.status_code == 422
        assert paths.mix_plan_json.read_bytes() == before_bytes

        # Case B: Overlapping middle track (t1 cue_out < prev cue_in + transition_bars) -> 422
        r_overlap = client.patch(
            "/api/projects/plan_proj/plan/transitions/1",
            json={"cue_out_bar": 3},
        )
        assert r_overlap.status_code == 422
        assert paths.mix_plan_json.read_bytes() == before_bytes

        # Case C: >2 consecutive identical base+FX combos -> 422 via PUT
        bad_combo_plan = client.get("/api/projects/plan_proj/plan").json()
        for tr in bad_combo_plan["transitions"]:
            tr["base_transition"] = "bass_swap"
            tr["fx_overlays"] = [{"fx_type": "filter_sweep", "params": {}}]
        r_bad_put = client.put("/api/projects/plan_proj/plan", json=bad_combo_plan)
        assert r_bad_put.status_code == 422
        assert paths.mix_plan_json.read_bytes() == before_bytes

        # Case D: Malformed JSON body -> 422, disk untouched
        r_malformed = client.put(
            "/api/projects/plan_proj/plan",
            content=b"{bad json",
            headers={"Content-Type": "application/json"},
        )
        assert r_malformed.status_code == 422
        assert paths.mix_plan_json.read_bytes() == before_bytes

        # Out-of-bounds index -> 404
        assert (
            client.patch("/api/projects/plan_proj/plan/transitions/99", json={"notes": "x"}).status_code
            == 404
        )


# ---------------------------------------------------------------------------
# 5. Preview Range 206 / 416 & Both Preview ID Formats
# ---------------------------------------------------------------------------


def test_preview_range_206_416_and_both_id_formats(tmp_path: Path) -> None:
    paths, _plan = _seed_project(tmp_path, "range_proj", num_tracks=2, with_previews=True)
    wav_size = (paths.previews_dir / "noi_01_02.wav").stat().st_size
    assert wav_size > 65536

    app = create_app(open_browser=False, projects_dir=tmp_path)
    with TestClient(app) as client:
        r_list = client.get("/api/projects/range_proj/previews")
        assert r_list.status_code == 200
        assert "noi_01_02" in r_list.text

        # Filename ID format with 64 KB range
        r_fn = client.get(
            "/api/projects/range_proj/previews/noi_01_02.wav/audio",
            headers={"Range": "bytes=0-65535"},
        )
        assert r_fn.status_code == 206
        assert r_fn.headers["content-range"] == f"bytes 0-65535/{wav_size}"
        assert r_fn.headers["accept-ranges"] == "bytes"
        assert len(r_fn.content) == 65536
        assert r_fn.content[:4] == b"RIFF"

        # Integer index ID format with 1 KB range
        r_idx = client.get(
            "/api/projects/range_proj/previews/0/audio",
            headers={"Range": "bytes=0-1023"},
        )
        assert r_idx.status_code == 206
        assert len(r_idx.content) == 1024
        assert r_idx.content[:4] == b"RIFF"

        # Suffix range bytes=-128
        r_suf = client.get(
            "/api/projects/range_proj/previews/0/audio",
            headers={"Range": "bytes=-128"},
        )
        assert r_suf.status_code == 206
        assert len(r_suf.content) == 128

        # Out-of-bounds range -> 416
        r_oob = client.get(
            "/api/projects/range_proj/previews/0/audio",
            headers={"Range": "bytes=999999999-"},
        )
        assert r_oob.status_code == 416
        assert r_oob.headers["content-range"] == f"bytes */{wav_size}"

        # Plot PNG & missing preview 404
        r_plot = client.get("/api/projects/range_proj/previews/0/plot")
        assert r_plot.status_code == 200
        assert r_plot.content.startswith(b"\x89PNG\r\n\x1a\n")
        assert client.get("/api/projects/range_proj/previews/noi_99_99.wav/audio").status_code == 404


# ---------------------------------------------------------------------------
# 6. Isolated Preview Re-Render & WS Event Replay / Unknown Job Close
# ---------------------------------------------------------------------------


def test_isolated_preview_rerender_and_ws_replay(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, _plan = _seed_project(tmp_path, "iso_proj", num_tracks=3, with_previews=True)
    p0_path = paths.previews_dir / "noi_01_02.wav"
    p1_path = paths.previews_dir / "noi_02_03.wav"
    before_p0_sha = _sha256_file(p0_path)
    before_p1_sha = _sha256_file(p1_path)

    def _stub_render_transition_preview(
        proj_paths: ProjectPaths,
        mix_plan: MixPlan,
        transition_index: int = 0,
        *,
        state: ProjectState | None = None,
        settings: DijaySettings | None = None,
        run_qc: bool = True,
    ) -> tuple[PreviewMetadata, TransitionQCResult | None]:
        stem = f"noi_{transition_index + 1:02d}_{transition_index + 2:02d}"
        out_wav = proj_paths.previews_dir / f"{stem}.wav"
        # Distinct frequency so SHA-256 changes cleanly for rendered transition only
        sf.write(str(out_wav), _synth_stereo_audio(duration_sec=2.0, freq_hz=220.0).T, SAMPLE_RATE, subtype="FLOAT")
        spec = mix_plan.transitions[transition_index]
        meta = PreviewMetadata(
            index=transition_index,
            track_a_id=spec.track_a_id,
            track_b_id=spec.track_b_id,
            duration_sec=2.0,
            transition_start_sec=0.5,
            transition_end_sec=1.5,
            downbeat_times_sec=[0.5, 1.0, 1.5],
            wav_path=f"previews/{stem}.wav",
        )
        atomic_write_json(proj_paths.previews_dir / f"{stem}.json", meta)
        qc = None
        if run_qc:
            qc = TransitionQCResult(
                index=transition_index,
                track_a_id=spec.track_a_id,
                track_b_id=spec.track_b_id,
                beat_offset_ms=0.8,
                bass_clash_db=-19.0,
                bass_swap_attenuation_db=35.0,
                vocal_clash_score=0.04,
                energy_dip_db=1.5,
                true_peak_dbtp=-2.2,
                passed=True,
                issues=[],
                preview_wav_path=f"previews/{stem}.wav",
                preview_meta_path=f"previews/{stem}.json",
                plot_path=f"previews/{stem}_plot.png",
            )
            atomic_write_json(proj_paths.previews_dir / f"{stem}_qc.json", qc)
        return meta, qc

    monkeypatch.setattr("dijay.api.routes.previews.render_transition_preview", _stub_render_transition_preview)

    app = create_app(open_browser=False, projects_dir=tmp_path)
    with TestClient(app) as client:
        r_post = client.post(
            "/api/projects/iso_proj/previews",
            json={"index": 0, "all_transitions": False, "run_qc": True},
        )
        assert r_post.status_code == 202
        job = r_post.json()
        job_id = job["job_id"]

        # Wait until background job completes BEFORE connecting to WS to verify replay buffer!
        for _ in range(50):
            st = client.get(f"/api/jobs/{job_id}").json()
            if st["status"] in {"completed", "failed"}:
                break
            time.sleep(0.05)
        assert st["status"] == "completed"

        replayed: list[dict[str, Any]] = []
        with client.websocket_connect(job["ws_url"]) as ws:
            while True:
                try:
                    replayed.append(ws.receive_json())
                except WebSocketDisconnect:
                    break
        assert len(replayed) >= 1
        assert replayed[-1]["status"] == "completed"

        # Sibling preview noi_02_03.wav MUST remain byte-identical
        assert _sha256_file(p0_path) != before_p0_sha
        assert _sha256_file(p1_path) == before_p1_sha

        # Unknown WS job closes cleanly without crashing server
        unknown_msgs: list[dict[str, Any]] = []
        with client.websocket_connect("/ws/jobs/unknown_job_does_not_exist") as ws_unk:
            while True:
                try:
                    unknown_msgs.append(ws_unk.receive_json())
                except WebSocketDisconnect as exc:
                    assert exc.code in {1000, 1008}
                    break
        assert unknown_msgs and unknown_msgs[0]["status"] == "not_found"
        assert client.get("/api/projects").status_code == 200


# ---------------------------------------------------------------------------
# 7. Export Auto-Render, Reference Upload, & Range Artifact Streaming
# ---------------------------------------------------------------------------


def test_export_endpoint_auto_renders_and_serves_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, _plan = _seed_project(tmp_path, "exp_proj", num_tracks=2, with_previews=False)
    assert not (paths.exports_dir / "mix_unmastered_f32.wav").exists()

    def _stub_render_full_mix(
        project: str | ProjectPaths,
        mix_plan: MixPlan | None = None,
        output: Path | None = None,
        *,
        settings: DijaySettings | None = None,
        state: ProjectState | None = None,
        chunk_sec: float = 30.0,
    ) -> dict[str, Any]:
        cfg = settings or DijaySettings(projects_dir=tmp_path)
        p_paths = project if isinstance(project, ProjectPaths) else cfg.get_project_paths(project)
        p_paths.exports_dir.mkdir(parents=True, exist_ok=True)
        out_wav = output or (p_paths.exports_dir / "mix_unmastered_f32.wav")
        mix_audio = _synth_stereo_audio(duration_sec=6.0, freq_hz=110.0)
        sf.write(str(out_wav), mix_audio.T, SAMPLE_RATE, subtype="FLOAT")
        timeline = [
            {"index": 0, "track_id": "t0", "title": "Track 1", "start_sec": 0.0, "end_sec": 3.0},
            {"index": 1, "track_id": "t1", "title": "Track 2", "start_sec": 3.0, "end_sec": 6.0},
        ]
        atomic_write_json(p_paths.exports_dir / "mix_timeline.json", timeline)
        return {"output_wav": str(out_wav), "timeline": timeline}

    monkeypatch.setattr("dijay.api.routes.export.render_full_mix", _stub_render_full_mix)

    app = create_app(open_browser=False, projects_dir=tmp_path)
    with TestClient(app) as client:
        # Reference upload + validation checks
        ref_wav = tmp_path / "ref.wav"
        sf.write(str(ref_wav), _synth_stereo_audio(duration_sec=1.0).T, SAMPLE_RATE, subtype="FLOAT")
        with ref_wav.open("rb") as fh:
            r_ref = client.post(
                "/api/projects/exp_proj/export/reference",
                files={"file": ("ref.wav", fh, "audio/wav")},
            )
        assert r_ref.status_code == 201
        assert r_ref.json()["reference_path"] == "references/ref.wav"

        # Invalid blend -> 422; path traversal in reference -> 403
        assert (
            client.post(
                "/api/projects/exp_proj/export",
                json={"profile": "youtube", "blend": 0.95},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/projects/exp_proj/export",
                json={"profile": "youtube", "reference": "../../etc/passwd"},
            ).status_code
            == 403
        )

        # Trigger YouTube export -> auto-renders mix_unmastered_f32.wav then runs real master_and_export
        r_exp = client.post(
            "/api/projects/exp_proj/export",
            json={"profile": "youtube", "ab": True, "mp3": False},
        )
        assert r_exp.status_code == 202
        job = r_exp.json()

        events: list[dict[str, Any]] = []
        with client.websocket_connect(job["ws_url"]) as ws:
            while True:
                try:
                    ev = ws.receive_json()
                except WebSocketDisconnect:
                    break
                events.append(ev)
                if ev.get("status") in {"completed", "failed"}:
                    break
        assert events[-1]["status"] == "completed"

        for expected_name in (
            "mix_unmastered_f32.wav",
            "set_final_pa.wav",
            "set_final_archive.flac",
            "set_final.cue",
            "tracklist.txt",
            "ab_pre_master_12lufs.wav",
            "ab_post_master_12lufs.wav",
            "export_manifest.json",
        ):
            assert (paths.exports_dir / expected_name).is_file(), f"Missing {expected_name}"

        r_status = client.get("/api/projects/exp_proj/export")
        assert r_status.status_code == 200
        status_json = r_status.json()
        assert status_json["manifest"]["profile"] == "youtube"
        assert -14.8 <= status_json["manifest"]["integrated_lufs"] <= -13.2
        assert status_json["manifest"]["true_peak_dbtp"] <= -0.95
        assert "Track 1" in (status_json["tracklist_text"] or "")

        # Range 206 streaming on exported WAV & traversal rejection
        r_dl = client.get(
            "/api/projects/exp_proj/exports/set_final_pa.wav",
            headers={"Range": "bytes=0-2047"},
        )
        assert r_dl.status_code == 206
        assert len(r_dl.content) == 2048
        assert r_dl.content[:4] == b"RIFF"

        assert client.get("/api/projects/exp_proj/exports/..%2Fproject.json").status_code in {400, 403, 404}


# ---------------------------------------------------------------------------
# 8. CLI `dijay serve --help` & `DIJAY_OPEN_BROWSER=0` Suppression
# ---------------------------------------------------------------------------


def test_cli_serve_help_and_browser_suppression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    runner = CliRunner()
    res = runner.invoke(cli_app, ["serve", "--help"])
    assert res.exit_code == 0
    for flag in ("--host", "--port", "--open-browser", "--no-open-browser", "--projects-dir"):
        assert flag in res.stdout

    opened_urls: list[str] = []
    monkeypatch.setattr("dijay.api.server.webbrowser.open", lambda url: opened_urls.append(url) or True)

    # DIJAY_OPEN_BROWSER=0 suppresses browser launch even when open_browser=True
    monkeypatch.setenv("DIJAY_OPEN_BROWSER", "0")
    app_env_off = create_app(open_browser=True, projects_dir=tmp_path)
    with TestClient(app_env_off):
        time.sleep(0.6)
    assert opened_urls == []

    # Explicit open_browser=False suppresses browser launch even when env=1
    monkeypatch.setenv("DIJAY_OPEN_BROWSER", "1")
    app_flag_off = create_app(open_browser=False, projects_dir=tmp_path)
    with TestClient(app_flag_off):
        time.sleep(0.6)
    assert opened_urls == []


def test_cli_serve_default_port_and_free_port() -> None:
    import socket
    import subprocess
    import sys

    from dijay.cli import DEFAULT_SERVE_PORT, _find_pids_on_port, _free_port

    assert DEFAULT_SERVE_PORT == 8311

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    holder = subprocess.Popen(
        [
            sys.executable,
            "-c",
            (
                "import socket, time; "
                "s = socket.socket(); "
                "s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1); "
                f"s.bind(('127.0.0.1', {port})); "
                "s.listen(1); "
                "print('READY', flush=True); "
                "time.sleep(30)"
            ),
        ],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert holder.stdout is not None
        assert holder.stdout.readline().strip() == "READY"
        assert holder.pid in _find_pids_on_port(port)

        killed = _free_port(port, timeout_s=3.0)
        assert holder.pid in killed
        holder.wait(timeout=3.0)
        assert _find_pids_on_port(port) == []
    finally:
        if holder.poll() is None:
            holder.kill()
            holder.wait(timeout=2.0)


# ---------------------------------------------------------------------------
# 9. Jobs (enhance / analyze / tracks) & Plan Generate / Reorder / R3 Report
# ---------------------------------------------------------------------------


def test_jobs_enhance_analyze_tracks_and_plan_generate_reorder(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    paths, _plan = _seed_project(tmp_path, "jobs_proj", num_tracks=3, with_previews=False)

    # Local wav source for POST /tracks
    extra_wav = tmp_path / "extra_track.wav"
    sf.write(str(extra_wav), _synth_stereo_audio(duration_sec=2.0, freq_hz=150.0).T, SAMPLE_RATE, subtype="FLOAT")

    def _stub_enhance(project: str, **kwargs: Any) -> ProjectState:
        from dijay.models import load_project

        p = DijaySettings(projects_dir=tmp_path).get_project_paths(project)
        return load_project(p.project_json)

    def _stub_analyze(project: str, **kwargs: Any) -> dict[str, TrackDossier]:
        return {"t0": _make_dossier("t0", "Track 1")}

    monkeypatch.setattr("dijay.api.routes.gpu_jobs.run_enhance_pipeline", _stub_enhance)
    monkeypatch.setattr("dijay.api.routes.gpu_jobs.analyze_project", _stub_analyze)

    app = create_app(open_browser=False, projects_dir=tmp_path)
    with TestClient(app) as client:
        # Unknown job -> 404
        assert client.get("/api/jobs/nonexistent_job").status_code == 404

        # Vast SSH without vast_host -> 422
        r_no_host = client.post(
            "/api/projects/jobs_proj/jobs/enhance",
            json={"mode": "vast_ssh", "preset": "pro_hybrid"},
        )
        assert r_no_host.status_code == 422

        # Local CPU enhance + analyze -> 202 + WS complete
        r_enh = client.post(
            "/api/projects/jobs_proj/jobs/enhance",
            json={"mode": "local_cpu", "preset": "fast_demucs", "run_analyze": True},
        )
        assert r_enh.status_code == 202
        enh_job = r_enh.json()
        with client.websocket_connect(enh_job["ws_url"]) as ws:
            evs = []
            while True:
                try:
                    ev = ws.receive_json()
                except WebSocketDisconnect:
                    break
                evs.append(ev)
                if ev.get("status") in {"completed", "failed"}:
                    break
        assert evs[-1]["status"] == "completed"

        # Standalone analyze job -> 202
        r_ana = client.post(
            "/api/projects/jobs_proj/jobs/analyze",
            json={"mode": "local_cpu"},
        )
        assert r_ana.status_code == 202

        # POST /tracks with local source -> 202 + WS complete
        r_trk = client.post(
            "/api/projects/jobs_proj/tracks",
            json={"sources": [str(extra_wav)], "audit": True, "decode": True},
        )
        assert r_trk.status_code == 202
        with client.websocket_connect(r_trk.json()["ws_url"]) as ws:
            trk_evs = []
            while True:
                try:
                    ev = ws.receive_json()
                except WebSocketDisconnect:
                    break
                trk_evs.append(ev)
                if ev.get("status") in {"completed", "failed"}:
                    break
        assert trk_evs[-1]["status"] == "completed"

        # Job listing contains submitted jobs
        r_jobs = client.get("/api/projects/jobs_proj/jobs")
        assert r_jobs.status_code == 200
        assert len(r_jobs.json()["jobs"]) >= 3

        # Reorder existing 3 analyzed tracks & verify plan/r3-report endpoints
        r_reord = client.post(
            "/api/projects/jobs_proj/plan/reorder",
            json={"track_order": ["t2", "t0", "t1"]},
        )
        assert r_reord.status_code == 200
        assert r_reord.json()["track_order"] == ["t2", "t0", "t1"]

        # Delete extra un-analyzed track so plan/generate runs cleanly on t0, t1, t2
        cur_tracks = client.get("/api/projects/jobs_proj/tracks").json()["tracks"]
        for t in cur_tracks:
            if t["track_id"] not in {"t0", "t1", "t2"}:
                client.delete(f"/api/projects/jobs_proj/tracks/{t['track_id']}")

        r_gen = client.post(
            "/api/projects/jobs_proj/plan/generate",
            json={"mode": "peak_party", "exclude_outliers": True, "mastering_profile": "pa_club"},
        )
        assert r_gen.status_code == 200
        assert len(r_gen.json()["track_order"]) == 3
        assert client.get("/api/projects/jobs_proj/r3-report").status_code == 200
        assert paths.r3_filter_report_json.is_file()


def test_vast_check_and_upscale_job_api(tmp_path: Path) -> None:
    from dijay.models import load_project

    paths, _ = _seed_project(tmp_path, "upscale_api_proj", num_tracks=1, with_plan=False, with_previews=False)
    # Mark seeded track t0 as lossless_verified to test automatic lossless detection & skip via API
    state = load_project(paths.project_json)
    assert state.tracks["t0"].audit is not None
    state.tracks["t0"].audit = state.tracks["t0"].audit.model_copy(
        update={
            "source_tier": SourceTier.LOSSLESS_VERIFIED,
            "needs_apollo": False,
            "codec": "flac",
            "spectral_cutoff_hz": 21600.0,
        }
    )
    save_project(paths.project_json, state)

    app = create_app(open_browser=False, projects_dir=tmp_path)
    with TestClient(app) as client:
        # 1. Vast check with no host -> available=False + reports local_device_label
        r_chk = client.post("/api/vast/check", json={"probe_ssh": False})
        assert r_chk.status_code == 200
        chk_data = r_chk.json()
        assert chk_data["available"] is False
        assert "local_device" in chk_data
        assert "local_device_label" in chk_data

        # 1b. External GPU check with provider ssh_command -> parses user/host/port cleanly
        r_ssh = client.post(
            "/api/vast/check",
            json={
                "ssh_command": "ssh -p 40374 ubuntu@gpu.example.com -L 8080:localhost:8080",
                "probe_ssh": False,
            },
        )
        assert r_ssh.status_code == 200
        ssh_data = r_ssh.json()
        assert ssh_data["available"] is True
        assert ssh_data["host"] == "gpu.example.com"
        assert ssh_data["port"] == 40374
        assert ssh_data["user"] == "ubuntu"

        # 1c. Invalid ssh_command -> returns available=False cleanly (no 500)
        r_bad = client.post(
            "/api/vast/check",
            json={"ssh_command": "ssh -p notaport root@host", "probe_ssh": False},
        )
        assert r_bad.status_code == 200
        bad_data = r_bad.json()
        assert bad_data["available"] is False
        assert "port" in bad_data["reason"].lower()

        # 2. Trigger upscale job on lossless seeded track -> completes & skips lossless
        r_up = client.post(
            "/api/projects/upscale_api_proj/jobs/upscale",
            json={"mode": "auto", "fallback_to_local": True, "force_apollo": False},
        )
        assert r_up.status_code == 202
        ws_url = r_up.json()["ws_url"]
        with client.websocket_connect(ws_url) as ws:
            evs = []
            while True:
                try:
                    ev = ws.receive_json()
                except WebSocketDisconnect:
                    break
                evs.append(ev)
                if ev.get("status") in {"completed", "failed"}:
                    break
        assert evs[-1]["status"] == "completed"
        result = evs[-1]["result"]
        assert result["skipped_lossless_tracks"] == ["t0"]
        assert result["upscaled_tracks"] == []


def test_live_deck_endpoint_and_spa_slug_routes(tmp_path: Path) -> None:
    paths, _ = _seed_project(tmp_path, "live_deck_proj", num_tracks=2, with_plan=True, with_previews=False)
    app = create_app(open_browser=False, projects_dir=tmp_path)

    with TestClient(app) as client:
        # 1. Before export, /live returns ready=False cleanly
        r_empty = client.get("/api/projects/live_deck_proj/live")
        assert r_empty.status_code == 200
        d_empty = r_empty.json()
        assert d_empty["project_name"] == "live_deck_proj"
        assert d_empty["ready"] is False
        assert d_empty["audio_url"] is None
        assert d_empty["timeline"] == []
        assert d_empty["reason"] and "chưa" not in d_empty["reason"].lower()

        # 2. Seed exported audio + mix_timeline.json
        wav = _synth_stereo_audio(duration_sec=2.0)
        sf.write(str(paths.exports_dir / "set_final_pa.wav"), wav.T, SAMPLE_RATE, subtype="PCM_16")
        sf.write(str(paths.exports_dir / "set_final_youtube.wav"), wav.T, SAMPLE_RATE, subtype="PCM_16")
        timeline_doc = {
            "project_name": "live_deck_proj",
            "sample_rate": SAMPLE_RATE,
            "duration_sec": 300.0,
            "wav_path": "projects/live_deck_proj/exports/mix_unmastered_f32.wav",
            "tracks": [
                {
                    "index": 0,
                    "track_id": "t0",
                    "title": "Track 0",
                    "bpm": 136.0,
                    "entry_sec": 0.0,
                    "solo_start_sec": 0.0,
                    "end_sec": 160.0,
                },
                {
                    "index": 1,
                    "track_id": "t1",
                    "title": "Track 1",
                    "bpm": 138.0,
                    "entry_sec": 152.0,
                    "solo_start_sec": 162.0,
                    "end_sec": 300.0,
                },
            ],
        }
        atomic_write_json(paths.exports_dir / "mix_timeline.json", timeline_doc)

        r_live = client.get("/api/projects/live_deck_proj/live")
        assert r_live.status_code == 200
        d_live = r_live.json()
        assert d_live["ready"] is True
        assert d_live["audio_url"] == "/api/projects/live_deck_proj/exports/set_final_pa.wav"
        source_labels = [s["label"] for s in d_live["audio_sources"]]
        assert "Streaming / Video Master (WAV)" in source_labels
        assert all("youtube" not in lbl.lower() for lbl in source_labels)
        assert len(d_live["timeline"]) == 2
        assert d_live["timeline"][0]["deck"] == "A"
        assert d_live["timeline"][1]["deck"] == "B"
        assert d_live["timeline"][0]["camelot"] == "8A"
        assert len(d_live["transitions"]) == 1
        tr0 = d_live["transitions"][0]
        assert tr0["from_deck"] == "A"
        assert tr0["to_deck"] == "B"
        assert tr0["start_sec"] == 152.0
        assert tr0["end_sec"] == 162.0
        assert tr0["base_transition"] == "bass_swap"

        # 3. Verify SPA fallback for /slug and /slug/play
        r_slug = client.get("/live_deck_proj")
        assert r_slug.status_code == 200
        assert "text/html" in r_slug.headers.get("content-type", "")

        r_play = client.get("/live_deck_proj/play")
        assert r_play.status_code == 200
        assert "text/html" in r_play.headers.get("content-type", "")


# ---------------------------------------------------------------------------
# 10. R3 Generic Unsupported Source Error Sanitization
# ---------------------------------------------------------------------------


def test_tracks_unsupported_sources_return_422_without_platform_leak(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import yt_dlp

    _seed_project(tmp_path, "r3_err_proj", num_tracks=1, with_plan=False, with_previews=False)
    bad_local_txt = tmp_path / "notes.txt"
    bad_local_txt.write_text("not audio", encoding="utf-8")

    app = create_app(open_browser=False, projects_dir=tmp_path)
    with TestClient(app) as client:
        invalid_sources = [
            "https://open.spotify.com/track/123",
            "https://example.com/?ref=youtube.com",
            "https://soundcloud.com.attacker.test/track",
            "spotify.com/track/1",
            "not-a-url",
            str(tmp_path / "does_not_exist.wav"),
            str(bad_local_txt),
        ]
        for bad_src in invalid_sources:
            r = client.post(
                "/api/projects/r3_err_proj/tracks",
                json={"sources": [bad_src]},
            )
            assert r.status_code == 422, f"Expected 422 for {bad_src}, got {r.status_code}: {r.text}"
            detail = str(r.json().get("detail", ""))
            assert "source not supported" in detail.lower()
            assert "youtube" not in r.text.lower()
            assert "soundcloud" not in r.text.lower()

        # Upload with unsupported extension also uses generic "Source not supported" message
        r_up_bad = client.post(
            "/api/projects/r3_err_proj/tracks/upload",
            files=[("files", ("notes.txt", b"hello", "text/plain"))],
        )
        assert r_up_bad.status_code == 422
        assert "source not supported" in r_up_bad.json()["detail"].lower()
        assert "youtube" not in r_up_bad.text.lower()
        assert "soundcloud" not in r_up_bad.text.lower()

        # Valid URL that fails inside yt-dlp during background job emits sanitized WS error
        def _raise_ydl_err(*args: Any, **kwargs: Any) -> Any:
            raise yt_dlp.utils.DownloadError("ERROR: [youtube] YouTube/SoundCloud internal failure")

        monkeypatch.setattr("dijay.api.routes.tracks.ingest_source", _raise_ydl_err)
        r_job = client.post(
            "/api/projects/r3_err_proj/tracks",
            json={"sources": ["https://www.youtube.com/watch?v=dQw4w9WgXcQ"]},
        )
        assert r_job.status_code == 202
        ws_url = r_job.json()["ws_url"]
        events: list[dict[str, Any]] = []
        with client.websocket_connect(ws_url) as ws:
            while True:
                try:
                    ev = ws.receive_json()
                except WebSocketDisconnect:
                    break
                events.append(ev)
                if ev.get("status") in {"completed", "failed"}:
                    break
        assert events[-1]["status"] == "failed"
        err_msg = str(events[-1].get("error", ""))
        assert err_msg == "Source not supported"
        assert "youtube" not in err_msg.lower()
        assert "soundcloud" not in err_msg.lower()


def test_export_status_json_and_archive_mode_not_shadowed(tmp_path: Path) -> None:
    _seed_project(tmp_path, "exp_route_proj", num_tracks=2, with_plan=True, with_previews=False)
    app = create_app(open_browser=False, projects_dir=tmp_path)

    with TestClient(app) as client:
        r_status = client.get("/api/projects/exp_route_proj/export")
        assert r_status.status_code == 200
        assert "application/json" in r_status.headers.get("content-type", "").lower()
        payload = r_status.json()
        assert payload["project_name"] == "exp_route_proj"
        assert isinstance(payload["files"], list)

        r_zip = client.get("/api/projects/exp_route_proj/export?mode=lite")
        assert r_zip.status_code == 200
        assert "application/zip" in r_zip.headers.get("content-type", "").lower()
        assert r_zip.content[:2] == b"PK"

        r_arch = client.get("/api/projects/exp_route_proj/archive/export?mode=lite")
        assert r_arch.status_code == 200
        assert "application/zip" in r_arch.headers.get("content-type", "").lower()
        assert r_arch.content[:2] == b"PK"

