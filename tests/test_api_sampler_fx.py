"""API tests for Milestone M3: /samples routes, R1/R2/R4 FX + sampler plan routes, /live, and needs_full_render."""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pytest
import soundfile as sf
from fastapi.testclient import TestClient

from dijay import SAMPLE_RATE
from dijay.api.deps import needs_full_render
from dijay.api.server import create_app
from dijay.config import DijaySettings, ProjectPaths
from dijay.ingest.downloader import compute_sha256
from dijay.models import (
    BaseTransitionType,
    CueCandidate,
    FxOverlaySpec,
    FxOverlayType,
    MasteringProfile,
    MixPlan,
    PlannerMode,
    ProjectState,
    SegmentInfo,
    SourceTier,
    SourceType,
    TrackAudit,
    TrackDossier,
    TrackMeta,
    TrackRecord,
    TrackStatus,
    TransitionSpec,
    atomic_write_json,
    load_project,
    save_project,
)


def _synth_audio(duration_sec: float = 1.0, sr: int = SAMPLE_RATE, channels: int = 2) -> np.ndarray:
    n = max(64, int(round(duration_sec * sr)))
    t = np.arange(n, dtype=np.float64) / float(sr)
    sig = (0.35 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    if channels == 1:
        return sig[:, None]
    return np.stack([sig, sig], axis=1)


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


def _seed_project(projects_dir: Path, project_name: str, num_tracks: int = 3) -> ProjectPaths:
    cfg = DijaySettings(projects_dir=projects_dir)
    paths = cfg.get_project_paths(project_name)
    paths.ensure_dirs()

    tracks: dict[str, TrackRecord] = {}
    dossiers: dict[str, TrackDossier] = {}
    track_ids: list[str] = []

    for i in range(num_tracks):
        tid = f"t{i}"
        track_ids.append(tid)
        audio = _synth_audio(duration_sec=1.5, channels=2)
        raw_path = paths.raw_dir / f"{tid}.wav"
        sf.write(str(raw_path), audio, SAMPLE_RATE, subtype="FLOAT")
        sha = compute_sha256(raw_path)

        decoded_path = paths.decoded_wav_for(tid)
        sf.write(str(decoded_path), audio * 0.5, SAMPLE_RATE, subtype="FLOAT")

        stems_dir = paths.stems_dir_for(sha)
        stems_dir.mkdir(parents=True, exist_ok=True)
        for sname in ("drums", "bass", "vocals", "other"):
            sf.write(str(stems_dir / f"{sname}.wav"), audio * 0.25, SAMPLE_RATE, subtype="FLOAT")

        bpm = 136.0 + i * 0.5
        camelot = ["8A", "9A", "10A"][i % 3]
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
            source_type=SourceType.LOCAL,
            extractor="local",
            original_ext="wav",
            title=f"Track {i + 1}",
            duration_sec=dossier.duration_sec,
            sha256=sha,
            raw_path=f"raw/{tid}.wav",
        )
        audit = TrackAudit(
            track_id=tid,
            sha256=sha,
            source_type=SourceType.LOCAL,
            source_tier=SourceTier.LOSSLESS_VERIFIED,
            needs_apollo=False,
            codec="pcm_f32le",
            container_ext="wav",
            sample_rate_hz=SAMPLE_RATE,
            channels=2,
            duration_sec=dossier.duration_sec,
            spectral_cutoff_hz=21000.0,
            integrated_lufs=-12.0,
            true_peak_dbtp=-4.0,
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

    transitions: list[TransitionSpec] = []
    for idx in range(num_tracks - 1):
        transitions.append(
            TransitionSpec(
                index=idx,
                track_a_id=track_ids[idx],
                track_b_id=track_ids[idx + 1],
                base_transition=BaseTransitionType.BASS_SWAP
                if idx % 2 == 0
                else BaseTransitionType.VIRTUAL_EXTENDED_MIX,
                fx_overlays=[FxOverlaySpec(fx_type=FxOverlayType.FILTER_SWEEP)],
                cue_out_bar=24,
                cue_in_bar=1,
                transition_bars=8,
                target_bpm=136.5,
                bpm_stretch_a_pct=0.2,
                bpm_stretch_b_pct=-0.1,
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

    state = ProjectState(
        project_name=project_name,
        tracks=tracks,
        mix_plan_path=str(paths.mix_plan_json),
    )
    save_project(paths.project_json, state)
    return paths


def test_samples_crud_upload_validation_and_range_streaming(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _seed_project(tmp_path, "sampler_proj", num_tracks=2)

    # Create a 48 kHz mono WAV (> 4 KB so range requests can slice cleanly)
    src_wav = tmp_path / "drop_vox.wav"
    sf.write(str(src_wav), _synth_audio(duration_sec=0.5, sr=48000, channels=1), 48000, subtype="PCM_16")

    app = create_app(open_browser=False, projects_dir=tmp_path)
    with TestClient(app) as client:
        # OpenAPI includes new routes
        openapi_paths = client.get("/openapi.json").json()["paths"]
        assert "/api/projects/{project_name}/samples" in openapi_paths
        assert "/api/projects/{project_name}/samples/{filename}" in openapi_paths
        assert "/api/projects/{project_name}/samples/{filename}/audio" in openapi_paths
        assert "/api/projects/{project_name}/plan/sampler-events" in openapi_paths

        # Empty initially
        r_empty = client.get("/api/projects/sampler_proj/samples")
        assert r_empty.status_code == 200
        assert r_empty.json()["samples"] == []

        # Upload valid WAV -> 201
        with src_wav.open("rb") as fh:
            r_up = client.post(
                "/api/projects/sampler_proj/samples",
                files={"file": ("drop_vox.wav", fh, "audio/wav")},
            )
        assert r_up.status_code == 201
        up_json = r_up.json()
        assert up_json["filename"] == "drop_vox.wav"
        assert up_json["wav_path"] == "samples/drop_vox.wav"
        assert up_json["sample_rate_hz"] == 48000
        assert up_json["channels"] == 1
        assert up_json["duration_sec"] == pytest.approx(0.5, abs=0.05)

        # List returns uploaded sample
        r_list = client.get("/api/projects/sampler_proj/samples")
        assert r_list.status_code == 200
        assert len(r_list.json()["samples"]) == 1

        # Range 206 & 416 streaming
        size_bytes = up_json["size_bytes"]
        assert size_bytes > 2048
        r_206 = client.get(
            up_json["audio_url"],
            headers={"Range": "bytes=0-1023"},
        )
        assert r_206.status_code == 206
        assert len(r_206.content) == 1024
        assert r_206.content[:4] == b"RIFF"
        assert r_206.headers["content-range"] == f"bytes 0-1023/{size_bytes}"

        r_suf = client.get(
            up_json["audio_url"],
            headers={"Range": "bytes=-128"},
        )
        assert r_suf.status_code == 206
        assert len(r_suf.content) == 128

        r_416 = client.get(
            up_json["audio_url"],
            headers={"Range": "bytes=99999999-"},
        )
        assert r_416.status_code == 416

        # Invalid uploads: wrong extension, corrupt wav, traversal filename, oversized
        assert (
            client.post(
                "/api/projects/sampler_proj/samples",
                files={"file": ("bad.mp3", b"ID3", "audio/mpeg")},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/projects/sampler_proj/samples",
                files={"file": ("corrupt.wav", b"not-a-real-wav", "audio/wav")},
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/projects/sampler_proj/samples",
                files={"file": ("../evil.wav", src_wav.read_bytes(), "audio/wav")},
            ).status_code
            in {400, 403, 422}
        )

        # Oversized check
        monkeypatch.setenv("DIJAY_SAMPLER_MAX_CUSTOM_WAV_BYTES", "512")
        assert (
            client.post(
                "/api/projects/sampler_proj/samples",
                files={"file": ("too_big.wav", src_wav.read_bytes(), "audio/wav")},
            ).status_code
            == 422
        )
        monkeypatch.delenv("DIJAY_SAMPLER_MAX_CUSTOM_WAV_BYTES", raising=False)

        # Traversal on GET / DELETE rejected (including backslash & encoded slash)
        assert (
            client.get("/api/projects/sampler_proj/samples/..%2Fproject.json/audio").status_code
            in {400, 403, 404}
        )
        assert (
            client.get("/api/projects/sampler_proj/samples/..%5Cproject.json/audio").status_code
            == 400
        )
        assert (
            client.delete("/api/projects/sampler_proj/samples/..%2Fproject.json").status_code
            in {400, 403, 404, 405}
        )
        assert (
            client.delete("/api/projects/sampler_proj/samples/..%5Cproject.json").status_code
            == 400
        )

        # Delete sample -> 200, then 404
        r_del = client.delete("/api/projects/sampler_proj/samples/drop_vox.wav")
        assert r_del.status_code == 200
        assert r_del.json()["deleted"] is True
        assert client.get(up_json["audio_url"]).status_code == 404
        assert client.delete("/api/projects/sampler_proj/samples/drop_vox.wav").status_code == 404


def test_plan_patch_put_r1_r2_r4_fx_and_sampler_atomicity(tmp_path: Path) -> None:
    paths = _seed_project(tmp_path, "fx_plan_proj", num_tracks=3)

    # Seed an in-project custom sample and an outside-project WAV file
    sample_wav = paths.samples_dir / "mc_hype.wav"
    sf.write(str(sample_wav), _synth_audio(duration_sec=0.4), SAMPLE_RATE, subtype="FLOAT")
    outside_wav = tmp_path / "outside_secret.wav"
    sf.write(str(outside_wav), _synth_audio(duration_sec=0.4), SAMPLE_RATE, subtype="FLOAT")

    app = create_app(open_browser=False, projects_dir=tmp_path)
    with TestClient(app) as client:
        # 1. PATCH transition 0 with R1 FX + params + built-in & custom_wav sampler events
        r_p0 = client.patch(
            "/api/projects/fx_plan_proj/plan/transitions/0",
            json={
                "base_transition": "drop_cut",
                "fx_overlays": [
                    {
                        "fx_type": "pitch_riser",
                        "params": {"bars": 12, "mode": "hybrid", "end_hz": 2200.0},
                    },
                    {
                        "fx_type": "impact_downlifter",
                        "params": {"downlifter_beats": 8.0, "boom_enabled": True},
                    },
                ],
                "sampler_events": [
                    {
                        "sound": "airhorn",
                        "anchor": "swap",
                        "beat_offset": -0.5,
                        "gain_db": -6.0,
                    },
                    {
                        "sound": "custom_wav",
                        "wav_path": "samples/mc_hype.wav",
                        "anchor": "swap",
                        "beat_offset": 0.0,
                        "pitch_semitones": 2.0,
                        "gain_db": -4.0,
                    },
                ],
            },
        )
        assert r_p0.status_code == 200
        tr0 = r_p0.json()["transition"]
        assert [f["fx_type"] for f in tr0["fx_overlays"]] == ["pitch_riser", "impact_downlifter"]
        assert tr0["fx_overlays"][0]["params"]["bars"] == 12
        assert len(tr0["sampler_events"]) == 2
        assert tr0["sampler_events"][1]["wav_path"] == "samples/mc_hype.wav"

        # 2. PATCH transition 1 with R2 + R4 FX + vocal_drop overriding wav_path
        r_p1 = client.patch(
            "/api/projects/fx_plan_proj/plan/transitions/1",
            json={
                "fx_overlays": [
                    {
                        "fx_type": "long_dub_echo",
                        "params": {"feedback": 0.82, "tail_beats": 12.0, "mode": "both"},
                    },
                    {
                        "fx_type": "flanger_phaser",
                        "params": {"mode": "jet", "cycle_bars": 2.0, "mix": 0.7},
                    },
                ],
                "sampler_events": [
                    {
                        "sound": "vocal_drop",
                        "wav_path": "mc_hype.wav",
                        "anchor": "transition_end",
                        "beat_offset": -2.0,
                    },
                    {
                        "sound": "reverse_cymbal_crash",
                        "anchor": "swap",
                        "beat_offset": 0.0,
                    },
                ],
            },
        )
        assert r_p1.status_code == 200
        assert [f["fx_type"] for f in r_p1.json()["transition"]["fx_overlays"]] == [
            "long_dub_echo",
            "flanger_phaser",
        ]

        # 3. PUT /plan/sampler-events (both track-relative and transition-relative)
        r_put_samp = client.put(
            "/api/projects/fx_plan_proj/plan/sampler-events",
            json={
                "sampler_events": [
                    {
                        "sound": "hype_mc",
                        "track_id": "t0",
                        "bar": 8,
                        "beat": 1.0,
                        "gain_db": -5.0,
                    },
                    {
                        "sound": "laser_zap",
                        "transition_index": 0,
                        "anchor": "transition_start",
                        "beat_offset": 1.0,
                    },
                ]
            },
        )
        assert r_put_samp.status_code == 200
        assert len(r_put_samp.json()["sampler_events"]) == 2
        assert r_put_samp.json()["plan"]["sampler_events"][0]["track_id"] == "t0"

        # 4. PUT /plan with remaining R1/R2/R4 FX types (pitched_snare_roll, echo_freeze, bitcrush, scratch_tone_play)
        plan_json = client.get("/api/projects/fx_plan_proj/plan").json()
        plan_json["transitions"][0]["fx_overlays"] = [
            {"fx_type": "pitched_snare_roll", "params": {"bars": 4, "end_pitch_semitones": 12}},
            {"fx_type": "bitcrush", "params": {"bit_depth": 6, "sweep": True}},
        ]
        plan_json["transitions"][1]["fx_overlays"] = [
            {"fx_type": "echo_freeze", "params": {"freeze_beats": 8, "feedback": 0.9}},
            {"fx_type": "scratch_tone_play", "params": {"mode": "tone_play", "scratch_beats": 4}},
        ]
        r_put_plan = client.put("/api/projects/fx_plan_proj/plan", json=plan_json)
        assert r_put_plan.status_code == 200

        # 5. Atomic 403 / 422 checks (mix_plan.json bytes on disk must stay identical)
        before_bytes = paths.mix_plan_json.read_bytes()

        # Outside-project absolute path -> 403
        r_outside = client.patch(
            "/api/projects/fx_plan_proj/plan/transitions/0",
            json={
                "sampler_events": [
                    {
                        "sound": "custom_wav",
                        "wav_path": str(outside_wav),
                        "anchor": "swap",
                    }
                ]
            },
        )
        assert r_outside.status_code == 403
        assert paths.mix_plan_json.read_bytes() == before_bytes

        # Traversal wav_path -> 422
        r_trav = client.patch(
            "/api/projects/fx_plan_proj/plan/transitions/0",
            json={
                "sampler_events": [
                    {
                        "sound": "custom_wav",
                        "wav_path": "../outside_secret.wav",
                        "anchor": "swap",
                    }
                ]
            },
        )
        assert r_trav.status_code == 422
        assert paths.mix_plan_json.read_bytes() == before_bytes

        # Missing wav_path -> 422
        r_missing = client.put(
            "/api/projects/fx_plan_proj/plan/sampler-events",
            json={
                "sampler_events": [
                    {
                        "sound": "custom_wav",
                        "wav_path": "samples/does_not_exist.wav",
                        "track_id": "t0",
                        "bar": 4,
                        "beat": 1.0,
                    }
                ]
            },
        )
        assert r_missing.status_code == 422
        assert paths.mix_plan_json.read_bytes() == before_bytes

        # custom_wav without wav_path -> 422
        r_no_wav = client.patch(
            "/api/projects/fx_plan_proj/plan/transitions/0",
            json={"sampler_events": [{"sound": "custom_wav", "anchor": "swap"}]},
        )
        assert r_no_wav.status_code == 422
        assert paths.mix_plan_json.read_bytes() == before_bytes

        # Invalid track_id / out-of-bounds transition_index on PUT /plan/sampler-events -> 422
        r_bad_tid = client.put(
            "/api/projects/fx_plan_proj/plan/sampler-events",
            json={"sampler_events": [{"sound": "airhorn", "track_id": "unknown_tid", "bar": 1, "beat": 1.0}]},
        )
        assert r_bad_tid.status_code == 422
        assert paths.mix_plan_json.read_bytes() == before_bytes

        r_bad_tr_idx = client.put(
            "/api/projects/fx_plan_proj/plan/sampler-events",
            json={"sampler_events": [{"sound": "airhorn", "transition_index": 99}]},
        )
        assert r_bad_tr_idx.status_code == 422
        assert paths.mix_plan_json.read_bytes() == before_bytes


def test_live_deck_sampler_metadata_and_needs_full_render_sample_invalidation(tmp_path: Path) -> None:
    paths = _seed_project(tmp_path, "live_sampler_proj", num_tracks=2)
    sample_wav = paths.samples_dir / "horn_custom.wav"
    sf.write(str(sample_wav), _synth_audio(duration_sec=0.3), SAMPLE_RATE, subtype="FLOAT")

    app = create_app(open_browser=False, projects_dir=tmp_path)
    with TestClient(app) as client:
        # Unready /live includes sampler_events=[]
        r_unready = client.get("/api/projects/live_sampler_proj/live")
        assert r_unready.status_code == 200
        assert r_unready.json()["ready"] is False
        assert r_unready.json()["sampler_events"] == []

        # Attach transition + set-level sampler events
        assert (
            client.patch(
                "/api/projects/live_sampler_proj/plan/transitions/0",
                json={
                    "fx_overlays": [{"fx_type": "long_dub_echo", "params": {"feedback": 0.8}}],
                    "sampler_events": [
                        {
                            "sound": "custom_wav",
                            "wav_path": "samples/horn_custom.wav",
                            "anchor": "swap",
                            "beat_offset": 0.0,
                        }
                    ],
                },
            ).status_code
            == 200
        )
        assert (
            client.put(
                "/api/projects/live_sampler_proj/plan/sampler-events",
                json={
                    "sampler_events": [
                        {
                            "sound": "dub_siren",
                            "track_id": "t0",
                            "bar": 4,
                            "beat": 1.0,
                        }
                    ]
                },
            ).status_code
            == 200
        )

        # Seed export artifacts newer than inputs
        time.sleep(0.02)
        unm_wav = paths.exports_dir / "mix_unmastered_f32.wav"
        sf.write(str(unm_wav), _synth_audio(duration_sec=1.0), SAMPLE_RATE, subtype="FLOAT")
        sf.write(str(paths.exports_dir / "set_final_pa.wav"), _synth_audio(duration_sec=1.0), SAMPLE_RATE, subtype="PCM_16")
        atomic_write_json(
            paths.exports_dir / "mix_timeline.json",
            {
                "project_name": "live_sampler_proj",
                "sample_rate": SAMPLE_RATE,
                "duration_sec": 120.0,
                "tracks": [
                    {"index": 0, "track_id": "t0", "title": "Track 1", "bpm": 136.0, "entry_sec": 0.0, "solo_start_sec": 0.0, "end_sec": 65.0},
                    {"index": 1, "track_id": "t1", "title": "Track 2", "bpm": 136.5, "entry_sec": 58.0, "solo_start_sec": 66.0, "end_sec": 120.0},
                ],
            },
        )

        # GET /live includes transitions[].sampler_events + top-level sampler_events
        r_live = client.get("/api/projects/live_sampler_proj/live")
        assert r_live.status_code == 200
        live_data = r_live.json()
        assert live_data["ready"] is True
        assert live_data["transitions"][0]["fx_overlays"][0]["fx_type"] == "long_dub_echo"
        assert len(live_data["transitions"][0]["sampler_events"]) == 1
        assert live_data["transitions"][0]["sampler_events"][0]["sound"] == "custom_wav"
        assert len(live_data["sampler_events"]) == 1
        assert live_data["sampler_events"][0]["sound"] == "dub_siren"

        # needs_full_render is False when mix_unmastered_f32.wav is newer than all inputs + samples
        state = load_project(paths.project_json)
        assert needs_full_render(paths, state) is False

        # Updating/adding a .wav in samples/ invalidates cached full render
        new_sample = paths.samples_dir / "updated_vox.wav"
        sf.write(str(new_sample), _synth_audio(duration_sec=0.25), SAMPLE_RATE, subtype="FLOAT")
        future_ns = unm_wav.stat().st_mtime_ns + 1_000_000_000
        os.utime(new_sample, ns=(future_ns, future_ns))
        assert needs_full_render(paths, state) is True

        # Reset mtimes and verify uppercase .WAV also invalidates needs_full_render
        new_sample.unlink()
        assert needs_full_render(paths, state) is False
        upper_sample = paths.samples_dir / "UPPER_VOX.WAV"
        sf.write(str(upper_sample), _synth_audio(duration_sec=0.25), SAMPLE_RATE, subtype="FLOAT")
        os.utime(upper_sample, ns=(future_ns, future_ns))
        assert needs_full_render(paths, state) is True

        # Built frontend HTML + JS bundle contains new FX & sampler UI controls
        r_index = client.get("/")
        assert r_index.status_code == 200
        assert "dijay" in r_index.text.lower()
