"""Gate 3 unit and integration tests for dijay M3 (harmony, vocal_map, dossier, planner, MCP, CLI)."""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pytest
import soundfile as sf
from typer.testing import CliRunner

from dijay.analysis.dossier import _estimate_local_structure, analyze_project, build_track_dossier
from dijay.analysis.harmony import (
    analyze_track_harmony,
    camelot_compatibility_score,
    camelot_distance,
    key_to_camelot,
    parse_camelot,
)
from dijay.analysis.vocal_map import analyze_vocal_map, detect_quiet_gaps
from dijay.cli import app as cli_app
from dijay.config import DijaySettings
from dijay.ingest.audit import audit_track
from dijay.ingest.decoder import decode_track
from dijay.ingest.downloader import compute_sha256
from dijay.models import (
    BaseTransitionType,
    CueCandidate,
    FxOverlayType,
    MasteringProfile,
    MixPlan,
    PlannerMode,
    ProjectState,
    SegmentInfo,
    SourceTier,
    SourceType,
    TrackDossier,
    TrackMeta,
    TrackRecord,
    TrackStatus,
    TransitionSpec,
    WordTimestamp,
    atomic_write_json,
    load_project,
    save_project,
)
from dijay.planner.cue_selector import (
    check_pair_compatibility,
    choose_target_bpm,
    select_transition_spec,
)
from dijay.planner.sequencer import (
    _sequence_tracks,
    build_mix_plan,
    suggest_track_order,
    validate_mix_plan,
)
from tests.e2e import conftest as e2e_conftest
from tests.e2e import synth_audio


def _make_ingested_project(
    projects_dir: Path,
    project_name: str,
    specs: list[synth_audio.SyntheticTrackSpec],
    *,
    write_stems: bool = True,
) -> tuple[Path, dict[str, dict[str, Any]]]:
    settings = DijaySettings(projects_dir=projects_dir)
    paths = settings.get_project_paths(project_name)
    paths.ensure_dirs()

    records: dict[str, TrackRecord] = {}
    info: dict[str, dict[str, Any]] = {}

    for spec in specs:
        res = synth_audio.generate_synthetic_track(spec)
        raw_wav = paths.raw_dir / f"{spec.track_id}.wav"
        sf.write(str(raw_wav), res.mix.T, res.sample_rate, subtype="FLOAT")
        sha = compute_sha256(raw_wav)

        meta = TrackMeta(
            track_id=spec.track_id,
            source_url_or_path=str(raw_wav),
            source_type=SourceType.LOCAL,
            extractor="local_file",
            original_ext="wav",
            title=spec.track_id,
            duration_sec=res.duration_sec,
            sha256=sha,
            raw_path=f"raw/{spec.track_id}.wav",
        )
        audit = audit_track(paths=paths, meta=meta, settings=settings)
        audit = decode_track(paths=paths, meta=meta, audit=audit, settings=settings)

        if write_stems:
            stems_dir = paths.stems_dir_for(sha)
            stems_dir.mkdir(parents=True, exist_ok=True)
            for sname, sbuf in res.stems.items():
                sf.write(str(stems_dir / f"{sname}.wav"), sbuf.T, res.sample_rate, subtype="FLOAT")

        records[spec.track_id] = TrackRecord(
            track_id=spec.track_id,
            status=TrackStatus.DECODED,
            meta=meta,
            audit=audit,
        )
        info[spec.track_id] = {"track_id": spec.track_id, "sha256": sha, "result": res}

    save_project(paths.project_json, ProjectState(project_name=project_name, tracks=records))
    return paths.root, info


# ---------------------------------------------------------------------------
# Harmony & Camelot Wheel
# ---------------------------------------------------------------------------


def test_harmony_camelot_math_and_invalid_codes() -> None:
    assert parse_camelot("8A") == (8, "A")
    assert parse_camelot(" 12b ") == (12, "B")
    assert parse_camelot("99Z") is None
    assert parse_camelot("") is None

    assert key_to_camelot("A", "minor") == "8A"
    assert key_to_camelot("c", "major") == "8B"
    assert camelot_distance("8A", "8A") == 0
    assert camelot_distance("8A", "9A") == 1
    assert camelot_distance("8A", "8B") == 1
    assert camelot_distance("8A", "99Z") == 6

    assert camelot_compatibility_score("8A", "8A") == (1.0, "perfect_match")
    assert camelot_compatibility_score("8A", "9A") == (0.95, "adjacent_harmonic")
    assert camelot_compatibility_score("8A", "8B") == (0.90, "relative_major_minor")
    assert camelot_compatibility_score("8A", "10A") == (0.80, "energy_boost_plus2")
    assert camelot_compatibility_score("99Z", "8A") == (0.3, "unknown")


def test_harmony_essentia_silence_and_key_differentiation(tmp_path: Path) -> None:
    sil = synth_audio.generate_silence_track(tmp_path / "silence.wav", duration_sec=2.0)
    h_sil = analyze_track_harmony(sil, track_id="sil")
    assert h_sil["key_strength"] == 0.0
    assert parse_camelot(h_sil["camelot"]) is not None

    out_8a = synth_audio.write_synthetic_track(
        tmp_path / "t8a",
        synth_audio.SyntheticTrackSpec(track_id="t8a", bpm=134.0, bars=16, camelot="8A", seed=1),
        write_stems=False,
    )
    out_10a = synth_audio.write_synthetic_track(
        tmp_path / "t10a",
        synth_audio.SyntheticTrackSpec(track_id="t10a", bpm=134.0, bars=16, camelot="10A", seed=2),
        write_stems=False,
    )
    h_8a = analyze_track_harmony(out_8a["track_path"], track_id="t8a")
    h_10a = analyze_track_harmony(out_10a["track_path"], track_id="t10a")
    assert h_8a["camelot"] == "8A"
    assert h_10a["camelot"] == "10A"
    assert h_8a["key_strength"] > 0.2 and h_10a["key_strength"] > 0.2


# ---------------------------------------------------------------------------
# Vocal Activity Map & Dossier
# ---------------------------------------------------------------------------


def test_vocal_map_gaps_silence_and_quiet_separation(tmp_path: Path) -> None:
    sr = 44100
    n_4s = sr * 4
    t = np.arange(n_4s, dtype=np.float64) / sr
    tone = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)

    # Wall-to-wall vocal has zero >=150ms gaps
    wall = np.vstack([tone, tone])
    assert detect_quiet_gaps(wall, sr=sr, min_gap_ms=150.0) == []

    # Create a 220ms silent gap in the middle -> detected
    gapped = wall.copy()
    gapped[:, int(1.8 * sr) : int(2.05 * sr)] = 0.0
    gaps = detect_quiet_gaps(gapped, sr=sr, min_gap_ms=150.0)
    assert len(gaps) == 1
    assert gaps[0]["duration_sec"] >= 0.15

    # -90 dBFS vocal must be inactive and pure silence JSON must be finite
    amp_90 = 10.0 ** (-90.0 / 20.0)
    q90_wav = tmp_path / "q90.wav"
    sf.write(str(q90_wav), (np.vstack([tone, tone]) * (amp_90 / 0.25)).T, sr, subtype="FLOAT")
    vm_90 = analyze_vocal_map(
        vocals_wav=q90_wav,
        track_id="q90",
        beats=[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5],
        downbeats=[0.0, 2.0],
        duration_sec=4.0,
    )
    assert all(not b["is_vocal_active"] for b in vm_90["bars"])
    json.loads(json.dumps(vm_90), parse_constant=lambda c: (_ for _ in ()).throw(ValueError(c)))


def test_analyze_project_dossier_cues_utf8_and_cache(tmp_path: Path) -> None:
    projects_dir = tmp_path / "projects"
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="dos_a", bpm=136.0, bars=16, camelot="8A", seed=11),
    ]
    proj_dir, info = _make_ingested_project(projects_dir, "dos_proj", specs, write_stems=True)
    sha = info["dos_a"]["sha256"]
    res: synth_audio.SyntheticTrackResult = info["dos_a"]["result"]
    bar_dur = 4.0 * 60.0 / res.effective_bpm

    # Seed UTF-8 Vietnamese lyrics before analyze
    lyrics_path = proj_dir / "cache" / sha / "analysis" / "lyrics.json"
    atomic_write_json(
        lyrics_path,
        {
            "track_id": "dos_a",
            "language": "vi",
            "words": [
                {"word": "quẩy", "start_sec": 6 * bar_dur, "end_sec": 6 * bar_dur + 0.3, "bar": 7, "beat": 1, "confidence": 0.96},
                {"word": "lên", "start_sec": 12 * bar_dur, "end_sec": 12 * bar_dur + 0.3, "bar": 13, "beat": 2, "confidence": 0.98},
                {"word": "   ", "start_sec": 12 * bar_dur + 0.4, "end_sec": 12 * bar_dur + 0.5, "bar": 13, "beat": 3, "confidence": 0.5},
            ],
        },
    )

    dossiers = analyze_project("dos_proj", mode="local_cpu", projects_dir=projects_dir)
    dos = dossiers["dos_a"]
    dp = proj_dir / "cache" / sha / "analysis" / "dossier.json"
    assert dp.is_file() and dp.stat().st_size < 65536
    assert "\\u" not in dp.read_text(encoding="utf-8")

    # Active vs quiet bar vocal separation >= 20 dB
    vm = json.loads((proj_dir / "cache" / sha / "analysis" / "vocal_map.json").read_text(encoding="utf-8"))
    act = [b["vocal_rms_db"] for b in vm["bars"] if b["bar"] - 1 in set(res.vocal_active_bars)]
    qui = [b["vocal_rms_db"] for b in vm["bars"] if b["bar"] - 1 in set(res.vocal_quiet_bars)]
    assert min(act) - max(qui) >= 20.0

    assert dos.clean_entry_cues and not dos.clean_entry_cues[0].vocal_active
    assert dos.clean_exit_cues and not dos.clean_exit_cues[0].vocal_active
    assert any("lên" in c.trailing_words for c in dos.clean_exit_cues)
    assert all(w.strip() for c in dos.clean_exit_cues for w in c.trailing_words)

    # SHA-256 cache idempotency vs force=True
    hp = proj_dir / "cache" / sha / "analysis" / "harmony.json"
    h_mtime = hp.stat().st_mtime_ns
    analyze_project("dos_proj", mode="local_cpu", projects_dir=projects_dir)
    assert hp.stat().st_mtime_ns == h_mtime

    analyze_project("dos_proj", mode="local_cpu", force=True, projects_dir=projects_dir)
    assert hp.stat().st_mtime_ns > h_mtime


def test_dossier_all_vocal_fallback_and_2bar_bounds(tmp_path: Path) -> None:
    projects_dir = tmp_path / "projects"
    specs = [synth_audio.SyntheticTrackSpec(track_id="two_b", bpm=136.0, bars=2, camelot="8A", seed=5)]
    proj_dir, info = _make_ingested_project(projects_dir, "two_b_proj", specs, write_stems=True)
    sha = info["two_b"]["sha256"]
    # Overwrite vocals stem with continuous tone (all-vocal track)
    n = info["two_b"]["result"].num_samples
    t = np.arange(n, dtype=np.float64) / 44100.0
    loud = (0.25 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
    sf.write(str(proj_dir / "cache" / sha / "stems" / "vocals.wav"), np.vstack([loud, loud]).T, 44100, subtype="FLOAT")

    dossiers = analyze_project("two_b_proj", mode="local_cpu", projects_dir=projects_dir)
    dos = dossiers["two_b"]
    assert dos.clean_entry_cues and dos.clean_exit_cues
    for c in (*dos.clean_entry_cues, *dos.clean_exit_cues):
        assert 1 <= c.bar <= 2


# ---------------------------------------------------------------------------
# Cue Selector & Sequencer
# ---------------------------------------------------------------------------


def _dummy_dossier(
    tid: str,
    bpm: float,
    camelot: str = "8A",
    bars: int = 16,
    energy_avg_db: float = -14.0,
    with_hooks: bool = True,
) -> TrackDossier:
    bar_dur = 4.0 * 60.0 / bpm
    segs = [
        SegmentInfo(label="intro", start_sec=0.0, end_sec=4 * bar_dur, start_bar=1, end_bar=4, kick_bass_energy=0.35, vocal_density=0.0),
        SegmentInfo(label="verse", start_sec=4 * bar_dur, end_sec=8 * bar_dur, start_bar=5, end_bar=8, kick_bass_energy=0.55, vocal_density=0.9),
        SegmentInfo(label="drop", start_sec=8 * bar_dur, end_sec=12 * bar_dur, start_bar=9, end_bar=12, kick_bass_energy=0.95, vocal_density=0.0),
        SegmentInfo(label="outro", start_sec=12 * bar_dur, end_sec=bars * bar_dur, start_bar=13, end_bar=bars, kick_bass_energy=0.3, vocal_density=0.0),
    ]
    hooks = (
        [WordTimestamp(word="bay", start_sec=7 * bar_dur, end_sec=7 * bar_dur + 0.3, bar=8, beat=4, confidence=0.97)]
        if with_hooks
        else []
    )
    return TrackDossier(
        track_id=tid,
        title=tid,
        duration_sec=bars * bar_dur,
        bpm=bpm,
        raw_bpm=bpm,
        camelot=camelot,
        musical_key="A minor",
        key_strength=0.9,
        source_tier=SourceTier.LOSSLESS_VERIFIED,
        energy_avg_db=energy_avg_db,
        energy_peak_db=energy_avg_db + 6.0,
        segments=segs,
        clean_entry_cues=[
            CueCandidate(bar=1, time_sec=0.0, segment_label="intro", vocal_active=False, score=0.95, reason="intro"),
        ],
        clean_exit_cues=[
            CueCandidate(
                bar=9,
                time_sec=8 * bar_dur,
                segment_label="drop",
                vocal_active=False,
                trailing_words=["bay"] if with_hooks else [],
                trailing_word_bar=8 if with_hooks else None,
                trailing_word_beat=4 if with_hooks else None,
                score=0.93,
                reason="drop exit",
            ),
            CueCandidate(
                bar=13,
                time_sec=12 * bar_dur,
                segment_label="outro",
                vocal_active=False,
                trailing_words=["bay"] if with_hooks else [],
                trailing_word_bar=8 if with_hooks else None,
                trailing_word_beat=4 if with_hooks else None,
                score=0.94,
                reason="outro exit",
            ),
        ],
        hook_words=hooks,
    )


def test_cue_selector_compatibility_loop_roll_and_diversity() -> None:
    da = _dummy_dossier("a", 134.0, "8A")
    db = _dummy_dossier("b", 136.0, "9A")
    dc_bad_key = _dummy_dossier("c", 136.0, "99Z")
    d_far = _dummy_dossier("d", 95.0, "8A")

    comp_ok = check_pair_compatibility(da, db)
    assert comp_ok["compatible"] is True
    assert comp_ok["camelot_distance"] == 1
    assert comp_ok["vocal_clash_risk"] is False

    comp_99z = check_pair_compatibility(da, dc_bad_key)
    assert comp_99z["camelot_label"] == "unknown"
    assert comp_99z["camelot_score"] == 0.3

    comp_far = check_pair_compatibility(da, d_far)
    assert comp_far["compatible"] is False

    # Index 5 on _COMBO_PALETTE maps to (BASS_SWAP, LOOP_ROLL) and populates word anchor
    tr_lr = select_transition_spec(5, da, db)
    assert len(tr_lr.fx_overlays) == 1
    assert tr_lr.fx_overlays[0].fx_type == FxOverlayType.LOOP_ROLL
    assert tr_lr.fx_overlays[0].params["anchor_word"] == "bay"
    assert tr_lr.fx_overlays[0].params["subdivisions"] == [1.0, 0.5, 0.25, 0.125]

    # Diversity: even if prev_combos repeated twice, next transition avoids a 3rd repeat
    repeated = [("bass_swap", ("filter_sweep",)), ("bass_swap", ("filter_sweep",))]
    tr_div = select_transition_spec(0, da, db, prev_combos=repeated)
    assert (tr_div.base_transition.value, tuple(fx.fx_type.value for fx in tr_div.fx_overlays)) != repeated[0]


def test_sequencer_r3_clustering_6pct_guards_and_validation(tmp_path: Path) -> None:
    projects_dir = tmp_path / "projects"
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="c1", bpm=130.0, bars=16, camelot="8A", seed=1),
        synth_audio.SyntheticTrackSpec(track_id="c2", bpm=132.0, bars=16, camelot="9A", seed=2),
        synth_audio.SyntheticTrackSpec(track_id="c3", bpm=136.0, bars=16, camelot="10A", seed=3),
        synth_audio.SyntheticTrackSpec(track_id="c4", bpm=138.0, bars=16, camelot="10B", seed=4),
        synth_audio.SyntheticTrackSpec(track_id="out_slow", bpm=116.0, bars=16, camelot="8A", seed=5),
        synth_audio.SyntheticTrackSpec(track_id="out_fast", bpm=156.0, bars=16, camelot="8A", seed=6),
    ]
    proj_dir, _ = _make_ingested_project(projects_dir, "seq_r3", specs, write_stems=True)
    analyze_project("seq_r3", mode="local_cpu", projects_dir=projects_dir)

    plan = build_mix_plan("seq_r3", mode="peak_party", exclude_outliers=True, projects_dir=projects_dir)
    assert set(plan.track_order) == {"c1", "c2", "c3", "c4"}
    assert {ex.track_id for ex in plan.excluded_tracks} == {"out_slow", "out_fast"}
    assert (proj_dir / "r3_filter_report.json").is_file()
    assert (proj_dir / "r3_filter_report.md").is_file()
    assert (proj_dir / "mix_plan.json").is_file()

    # Rising BPM arc in peak_party
    dossiers = {
        tid: TrackDossier.model_validate_json(
            (proj_dir / "cache" / load_project(proj_dir / "project.json").tracks[tid].analysis_sha256 / "analysis" / "dossier.json").read_text(encoding="utf-8")
        )
        for tid in plan.track_order
    }
    assert dossiers[plan.track_order[-1]].bpm >= dossiers[plan.track_order[0]].bpm

    # Invalid mode raises cleanly without touching mix_plan.json
    with pytest.raises(ValueError, match="Invalid planner mode"):
        build_mix_plan("seq_r3", mode="bad_mode", projects_dir=projects_dir)

    # exclude_outliers=False still enforces <= 6.0% stretch
    with pytest.raises(ValueError, match="6.0%"):
        build_mix_plan("seq_r3", mode="peak_party", exclude_outliers=False, projects_dir=projects_dir)

    # Test validate_mix_plan rejection cases
    da = _dummy_dossier("a", 130.0, "8A")
    db = _dummy_dossier("b", 136.0, "9A")
    dc = _dummy_dossier("c", 138.0, "10A")
    dd = _dummy_dossier("d", 140.0, "11A")
    dmap = {"a": da, "b": db, "c": dc, "d": dd}

    # Allows cue_out_bar=13, transition_bars=8 on 16-bar tracks
    ok_plan = MixPlan(
        project_name="v",
        track_order=["a", "b"],
        transitions=[
            TransitionSpec(
                index=0,
                track_a_id="a",
                track_b_id="b",
                base_transition=BaseTransitionType.BASS_SWAP,
                cue_out_bar=13,
                cue_in_bar=1,
                transition_bars=8,
                target_bpm=133.0,
                bpm_stretch_a_pct=2.3,
                bpm_stretch_b_pct=-2.2,
            )
        ],
    )
    validate_mix_plan(ok_plan, dmap)

    # Rejects > 6% stretch
    bad_stretch = ok_plan.model_copy(
        update={
            "transitions": [
                ok_plan.transitions[0].model_copy(update={"target_bpm": 145.0, "bpm_stretch_a_pct": 11.5})
            ]
        }
    )
    with pytest.raises(ValueError, match="6.0%"):
        validate_mix_plan(bad_stretch, dmap)

    # Rejects OOB cue
    bad_cue = ok_plan.model_copy(
        update={"transitions": [ok_plan.transitions[0].model_copy(update={"cue_out_bar": 99})]}
    )
    with pytest.raises(ValueError, match="out of bounds"):
        validate_mix_plan(bad_cue, dmap)

    # Rejects overlapping middle transitions
    overlap_plan = MixPlan(
        project_name="ov",
        track_order=["a", "b", "c"],
        transitions=[
            TransitionSpec(index=0, track_a_id="a", track_b_id="b", base_transition=BaseTransitionType.BASS_SWAP, cue_out_bar=9, cue_in_bar=5, transition_bars=8, target_bpm=133.0),
            TransitionSpec(index=1, track_a_id="b", track_b_id="c", base_transition=BaseTransitionType.DROP_CUT, cue_out_bar=9, cue_in_bar=1, transition_bars=4, target_bpm=137.0),
        ],
    )
    with pytest.raises(ValueError, match="overlaps"):
        validate_mix_plan(overlap_plan, dmap)

    # Rejects > 2 consecutive identical combos
    rep_tr = [
        TransitionSpec(index=0, track_a_id="a", track_b_id="b", base_transition=BaseTransitionType.BASS_SWAP, fx_overlays=["filter_sweep"], cue_out_bar=11, cue_in_bar=1, transition_bars=4, target_bpm=133.0),
        TransitionSpec(index=1, track_a_id="b", track_b_id="c", base_transition=BaseTransitionType.BASS_SWAP, fx_overlays=["filter_sweep"], cue_out_bar=11, cue_in_bar=1, transition_bars=4, target_bpm=137.0),
        TransitionSpec(index=2, track_a_id="c", track_b_id="d", base_transition=BaseTransitionType.BASS_SWAP, fx_overlays=["filter_sweep"], cue_out_bar=11, cue_in_bar=1, transition_bars=4, target_bpm=139.0),
    ]
    with pytest.raises(ValueError, match="consecutive"):
        validate_mix_plan(MixPlan(project_name="rep", track_order=["a", "b", "c", "d"], transitions=rep_tr), dmap)


def test_sequencer_single_track_and_keep_outliers_bridgeable(tmp_path: Path) -> None:
    projects_dir = tmp_path / "projects"
    # Single track -> 0 transitions
    _make_ingested_project(
        projects_dir,
        "one_proj",
        [synth_audio.SyntheticTrackSpec(track_id="solo", bpm=136.0, bars=16, camelot="8A", seed=1)],
    )
    analyze_project("one_proj", mode="local_cpu", projects_dir=projects_dir)
    p_one = build_mix_plan("one_proj", projects_dir=projects_dir)
    assert p_one.track_order == ["solo"] and p_one.transitions == []

    # 128.5 -> 136 -> 144.4 bridgeable via harmonic mean under exclude_outliers=False
    t_mid, sa, sb, ok = choose_target_bpm(136.0, 144.4, 6.0)
    assert ok and abs(sa) <= 6.0 and abs(sb) <= 6.0 and 139.0 < t_mid < 141.0


# ---------------------------------------------------------------------------
# MCP Server (9 Tools, Stdout Safety, Stale Auto-Render, Resilience) & Config
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_dijay_mcp_json_and_all_9_tools_stdio(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    cfg_path = _REPO_ROOT / "dijay-mcp.json"
    assert cfg_path.is_file()
    cfg_json = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert "dijay-mcp" in cfg_json.get("mcpServers", {})

    projects_dir = tmp_path / "projects"
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="m_a", bpm=134.0, bars=32, camelot="8A", seed=10),
        synth_audio.SyntheticTrackSpec(track_id="m_b", bpm=136.0, bars=32, camelot="9A", seed=11),
        synth_audio.SyntheticTrackSpec(track_id="m_95", bpm=95.0, bars=32, camelot="8A", seed=12),
    ]
    proj_dir, _ = _make_ingested_project(projects_dir, "mcp_proj", specs, write_stems=True)
    analyze_project("mcp_proj", mode="local_cpu", projects_dir=projects_dir)

    env = {
        **os.environ,
        "DIJAY_PROJECTS_DIR": str(projects_dir),
        "DIJAY_OPEN_BROWSER": "0",
    }
    params = e2e_conftest.mcp_stdio_params(env)

    with e2e_conftest.DijayMCPClient(params, timeout=120.0) as client:
        for name in (
            "dijay_list_tracks",
            "dijay_get_track_dossier",
            "dijay_check_pair",
            "dijay_suggest_order",
            "dijay_set_mix_plan",
            "dijay_update_transition",
            "dijay_render_preview",
            "dijay_qc_transition",
            "dijay_render_master",
        ):
            t = client.require_tool(name)
            assert t.get("description")

        r_list = client.call_tool("dijay_list_tracks", {"project": "mcp_proj"})
        assert not r_list.is_error and r_list.data["track_count"] == 3

        r_dos = client.call_tool("dijay_get_track_dossier", {"project": "mcp_proj", "track_id": "m_a"})
        assert not r_dos.is_error and r_dos.data["camelot"] == "8A"

        r_pair = client.call_tool("dijay_check_pair", {"project": "mcp_proj", "track_a": "m_a", "track_b": "m_b"})
        assert not r_pair.is_error and r_pair.data["compatible"] is True

        # Non-mutating suggest_order excludes 95 BPM outlier without creating mix_plan.json
        r_ord = client.call_tool("dijay_suggest_order", {"project": "mcp_proj", "mode": "peak_party"})
        assert not r_ord.is_error
        assert set(r_ord.data["track_order"]) == {"m_a", "m_b"}
        assert not (proj_dir / "mix_plan.json").exists()

        # Invalid set_mix_plan (> 6% stretch) rejected atomically without writing mix_plan.json
        bad_plan = {
            "project_name": "mcp_proj",
            "mode": "peak_party",
            "track_order": ["m_a", "m_95"],
            "transitions": [
                {
                    "index": 0,
                    "track_a_id": "m_a",
                    "track_b_id": "m_95",
                    "base_transition": "bass_swap",
                    "fx_overlays": [],
                    "cue_out_bar": 21,
                    "cue_in_bar": 1,
                    "transition_bars": 8,
                    "target_bpm": 134.0,
                }
            ],
        }
        assert client.call_tool("dijay_set_mix_plan", {"project": "mcp_proj", "plan": bad_plan}).is_error
        assert not (proj_dir / "mix_plan.json").exists()

        # Valid set_mix_plan persists
        r_set = client.call_tool("dijay_set_mix_plan", {"project": "mcp_proj", "plan": r_ord.data})
        assert not r_set.is_error and (proj_dir / "mix_plan.json").is_file()

        # Update transition & OOB index rejection
        assert client.call_tool("dijay_update_transition", {"project": "mcp_proj", "index": 99, "base_transition": "drop_cut"}).is_error
        r_upd = client.call_tool(
            "dijay_update_transition",
            {
                "project": "mcp_proj",
                "index": 0,
                "base_transition": "bass_swap",
                "fx_overlays": ["filter_sweep"],
                "cue_out_bar": 17,
                "cue_in_bar": 1,
                "transition_bars": 4,
            },
        )
        assert not r_upd.is_error

        r_prev = client.call_tool("dijay_render_preview", {"project": "mcp_proj", "index": 0})
        assert not r_prev.is_error and (proj_dir / "previews" / "noi_01_02.wav").is_file()

        r_qc = client.call_tool("dijay_qc_transition", {"project": "mcp_proj", "index": 0})
        assert not r_qc.is_error and r_qc.data["passed"] is True

        # dijay_render_master auto-renders mix_unmastered_f32.wav when missing
        r_mast1 = client.call_tool("dijay_render_master", {"project": "mcp_proj", "profile": "pa_club"})
        assert not r_mast1.is_error
        unm_wav = proj_dir / "exports" / "mix_unmastered_f32.wav"
        assert unm_wav.is_file() and (proj_dir / "exports" / "set_final_pa.wav").is_file()
        m1 = unm_wav.stat().st_mtime_ns

        # Update mix_plan.json -> dijay_render_master detects staleness and re-renders full mix
        time.sleep(0.02)
        assert not client.call_tool(
            "dijay_update_transition",
            {"project": "mcp_proj", "index": 0, "cue_out_shift_bars": 4},
        ).is_error
        r_mast2 = client.call_tool("dijay_render_master", {"project": "mcp_proj", "profile": "youtube"})
        assert not r_mast2.is_error
        assert unm_wav.stat().st_mtime_ns > m1

        # Unknown tool / missing project / missing track
        assert client.call_tool("dijay_unknown", {}).is_error
        assert client.call_tool("dijay_list_tracks", {"project": "nope"}).is_error
        assert client.call_tool("dijay_get_track_dossier", {"project": "mcp_proj", "track_id": "nope"}).is_error


# ---------------------------------------------------------------------------
# CLI Parity & Clean Error Handling
# ---------------------------------------------------------------------------


@pytest.mark.slow
def test_cli_analyze_plan_preview_render_flags_and_clean_errors(tmp_path: Path) -> None:
    runner = CliRunner()
    help_res = runner.invoke(cli_app, ["--help"])
    assert help_res.exit_code == 0
    for cmd in ("init", "add", "audit", "enhance", "analyze", "plan", "preview", "render", "master", "serve"):
        assert cmd in help_res.stdout

    projects_dir = tmp_path / "projects"
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="cl_1", bpm=132.0, bars=16, camelot="8A", seed=21),
        synth_audio.SyntheticTrackSpec(track_id="cl_2", bpm=134.0, bars=16, camelot="9A", seed=22),
    ]
    proj_dir, _ = _make_ingested_project(projects_dir, "cli_proj", specs, write_stems=True)

    # Bad mode on analyze and plan -> exit 1 without traceback
    r_bad_a = runner.invoke(cli_app, ["analyze", "cli_proj", "--mode", "bad", "--projects-dir", str(projects_dir)])
    assert r_bad_a.exit_code != 0 and "traceback" not in r_bad_a.output.lower()

    r_bad_p = runner.invoke(cli_app, ["plan", "cli_proj", "--mode", "bad", "--projects-dir", str(projects_dir)])
    assert r_bad_p.exit_code != 0 and "traceback" not in r_bad_p.output.lower()

    # Happy path with --projects-dir, --force, --mastering-profile, --single --no-qc
    r_ana = runner.invoke(
        cli_app, ["analyze", "cli_proj", "--mode", "local_cpu", "--force", "--projects-dir", str(projects_dir)]
    )
    assert r_ana.exit_code == 0, r_ana.output

    custom_plan = tmp_path / "custom_plan.json"
    r_plan = runner.invoke(
        cli_app,
        [
            "plan",
            "cli_proj",
            "--mode",
            "peak_party",
            "--mastering-profile",
            "youtube",
            "--output",
            str(custom_plan),
            "--projects-dir",
            str(projects_dir),
        ],
    )
    assert r_plan.exit_code == 0, r_plan.output
    assert custom_plan.is_file()
    assert json.loads(custom_plan.read_text(encoding="utf-8"))["mastering_profile"] == "youtube"

    # Also write default mix_plan.json for preview/render
    r_plan_def = runner.invoke(
        cli_app, ["plan", "cli_proj", "--projects-dir", str(projects_dir)]
    )
    assert r_plan_def.exit_code == 0, r_plan_def.output

    r_prev = runner.invoke(
        cli_app, ["preview", "cli_proj", "--single", "--no-qc", "--projects-dir", str(projects_dir)]
    )
    assert r_prev.exit_code == 0, r_prev.output
    assert (proj_dir / "previews" / "noi_01_02.wav").is_file()

    custom_mix = tmp_path / "out_mix.wav"
    r_ren = runner.invoke(
        cli_app, ["render", "cli_proj", "--output", str(custom_mix), "--projects-dir", str(projects_dir)]
    )
    assert r_ren.exit_code == 0, r_ren.output
    assert custom_mix.is_file()


# ---------------------------------------------------------------------------
# Iteration 2 Regression Tests (Planner Short-Track, N>=8 Arc, Silence, MCP)
# ---------------------------------------------------------------------------


def test_short_10bar_vocal_front_middle_track_no_overlap(tmp_path: Path) -> None:
    """10-bar vocal-front middle track (vocals 1..6, quiet 7..10) must not fail validate_mix_plan."""
    projects_dir = tmp_path / "projects"
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="s10_0", bpm=136.0, bars=10, camelot="7A", target_peak_dbfs=-3.0, seed=41),
        synth_audio.SyntheticTrackSpec(track_id="s10_1", bpm=136.0, bars=10, camelot="8A", target_peak_dbfs=-3.5, seed=42),
        synth_audio.SyntheticTrackSpec(track_id="s10_2", bpm=136.0, bars=10, camelot="9A", target_peak_dbfs=-4.0, seed=43),
    ]
    proj_dir, info = _make_ingested_project(projects_dir, "short10_proj", specs, write_stems=True)
    state = load_project(proj_dir / "project.json")
    bar_dur = 4.0 * 60.0 / 136.0
    downbeats = [round(b * bar_dur, 6) for b in range(10)]
    beats = [round(i * (bar_dur / 4.0), 6) for i in range(40)]

    for idx, tid in enumerate(("s10_0", "s10_1", "s10_2")):
        sha = info[tid]["sha256"]
        a_dir = proj_dir / "cache" / sha / "analysis"
        a_dir.mkdir(parents=True, exist_ok=True)
        if tid == "s10_1":
            active_bars = {1, 2, 3, 4, 5, 6}
            segs = [
                {"label": "verse", "start_sec": 0.0, "end_sec": 6 * bar_dur, "start_bar": 1, "end_bar": 6, "kick_bass_energy": 0.6, "vocal_density": 0.9},
                {"label": "outro", "start_sec": 6 * bar_dur, "end_sec": 10 * bar_dur, "start_bar": 7, "end_bar": 10, "kick_bass_energy": 0.3, "vocal_density": 0.0},
            ]
        else:
            active_bars = {3, 4, 5}
            segs = [
                {"label": "intro", "start_sec": 0.0, "end_sec": 2 * bar_dur, "start_bar": 1, "end_bar": 2, "kick_bass_energy": 0.4, "vocal_density": 0.0},
                {"label": "verse", "start_sec": 2 * bar_dur, "end_sec": 5 * bar_dur, "start_bar": 3, "end_bar": 5, "kick_bass_energy": 0.6, "vocal_density": 0.9},
                {"label": "drop", "start_sec": 5 * bar_dur, "end_sec": 8 * bar_dur, "start_bar": 6, "end_bar": 8, "kick_bass_energy": 0.9, "vocal_density": 0.0},
                {"label": "outro", "start_sec": 8 * bar_dur, "end_sec": 10 * bar_dur, "start_bar": 9, "end_bar": 10, "kick_bass_energy": 0.3, "vocal_density": 0.0},
            ]

        bars = [
            {
                "bar": b,
                "start_sec": round((b - 1) * bar_dur, 6),
                "end_sec": round(b * bar_dur, 6),
                "drums_bass_rms_db": -10.0,
                "vocal_rms_db": -14.0 if b in active_bars else -70.0,
                "is_vocal_active": b in active_bars,
                "segment_label": next(s["label"] for s in segs if s["start_bar"] <= b <= s["end_bar"]),
            }
            for b in range(1, 11)
        ]
        struct_doc = {
            "track_id": tid,
            "sha256": sha,
            "raw_bpm": 136.0,
            "bpm": 136.0,
            "bpm_normalized_factor": 1.0,
            "duration_sec": 10 * bar_dur,
            "beats": beats,
            "downbeats": downbeats,
            "segments": segs,
            "energy_avg_db": -12.0 + idx * 0.2,
            "energy_peak_db": -6.0,
            "bars": bars,
        }
        cam_map = {"s10_0": ("7A", "D minor"), "s10_1": ("8A", "A minor"), "s10_2": ("9A", "E minor")}
        cam, mkey = cam_map[tid]
        harm_doc = {"track_id": tid, "camelot": cam, "musical_key": mkey, "key_strength": 0.9}
        vmap_doc = {"track_id": tid, "bars": bars}
        dos = build_track_dossier(state.tracks[tid], struct_doc, harm_doc, vmap_doc)
        atomic_write_json(a_dir / "structure.json", struct_doc)
        atomic_write_json(a_dir / "harmony.json", harm_doc)
        atomic_write_json(a_dir / "vocal_map.json", vmap_doc)
        atomic_write_json(a_dir / "dossier.json", dos)
        state.tracks[tid].analysis_sha256 = sha
        state.tracks[tid].status = TrackStatus.ANALYZED

    save_project(proj_dir / "project.json", state)

    plan = build_mix_plan("short10_proj", mode="peak_party", projects_dir=projects_dir)
    assert len(plan.transitions) == 2
    assert plan.track_order[1] == "s10_1"
    assert plan.transitions[0].cue_in_bar + plan.transitions[0].transition_bars <= plan.transitions[1].cue_out_bar <= 10

    # Also verify pre-seeded dossier with late entry_cue (bar 7) is safely handled when middle track
    sha_mid = info["s10_1"]["sha256"]
    dos_mid_path = proj_dir / "cache" / sha_mid / "analysis" / "dossier.json"
    dos_mid = TrackDossier.model_validate_json(dos_mid_path.read_text(encoding="utf-8"))
    dos_mid_late = dos_mid.model_copy(
        update={
            "clean_entry_cues": [
                CueCandidate(bar=7, time_sec=6 * bar_dur, segment_label="outro", vocal_active=False, score=0.95, reason="late"),
            ]
        }
    )
    atomic_write_json(dos_mid_path, dos_mid_late)
    plan2 = build_mix_plan("short10_proj", mode="peak_party", projects_dir=projects_dir)
    assert len(plan2.transitions) == 2
    assert plan2.track_order[1] == "s10_1"
    assert plan2.transitions[0].cue_in_bar + plan2.transitions[0].transition_bars <= plan2.transitions[1].cue_out_bar <= 10


def test_sequencer_n14_asymmetric_cluster_peak_party_rising_arc() -> None:
    """n>=8 asymmetric cluster must still sequence rising 125 -> 133 -> 142 BPM in peak_party mode."""
    clash_camelots = ("1A", "4A", "7A", "10A", "2B", "5B")
    dossiers: dict[str, TrackDossier] = {}
    for i, cam in enumerate(clash_camelots):
        tid = f"low_{i}"
        dossiers[tid] = _dummy_dossier(tid, bpm=125.0, camelot=cam, bars=16, energy_avg_db=-14.0)
    dossiers["bridge"] = _dummy_dossier("bridge", bpm=133.0, camelot="8A", bars=16, energy_avg_db=-12.0)
    for i in range(7):
        tid = f"high_{i}"
        dossiers[tid] = _dummy_dossier(tid, bpm=142.0, camelot="8A", bars=16, energy_avg_db=-10.0)

    order = _sequence_tracks(list(dossiers.keys()), dossiers=dossiers, mode=PlannerMode.PEAK_PARTY, max_stretch_pct=6.0)
    assert len(order) == 14
    assert set(order) == set(dossiers.keys())
    assert dossiers[order[0]].bpm == 125.0
    assert dossiers[order[-1]].bpm == 142.0
    for i in range(len(order) - 1):
        _, _, _, ok = choose_target_bpm(dossiers[order[i]].bpm, dossiers[order[i + 1]].bpm, 6.0)
        assert ok


def test_leading_silence_no_phantom_beats_and_onset_preservation(tmp_path: Path) -> None:
    """Leading silence bars must not retain phantom beats; 0.0s and 110ms onsets stay accurate."""
    sr = 44100
    for tag, spec_bpm in (("136_normal", 136.0), ("69_halftime", 69.0)):
        spec = synth_audio.SyntheticTrackSpec(track_id=f"sil_{tag}", bpm=spec_bpm, bars=16, camelot="8A", seed=77)
        res = synth_audio.generate_synthetic_track(spec)
        eff_bar_dur = 4.0 * 60.0 / res.effective_bpm
        sil_samples = int(round(eff_bar_dur * sr))
        silence = np.zeros((2, sil_samples), dtype=np.float32)

        mix_pad = np.hstack([silence, res.mix])
        drums_pad = np.hstack([silence, res.stems["drums"]])
        mix_p = tmp_path / f"{tag}_mix.wav"
        stems_d = tmp_path / f"{tag}_stems"
        stems_d.mkdir(parents=True, exist_ok=True)
        sf.write(str(mix_p), mix_pad.T, sr, subtype="FLOAT")
        sf.write(str(stems_d / "drums.wav"), drums_pad.T, sr, subtype="FLOAT")
        sf.write(str(stems_d / "bass.wav"), np.hstack([silence, res.stems["bass"]]).T, sr, subtype="FLOAT")
        sf.write(str(stems_d / "vocals.wav"), np.hstack([silence, res.stems["vocals"]]).T, sr, subtype="FLOAT")

        st = _estimate_local_structure(mix_p, stems_d, f"sil_{tag}", "abc", bpm_min=124.0, bpm_max=150.0)
        assert abs(st["bpm"] - res.effective_bpm) <= 1.0
        assert st["beats"], "expected non-empty beats"
        assert min(st["beats"]) >= eff_bar_dur - 0.045, f"{tag} phantom beats: {st['beats'][:4]}"
        assert st["downbeats"][0] >= eff_bar_dur - 0.045

    # Normal 0.0s onset and 110ms shifted onset preserved
    spec0 = synth_audio.SyntheticTrackSpec(track_id="onset0", bpm=136.0, bars=16, camelot="8A", seed=78)
    res0 = synth_audio.generate_synthetic_track(spec0)
    p0 = tmp_path / "onset0.wav"
    stems0 = tmp_path / "stems0"
    stems0.mkdir(parents=True, exist_ok=True)
    sf.write(str(p0), res0.mix.T, sr, subtype="FLOAT")
    sf.write(str(stems0 / "drums.wav"), res0.stems["drums"].T, sr, subtype="FLOAT")
    st0 = _estimate_local_structure(p0, stems0, "onset0", "s0", bpm_min=124.0, bpm_max=150.0)
    assert st0["beats"][0] <= 0.020

    shift_n = int(round(0.110 * sr))
    pad110 = np.zeros((2, shift_n), dtype=np.float32)
    p110 = tmp_path / "onset110.wav"
    stems110 = tmp_path / "stems110"
    stems110.mkdir(parents=True, exist_ok=True)
    sf.write(str(p110), np.hstack([pad110, res0.mix]).T, sr, subtype="FLOAT")
    sf.write(str(stems110 / "drums.wav"), np.hstack([pad110, res0.stems["drums"]]).T, sr, subtype="FLOAT")
    st110 = _estimate_local_structure(p110, stems110, "onset110", "s110", bpm_min=124.0, bpm_max=150.0)
    assert 0.080 <= st110["beats"][0] <= 0.140


@pytest.mark.slow
def test_mcp_render_master_mp3_and_corrupt_project_json_clean_errors(tmp_path: Path) -> None:
    """dijay_render_master(mp3=True) exports MP3 cleanly and corrupt project.json returns isError=True."""
    projects_dir = tmp_path / "projects"
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="mp_a", bpm=134.0, bars=16, camelot="8A", seed=91),
        synth_audio.SyntheticTrackSpec(track_id="mp_b", bpm=136.0, bars=16, camelot="9A", seed=92),
    ]
    proj_dir, _ = _make_ingested_project(projects_dir, "mcp_mp3", specs, write_stems=True)
    analyze_project("mcp_mp3", mode="local_cpu", projects_dir=projects_dir)
    build_mix_plan("mcp_mp3", mode="peak_party", projects_dir=projects_dir)

    corrupt_dir = projects_dir / "mcp_corrupt"
    corrupt_dir.mkdir(parents=True, exist_ok=True)
    (corrupt_dir / "project.json").write_text("{corrupt json", encoding="utf-8")

    env = {
        **os.environ,
        "DIJAY_PROJECTS_DIR": str(projects_dir),
        "DIJAY_OPEN_BROWSER": "0",
    }
    params = e2e_conftest.mcp_stdio_params(env)

    with e2e_conftest.DijayMCPClient(params, timeout=120.0) as client:
        r_mp3 = client.call_tool(
            "dijay_render_master",
            {"project": "mcp_mp3", "profile": "pa_club", "mp3": True, "ab": False},
        )
        assert not r_mp3.is_error, r_mp3.text
        mp3_files = list((proj_dir / "exports").glob("*.mp3"))
        assert len(mp3_files) >= 1 and mp3_files[0].stat().st_size > 0
        assert r_mp3.data.get("mp3_320_path")

        # Corrupt project.json returns clean isError=True without killing stdio server
        r_bad1 = client.call_tool("dijay_list_tracks", {"project": "mcp_corrupt"})
        assert r_bad1.is_error
        r_bad2 = client.call_tool("dijay_render_master", {"project": "mcp_corrupt", "profile": "pa_club"})
        assert r_bad2.is_error

        # Server remains healthy for subsequent calls
        r_ok = client.call_tool("dijay_list_tracks", {"project": "mcp_mp3"})
        assert not r_ok.is_error and r_ok.data["track_count"] == 2


# ---------------------------------------------------------------------------
# Iteration 3 Regression Tests (Articulation-Cluster Beam Crowding, n >= 8)
# ---------------------------------------------------------------------------


def _assert_valid_bridge_order(
    order: list[str],
    dossiers: dict[str, TrackDossier],
    max_stretch_pct: float = 6.0,
) -> None:
    assert len(order) == len(dossiers)
    assert set(order) == set(dossiers.keys())
    for i in range(len(order) - 1):
        _, _, _, ok = choose_target_bpm(
            dossiers[order[i]].bpm,
            dossiers[order[i + 1]].bpm,
            max_stretch_pct,
        )
        assert ok, f"Unbridgeable step {order[i]} ({dossiers[order[i]].bpm}) -> {order[i + 1]} ({dossiers[order[i + 1]].bpm})"


def test_sequencer_b_trap_10_articulation_cluster_both_modes_and_build_mix_plan(tmp_path: Path) -> None:
    """B-TRAP-10 (2x 124 clash, 6x 135 8A, 2x 147 clash) must bridge cleanly in both modes + build_mix_plan."""
    dossiers: dict[str, TrackDossier] = {
        "l0": _dummy_dossier("l0", 124.0, "1A", bars=16, energy_avg_db=-14.0),
        "l1": _dummy_dossier("l1", 124.0, "4A", bars=16, energy_avg_db=-14.0),
        **{
            f"m{i}": _dummy_dossier(f"m{i}", 135.0, "8A", bars=16, energy_avg_db=-12.0)
            for i in range(6)
        },
        "h0": _dummy_dossier("h0", 147.0, "2B", bars=16, energy_avg_db=-10.0),
        "h1": _dummy_dossier("h1", 147.0, "5B", bars=16, energy_avg_db=-10.0),
    }

    order_pp = _sequence_tracks(list(dossiers.keys()), dossiers, PlannerMode.PEAK_PARTY, 6.0)
    _assert_valid_bridge_order(order_pp, dossiers, 6.0)
    assert dossiers[order_pp[0]].bpm == 124.0
    assert dossiers[order_pp[-1]].bpm == 147.0

    order_hs = _sequence_tracks(list(dossiers.keys()), dossiers, PlannerMode.HARMONIC_SMOOTH, 6.0)
    _assert_valid_bridge_order(order_hs, dossiers, 6.0)

    # Full build_mix_plan(..., exclude_outliers=False) with synthetic project on disk
    projects_dir = tmp_path / "projects"
    paths = DijaySettings(projects_dir=projects_dir).get_project_paths("b_trap_10")
    paths.ensure_dirs()
    records: dict[str, TrackRecord] = {}
    for idx, (tid, dos) in enumerate(dossiers.items()):
        sha = f"{idx:064x}"
        a_dir = paths.cache_dir / sha / "analysis"
        a_dir.mkdir(parents=True, exist_ok=True)
        bar_dur = 4.0 * 60.0 / dos.bpm
        struct_doc = {
            "track_id": tid,
            "sha256": sha,
            "raw_bpm": dos.bpm,
            "bpm": dos.bpm,
            "bpm_normalized_factor": 1.0,
            "duration_sec": 16 * bar_dur,
            "beats": [round(i * (bar_dur / 4.0), 6) for i in range(64)],
            "downbeats": [round(b * bar_dur, 6) for b in range(16)],
            "segments": [s.model_dump(mode="json") for s in dos.segments],
            "energy_avg_db": dos.energy_avg_db,
            "energy_peak_db": dos.energy_peak_db,
            "bars": [
                {
                    "bar": b,
                    "start_sec": round((b - 1) * bar_dur, 6),
                    "end_sec": round(b * bar_dur, 6),
                    "drums_bass_rms_db": dos.energy_avg_db,
                    "vocal_rms_db": -16.0 if 5 <= b <= 8 else -70.0,
                    "is_vocal_active": 5 <= b <= 8,
                    "segment_label": "verse" if 5 <= b <= 8 else "drop",
                }
                for b in range(1, 17)
            ],
        }
        atomic_write_json(a_dir / "structure.json", struct_doc)
        atomic_write_json(a_dir / "dossier.json", dos)
        records[tid] = TrackRecord(
            track_id=tid,
            status=TrackStatus.ANALYZED,
            analysis_sha256=sha,
            meta=TrackMeta(
                track_id=tid,
                source_url_or_path=f"{tid}.wav",
                source_type=SourceType.LOCAL,
                extractor="local_file",
                original_ext="wav",
                title=tid,
                duration_sec=16 * bar_dur,
                sha256=sha,
                raw_path=f"raw/{tid}.wav",
            ),
        )
    save_project(paths.project_json, ProjectState(project_name="b_trap_10", tracks=records))

    plan_pp = build_mix_plan("b_trap_10", mode="peak_party", exclude_outliers=False, projects_dir=projects_dir)
    _assert_valid_bridge_order(plan_pp.track_order, dossiers, 6.0)
    assert dossiers[plan_pp.track_order[0]].bpm == 124.0
    assert dossiers[plan_pp.track_order[-1]].bpm == 147.0

    plan_hs = build_mix_plan("b_trap_10", mode="harmonic_smooth", exclude_outliers=False, projects_dir=projects_dir)
    _assert_valid_bridge_order(plan_hs.track_order, dossiers, 6.0)


def test_sequencer_b_trap_14_and_b6_multi_bridge_n18_plus_disconnected() -> None:
    """B-TRAP-14 (n=14) and B6 (n=18 3-bridge) succeed; truly disconnected n=8 raises ValueError."""
    d14: dict[str, TrackDossier] = {
        **{
            f"l{i}": _dummy_dossier(f"l{i}", 124.0, cam, bars=16, energy_avg_db=-14.0)
            for i, cam in enumerate(("1A", "4A", "7A", "10A"))
        },
        **{
            f"m{i}": _dummy_dossier(f"m{i}", 135.0, "8A", bars=16, energy_avg_db=-12.0)
            for i in range(7)
        },
        **{
            f"h{i}": _dummy_dossier(f"h{i}", 147.0, cam, bars=16, energy_avg_db=-10.0)
            for i, cam in enumerate(("2B", "5B", "8B"))
        },
    }
    o14_pp = _sequence_tracks(list(d14.keys()), d14, PlannerMode.PEAK_PARTY, 6.0)
    _assert_valid_bridge_order(o14_pp, d14, 6.0)
    assert d14[o14_pp[0]].bpm == 124.0 and d14[o14_pp[-1]].bpm == 147.0

    o14_hs = _sequence_tracks(list(d14.keys()), d14, PlannerMode.HARMONIC_SMOOTH, 6.0)
    _assert_valid_bridge_order(o14_hs, d14, 6.0)

    # B6 (n=18 3-bridge graph)
    clash = ("1A", "4A", "7A", "10A")
    b6: dict[str, TrackDossier] = {
        **{f"g1_{i}": _dummy_dossier(f"g1_{i}", 124.0, clash[i], bars=16, energy_avg_db=-15.0) for i in range(4)},
        "b1": _dummy_dossier("b1", 131.8, "8A", bars=16, energy_avg_db=-14.0),
        **{f"g2_{i}": _dummy_dossier(f"g2_{i}", 140.0, "8A", bars=16, energy_avg_db=-13.0) for i in range(4)},
        "b2": _dummy_dossier("b2", 148.7, "8A", bars=16, energy_avg_db=-12.0),
        **{f"g3_{i}": _dummy_dossier(f"g3_{i}", 158.0, "8A", bars=16, energy_avg_db=-11.0) for i in range(4)},
        "b3": _dummy_dossier("b3", 168.0, "8A", bars=16, energy_avg_db=-10.0),
        **{f"g4_{i}": _dummy_dossier(f"g4_{i}", 178.0, "8A", bars=16, energy_avg_db=-9.0) for i in range(3)},
    }
    o18_pp = _sequence_tracks(list(b6.keys()), b6, PlannerMode.PEAK_PARTY, 6.0)
    _assert_valid_bridge_order(o18_pp, b6, 6.0)
    assert [b6[tid].bpm for tid in o18_pp] == [124.0] * 4 + [131.8] + [140.0] * 4 + [148.7] + [158.0] * 4 + [168.0] + [178.0] * 3

    o18_hs = _sequence_tracks(list(b6.keys()), b6, PlannerMode.HARMONIC_SMOOTH, 6.0)
    _assert_valid_bridge_order(o18_hs, b6, 6.0)

    # Disconnected n=8 graph (124 vs 155 BPM) must still raise ValueError
    disc = {
        **{f"lo{i}": _dummy_dossier(f"lo{i}", 124.0, "8A") for i in range(4)},
        **{f"hi{i}": _dummy_dossier(f"hi{i}", 155.0, "8A") for i in range(4)},
    }
    for mode in (PlannerMode.PEAK_PARTY, PlannerMode.HARMONIC_SMOOTH):
        with pytest.raises(ValueError, match="Cannot bridge all 8 tracks"):
            _sequence_tracks(list(disc.keys()), disc, mode, 6.0)
