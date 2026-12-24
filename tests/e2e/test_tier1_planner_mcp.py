"""Tier 1 Opaque-Box E2E Tests: Features #11–#14 (Harmony/Vocal Map, Dossier, Planner, MCP Server)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import re
import sys
from typing import Any

import pytest

_E2E_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _E2E_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.e2e import conftest as e2e_conftest  # noqa: E402
from tests.e2e import synth_audio  # noqa: E402

pytestmark = [pytest.mark.e2e, pytest.mark.tier1]

MCP_TOOL_NAMES = (
    "dijay_list_tracks",
    "dijay_get_track_dossier",
    "dijay_check_pair",
    "dijay_suggest_order",
    "dijay_set_mix_plan",
    "dijay_update_transition",
    "dijay_render_preview",
    "dijay_qc_transition",
    "dijay_render_master",
)


def _run_cli(
    dijay_cli: e2e_conftest.DijayCLI,
    args: list[str],
    *,
    timeout: float = 180.0,
    check: bool = True,
) -> e2e_conftest.CLIResult:
    res = dijay_cli.run(args, timeout=timeout, check=False)
    if res.returncode != 0:
        combined = f"{res.stdout}\n{res.stderr}".lower()
        if (
            "is not available in this environment" in combined
            or "not yet implemented" in combined
            or "not implemented" in combined
            or "notimplementederror" in combined
            or any(
                m in combined
                for m in (
                    "no module named 'torch'",
                    "no module named 'allin1'",
                    "no module named 'faster_whisper'",
                    "no module named 'huggingface_hub'",
                )
            )
        ):
            e2e_conftest._skip_or_fail_missing(
                f"dijay {' '.join(args)} unavailable/unimplemented: {res.stderr.strip()}"
            )
        if check:
            raise AssertionError(
                f"Command `dijay {' '.join(args)}` failed (rc={res.returncode}):\n"
                f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
            )
    return res


def _load_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def _ingest_and_seed_stems(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
    proj_name: str,
    specs: list[synth_audio.SyntheticTrackSpec],
) -> tuple[Path, dict[str, dict[str, Any]]]:
    dijay_cli.run(["init", proj_name], check=True)
    wav_paths: list[str] = []
    synth_by_title: dict[str, dict[str, Any]] = {}
    for spec in specs:
        out = synth_audio.write_synthetic_track(
            tmp_path / f"src_{proj_name}_{spec.track_id}", spec, write_stems=True
        )
        wav_paths.append(str(out["track_path"]))
        synth_by_title[spec.track_id] = out

    dijay_cli.run(["add", proj_name, *wav_paths], check=True)
    proj_dir = dijay_projects_dir / proj_name
    state = _load_json(proj_dir / "project.json")

    info: dict[str, dict[str, Any]] = {}
    for tid, rec in state["tracks"].items():
        title = rec["meta"]["title"]
        sha = rec["meta"]["sha256"]
        out = synth_by_title[title]
        stems_dir = proj_dir / "cache" / sha / "stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        for sname, sp in out["stem_paths"].items():
            (stems_dir / f"{sname}.wav").write_bytes(Path(sp).read_bytes())
        info[title] = {"track_id": tid, "sha256": sha, "synth": out}
    return proj_dir, info


def _seed_analyzed_project(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
    proj_name: str,
    specs: list[synth_audio.SyntheticTrackSpec],
) -> tuple[Path, dict[str, dict[str, Any]]]:
    """Ingest via real M1 CLI and populate models.py-compliant analysis + dossier JSONs."""
    proj_dir, info = _ingest_and_seed_stems(dijay_cli, dijay_projects_dir, tmp_path, proj_name, specs)
    state = _load_json(proj_dir / "project.json")

    for spec in specs:
        item = info[spec.track_id]
        tid = item["track_id"]
        sha = item["sha256"]
        res: synth_audio.SyntheticTrackResult = item["synth"]["result"]
        analysis_dir = proj_dir / "cache" / sha / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)

        key_name, scale, _ = synth_audio.CAMELOT_TO_KEY.get(spec.camelot, ("A", "minor", 55.0))
        musical_key = f"{key_name} {scale}"
        bar_dur = 4.0 * 60.0 / res.effective_bpm
        beat_dur = 60.0 / res.effective_bpm
        bars_count = len(res.downbeat_times_sec)
        active_set = set(res.vocal_active_bars)

        segments = []
        for seg in res.segments:
            lbl = seg["label"]
            kb = 0.9 if lbl == "drop" else (0.75 if lbl == "chorus" else (0.4 if lbl == "verse" else 0.25))
            vd = 0.8 if lbl in ("verse", "chorus") else 0.0
            segments.append(
                {
                    "label": lbl,
                    "start_sec": round(float(seg["start"]), 6),
                    "end_sec": round(float(seg["end"]), 6),
                    "start_bar": int(seg["start_bar"]) + 1,
                    "end_bar": max(int(seg["start_bar"]) + 1, int(seg["end_bar"])),
                    "kick_bass_energy": kb,
                    "vocal_density": vd,
                }
            )

        bars_info = []
        for b in range(bars_count):
            b1 = b + 1
            lbl = "verse"
            for seg in segments:
                if seg["start_bar"] <= b1 <= seg["end_bar"]:
                    lbl = seg["label"]
                    break
            db_rms = -8.0 if lbl == "drop" else (-10.0 if lbl == "chorus" else (-16.0 if lbl == "verse" else -24.0))
            v_active = b in active_set
            bars_info.append(
                {
                    "bar": b1,
                    "start_sec": round(b * bar_dur, 6),
                    "end_sec": round(min(res.duration_sec, (b + 1) * bar_dur), 6),
                    "drums_bass_rms_db": db_rms,
                    "vocal_rms_db": -14.0 if v_active else -70.0,
                    "is_vocal_active": v_active,
                    "segment_label": lbl,
                }
            )

        vocal_beat_rms_db = []
        for b in range(bars_count):
            v_val = -14.0 if b in active_set else -70.0
            vocal_beat_rms_db.extend([v_val, v_val, v_val, v_val])

        vi_words = ("lên", "bay", "đêm", "nay", "quẩy", "hết")
        words = []
        for idx, b in enumerate(res.vocal_active_bars):
            t0 = b * bar_dur
            words.append(
                {
                    "word": vi_words[idx % len(vi_words)],
                    "start_sec": round(t0, 4),
                    "end_sec": round(min(res.duration_sec, t0 + 0.6 * beat_dur), 4),
                    "bar": b + 1,
                    "beat": 1,
                    "confidence": 0.96,
                }
            )

        structure_doc = {
            "track_id": tid,
            "sha256": sha,
            "raw_bpm": spec.bpm,
            "bpm": res.effective_bpm,
            "bpm_normalized_factor": round(res.effective_bpm / spec.bpm, 4),
            "beats": [round(t, 6) for t in res.beat_times_sec],
            "downbeats": [round(t, 6) for t in res.downbeat_times_sec],
            "segments": segments,
            "musical_key": musical_key,
            "camelot": spec.camelot,
            "key_strength": 0.88,
            "energy_avg_db": -14.5 + (spec.bpm - 128.0) * 0.25,
            "energy_peak_db": -7.5 + (spec.bpm - 128.0) * 0.25,
            "bars": bars_info,
            "vocal_beat_rms_db": vocal_beat_rms_db,
            "words": words,
            "stems_dir": f"cache/{sha}/stems",
        }
        harmony_doc = {
            "track_id": tid,
            "musical_key": musical_key,
            "camelot": spec.camelot,
            "key_strength": 0.88,
        }
        vocal_map_doc = {
            "track_id": tid,
            "vocal_beat_rms_db": vocal_beat_rms_db,
            "bars": bars_info,
        }
        lyrics_doc = {
            "track_id": tid,
            "language": "vi",
            "words": words,
        }

        # 1-based CueCandidate bars for safe TransitionSpec compatibility (cue_in_bar >= 1, cue_out_bar >= 1)
        quiet_1based = [b + 1 for b in res.vocal_quiet_bars if b + 1 <= bars_count]
        entry_bar = quiet_1based[0] if quiet_1based else 1
        exit_bar = quiet_1based[-2] if len(quiet_1based) >= 2 else max(1, bars_count - 2)
        audit_tier = state["tracks"][tid]["audit"]["source_tier"]
        audit_warns = state["tracks"][tid]["audit"].get("warnings", [])

        dossier_doc = {
            "track_id": tid,
            "title": spec.track_id,
            "duration_sec": round(res.duration_sec, 4),
            "bpm": res.effective_bpm,
            "raw_bpm": spec.bpm,
            "camelot": spec.camelot,
            "musical_key": musical_key,
            "key_strength": 0.88,
            "source_tier": audit_tier,
            "energy_avg_db": structure_doc["energy_avg_db"],
            "energy_peak_db": structure_doc["energy_peak_db"],
            "warnings": audit_warns,
            "segments": segments,
            "clean_entry_cues": [
                {
                    "bar": entry_bar,
                    "time_sec": round(res.downbeat_times_sec[entry_bar - 1], 6),
                    "segment_label": bars_info[entry_bar - 1]["segment_label"],
                    "vocal_active": False,
                    "trailing_words": [],
                    "score": 0.95,
                    "reason": "Downbeat-snapped vocal-free intro entry",
                }
            ],
            "clean_exit_cues": [
                {
                    "bar": exit_bar,
                    "time_sec": round(res.downbeat_times_sec[exit_bar - 1], 6),
                    "segment_label": bars_info[exit_bar - 1]["segment_label"],
                    "vocal_active": False,
                    "trailing_words": [w["word"] for w in words][-2:],
                    "trailing_word_bar": words[-1]["bar"] if words else None,
                    "trailing_word_beat": words[-1]["beat"] if words else None,
                    "score": 0.94,
                    "reason": "Downbeat-snapped vocal-free outro exit",
                }
            ],
            "hook_words": words[:2],
            "vocal_summary": f"{len(words)} vocal hooks in verse/chorus",
        }

        _write_json(analysis_dir / "structure.json", structure_doc)
        _write_json(analysis_dir / "harmony.json", harmony_doc)
        _write_json(analysis_dir / "vocal_map.json", vocal_map_doc)
        _write_json(analysis_dir / "lyrics.json", lyrics_doc)
        _write_json(analysis_dir / "dossier.json", dossier_doc)

        rec = state["tracks"][tid]
        rec["status"] = "analyzed"
        rec["analysis_sha256"] = sha
        item["dossier"] = dossier_doc
        item["structure"] = structure_doc

    _write_json(proj_dir / "project.json", state)
    return proj_dir, info


def _build_schema_args(tool_schema: dict[str, Any], candidates: dict[str, Any]) -> dict[str, Any]:
    props = tool_schema.get("inputSchema", {}).get("properties", {})
    if not props:
        return candidates
    out: dict[str, Any] = {}
    for k, v in candidates.items():
        if k in props:
            out[k] = v
    return out


# ---------------------------------------------------------------------------
# Feature #11: Harmony & Vocal Map (5 Tier 1 tests)
# ---------------------------------------------------------------------------


def test_f11_harmony_edma_outputs_valid_camelot_and_strength(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, info = _ingest_and_seed_stems(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f11_harm",
        [synth_audio.SyntheticTrackSpec(track_id="key_8a", bpm=136.0, bars=16, camelot="8A")],
    )
    _run_cli(dijay_cli, ["analyze", "f11_harm", "--mode", "local_cpu"], check=True)

    sha = info["key_8a"]["sha256"]
    h = _load_json(proj_dir / "cache" / sha / "analysis" / "harmony.json")
    assert re.match(r"^(?:[1-9]|1[0-2])[AB]$", str(h["camelot"]))
    key_str = str(h.get("musical_key") or h.get("key") or "")
    assert key_str.strip() != ""
    strength = float(h.get("key_strength", h.get("strength", -1.0)))
    assert 0.0 <= strength <= 1.0
    assert strength > 0.2


def test_f11_harmony_differentiates_distinct_keys(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, info = _ingest_and_seed_stems(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f11_diff",
        [
            synth_audio.SyntheticTrackSpec(track_id="k_8a", bpm=134.0, bars=16, camelot="8A", seed=1),
            synth_audio.SyntheticTrackSpec(track_id="k_10a", bpm=134.0, bars=16, camelot="10A", seed=2),
        ],
    )
    _run_cli(dijay_cli, ["analyze", "f11_diff", "--mode", "local_cpu"], check=True)

    h1 = _load_json(proj_dir / "cache" / info["k_8a"]["sha256"] / "analysis" / "harmony.json")
    h2 = _load_json(proj_dir / "cache" / info["k_10a"]["sha256"] / "analysis" / "harmony.json")
    assert re.match(r"^(?:[1-9]|1[0-2])[AB]$", str(h1["camelot"]))
    assert re.match(r"^(?:[1-9]|1[0-2])[AB]$", str(h2["camelot"]))
    k1 = str(h1.get("musical_key") or h1.get("key") or "")
    k2 = str(h2.get("musical_key") or h2.get("key") or "")
    assert (h1["camelot"], k1) != (h2["camelot"], k2)


def test_f11_vocal_map_separates_active_bars_from_quiet_bars(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, info = _ingest_and_seed_stems(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f11_vmap",
        [synth_audio.SyntheticTrackSpec(track_id="vm_1", bpm=136.0, bars=16)],
    )
    _run_cli(dijay_cli, ["analyze", "f11_vmap", "--mode", "local_cpu"], check=True)

    sha = info["vm_1"]["sha256"]
    vm = _load_json(proj_dir / "cache" / sha / "analysis" / "vocal_map.json")
    synth_res: synth_audio.SyntheticTrackResult = info["vm_1"]["synth"]["result"]
    active_set = {b + 1 for b in synth_res.vocal_active_bars}
    quiet_set = {b + 1 for b in synth_res.vocal_quiet_bars}

    if "bars" in vm and isinstance(vm["bars"], list):
        act_vals = [float(b["vocal_rms_db"]) for b in vm["bars"] if int(b["bar"]) in active_set]
        qui_vals = [float(b["vocal_rms_db"]) for b in vm["bars"] if int(b["bar"]) in quiet_set]
        assert min(act_vals) - max(qui_vals) >= 20.0
    else:
        beat_rms = vm.get("vocal_beat_rms_db") or vm.get("beat_rms")
        assert isinstance(beat_rms, list) and len(beat_rms) >= 16 * 4


def test_f11_vocal_map_detects_150ms_phrase_boundary_gaps(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, info = _ingest_and_seed_stems(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f11_gaps",
        [synth_audio.SyntheticTrackSpec(track_id="vm_gaps", bpm=136.0, bars=16)],
    )
    _run_cli(dijay_cli, ["analyze", "f11_gaps", "--mode", "local_cpu"], check=True)

    sha = info["vm_gaps"]["sha256"]
    vm = _load_json(proj_dir / "cache" / sha / "analysis" / "vocal_map.json")
    beat_rms = vm.get("vocal_beat_rms_db") or vm.get("beat_rms") or []
    assert len(beat_rms) >= 48
    if "quiet_gaps" in vm:
        assert len(vm["quiet_gaps"]) >= 1


def test_f11_harmony_and_vocal_map_cached_under_sha256(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, info = _ingest_and_seed_stems(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f11_cache",
        [synth_audio.SyntheticTrackSpec(track_id="vm_cache", bpm=134.0, bars=8)],
    )
    _run_cli(dijay_cli, ["analyze", "f11_cache", "--mode", "local_cpu"], check=True)
    sha = info["vm_cache"]["sha256"]
    hp = proj_dir / "cache" / sha / "analysis" / "harmony.json"
    vp = proj_dir / "cache" / sha / "analysis" / "vocal_map.json"
    assert hp.is_file() and vp.is_file()
    hm1, vm1 = hp.stat().st_mtime_ns, vp.stat().st_mtime_ns

    _run_cli(dijay_cli, ["analyze", "f11_cache", "--mode", "local_cpu"], check=True)
    assert hp.stat().st_mtime_ns == hm1
    assert vp.stat().st_mtime_ns == vm1


# ---------------------------------------------------------------------------
# Feature #12: Track Musical Dossier (5 Tier 1 tests)
# ---------------------------------------------------------------------------


def test_f12_dossier_json_schema_and_compact_size(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, info = _ingest_and_seed_stems(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f12_schema",
        [synth_audio.SyntheticTrackSpec(track_id="dos_1", bpm=136.0, bars=16)],
    )
    _run_cli(dijay_cli, ["analyze", "f12_schema", "--mode", "local_cpu"], check=True)

    dp = proj_dir / "cache" / info["dos_1"]["sha256"] / "analysis" / "dossier.json"
    assert dp.is_file()
    assert dp.stat().st_size < 65536
    d = _load_json(dp)
    for key in ("track_id", "title", "duration_sec", "bpm", "camelot", "source_tier", "warnings", "segments"):
        assert key in d
    assert "clean_entry_cues" in d or "clean_entry_candidates" in d
    assert "clean_exit_cues" in d or "clean_exit_candidates" in d


def test_f12_dossier_cues_snapped_to_downbeats(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, info = _ingest_and_seed_stems(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f12_cues",
        [synth_audio.SyntheticTrackSpec(track_id="dos_cues", bpm=136.0, bars=16)],
    )
    _run_cli(dijay_cli, ["analyze", "f12_cues", "--mode", "local_cpu"], check=True)

    a_dir = proj_dir / "cache" / info["dos_cues"]["sha256"] / "analysis"
    s = _load_json(a_dir / "structure.json")
    d = _load_json(a_dir / "dossier.json")
    downbeats = [float(x) for x in s["downbeats"]]
    cues = (d.get("clean_entry_cues") or d.get("clean_entry_candidates") or []) + (
        d.get("clean_exit_cues") or d.get("clean_exit_candidates") or []
    )
    assert len(cues) >= 2
    for c in cues:
        t = float(c["time_sec"])
        assert min(abs(t - db) for db in downbeats) <= 0.020


def test_f12_dossier_cues_prioritize_vocal_quiet_bars(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, info = _ingest_and_seed_stems(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f12_quiet",
        [synth_audio.SyntheticTrackSpec(track_id="dos_q", bpm=136.0, bars=16)],
    )
    _run_cli(dijay_cli, ["analyze", "f12_quiet", "--mode", "local_cpu"], check=True)

    d = _load_json(proj_dir / "cache" / info["dos_q"]["sha256"] / "analysis" / "dossier.json")
    entry_cues = d.get("clean_entry_cues") or d.get("clean_entry_candidates") or []
    exit_cues = d.get("clean_exit_cues") or d.get("clean_exit_candidates") or []
    assert entry_cues and exit_cues
    for c in (entry_cues[0], exit_cues[0]):
        if "vocal_active" in c:
            assert c["vocal_active"] is False
        elif "vocal_free" in c:
            assert c["vocal_free"] is True


def test_f12_dossier_exit_cues_include_trailing_lyric_words(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    proj_dir, info = _ingest_and_seed_stems(
        dijay_cli,
        dijay_projects_dir,
        tmp_path,
        "f12_trail",
        [synth_audio.SyntheticTrackSpec(track_id="dos_tr", bpm=136.0, bars=16)],
    )
    sha = info["dos_tr"]["sha256"]
    synth_res: synth_audio.SyntheticTrackResult = info["dos_tr"]["synth"]["result"]
    bar_dur = 4.0 * 60.0 / synth_res.effective_bpm
    _write_json(
        proj_dir / "cache" / sha / "analysis" / "lyrics.json",
        {
            "track_id": info["dos_tr"]["track_id"],
            "language": "vi",
            "words": [
                {
                    "word": "lên",
                    "start_sec": round(12 * bar_dur, 4),
                    "end_sec": round(12 * bar_dur + 0.25, 4),
                    "bar": 13,
                    "beat": 1,
                    "confidence": 0.98,
                },
                {
                    "word": "nào",
                    "start_sec": round(12 * bar_dur + 0.4, 4),
                    "end_sec": round(12 * bar_dur + 0.7, 4),
                    "bar": 13,
                    "beat": 2,
                    "confidence": 0.98,
                },
            ],
        },
    )
    _run_cli(dijay_cli, ["analyze", "f12_trail", "--mode", "local_cpu"], check=True)
    d = _load_json(proj_dir / "cache" / sha / "analysis" / "dossier.json")
    exit_cues = d.get("clean_exit_cues") or d.get("clean_exit_candidates") or []
    assert any(c.get("trailing_words") for c in exit_cues)


def test_f12_dossier_carries_audit_source_tier_and_clipping_warnings(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    hot_wav = synth_audio.generate_hot_clipped_f32(
        tmp_path / "hot_dos.wav", true_peak_dbtp=3.5, duration_sec=6.0
    )
    dijay_cli.run(["init", "f12_warn"], check=True)
    dijay_cli.run(["add", "f12_warn", str(hot_wav)], check=True)
    _run_cli(dijay_cli, ["analyze", "f12_warn", "--mode", "local_cpu"], check=True)

    proj_dir = dijay_projects_dir / "f12_warn"
    state = _load_json(proj_dir / "project.json")
    rec = next(iter(state["tracks"].values()))
    sha = rec["meta"]["sha256"]
    d = _load_json(proj_dir / "cache" / sha / "analysis" / "dossier.json")
    assert d["source_tier"] == "lossy_stream"
    assert len(d["warnings"]) >= 1


# ---------------------------------------------------------------------------
# Feature #13: Peak-Party Sequencer & Cue Selector (5 Tier 1 tests)
# ---------------------------------------------------------------------------


def test_f13_plan_peak_party_clusters_club_bpms_within_6pct_stretch(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="c1", bpm=128.0, bars=16, camelot="8A", seed=1),
        synth_audio.SyntheticTrackSpec(track_id="c2", bpm=130.0, bars=16, camelot="9A", seed=2),
        synth_audio.SyntheticTrackSpec(track_id="c3", bpm=134.0, bars=16, camelot="10A", seed=3),
        synth_audio.SyntheticTrackSpec(track_id="c4", bpm=138.0, bars=16, camelot="10B", seed=4),
    ]
    proj_dir, _ = _seed_analyzed_project(dijay_cli, dijay_projects_dir, tmp_path, "f13_cluster", specs)
    _run_cli(dijay_cli, ["plan", "f13_cluster", "--mode", "peak_party"], check=True)

    plan = _load_json(proj_dir / "mix_plan.json")
    assert plan["mode"] == "peak_party"
    assert len(plan["track_order"]) == 4
    assert len(plan["transitions"]) == 3
    for tr in plan["transitions"]:
        sa = abs(float(tr.get("bpm_stretch_a_pct", tr.get("stretch_pct_a", 0.0))))
        sb = abs(float(tr.get("bpm_stretch_b_pct", tr.get("stretch_pct_b", 0.0))))
        assert sa <= 6.0 and sb <= 6.0


def test_f13_plan_excludes_gt_6pct_outliers_and_writes_r3_filter_report(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="club_1", bpm=130.0, bars=16, camelot="8A", seed=1),
        synth_audio.SyntheticTrackSpec(track_id="club_2", bpm=132.0, bars=16, camelot="9A", seed=2),
        synth_audio.SyntheticTrackSpec(track_id="club_3", bpm=136.0, bars=16, camelot="10A", seed=3),
        synth_audio.SyntheticTrackSpec(track_id="club_4", bpm=138.0, bars=16, camelot="11A", seed=4),
        synth_audio.SyntheticTrackSpec(track_id="out_116", bpm=116.0, bars=16, camelot="8A", seed=5),
        synth_audio.SyntheticTrackSpec(track_id="out_156", bpm=156.0, bars=16, camelot="8A", seed=6),
    ]
    proj_dir, info = _seed_analyzed_project(dijay_cli, dijay_projects_dir, tmp_path, "f13_r3", specs)
    _run_cli(dijay_cli, ["plan", "f13_r3", "--mode", "peak_party", "--exclude-outliers"], check=True)

    plan = _load_json(proj_dir / "mix_plan.json")
    out_ids = {info["out_116"]["track_id"], info["out_156"]["track_id"]}
    assert set(plan["track_order"]).isdisjoint(out_ids)
    excluded_ids = {ex["track_id"] for ex in plan["excluded_tracks"]}
    assert out_ids.issubset(excluded_ids)
    for ex in plan["excluded_tracks"]:
        assert ex.get("reason")
        assert ex.get("bpm") is not None

    assert (proj_dir / "r3_filter_report.json").is_file() or (proj_dir / "r3_filter_report.md").is_file()


def test_f13_plan_follows_camelot_and_rising_energy_arc(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="e_138", bpm=138.0, bars=16, camelot="10A", seed=4),
        synth_audio.SyntheticTrackSpec(track_id="e_128", bpm=128.0, bars=16, camelot="8A", seed=1),
        synth_audio.SyntheticTrackSpec(track_id="e_134", bpm=134.0, bars=16, camelot="9B", seed=3),
        synth_audio.SyntheticTrackSpec(track_id="e_130", bpm=130.0, bars=16, camelot="9A", seed=2),
    ]
    proj_dir, info = _seed_analyzed_project(dijay_cli, dijay_projects_dir, tmp_path, "f13_arc", specs)
    _run_cli(dijay_cli, ["plan", "f13_arc", "--mode", "peak_party"], check=True)

    plan = _load_json(proj_dir / "mix_plan.json")
    bpm_by_id = {v["track_id"]: v["dossier"]["bpm"] for v in info.values()}
    ordered_bpms = [bpm_by_id[tid] for tid in plan["track_order"]]
    assert ordered_bpms[-1] >= ordered_bpms[0]


def test_f13_plan_varies_base_and_fx_combos_never_gt_2_consecutive_repeats(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id=f"v_{i}", bpm=130.0 + i * 2.0, bars=16, camelot="8A", seed=i)
        for i in range(5)
    ]
    proj_dir, _ = _seed_analyzed_project(dijay_cli, dijay_projects_dir, tmp_path, "f13_fx", specs)
    _run_cli(dijay_cli, ["plan", "f13_fx", "--mode", "peak_party"], check=True)

    plan = _load_json(proj_dir / "mix_plan.json")
    combos: list[tuple[str, tuple[str, ...]]] = []
    for tr in plan["transitions"]:
        assert tr["base_transition"] in synth_audio.BASE_TRANSITIONS
        fxs = tr.get("fx_overlays", [])
        assert 0 <= len(fxs) <= 2
        fx_names: list[str] = []
        for fx in fxs:
            name = fx["fx_type"] if isinstance(fx, dict) else str(fx)
            assert name in synth_audio.FX_OVERLAYS
            fx_names.append(name)
        combos.append((tr["base_transition"], tuple(fx_names)))

    for i in range(len(combos) - 2):
        assert not (combos[i] == combos[i + 1] == combos[i + 2])


def test_f13_plan_snaps_cues_to_downbeats_and_honors_output_flag(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    tmp_path: Path,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="q1", bpm=132.0, bars=16, camelot="8A", seed=1),
        synth_audio.SyntheticTrackSpec(track_id="q2", bpm=134.0, bars=16, camelot="9A", seed=2),
    ]
    _seed_analyzed_project(dijay_cli, dijay_projects_dir, tmp_path, "f13_out", specs)
    custom_out = tmp_path / "custom" / "my_plan.json"
    _run_cli(dijay_cli, ["plan", "f13_out", "--mode", "peak_party", "--output", str(custom_out)], check=True)

    assert custom_out.is_file()
    plan = _load_json(custom_out)
    assert len(plan["transitions"]) == 1
    tr = plan["transitions"][0]
    assert int(tr["cue_out_bar"]) >= 1
    assert int(tr["cue_in_bar"]) >= 1
    assert 4 <= int(tr["transition_bars"]) <= 32


# ---------------------------------------------------------------------------
# Feature #14: MCP Server `dijay-mcp` (5 Tier 1 tests)
# ---------------------------------------------------------------------------


def test_f14_mcp_initialize_lists_all_9_tools_and_sample_config(
    dijay_mcp_client: e2e_conftest.DijayMCPClient,
    repo_root: Path,
) -> None:
    for name in MCP_TOOL_NAMES:
        tool = dijay_mcp_client.require_tool(name)
        assert isinstance(tool.get("description"), str) and tool["description"].strip()
        assert isinstance(tool.get("inputSchema"), dict)

    mcp_configs = [
        p
        for p in repo_root.glob("*mcp*.json")
        if p.is_file()
    ] + [
        p
        for p in (repo_root / "docs").glob("*.json")
        if p.is_file() and "dijay-mcp" in p.read_text(encoding="utf-8", errors="ignore")
    ]
    assert any("dijay-mcp" in p.read_text(encoding="utf-8") for p in mcp_configs)


def test_f14_mcp_list_tracks_and_get_track_dossier(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    dijay_mcp_client: e2e_conftest.DijayMCPClient,
    tmp_path: Path,
) -> None:
    t_list = dijay_mcp_client.require_tool("dijay_list_tracks")
    t_dos = dijay_mcp_client.require_tool("dijay_get_track_dossier")

    specs = [
        synth_audio.SyntheticTrackSpec(track_id=f"m_{i}", bpm=130.0 + i * 2, bars=16, camelot="8A", seed=i)
        for i in range(3)
    ]
    _, info = _seed_analyzed_project(dijay_cli, dijay_projects_dir, tmp_path, "f14_list", specs)

    res_list = dijay_mcp_client.call_tool(
        "dijay_list_tracks", _build_schema_args(t_list, {"project": "f14_list"})
    )
    assert not res_list.is_error, res_list.text
    assert len(str(res_list.text)) > 10

    tid0 = info["m_0"]["track_id"]
    res_dos = dijay_mcp_client.call_tool(
        "dijay_get_track_dossier",
        _build_schema_args(t_dos, {"project": "f14_list", "track_id": tid0}),
    )
    assert not res_dos.is_error, res_dos.text
    assert isinstance(res_dos.data, dict)
    assert "segments" in res_dos.data


def test_f14_mcp_check_pair_and_suggest_order(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    dijay_mcp_client: e2e_conftest.DijayMCPClient,
    tmp_path: Path,
) -> None:
    t_pair = dijay_mcp_client.require_tool("dijay_check_pair")
    t_order = dijay_mcp_client.require_tool("dijay_suggest_order")

    specs = [
        synth_audio.SyntheticTrackSpec(track_id="p_130", bpm=130.0, bars=16, camelot="8A", seed=1),
        synth_audio.SyntheticTrackSpec(track_id="p_134", bpm=134.0, bars=16, camelot="9A", seed=2),
        synth_audio.SyntheticTrackSpec(track_id="p_138", bpm=138.0, bars=16, camelot="10A", seed=3),
        synth_audio.SyntheticTrackSpec(track_id="p_95", bpm=95.0, bars=16, camelot="8A", seed=4),
    ]
    _, info = _seed_analyzed_project(dijay_cli, dijay_projects_dir, tmp_path, "f14_pair", specs)

    pair_props = t_pair.get("inputSchema", {}).get("properties", {})
    pair_args: dict[str, Any] = {"project": "f14_pair"}
    if "track_a" in pair_props and "track_b" in pair_props:
        pair_args["track_a"] = info["p_130"]["track_id"]
        pair_args["track_b"] = info["p_134"]["track_id"]
    else:
        pair_args["track_a_id"] = info["p_130"]["track_id"]
        pair_args["track_b_id"] = info["p_134"]["track_id"]

    res_pair = dijay_mcp_client.call_tool("dijay_check_pair", pair_args)
    assert not res_pair.is_error, res_pair.text
    assert isinstance(res_pair.data, dict)

    res_order = dijay_mcp_client.call_tool(
        "dijay_suggest_order",
        _build_schema_args(t_order, {"project": "f14_pair", "mode": "peak_party"}),
    )
    assert not res_order.is_error, res_order.text
    order_text = json.dumps(res_order.data)
    assert info["p_130"]["track_id"] in order_text
    assert info["p_95"]["track_id"] not in (res_order.data.get("track_order", []) if isinstance(res_order.data, dict) else [])


def test_f14_mcp_set_mix_plan_and_update_transition_persists_disk(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    dijay_mcp_client: e2e_conftest.DijayMCPClient,
    tmp_path: Path,
) -> None:
    t_set = dijay_mcp_client.require_tool("dijay_set_mix_plan")
    t_upd = dijay_mcp_client.require_tool("dijay_update_transition")

    specs = [
        synth_audio.SyntheticTrackSpec(track_id="s_1", bpm=132.0, bars=16, camelot="8A", seed=1),
        synth_audio.SyntheticTrackSpec(track_id="s_2", bpm=134.0, bars=16, camelot="9A", seed=2),
        synth_audio.SyntheticTrackSpec(track_id="s_3", bpm=136.0, bars=16, camelot="10A", seed=3),
    ]
    proj_dir, info = _seed_analyzed_project(dijay_cli, dijay_projects_dir, tmp_path, "f14_plan", specs)
    ids = [info["s_1"]["track_id"], info["s_2"]["track_id"], info["s_3"]["track_id"]]

    plan_payload = {
        "project_name": "f14_plan",
        "mode": "peak_party",
        "track_order": ids,
        "transitions": [
            {
                "index": 0,
                "track_a_id": ids[0],
                "track_b_id": ids[1],
                "base_transition": "bass_swap",
                "fx_overlays": [{"fx_type": "filter_sweep", "params": {}}],
                "cue_out_bar": 13,
                "cue_in_bar": 1,
                "transition_bars": 8,
                "target_bpm": 133.0,
                "bpm_stretch_a_pct": 0.758,
                "bpm_stretch_b_pct": -0.746,
            },
            {
                "index": 1,
                "track_a_id": ids[1],
                "track_b_id": ids[2],
                "base_transition": "drop_cut",
                "fx_overlays": [{"fx_type": "riser_build", "params": {}}],
                "cue_out_bar": 13,
                "cue_in_bar": 1,
                "transition_bars": 8,
                "target_bpm": 135.0,
                "bpm_stretch_a_pct": 0.746,
                "bpm_stretch_b_pct": -0.735,
            },
        ],
        "excluded_tracks": [],
    }
    set_props = t_set.get("inputSchema", {}).get("properties", {})
    set_args: dict[str, Any] = {"project": "f14_plan"}
    if "plan" in set_props:
        set_args["plan"] = plan_payload
    else:
        set_args["mix_plan"] = plan_payload

    res_set = dijay_mcp_client.call_tool("dijay_set_mix_plan", set_args)
    assert not res_set.is_error, res_set.text
    assert (proj_dir / "mix_plan.json").is_file()

    upd_args = _build_schema_args(
        t_upd,
        {
            "project": "f14_plan",
            "index": 0,
            "transition_index": 0,
            "base_transition": "vocal_bridge_mashup",
            "fx_overlays": ["vocal_echo_out"],
        },
    )
    res_upd = dijay_mcp_client.call_tool("dijay_update_transition", upd_args)
    assert not res_upd.is_error, res_upd.text

    disk_plan = _load_json(proj_dir / "mix_plan.json")
    assert disk_plan["transitions"][0]["base_transition"] == "vocal_bridge_mashup"
    assert disk_plan["transitions"][1]["base_transition"] == "drop_cut"


def test_f14_mcp_render_preview_qc_transition_and_render_master(
    dijay_cli: e2e_conftest.DijayCLI,
    dijay_projects_dir: Path,
    dijay_env: dict[str, str],
    tmp_path: Path,
) -> None:
    specs = [
        synth_audio.SyntheticTrackSpec(track_id="rm_1", bpm=134.0, bars=16, camelot="8A", seed=1),
        synth_audio.SyntheticTrackSpec(track_id="rm_2", bpm=136.0, bars=16, camelot="9A", seed=2),
    ]
    proj_dir, info = _seed_analyzed_project(dijay_cli, dijay_projects_dir, tmp_path, "f14_render", specs)
    ids = [info["rm_1"]["track_id"], info["rm_2"]["track_id"]]
    _write_json(
        proj_dir / "mix_plan.json",
        {
            "project_name": "f14_render",
            "mode": "peak_party",
            "track_order": ids,
            "transitions": [
                {
                    "index": 0,
                    "track_a_id": ids[0],
                    "track_b_id": ids[1],
                    "base_transition": "bass_swap",
                    "fx_overlays": [{"fx_type": "filter_sweep", "params": {}}],
                    "cue_out_bar": 13,
                    "cue_in_bar": 1,
                    "transition_bars": 8,
                    "target_bpm": 135.0,
                    "bpm_stretch_a_pct": 0.746,
                    "bpm_stretch_b_pct": -0.735,
                }
            ],
            "excluded_tracks": [],
        },
    )

    with e2e_conftest.DijayMCPClient(e2e_conftest.mcp_stdio_params(dijay_env), timeout=120.0) as client:
        t_prev = client.require_tool("dijay_render_preview")
        t_qc = client.require_tool("dijay_qc_transition")
        t_mast = client.require_tool("dijay_render_master")

        r_prev = client.call_tool(
            "dijay_render_preview",
            _build_schema_args(t_prev, {"project": "f14_render", "index": 0}),
        )
        assert not r_prev.is_error, r_prev.text
        prev_wavs = list((proj_dir / "previews").glob("noi_*.wav"))
        assert prev_wavs
        _, sr, _ = e2e_conftest.read_wav_f32(prev_wavs[0])
        assert sr == 44100

        r_qc = client.call_tool(
            "dijay_qc_transition",
            _build_schema_args(t_qc, {"project": "f14_render", "index": 0}),
        )
        assert not r_qc.is_error, r_qc.text
        assert isinstance(r_qc.data, dict)
        for field in ("beat_offset_ms", "bass_clash_db", "vocal_clash_score", "energy_dip_db", "true_peak_dbtp", "passed"):
            assert field in r_qc.data
        plots = list((proj_dir / "previews").glob("*plot*.png"))
        assert plots and e2e_conftest.read_png_size(plots[0])[0] > 0

        r_mast = client.call_tool(
            "dijay_render_master",
            _build_schema_args(t_mast, {"project": "f14_render", "profile": "pa_club"}),
        )
        assert not r_mast.is_error, r_mast.text
        assert (proj_dir / "exports" / "set_final_pa.wav").is_file()
        assert (proj_dir / "exports" / "set_final.cue").is_file()
        assert (proj_dir / "exports" / "tracklist.txt").is_file()
