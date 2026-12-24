"""GPU/CPU batch worker for Stage 2 & 3A: Apollo -> Stems -> Structure -> Lyrics."""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import traceback
from pathlib import Path
from typing import Any, Callable

if Path("/workspace/.hf_home").exists():
    os.environ.setdefault("HF_HOME", "/workspace/.hf_home")

# Ensure src/ is importable when run directly as `python worker/gpu_batch.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from dijay.analysis.lyrics import LYRICS_PARAM_VERSION  # noqa: E402
from dijay.config import DijaySettings, get_settings  # noqa: E402
from dijay.models import StemPreset, atomic_write_json  # noqa: E402


def _resolve_device(requested: str) -> str:
    if requested != "auto":
        return requested
    try:
        import torch  # lazy import

        if torch.cuda.is_available():
            return "cuda"
        backends = getattr(torch, "backends", None)
        mps = getattr(backends, "mps", None) if backends is not None else None
        if mps is not None and callable(getattr(mps, "is_available", None)) and mps.is_available():
            return "mps"
        return "cpu"
    except ImportError:
        return "cpu"


def _release_memory_between_tracks() -> None:
    gc.collect()
    try:
        import torch  # lazy import

        cuda = getattr(torch, "cuda", None)
        if cuda is not None and callable(getattr(cuda, "is_available", None)) and cuda.is_available():
            empty_cache = getattr(cuda, "empty_cache", None)
            if callable(empty_cache):
                empty_cache()
    except ImportError:
        pass


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else None
    except Exception:
        return None


def _mtime_ns_or_none(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns if path.is_file() else None
    except OSError:
        return None


def _is_lyrics_cache_valid(
    lyrics_json: Path,
    lyrics_meta_json: Path,
    expected_meta: dict[str, Any],
) -> bool:
    cached_lyrics = _read_json_dict(lyrics_json)
    cached_meta = _read_json_dict(lyrics_meta_json)
    if cached_lyrics is None or cached_meta is None:
        return False
    return (
        cached_meta.get("param_version") == LYRICS_PARAM_VERSION
        and cached_meta == expected_meta
    )


def run_batch(
    manifest_path: Path,
    output_dir: Path | None = None,
    preset: str | None = None,
    force_apollo: bool = False,
    device: str = "auto",
    models_dir: Path | None = None,
    force: bool = False,
    upscale_only: bool = False,
    apollo_fn: Callable[..., tuple[Path, bool]] | None = None,
    stems_fn: Callable[..., dict[str, Path]] | None = None,
    structure_fn: Callable[..., dict[str, Any]] | None = None,
    lyrics_fn: Callable[..., dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Process all tracks listed in ``manifest_path`` through Apollo -> Stems -> allin1 -> Whisper."""
    from dijay.ai.apollo import (  # lazy import
        load_apollo_model,
        resolve_apollo_checkpoint,
        restore_with_apollo,
    )
    from dijay.ai.stems import separate_stems  # lazy import
    from dijay.analysis.lyrics import transcribe_vocals_lyrics  # lazy import
    from dijay.analysis.structure import analyze_structure  # lazy import

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    base_dir = manifest_path.parent
    cache_root = output_dir or (base_dir / "cache")
    cache_root.mkdir(parents=True, exist_ok=True)

    settings = get_settings()
    if manifest.get("roformer_model"):
        settings.roformer_model = str(manifest["roformer_model"])
    if manifest.get("demucs_model"):
        settings.demucs_model = str(manifest["demucs_model"])
    if manifest.get("apollo_checkpoint"):
        settings.apollo_checkpoint = str(manifest["apollo_checkpoint"])
    if manifest.get("apollo_chunk_sec") is not None:
        settings.apollo_chunk_sec = float(manifest["apollo_chunk_sec"])
    if manifest.get("apollo_overlap_sec") is not None:
        settings.apollo_overlap_sec = float(manifest["apollo_overlap_sec"])

    if preset is not None:
        effective_preset = StemPreset(preset)
    elif manifest.get("preset") is not None:
        effective_preset = StemPreset(str(manifest["preset"]))
    else:
        effective_preset = StemPreset(settings.stem_preset)
    effective_force_apollo = bool(force_apollo or manifest.get("force_apollo", False))
    effective_upscale_only = bool(upscale_only or manifest.get("upscale_only", False))
    whisper_model = str(manifest.get("whisper_model", settings.whisper_model))
    whisper_language = manifest.get("whisper_language", settings.whisper_language)
    bpm_min = float(manifest.get("bpm_min", settings.bpm_min))
    bpm_max = float(manifest.get("bpm_max", settings.bpm_max))

    resolved_models_dir = models_dir
    if resolved_models_dir is None and manifest.get("models_dir"):
        p = Path(str(manifest["models_dir"]))
        if p.exists():
            resolved_models_dir = p
    if resolved_models_dir is None:
        env_m = os.environ.get("DIJAY_MODELS_DIR")
        if env_m and Path(env_m).exists():
            resolved_models_dir = Path(env_m)
        elif Path("/workspace/models").exists():
            resolved_models_dir = Path("/workspace/models")

    apollo_ckpt_path: Path | None = None
    if manifest.get("apollo_model_path"):
        p = Path(str(manifest["apollo_model_path"]))
        if p.is_file():
            apollo_ckpt_path = p

    resolved_device = _resolve_device(device)
    tracks = list(manifest.get("tracks") or [])

    # Pre-load Apollo model once if using real Apollo backend and at least one track needs it
    shared_apollo_bundle: tuple[Any, Any] | None = None
    any_needs_apollo = any(
        effective_force_apollo or bool(t.get("needs_apollo", False)) for t in tracks
    )
    if apollo_fn is None and any_needs_apollo:
        ckpt = apollo_ckpt_path or resolve_apollo_checkpoint(settings, models_dir=resolved_models_dir)
        print(f"[worker] Loading Apollo model from {ckpt} on {resolved_device}...", flush=True)
        shared_apollo_bundle = load_apollo_model(ckpt, device=resolved_device)

    apollo_runner = apollo_fn or restore_with_apollo
    stems_runner = stems_fn or separate_stems
    structure_runner = structure_fn or analyze_structure
    lyrics_runner = lyrics_fn or transcribe_vocals_lyrics

    results: list[dict[str, Any]] = []
    failed_count = 0

    for idx, entry in enumerate(tracks, start=1):
        track_id = str(entry["track_id"])
        sha256 = str(entry["sha256"])
        dec_rel = Path(str(entry["decoded_path"]))
        decoded_wav = dec_rel if dec_rel.is_absolute() else (base_dir / dec_rel)
        track_cache = cache_root / sha256
        stems_dir = track_cache / "stems"
        analysis_dir = track_cache / "analysis"
        analysis_dir.mkdir(parents=True, exist_ok=True)

        print(f"[worker] ({idx}/{len(tracks)}) Processing {track_id} ({sha256[:12]})...", flush=True)
        try:
            if not decoded_wav.is_file():
                raise FileNotFoundError(f"Decoded WAV not found: {decoded_wav}")

            # Step A: Apollo Universal
            run_apollo = effective_force_apollo or bool(entry.get("needs_apollo", False))
            apollo_wav = track_cache / "apollo.wav"
            if run_apollo:
                print(f"[worker]   Step A: Apollo restoration -> {apollo_wav.name}", flush=True)
                if apollo_fn is not None:
                    working_wav, apollo_applied = apollo_runner(
                        input_wav=decoded_wav,
                        output_wav=apollo_wav,
                        settings=settings,
                        device=resolved_device,
                        force=force,
                        sha256=sha256,
                    )
                else:
                    working_wav, apollo_applied = apollo_runner(
                        input_wav=decoded_wav,
                        output_wav=apollo_wav,
                        settings=settings,
                        checkpoint_path=apollo_ckpt_path,
                        models_dir=resolved_models_dir,
                        device=resolved_device,
                        model_bundle=shared_apollo_bundle,
                        force=force,
                        sha256=sha256,
                    )
            else:
                tier = str(entry.get("source_tier") or "verified")
                if tier == "lossless_verified":
                    print(
                        f"[worker]   Step A: Apollo skipped — {track_id} đã đạt chất lượng Lossless sẵn",
                        flush=True,
                    )
                else:
                    print(f"[worker]   Step A: Apollo skipped (verified tier: {tier})", flush=True)
                working_wav = decoded_wav
                apollo_applied = False

            if effective_upscale_only:
                results.append(
                    {
                        "track_id": track_id,
                        "sha256": sha256,
                        "status": "ok",
                        "apollo_applied": apollo_applied,
                        "upscale_only": True,
                    }
                )
                print(
                    f"[worker]   Done {track_id} (upscale_only, apollo_applied={apollo_applied})",
                    flush=True,
                )
                continue

            # Step B: 4-Stem Separation
            print(f"[worker]   Step B: 4-stem separation ({effective_preset.value})", flush=True)
            stem_paths = stems_runner(
                audio_path=working_wav,
                stems_dir=stems_dir,
                sha256=sha256,
                preset=effective_preset,
                apollo_applied=apollo_applied,
                settings=settings,
                device=resolved_device,
                models_dir=resolved_models_dir,
                force=force,
            )

            # Step C: Structure & Beatgrid
            structure_json = analysis_dir / "structure.json"
            structure_meta_json = analysis_dir / "structure_meta.json"
            expected_struct_meta = {
                "sha256": sha256,
                "apollo_applied": bool(apollo_applied),
                "preset": effective_preset.value,
                "bpm_min": float(bpm_min),
                "bpm_max": float(bpm_max),
                "working_wav_mtime_ns": _mtime_ns_or_none(working_wav),
                "stems_meta_mtime_ns": _mtime_ns_or_none(stems_dir / "stems_meta.json"),
            }
            cached_struct = None if force else _read_json_dict(structure_json)
            cached_struct_meta = None if force else _read_json_dict(structure_meta_json)
            if cached_struct is not None and cached_struct_meta == expected_struct_meta:
                print("[worker]   Step C: Structure cache hit", flush=True)
                structure_data = cached_struct
            else:
                print("[worker]   Step C: Structure & beatgrid (allin1)", flush=True)
                structure_data = structure_runner(
                    audio_path=working_wav,
                    stems_dir=stems_dir,
                    bpm_min=bpm_min,
                    bpm_max=bpm_max,
                    device=resolved_device,
                    track_id=track_id,
                    sha256=sha256,
                )
                atomic_write_json(structure_json, structure_data)
                atomic_write_json(structure_meta_json, expected_struct_meta)

            # Step D: Word-Level Vocal Lyrics
            lyrics_json = analysis_dir / "lyrics.json"
            lyrics_meta_json = analysis_dir / "lyrics_meta.json"
            vocals_wav = stem_paths.get("vocals") or (stems_dir / "vocals.wav")
            expected_lyrics_meta = {
                "sha256": sha256,
                "apollo_applied": bool(apollo_applied),
                "preset": effective_preset.value,
                "whisper_model": whisper_model,
                "whisper_language": whisper_language,
                "param_version": LYRICS_PARAM_VERSION,
                "vocals_mtime_ns": _mtime_ns_or_none(vocals_wav),
                "structure_mtime_ns": _mtime_ns_or_none(structure_json),
            }
            if not force and _is_lyrics_cache_valid(lyrics_json, lyrics_meta_json, expected_lyrics_meta):
                print("[worker]   Step D: Lyrics cache hit", flush=True)
                lyrics_data = _read_json_dict(lyrics_json) or {}
            else:
                print("[worker]   Step D: Vocal lyrics (faster-whisper)", flush=True)
                lyrics_data = lyrics_runner(
                    vocals_wav=vocals_wav,
                    beats=list(structure_data.get("beats") or []),
                    downbeats=list(structure_data.get("downbeats") or []),
                    bpm=float(structure_data.get("bpm", 132.0)),
                    model_size=whisper_model,
                    language=whisper_language,
                    device=resolved_device,
                    track_id=track_id,
                    sha256=sha256,
                )
                atomic_write_json(lyrics_json, lyrics_data)
                atomic_write_json(lyrics_meta_json, expected_lyrics_meta)

            results.append(
                {
                    "track_id": track_id,
                    "sha256": sha256,
                    "status": "ok",
                    "apollo_applied": apollo_applied,
                    "preset": effective_preset.value,
                    "raw_bpm": structure_data.get("raw_bpm"),
                    "bpm": structure_data.get("bpm"),
                    "word_count": len(lyrics_data.get("words") or []),
                }
            )
            print(
                f"[worker]   Done {track_id}: bpm={structure_data.get('bpm')} "
                f"(raw={structure_data.get('raw_bpm')}), words={len(lyrics_data.get('words') or [])}",
                flush=True,
            )
        except Exception as exc:
            failed_count += 1
            tb = traceback.format_exc()
            print(f"[worker]   ERROR on {track_id}: {exc}\n{tb}", file=sys.stderr, flush=True)
            results.append(
                {
                    "track_id": track_id,
                    "sha256": sha256,
                    "status": "error",
                    "error": str(exc),
                    "traceback": tb,
                }
            )
        finally:
            _release_memory_between_tracks()

    summary = {
        "project_name": manifest.get("project_name", ""),
        "preset": effective_preset.value,
        "force_apollo": effective_force_apollo,
        "device": resolved_device,
        "total": len(tracks),
        "succeeded": len(tracks) - failed_count,
        "failed": failed_count,
        "results": results,
    }
    atomic_write_json(cache_root / "batch_summary.json", summary)

    if failed_count > 0:
        raise RuntimeError(f"Batch finished with {failed_count} failed track(s); see {cache_root / 'batch_summary.json'}")
    return summary


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    args_in = list(argv if argv is not None else sys.argv[1:])
    if args_in and args_in[0] == "process-batch":
        args_in = args_in[1:]
    parser = argparse.ArgumentParser(description="dijay GPU/CPU batch worker")
    parser.add_argument("--manifest", required=True, type=Path, help="Path to manifest.json")
    parser.add_argument("--output-dir", default=None, type=Path, help="Cache output directory")
    parser.add_argument(
        "--preset",
        default=None,
        choices=["pro_hybrid", "fast_demucs"],
        help="Override manifest stem preset (pro_hybrid or fast_demucs)",
    )
    parser.add_argument("--force-apollo", action="store_true", help="Force Apollo restoration")
    parser.add_argument(
        "--upscale-only",
        action="store_true",
        help="Run only Step A (Apollo AI upscale) and skip stems/structure/lyrics",
    )
    parser.add_argument("--device", default="auto", help="Execution device: auto, cuda, cpu")
    parser.add_argument("--force", action="store_true", help="Recompute ignoring cache")
    return parser.parse_args(args_in)


def main(argv: list[str] | None = None) -> None:
    ns = _parse_args(argv)
    run_batch(
        manifest_path=ns.manifest,
        output_dir=ns.output_dir,
        preset=ns.preset,
        force_apollo=ns.force_apollo,
        device=ns.device,
        force=ns.force,
        upscale_only=ns.upscale_only,
    )


if __name__ == "__main__":
    main()
