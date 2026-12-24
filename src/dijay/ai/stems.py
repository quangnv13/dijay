"""Stage 2 4-Stem Separation: pro_hybrid (BS-RoFormer + htdemucs_ft) and fast_demucs."""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Callable

import numpy as np
import soundfile as sf

from dijay.config import DijaySettings, get_settings
from dijay.models import StemPreset, atomic_write_json

STEM_NAMES: tuple[str, ...] = ("drums", "bass", "vocals", "other")
STEMS_PARAM_VERSION = "stems_v1"


def _atomic_write_wav_f32(path: Path, audio_2xn: np.ndarray, sample_rate: int = 44100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp.wav",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        data_nx2 = np.ascontiguousarray(audio_2xn.T, dtype=np.float32)
        sf.write(str(tmp_path), data_nx2, sample_rate, format="WAV", subtype="FLOAT")
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _align_stem_length(stem_2xm: np.ndarray, target_samples: int) -> np.ndarray:
    arr = np.asarray(stem_2xm, dtype=np.float32)
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=0)
    elif arr.ndim == 2 and arr.shape[0] != 2 and arr.shape[1] == 2:
        arr = arr.T.copy()
    if arr.ndim != 2 or arr.shape[0] != 2:
        raise ValueError(f"Expected stereo stem shape (2, N), got {arr.shape}")

    cur = arr.shape[1]
    if cur == target_samples:
        return np.ascontiguousarray(arr, dtype=np.float32)
    if cur > target_samples:
        return np.ascontiguousarray(arr[:, :target_samples], dtype=np.float32)
    pad = np.zeros((2, target_samples - cur), dtype=np.float32)
    return np.ascontiguousarray(np.concatenate([arr, pad], axis=1), dtype=np.float32)


def _is_stems_cache_valid(
    stems_dir: Path,
    sha256: str,
    preset: StemPreset,
    apollo_applied: bool,
    settings: DijaySettings,
    num_samples: int,
) -> bool:
    meta_path = stems_dir / "stems_meta.json"
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False

    if (
        meta.get("sha256") != sha256
        or meta.get("preset") != preset.value
        or bool(meta.get("apollo_applied")) != bool(apollo_applied)
        or meta.get("demucs_model") != settings.demucs_model
        or meta.get("param_version") != STEMS_PARAM_VERSION
        or int(meta.get("sample_rate", -1)) != settings.sample_rate
        or int(meta.get("num_samples", -1)) != num_samples
    ):
        return False

    if preset == StemPreset.PRO_HYBRID and meta.get("roformer_model") != settings.roformer_model:
        return False

    for name in STEM_NAMES:
        wav_path = stems_dir / f"{name}.wav"
        if not wav_path.is_file():
            return False
        try:
            info = sf.info(str(wav_path))
        except Exception:
            return False
        if (
            info.samplerate != settings.sample_rate
            or info.channels != settings.channels
            or info.subtype != "FLOAT"
            or info.frames != num_samples
        ):
            return False
    return True


def _resolve_roformer_model_dir(models_dir: Path | None) -> Path:
    candidates: list[Path] = []
    if models_dir is not None:
        candidates.extend([models_dir / "audio_separator", models_dir])
    env_models = os.environ.get("DIJAY_MODELS_DIR")
    if env_models:
        p = Path(env_models)
        candidates.extend([p / "audio_separator", p])
    candidates.append(Path("/workspace/models/audio_separator"))
    for c in candidates:
        if c.is_dir():
            return c
    target = candidates[0] if candidates else Path("/workspace/models/audio_separator")
    target.mkdir(parents=True, exist_ok=True)
    return target


def _extract_vocals_bs_roformer(
    mix_2xn: np.ndarray,
    settings: DijaySettings,
    device: str,
    models_dir: Path | None = None,
) -> np.ndarray:
    """Extract clean vocals using BS-RoFormer with peak normalization disabled."""
    from audio_separator.separator import Separator  # lazy import

    n_samples = mix_2xn.shape[1]
    model_dir = _resolve_roformer_model_dir(models_dir)

    # audio-separator>=0.49 requires 0 < normalization_threshold <= 1.0.
    # Scale input <= 0.95 if needed so normalization_threshold=1.0 never alters relative stem gain.
    mix_peak = float(np.max(np.abs(mix_2xn))) if mix_2xn.size else 0.0
    if mix_peak > 0.95:
        gain_scale = 0.95 / mix_peak
        sep_mix_2xn = np.ascontiguousarray((mix_2xn * gain_scale).astype(np.float32))
    else:
        gain_scale = 1.0
        sep_mix_2xn = mix_2xn

    with tempfile.TemporaryDirectory(prefix="dijay_roformer_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        sep = Separator(
            model_file_dir=str(model_dir),
            output_dir=str(tmp_dir),
            output_format="WAV",
            normalization_threshold=1.0,
            amplification_threshold=0.0,
            sample_rate=settings.sample_rate,
            use_soundfile=True,
            use_autocast=(device == "cuda"),
        )
        sep.load_model(model_filename=settings.roformer_model)

        if hasattr(sep, "separate_numpy"):
            res = sep.separate_numpy(
                np.ascontiguousarray(sep_mix_2xn.T, dtype=np.float32),
                sample_rate=settings.sample_rate,
            )
            vocals_arr: np.ndarray | None = None
            if isinstance(res, dict):
                for key, val in res.items():
                    if "vocal" in str(key).lower():
                        vocals_arr = np.asarray(val, dtype=np.float32)
                        break
            elif isinstance(res, (list, tuple)) and res:
                vocals_arr = np.asarray(res[0], dtype=np.float32)

            if vocals_arr is not None:
                out_voc = _align_stem_length(vocals_arr, n_samples)
                if gain_scale != 1.0:
                    out_voc = np.ascontiguousarray((out_voc / gain_scale).astype(np.float32))
                return out_voc

        in_wav = tmp_dir / "mix_input.wav"
        _atomic_write_wav_f32(in_wav, sep_mix_2xn, sample_rate=settings.sample_rate)
        output_files = sep.separate(str(in_wav))
        vocals_file: Path | None = None
        for f in output_files:
            p = Path(f)
            if not p.is_absolute():
                p = tmp_dir / p
            if "vocal" in p.name.lower() and p.is_file():
                vocals_file = p
                break
        if vocals_file is None:
            raise RuntimeError(
                f"BS-RoFormer did not produce a vocals file; outputs={output_files}"
            )
        voc_nx2, _ = sf.read(str(vocals_file), dtype="float32", always_2d=True)
        out_voc = _align_stem_length(voc_nx2.T, n_samples)
        if gain_scale != 1.0:
            out_voc = np.ascontiguousarray((out_voc / gain_scale).astype(np.float32))
        return out_voc


def _separate_htdemucs(
    audio_2xn: np.ndarray,
    settings: DijaySettings,
    device: str,
) -> dict[str, np.ndarray]:
    """Run 4-stem htdemucs_ft separation via demucs.api.Separator."""
    import demucs.api  # lazy import
    import torch  # lazy import

    n_samples = audio_2xn.shape[1]
    sep = demucs.api.Separator(
        model=settings.demucs_model,
        device=device,
        shifts=1,
        split=True,
        overlap=0.25,
        progress=False,
    )
    tensor_in = torch.from_numpy(np.ascontiguousarray(audio_2xn, dtype=np.float32))
    _, stems_dict = sep.separate_tensor(tensor_in, sr=settings.sample_rate)
    out: dict[str, np.ndarray] = {}
    for name in STEM_NAMES:
        stem_t = stems_dict[name]
        arr = stem_t.detach().float().cpu().numpy()
        out[name] = _align_stem_length(arr, n_samples)
    return out


def separate_stems(
    audio_path: Path,
    stems_dir: Path,
    sha256: str,
    preset: StemPreset | str = StemPreset.PRO_HYBRID,
    apollo_applied: bool = False,
    settings: DijaySettings | None = None,
    device: str = "auto",
    models_dir: Path | None = None,
    force: bool = False,
    roformer_fn: Callable[[np.ndarray, DijaySettings, str, Path | None], np.ndarray] | None = None,
    demucs_fn: Callable[[np.ndarray, DijaySettings, str], dict[str, np.ndarray]] | None = None,
) -> dict[str, Path]:
    """Separate a 44.1 kHz stereo float32 WAV into ``drums``, ``bass``, ``vocals``, ``other``.

    - ``pro_hybrid``: BS-RoFormer extracts clean ``vocals`` (with peak normalization disabled),
      ``instrumental = mix - vocals``, then ``htdemucs_ft`` splits ``instrumental`` into
      ``drums``, ``bass``, and ``other = demucs_other + demucs_vocals`` for phase coherence.
    - ``fast_demucs``: single-pass ``htdemucs_ft`` 4-stem separation.
    """
    cfg = settings or get_settings()
    preset_enum = preset if isinstance(preset, StemPreset) else StemPreset(preset)

    info = sf.info(str(audio_path))
    if info.samplerate != cfg.sample_rate:
        raise ValueError(
            f"Expected {cfg.sample_rate} Hz input for stem separation, got {info.samplerate} Hz"
        )
    n_samples = info.frames

    if not force and _is_stems_cache_valid(
        stems_dir=stems_dir,
        sha256=sha256,
        preset=preset_enum,
        apollo_applied=apollo_applied,
        settings=cfg,
        num_samples=n_samples,
    ):
        return {name: stems_dir / f"{name}.wav" for name in STEM_NAMES}

    data_nx2, sr = sf.read(str(audio_path), dtype="float32", always_2d=True)
    if data_nx2.shape[1] == 1:
        data_nx2 = np.repeat(data_nx2, 2, axis=1)
    elif data_nx2.shape[1] > 2:
        data_nx2 = data_nx2[:, :2]
    mix_2xn = np.ascontiguousarray(data_nx2.T, dtype=np.float32)

    resolved_device = device
    if resolved_device == "auto":
        try:
            import torch  # lazy import

            resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            resolved_device = "cpu"

    roformer_impl = roformer_fn or _extract_vocals_bs_roformer
    demucs_impl = demucs_fn or _separate_htdemucs

    if preset_enum == StemPreset.PRO_HYBRID:
        vocals = _align_stem_length(
            roformer_impl(mix_2xn, cfg, resolved_device, models_dir), n_samples
        )
        instrumental = np.ascontiguousarray((mix_2xn - vocals).astype(np.float32))
        dm = demucs_impl(instrumental, cfg, resolved_device)
        drums = _align_stem_length(dm["drums"], n_samples)
        bass = _align_stem_length(dm["bass"], n_samples)
        dm_other = _align_stem_length(dm["other"], n_samples)
        dm_voc_resid = _align_stem_length(dm["vocals"], n_samples)
        other = np.ascontiguousarray((dm_other + dm_voc_resid).astype(np.float32))
    else:
        dm = demucs_impl(mix_2xn, cfg, resolved_device)
        drums = _align_stem_length(dm["drums"], n_samples)
        bass = _align_stem_length(dm["bass"], n_samples)
        vocals = _align_stem_length(dm["vocals"], n_samples)
        other = _align_stem_length(dm["other"], n_samples)

    stems_map: dict[str, np.ndarray] = {
        "drums": drums,
        "bass": bass,
        "vocals": vocals,
        "other": other,
    }

    stems_dir.mkdir(parents=True, exist_ok=True)
    out_paths: dict[str, Path] = {}
    for name, arr in stems_map.items():
        if arr.shape != (2, n_samples) or arr.dtype != np.float32 or not np.isfinite(arr).all():
            raise ValueError(f"Stem '{name}' failed (2, {n_samples}) float32 finiteness invariant")
        wav_path = stems_dir / f"{name}.wav"
        _atomic_write_wav_f32(wav_path, arr, sample_rate=sr)
        out_paths[name] = wav_path

    atomic_write_json(
        stems_dir / "stems_meta.json",
        {
            "sha256": sha256,
            "preset": preset_enum.value,
            "apollo_applied": bool(apollo_applied),
            "roformer_model": cfg.roformer_model,
            "demucs_model": cfg.demucs_model,
            "param_version": STEMS_PARAM_VERSION,
            "sample_rate": sr,
            "channels": 2,
            "num_samples": n_samples,
        },
    )
    return out_paths
