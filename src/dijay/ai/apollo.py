"""Stage 2 AI Audio Restoration: Apollo Universal + 12s/2s Hann Overlap-Add."""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal

import numpy as np
import soundfile as sf

from dijay.config import DijaySettings, ProjectPaths, get_settings
from dijay.models import SourceTier, TrackAudit, atomic_write_json

APOLLO_PARAM_VERSION = "apollo_uni_v1"
APOLLO_UNI_HPARAMS: dict[str, int] = {
    "sr": 44100,
    "win": 20,
    "feature_dim": 384,
    "layer": 6,
}

_STRIP_PREFIXES = ("audio_model.", "module.", "_orig_mod.", "model.")


@dataclass(frozen=True)
class UpscaleDecision:
    """Decision on whether a track should run Apollo AI upscale."""

    track_id: str
    should_upscale: bool
    reason_code: Literal[
        "already_lossless",
        "already_high_quality",
        "needs_upscale",
        "forced",
    ]
    source_tier: SourceTier
    message: str


def evaluate_track_upscale(
    audit: TrackAudit,
    title: str = "",
    force_apollo: bool = False,
) -> UpscaleDecision:
    """Inspect a track's forensic audit and decide whether AI upscale should run or skip."""
    label = f"{audit.track_id} ({title})" if title else audit.track_id
    cutoff_khz = audit.spectral_cutoff_hz / 1000.0

    if force_apollo or audit.force_apollo:
        return UpscaleDecision(
            track_id=audit.track_id,
            should_upscale=True,
            reason_code="forced",
            source_tier=audit.source_tier,
            message=(
                f"[upscale] {label}: forcing Apollo AI upscale (--force-apollo, "
                f"tier={audit.source_tier.value}, cutoff={cutoff_khz:.1f} kHz)."
            ),
        )

    if audit.source_tier == SourceTier.LOSSLESS_VERIFIED and not audit.needs_apollo:
        return UpscaleDecision(
            track_id=audit.track_id,
            should_upscale=False,
            reason_code="already_lossless",
            source_tier=audit.source_tier,
            message=(
                f"[skip-lossless] {label}: already lossless "
                f"({audit.codec}, cutoff {cutoff_khz:.1f} kHz) — skipping AI upscale."
            ),
        )

    if audit.source_tier == SourceTier.HIGH_320_VERIFIED and not audit.needs_apollo:
        br_str = f" {audit.bitrate_kbps:.0f}kbps" if audit.bitrate_kbps > 0 else ""
        return UpscaleDecision(
            track_id=audit.track_id,
            should_upscale=False,
            reason_code="already_high_quality",
            source_tier=audit.source_tier,
            message=(
                f"[skip-high] {label}: already high quality "
                f"({audit.codec}{br_str}, cutoff {cutoff_khz:.1f} kHz) — skipping AI upscale."
            ),
        )

    return UpscaleDecision(
        track_id=audit.track_id,
        should_upscale=True,
        reason_code="needs_upscale",
        source_tier=audit.source_tier,
        message=(
            f"[upscale] {label}: compressed source {audit.source_type.value}/{audit.codec} "
            f"(cutoff {cutoff_khz:.1f} kHz) — Apollo AI upscale required."
        ),
    )


def _atomic_write_wav_f32(path: Path, audio_2xn: np.ndarray, sample_rate: int = 44100) -> None:
    """Atomically write a (2, N) float32 array as 44.1 kHz IEEE float WAV."""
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


def _pad_right_to(audio_2xn: np.ndarray, target_len: int) -> np.ndarray:
    """Pad (2, N) buffer on the right up to target_len without crashing on tiny N."""
    cur = audio_2xn
    while cur.shape[1] < target_len:
        needed = target_len - cur.shape[1]
        n = cur.shape[1]
        if n <= 1:
            pad_w = needed
            cur = np.pad(cur, ((0, 0), (0, pad_w)), mode="constant")
        else:
            step = min(needed, n - 1)
            cur = np.pad(cur, ((0, 0), (0, step)), mode="reflect")
    return cur


def overlap_add_process(
    audio_2xn: np.ndarray,
    process_fn: Callable[[np.ndarray], np.ndarray],
    sample_rate: int = 44100,
    chunk_sec: float = 12.0,
    overlap_sec: float = 2.0,
    min_samples: int = 882,
    progress_cb: Callable[[int, int], None] | None = None,
) -> np.ndarray:
    """Process a (2, N) float32 buffer in overlapping chunks with symmetric raised-cosine crossfade.

    - Chunk length ``C = round(chunk_sec * sample_rate)`` (default 12s).
    - Overlap length ``O = round(overlap_sec * sample_rate)`` (default 2s), ``2 * O <= C``.
    - Tail chunks for ``N > C`` slice the final ``C`` samples (real left context ``N - C : N``)
      and keep the trailing ``valid_len`` samples to eliminate zero-padding edge artifacts.
    - Guarantees exact ``(2, N)`` ``np.float32`` output parity and zero boundary clicks.
    """
    if audio_2xn.ndim != 2 or audio_2xn.shape[0] != 2:
        raise ValueError(f"Expected (2, N) stereo audio, got shape {audio_2xn.shape}")

    buf = np.asarray(audio_2xn, dtype=np.float32)
    n_samples = buf.shape[1]
    if n_samples == 0:
        return np.zeros((2, 0), dtype=np.float32)

    chunk_samples = int(round(chunk_sec * sample_rate))
    overlap_samples = int(round(overlap_sec * sample_rate))
    if chunk_samples <= 0:
        raise ValueError(f"chunk_sec must yield > 0 samples, got {chunk_samples}")
    if overlap_samples < 0 or 2 * overlap_samples > chunk_samples:
        raise ValueError(
            f"Invalid overlap {overlap_samples} for chunk {chunk_samples} (must satisfy 0 <= 2*O <= C)"
        )

    hop_samples = chunk_samples - overlap_samples

    if n_samples <= chunk_samples:
        inp = _pad_right_to(buf, min_samples) if n_samples < min_samples else buf
        raw_out = np.asarray(process_fn(inp), dtype=np.float32)
        if progress_cb is not None:
            progress_cb(1, 1)
        if raw_out.ndim != 2 or raw_out.shape[0] != 2 or raw_out.shape[1] < n_samples:
            raise ValueError(
                f"process_fn returned invalid shape {raw_out.shape}; expected (2, >= {n_samples})"
            )
        out = np.ascontiguousarray(raw_out[:, :n_samples], dtype=np.float32)
        if not np.isfinite(out).all():
            raise ValueError("Apollo process_fn produced non-finite values")
        return out

    starts = [0]
    while starts[-1] + chunk_samples < n_samples:
        starts.append(starts[-1] + hop_samples)

    if overlap_samples > 0:
        idx_arr = np.arange(overlap_samples, dtype=np.float64) + 0.5
        fade_in = 0.5 * (1.0 - np.cos(np.pi * idx_arr / float(overlap_samples)))
        fade_out = 1.0 - fade_in
    else:
        fade_in = np.empty(0, dtype=np.float64)
        fade_out = np.empty(0, dtype=np.float64)

    out_acc = np.zeros((2, n_samples), dtype=np.float64)
    w_acc = np.zeros(n_samples, dtype=np.float64)

    last_idx = len(starts) - 1
    for idx, start in enumerate(starts):
        end = min(start + chunk_samples, n_samples)
        valid_len = end - start

        if valid_len == chunk_samples:
            chunk_in = np.ascontiguousarray(buf[:, start:end], dtype=np.float32)
            raw_out = np.asarray(process_fn(chunk_in), dtype=np.float32)
            if raw_out.shape != (2, chunk_samples):
                raise ValueError(
                    f"Chunk output shape {raw_out.shape} != expected (2, {chunk_samples})"
                )
            chunk_out = raw_out
        else:
            chunk_in = np.ascontiguousarray(buf[:, n_samples - chunk_samples : n_samples], dtype=np.float32)
            raw_out = np.asarray(process_fn(chunk_in), dtype=np.float32)
            if raw_out.shape != (2, chunk_samples):
                raise ValueError(
                    f"Tail chunk output shape {raw_out.shape} != expected (2, {chunk_samples})"
                )
            chunk_out = raw_out[:, chunk_samples - valid_len : chunk_samples]

        w = np.ones(valid_len, dtype=np.float64)
        if idx > 0 and overlap_samples > 0:
            w[:overlap_samples] = fade_in
        if idx < last_idx and overlap_samples > 0:
            w[-overlap_samples:] = fade_out

        out_acc[:, start:end] += chunk_out.astype(np.float64) * w[None, :]
        w_acc[start:end] += w
        if progress_cb is not None:
            progress_cb(idx + 1, len(starts))

    if not np.all(w_acc > 0.0):
        raise RuntimeError("Overlap-add weight sum reached zero; check chunk/overlap geometry")

    out = np.ascontiguousarray((out_acc / w_acc[None, :]).astype(np.float32), dtype=np.float32)
    if out.shape != (2, n_samples) or not np.isfinite(out).all():
        raise ValueError("Overlap-add output failed shape or finiteness check")
    return out


def resolve_apollo_checkpoint(
    settings: DijaySettings | None = None,
    models_dir: Path | None = None,
) -> Path:
    """Locate ``apollo_model_uni.ckpt`` locally or fetch it from Hugging Face Space."""
    cfg = settings or get_settings()
    ckpt_name = cfg.apollo_checkpoint

    candidate_dirs: list[Path] = []
    if models_dir is not None:
        candidate_dirs.extend([models_dir, models_dir / "apollo"])
    env_models = os.environ.get("DIJAY_MODELS_DIR")
    if env_models:
        p = Path(env_models)
        candidate_dirs.extend([p, p / "apollo"])
    candidate_dirs.extend([Path("/workspace/models/apollo"), Path("models/apollo")])

    for d in candidate_dirs:
        candidate = d / ckpt_name
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate

    try:
        from huggingface_hub import hf_hub_download  # lazy import

        downloaded = hf_hub_download(
            repo_id=cfg.apollo_repo,
            repo_type="space",
            filename=f"weights/{ckpt_name}",
        )
        return Path(downloaded)
    except ImportError:
        import httpx

        target_dir = (models_dir / "apollo") if models_dir is not None else Path("models/apollo")
        target_dir.mkdir(parents=True, exist_ok=True)
        dest = target_dir / ckpt_name
        url = f"https://huggingface.co/spaces/{cfg.apollo_repo}/resolve/main/weights/{ckpt_name}"
        fd, tmp_name = tempfile.mkstemp(dir=str(target_dir), prefix=f".{ckpt_name}.", suffix=".part")
        os.close(fd)
        tmp_path = Path(tmp_name)
        try:
            with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as resp:
                resp.raise_for_status()
                with tmp_path.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 1024):
                        if chunk:
                            fh.write(chunk)
            os.replace(tmp_path, dest)
            return dest
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise


def _unwrap_state_dict(raw_ckpt: Any, target_keys: set[str]) -> dict[str, Any]:
    if isinstance(raw_ckpt, dict):
        for key in ("state_dict", "model_state_dict", "model"):
            if key in raw_ckpt and isinstance(raw_ckpt[key], dict):
                raw_sd = raw_ckpt[key]
                break
        else:
            raw_sd = raw_ckpt
    else:
        raise ValueError(f"Unsupported Apollo checkpoint format: {type(raw_ckpt)!r}")

    if set(raw_sd.keys()) == target_keys:
        return dict(raw_sd)

    cleaned: dict[str, Any] = {}
    for k, v in raw_sd.items():
        new_k = str(k)
        changed = True
        while changed:
            changed = False
            for prefix in _STRIP_PREFIXES:
                if new_k.startswith(prefix):
                    new_k = new_k[len(prefix) :]
                    changed = True
                    break
        cleaned[new_k] = v
    return cleaned


def detect_local_device() -> tuple[str, str]:
    """Detect best available local PyTorch compute device (CUDA GPU -> MPS GPU -> CPU)."""
    try:
        import torch  # lazy import
    except ImportError:
        return "cpu", "Local CPU"

    cuda = getattr(torch, "cuda", None)
    if cuda is not None and callable(getattr(cuda, "is_available", None)) and cuda.is_available():
        gpu_name = "CUDA"
        get_name = getattr(cuda, "get_device_name", None)
        if callable(get_name):
            try:
                gpu_name = str(get_name(0))
            except Exception:
                gpu_name = "CUDA"
        return "cuda", f"Local GPU ({gpu_name})"

    backends = getattr(torch, "backends", None)
    mps = getattr(backends, "mps", None) if backends is not None else None
    if mps is not None and callable(getattr(mps, "is_available", None)) and mps.is_available():
        return "mps", "Local GPU (Apple MPS)"

    return "cpu", "Local CPU"


def load_apollo_model(
    checkpoint_path: Path,
    device: str = "auto",
    hparams: dict[str, int] | None = None,
) -> tuple[Any, Any]:
    """Load Apollo model onto target device with strict state_dict verification."""
    try:
        import torch  # lazy import
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is not installed in the local environment for Local GPU/CPU AI upscale. "
            "Install it with: `uv sync --extra cpu-ai` (CPU) or "
            "`uv sync --extra gpu` (CUDA GPU)."
        ) from exc

    from dijay.ai.apollo_arch.apollo import Apollo  # lazy import

    params = dict(APOLLO_UNI_HPARAMS)
    if hparams:
        params.update(hparams)

    if device == "auto":
        resolved_device, _ = detect_local_device()
    else:
        resolved_device = device
    torch_device = torch.device(resolved_device)

    model = Apollo(
        sr=int(params["sr"]),
        win=int(params["win"]),
        feature_dim=int(params["feature_dim"]),
        layer=int(params["layer"]),
    )

    conf = torch.load(str(checkpoint_path), map_location="cpu", weights_only=False)
    state_dict = _unwrap_state_dict(conf, set(model.state_dict().keys()))
    model.load_state_dict(state_dict, strict=True)
    model.to(torch_device)
    model.eval()
    return model, torch_device


def _is_apollo_cache_valid(
    apollo_wav: Path,
    apollo_meta: Path,
    sha256: str | None,
    settings: DijaySettings,
    expected_samples: int,
) -> bool:
    if not apollo_wav.is_file() or not apollo_meta.is_file():
        return False
    try:
        meta = json.loads(apollo_meta.read_text(encoding="utf-8"))
        info = sf.info(str(apollo_wav))
    except Exception:
        return False

    if sha256 is not None and meta.get("sha256") != sha256:
        return False
    if (
        meta.get("apollo_checkpoint") != settings.apollo_checkpoint
        or meta.get("param_version") != APOLLO_PARAM_VERSION
        or float(meta.get("chunk_sec", -1.0)) != float(settings.apollo_chunk_sec)
        or float(meta.get("overlap_sec", -1.0)) != float(settings.apollo_overlap_sec)
        or int(meta.get("num_samples", -1)) != expected_samples
    ):
        return False
    return (
        info.samplerate == settings.sample_rate
        and info.channels == settings.channels
        and info.subtype == "FLOAT"
        and info.frames == expected_samples
    )


def is_apollo_track_cached(
    paths: ProjectPaths,
    audit: TrackAudit,
    settings: DijaySettings | None = None,
) -> bool:
    """Return True if a valid cached apollo.wav exists for this audited track."""
    cfg = settings or get_settings()
    if audit.decoded_path is None:
        return False
    decoded_path = Path(audit.decoded_path)
    if not decoded_path.is_absolute():
        decoded_path = paths.root / decoded_path
    if not decoded_path.is_file():
        return False
    try:
        expected_samples = sf.info(str(decoded_path)).frames
    except Exception:
        return False
    apollo_wav = paths.apollo_wav_for(audit.sha256)
    apollo_meta = paths.cache_for(audit.sha256) / "apollo_meta.json"
    return _is_apollo_cache_valid(
        apollo_wav=apollo_wav,
        apollo_meta=apollo_meta,
        sha256=audit.sha256,
        settings=cfg,
        expected_samples=expected_samples,
    )


def restore_with_apollo(
    input_wav: Path,
    output_wav: Path,
    settings: DijaySettings | None = None,
    checkpoint_path: Path | None = None,
    models_dir: Path | None = None,
    device: str = "auto",
    model_bundle: tuple[Any, Any] | None = None,
    force: bool = False,
    sha256: str | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[Path, bool]:
    """Run Apollo Universal restoration with 12s/2s Hann overlap-add on a decoded float32 WAV."""
    cfg = settings or get_settings()
    info = sf.info(str(input_wav))
    if info.samplerate != cfg.sample_rate:
        raise ValueError(
            f"Expected {cfg.sample_rate} Hz input for Apollo, got {info.samplerate} Hz ({input_wav})"
        )

    apollo_meta_path = output_wav.parent / "apollo_meta.json"
    if not force and _is_apollo_cache_valid(
        output_wav, apollo_meta_path, sha256=sha256, settings=cfg, expected_samples=info.frames
    ):
        return output_wav, True

    data_nx2, sr = sf.read(str(input_wav), dtype="float32", always_2d=True)
    if data_nx2.shape[1] == 1:
        data_nx2 = np.repeat(data_nx2, 2, axis=1)
    elif data_nx2.shape[1] > 2:
        data_nx2 = data_nx2[:, :2]
    audio_2xn = np.ascontiguousarray(data_nx2.T, dtype=np.float32)

    import torch  # lazy import

    if model_bundle is None:
        ckpt = checkpoint_path or resolve_apollo_checkpoint(cfg, models_dir=models_dir)
        model, torch_device = load_apollo_model(ckpt, device=device)
    else:
        model, torch_device = model_bundle

    def _infer_chunk(chunk_2xc: np.ndarray) -> np.ndarray:
        x_tensor = torch.from_numpy(np.ascontiguousarray(chunk_2xc)).unsqueeze(0).to(
            torch_device, dtype=torch.float32
        )
        amp_ctx = (
            torch.amp.autocast("cuda", dtype=torch.bfloat16)
            if torch_device.type == "cuda"
            else contextlib.nullcontext()
        )
        with torch.inference_mode(), amp_ctx:
            y_tensor = model(x_tensor)
        return y_tensor[0].detach().float().cpu().numpy()

    restored_2xn = overlap_add_process(
        audio_2xn,
        _infer_chunk,
        sample_rate=sr,
        chunk_sec=cfg.apollo_chunk_sec,
        overlap_sec=cfg.apollo_overlap_sec,
        progress_cb=progress_cb,
    )

    _atomic_write_wav_f32(output_wav, restored_2xn, sample_rate=sr)
    atomic_write_json(
        apollo_meta_path,
        {
            "sha256": sha256 or "",
            "apollo_checkpoint": cfg.apollo_checkpoint,
            "param_version": APOLLO_PARAM_VERSION,
            "chunk_sec": cfg.apollo_chunk_sec,
            "overlap_sec": cfg.apollo_overlap_sec,
            "sample_rate": sr,
            "channels": 2,
            "num_samples": restored_2xn.shape[1],
        },
    )
    return output_wav, True


def restore_track_apollo(
    paths: ProjectPaths,
    audit: TrackAudit,
    settings: DijaySettings | None = None,
    force_apollo: bool = False,
    force: bool = False,
    device: str = "auto",
    model_bundle: tuple[Any, Any] | None = None,
    checkpoint_path: Path | None = None,
    models_dir: Path | None = None,
    progress_cb: Callable[[int, int], None] | None = None,
) -> tuple[Path, bool]:
    """Restore a track via Apollo only if required by audit tier or ``force_apollo``."""
    cfg = settings or get_settings()
    if audit.decoded_path is None:
        raise ValueError(f"Track {audit.track_id} has no decoded_path; run Stage 1 decode first.")

    decoded_path = Path(audit.decoded_path)
    if not decoded_path.is_absolute():
        decoded_path = paths.root / decoded_path

    decision = evaluate_track_upscale(audit, force_apollo=force_apollo)
    if not decision.should_upscale:
        return decoded_path, False

    apollo_wav = paths.apollo_wav_for(audit.sha256)
    return restore_with_apollo(
        input_wav=decoded_path,
        output_wav=apollo_wav,
        settings=cfg,
        checkpoint_path=checkpoint_path,
        models_dir=models_dir,
        device=device,
        model_bundle=model_bundle,
        force=force,
        sha256=audit.sha256,
        progress_cb=progress_cb,
    )
