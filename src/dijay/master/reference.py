"""Stage 5 Optional Reference Mastering via Matchering 2.0 (30-60% blend)."""

from __future__ import annotations

import logging
import math
import subprocess
import tempfile
from pathlib import Path

import matchering as mg
import numpy as np
import soundfile as sf

from dijay import CHANNELS, SAMPLE_RATE
from dijay.ingest.audit import probe_raw_audio
from dijay.master.stem_dsp import measure_true_peak_2xn_dbtp, validate_stereo_f32

logger = logging.getLogger(__name__)

MIN_REFERENCE_BLEND: float = 0.30
MAX_REFERENCE_BLEND: float = 0.60
DEFAULT_REFERENCE_BLEND: float = 0.45


def _probe_reference_duration(ref_path: Path) -> tuple[float, bool]:
    """Return `(duration_sec, sndfile_readable)` for `ref_path`."""
    try:
        info = sf.info(str(ref_path))
        dur = float(info.frames) / float(info.samplerate) if info.samplerate > 0 else 0.0
        return dur, True
    except Exception:
        probe = probe_raw_audio(ref_path)
        return float(probe.get("duration_sec") or 0.0), False


def _ensure_sndfile_reference(
    ref_path: Path,
    tmp_dir: Path,
    sndfile_readable: bool,
    sample_rate: int = SAMPLE_RATE,
) -> Path:
    """Ensure matchering receives a soundfile-readable reference WAV when needed."""
    if sndfile_readable:
        return ref_path
    decoded_ref = tmp_dir / "reference_decoded.wav"
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-y",
        "-v",
        "error",
        "-i",
        str(ref_path),
        "-vn",
        "-ac",
        str(CHANNELS),
        "-ar",
        str(int(sample_rate)),
        "-c:a",
        "pcm_f32le",
        str(decoded_ref),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return decoded_ref


def apply_reference_mastering(
    dry: np.ndarray,
    reference_path: Path | str,
    sample_rate: int = SAMPLE_RATE,
    blend: float = DEFAULT_REFERENCE_BLEND,
    *,
    max_true_peak_dbtp: float = -1.0,
    clamp_blend: bool = False,
) -> np.ndarray:
    """
    Match `dry` `(2, N)` `float32` toward `reference_path` using Matchering 2.0 and
    blend linearly at `blend` in `[0.30, 0.60]` with post-blend 4x True Peak protection.
    """
    dry_f32 = validate_stereo_f32(dry, name="dry")

    blend_val = float(blend)
    if clamp_blend:
        blend_val = max(MIN_REFERENCE_BLEND, min(MAX_REFERENCE_BLEND, blend_val))
    elif not (MIN_REFERENCE_BLEND <= blend_val <= MAX_REFERENCE_BLEND):
        raise ValueError(
            f"blend must be in [{MIN_REFERENCE_BLEND}, {MAX_REFERENCE_BLEND}], got {blend_val}"
        )

    ref_path = Path(reference_path)
    if not ref_path.is_file():
        raise FileNotFoundError(f"Reference audio file not found: {ref_path}")

    n_samples = dry_f32.shape[1]
    if n_samples <= 4096:
        logger.warning("Skipping Matchering: dry signal too short (%d <= 4096 samples)", n_samples)
        return dry_f32.copy()

    mid = 0.5 * (dry_f32[0].astype(np.float64) + dry_f32[1].astype(np.float64))
    mid_rms = math.sqrt(float(np.mean(mid * mid)))
    if float(np.max(np.abs(dry_f32))) < 1e-6 or mid_rms < 1e-6:
        logger.warning("Skipping Matchering: dry signal is silent or zero-mid")
        return dry_f32.copy()

    ref_dur, sndfile_ok = _probe_reference_duration(ref_path)
    dry_dur = float(n_samples) / float(sample_rate)

    # Silence matchering stdout completely (critical for dijay-mcp stdio)
    mg.log(
        warning_handler=lambda msg: logger.debug("matchering warn: %s", msg),
        info_handler=None,
        debug_handler=None,
    )

    with tempfile.TemporaryDirectory(prefix="dijay_mg_") as tmp_dir_str:
        tmp_dir = Path(tmp_dir_str)
        target_wav = tmp_dir / "target.wav"
        out_wav = tmp_dir / "matched.wav"
        sf.write(str(target_wav), dry_f32.T, sample_rate, subtype="FLOAT", format="WAV")

        usable_ref = _ensure_sndfile_reference(
            ref_path,
            tmp_dir,
            sndfile_ok,
            sample_rate=int(sample_rate),
        )
        max_len = max(900.0, dry_dur + 60.0, ref_dur + 60.0)
        cfg = mg.Config(
            internal_sample_rate=int(sample_rate),
            max_length=max_len,
            allow_equality=True,
            temp_folder=str(tmp_dir),
        )
        try:
            mg.process(
                target=str(target_wav),
                reference=str(usable_ref),
                results=[
                    mg.Result(
                        str(out_wav),
                        subtype="FLOAT",
                        use_limiter=True,
                        normalize=True,
                    )
                ],
                config=cfg,
            )
        except Exception as exc:
            raise ValueError(f"Matchering failed for reference '{ref_path}': {exc}") from exc

        wet_nx2, _ = sf.read(str(out_wav), dtype="float32", always_2d=True)

    wet = wet_nx2.T
    if wet.shape[0] == 1:
        wet = np.vstack([wet, wet])
    elif wet.shape[0] > CHANNELS:
        wet = wet[:CHANNELS, :]

    if wet.shape[1] > n_samples:
        wet = wet[:, :n_samples]
    elif wet.shape[1] < n_samples:
        pad_width = n_samples - wet.shape[1]
        wet = np.pad(wet, ((0, 0), (0, pad_width)), mode="constant")

    wet = validate_stereo_f32(wet, name="matchering_wet")

    blended = (
        (1.0 - blend_val) * dry_f32.astype(np.float64) + blend_val * wet.astype(np.float64)
    ).astype(np.float32)
    blended = validate_stereo_f32(blended, name="matchering_blended")

    tp_dbtp = measure_true_peak_2xn_dbtp(blended, oversample=4)
    if tp_dbtp > max_true_peak_dbtp:
        scale_lin = 10.0 ** ((float(max_true_peak_dbtp) - 0.02 - tp_dbtp) / 20.0)
        blended = (blended.astype(np.float64) * scale_lin).astype(np.float32)

    return blended
