"""Stage 1 Safe Float32 Decoder: direct soxr resample to 44.1kHz stereo float32 with dynamic headroom."""

from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.interpolate import PchipInterpolator

from dijay.config import DijaySettings, ProjectPaths, get_settings
from dijay.ingest.audit import measure_true_peak_dbtp
from dijay.ingest.downloader import resolve_track_path
from dijay.models import TrackAudit, TrackMeta, atomic_write_json


def _decode_soxr_f32_44k(raw_path: Path) -> np.ndarray:
    """Decode raw audio directly via ffmpeg soxr precision=28 to 44.1kHz stereo float32."""
    cmd = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(raw_path),
        "-vn",
        "-ac",
        "2",
        "-ar",
        "44100",
        "-af",
        "aresample=44100:resampler=soxr:precision=28",
        "-f",
        "f32le",
        "-c:a",
        "pcm_f32le",
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    raw_bytes = proc.stdout
    usable = (len(raw_bytes) // 8) * 8
    if usable == 0:
        return np.zeros((0, 2), dtype=np.float32)
    return np.frombuffer(raw_bytes[:usable], dtype=np.float32).reshape(-1, 2).copy()


def _soft_declip_pchip(
    audio: np.ndarray,
    gain_lin: float,
    min_consecutive: int = 3,
) -> np.ndarray:
    """
    Reconstruct flat-top clipped plateau samples (>= min_consecutive samples at
    >= 0.99 * gain_lin with |diff| <= 2e-4 * gain_lin) using PchipInterpolator
    anchored on 3 unclipped samples before and 3 after each plateau.
    Unclipped samples remain untouched.
    """
    if audio.shape[0] < min_consecutive + 6:
        return audio

    out = audio.copy()
    amp_thresh = 0.99 * gain_lin
    diff_thresh = 2e-4 * gain_lin
    min_pairs = max(1, min_consecutive - 1)
    n = out.shape[0]

    for ch_idx in range(out.shape[1]):
        ch = out[:, ch_idx]
        pair_flat = (
            (np.abs(ch[:-1]) >= amp_thresh)
            & (np.abs(ch[1:]) >= amp_thresh)
            & (np.abs(np.diff(ch)) <= diff_thresh)
        )
        if not np.any(pair_flat):
            continue

        padded = np.concatenate(([False], pair_flat, [False]))
        starts = np.where(~padded[:-1] & padded[1:])[0]
        ends = np.where(padded[:-1] & ~padded[1:])[0]

        for s, e in zip(starts, ends):
            pair_len = int(e - s)
            if pair_len < min_pairs:
                continue
            plat_start = int(s)
            plat_end = int(e)  # inclusive index of last flat sample
            if plat_start < 3 or plat_end + 3 >= n:
                continue

            anchor_idx = np.array(
                [
                    plat_start - 3,
                    plat_start - 2,
                    plat_start - 1,
                    plat_end + 1,
                    plat_end + 2,
                    plat_end + 3,
                ],
                dtype=np.float64,
            )
            anchor_val = ch[anchor_idx.astype(np.int64)].astype(np.float64)
            interp = PchipInterpolator(anchor_idx, anchor_val)
            query_idx = np.arange(plat_start, plat_end + 1, dtype=np.float64)
            ch[plat_start : plat_end + 1] = interp(query_idx).astype(np.float32)

    return out


def decode_track(
    paths: ProjectPaths,
    meta: TrackMeta,
    audit: TrackAudit | None = None,
    settings: DijaySettings | None = None,
    declip: bool = False,
    force: bool = False,
) -> TrackAudit:
    """
    Decode track to 44.1kHz stereo float32 WAV with dynamic headroom <= -4.0 dBTP.
    Returns updated TrackAudit with decoded file metadata.
    """
    cfg = settings or get_settings()
    decoded_path = paths.decoded_wav_for(meta.track_id)
    decoded_path.parent.mkdir(parents=True, exist_ok=True)
    raw_path = resolve_track_path(paths, meta.raw_path)

    if not force and decoded_path.exists():
        try:
            info = sf.info(str(decoded_path))
            if (
                info.samplerate == cfg.sample_rate
                and info.channels == cfg.channels
                and info.subtype == "FLOAT"
            ):
                existing_audio, _ = sf.read(str(decoded_path), dtype="float32", always_2d=True)
                existing_tp = measure_true_peak_dbtp(existing_audio, oversample=4)
                if existing_tp <= -3.9:
                    if audit is not None:
                        try:
                            dec_rel = str(decoded_path.relative_to(paths.root))
                        except ValueError:
                            dec_rel = str(decoded_path)
                        updated = audit.model_copy(
                            update={
                                "decoded_true_peak_dbtp": existing_tp,
                                "decoded_sample_rate_hz": info.samplerate,
                                "decoded_subtype": info.subtype,
                                "decoded_path": dec_rel,
                            }
                        )
                        atomic_write_json(paths.audit_json_for(meta.sha256), updated)
                        return updated
        except Exception:
            pass

    audio_f32 = _decode_soxr_f32_44k(raw_path)
    tp_dbtp = measure_true_peak_dbtp(audio_f32, oversample=4)

    gain_db = min(0.0, cfg.headroom_target_dbtp - tp_dbtp)
    if tp_dbtp > cfg.min_peak_reduction_trigger_dbtp:
        gain_db = min(gain_db, -cfg.min_peak_reduction_db)

    gain_lin = float(10.0 ** (gain_db / 20.0))
    audio_f32 = (audio_f32 * np.float32(gain_lin)).astype(np.float32)

    if declip:
        audio_f32 = _soft_declip_pchip(
            audio_f32,
            gain_lin=gain_lin,
            min_consecutive=cfg.clipping_consecutive_samples,
        )
        post_declip_tp = measure_true_peak_dbtp(audio_f32, oversample=4)
        if post_declip_tp > cfg.headroom_target_dbtp:
            extra_db = cfg.headroom_target_dbtp - post_declip_tp
            extra_lin = float(10.0 ** (extra_db / 20.0))
            audio_f32 = (audio_f32 * np.float32(extra_lin)).astype(np.float32)
            gain_db += extra_db

    final_tp = measure_true_peak_dbtp(audio_f32, oversample=4)

    # Atomic write via temporary WAV in same directory + os.replace
    fd, tmp_name = tempfile.mkstemp(
        dir=str(decoded_path.parent),
        prefix=f".{decoded_path.stem}.",
        suffix=".wav",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        sf.write(str(tmp_path), audio_f32, cfg.sample_rate, subtype="FLOAT")
        os.replace(tmp_path, decoded_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    out_info = sf.info(str(decoded_path))
    if (
        out_info.samplerate != cfg.sample_rate
        or out_info.channels != cfg.channels
        or out_info.subtype != "FLOAT"
    ):
        raise RuntimeError(
            f"Decoded WAV verification failed for {decoded_path}: "
            f"sr={out_info.samplerate}, ch={out_info.channels}, subtype={out_info.subtype}"
        )

    try:
        dec_rel = str(decoded_path.relative_to(paths.root))
    except ValueError:
        dec_rel = str(decoded_path)

    if audit is None:
        audit_json = paths.audit_json_for(meta.sha256)
        if audit_json.exists():
            audit = TrackAudit.model_validate_json(audit_json.read_text(encoding="utf-8"))
        else:
            from dijay.ingest.audit import audit_track

            audit = audit_track(paths=paths, meta=meta, settings=cfg)

    updated = audit.model_copy(
        update={
            "headroom_gain_db": float(gain_db),
            "decoded_true_peak_dbtp": float(final_tp),
            "decoded_sample_rate_hz": out_info.samplerate,
            "decoded_subtype": out_info.subtype,
            "decoded_path": dec_rel,
        }
    )
    atomic_write_json(paths.audit_json_for(meta.sha256), updated)
    return updated
