"""Gate 2 unit and integration tests for dijay M2 (Apollo, Stems, Structure, Lyrics, Remote GPU)."""

from __future__ import annotations

import json
import subprocess
import sys
import types
from dataclasses import dataclass
from pathlib import Path
import sys
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np
import pytest
import soundfile as sf

from dijay.ai.apollo import (
    APOLLO_PARAM_VERSION,
    overlap_add_process,
    restore_track_apollo,
)
from dijay.ai.remote_gpu import run_enhance_pipeline
from dijay.ai.stems import (
    STEM_NAMES,
    _extract_vocals_bs_roformer,
    separate_stems,
)
from dijay.analysis.lyrics import (
    LYRICS_PARAM_VERSION,
    _norm_token,
    filter_hallucinated_words,
    snap_time_to_bar_beat,
    transcribe_vocals_lyrics,
)
from dijay.analysis.structure import analyze_structure, normalize_club_bpm
from dijay.config import DijaySettings
from dijay.models import (
    BarEnergyInfo,
    ProjectState,
    SegmentInfo,
    SourceTier,
    SourceType,
    StemPreset,
    TrackAudit,
    TrackMeta,
    TrackRecord,
    TrackStatus,
    WordTimestamp,
    atomic_write_json,
    load_project,
    save_project,
)
from tests.e2e.synth_audio import SyntheticTrackSpec, generate_synthetic_track


def _write_f32_wav(path: Path, audio_2xn: np.ndarray, sr: int = 44100) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.ascontiguousarray(audio_2xn.T, dtype=np.float32), sr, subtype="FLOAT")


def _make_fake_torch_module(cuda_available: bool = False) -> types.ModuleType:
    """Minimal torch stub so Apollo/Structure/Lyrics pipelines can be unit-tested without GPU torch."""
    mod = types.ModuleType("torch")

    class _Device:
        def __init__(self, device_type: str) -> None:
            self.type = device_type

    class _NoCtx:
        def __enter__(self) -> None:
            return None

        def __exit__(self, *args: Any) -> None:
            return None

    class _Tensor:
        def __init__(self, arr: np.ndarray) -> None:
            self._arr = np.asarray(arr, dtype=np.float32)

        def unsqueeze(self, dim: int) -> "_Tensor":
            return _Tensor(np.expand_dims(self._arr, axis=dim))

        def to(self, *args: Any, **kwargs: Any) -> "_Tensor":
            return self

        def detach(self) -> "_Tensor":
            return self

        def float(self) -> "_Tensor":
            return self

        def cpu(self) -> "_Tensor":
            return self

        def numpy(self) -> np.ndarray:
            return self._arr

        def __getitem__(self, idx: Any) -> "_Tensor":
            return _Tensor(self._arr[idx])

    mod.float32 = np.float32  # type: ignore[attr-defined]
    mod.bfloat16 = "bfloat16"  # type: ignore[attr-defined]
    mod.device = _Device  # type: ignore[attr-defined]
    mod.cuda = types.SimpleNamespace(is_available=lambda: cuda_available)  # type: ignore[attr-defined]
    mod.amp = types.SimpleNamespace(autocast=lambda *a, **kw: _NoCtx())  # type: ignore[attr-defined]
    mod.inference_mode = lambda: _NoCtx()  # type: ignore[attr-defined]
    mod.from_numpy = lambda arr: _Tensor(arr)  # type: ignore[attr-defined]
    return mod


def test_lazy_ml_imports_in_cpu_venv() -> None:
    """Heavy ML libraries must never be imported at module import time."""
    for mod_name in (
        "dijay.ai.apollo",
        "dijay.ai.stems",
        "dijay.ai.remote_gpu",
        "dijay.ai.worker_cli",
        "dijay.analysis.structure",
        "dijay.analysis.lyrics",
    ):
        __import__(mod_name)
    for heavy in ("demucs", "audio_separator", "allin1", "faster_whisper"):
        assert heavy not in sys.modules, f"{heavy} should only be lazy-imported inside functions"


def test_overlap_add_identity_exact_parity_and_lengths() -> None:
    sr = 44100
    rng = np.random.default_rng(7)
    lengths = [0, 1, 500, sr * 5, sr * 12, sr * 12 + 17, sr * 29]

    for n in lengths:
        t = np.arange(n, dtype=np.float64) / sr
        left = (0.4 * np.sin(2 * np.pi * 440.0 * t) + 0.05 * rng.standard_normal(n)).astype(np.float32)
        right = (0.35 * np.cos(2 * np.pi * 220.0 * t) + 0.05 * rng.standard_normal(n)).astype(np.float32)
        x = np.stack([left, right], axis=0).astype(np.float32)

        out = overlap_add_process(x, lambda chunk: chunk, sample_rate=sr, chunk_sec=12.0, overlap_sec=2.0)
        assert out.shape == (2, n)
        assert out.dtype == np.float32
        assert np.isfinite(out).all()
        if n > 0:
            assert float(np.max(np.abs(out - x))) < 1e-6


def test_overlap_add_zero_boundary_click_and_tail_context() -> None:
    sr = 44100
    chunk_sec = 12.0
    overlap_sec = 2.0
    c_samples = int(round(chunk_sec * sr))
    n = int(round(28.5 * sr))

    t = np.arange(n, dtype=np.float64) / sr
    mono = (0.5 * np.sin(2 * np.pi * 440.0 * t) + 0.2 * np.sin(2 * np.pi * 60.0 * t)).astype(np.float32)
    x = np.stack([mono, mono], axis=0)

    seen_lengths: list[int] = []
    call_idx = {"i": 0}

    def _perturbed_model(chunk: np.ndarray) -> np.ndarray:
        seen_lengths.append(chunk.shape[1])
        i = call_idx["i"]
        call_idx["i"] += 1
        # Simulate slight chunk-dependent gain/DC shift that would click without OLA crossfade
        gain = 1.0 + (0.08 if i % 2 == 1 else 0.0)
        dc = 0.03 if i % 2 == 1 else -0.02
        return (chunk * gain + dc).astype(np.float32)

    out = overlap_add_process(
        x,
        _perturbed_model,
        sample_rate=sr,
        chunk_sec=chunk_sec,
        overlap_sec=overlap_sec,
    )

    assert out.shape == (2, n)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    # Every call including the partial tail must receive exact C samples (real left context)
    assert seen_lengths == [c_samples, c_samples, c_samples]

    # Check sample-to-sample derivative around all chunk/overlap boundaries (10s, 12s, 20s, 22s)
    # Continuous 440Hz+60Hz signal max step is ~2*pi*440/44100 * 0.54 ≈ 0.034; a click jump would exceed 0.07
    for sec in (10.0, 12.0, 20.0, 22.0):
        center = int(round(sec * sr))
        win = out[0, center - 128 : center + 128]
        max_step = float(np.max(np.abs(np.diff(win))))
        assert max_step < 0.045, f"Boundary click detected near {sec}s: max_step={max_step:.4f}"


def test_apollo_arch_forward_and_state_dict_prefix_loader(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from dijay.ai.apollo import load_apollo_model
    from dijay.ai.apollo_arch import Apollo

    # Default Apollo matches config_apollo_uni.yaml
    default_model = Apollo()
    assert default_model.feature_dim == 384
    assert len(default_model.net) == 6
    assert default_model.nband == 80

    tiny_hparams = {"sr": 44100, "win": 20, "feature_dim": 16, "layer": 1}
    tiny = Apollo(**tiny_hparams)
    x = torch.randn(1, 2, 44100, dtype=torch.float32)
    with torch.inference_mode():
        y = tiny(x)
    assert tuple(y.shape) == (1, 2, 44100)
    assert torch.isfinite(y).all()

    # Test wrapped state_dict prefixes ("audio_model." and "module.")
    sd = tiny.state_dict()
    ckpt1 = tmp_path / "wrapped_audio_model.ckpt"
    torch.save({"state_dict": {f"audio_model.{k}": v for k, v in sd.items()}}, ckpt1)
    loaded1, dev1 = load_apollo_model(ckpt1, device="cpu", hparams=tiny_hparams)
    assert dev1.type == "cpu"
    for k, v in sd.items():
        assert torch.allclose(loaded1.state_dict()[k], v)

    ckpt2 = tmp_path / "wrapped_module.ckpt"
    torch.save({"module." + k: v for k, v in sd.items()}, ckpt2)
    loaded2, _ = load_apollo_model(ckpt2, device="cpu", hparams=tiny_hparams)
    for k, v in sd.items():
        assert torch.allclose(loaded2.state_dict()[k], v)


def test_apollo_skip_and_force_apollo_caching(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_torch = _make_fake_torch_module(cuda_available=False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    call_count = {"n": 0}

    def _fake_loader(ckpt: Path, device: str = "auto", hparams: Any = None) -> tuple[Any, Any]:
        call_count["n"] += 1

        def _model(x_tensor: Any) -> Any:
            return x_tensor

        return _model, fake_torch.device("cpu")

    import dijay.ai.apollo as apollo_mod

    monkeypatch.setattr(apollo_mod, "load_apollo_model", _fake_loader)
    fake_ckpt = tmp_path / "apollo_model_uni.ckpt"
    fake_ckpt.write_bytes(b"fake")

    settings = DijaySettings(projects_dir=tmp_path / "projects")
    paths = settings.get_project_paths("apollo_tier_test")
    paths.ensure_dirs()

    sr = 44100
    n = sr * 2
    audio = np.ones((2, n), dtype=np.float32) * 0.2

    def _make_audit(track_id: str, sha: str, tier: SourceTier, needs_apollo: bool) -> TrackAudit:
        dec = paths.decoded_wav_for(track_id)
        _write_f32_wav(dec, audio, sr=sr)
        return TrackAudit(
            track_id=track_id,
            sha256=sha,
            source_type=SourceType.LOCAL if tier != SourceTier.LOSSY_STREAM else SourceType.YOUTUBE,
            source_tier=tier,
            needs_apollo=needs_apollo,
            codec="flac" if tier == SourceTier.LOSSLESS_VERIFIED else "opus",
            container_ext="flac" if tier == SourceTier.LOSSLESS_VERIFIED else "webm",
            sample_rate_hz=sr,
            channels=2,
            spectral_cutoff_hz=21000.0 if tier == SourceTier.LOSSLESS_VERIFIED else 16000.0,
            integrated_lufs=-10.0,
            true_peak_dbtp=-4.0,
            raw_path=f"raw/{track_id}.wav",
            decoded_path=f"decoded/{track_id}.wav",
            spectrogram_path=f"cache/{sha}/spectrogram.png",
        )

    # 1. Lossless verified -> skip Apollo
    a_lossless = _make_audit("t_lossless", "a" * 64, SourceTier.LOSSLESS_VERIFIED, False)
    out_p, ran = restore_track_apollo(paths, a_lossless, settings=settings, checkpoint_path=fake_ckpt)
    assert ran is False
    assert out_p == paths.decoded_wav_for("t_lossless")
    assert not paths.apollo_wav_for("a" * 64).exists()
    assert call_count["n"] == 0

    # 2. High 320 verified -> skip Apollo unless force_apollo=True
    a_320 = _make_audit("t_320", "b" * 64, SourceTier.HIGH_320_VERIFIED, False)
    out_p2, ran2 = restore_track_apollo(paths, a_320, settings=settings, checkpoint_path=fake_ckpt)
    assert ran2 is False
    assert call_count["n"] == 0

    out_p2f, ran2f = restore_track_apollo(
        paths, a_320, settings=settings, force_apollo=True, checkpoint_path=fake_ckpt
    )
    assert ran2f is True
    assert out_p2f == paths.apollo_wav_for("b" * 64)
    assert out_p2f.is_file()
    assert (paths.cache_for("b" * 64) / "apollo_meta.json").is_file()
    assert call_count["n"] == 1

    # 3. Lossy stream -> runs once, second call hits cache
    a_lossy = _make_audit("t_lossy", "c" * 64, SourceTier.LOSSY_STREAM, True)
    out_p3, ran3 = restore_track_apollo(paths, a_lossy, settings=settings, checkpoint_path=fake_ckpt)
    assert ran3 is True
    assert out_p3 == paths.apollo_wav_for("c" * 64)
    assert call_count["n"] == 2
    meta = json.loads((paths.cache_for("c" * 64) / "apollo_meta.json").read_text(encoding="utf-8"))
    assert meta["param_version"] == APOLLO_PARAM_VERSION
    assert meta["num_samples"] == n

    out_p3_cached, ran3_cached = restore_track_apollo(
        paths, a_lossy, settings=settings, checkpoint_path=fake_ckpt
    )
    assert ran3_cached is True
    assert out_p3_cached == out_p3
    assert call_count["n"] == 2  # Cache hit!


def test_stems_pro_hybrid_fast_demucs_phase_and_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sr = 44100
    spec = SyntheticTrackSpec(bpm=136.0, bars=8)
    bundle = generate_synthetic_track(spec)
    stems_truth = bundle.stems
    mix_truth = bundle.mix
    n = mix_truth.shape[1]

    mix_wav = tmp_path / "mix.wav"
    _write_f32_wav(mix_wav, mix_truth, sr=sr)

    # Verify _extract_vocals_bs_roformer passes normalization_threshold=1.0 & amplification_threshold=0.0
    captured_sep_kwargs: dict[str, Any] = {}

    class FakeSeparator:
        def __init__(self, **kwargs: Any) -> None:
            captured_sep_kwargs.update(kwargs)

        def load_model(self, model_filename: str) -> None:
            captured_sep_kwargs["loaded_model"] = model_filename

        def separate_numpy(self, audio_nx2: np.ndarray, sample_rate: int = 44100) -> dict[str, np.ndarray]:
            assert audio_nx2.shape == (n, 2)
            assert sample_rate == 44100
            return {"Vocals": stems_truth["vocals"].T.copy()}

    fake_sep_pkg = types.ModuleType("audio_separator")
    fake_sep_mod = types.ModuleType("audio_separator.separator")
    fake_sep_mod.Separator = FakeSeparator  # type: ignore[attr-defined]
    fake_sep_pkg.separator = fake_sep_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_separator", fake_sep_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sep_mod)

    settings = DijaySettings(projects_dir=tmp_path / "projects")
    voc_out = _extract_vocals_bs_roformer(mix_truth, settings=settings, device="cpu", models_dir=tmp_path)
    assert captured_sep_kwargs["normalization_threshold"] == 1.0
    assert captured_sep_kwargs["amplification_threshold"] == 0.0
    assert captured_sep_kwargs["use_soundfile"] is True
    assert voc_out.shape == (2, n)
    np.testing.assert_allclose(voc_out, stems_truth["vocals"], atol=1e-6)

    # Test pro_hybrid + fast_demucs + cache hit + invalidation
    calls = {"roformer": 0, "demucs": 0}

    def _roformer_fn(mix_2xn: np.ndarray, cfg: DijaySettings, dev: str, mdir: Path | None) -> np.ndarray:
        calls["roformer"] += 1
        return stems_truth["vocals"].copy()

    def _demucs_fn(audio_2xn: np.ndarray, cfg: DijaySettings, dev: str) -> dict[str, np.ndarray]:
        calls["demucs"] += 1
        # Simulate slight vocal residual folded into other in pro_hybrid
        resid = np.zeros_like(audio_2xn)
        resid[:, :1000] = 0.001
        return {
            "drums": stems_truth["drums"].copy(),
            "bass": stems_truth["bass"].copy(),
            "other": (audio_2xn - stems_truth["drums"] - stems_truth["bass"] - resid).astype(np.float32),
            "vocals": resid if np.allclose(audio_2xn, mix_truth - stems_truth["vocals"], atol=1e-5) else stems_truth["vocals"].copy(),
        }

    sha = "d" * 64
    stems_dir = tmp_path / "cache" / sha / "stems"
    out_paths = separate_stems(
        audio_path=mix_wav,
        stems_dir=stems_dir,
        sha256=sha,
        preset=StemPreset.PRO_HYBRID,
        apollo_applied=False,
        settings=settings,
        device="cpu",
        roformer_fn=_roformer_fn,
        demucs_fn=_demucs_fn,
    )
    assert set(out_paths.keys()) == set(STEM_NAMES)
    assert calls == {"roformer": 1, "demucs": 1}

    recon = np.zeros((2, n), dtype=np.float32)
    for name in STEM_NAMES:
        info = sf.info(str(out_paths[name]))
        assert info.samplerate == 44100
        assert info.channels == 2
        assert info.subtype == "FLOAT"
        assert info.frames == n
        arr, _ = sf.read(str(out_paths[name]), dtype="float32")
        recon += arr.T
    np.testing.assert_allclose(recon, mix_truth, atol=1e-5)

    # Repeat call -> cache hit
    mtime_before = out_paths["drums"].stat().st_mtime_ns
    separate_stems(
        audio_path=mix_wav,
        stems_dir=stems_dir,
        sha256=sha,
        preset=StemPreset.PRO_HYBRID,
        apollo_applied=False,
        settings=settings,
        device="cpu",
        roformer_fn=_roformer_fn,
        demucs_fn=_demucs_fn,
    )
    assert calls == {"roformer": 1, "demucs": 1}
    assert out_paths["drums"].stat().st_mtime_ns == mtime_before

    # Flipping apollo_applied invalidates cache
    separate_stems(
        audio_path=mix_wav,
        stems_dir=stems_dir,
        sha256=sha,
        preset=StemPreset.PRO_HYBRID,
        apollo_applied=True,
        settings=settings,
        device="cpu",
        roformer_fn=_roformer_fn,
        demucs_fn=_demucs_fn,
    )
    assert calls == {"roformer": 2, "demucs": 2}

    # Switching to fast_demucs invalidates cache and uses demucs only
    separate_stems(
        audio_path=mix_wav,
        stems_dir=stems_dir,
        sha256=sha,
        preset=StemPreset.FAST_DEMUCS,
        apollo_applied=True,
        settings=settings,
        device="cpu",
        roformer_fn=_roformer_fn,
        demucs_fn=_demucs_fn,
    )
    assert calls == {"roformer": 2, "demucs": 3}


def test_structure_bpm_normalization_and_drop_detection(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert normalize_club_bpm(69.0) == (138.0, 2.0)
    assert normalize_club_bpm(67.5) == (135.0, 2.0)
    assert normalize_club_bpm(136.0) == (136.0, 1.0)
    assert normalize_club_bpm(272.0) == (136.0, 0.5)

    # 16 bars at 136 BPM (~28.235s), mock allin1 returning half-time 68 BPM
    spec = SyntheticTrackSpec(bpm=68.0, half_time_kick=True, bars=16)
    bundle = generate_synthetic_track(spec)
    stems_dir = tmp_path / "stems"
    for name in STEM_NAMES:
        _write_f32_wav(stems_dir / f"{name}.wav", bundle.stems[name], sr=44100)
    mix_wav = tmp_path / "track.wav"
    _write_f32_wav(mix_wav, bundle.mix, sr=44100)

    bar_dur_136 = 240.0 / 136.0
    beat_dur_68 = 60.0 / 68.0
    beats_68 = [i * beat_dur_68 for i in range(int(16 * 2))]
    downbeats_68 = [i * (4 * beat_dur_68) for i in range(8)]

    @dataclass
    class _FakeSeg:
        label: str
        start: float
        end: float

    # synth_audio 16-bar layout: intro [0..4), verse [4..8), drop [8..12), chorus [12..14), outro [14..16)
    fake_segs = [
        _FakeSeg("intro", 0.0, 4 * bar_dur_136),
        _FakeSeg("verse", 4 * bar_dur_136, 8 * bar_dur_136),
        _FakeSeg("inst", 8 * bar_dur_136, 12 * bar_dur_136),
        _FakeSeg("chorus", 12 * bar_dur_136, 14 * bar_dur_136),
        _FakeSeg("outro", 14 * bar_dur_136, 16 * bar_dur_136),
    ]
    fake_result = types.SimpleNamespace(
        bpm=68.0,
        beats=beats_68,
        downbeats=downbeats_68,
        segments=fake_segs,
    )

    observed_demix_links: dict[str, bool] = {}

    def _fake_allin1_analyze(
        paths: Path,
        model: str,
        device: str,
        demix_dir: Path,
        spec_dir: Path,
        keep_byproducts: bool,
        multiprocess: bool,
    ) -> Any:
        assert model == "harmonix-all"
        assert keep_byproducts is True
        assert multiprocess is False
        link_dir = demix_dir / "htdemucs" / paths.stem
        for s in STEM_NAMES:
            observed_demix_links[s] = (link_dir / f"{s}.wav").is_symlink()
        return fake_result

    fake_allin1 = types.ModuleType("allin1")
    fake_allin1.analyze = _fake_allin1_analyze  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "allin1", fake_allin1)
    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch_module(cuda_available=False))

    res = analyze_structure(
        audio_path=mix_wav,
        stems_dir=stems_dir,
        bpm_min=124.0,
        bpm_max=150.0,
        device="cpu",
        track_id="synth_half",
        sha256="e" * 64,
    )

    assert all(observed_demix_links.values())
    # Ensure original stems_dir was untouched
    assert all((stems_dir / f"{s}.wav").is_file() for s in STEM_NAMES)

    assert res["raw_bpm"] == 68.0
    assert res["bpm"] == 136.0
    assert res["bpm_normalized_factor"] == 2.0
    assert len(res["downbeats"]) >= 15

    bars = [BarEnergyInfo.model_validate(b) for b in res["bars"]]
    assert bars[0].bar == 1
    segs = [SegmentInfo.model_validate(s) for s in res["segments"]]
    assert any(s.label == "drop" for s in segs)

    intro_bars = [b for b in bars if b.segment_label == "intro"]
    drop_bars = [b for b in bars if b.segment_label == "drop"]
    verse_bars = [b for b in bars if b.segment_label == "verse"]
    assert intro_bars and drop_bars and verse_bars
    assert float(np.mean([b.drums_bass_rms_db for b in drop_bars])) > (
        float(np.mean([b.drums_bass_rms_db for b in intro_bars])) + 6.0
    )
    assert any(b.is_vocal_active for b in verse_bars)
    assert not any(b.is_vocal_active for b in intro_bars)


def test_lyrics_word_bar_beat_snapping(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bpm = 136.0
    beat_sec = 60.0 / bpm
    bar_sec = 4.0 * beat_sec
    beats = [i * beat_sec for i in range(64)]
    downbeats = [i * bar_sec for i in range(16)]

    # Direct snapping checks (1-based bar >= 1, beat in 1..4)
    assert snap_time_to_bar_beat(0.02, beats, downbeats, bpm) == (1, 1)
    assert snap_time_to_bar_beat(bar_sec * 3 + beat_sec * 2.05, beats, downbeats, bpm) == (4, 3)
    assert snap_time_to_bar_beat(bar_sec * 7 + beat_sec * 3.01, beats, downbeats, bpm) == (8, 4)

    vocals_wav = tmp_path / "vocals.wav"
    _write_f32_wav(vocals_wav, np.zeros((2, 44100 * 4), dtype=np.float32), sr=44100)

    class FakeWhisperModel:
        def __init__(self, model_size: str, device: str, compute_type: str) -> None:
            assert model_size == "large-v3-turbo"
            assert device == "cpu"
            assert compute_type == "int8"

        def transcribe(self, path: str, **kwargs: Any) -> tuple[list[Any], Any]:
            assert kwargs["word_timestamps"] is True
            assert kwargs["language"] == "vi"
            w1 = types.SimpleNamespace(word=" Bay", start=bar_sec * 2 + 0.02, end=bar_sec * 2 + 0.2, probability=0.95)
            w2 = types.SimpleNamespace(word=" lên", start=bar_sec * 2 + beat_sec * 3 + 0.01, end=bar_sec * 2 + beat_sec * 3 + 0.25, probability=0.92)
            w_empty = types.SimpleNamespace(word="   ", start=1.0, end=1.1, probability=0.5)
            seg = types.SimpleNamespace(words=[w1, w2, w_empty])
            info = types.SimpleNamespace(language="vi", language_probability=0.99)
            return [seg], info

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = FakeWhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)

    res = transcribe_vocals_lyrics(
        vocals_wav=vocals_wav,
        beats=beats,
        downbeats=downbeats,
        bpm=bpm,
        model_size="large-v3-turbo",
        language="vi",
        device="cpu",
        track_id="t_vi",
        sha256="f" * 64,
    )

    assert res["language"] == "vi"
    assert res["text"] == "Bay lên"
    assert len(res["words"]) == 2
    words = [WordTimestamp.model_validate(w) for w in res["words"]]
    assert (words[0].word, words[0].bar, words[0].beat) == ("Bay", 3, 1)
    assert (words[1].word, words[1].bar, words[1].beat) == ("lên", 3, 4)


def test_remote_gpu_manifest_tar_fallback_and_local_cpu(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # 1. Verify zero hardcoded SSH host/port/user in remote_gpu.py
    src_text = (Path(__file__).resolve().parents[1] / "src" / "dijay" / "ai" / "remote_gpu.py").read_text(
        encoding="utf-8"
    )
    assert "50.173.51.181" not in src_text
    assert "40374" not in src_text

    # Setup synthetic 1-track project
    settings = DijaySettings(projects_dir=tmp_path / "projects")
    paths = settings.get_project_paths("sync_proj")
    paths.ensure_dirs()
    sha = "1" * 64
    track_id = "yt_sync01"
    sr = 44100
    n = sr * 2
    spec = SyntheticTrackSpec(bpm=136.0, bars=4)
    mix = generate_synthetic_track(spec).mix[:, :n]
    dec_wav = paths.decoded_wav_for(track_id)
    _write_f32_wav(dec_wav, mix, sr=sr)

    # Create local audit.json & spectrogram.png that MUST be preserved after sync down
    local_audit = paths.audit_json_for(sha)
    atomic_write_json(local_audit, {"marker": "preserve_me"})
    local_spec = paths.spectrogram_for(sha)
    local_spec.write_bytes(b"PNG_LOCAL_MARKER")

    meta = TrackMeta(
        track_id=track_id,
        source_url_or_path="https://www.youtube.com/watch?v=sync01",
        source_type=SourceType.YOUTUBE,
        extractor="youtube",
        format_id="251",
        acodec="opus",
        original_ext="webm",
        title="Sync Test",
        sha256=sha,
        raw_path=f"raw/{track_id}.webm",
    )
    audit = TrackAudit(
        track_id=track_id,
        sha256=sha,
        source_type=SourceType.YOUTUBE,
        source_tier=SourceTier.LOSSY_STREAM,
        needs_apollo=True,
        codec="opus",
        container_ext="webm",
        format_id="251",
        sample_rate_hz=sr,
        channels=2,
        spectral_cutoff_hz=15500.0,
        integrated_lufs=-10.0,
        true_peak_dbtp=-4.0,
        raw_path=f"raw/{track_id}.webm",
        decoded_path=f"decoded/{track_id}.wav",
        spectrogram_path=f"cache/{sha}/spectrogram.png",
    )
    state = ProjectState(
        project_name="sync_proj",
        tracks={track_id: TrackRecord(track_id=track_id, status=TrackStatus.DECODED, meta=meta, audit=audit)},
    )
    save_project(paths.project_json, state)

    # 2. Missing vast_host raises clear error in vast_ssh mode
    with pytest.raises(ValueError, match="DIJAY_VAST_HOST"):
        run_enhance_pipeline("sync_proj", mode="vast_ssh", settings=settings)

    # 3. Test tar-over-ssh fallback (rsync=None) + cache preservation + idempotency
    import dijay.ai.remote_gpu as rg_mod

    monkeypatch.setattr(rg_mod.shutil, "which", lambda name: None if name == "rsync" else f"/usr/bin/{name}")

    ssh_calls: list[list[str]] = []
    scp_calls: list[list[str]] = []

    def _populate_remote_cache() -> None:
        cdir = paths.cache_for(sha)
        _write_f32_wav(paths.apollo_wav_for(sha), mix, sr=sr)
        atomic_write_json(
            cdir / "apollo_meta.json",
            {
                "sha256": sha,
                "apollo_checkpoint": settings.apollo_checkpoint,
                "param_version": APOLLO_PARAM_VERSION,
                "chunk_sec": settings.apollo_chunk_sec,
                "overlap_sec": settings.apollo_overlap_sec,
                "sample_rate": sr,
                "channels": 2,
                "num_samples": n,
            },
        )
        for s in STEM_NAMES:
            _write_f32_wav(paths.stem_wav_for(sha, s), mix * 0.25, sr=sr)
        atomic_write_json(
            paths.stems_dir_for(sha) / "stems_meta.json",
            {
                "sha256": sha,
                "preset": "pro_hybrid",
                "apollo_applied": True,
                "roformer_model": settings.roformer_model,
                "demucs_model": settings.demucs_model,
                "param_version": "stems_v1",
                "sample_rate": sr,
                "channels": 2,
                "num_samples": n,
            },
        )
        atomic_write_json(paths.analysis_json_for(sha, "structure"), {"bpm": 136.0})
        atomic_write_json(paths.analysis_json_for(sha, "lyrics"), {"words": []})
        atomic_write_json(
            paths.analysis_json_for(sha, "lyrics_meta"),
            {
                "sha256": sha,
                "apollo_applied": True,
                "preset": "pro_hybrid",
                "whisper_model": settings.whisper_model,
                "whisper_language": settings.whisper_language,
                "param_version": LYRICS_PARAM_VERSION,
            },
        )

    def _fake_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "ssh":
            ssh_calls.append(cmd)
            if "process-batch" in cmd[-1]:
                _populate_remote_cache()
        elif cmd[0] == "scp":
            scp_calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, "", "")

    class _FakeProc:
        def __init__(self, cmd: list[str]) -> None:
            self.cmd = cmd
            self.stdout = types.SimpleNamespace(close=lambda: None)

        def wait(self) -> int:
            return 0

    def _fake_popen(cmd: list[str], **kwargs: Any) -> _FakeProc:
        if cmd[0] == "ssh":
            ssh_calls.append(cmd)
        return _FakeProc(cmd)

    monkeypatch.setattr(rg_mod.subprocess, "run", _fake_run)
    monkeypatch.setattr(rg_mod.subprocess, "Popen", _fake_popen)

    out_state = run_enhance_pipeline(
        "sync_proj",
        mode="vast_ssh",
        preset="pro_hybrid",
        vast_host="198.51.100.42",
        vast_port=40374,
        vast_user="root",
        settings=settings,
    )

    assert out_state.tracks[track_id].status == TrackStatus.ENHANCED
    assert out_state.tracks[track_id].analysis_sha256 == sha
    assert len(scp_calls) == 1  # manifest.json uploaded via scp
    assert any("tar -xf - -C" in c[-1] for c in ssh_calls)  # upload tar-over-ssh
    assert any("process-batch" in c[-1] for c in ssh_calls)  # worker execution
    assert any("--exclude='*/audit.json'" in c[-1] for c in ssh_calls)  # download tar-over-ssh

    # Local audit.json & spectrogram.png were preserved untouched
    assert json.loads(local_audit.read_text(encoding="utf-8")) == {"marker": "preserve_me"}
    assert local_spec.read_bytes() == b"PNG_LOCAL_MARKER"

    # Second run skips SSH completely due to complete cache
    calls_before = len(ssh_calls)
    run_enhance_pipeline(
        "sync_proj",
        mode="vast_ssh",
        preset="pro_hybrid",
        vast_host="198.51.100.42",
        vast_port=40374,
        settings=settings,
    )
    assert len(ssh_calls) == calls_before

    # 4. Test mode="local_cpu" calling real worker/gpu_batch.py with mocked model backends
    local_settings = DijaySettings(projects_dir=tmp_path / "local_projects")
    lpaths = local_settings.get_project_paths("local_proj")
    lpaths.ensure_dirs()
    l_dec = lpaths.decoded_wav_for(track_id)
    _write_f32_wav(l_dec, mix, sr=sr)
    l_state = ProjectState(
        project_name="local_proj",
        tracks={track_id: TrackRecord(track_id=track_id, status=TrackStatus.DECODED, meta=meta, audit=audit)},
    )
    save_project(lpaths.project_json, l_state)

    import dijay.ai.apollo as apollo_mod
    import dijay.ai.stems as stems_mod
    import dijay.analysis.lyrics as lyrics_mod
    import dijay.analysis.structure as struct_mod

    fake_torch = _make_fake_torch_module()
    monkeypatch.setattr(apollo_mod, "resolve_apollo_checkpoint", lambda *a, **kw: tmp_path / "ckpt")
    monkeypatch.setattr(apollo_mod, "load_apollo_model", lambda *a, **kw: (lambda t: t, fake_torch.device("cpu")))
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setattr(stems_mod, "_extract_vocals_bs_roformer", lambda mix_2xn, *a: mix_2xn * 0.2)
    monkeypatch.setattr(
        stems_mod,
        "_separate_htdemucs",
        lambda audio_2xn, *a: {
            "drums": audio_2xn * 0.4,
            "bass": audio_2xn * 0.3,
            "other": audio_2xn * 0.3,
            "vocals": np.zeros_like(audio_2xn),
        },
    )
    monkeypatch.setattr(
        struct_mod,
        "analyze_structure",
        lambda *a, **kw: {
            "track_id": track_id,
            "sha256": sha,
            "raw_bpm": 136.0,
            "bpm": 136.0,
            "bpm_normalized_factor": 1.0,
            "beats": [0.0, 0.441, 0.882, 1.323],
            "downbeats": [0.0],
            "segments": [],
            "bars": [],
            "energy_avg_db": -12.0,
            "energy_peak_db": -8.0,
        },
    )
    monkeypatch.setattr(
        lyrics_mod,
        "transcribe_vocals_lyrics",
        lambda *a, **kw: {
            "track_id": track_id,
            "sha256": sha,
            "model": "large-v3-turbo",
            "language": "vi",
            "language_probability": 0.99,
            "text": "lên",
            "words": [{"word": "lên", "start_sec": 0.5, "end_sec": 0.7, "bar": 1, "beat": 2, "confidence": 0.9}],
        },
    )

    l_out = run_enhance_pipeline("local_proj", mode="local_cpu", preset="pro_hybrid", settings=local_settings)
    assert l_out.tracks[track_id].status == TrackStatus.ENHANCED
    assert l_out.tracks[track_id].analysis_sha256 == sha
    assert lpaths.apollo_wav_for(sha).is_file()
    assert all(lpaths.stem_wav_for(sha, s).is_file() for s in STEM_NAMES)
    assert lpaths.analysis_json_for(sha, "structure").is_file()
    assert lpaths.analysis_json_for(sha, "lyrics").is_file()
    reloaded = load_project(lpaths.project_json)
    assert reloaded.tracks[track_id].status == TrackStatus.ENHANCED


def test_stems_file_fallback_and_cache_validation_branches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from dijay.ai.stems import STEMS_PARAM_VERSION, _is_stems_cache_valid

    sr = 44100
    n = sr * 2
    t = np.arange(n, dtype=np.float64) / sr
    vocals = np.stack([0.2 * np.sin(2 * np.pi * 440.0 * t)] * 2, axis=0).astype(np.float32)

    class FileOnlySeparator:
        def __init__(self, output_dir: str, **kwargs: Any) -> None:
            self.output_dir = Path(output_dir)

        def load_model(self, model_filename: str) -> None:
            self.model_filename = model_filename

        def separate(self, audio_file: str) -> list[str]:
            out_voc = self.output_dir / "mix_input_(Vocals)_bs_roformer.wav"
            out_inst = self.output_dir / "mix_input_(Instrumental)_bs_roformer.wav"
            _write_f32_wav(out_voc, vocals, sr=sr)
            _write_f32_wav(out_inst, np.zeros((2, n), dtype=np.float32), sr=sr)
            return [out_inst.name, out_voc.name]

    fake_sep_pkg = types.ModuleType("audio_separator")
    fake_sep_mod = types.ModuleType("audio_separator.separator")
    fake_sep_mod.Separator = FileOnlySeparator  # type: ignore[attr-defined]
    fake_sep_pkg.separator = fake_sep_mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "audio_separator", fake_sep_pkg)
    monkeypatch.setitem(sys.modules, "audio_separator.separator", fake_sep_mod)

    settings = DijaySettings(projects_dir=tmp_path / "projects")
    got_vocals = _extract_vocals_bs_roformer(vocals, settings=settings, device="cpu", models_dir=tmp_path)
    assert got_vocals.shape == (2, n)
    np.testing.assert_allclose(got_vocals, vocals, atol=1e-6)

    # Individual _is_stems_cache_valid failure checks
    sha = "a" * 64
    stems_dir = tmp_path / "stems_valid"
    stems_dir.mkdir(parents=True, exist_ok=True)
    valid_meta = {
        "sha256": sha,
        "preset": "pro_hybrid",
        "apollo_applied": True,
        "roformer_model": settings.roformer_model,
        "demucs_model": settings.demucs_model,
        "param_version": STEMS_PARAM_VERSION,
        "sample_rate": sr,
        "channels": 2,
        "num_samples": n,
    }

    def _reset_valid_stems() -> None:
        atomic_write_json(stems_dir / "stems_meta.json", valid_meta)
        for s in STEM_NAMES:
            _write_f32_wav(stems_dir / f"{s}.wav", np.zeros((2, n), dtype=np.float32), sr=sr)

    _reset_valid_stems()
    assert _is_stems_cache_valid(stems_dir, sha, StemPreset.PRO_HYBRID, True, settings, n) is True

    # 1. Wrong samplerate only (channels still 2 -> catches old `and` bug regression)
    sf.write(str(stems_dir / "drums.wav"), np.zeros((n, 2), dtype=np.float32), 48000, subtype="FLOAT")
    assert _is_stems_cache_valid(stems_dir, sha, StemPreset.PRO_HYBRID, True, settings, n) is False

    # 2. Wrong channels only
    _reset_valid_stems()
    sf.write(str(stems_dir / "bass.wav"), np.zeros((n, 1), dtype=np.float32), sr, subtype="FLOAT")
    assert _is_stems_cache_valid(stems_dir, sha, StemPreset.PRO_HYBRID, True, settings, n) is False

    # 3. Wrong subtype (PCM_16 instead of FLOAT)
    _reset_valid_stems()
    sf.write(str(stems_dir / "vocals.wav"), np.zeros((n, 2), dtype=np.float32), sr, subtype="PCM_16")
    assert _is_stems_cache_valid(stems_dir, sha, StemPreset.PRO_HYBRID, True, settings, n) is False

    # 4. Wrong frame count
    _reset_valid_stems()
    _write_f32_wav(stems_dir / "other.wav", np.zeros((2, n - 10), dtype=np.float32), sr=sr)
    assert _is_stems_cache_valid(stems_dir, sha, StemPreset.PRO_HYBRID, True, settings, n) is False

    # 5. Mismatched roformer_model in pro_hybrid
    _reset_valid_stems()
    bad_meta = {**valid_meta, "roformer_model": "other.ckpt"}
    atomic_write_json(stems_dir / "stems_meta.json", bad_meta)
    assert _is_stems_cache_valid(stems_dir, sha, StemPreset.PRO_HYBRID, True, settings, n) is False


def test_structure_edge_cases_buildup_break_zero_bar_and_empty_beatgrid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from dijay.analysis.structure import _rescale_beatgrid, compute_bar_energies

    # 1. Empty beats/downbeats fallback synthesis
    beats, downbeats = _rescale_beatgrid([], [], raw_bpm=136.0, norm_bpm=136.0, factor=1.0, duration_sec=8.0)
    assert len(beats) >= 16
    assert len(downbeats) >= 4
    assert downbeats == beats[::4]

    # 2. Break + buildup refinement + 0-bar segment edge case
    sr = 44100
    bar_sec = 2.0
    n_bars = 8
    duration_sec = n_bars * bar_sec
    n_samples = int(duration_sec * sr)
    downbeats_arr = [i * bar_sec for i in range(n_bars)]

    drums = np.zeros((2, n_samples), dtype=np.float32)
    bass = np.zeros((2, n_samples), dtype=np.float32)
    vocals = np.zeros((2, n_samples), dtype=np.float32)

    # Bars 1-2 (0..4s): quiet break (~ -40 dB)
    drums[:, : 2 * sr * 2] = 0.01
    # Bars 3-4 (4..8s): rising buildup (-26 dB -> -10 dB, rise >= 3 dB)
    drums[:, 4 * sr : 6 * sr] = 0.05
    drums[:, 6 * sr : 8 * sr] = 0.30
    # Bars 5-8 (8..16s): loud drop
    drums[:, 8 * sr :] = 0.65
    bass[:, 8 * sr :] = 0.55

    # Include a short 0.1s micro-segment inside bar 6 [10.2, 10.3] that gets 0 bars via overlap
    segs = [
        SegmentInfo(label="verse", start_sec=0.0, end_sec=4.0, start_bar=1, end_bar=1),
        SegmentInfo(label="verse", start_sec=4.0, end_sec=8.0, start_bar=1, end_bar=1),
        SegmentInfo(label="inst", start_sec=8.0, end_sec=16.0, start_bar=1, end_bar=1),
        SegmentInfo(label="transition", start_sec=10.2, end_sec=10.3, start_bar=1, end_bar=1),
    ]
    bars, refined, _, _ = compute_bar_energies(
        drums_2xn=drums,
        bass_2xn=bass,
        vocals_2xn=vocals,
        downbeats=downbeats_arr,
        duration_sec=duration_sec,
        segments=segs,
        sr=sr,
    )
    assert refined[0].label == "break"
    assert refined[1].label == "buildup"
    assert refined[2].label == "drop"
    # Bar 6 covers [10.0, 12.0), so the 0-bar segment at [10.2, 10.3] must map to bar 6, NOT (1, 1)!
    assert (refined[3].start_bar, refined[3].end_bar) == (6, 6)
    assert any(b.segment_label == "buildup" for b in bars)

    # 3. analyze_structure with stems_dir=None fallback
    mix_wav = tmp_path / "no_stems.wav"
    _write_f32_wav(mix_wav, drums + bass, sr=sr)

    fake_allin1 = types.ModuleType("allin1")
    fake_allin1.analyze = lambda **kw: types.SimpleNamespace(  # type: ignore[attr-defined]
        bpm=136.0,
        beats=[],
        downbeats=[],
        segments=[],
    )
    monkeypatch.setitem(sys.modules, "allin1", fake_allin1)
    monkeypatch.setitem(sys.modules, "torch", _make_fake_torch_module(cuda_available=False))

    res = analyze_structure(audio_path=mix_wav, stems_dir=None, device="cpu", track_id="no_stems", sha256="b" * 64)
    assert res["bpm"] == 136.0
    assert len(res["beats"]) > 0
    assert len(res["downbeats"]) > 0
    assert len(res["segments"]) >= 1


def test_lyrics_auto_language_silent_vocal_and_empty_beatgrid(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    # Empty beats & downbeats fallback
    assert snap_time_to_bar_beat(0.1, beats=[], downbeats=[], bpm=120.0) == (1, 1)
    assert snap_time_to_bar_beat(2.6, beats=[], downbeats=[], bpm=120.0) == (2, 2)

    vocals_wav = tmp_path / "silent_vocals.wav"
    _write_f32_wav(vocals_wav, np.zeros((2, 44100 * 2), dtype=np.float32), sr=44100)

    seen_languages: list[Any] = []

    class SilentFakeWhisper:
        def __init__(self, model_size: str, device: str, compute_type: str) -> None:
            pass

        def transcribe(self, path: str, **kwargs: Any) -> tuple[list[Any], Any]:
            seen_languages.append(kwargs.get("language"))
            return [], types.SimpleNamespace(language=None, language_probability=0.0)

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = SilentFakeWhisper  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)

    for lang_arg in ("auto", "", None):
        res = transcribe_vocals_lyrics(
            vocals_wav=vocals_wav,
            beats=[],
            downbeats=[],
            bpm=136.0,
            language=lang_arg,
            device="cpu",
            track_id="silent",
            sha256="c" * 64,
        )
        assert res["words"] == []
        assert res["text"] == ""
        assert res["language"] == "unknown"

    assert seen_languages == [None, None, None]


def test_remote_gpu_sync_error_precedence_env_propagation_and_strict_cache(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import dijay.ai.remote_gpu as rg_mod

    # 1. _sync_items_up checks rc_ssh != 0 BEFORE rc_tar != 0 (e.g., tar SIGPIPE -13 when ssh fails)
    monkeypatch.setattr(rg_mod.shutil, "which", lambda name: None if name == "rsync" else f"/usr/bin/{name}")

    class _FailProc:
        def __init__(self, cmd: list[str], rc: int) -> None:
            self.cmd = cmd
            self._rc = rc
            self.stdout = types.SimpleNamespace(close=lambda: None)

        def wait(self) -> int:
            return self._rc

    def _fail_popen(cmd: list[str], **kwargs: Any) -> _FailProc:
        return _FailProc(cmd, rc=255 if cmd[0] == "ssh" else -13)

    monkeypatch.setattr(rg_mod.subprocess, "Popen", _fail_popen)
    with pytest.raises(subprocess.CalledProcessError) as exc_info:
        rg_mod._sync_items_up(tmp_path, ["worker"], "/workspace/dijay_worker", "127.0.0.1", 2222, "root", None)
    assert exc_info.value.returncode == 255
    assert exc_info.value.cmd[0] == "ssh"

    # 2. _build_manifest honors rec.audit.force_apollo, _is_track_m2_cached validates strictly,
    #    and remote_exec propagates HF_HOME / DIJAY_MODELS_DIR / DIJAY_WHISPER_LANGUAGE
    settings = DijaySettings(projects_dir=tmp_path / "projects", whisper_language="auto")
    paths = settings.get_project_paths("strict_proj")
    paths.ensure_dirs()
    sha = "9" * 64
    track_id = "yt_strict"
    sr = 44100
    n = sr * 2
    audio = np.zeros((2, n), dtype=np.float32)
    _write_f32_wav(paths.decoded_wav_for(track_id), audio, sr=sr)

    meta = TrackMeta(
        track_id=track_id,
        source_url_or_path="https://www.youtube.com/watch?v=strict",
        source_type=SourceType.YOUTUBE,
        extractor="youtube",
        format_id="141",
        acodec="aac",
        original_ext="m4a",
        title="Strict",
        sha256=sha,
        raw_path=f"raw/{track_id}.m4a",
    )
    audit = TrackAudit(
        track_id=track_id,
        sha256=sha,
        source_type=SourceType.YOUTUBE,
        source_tier=SourceTier.HIGH_320_VERIFIED,
        needs_apollo=False,
        force_apollo=True,
        codec="aac",
        container_ext="m4a",
        format_id="141",
        sample_rate_hz=sr,
        channels=2,
        spectral_cutoff_hz=19500.0,
        integrated_lufs=-10.0,
        true_peak_dbtp=-4.0,
        raw_path=f"raw/{track_id}.m4a",
        decoded_path=f"decoded/{track_id}.wav",
        spectrogram_path=f"cache/{sha}/spectrogram.png",
    )
    rec = TrackRecord(track_id=track_id, status=TrackStatus.DECODED, meta=meta, audit=audit)
    manifest = rg_mod._build_manifest("strict_proj", [rec], StemPreset.PRO_HYBRID, False, settings)
    assert manifest["tracks"][0]["needs_apollo"] is True

    # Write valid full cache then corrupt one field at a time
    def _write_full_valid_cache() -> None:
        cdir = paths.cache_for(sha)
        _write_f32_wav(paths.apollo_wav_for(sha), audio, sr=sr)
        atomic_write_json(
            cdir / "apollo_meta.json",
            {
                "sha256": sha,
                "apollo_checkpoint": settings.apollo_checkpoint,
                "param_version": APOLLO_PARAM_VERSION,
                "chunk_sec": settings.apollo_chunk_sec,
                "overlap_sec": settings.apollo_overlap_sec,
            },
        )
        for s in STEM_NAMES:
            _write_f32_wav(paths.stem_wav_for(sha, s), audio, sr=sr)
        atomic_write_json(
            paths.stems_dir_for(sha) / "stems_meta.json",
            {
                "sha256": sha,
                "preset": "pro_hybrid",
                "apollo_applied": True,
                "roformer_model": settings.roformer_model,
                "demucs_model": settings.demucs_model,
                "param_version": "stems_v1",
            },
        )
        atomic_write_json(paths.analysis_json_for(sha, "structure"), {"bpm": 136.0})
        atomic_write_json(paths.analysis_json_for(sha, "lyrics"), {"words": []})
        atomic_write_json(
            paths.analysis_json_for(sha, "lyrics_meta"),
            {
                "sha256": sha,
                "apollo_applied": True,
                "preset": "pro_hybrid",
                "whisper_model": settings.whisper_model,
                "whisper_language": settings.whisper_language,
                "param_version": LYRICS_PARAM_VERSION,
            },
        )

    _write_full_valid_cache()
    assert rg_mod._is_track_m2_cached(paths, rec, StemPreset.PRO_HYBRID, False, settings) is True

    # Missing lyrics_meta.json -> stale / uncached
    paths.analysis_json_for(sha, "lyrics_meta").unlink()
    assert rg_mod._is_track_m2_cached(paths, rec, StemPreset.PRO_HYBRID, False, settings) is False

    # Older param_version in lyrics_meta.json -> stale / uncached
    _write_full_valid_cache()
    atomic_write_json(
        paths.analysis_json_for(sha, "lyrics_meta"),
        {"sha256": sha, "param_version": LYRICS_PARAM_VERSION - 1},
    )
    assert rg_mod._is_track_m2_cached(paths, rec, StemPreset.PRO_HYBRID, False, settings) is False

    # Missing param_version key in lyrics_meta.json -> stale / uncached
    _write_full_valid_cache()
    atomic_write_json(paths.analysis_json_for(sha, "lyrics_meta"), {"sha256": sha})
    assert rg_mod._is_track_m2_cached(paths, rec, StemPreset.PRO_HYBRID, False, settings) is False

    # Corrupt lyrics_meta.json -> stale / uncached
    _write_full_valid_cache()
    paths.analysis_json_for(sha, "lyrics_meta").write_text("{bad json", encoding="utf-8")
    assert rg_mod._is_track_m2_cached(paths, rec, StemPreset.PRO_HYBRID, False, settings) is False

    # Bad apollo_meta param_version
    atomic_write_json(paths.cache_for(sha) / "apollo_meta.json", {"sha256": sha, "param_version": "old"})
    assert rg_mod._is_track_m2_cached(paths, rec, StemPreset.PRO_HYBRID, False, settings) is False

    # Frame mismatch on apollo.wav
    _write_full_valid_cache()
    _write_f32_wav(paths.apollo_wav_for(sha), audio[:, : n - 10], sr=sr)
    assert rg_mod._is_track_m2_cached(paths, rec, StemPreset.PRO_HYBRID, False, settings) is False

    # Corrupt structure.json
    _write_full_valid_cache()
    paths.analysis_json_for(sha, "structure").write_text("{bad json", encoding="utf-8")
    assert rg_mod._is_track_m2_cached(paths, rec, StemPreset.PRO_HYBRID, False, settings) is False

    # Verify remote_exec propagates HF_HOME, DIJAY_MODELS_DIR, DIJAY_WHISPER_LANGUAGE
    save_project(paths.project_json, ProjectState(project_name="strict_proj", tracks={track_id: rec}))
    captured_ssh_cmds: list[str] = []

    def _ok_popen(cmd: list[str], **kwargs: Any) -> _FailProc:
        return _FailProc(cmd, rc=0)

    def _ok_run(cmd: list[str], **kwargs: Any) -> subprocess.CompletedProcess[str]:
        if cmd[0] == "ssh":
            captured_ssh_cmds.append(cmd[-1])
            if "process-batch" in cmd[-1]:
                _write_full_valid_cache()
        return subprocess.CompletedProcess(cmd, 0, "", "")

    monkeypatch.setattr(rg_mod.subprocess, "Popen", _ok_popen)
    monkeypatch.setattr(rg_mod.subprocess, "run", _ok_run)
    monkeypatch.setenv("DIJAY_WHISPER_LANGUAGE", "auto")
    run_enhance_pipeline("strict_proj", mode="vast_ssh", vast_host="198.51.100.1", settings=settings)

    worker_cmds = [c for c in captured_ssh_cmds if "process-batch" in c]
    assert len(worker_cmds) == 1
    assert 'HF_HOME="${HF_HOME:-/workspace/.hf_home}"' in worker_cmds[0]
    assert 'DIJAY_MODELS_DIR="${DIJAY_MODELS_DIR:-/workspace/models}"' in worker_cmds[0]
    assert "DIJAY_WHISPER_LANGUAGE=auto" in worker_cmds[0]


def test_gpu_batch_cache_invalidation_cli_preset_force_and_errors(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from typer.testing import CliRunner

    from dijay.ai.worker_cli import worker_app
    from worker.gpu_batch import main as gpu_batch_main
    from worker.gpu_batch import run_batch

    sr = 44100
    n = sr * 2
    audio = np.zeros((2, n), dtype=np.float32)
    sha = "e" * 64
    dec_wav = tmp_path / "decoded" / "t1.wav"
    _write_f32_wav(dec_wav, audio, sr=sr)

    manifest_path = tmp_path / "manifest.json"
    out_dir = tmp_path / "cache"
    base_manifest = {
        "project_name": "batch_test",
        "preset": "pro_hybrid",
        "force_apollo": False,
        "whisper_model": "large-v3-turbo",
        "whisper_language": "vi",
        "bpm_min": 124.0,
        "bpm_max": 150.0,
        "tracks": [
            {
                "track_id": "t1",
                "sha256": sha,
                "decoded_path": str(dec_wav),
                "source_tier": "lossless_verified",
                "needs_apollo": False,
            }
        ],
    }
    atomic_write_json(manifest_path, base_manifest)

    counts = {"apollo": 0, "stems": 0, "structure": 0, "lyrics": 0}

    def _fake_apollo(**kw: Any) -> tuple[Path, bool]:
        counts["apollo"] += 1
        _write_f32_wav(kw["output_wav"], audio, sr=sr)
        return kw["output_wav"], True

    def _fake_stems(**kw: Any) -> dict[str, Path]:
        sdir = kw["stems_dir"]
        meta_p = sdir / "stems_meta.json"
        expected_meta = {"preset": kw["preset"].value, "apollo_applied": kw["apollo_applied"]}
        if not kw.get("force") and meta_p.is_file():
            try:
                if json.loads(meta_p.read_text(encoding="utf-8")) == expected_meta:
                    return {s: sdir / f"{s}.wav" for s in STEM_NAMES}
            except Exception:
                pass
        counts["stems"] += 1
        sdir.mkdir(parents=True, exist_ok=True)
        out = {}
        for s in STEM_NAMES:
            p = sdir / f"{s}.wav"
            _write_f32_wav(p, audio, sr=sr)
            out[s] = p
        atomic_write_json(meta_p, expected_meta)
        return out

    def _fake_structure(**kw: Any) -> dict[str, Any]:
        counts["structure"] += 1
        return {
            "track_id": kw["track_id"],
            "sha256": kw["sha256"],
            "bpm": 136.0,
            "raw_bpm": 136.0,
            "beats": [0.0, 0.44],
            "downbeats": [0.0],
        }

    def _fake_lyrics(**kw: Any) -> dict[str, Any]:
        counts["lyrics"] += 1
        return {"track_id": kw["track_id"], "language": kw["language"], "words": []}

    # 1. Initial run
    run_batch(
        manifest_path=manifest_path,
        output_dir=out_dir,
        apollo_fn=_fake_apollo,
        stems_fn=_fake_stems,
        structure_fn=_fake_structure,
        lyrics_fn=_fake_lyrics,
    )
    assert counts == {"apollo": 0, "stems": 1, "structure": 1, "lyrics": 1}

    # 2. Repeat run -> stems, structure & lyrics hit cache
    run_batch(
        manifest_path=manifest_path,
        output_dir=out_dir,
        apollo_fn=_fake_apollo,
        stems_fn=_fake_stems,
        structure_fn=_fake_structure,
        lyrics_fn=_fake_lyrics,
    )
    assert counts == {"apollo": 0, "stems": 1, "structure": 1, "lyrics": 1}

    # 3. Change whisper_language -> invalidates lyrics only
    atomic_write_json(manifest_path, {**base_manifest, "whisper_language": "auto"})
    run_batch(
        manifest_path=manifest_path,
        output_dir=out_dir,
        apollo_fn=_fake_apollo,
        stems_fn=_fake_stems,
        structure_fn=_fake_structure,
        lyrics_fn=_fake_lyrics,
    )
    assert counts == {"apollo": 0, "stems": 1, "structure": 1, "lyrics": 2}

    # 4. Change preset -> invalidates stems, structure & lyrics
    run_batch(
        manifest_path=manifest_path,
        output_dir=out_dir,
        preset="fast_demucs",
        apollo_fn=_fake_apollo,
        stems_fn=_fake_stems,
        structure_fn=_fake_structure,
        lyrics_fn=_fake_lyrics,
    )
    assert counts == {"apollo": 0, "stems": 2, "structure": 2, "lyrics": 3}

    # 5. force=True recomputes stems, structure & lyrics even with identical params
    run_batch(
        manifest_path=manifest_path,
        output_dir=out_dir,
        preset="fast_demucs",
        force=True,
        apollo_fn=_fake_apollo,
        stems_fn=_fake_stems,
        structure_fn=_fake_structure,
        lyrics_fn=_fake_lyrics,
    )
    assert counts == {"apollo": 0, "stems": 3, "structure": 3, "lyrics": 4}

    # 6. CLI --preset precedence in gpu_batch.main & dijay-worker process-batch
    seen_presets: list[Any] = []
    import worker.gpu_batch as gb_mod

    monkeypatch.setattr(gb_mod, "run_batch", lambda **kw: seen_presets.append(kw["preset"]) or {})
    gpu_batch_main(["process-batch", "--manifest", str(manifest_path)])
    gpu_batch_main(["process-batch", "--manifest", str(manifest_path), "--preset", "fast_demucs"])
    assert seen_presets == [None, "fast_demucs"]

    runner = CliRunner()
    res = runner.invoke(worker_app, ["process-batch", "--manifest", str(manifest_path), "--preset", "fast_demucs"])
    assert res.exit_code == 0
    assert seen_presets[-1] == "fast_demucs"

    # Restore real run_batch and verify failed_count > 0 error aggregation
    monkeypatch.undo()
    bad_manifest = tmp_path / "bad_manifest.json"
    atomic_write_json(
        bad_manifest,
        {
            "project_name": "fail_proj",
            "tracks": [
                {
                    "track_id": "missing_t",
                    "sha256": "f" * 64,
                    "decoded_path": str(tmp_path / "does_not_exist.wav"),
                    "needs_apollo": False,
                }
            ],
        },
    )
    fail_out = tmp_path / "fail_cache"
    with pytest.raises(RuntimeError, match="1 failed track"):
        run_batch(manifest_path=bad_manifest, output_dir=fail_out, device="cpu")
    summary = json.loads((fail_out / "batch_summary.json").read_text(encoding="utf-8"))
    assert summary["failed"] == 1
    assert summary["succeeded"] == 0
    assert summary["results"][0]["status"] == "error"


def test_cli_enhance_projects_dir_and_clean_error_exit(tmp_path: Path) -> None:
    from typer.testing import CliRunner

    from dijay.cli import app

    runner = CliRunner()
    res = runner.invoke(
        app,
        [
            "enhance",
            "missing_proj",
            "--mode",
            "local_cpu",
            "--projects-dir",
            str(tmp_path / "custom_projects"),
        ],
    )
    assert res.exit_code == 1
    combined = (res.stdout + res.stderr).lower()
    assert "not yet implemented" not in combined
    assert "traceback" not in combined
    assert "custom_projects" in combined


def test_structure_compressed_vinahouse_drop_buildup_and_flat_negative() -> None:
    from dijay.analysis.structure import compute_bar_energies

    sr = 44100
    bar_sec = 1.75
    n_bars = 24
    duration_sec = n_bars * bar_sec
    n_samples = int(round(duration_sec * sr))
    downbeats = [i * bar_sec for i in range(n_bars)]

    drums = np.zeros((2, n_samples), dtype=np.float32)
    bass = np.zeros((2, n_samples), dtype=np.float32)
    vocals = np.zeros((2, n_samples), dtype=np.float32)

    def _fill_bar(bar_1: int, db_amp: float, voc_amp: float = 0.0) -> None:
        s0 = int(round((bar_1 - 1) * bar_sec * sr))
        s1 = int(round(bar_1 * bar_sec * sr))
        drums[:, s0:s1] = db_amp * 0.55
        bass[:, s0:s1] = db_amp * 0.45
        if voc_amp > 0.0:
            vocals[:, s0:s1] = voc_amp

    # Bars 1-2: quiet intro (-26 dB)
    for b in (1, 2):
        _fill_bar(b, 0.05)
    # Bars 3-4: rising buildup (-22 dB -> -16 dB)
    _fill_bar(3, 0.08)
    _fill_bar(4, 0.16)
    # Bars 5-12: compressed drop 1 (-14.5 dB, bar 12 turnaround fill -23 dB)
    for b in range(5, 12):
        _fill_bar(b, 0.188)
    _fill_bar(12, 0.07)
    # Bars 13-16: vocal chorus at full loudness (-14.5 dB, vocals active)
    for b in range(13, 17):
        _fill_bar(b, 0.188, voc_amp=0.10)
    # Bars 17-24: compressed drop 2 with 1-bar snare spike at bar 19 (-11.5 dB) & bar 24 turnaround (-23 dB)
    for b in range(17, 24):
        _fill_bar(b, 0.265 if b == 19 else 0.188)
    _fill_bar(24, 0.07)

    segs = [
        SegmentInfo(label="intro", start_sec=0.0, end_sec=2 * bar_sec, start_bar=1, end_bar=1),
        SegmentInfo(label="inst", start_sec=2 * bar_sec, end_sec=4 * bar_sec, start_bar=1, end_bar=1),
        SegmentInfo(label="inst", start_sec=4 * bar_sec, end_sec=12 * bar_sec, start_bar=1, end_bar=1),
        SegmentInfo(label="chorus", start_sec=12 * bar_sec, end_sec=16 * bar_sec, start_bar=1, end_bar=1),
        SegmentInfo(label="inst", start_sec=16 * bar_sec, end_sec=24 * bar_sec, start_bar=1, end_bar=1),
    ]

    bars, refined, _, _ = compute_bar_energies(
        drums_2xn=drums,
        bass_2xn=bass,
        vocals_2xn=vocals,
        downbeats=downbeats,
        duration_sec=duration_sec,
        segments=segs,
        sr=sr,
    )
    db_arr = np.array([b.drums_bass_rms_db for b in bars])
    assert float(np.max(db_arr) - np.median(db_arr)) < 3.5  # compressed club dynamics
    assert refined[0].label == "intro"
    assert refined[1].label == "buildup"
    assert refined[2].label == "drop"
    assert refined[3].label == "chorus"  # vocal_density > 0.6 stays chorus
    assert refined[4].label == "drop"

    # Negative check 1: constant flat signal across all bars must NOT emit drop/buildup/break
    flat_n = int(round(8 * bar_sec * sr))
    flat_drums = np.full((2, flat_n), 0.15, dtype=np.float32)
    flat_bass = np.full((2, flat_n), 0.12, dtype=np.float32)
    flat_voc = np.zeros((2, flat_n), dtype=np.float32)
    flat_segs = [
        SegmentInfo(label="inst", start_sec=0.0, end_sec=4 * bar_sec, start_bar=1, end_bar=1),
        SegmentInfo(label="inst", start_sec=4 * bar_sec, end_sec=8 * bar_sec, start_bar=1, end_bar=1),
    ]
    _, flat_refined, _, _ = compute_bar_energies(
        drums_2xn=flat_drums,
        bass_2xn=flat_bass,
        vocals_2xn=flat_voc,
        downbeats=[i * bar_sec for i in range(8)],
        duration_sec=8 * bar_sec,
        segments=flat_segs,
        sr=sr,
    )
    assert all(s.label not in {"drop", "buildup", "break"} for s in flat_refined)

    # Negative check 2: pure silence must NOT emit drop/buildup/break
    _, sil_refined, _, _ = compute_bar_energies(
        drums_2xn=np.zeros((2, flat_n), dtype=np.float32),
        bass_2xn=np.zeros((2, flat_n), dtype=np.float32),
        vocals_2xn=flat_voc,
        downbeats=[i * bar_sec for i in range(8)],
        duration_sec=8 * bar_sec,
        segments=flat_segs,
        sr=sr,
    )
    assert all(s.label not in {"drop", "buildup", "break"} for s in sil_refined)


def test_lyrics_hallucination_guard_and_legitimate_repeats(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bpm = 136.0
    beat_sec = 60.0 / bpm
    bar_sec = 4.0 * beat_sec
    beats = [i * beat_sec for i in range(64)]
    downbeats = [i * bar_sec for i in range(16)]

    vocals_wav = tmp_path / "vocals_guard.wav"
    _write_f32_wav(vocals_wav, np.zeros((2, 44100 * 4), dtype=np.float32), sr=44100)

    captured_kwargs: dict[str, Any] = {}

    def _w(text: str, t: float, p: float = 0.9) -> Any:
        return types.SimpleNamespace(word=f" {text}", start=t, end=t + 0.2, probability=p)

    class HallucinatingWhisper:
        def __init__(self, model_size: str, device: str, compute_type: str) -> None:
            pass

        def transcribe(self, path: str, **kwargs: Any) -> tuple[list[Any], Any]:
            captured_kwargs.update(kwargs)
            # 1. High no_speech_prob hallucination segment -> dropped
            seg_nospeech = types.SimpleNamespace(
                no_speech_prob=0.88,
                avg_logprob=-0.9,
                text="Thank you.",
                words=[_w("Thank", 0.1), _w("you.", 0.3)],
            )
            # 2. YouTube outro spam segment -> dropped
            seg_spam = types.SimpleNamespace(
                no_speech_prob=0.1,
                text="Hãy subscribe cho kênh ABC Để không bỏ lỡ những video hấp dẫn",
                words=[
                    _w(tok, 1.0 + i * 0.1)
                    for i, tok in enumerate(
                        ["Hãy", "subscribe", "cho", "kênh", "ABC", "Để", "không", "bỏ", "lỡ", "những", "video", "hấp", "dẫn"]
                    )
                ],
            )
            # 3. Legitimate chorus repeat + extreme consecutive "to me" loop
            seg_real = types.SimpleNamespace(
                no_speech_prob=0.05,
                words=[
                    _w("Bay", bar_sec * 1 + 0.05),
                    _w("lên", bar_sec * 1 + 0.3),
                    _w("Bay", bar_sec * 2 + 0.05),
                    _w("lên", bar_sec * 2 + 0.3),
                    # Extreme 6x consecutive "to me" hallucination loop
                    *[
                        _w(tok, bar_sec * 3 + idx * 0.1)
                        for idx, tok in enumerate(["to", "me,"] * 6)
                    ],
                    # Legitimate second chorus later
                    _w("Bay", bar_sec * 8 + 0.05),
                    _w("lên", bar_sec * 8 + 0.3),
                ],
            )
            info = types.SimpleNamespace(language="vi", language_probability=0.98)
            return [seg_nospeech, seg_spam, seg_real], info

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = HallucinatingWhisper  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)

    res = transcribe_vocals_lyrics(
        vocals_wav=vocals_wav,
        beats=beats,
        downbeats=downbeats,
        bpm=bpm,
        language="vi",
        device="cpu",
        track_id="guard_test",
        sha256="a" * 64,
    )

    assert captured_kwargs["condition_on_previous_text"] is False
    assert captured_kwargs["no_speech_threshold"] == 0.6
    assert captured_kwargs["hallucination_silence_threshold"] == 1.5

    tokens = [w["word"] for w in res["words"]]
    assert "subscribe" not in " ".join(tokens).lower()
    assert "Thank" not in tokens
    # Legitimate 2x consecutive chorus + later chorus preserved; 6x "to me" capped to 2x
    assert tokens == ["Bay", "lên", "Bay", "lên", "to", "me,", "to", "me,", "Bay", "lên"]

    # Verify strict signature fallback (e.g. older faster-whisper without hallucination_silence_threshold)
    strict_kwargs: dict[str, Any] = {}

    class LegacyWhisper:
        def __init__(self, model_size: str, device: str, compute_type: str) -> None:
            pass

        def transcribe(
            self,
            audio: str,
            language: str | None = None,
            word_timestamps: bool = False,
            vad_filter: bool = False,
            vad_parameters: dict[str, Any] | None = None,
            beam_size: int = 5,
            condition_on_previous_text: bool = True,
        ) -> tuple[list[Any], Any]:
            strict_kwargs["condition_on_previous_text"] = condition_on_previous_text
            return [], types.SimpleNamespace(language="vi", language_probability=0.9)

    fake_fw.WhisperModel = LegacyWhisper  # type: ignore[attr-defined]
    res_legacy = transcribe_vocals_lyrics(
        vocals_wav=vocals_wav,
        beats=beats,
        downbeats=downbeats,
        bpm=bpm,
        language="vi",
        device="cpu",
    )
    assert strict_kwargs["condition_on_previous_text"] is False
    assert res_legacy["words"] == []


def test_lyrics_filter_primitive_punctuation_and_boilerplate_guards(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    def _mk(tokens: list[str]) -> list[WordTimestamp]:
        return [
            WordTimestamp(
                word=w,
                start_sec=round(i * 0.2, 4),
                end_sec=round((i + 1) * 0.2, 4),
                bar=1,
                beat=(i % 4) + 1,
            )
            for i, w in enumerate(tokens)
        ]

    # 1. Primitive 1-gram loops of composite lengths collapse to <= 3
    for k in (8, 12, 16, 32, 40):
        out = filter_hallucinated_words(_mk(["lên"] * k))
        assert len(out) == 3, f"k={k} kept {len(out)} words"

    # 2. Primitive 2-gram loops of composite lengths collapse to <= 4
    for k in (8, 12, 16):
        out = filter_hallucinated_words(_mk(["bay", "lên"] * k))
        assert len(out) == 4, f"k={k} kept {len(out)} words"

    # 3. 9..16-word boilerplate phrase loops collapse to 2 repeats
    phrase_11 = ["Hãy", "subscribe", "cho", "kênh", "này", "để", "xem", "nhiều", "video", "mới", "nhé"]
    out_11 = filter_hallucinated_words(_mk(phrase_11 * 5))
    assert len(out_11) == 22

    phrase_16 = [f"từ{i}" for i in range(16)]
    out_16 = filter_hallucinated_words(_mk(phrase_16 * 4))
    assert len(out_16) == 32

    # 4. Punctuation-interleaved loop cannot bypass filtering
    out_punct = filter_hallucinated_words(_mk(["lên", "..."] * 6))
    content_punct = [w.word for w in out_punct if _norm_token(w.word)]
    assert len(content_punct) == 3
    assert content_punct == ["lên", "lên", "lên"]

    out_punct_tail = filter_hallucinated_words(_mk(["lên", "..."] * 6 + ["xong"]))
    assert [w.word for w in out_punct_tail if _norm_token(w.word)] == ["lên", "lên", "lên", "xong"]

    # 5. Legitimate chorus repeats (separated or < 4 consecutive 2-gram repeats) stay intact
    legit_sep = ["Bay", "lên", "Bay", "lên", "hát", "đi", "Bay", "lên", "Bay", "lên"]
    assert [w.word for w in filter_hallucinated_words(_mk(legit_sep))] == legit_sep

    legit_3x = ["Bay", "lên"] * 3
    assert [w.word for w in filter_hallucinated_words(_mk(legit_3x))] == legit_3x

    # 6. _BOILERPLATE_PATTERNS suppresses "Thank you for watching" and standalone "Thank you." loops
    #    while preserving "Thank you" embedded inside normal lyric sentences
    vocals_wav = tmp_path / "vocals_bp.wav"
    _write_f32_wav(vocals_wav, np.zeros((2, 44100 * 2), dtype=np.float32), sr=44100)

    def _w(text: str, t: float) -> Any:
        return types.SimpleNamespace(word=f" {text}", start=t, end=t + 0.15, probability=0.95)

    class BoilerplateWhisper:
        def __init__(self, model_size: str, device: str, compute_type: str) -> None:
            pass

        def transcribe(self, path: str, **kwargs: Any) -> tuple[list[Any], Any]:
            segs = [
                types.SimpleNamespace(
                    no_speech_prob=0.05,
                    text="Thank you for watching",
                    words=[_w("Thank", 0.1), _w("you", 0.2), _w("for", 0.3), _w("watching", 0.4)],
                ),
                types.SimpleNamespace(
                    no_speech_prob=0.05,
                    text="Thank you.",
                    words=[_w("Thank", 1.0), _w("you.", 1.2)],
                ),
                types.SimpleNamespace(
                    no_speech_prob=0.05,
                    text="Thanks.",
                    words=[_w("Thanks.", 2.0)],
                ),
                types.SimpleNamespace(
                    no_speech_prob=0.05,
                    text="Thank you. Thank you.",
                    words=[_w("Thank", 3.0), _w("you.", 3.1), _w("Thank", 3.2), _w("you.", 3.3)],
                ),
                types.SimpleNamespace(
                    no_speech_prob=0.05,
                    text="Thank you for staying with me",
                    words=[
                        _w("Thank", 4.0),
                        _w("you", 4.1),
                        _w("for", 4.2),
                        _w("staying", 4.3),
                        _w("with", 4.4),
                        _w("me", 4.5),
                    ],
                ),
            ]
            return segs, types.SimpleNamespace(language="en", language_probability=0.99)

    fake_fw = types.ModuleType("faster_whisper")
    fake_fw.WhisperModel = BoilerplateWhisper  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", fake_fw)

    res = transcribe_vocals_lyrics(
        vocals_wav=vocals_wav,
        beats=[i * 0.5 for i in range(16)],
        downbeats=[i * 2.0 for i in range(4)],
        bpm=120.0,
        language="auto",
        device="cpu",
        track_id="bp_test",
        sha256="a" * 64,
    )
    assert res["text"] == "Thank you for staying with me"
    assert [w["word"] for w in res["words"]] == ["Thank", "you", "for", "staying", "with", "me"]


def test_structure_start_end_exemption_and_single_downbeat_fallback() -> None:
    from dijay.analysis.structure import _rescale_beatgrid, compute_bar_energies

    # 1. Single downbeat ([0.0]) with >= 8 beats must fall back to beats[::4]
    beat_dur_68 = 60.0 / 68.0
    beats_68 = [i * beat_dur_68 for i in range(16)]
    beats_out, downbeats_out = _rescale_beatgrid(
        raw_beats=beats_68,
        raw_downbeats=[0.0],
        raw_bpm=68.0,
        norm_bpm=136.0,
        factor=2.0,
        duration_sec=16 * beat_dur_68,
    )
    assert len(beats_out) >= 32
    assert len(downbeats_out) >= 8
    assert downbeats_out == beats_out[::4]

    # 2. "start" and "end" boundary segments must NOT be relabeled "break" even when quiet
    sr = 44100
    bar_sec = 2.0
    n_bars = 8
    duration_sec = n_bars * bar_sec
    n_samples = int(duration_sec * sr)
    downbeats = [i * bar_sec for i in range(n_bars)]

    drums = np.zeros((2, n_samples), dtype=np.float32)
    bass = np.zeros((2, n_samples), dtype=np.float32)
    vocals = np.zeros((2, n_samples), dtype=np.float32)

    # Bar 1: quiet start (0..0.3s) + intro; bars 2-3: loud verse; bar 4: quiet break; bars 5-7: loud drop; bar 8: quiet end
    drums[:, : int(2.0 * sr)] = 0.005
    drums[:, int(2.0 * sr) : int(6.0 * sr)] = 0.5
    drums[:, int(6.0 * sr) : int(8.0 * sr)] = 0.005
    drums[:, int(8.0 * sr) : int(14.0 * sr)] = 0.65
    bass[:, int(8.0 * sr) : int(14.0 * sr)] = 0.55
    drums[:, int(14.0 * sr) :] = 0.005

    segs = [
        SegmentInfo(label="start", start_sec=0.0, end_sec=0.3, start_bar=1, end_bar=1),
        SegmentInfo(label="intro", start_sec=0.3, end_sec=2.0, start_bar=1, end_bar=1),
        SegmentInfo(label="verse", start_sec=2.0, end_sec=6.0, start_bar=1, end_bar=1),
        SegmentInfo(label="verse", start_sec=6.0, end_sec=8.0, start_bar=1, end_bar=1),
        SegmentInfo(label="inst", start_sec=8.0, end_sec=14.0, start_bar=1, end_bar=1),
        SegmentInfo(label="end", start_sec=14.0, end_sec=16.0, start_bar=1, end_bar=1),
    ]
    _, refined, _, _ = compute_bar_energies(
        drums_2xn=drums,
        bass_2xn=bass,
        vocals_2xn=vocals,
        downbeats=downbeats,
        duration_sec=duration_sec,
        segments=segs,
        sr=sr,
    )
    assert refined[0].label == "start"
    assert refined[1].label == "intro"
    assert refined[3].label == "break"
    assert refined[4].label == "drop"
    assert refined[5].label == "end"


def test_gpu_batch_lyrics_meta_param_version_validation(tmp_path: Path) -> None:
    from worker.gpu_batch import _is_lyrics_cache_valid, run_batch

    sr = 44100
    n = sr * 2
    audio = np.zeros((2, n), dtype=np.float32)
    sha = "d" * 64
    dec_wav = tmp_path / "decoded" / "t1.wav"
    _write_f32_wav(dec_wav, audio, sr=sr)

    manifest_path = tmp_path / "manifest.json"
    out_dir = tmp_path / "cache"
    atomic_write_json(
        manifest_path,
        {
            "project_name": "lyrics_ver_test",
            "preset": "pro_hybrid",
            "force_apollo": False,
            "whisper_model": "large-v3-turbo",
            "whisper_language": "vi",
            "tracks": [
                {
                    "track_id": "t1",
                    "sha256": sha,
                    "decoded_path": str(dec_wav),
                    "source_tier": "lossless_verified",
                    "needs_apollo": False,
                }
            ],
        },
    )

    lyrics_calls = {"n": 0}

    def _fake_stems(**kw: Any) -> dict[str, Path]:
        sdir = kw["stems_dir"]
        sdir.mkdir(parents=True, exist_ok=True)
        out = {}
        for s in STEM_NAMES:
            p = sdir / f"{s}.wav"
            if not p.is_file():
                _write_f32_wav(p, audio, sr=sr)
            out[s] = p
        atomic_write_json(sdir / "stems_meta.json", {"ok": True})
        return out

    def _fake_structure(**kw: Any) -> dict[str, Any]:
        return {"track_id": "t1", "sha256": sha, "bpm": 136.0, "raw_bpm": 136.0, "beats": [0.0], "downbeats": [0.0]}

    def _fake_lyrics(**kw: Any) -> dict[str, Any]:
        lyrics_calls["n"] += 1
        return {"track_id": "t1", "sha256": sha, "words": []}

    run_batch(
        manifest_path=manifest_path,
        output_dir=out_dir,
        stems_fn=_fake_stems,
        structure_fn=_fake_structure,
        lyrics_fn=_fake_lyrics,
    )
    assert lyrics_calls["n"] == 1

    lyrics_json = out_dir / sha / "analysis" / "lyrics.json"
    lyrics_meta_json = out_dir / sha / "analysis" / "lyrics_meta.json"
    meta = json.loads(lyrics_meta_json.read_text(encoding="utf-8"))
    assert meta["param_version"] == LYRICS_PARAM_VERSION
    assert _is_lyrics_cache_valid(lyrics_json, lyrics_meta_json, meta) is True

    # Older param_version triggers invalidation & recompute
    stale_meta = {**meta, "param_version": LYRICS_PARAM_VERSION - 1}
    atomic_write_json(lyrics_meta_json, stale_meta)
    assert _is_lyrics_cache_valid(lyrics_json, lyrics_meta_json, meta) is False

    run_batch(
        manifest_path=manifest_path,
        output_dir=out_dir,
        stems_fn=_fake_stems,
        structure_fn=_fake_structure,
        lyrics_fn=_fake_lyrics,
    )
    assert lyrics_calls["n"] == 2


def test_evaluate_track_upscale_and_detect_local_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from dijay.ai.apollo import detect_local_device, evaluate_track_upscale

    def _audit(tier: SourceTier, needs_apollo: bool, codec: str, cutoff: float, st: SourceType) -> TrackAudit:
        return TrackAudit(
            track_id="trk_1",
            sha256="c" * 64,
            source_type=st,
            source_tier=tier,
            needs_apollo=needs_apollo,
            codec=codec,
            container_ext="flac" if codec == "flac" else "webm",
            sample_rate_hz=44100,
            channels=2,
            spectral_cutoff_hz=cutoff,
            integrated_lufs=-10.0,
            true_peak_dbtp=-4.0,
            raw_path="raw/trk_1.wav",
            decoded_path="decoded/trk_1.wav",
            spectrogram_path="cache/c/spectrogram.png",
        )

    d_lossless = evaluate_track_upscale(
        _audit(SourceTier.LOSSLESS_VERIFIED, False, "flac", 21500.0, SourceType.LOCAL),
        title="Lossless Track",
    )
    assert d_lossless.should_upscale is False
    assert d_lossless.reason_code == "already_lossless"
    assert "lossless" in d_lossless.message.lower()

    d_high = evaluate_track_upscale(
        _audit(SourceTier.HIGH_320_VERIFIED, False, "mp3", 19800.0, SourceType.LOCAL),
        title="MP3 320",
    )
    assert d_high.should_upscale is False
    assert d_high.reason_code == "already_high_quality"

    d_yt = evaluate_track_upscale(
        _audit(SourceTier.LOSSY_STREAM, True, "opus", 16200.0, SourceType.YOUTUBE),
        title="YouTube Mix",
    )
    assert d_yt.should_upscale is True
    assert d_yt.reason_code == "needs_upscale"

    d_forced = evaluate_track_upscale(
        _audit(SourceTier.LOSSLESS_VERIFIED, False, "flac", 21500.0, SourceType.LOCAL),
        title="Lossless Track",
        force_apollo=True,
    )
    assert d_forced.should_upscale is True
    assert d_forced.reason_code == "forced"

    # detect_local_device prefers CUDA GPU when available, else CPU
    fake_cuda_torch = _make_fake_torch_module(cuda_available=True)
    fake_cuda_torch.cuda.get_device_name = lambda idx: "RTX 3090"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_cuda_torch)
    dev, label = detect_local_device()
    assert dev == "cuda"
    assert "RTX 3090" in label

    fake_cpu_torch = _make_fake_torch_module(cuda_available=False)
    monkeypatch.setitem(sys.modules, "torch", fake_cpu_torch)
    dev2, label2 = detect_local_device()
    assert dev2 == "cpu"
    assert "CPU" in label2


def test_check_vast_availability_branches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from dijay.ai.remote_gpu import check_vast_availability

    cfg = DijaySettings(projects_dir=tmp_path / "projects", vast_host=None)

    # 1. Missing host
    st1 = check_vast_availability(settings=cfg)
    assert st1.available is False
    assert "host" in st1.reason.lower()

    # 2. Missing key file
    missing_key = tmp_path / "does_not_exist_key"
    st2 = check_vast_availability(vast_host="ssh.vast.ai", vast_key=missing_key, settings=cfg)
    assert st2.available is False
    assert st2.key_exists is False
    assert "key" in st2.reason.lower()

    # 3. SSH connection refused
    real_key = tmp_path / "id_ed25519"
    real_key.write_text("dummy", encoding="utf-8")

    def _fake_run_fail(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=args[0], returncode=255, stdout="", stderr="Connection refused")

    monkeypatch.setattr(subprocess, "run", _fake_run_fail)
    st3 = check_vast_availability(vast_host="ssh.vast.ai", vast_port=2222, vast_key=real_key, settings=cfg)
    assert st3.available is False
    assert "Connection refused" in st3.reason

    # 4. SSH reachable
    def _fake_run_ok(*args: Any, **kwargs: Any) -> subprocess.CompletedProcess[str]:
        return subprocess.CompletedProcess(args=args[0], returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_run_ok)
    st4 = check_vast_availability(vast_host="ssh.vast.ai", vast_port=2222, vast_key=real_key, settings=cfg)
    assert st4.available is True


def test_upscale_pipeline_lossless_skip_and_local_gpu_cpu_fallback(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from dijay.ai.remote_gpu import run_upscale_pipeline

    settings = DijaySettings(projects_dir=tmp_path / "projects", vast_host=None)
    paths = settings.get_project_paths("upscale_demo")
    paths.ensure_dirs()

    sr = 44100
    audio = np.ones((2, sr), dtype=np.float32) * 0.25

    def _register(tid: str, sha: str, title: str, tier: SourceTier, needs_apollo: bool, st: SourceType) -> TrackRecord:
        dec = paths.decoded_wav_for(tid)
        _write_f32_wav(dec, audio, sr=sr)
        meta = TrackMeta(
            track_id=tid,
            source_url_or_path=f"https://youtu.be/{tid}" if st == SourceType.YOUTUBE else f"/tmp/{tid}.flac",
            source_type=st,
            extractor="youtube" if st == SourceType.YOUTUBE else "local",
            original_ext="webm" if st == SourceType.YOUTUBE else "flac",
            title=title,
            sha256=sha,
            raw_path=f"raw/{tid}.raw",
        )
        audit = TrackAudit(
            track_id=tid,
            sha256=sha,
            source_type=st,
            source_tier=tier,
            needs_apollo=needs_apollo,
            codec="opus" if st == SourceType.YOUTUBE else "flac",
            container_ext="webm" if st == SourceType.YOUTUBE else "flac",
            sample_rate_hz=sr,
            channels=2,
            spectral_cutoff_hz=16000.0 if st == SourceType.YOUTUBE else 21800.0,
            integrated_lufs=-10.0,
            true_peak_dbtp=-4.0,
            raw_path=f"raw/{tid}.raw",
            decoded_path=f"decoded/{tid}.wav",
            spectrogram_path=f"cache/{sha}/spectrogram.png",
        )
        return TrackRecord(track_id=tid, meta=meta, audit=audit, status=TrackStatus.DECODED)

    state = ProjectState(
        project_name="upscale_demo",
        tracks={
            "t_lossless": _register("t_lossless", "1" * 64, "FLAC Master", SourceTier.LOSSLESS_VERIFIED, False, SourceType.LOCAL),
            "t_yt": _register("t_yt", "2" * 64, "YouTube Vinahouse", SourceTier.LOSSY_STREAM, True, SourceType.YOUTUBE),
        },
    )
    save_project(paths.project_json, state)

    # 1. Lossless-only target -> skipped cleanly without calling Apollo
    called: list[tuple[str, str]] = []

    def _fake_apollo_track(**kw: Any) -> tuple[Path, bool]:
        called.append((kw["audit"].track_id, kw["device"]))
        out_p = paths.apollo_wav_for(kw["audit"].sha256)
        _write_f32_wav(out_p, audio, sr=sr)
        return out_p, True

    s_lossless = run_upscale_pipeline(
        project="upscale_demo",
        track_ids=["t_lossless"],
        mode="auto",
        settings=settings,
        apollo_track_fn=_fake_apollo_track,
    )
    assert s_lossless.mode_used == "none"
    assert s_lossless.skipped_lossless_tracks == ["t_lossless"]
    assert s_lossless.upscaled_tracks == []
    assert called == []
    assert any("lossless" in m.lower() for m in s_lossless.messages)

    # 2. User declines local fallback when Vast.ai is unavailable -> cancelled
    fake_cpu_torch = _make_fake_torch_module(cuda_available=False)
    monkeypatch.setitem(sys.modules, "torch", fake_cpu_torch)
    prompted: list[str] = []

    def _decline(vast_st: Any, local_label: str) -> bool:
        prompted.append(local_label)
        return False

    s_cancel = run_upscale_pipeline(
        project="upscale_demo",
        mode="auto",
        settings=settings,
        confirm_local_fallback_fn=_decline,
        apollo_track_fn=_fake_apollo_track,
    )
    assert s_cancel.cancelled is True
    assert s_cancel.skipped_lossless_tracks == ["t_lossless"]
    assert s_cancel.upscaled_tracks == []
    assert prompted == ["Local CPU"]
    assert called == []

    # 3. Local GPU available & user confirms -> uses CUDA GPU and skips lossless track
    fake_cuda_torch = _make_fake_torch_module(cuda_available=True)
    fake_cuda_torch.cuda.get_device_name = lambda idx: "Local RTX"  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "torch", fake_cuda_torch)

    s_gpu = run_upscale_pipeline(
        project="upscale_demo",
        mode="auto",
        settings=settings,
        confirm_local_fallback_fn=lambda _v, _lbl: True,
        apollo_track_fn=_fake_apollo_track,
    )
    assert s_gpu.cancelled is False
    assert s_gpu.mode_used == "local_gpu"
    assert s_gpu.device_used == "cuda"
    assert "Local RTX" in s_gpu.device_label
    assert s_gpu.skipped_lossless_tracks == ["t_lossless"]
    assert s_gpu.upscaled_tracks == ["t_yt"]
    assert called == [("t_yt", "cuda")]


def test_cli_upscale_interactive_prompt_and_lossless_skip(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from typer.testing import CliRunner

    from dijay.cli import app

    projects_dir = tmp_path / "projects"
    settings = DijaySettings(projects_dir=projects_dir, vast_host=None)
    paths = settings.get_project_paths("cli_up")
    paths.ensure_dirs()

    sr = 44100
    audio = np.ones((2, sr), dtype=np.float32) * 0.2
    dec_l = paths.decoded_wav_for("t_flac")
    dec_y = paths.decoded_wav_for("t_yt")
    _write_f32_wav(dec_l, audio, sr=sr)
    _write_f32_wav(dec_y, audio, sr=sr)

    state = ProjectState(
        project_name="cli_up",
        tracks={
            "t_flac": TrackRecord(
                track_id="t_flac",
                meta=TrackMeta(
                    track_id="t_flac",
                    source_url_or_path="/tmp/a.flac",
                    source_type=SourceType.LOCAL,
                    extractor="local",
                    original_ext="flac",
                    title="Lossless Song",
                    sha256="3" * 64,
                    raw_path="raw/a.flac",
                ),
                audit=TrackAudit(
                    track_id="t_flac",
                    sha256="3" * 64,
                    source_type=SourceType.LOCAL,
                    source_tier=SourceTier.LOSSLESS_VERIFIED,
                    needs_apollo=False,
                    codec="flac",
                    container_ext="flac",
                    sample_rate_hz=sr,
                    channels=2,
                    spectral_cutoff_hz=21500.0,
                    integrated_lufs=-10.0,
                    true_peak_dbtp=-4.0,
                    raw_path="raw/a.flac",
                    decoded_path="decoded/t_flac.wav",
                    spectrogram_path="cache/3/spectrogram.png",
                ),
                status=TrackStatus.DECODED,
            ),
            "t_yt": TrackRecord(
                track_id="t_yt",
                meta=TrackMeta(
                    track_id="t_yt",
                    source_url_or_path="https://youtu.be/abc",
                    source_type=SourceType.YOUTUBE,
                    extractor="youtube",
                    original_ext="webm",
                    title="YT Track",
                    sha256="4" * 64,
                    raw_path="raw/b.webm",
                ),
                audit=TrackAudit(
                    track_id="t_yt",
                    sha256="4" * 64,
                    source_type=SourceType.YOUTUBE,
                    source_tier=SourceTier.LOSSY_STREAM,
                    needs_apollo=True,
                    codec="opus",
                    container_ext="webm",
                    sample_rate_hz=sr,
                    channels=2,
                    spectral_cutoff_hz=16000.0,
                    integrated_lufs=-10.0,
                    true_peak_dbtp=-4.0,
                    raw_path="raw/b.webm",
                    decoded_path="decoded/t_yt.wav",
                    spectrogram_path="cache/4/spectrogram.png",
                ),
                status=TrackStatus.DECODED,
            ),
        },
    )
    save_project(paths.project_json, state)

    monkeypatch.delenv("DIJAY_VAST_HOST", raising=False)
    runner = CliRunner()
    # User answers 'n' to CPU fallback prompt -> cancels cleanly with lossless notice shown
    res = runner.invoke(
        app,
        ["upscale", "cli_up", "--projects-dir", str(projects_dir)],
        input="n\n",
    )
    assert res.exit_code == 0, res.output
    out_low = res.output.lower()
    assert "lossless" in out_low
    assert "vast.ai" in out_low
    assert "hủy" in out_low
