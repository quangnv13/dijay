"""Configuration, Mastering Profiles, and Project Path helpers for dijay."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class MasteringProfileSpec(BaseModel):
    """Target loudness and DSP parameters for a mastering output profile."""

    name: str
    target_lufs: float
    true_peak_dbtp: float
    hpf_hz: float = 28.0
    sub_harmonic_wet: float = 0.12
    kick_punch_hz: float = 100.0
    kick_punch_db: float = 1.2
    deharsh_db: float = -2.0
    hf_exciter_wet: float = 0.12


class ProjectPaths(BaseModel):
    """Resolved filesystem paths for a dijay project under projects/<name>/."""

    root: Path

    @property
    def project_json(self) -> Path:
        return self.root / "project.json"

    @property
    def mix_plan_json(self) -> Path:
        return self.root / "mix_plan.json"

    @property
    def r3_filter_report_json(self) -> Path:
        return self.root / "r3_filter_report.json"

    @property
    def r3_filter_report_md(self) -> Path:
        return self.root / "r3_filter_report.md"

    @property
    def raw_dir(self) -> Path:
        return self.root / "raw"

    @property
    def raw_meta_json(self) -> Path:
        return self.raw_dir / "track_meta.json"

    @property
    def decoded_dir(self) -> Path:
        return self.root / "decoded"

    @property
    def cache_dir(self) -> Path:
        return self.root / "cache"

    @property
    def previews_dir(self) -> Path:
        return self.root / "previews"

    @property
    def exports_dir(self) -> Path:
        return self.root / "exports"

    @property
    def samples_dir(self) -> Path:
        return self.root / "samples"

    def ensure_dirs(self) -> None:
        for d in (
            self.root,
            self.raw_dir,
            self.decoded_dir,
            self.cache_dir,
            self.previews_dir,
            self.exports_dir,
            self.samples_dir,
        ):
            d.mkdir(parents=True, exist_ok=True)

    def sample_wav_for(self, filename: str) -> Path:
        return self.samples_dir / filename

    def decoded_wav_for(self, track_id: str) -> Path:
        return self.decoded_dir / f"{track_id}.wav"

    def cache_for(self, sha256: str) -> Path:
        return self.cache_dir / sha256

    def audit_json_for(self, sha256: str) -> Path:
        return self.cache_for(sha256) / "audit.json"

    def spectrogram_for(self, sha256: str) -> Path:
        return self.cache_for(sha256) / "spectrogram.png"

    def apollo_wav_for(self, sha256: str) -> Path:
        return self.cache_for(sha256) / "apollo.wav"

    def stems_dir_for(self, sha256: str) -> Path:
        return self.cache_for(sha256) / "stems"

    def stem_wav_for(self, sha256: str, stem_name: str) -> Path:
        return self.stems_dir_for(sha256) / f"{stem_name}.wav"

    def analysis_dir_for(self, sha256: str) -> Path:
        return self.cache_for(sha256) / "analysis"

    def analysis_json_for(self, sha256: str, kind: str) -> Path:
        return self.analysis_dir_for(sha256) / f"{kind}.json"


def _default_mastering_profiles() -> dict[str, MasteringProfileSpec]:
    return {
        "pa_club": MasteringProfileSpec(
            name="pa_club",
            target_lufs=-10.0,
            true_peak_dbtp=-1.0,
            hpf_hz=28.0,
            sub_harmonic_wet=0.12,
            kick_punch_hz=100.0,
            kick_punch_db=1.2,
            deharsh_db=-2.0,
            hf_exciter_wet=0.12,
        ),
        "youtube": MasteringProfileSpec(
            name="youtube",
            target_lufs=-14.0,
            true_peak_dbtp=-1.0,
            hpf_hz=28.0,
            sub_harmonic_wet=0.10,
            kick_punch_hz=100.0,
            kick_punch_db=1.0,
            deharsh_db=-1.5,
            hf_exciter_wet=0.10,
        ),
    }


class DijaySettings(BaseSettings):
    """Global settings configurable via DIJAY_* environment variables or .env."""

    model_config = SettingsConfigDict(
        env_prefix="DIJAY_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Paths & Ingest
    projects_dir: Path = Path("projects")
    yt_cookies_file: Path | None = None
    yt_cookies_from_browser: str | None = None
    yt_js_runtimes: dict[str, dict[str, Any]] = Field(
        default_factory=lambda: {"node": {}}
    )
    yt_remote_components: list[str] = Field(default_factory=lambda: ["ejs:github"])

    # Vast.ai SSH (NO hardcoded host/port/user/key!)
    vast_host: str | None = None
    vast_port: int = 22
    vast_user: str = "root"
    vast_key: Path | None = None
    vast_workdir: str = "/workspace/dijay_worker"
    gpu_mode: Literal["vast_ssh", "local_cpu"] = "vast_ssh"

    # Audio & Audit Invariants
    sample_rate: int = 44100
    channels: int = 2
    internal_dtype: str = "float32"
    headroom_target_dbtp: float = -4.0
    min_peak_reduction_trigger_dbtp: float = -1.0
    min_peak_reduction_db: float = 4.0
    lossless_cutoff_hz: float = 20500.0
    high_320_cutoff_hz: float = 19000.0
    clipping_true_peak_warn_dbtp: float = 2.0
    clipping_consecutive_samples: int = 3

    # AI & Analysis Defaults
    apollo_repo: str = "patriotyk/Apollo"
    apollo_checkpoint: str = "apollo_model_uni.ckpt"
    apollo_chunk_sec: float = 12.0
    apollo_overlap_sec: float = 2.0
    stem_preset: Literal["pro_hybrid", "fast_demucs"] = "pro_hybrid"
    roformer_model: str = "model_bs_roformer_ep_317_sdr_12.9755.ckpt"
    demucs_model: str = "htdemucs_ft"
    whisper_model: str = "large-v3-turbo"
    whisper_language: str | None = "vi"
    bpm_min: float = 124.0
    bpm_max: float = 150.0

    # Planner & Mixer Defaults
    max_bpm_stretch_pct: float = 6.0
    warn_bpm_stretch_pct: float = 5.0
    micro_fade_ms: float = 10.0
    svf_block_size: int = 64
    preview_pre_sec: float = 15.0
    preview_post_sec: float = 15.0
    sampler_default_gain_db: float = -6.0
    sampler_max_custom_wav_bytes: int = 50 * 1024 * 1024

    # Mastering Profiles
    mastering_profiles: dict[str, MasteringProfileSpec] = Field(
        default_factory=_default_mastering_profiles
    )
    ab_compare_lufs: float = -12.0
    ab_sample_sec: float = 20.0

    def get_project_paths(self, project_name: str) -> ProjectPaths:
        return ProjectPaths(root=self.projects_dir / project_name)


def get_settings() -> DijaySettings:
    """Return fresh settings (reads current environment without stale caching)."""
    return DijaySettings()
