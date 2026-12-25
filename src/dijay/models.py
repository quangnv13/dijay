"""Pydantic v2 domain schemas and atomic JSON persistence helpers for dijay (M1-M6)."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator, model_validator


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def atomic_write_text(path: Path, text: str) -> None:
    """Atomically write text to a file via a same-directory temp file + os.replace."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(path.parent),
        prefix=f".{path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def atomic_write_json(path: Path, data: Any) -> None:
    """Atomically serialize JSON-compatible data (or BaseModel) to disk."""
    if isinstance(data, BaseModel):
        payload = data.model_dump_json(indent=2)
    else:
        payload = json.dumps(data, indent=2, ensure_ascii=False, default=str)
    atomic_write_text(path, payload + "\n")


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class SourceType(str, Enum):
    YOUTUBE = "youtube"
    SOUNDCLOUD = "soundcloud"
    LOCAL = "local"


class SourceTier(str, Enum):
    LOSSLESS_VERIFIED = "lossless_verified"
    HIGH_320_VERIFIED = "high_320_verified"
    LOSSY_STREAM = "lossy_stream"


class StemPreset(str, Enum):
    PRO_HYBRID = "pro_hybrid"
    FAST_DEMUCS = "fast_demucs"


class PlannerMode(str, Enum):
    PEAK_PARTY = "peak_party"
    HARMONIC_SMOOTH = "harmonic_smooth"


class BaseTransitionType(str, Enum):
    BASS_SWAP = "bass_swap"
    DROP_CUT = "drop_cut"
    VIRTUAL_EXTENDED_MIX = "virtual_extended_mix"
    VOCAL_BRIDGE_MASHUP = "vocal_bridge_mashup"
    DROP_TO_BREAKDOWN = "drop_to_breakdown"


class TrackBEntryMode(str, Enum):
    AT_TRANSITION_START = "transition_start"
    CUE_IN_AT_SWAP = "cue_in_at_swap"
    START_ZERO_AT_SWAP = "start_zero_at_swap"


class CrossfaderCurve(str, Enum):
    AUTO = "auto"
    SMOOTH_COSINE = "smooth_cosine"
    EQUAL_POWER = "equal_power"
    LINEAR = "linear"
    FAST_SLAM = "fast_slam"
    SHARP_CUT = "sharp_cut"


class CrossfaderSpeed(str, Enum):
    AUTO = "auto"
    SLOW = "slow"
    MEDIUM = "medium"
    FAST = "fast"
    SLAM = "slam"
    INSTANT = "instant"


class FxOverlayType(str, Enum):
    FILTER_SWEEP = "filter_sweep"
    VOCAL_ECHO_OUT = "vocal_echo_out"
    SPIRAL_OUT = "spiral_out"
    LOOP_ROLL = "loop_roll"
    TRANS_GATE = "trans_gate"
    RISER_BUILD = "riser_build"
    REVERB_WASH = "reverb_wash"
    VINYL_BRAKE = "vinyl_brake"
    BACKSPIN = "backspin"
    # R1: Long Build-up & Release
    PITCH_RISER = "pitch_riser"
    PITCHED_SNARE_ROLL = "pitched_snare_roll"
    IMPACT_DOWNLIFTER = "impact_downlifter"
    # R2: Long Dub Echo & Echo Freeze
    LONG_DUB_ECHO = "long_dub_echo"
    ECHO_FREEZE = "echo_freeze"
    # R4: Modulation, Texture & Turntable
    FLANGER_PHASER = "flanger_phaser"
    BITCRUSH = "bitcrush"
    SCRATCH_TONE_PLAY = "scratch_tone_play"


class SamplerSoundType(str, Enum):
    AIRHORN = "airhorn"
    REGGAE_HORN = "reggae_horn"
    SIREN = "siren"
    DUB_SIREN = "dub_siren"
    POLICE_SIREN = "police_siren"
    LASER_ZAP = "laser_zap"
    REVERSE_CYMBAL_CRASH = "reverse_cymbal_crash"
    VOCAL_DROP = "vocal_drop"
    HYPE_MC = "hype_mc"
    CUSTOM_WAV = "custom_wav"


class SamplerAnchor(str, Enum):
    TRANSITION_START = "transition_start"
    SWAP = "swap"
    TRANSITION_END = "transition_end"


class MasteringProfile(str, Enum):
    PA_CLUB = "pa_club"
    YOUTUBE = "youtube"


class PlanSource(str, Enum):
    AUTO_SCRIPT = "auto_script"
    AGENT_DIRECTOR = "agent_director"
    USER_MANUAL = "user_manual"


class TrackStatus(str, Enum):
    INGESTED = "ingested"
    AUDITED = "audited"
    DECODED = "decoded"
    ENHANCED = "enhanced"
    ANALYZED = "analyzed"
    EXCLUDED = "excluded"
    READY = "ready"


# ---------------------------------------------------------------------------
# Stage 1 Models: Ingest & Forensic Audit
# ---------------------------------------------------------------------------


class TrackMeta(BaseModel):
    track_id: str
    source_url_or_path: str
    source_type: SourceType
    extractor: str
    format_id: str | None = None
    acodec: str | None = None
    abr_kbps: float | None = None
    asr_hz: int | None = None
    original_ext: str
    title: str
    uploader: str | None = None
    duration_sec: float | None = None
    sha256: str
    raw_path: str
    detected_external_download_links: list[str] = Field(default_factory=list)
    ingested_at: datetime = Field(default_factory=utc_now)


class TrackAudit(BaseModel):
    track_id: str
    sha256: str
    source_type: SourceType
    source_tier: SourceTier
    needs_apollo: bool
    force_apollo: bool = False
    codec: str
    container_ext: str
    format_id: str | None = None
    sample_rate_hz: int
    channels: int
    bit_depth: int = 0
    bitrate_kbps: float = 0.0
    duration_sec: float = 0.0
    spectral_cutoff_hz: float
    integrated_lufs: float
    lra_lu: float = 0.0
    true_peak_dbtp: float
    hard_clip_ratio: float = 0.0
    hard_clip_events: int = 0
    hard_clip_samples: int = 0
    warning_clipping: bool = False
    warning_fake_lossless: bool = False
    warning_fake_320: bool = False
    warnings: list[str] = Field(default_factory=list)
    headroom_gain_db: float = 0.0
    decoded_true_peak_dbtp: float | None = None
    decoded_sample_rate_hz: int | None = None
    decoded_subtype: str | None = None
    raw_path: str
    decoded_path: str | None = None
    spectrogram_path: str
    audited_at: datetime = Field(default_factory=utc_now)


# ---------------------------------------------------------------------------
# Stage 2 & 3 Models: Analysis & Track Musical Dossier
# ---------------------------------------------------------------------------


class SegmentInfo(BaseModel):
    label: str
    start_sec: float
    end_sec: float
    start_bar: int
    end_bar: int
    kick_bass_energy: float = 0.0
    vocal_density: float = 0.0


class WordTimestamp(BaseModel):
    word: str
    start_sec: float
    end_sec: float
    bar: int
    beat: int
    confidence: float = 1.0


class BarEnergyInfo(BaseModel):
    bar: int
    start_sec: float
    end_sec: float
    drums_bass_rms_db: float
    vocal_rms_db: float
    is_vocal_active: bool
    segment_label: str


class TrackAnalysis(BaseModel):
    track_id: str
    sha256: str
    raw_bpm: float
    bpm: float
    bpm_normalized_factor: float = 1.0
    beats: list[float] = Field(default_factory=list)
    downbeats: list[float] = Field(default_factory=list)
    segments: list[SegmentInfo] = Field(default_factory=list)
    musical_key: str = ""
    camelot: str = ""
    key_strength: float = 0.0
    energy_avg_db: float = -60.0
    energy_peak_db: float = -60.0
    bars: list[BarEnergyInfo] = Field(default_factory=list)
    vocal_beat_rms_db: list[float] = Field(default_factory=list)
    words: list[WordTimestamp] = Field(default_factory=list)
    apollo_applied: bool = False
    stem_preset: StemPreset = StemPreset.PRO_HYBRID
    stems_dir: str = ""
    analyzed_at: datetime = Field(default_factory=utc_now)


class CueCandidate(BaseModel):
    bar: int
    time_sec: float
    segment_label: str
    vocal_active: bool = False
    trailing_words: list[str] = Field(default_factory=list)
    trailing_word_bar: int | None = None
    trailing_word_beat: int | None = None
    score: float = 0.0
    reason: str = ""


class TrackDossier(BaseModel):
    track_id: str
    title: str
    duration_sec: float
    bpm: float
    raw_bpm: float
    camelot: str
    musical_key: str
    key_strength: float
    source_tier: SourceTier
    energy_avg_db: float
    energy_peak_db: float
    warnings: list[str] = Field(default_factory=list)
    segments: list[SegmentInfo] = Field(default_factory=list)
    clean_entry_cues: list[CueCandidate] = Field(default_factory=list)
    clean_exit_cues: list[CueCandidate] = Field(default_factory=list)
    hook_words: list[WordTimestamp] = Field(default_factory=list)
    vocal_summary: str = ""


# ---------------------------------------------------------------------------
# Stage 3-5 Models: Planner, Mixer, QC, Export
# ---------------------------------------------------------------------------


class FxOverlaySpec(BaseModel):
    fx_type: FxOverlayType
    params: dict[str, Any] = Field(default_factory=dict)


def _validate_wav_path_syntax(wav_path: str | None) -> str | None:
    if wav_path is None:
        return None
    if not isinstance(wav_path, str):
        raise ValueError("wav_path must be a string")
    cleaned = wav_path.strip()
    if not cleaned:
        raise ValueError("wav_path cannot be empty")
    if "\x00" in cleaned:
        raise ValueError("wav_path must not contain null bytes")
    if "\\" in cleaned:
        raise ValueError("wav_path must not contain backslashes")
    parts = Path(cleaned).parts
    if ".." in parts:
        raise ValueError("wav_path must not contain '..' path traversal components")
    if not cleaned.lower().endswith(".wav"):
        raise ValueError(f"wav_path must end with '.wav', got '{cleaned}'")
    return cleaned


class SamplerEventSpec(BaseModel):
    sound: SamplerSoundType
    # Transition-relative placement (used in TransitionSpec.sampler_events or when transition_index is set on MixPlan)
    anchor: SamplerAnchor = SamplerAnchor.SWAP
    beat_offset: float = Field(default=0.0, ge=-64.0, le=64.0)
    # Track/bar/beat placement (used in MixPlan.sampler_events when transition_index is None)
    track_id: str | None = None
    bar: int = Field(default=1, ge=1)
    beat: float = Field(default=1.0, ge=1.0, lt=5.0)
    transition_index: int | None = Field(default=None, ge=0)
    # Audio & DSP parameters
    gain_db: float = Field(default=-6.0, ge=-36.0, le=6.0)
    wav_path: str | None = None
    pitch_semitones: float = Field(default=0.0, ge=-12.0, le=12.0)
    duration_beats: float | None = Field(default=None, gt=0.0, le=32.0)
    snap_subdivision: float | None = Field(default=0.25, gt=0.0, le=4.0)
    params: dict[str, Any] = Field(default_factory=dict)

    @field_validator("wav_path")
    @classmethod
    def _check_wav_path_syntax(cls, v: str | None) -> str | None:
        return _validate_wav_path_syntax(v)

    @model_validator(mode="after")
    def _validate_custom_wav_requirement(self) -> SamplerEventSpec:
        if self.sound == SamplerSoundType.CUSTOM_WAV and not self.wav_path:
            raise ValueError("SamplerEventSpec with sound='custom_wav' requires a non-empty wav_path")
        return self


def _coerce_fx_overlay_list(v: Any) -> Any:
    if v is None:
        return []
    if not isinstance(v, list):
        return v
    coerced: list[Any] = []
    for item in v:
        if isinstance(item, str):
            coerced.append({"fx_type": item, "params": {}})
        elif isinstance(item, FxOverlayType):
            coerced.append({"fx_type": item.value, "params": {}})
        else:
            coerced.append(item)
    return coerced


class TransitionSuggestion(BaseModel):
    id: str
    label: str
    category: str = "creative"
    source: PlanSource = PlanSource.AUTO_SCRIPT
    reason: str = ""
    base_transition: BaseTransitionType
    fx_overlays: list[FxOverlaySpec] = Field(default_factory=list, max_length=2)
    transition_bars: int = Field(default=8, ge=1, le=64)
    cue_out_bar: int | None = Field(default=None, ge=1)
    cue_in_bar: int | None = Field(default=None, ge=1)
    track_b_entry_mode: TrackBEntryMode | None = None
    crossfader_curve: CrossfaderCurve | None = None
    crossfader_speed: CrossfaderSpeed | None = None
    crossfader_beats: float | None = Field(default=None, gt=0.0, le=64.0)

    @field_validator("fx_overlays", mode="before")
    @classmethod
    def _coerce_fx_overlays(cls, v: Any) -> Any:
        return _coerce_fx_overlay_list(v)


class TransitionSpec(BaseModel):
    index: int
    track_a_id: str
    track_b_id: str
    base_transition: BaseTransitionType
    fx_overlays: list[FxOverlaySpec] = Field(default_factory=list, max_length=2)
    sampler_events: list[SamplerEventSpec] = Field(default_factory=list, max_length=8)
    cue_out_bar: int = Field(..., ge=1)
    cue_in_bar: int = Field(..., ge=1)
    transition_bars: int = Field(default=16, ge=1, le=64)
    target_bpm: float = Field(..., gt=0.0)
    bpm_stretch_a_pct: float = 0.0
    bpm_stretch_b_pct: float = 0.0
    camelot_distance: int | None = None
    track_b_entry_mode: TrackBEntryMode = TrackBEntryMode.AT_TRANSITION_START
    crossfader_curve: CrossfaderCurve = CrossfaderCurve.AUTO
    crossfader_speed: CrossfaderSpeed = CrossfaderSpeed.AUTO
    crossfader_beats: float | None = Field(default=None, gt=0.0, le=64.0)
    notes: str = ""
    director_source: PlanSource = PlanSource.AUTO_SCRIPT
    hard_to_mix: bool = False
    hard_to_mix_reason: str = ""
    suggestions: list[TransitionSuggestion] = Field(default_factory=list)

    @field_validator("fx_overlays", mode="before")
    @classmethod
    def _coerce_fx_overlays(cls, v: Any) -> Any:
        return _coerce_fx_overlay_list(v)

    @model_validator(mode="after")
    def _validate_transition_sampler_events(self) -> TransitionSpec:
        for idx, ev in enumerate(self.sampler_events):
            if ev.transition_index is not None and ev.transition_index != self.index:
                raise ValueError(
                    f"Transition {self.index} sampler_events[{idx}] has mismatched "
                    f"transition_index={ev.transition_index}"
                )
        return self


class ExcludedTrackReport(BaseModel):
    track_id: str
    title: str
    source_url: str
    bpm: float | None = None
    bpm_delta_pct: float | None = None
    reason: str


class MixPlan(BaseModel):
    project_name: str
    mode: PlannerMode = PlannerMode.PEAK_PARTY
    plan_source: PlanSource = PlanSource.AUTO_SCRIPT
    track_order: list[str] = Field(default_factory=list)
    transitions: list[TransitionSpec] = Field(default_factory=list)
    sampler_events: list[SamplerEventSpec] = Field(default_factory=list, max_length=64)
    excluded_tracks: list[ExcludedTrackReport] = Field(default_factory=list)
    mastering_profile: MasteringProfile = MasteringProfile.PA_CLUB
    reference_track_path: str | None = None
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)

    @model_validator(mode="after")
    def _validate_plan_sampler_events(self) -> MixPlan:
        for idx, ev in enumerate(self.sampler_events):
            has_tr = ev.transition_index is not None
            has_track = ev.track_id is not None and bool(ev.track_id.strip())
            if not has_tr and not has_track:
                raise ValueError(
                    f"MixPlan.sampler_events[{idx}] must specify either 'transition_index' or 'track_id'"
                )
        return self


class TransitionQCResult(BaseModel):
    index: int
    track_a_id: str
    track_b_id: str
    beat_offset_ms: float
    bass_clash_db: float
    bass_swap_attenuation_db: float | None = None
    vocal_clash_score: float
    energy_dip_db: float
    true_peak_dbtp: float
    passed: bool
    issues: list[str] = Field(default_factory=list)
    preview_wav_path: str | None = None
    preview_meta_path: str | None = None
    plot_path: str | None = None


class PreviewMetadata(BaseModel):
    index: int
    track_a_id: str
    track_b_id: str
    duration_sec: float
    transition_start_sec: float
    transition_end_sec: float
    downbeat_times_sec: list[float] = Field(default_factory=list)
    wav_path: str
    swap_sec: float | None = None
    xf_start_sec: float | None = None
    xf_end_sec: float | None = None
    track_b_entry_mode: TrackBEntryMode | None = None


class ExportManifest(BaseModel):
    project_name: str
    profile: MasteringProfile
    integrated_lufs: float
    true_peak_dbtp: float
    pa_wav_path: str
    archive_flac_path: str
    mp3_320_path: str | None = None
    cue_path: str
    tracklist_path: str
    ab_pre_master_path: str | None = None
    ab_post_master_path: str | None = None
    exported_at: datetime = Field(default_factory=utc_now)


# ---------------------------------------------------------------------------
# Project State (project.json)
# ---------------------------------------------------------------------------


class TrackRecord(BaseModel):
    track_id: str
    status: TrackStatus = TrackStatus.INGESTED
    meta: TrackMeta
    audit: TrackAudit | None = None
    analysis_sha256: str | None = None
    excluded: bool = False
    exclude_reason: str | None = None


class ProjectState(BaseModel):
    schema_version: str = "1.0"
    project_name: str
    created_at: datetime = Field(default_factory=utc_now)
    updated_at: datetime = Field(default_factory=utc_now)
    tracks: dict[str, TrackRecord] = Field(default_factory=dict)
    mix_plan_path: str | None = None
    last_export: ExportManifest | None = None


# ---------------------------------------------------------------------------
# Persistence Helpers
# ---------------------------------------------------------------------------


def load_project(project_json_path: Path) -> ProjectState:
    """Load ProjectState from project.json."""
    text = project_json_path.read_text(encoding="utf-8")
    return ProjectState.model_validate_json(text)


def save_project(project_json_path: Path, state: ProjectState) -> None:
    """Atomically save ProjectState to project.json with updated timestamp."""
    state.updated_at = utc_now()
    atomic_write_json(project_json_path, state)
