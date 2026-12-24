"""Stage 2 Remote GPU Runner (Vast.ai SSH sync) & Local CPU Fallback."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse

import soundfile as sf

from dijay.ai.apollo import (
    APOLLO_PARAM_VERSION,
    detect_local_device,
    evaluate_track_upscale,
    is_apollo_track_cached,
    load_apollo_model,
    resolve_apollo_checkpoint,
    restore_track_apollo,
)
from dijay.ai.stems import STEMS_PARAM_VERSION
from dijay.analysis.lyrics import LYRICS_PARAM_VERSION
from dijay.config import DijaySettings, ProjectPaths, get_settings
from dijay.models import (
    ProjectState,
    SourceTier,
    StemPreset,
    TrackRecord,
    TrackStatus,
    atomic_write_json,
    load_project,
    save_project,
)

_STEM_NAMES = ("drums", "bass", "vocals", "other")

# SSH options that consume a following argument token
_SSH_OPTS_WITH_ARG = {
    "-b", "-B", "-c", "-D", "-E", "-e", "-F", "-I", "-i",
    "-J", "-L", "-l", "-m", "-O", "-o", "-p", "-Q", "-R",
    "-S", "-W", "-w",
}


@dataclass(frozen=True)
class ParsedSshCommand:
    """Parsed connection details from a provider-supplied SSH command."""

    host: str
    port: int = 22
    user: str = "root"
    key_path: Path | None = None


def parse_ssh_command(ssh_command: str) -> ParsedSshCommand:
    """Parse a standard SSH command string (e.g. ``ssh -p 22222 root@gpu.example.com``).

    Supports flags like ``-p <port>``, ``-i <key>``, ``-l <user>``, attached forms
    (``-p22222``), ``ssh://user@host:port``, ``user@host:port``, and ignores extra
    provider flags such as ``-L 8080:localhost:8080`` or ``-o ...``.
    """
    raw = (ssh_command or "").strip()
    if not raw:
        raise ValueError("SSH command is empty.")

    try:
        tokens = shlex.split(raw)
    except ValueError as exc:
        raise ValueError(f"Invalid SSH command (quote syntax error): {exc}") from exc

    if not tokens:
        raise ValueError("SSH command is empty.")

    idx = 0
    first_base = Path(tokens[0]).name.lower()
    if first_base in {"ssh", "ssh.exe"}:
        idx = 1

    port: int | None = None
    user: str | None = None
    key_path: Path | None = None
    target: str | None = None

    while idx < len(tokens):
        tok = tokens[idx]
        if tok == "--":
            if idx + 1 < len(tokens) and target is None:
                target = tokens[idx + 1]
            break

        if tok.startswith("-") and len(tok) > 1:
            opt = tok[:2]
            attached = tok[2:]
            if opt in _SSH_OPTS_WITH_ARG:
                if attached:
                    val = attached
                else:
                    if idx + 1 >= len(tokens):
                        raise ValueError(f"Missing value for option {opt} in SSH command.")
                    idx += 1
                    val = tokens[idx]

                if opt == "-p":
                    try:
                        port = int(val)
                    except ValueError as exc:
                        raise ValueError(f"Invalid SSH port: {val!r}") from exc
                    if not (1 <= port <= 65535):
                        raise ValueError(f"SSH port out of range 1..65535: {port}")
                elif opt == "-l":
                    user = val.strip() or None
                elif opt == "-i":
                    if val.strip():
                        key_path = Path(val.strip()).expanduser()
                idx += 1
                continue

            # Boolean flags (including bundled flags like -tA or -vv)
            idx += 1
            continue

        if target is None:
            target = tok
            break
        idx += 1

    if not target:
        raise ValueError("Host address not found in SSH command (e.g. ssh -p 22222 root@1.2.3.4).")

    host = target
    if host.startswith("ssh://"):
        parsed_url = urlparse(host)
        if parsed_url.username and not user:
            user = parsed_url.username
        if parsed_url.port and port is None:
            port = parsed_url.port
        host = parsed_url.hostname or ""
    else:
        if "@" in host:
            u_part, host = host.rsplit("@", 1)
            if u_part and not user:
                user = u_part
        # Handle host:port (skip raw IPv6 literals unless bracketed)
        m_bracket = re.fullmatch(r"\[([^\]]+)\](?::(\d+))?", host)
        if m_bracket:
            host = m_bracket.group(1)
            if m_bracket.group(2) and port is None:
                port = int(m_bracket.group(2))
        elif host.count(":") == 1:
            h_part, p_part = host.rsplit(":", 1)
            if p_part.isdigit():
                host = h_part
                if port is None:
                    port = int(p_part)

    host = host.strip()
    if not host:
        raise ValueError("Could not determine hostname/IP from SSH command.")

    final_port = port if port is not None else 22
    if not (1 <= final_port <= 65535):
        raise ValueError(f"SSH port out of range 1..65535: {final_port}")

    return ParsedSshCommand(
        host=host,
        port=final_port,
        user=(user or "root").strip() or "root",
        key_path=key_path,
    )


@dataclass(frozen=True)
class VastAvailability:
    """Result of checking whether Vast.ai SSH server/key is configured and reachable."""

    available: bool
    host: str | None
    port: int
    user: str
    key_path: str | None
    key_exists: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "host": self.host,
            "port": self.port,
            "user": self.user,
            "key_path": self.key_path,
            "key_exists": self.key_exists,
            "reason": self.reason,
        }


@dataclass
class UpscaleSummary:
    """Structured summary returned by ``run_upscale_pipeline``."""

    project_name: str
    mode_used: str
    device_used: str
    device_label: str
    vast_status: VastAvailability | None = None
    upscaled_tracks: list[str] = field(default_factory=list)
    cached_tracks: list[str] = field(default_factory=list)
    skipped_lossless_tracks: list[str] = field(default_factory=list)
    skipped_high_quality_tracks: list[str] = field(default_factory=list)
    messages: list[str] = field(default_factory=list)
    cancelled: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_name": self.project_name,
            "mode_used": self.mode_used,
            "device_used": self.device_used,
            "device_label": self.device_label,
            "vast_status": self.vast_status.to_dict() if self.vast_status else None,
            "upscaled_tracks": list(self.upscaled_tracks),
            "cached_tracks": list(self.cached_tracks),
            "skipped_lossless_tracks": list(self.skipped_lossless_tracks),
            "skipped_high_quality_tracks": list(self.skipped_high_quality_tracks),
            "messages": list(self.messages),
            "cancelled": self.cancelled,
        }


def check_vast_availability(
    vast_host: str | None = None,
    vast_port: int | None = None,
    vast_user: str | None = None,
    vast_key: Path | None = None,
    settings: DijaySettings | None = None,
    probe_ssh: bool = True,
    timeout_sec: int = 6,
) -> VastAvailability:
    """Check whether Vast.ai SSH host/key is configured and reachable."""
    cfg = settings or get_settings()
    host = (vast_host or cfg.vast_host or "").strip() or None
    port = vast_port if vast_port is not None else cfg.vast_port
    user = (vast_user or cfg.vast_user or "root").strip() or "root"
    raw_key = vast_key if vast_key is not None else cfg.vast_key
    key_path = Path(raw_key).expanduser() if raw_key is not None else None
    key_str = str(key_path) if key_path is not None else None
    key_exists = True if key_path is None else key_path.is_file()

    if not host:
        return VastAvailability(
            available=False,
            host=None,
            port=port,
            user=user,
            key_path=key_str,
            key_exists=key_exists,
            reason="Vast.ai SSH host is not configured (DIJAY_VAST_HOST / --vast-host).",
        )

    if key_path is not None and not key_exists:
        return VastAvailability(
            available=False,
            host=host,
            port=port,
            user=user,
            key_path=key_str,
            key_exists=False,
            reason=f"Vast.ai SSH key not found at '{key_path}'.",
        )

    if not probe_ssh:
        return VastAvailability(
            available=True,
            host=host,
            port=port,
            user=user,
            key_path=key_str,
            key_exists=key_exists,
            reason=f"Vast.ai server {user}@{host}:{port} is configured.",
        )

    ssh_bin = shutil.which("ssh")
    if not ssh_bin:
        return VastAvailability(
            available=False,
            host=host,
            port=port,
            user=user,
            key_path=key_str,
            key_exists=key_exists,
            reason="Local `ssh` command not found.",
        )

    cmd = [
        ssh_bin,
        "-p",
        str(port),
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={max(2, int(timeout_sec))}",
        "-o",
        "StrictHostKeyChecking=accept-new",
    ]
    if key_path is not None:
        cmd.extend(["-i", str(key_path)])
    cmd.extend([f"{user}@{host}", "true"])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=max(3, int(timeout_sec) + 3),
            check=False,
        )
    except subprocess.TimeoutExpired:
        return VastAvailability(
            available=False,
            host=host,
            port=port,
            user=user,
            key_path=key_str,
            key_exists=key_exists,
            reason=f"SSH connection to Vast.ai server {user}@{host}:{port} timed out.",
        )
    except OSError as exc:
        return VastAvailability(
            available=False,
            host=host,
            port=port,
            user=user,
            key_path=key_str,
            key_exists=key_exists,
            reason=f"Error running SSH to Vast.ai: {exc}",
        )

    if proc.returncode != 0:
        err_line = (proc.stderr or proc.stdout or "").strip().splitlines()
        detail = err_line[-1] if err_line else f"exit code {proc.returncode}"
        return VastAvailability(
            available=False,
            host=host,
            port=port,
            user=user,
            key_path=key_str,
            key_exists=key_exists,
            reason=f"Unable to connect to Vast.ai server {user}@{host}:{port} ({detail}).",
        )

    return VastAvailability(
        available=True,
        host=host,
        port=port,
        user=user,
        key_path=key_str,
        key_exists=key_exists,
        reason=f"Vast.ai server {user}@{host}:{port} is ready.",
    )


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _is_track_m2_cached(
    paths: ProjectPaths,
    rec: TrackRecord,
    preset: StemPreset,
    force_apollo: bool,
    settings: DijaySettings,
) -> bool:
    if rec.audit is None:
        return False
    sha = rec.meta.sha256
    needs_apollo = bool(force_apollo or rec.audit.needs_apollo or rec.audit.force_apollo)

    expected_frames: int | None = None
    if rec.audit.decoded_path:
        dec_p = Path(rec.audit.decoded_path)
        if not dec_p.is_absolute():
            dec_p = paths.root / dec_p
        if dec_p.is_file():
            try:
                expected_frames = sf.info(str(dec_p)).frames
            except Exception:
                return False

    if needs_apollo:
        apollo_wav = paths.apollo_wav_for(sha)
        apollo_meta_path = paths.cache_for(sha) / "apollo_meta.json"
        if not apollo_wav.is_file() or not apollo_meta_path.is_file():
            return False
        try:
            apollo_meta = json.loads(apollo_meta_path.read_text(encoding="utf-8"))
            apollo_info = sf.info(str(apollo_wav))
        except Exception:
            return False
        if not isinstance(apollo_meta, dict):
            return False
        if (
            apollo_meta.get("sha256") != sha
            or apollo_meta.get("apollo_checkpoint") != settings.apollo_checkpoint
            or apollo_meta.get("param_version") != APOLLO_PARAM_VERSION
            or float(apollo_meta.get("chunk_sec", -1.0)) != float(settings.apollo_chunk_sec)
            or float(apollo_meta.get("overlap_sec", -1.0)) != float(settings.apollo_overlap_sec)
        ):
            return False
        if (
            apollo_info.samplerate != settings.sample_rate
            or apollo_info.channels != settings.channels
            or apollo_info.subtype != "FLOAT"
            or (expected_frames is not None and apollo_info.frames != expected_frames)
        ):
            return False

    stems_dir = paths.stems_dir_for(sha)
    stems_meta_path = stems_dir / "stems_meta.json"
    if not stems_meta_path.is_file():
        return False
    try:
        stems_meta = json.loads(stems_meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(stems_meta, dict):
        return False

    if (
        stems_meta.get("sha256") != sha
        or stems_meta.get("preset") != preset.value
        or bool(stems_meta.get("apollo_applied")) != needs_apollo
        or stems_meta.get("demucs_model") != settings.demucs_model
        or stems_meta.get("param_version") != STEMS_PARAM_VERSION
    ):
        return False
    if preset == StemPreset.PRO_HYBRID and stems_meta.get("roformer_model") != settings.roformer_model:
        return False

    for name in _STEM_NAMES:
        wav_path = paths.stem_wav_for(sha, name)
        if not wav_path.is_file():
            return False
        try:
            info = sf.info(str(wav_path))
            if (
                info.samplerate != settings.sample_rate
                or info.channels != settings.channels
                or info.subtype != "FLOAT"
                or (expected_frames is not None and info.frames != expected_frames)
            ):
                return False
        except Exception:
            return False

    for kind in ("structure", "lyrics"):
        analysis_path = paths.analysis_json_for(sha, kind)
        if not analysis_path.is_file():
            return False
        try:
            parsed = json.loads(analysis_path.read_text(encoding="utf-8"))
            if not isinstance(parsed, dict):
                return False
        except Exception:
            return False

    lyrics_meta_path = paths.analysis_json_for(sha, "lyrics_meta")
    if not lyrics_meta_path.is_file():
        return False
    try:
        lyrics_meta = json.loads(lyrics_meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if not isinstance(lyrics_meta, dict):
        return False
    if lyrics_meta.get("param_version") != LYRICS_PARAM_VERSION:
        return False
    if "sha256" in lyrics_meta and lyrics_meta.get("sha256") != sha:
        return False
    if "preset" in lyrics_meta and lyrics_meta.get("preset") != preset.value:
        return False
    if "apollo_applied" in lyrics_meta and bool(lyrics_meta.get("apollo_applied")) != needs_apollo:
        return False
    if "whisper_model" in lyrics_meta and lyrics_meta.get("whisper_model") != settings.whisper_model:
        return False
    return True


def _ssh_base_args(port: int, key: Path | None) -> list[str]:
    args = [
        "-p",
        str(port),
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "StrictHostKeyChecking=accept-new",
    ]
    if key is not None:
        args.extend(["-i", str(key)])
    return args


def _scp_base_args(port: int, key: Path | None) -> list[str]:
    args = [
        "-P",
        str(port),
        "-o",
        "BatchMode=yes",
        "-o",
        "ConnectTimeout=15",
        "-o",
        "StrictHostKeyChecking=accept-new",
    ]
    if key is not None:
        args.extend(["-i", str(key)])
    return args


def _run_ssh(
    host: str,
    port: int,
    user: str,
    key: Path | None,
    remote_cmd: str,
    capture: bool = False,
) -> subprocess.CompletedProcess[str]:
    cmd = ["ssh", *_ssh_base_args(port, key), f"{user}@{host}", remote_cmd]
    return subprocess.run(cmd, check=True, text=True, capture_output=capture)


def _sync_items_up(
    local_root: Path,
    rel_paths: list[str],
    remote_dir: str,
    host: str,
    port: int,
    user: str,
    key: Path | None,
    excludes: tuple[str, ...] = ("__pycache__", "*.pyc", ".venv", "projects"),
) -> None:
    if not rel_paths:
        return

    rsync_bin = shutil.which("rsync")
    if rsync_bin:
        ssh_cmd = " ".join(["ssh", *[shlex.quote(a) for a in _ssh_base_args(port, key)]])
        _run_ssh(host, port, user, key, f"mkdir -p {shlex.quote(remote_dir)}")
        cmd = [rsync_bin, "-avz", "--relative", "-e", ssh_cmd]
        for ex in excludes:
            cmd.extend(["--exclude", ex])
        cmd.extend(rel_paths)
        cmd.append(f"{user}@{host}:{remote_dir}/")
        subprocess.run(cmd, cwd=str(local_root), check=True)
        return

    # Fallback: tar-over-ssh (zero rsync dependency)
    tar_cmd = ["tar", "-C", str(local_root)]
    for ex in excludes:
        tar_cmd.extend(["--exclude", ex])
    tar_cmd.extend(["-cf", "-", *rel_paths])

    ssh_cmd = [
        "ssh",
        *_ssh_base_args(port, key),
        f"{user}@{host}",
        f"mkdir -p {shlex.quote(remote_dir)} && tar -xf - -C {shlex.quote(remote_dir)}",
    ]

    p_tar = subprocess.Popen(tar_cmd, stdout=subprocess.PIPE)
    assert p_tar.stdout is not None
    p_ssh = subprocess.Popen(ssh_cmd, stdin=p_tar.stdout)
    p_tar.stdout.close()
    rc_ssh = p_ssh.wait()
    rc_tar = p_tar.wait()
    if rc_ssh != 0:
        raise subprocess.CalledProcessError(rc_ssh, ssh_cmd)
    if rc_tar != 0:
        raise subprocess.CalledProcessError(rc_tar, tar_cmd)


def _upload_file(
    local_file: Path,
    remote_file: str,
    host: str,
    port: int,
    user: str,
    key: Path | None,
) -> None:
    remote_parent = str(Path(remote_file).parent)
    _run_ssh(host, port, user, key, f"mkdir -p {shlex.quote(remote_parent)}")
    rsync_bin = shutil.which("rsync")
    if rsync_bin:
        ssh_cmd = " ".join(["ssh", *[shlex.quote(a) for a in _ssh_base_args(port, key)]])
        subprocess.run(
            [rsync_bin, "-avz", "-e", ssh_cmd, str(local_file), f"{user}@{host}:{remote_file}"],
            check=True,
        )
        return
    subprocess.run(
        ["scp", *_scp_base_args(port, key), str(local_file), f"{user}@{host}:{remote_file}"],
        check=True,
    )


def _sync_cache_down(
    remote_cache_dir: str,
    local_cache_dir: Path,
    sha_list: list[str],
    host: str,
    port: int,
    user: str,
    key: Path | None,
) -> None:
    if not sha_list:
        return
    local_cache_dir.mkdir(parents=True, exist_ok=True)
    rsync_bin = shutil.which("rsync")
    if rsync_bin:
        ssh_cmd = " ".join(["ssh", *[shlex.quote(a) for a in _ssh_base_args(port, key)]])
        for sha in sha_list:
            dst = local_cache_dir / sha
            dst.mkdir(parents=True, exist_ok=True)
            cmd = [
                rsync_bin,
                "-avz",
                "--exclude",
                "audit.json",
                "--exclude",
                "spectrogram.png",
                "-e",
                ssh_cmd,
                f"{user}@{host}:{remote_cache_dir}/{sha}/",
                str(dst) + "/",
            ]
            subprocess.run(cmd, check=True)
        return

    # Fallback: tar-over-ssh streaming back locally, excluding audit.json and spectrogram.png
    sha_args = " ".join(shlex.quote(s) for s in sha_list)
    remote_cmd = (
        f"tar -C {shlex.quote(remote_cache_dir)} "
        f"--exclude='*/audit.json' --exclude='*/spectrogram.png' "
        f"-cf - {sha_args}"
    )
    ssh_cmd = ["ssh", *_ssh_base_args(port, key), f"{user}@{host}", remote_cmd]
    tar_extract_cmd = ["tar", "-xf", "-", "-C", str(local_cache_dir)]

    p_ssh = subprocess.Popen(ssh_cmd, stdout=subprocess.PIPE)
    assert p_ssh.stdout is not None
    p_tar = subprocess.Popen(tar_extract_cmd, stdin=p_ssh.stdout)
    p_ssh.stdout.close()
    rc_tar = p_tar.wait()
    rc_ssh = p_ssh.wait()
    if rc_ssh != 0:
        raise subprocess.CalledProcessError(rc_ssh, ssh_cmd)
    if rc_tar != 0:
        raise subprocess.CalledProcessError(rc_tar, tar_extract_cmd)


def _build_manifest(
    project: str,
    tracks: list[TrackRecord],
    preset: StemPreset,
    force_apollo: bool,
    settings: DijaySettings,
) -> dict[str, Any]:
    entries: list[dict[str, Any]] = []
    for rec in tracks:
        assert rec.audit is not None
        dec_path = rec.audit.decoded_path or f"decoded/{rec.track_id}.wav"
        entries.append(
            {
                "track_id": rec.track_id,
                "sha256": rec.meta.sha256,
                "decoded_path": dec_path,
                "source_tier": rec.audit.source_tier.value,
                "needs_apollo": bool(rec.audit.needs_apollo or rec.audit.force_apollo),
            }
        )
    return {
        "schema_version": "1.0",
        "project_name": project,
        "preset": preset.value,
        "force_apollo": bool(force_apollo),
        "apollo_checkpoint": settings.apollo_checkpoint,
        "apollo_chunk_sec": settings.apollo_chunk_sec,
        "apollo_overlap_sec": settings.apollo_overlap_sec,
        "roformer_model": settings.roformer_model,
        "demucs_model": settings.demucs_model,
        "whisper_model": settings.whisper_model,
        "whisper_language": settings.whisper_language,
        "bpm_min": settings.bpm_min,
        "bpm_max": settings.bpm_max,
        "tracks": entries,
    }


def run_upscale_pipeline(
    project: str,
    track_ids: list[str] | None = None,
    mode: str = "auto",
    force_apollo: bool = False,
    force: bool = False,
    fallback_to_local: bool = True,
    local_device: str = "auto",
    vast_host: str | None = None,
    vast_port: int | None = None,
    vast_user: str | None = None,
    vast_key: Path | None = None,
    projects_dir: Path | None = None,
    settings: DijaySettings | None = None,
    probe_vast: bool = True,
    confirm_local_fallback_fn: Callable[[VastAvailability, str], bool] | None = None,
    log_fn: Callable[[str], None] | None = None,
    apollo_track_fn: Callable[..., tuple[Path, bool]] | None = None,
) -> UpscaleSummary:
    """Run Apollo Universal AI upscale on decoded tracks.

    - Automatically inspects each track's forensic audit: if already ``lossless_verified``
      (or ``high_320_verified`` without ``force_apollo``), notifies and skips it.
    - When ``mode`` is ``auto`` or ``vast_ssh``, checks Vast.ai server/key availability first.
      If Vast.ai is unavailable, asks via ``confirm_local_fallback_fn`` (if provided) or falls
      back to Local GPU/CPU automatically when ``fallback_to_local=True``.
    - Local execution automatically uses Local GPU (CUDA/MPS) when available, else Local CPU.
    """
    cfg = settings or get_settings()
    if projects_dir is not None:
        cfg.projects_dir = projects_dir
    paths = cfg.get_project_paths(project)
    if not paths.project_json.is_file():
        raise FileNotFoundError(f"Project not found at {paths.project_json}")

    if mode not in {"auto", "vast_ssh", "local", "local_cpu"}:
        raise ValueError(
            f"Unsupported upscale mode: {mode!r} (expected 'auto', 'vast_ssh', 'local', or 'local_cpu')"
        )

    state = load_project(paths.project_json)
    messages: list[str] = []

    def _emit(msg: str) -> None:
        messages.append(msg)
        if log_fn is not None:
            log_fn(msg)
        else:
            print(msg, flush=True)

    target_set = set(track_ids) if track_ids is not None else None
    eligible: list[TrackRecord] = [
        rec
        for rec in state.tracks.values()
        if not rec.excluded
        and rec.audit is not None
        and rec.audit.decoded_path is not None
        and (target_set is None or rec.track_id in target_set)
    ]
    if target_set is not None:
        missing_ids = [tid for tid in track_ids or [] if tid not in state.tracks]
        if missing_ids:
            raise KeyError(f"Track(s) not found in project '{project}': {', '.join(missing_ids)}")
    if not eligible:
        raise RuntimeError(
            f"No decoded tracks available in project '{project}'. Run `dijay add/audit` first."
        )

    skipped_lossless: list[str] = []
    skipped_high: list[str] = []
    cached: list[str] = []
    to_upscale: list[TrackRecord] = []

    for rec in eligible:
        assert rec.audit is not None
        decision = evaluate_track_upscale(
            rec.audit, title=rec.meta.title, force_apollo=force_apollo
        )
        if not decision.should_upscale:
            _emit(decision.message)
            if decision.reason_code == "already_lossless":
                skipped_lossless.append(rec.track_id)
            else:
                skipped_high.append(rec.track_id)
            continue

        if not force and is_apollo_track_cached(paths, rec.audit, settings=cfg):
            _emit(
                f"[cache-hit] {rec.track_id} ({rec.meta.title}): Apollo cache already exists — skipping."
            )
            cached.append(rec.track_id)
            continue

        _emit(decision.message)
        to_upscale.append(rec)

    if not to_upscale:
        _emit(
            f"[upscale] No tracks need AI upscale "
            f"(lossless skipped: {len(skipped_lossless)}, high quality skipped: {len(skipped_high)}, "
            f"cached: {len(cached)})."
        )
        return UpscaleSummary(
            project_name=state.project_name,
            mode_used="none",
            device_used="none",
            device_label="Skipped",
            skipped_lossless_tracks=skipped_lossless,
            skipped_high_quality_tracks=skipped_high,
            cached_tracks=cached,
            messages=messages,
        )

    # Resolve target execution mode & device
    if mode == "local_cpu":
        resolved_local_dev = "cpu"
        resolved_local_label = "Local CPU"
    elif local_device == "auto":
        resolved_local_dev, resolved_local_label = detect_local_device()
    else:
        resolved_local_dev = local_device
        resolved_local_label = f"Local ({local_device})"

    vast_status: VastAvailability | None = None
    effective_mode = mode
    if mode in {"auto", "vast_ssh"}:
        vast_status = check_vast_availability(
            vast_host=vast_host,
            vast_port=vast_port,
            vast_user=vast_user,
            vast_key=vast_key,
            settings=cfg,
            probe_ssh=probe_vast,
        )
        if vast_status.available:
            effective_mode = "vast_ssh"
            _emit(f"[upscale] {vast_status.reason} Running AI upscale on Vast.ai GPU.")
        else:
            _emit(f"[upscale] Vast.ai unavailable: {vast_status.reason}")
            if confirm_local_fallback_fn is not None:
                approved = confirm_local_fallback_fn(vast_status, resolved_local_label)
                if not approved:
                    _emit("[upscale] User cancelled local fallback.")
                    return UpscaleSummary(
                        project_name=state.project_name,
                        mode_used="cancelled",
                        device_used="none",
                        device_label=resolved_local_label,
                        vast_status=vast_status,
                        skipped_lossless_tracks=skipped_lossless,
                        skipped_high_quality_tracks=skipped_high,
                        cached_tracks=cached,
                        messages=messages,
                        cancelled=True,
                    )
                effective_mode = "local"
            elif fallback_to_local:
                _emit(
                    f"[upscale] Automatically falling back to AI upscale on {resolved_local_label}..."
                )
                effective_mode = "local"
            else:
                raise RuntimeError(
                    f"Vast.ai unavailable ({vast_status.reason}) and local fallback is disabled."
                )

    upscaled: list[str] = []
    if effective_mode in {"local", "local_cpu"}:
        _emit(
            f"[upscale] Starting Apollo AI upscale for {len(to_upscale)} track(s) on {resolved_local_label}..."
        )
        shared_bundle: tuple[Any, Any] | None = None
        if apollo_track_fn is None:
            ckpt = resolve_apollo_checkpoint(cfg)
            _emit(f"[upscale] Loading Apollo model ({ckpt.name}) on {resolved_local_label}...")
            shared_bundle = load_apollo_model(ckpt, device=resolved_local_dev)

        runner = apollo_track_fn or restore_track_apollo
        for idx, rec in enumerate(to_upscale, start=1):
            assert rec.audit is not None
            _emit(
                f"[upscale] ({idx}/{len(to_upscale)}) Processing {rec.track_id} ({rec.meta.title})..."
            )

            def _chunk_cb(done_chunks: int, total_chunks: int, _tid: str = rec.track_id) -> None:
                if total_chunks > 1:
                    _emit(f"[upscale]   {_tid}: chunk {done_chunks}/{total_chunks}")

            if apollo_track_fn is not None:
                _out_path, ran = runner(
                    paths=paths,
                    audit=rec.audit,
                    settings=cfg,
                    force_apollo=force_apollo,
                    force=force,
                    device=resolved_local_dev,
                )
            else:
                _out_path, ran = runner(
                    paths=paths,
                    audit=rec.audit,
                    settings=cfg,
                    force_apollo=force_apollo,
                    force=force,
                    device=resolved_local_dev,
                    model_bundle=shared_bundle,
                    progress_cb=_chunk_cb,
                )
            if ran:
                upscaled.append(rec.track_id)
                _emit(
                    f"[upscale] Completed {rec.track_id} -> {paths.apollo_wav_for(rec.meta.sha256)}"
                )

        return UpscaleSummary(
            project_name=state.project_name,
            mode_used="local_gpu" if resolved_local_dev in {"cuda", "mps"} else "local_cpu",
            device_used=resolved_local_dev,
            device_label=resolved_local_label,
            vast_status=vast_status,
            upscaled_tracks=upscaled,
            cached_tracks=cached,
            skipped_lossless_tracks=skipped_lossless,
            skipped_high_quality_tracks=skipped_high,
            messages=messages,
        )

    # Vast.ai remote Apollo-only upscale
    assert vast_status is not None and vast_status.host is not None
    host = vast_status.host
    port = vast_status.port
    user = vast_status.user
    key = Path(vast_status.key_path) if vast_status.key_path else None
    workdir = cfg.vast_workdir

    manifest = _build_manifest(
        project=project,
        tracks=to_upscale,
        preset=StemPreset(cfg.stem_preset),
        force_apollo=force_apollo,
        settings=cfg,
    )
    manifest["upscale_only"] = True
    manifest_path = paths.root / "upscale_manifest.json"
    atomic_write_json(manifest_path, manifest)

    remote_proj_dir = f"{workdir.rstrip('/')}/projects/{project}"
    remote_cache_dir = f"{remote_proj_dir}/cache"

    repo_root = _repo_root()
    code_rel = ["worker", "src/dijay", "pyproject.toml"]
    if (repo_root / "AGENTS.md").is_file():
        code_rel.append("AGENTS.md")
    _emit(f"[upscale] Syncing code to {user}@{host}:{workdir}...")
    _sync_items_up(repo_root, code_rel, workdir, host=host, port=port, user=user, key=key)

    decoded_rels: list[str] = []
    for rec in to_upscale:
        assert rec.audit is not None and rec.audit.decoded_path is not None
        dec_p = Path(rec.audit.decoded_path)
        if dec_p.is_absolute():
            dec_p = dec_p.relative_to(paths.root)
        decoded_rels.append(dec_p.as_posix())

    _emit(f"[upscale] Uploading {len(decoded_rels)} decoded WAV(s) + upscale_manifest.json...")
    _sync_items_up(paths.root, decoded_rels, remote_proj_dir, host=host, port=port, user=user, key=key)
    _upload_file(
        manifest_path,
        f"{remote_proj_dir}/upscale_manifest.json",
        host=host,
        port=port,
        user=user,
        key=key,
    )

    force_flag = " --force-apollo" if force_apollo else ""
    recompute_flag = " --force" if force else ""
    env_prefix = " ".join(
        [
            f"PYTHONPATH={shlex.quote(workdir)}:{shlex.quote(workdir + '/src')}",
            'HF_HOME="${HF_HOME:-/workspace/.hf_home}"',
            'DIJAY_MODELS_DIR="${DIJAY_MODELS_DIR:-/workspace/models}"',
        ]
    )
    remote_exec = (
        f"cd {shlex.quote(workdir)} && "
        f"{env_prefix} "
        f"/venv/dijay/bin/python -m dijay.ai.worker_cli process-batch "
        f"--manifest {shlex.quote(remote_proj_dir + '/upscale_manifest.json')} "
        f"--output-dir {shlex.quote(remote_cache_dir)} "
        f"--upscale-only{force_flag}{recompute_flag}"
    )
    _emit(f"[upscale] Running Apollo GPU on Vast.ai {host}:{port}...")
    _run_ssh(host, port, user, key, remote_exec, capture=False)

    sha_list = [rec.meta.sha256 for rec in to_upscale]
    _emit(f"[upscale] Syncing {len(sha_list)} Apollo cache(s) back to {paths.cache_dir}...")
    _sync_cache_down(
        remote_cache_dir=remote_cache_dir,
        local_cache_dir=paths.cache_dir,
        sha_list=sha_list,
        host=host,
        port=port,
        user=user,
        key=key,
    )

    missing: list[str] = []
    for rec in to_upscale:
        assert rec.audit is not None
        if is_apollo_track_cached(paths, rec.audit, settings=cfg):
            upscaled.append(rec.track_id)
        else:
            missing.append(rec.track_id)
    if missing:
        raise RuntimeError(
            f"Upscale incomplete; missing apollo.wav for track(s): {', '.join(missing)}"
        )

    return UpscaleSummary(
        project_name=state.project_name,
        mode_used="vast_ssh",
        device_used="cuda",
        device_label=f"Vast.ai GPU ({host}:{port})",
        vast_status=vast_status,
        upscaled_tracks=upscaled,
        cached_tracks=cached,
        skipped_lossless_tracks=skipped_lossless,
        skipped_high_quality_tracks=skipped_high,
        messages=messages,
    )


def run_enhance_pipeline(
    project: str,
    mode: str | None = None,
    preset: str | None = None,
    force_apollo: bool = False,
    vast_host: str | None = None,
    vast_port: int | None = None,
    vast_user: str | None = None,
    vast_key: Path | None = None,
    projects_dir: Path | None = None,
    settings: DijaySettings | None = None,
    local_batch_fn: Callable[..., dict[str, Any]] | None = None,
    fallback_to_local: bool = False,
    probe_vast: bool = False,
    confirm_local_fallback_fn: Callable[[VastAvailability, str], bool] | None = None,
) -> ProjectState:
    """Run Stage 2 GPU/CPU enhancement (Apollo, 4-Stems, Structure, Lyrics) and sync cache."""
    cfg = settings or get_settings()
    if projects_dir is not None:
        cfg.projects_dir = projects_dir
    paths = cfg.get_project_paths(project)
    if not paths.project_json.is_file():
        raise FileNotFoundError(f"Project not found at {paths.project_json}")

    state = load_project(paths.project_json)
    effective_mode = mode or cfg.gpu_mode
    effective_preset = StemPreset(preset or cfg.stem_preset)

    eligible: list[TrackRecord] = [
        rec
        for rec in state.tracks.values()
        if not rec.excluded and rec.audit is not None and rec.audit.decoded_path is not None
    ]
    if not eligible:
        raise RuntimeError(
            f"No decoded tracks available in project '{project}'. Run `dijay add/audit` first."
        )

    # Notify upfront for tracks that are already lossless and will skip Apollo
    for rec in eligible:
        assert rec.audit is not None
        decision = evaluate_track_upscale(
            rec.audit, title=rec.meta.title, force_apollo=force_apollo
        )
        if not decision.should_upscale and decision.reason_code == "already_lossless":
            print(decision.message, flush=True)

    uncached: list[TrackRecord] = [
        rec
        for rec in eligible
        if not _is_track_m2_cached(
            paths=paths,
            rec=rec,
            preset=effective_preset,
            force_apollo=force_apollo,
            settings=cfg,
        )
    ]

    if not uncached:
        print(f"[enhance] All {len(eligible)} track(s) already cached for preset '{effective_preset.value}'.")
        for rec in eligible:
            rec.status = TrackStatus.ENHANCED
            rec.analysis_sha256 = rec.meta.sha256
        save_project(paths.project_json, state)
        return state

    manifest = _build_manifest(
        project=project,
        tracks=uncached,
        preset=effective_preset,
        force_apollo=force_apollo,
        settings=cfg,
    )
    manifest_path = paths.root / "manifest.json"
    atomic_write_json(manifest_path, manifest)

    # Optional Vast.ai availability check + local GPU/CPU fallback
    local_exec_device = "cpu"
    if effective_mode == "local":
        local_exec_device, local_label = detect_local_device()
        print(f"[enhance] Running Stage 2 locally on {local_label}...", flush=True)
    elif effective_mode == "vast_ssh" and (fallback_to_local or confirm_local_fallback_fn is not None or probe_vast):
        vast_status = check_vast_availability(
            vast_host=vast_host,
            vast_port=vast_port,
            vast_user=vast_user,
            vast_key=vast_key,
            settings=cfg,
            probe_ssh=probe_vast or fallback_to_local or (confirm_local_fallback_fn is not None),
        )
        if not vast_status.available:
            local_exec_device, local_label = detect_local_device()
            print(f"[enhance] Vast.ai unavailable: {vast_status.reason}", flush=True)
            if confirm_local_fallback_fn is not None:
                if not confirm_local_fallback_fn(vast_status, local_label):
                    raise RuntimeError(
                        f"Enhance cancelled because Vast.ai is unavailable ({vast_status.reason})."
                    )
                effective_mode = "local"
            elif fallback_to_local:
                print(f"[enhance] Automatically falling back to {local_label}...", flush=True)
                effective_mode = "local"

    if effective_mode in {"local_cpu", "local"}:
        run_device = "cpu" if effective_mode == "local_cpu" else local_exec_device
        if local_batch_fn is not None:
            local_batch_fn(
                manifest_path=manifest_path,
                output_dir=paths.cache_dir,
                preset=effective_preset.value,
                force_apollo=force_apollo,
                device=run_device,
            )
        else:
            repo_root = _repo_root()
            if str(repo_root) not in sys.path:
                sys.path.insert(0, str(repo_root))
            from worker.gpu_batch import run_batch  # lazy import

            run_batch(
                manifest_path=manifest_path,
                output_dir=paths.cache_dir,
                preset=effective_preset.value,
                force_apollo=force_apollo,
                device=run_device,
            )
    elif effective_mode == "vast_ssh":
        host = vast_host or cfg.vast_host
        port = vast_port if vast_port is not None else cfg.vast_port
        user = vast_user or cfg.vast_user
        key = vast_key or cfg.vast_key
        workdir = cfg.vast_workdir

        if not host:
            raise ValueError(
                "Vast.ai SSH host is required for mode='vast_ssh'. "
                "Set DIJAY_VAST_HOST or pass --vast-host."
            )

        remote_proj_dir = f"{workdir.rstrip('/')}/projects/{project}"
        remote_cache_dir = f"{remote_proj_dir}/cache"

        # 1. Sync worker + dijay source + pyproject.toml to vast workdir
        repo_root = _repo_root()
        code_rel = ["worker", "src/dijay", "pyproject.toml"]
        if (repo_root / "AGENTS.md").is_file():
            code_rel.append("AGENTS.md")
        print(f"[enhance] Syncing worker code to {user}@{host}:{workdir}...")
        _sync_items_up(repo_root, code_rel, workdir, host=host, port=port, user=user, key=key)

        # 2. Sync manifest + decoded WAVs for uncached tracks
        decoded_rels = []
        for rec in uncached:
            assert rec.audit is not None and rec.audit.decoded_path is not None
            dec_p = Path(rec.audit.decoded_path)
            if dec_p.is_absolute():
                dec_p = dec_p.relative_to(paths.root)
            decoded_rels.append(dec_p.as_posix())

        print(f"[enhance] Uploading {len(decoded_rels)} decoded WAV(s) + manifest.json...")
        _sync_items_up(paths.root, decoded_rels, remote_proj_dir, host=host, port=port, user=user, key=key)
        _upload_file(manifest_path, f"{remote_proj_dir}/manifest.json", host=host, port=port, user=user, key=key)

        # 3. Execute batch worker on Vast.ai RTX 3090
        force_flag = " --force-apollo" if force_apollo else ""
        env_assigns = [
            f"PYTHONPATH={shlex.quote(workdir)}:{shlex.quote(workdir + '/src')}",
            'HF_HOME="${HF_HOME:-/workspace/.hf_home}"',
            'DIJAY_MODELS_DIR="${DIJAY_MODELS_DIR:-/workspace/models}"',
        ]
        whisper_lang = os.environ.get("DIJAY_WHISPER_LANGUAGE")
        if whisper_lang is None and cfg.whisper_language is not None:
            whisper_lang = cfg.whisper_language
        if whisper_lang is not None:
            env_assigns.append(f"DIJAY_WHISPER_LANGUAGE={shlex.quote(whisper_lang)}")
        env_prefix = " ".join(env_assigns)
        remote_exec = (
            f"cd {shlex.quote(workdir)} && "
            f"{env_prefix} "
            f"/venv/dijay/bin/python -m dijay.ai.worker_cli process-batch "
            f"--manifest {shlex.quote(remote_proj_dir + '/manifest.json')} "
            f"--output-dir {shlex.quote(remote_cache_dir)} "
            f"--preset {shlex.quote(effective_preset.value)}{force_flag}"
        )
        print(f"[enhance] Running GPU batch worker on {host}:{port}...")
        _run_ssh(host, port, user, key, remote_exec, capture=False)

        # 4. Pull cache/<sha256>/ back locally (preserving local audit.json & spectrogram.png)
        sha_list = [rec.meta.sha256 for rec in uncached]
        print(f"[enhance] Syncing {len(sha_list)} track cache(s) back to {paths.cache_dir}...")
        _sync_cache_down(
            remote_cache_dir=remote_cache_dir,
            local_cache_dir=paths.cache_dir,
            sha_list=sha_list,
            host=host,
            port=port,
            user=user,
            key=key,
        )
    else:
        raise ValueError(f"Unsupported gpu mode: {effective_mode!r} (expected 'vast_ssh' or 'local_cpu')")

    # Verify outputs locally and update project.json
    missing: list[str] = []
    for rec in eligible:
        if not _is_track_m2_cached(
            paths=paths,
            rec=rec,
            preset=effective_preset,
            force_apollo=force_apollo,
            settings=cfg,
        ):
            missing.append(rec.track_id)
        else:
            rec.status = TrackStatus.ENHANCED
            rec.analysis_sha256 = rec.meta.sha256

    save_project(paths.project_json, state)
    if missing:
        raise RuntimeError(
            f"Enhancement incomplete; missing synced artifacts for track(s): {', '.join(missing)}"
        )
    return state
