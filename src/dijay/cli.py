"""Typer CLI for dijay (10 subcommands covering Phases 1-6)."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer

from dijay.config import ProjectPaths, get_settings
from dijay.models import ProjectState, TrackStatus, load_project, save_project

app = typer.Typer(
    name="dijay",
    help="Auto-DJ pipeline & Web Studio for nonstop Vinahouse, Vietmix, and Club Remix sets.",
    no_args_is_help=True,
)


def _resolve_project_paths(project: str, projects_dir: Path | None = None) -> ProjectPaths:
    settings = get_settings()
    if projects_dir is not None:
        settings.projects_dir = projects_dir
    return settings.get_project_paths(project)


def _load_or_fail(paths: ProjectPaths) -> ProjectState:
    if not paths.project_json.exists():
        typer.secho(
            f"Project not found at {paths.project_json}. Run `dijay init <project>` first.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)
    return load_project(paths.project_json)


def _print_audit_summary(paths: ProjectPaths, state: ProjectState, track_ids: list[str]) -> None:
    typer.echo("")
    typer.echo(f"=== Project '{state.project_name}' ({len(track_ids)} track(s)) ===")
    header = (
        f"{'Track ID':<18} {'Tier':<18} {'Fmt':<6} {'Codec':<10} "
        f"{'Cutoff':>8} {'LUFS':>7} {'RawTP':>8} {'DecTP':>8} {'Warn':<14} {'Title'}"
    )
    typer.echo(header)
    typer.echo("-" * len(header))
    for tid in track_ids:
        rec = state.tracks.get(tid)
        if rec is None:
            continue
        title = rec.meta.title[:42]
        if rec.audit is None:
            typer.echo(f"{tid:<18} {'(not audited)':<18} - {title}")
            continue
        a = rec.audit
        fmt = a.format_id or "-"
        cutoff_str = f"{a.spectral_cutoff_hz/1000:.1f}k"
        lufs_str = f"{a.integrated_lufs:+.1f}"
        raw_tp = f"{a.true_peak_dbtp:+.2f}"
        dec_tp = (
            f"{a.decoded_true_peak_dbtp:+.2f}"
            if a.decoded_true_peak_dbtp is not None
            else "-"
        )
        flags: list[str] = []
        if a.warning_clipping:
            flags.append("CLIP")
        if a.warning_fake_lossless:
            flags.append("FAKE_WAV")
        if a.warning_fake_320:
            flags.append("FAKE_320")
        if a.needs_apollo:
            flags.append("APOLLO")
        warn_str = ",".join(flags) if flags else "OK"
        typer.echo(
            f"{tid:<18} {a.source_tier.value:<18} {fmt:<6} {a.codec:<10} "
            f"{cutoff_str:>8} {lufs_str:>7} {raw_tp:>8} {dec_tp:>8} {warn_str:<14} {title}"
        )
        if rec.meta.detected_external_download_links:
            typer.echo(
                f"  -> External download links: {', '.join(rec.meta.detected_external_download_links)}"
            )
        if a.source_tier.value == "lossless_verified" and not a.needs_apollo:
            typer.secho(
                f"  -> [lossless] {tid}: chất lượng đã Lossless sẵn ({a.codec}, cutoff {a.spectral_cutoff_hz/1000:.1f} kHz) — sẽ bỏ qua AI upscale.",
                fg=typer.colors.GREEN,
            )
    typer.echo(f"\nProject file: {paths.project_json}")


def _build_local_fallback_prompter(
    *,
    yes: bool,
    fallback_local: bool,
):
    """Return an interactive confirmation callback when Vast.ai is unavailable, or None."""
    if not fallback_local or yes:
        return None

    def _confirm(vast_status, local_label: str) -> bool:
        typer.secho(f"Vast.ai không khả dụng: {vast_status.reason}", fg=typer.colors.YELLOW)
        hint = " (chậm hơn GPU)" if "CPU" in local_label else " (đã phát hiện GPU cục bộ)"
        return typer.confirm(
            f"Bạn có muốn chạy AI upscale trên {local_label} không?{hint}",
            default=True,
        )

    return _confirm


@app.command("init")
def init(
    project: str = typer.Argument(..., help="Project name (creates projects/<project>/)."),
    projects_dir: Optional[Path] = typer.Option(
        None, "--projects-dir", help="Override root projects directory."
    ),
) -> None:
    """Initialize a new dijay project directory and project.json."""
    paths = _resolve_project_paths(project, projects_dir)
    paths.ensure_dirs()
    if paths.project_json.exists():
        state = load_project(paths.project_json)
        typer.echo(
            f"Project '{state.project_name}' already exists at {paths.root} "
            f"({len(state.tracks)} track(s))."
        )
        return

    state = ProjectState(project_name=project)
    save_project(paths.project_json, state)
    typer.secho(f"Initialized project '{project}' at {paths.root}", fg=typer.colors.GREEN)


@app.command("add")
def add(
    project: str = typer.Argument(..., help="Target project name."),
    sources: list[str] = typer.Argument(..., help="Music source URLs or local audio file paths."),
    cookies_file: Optional[Path] = typer.Option(
        None, "--cookies-file", help="Path to Netscape cookies.txt for yt-dlp."
    ),
    cookies_from_browser: Optional[str] = typer.Option(
        None, "--cookies-from-browser", help="Browser name (e.g. chrome, firefox) for yt-dlp."
    ),
    audit: bool = typer.Option(True, "--audit/--no-audit", help="Run forensic audio audit after ingest."),
    decode: bool = typer.Option(True, "--decode/--no-decode", help="Decode to 44.1kHz float32 WAV with headroom."),
    force_apollo: bool = typer.Option(False, "--force-apollo", help="Force Apollo AI restoration flag."),
    soft_declip: bool = typer.Option(False, "--soft-declip", help="Run PCHIP soft de-clipper during decode."),
    upscale: bool = typer.Option(
        False,
        "--upscale/--no-upscale",
        help="Run Apollo AI upscale right after audit/decode (auto-skips lossless tracks).",
    ),
    upscale_mode: str = typer.Option(
        "auto",
        "--upscale-mode",
        help="Execution mode for --upscale: auto, vast_ssh, local, or local_cpu.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Skip interactive prompt and automatically fall back to Local GPU/CPU if Vast.ai is unavailable.",
    ),
    vast_host: Optional[str] = typer.Option(None, "--vast-host", help="Vast.ai SSH host (for --upscale)."),
    vast_port: Optional[int] = typer.Option(None, "--vast-port", help="Vast.ai SSH port (for --upscale)."),
    vast_user: Optional[str] = typer.Option(None, "--vast-user", help="Vast.ai SSH user (for --upscale)."),
    vast_key: Optional[Path] = typer.Option(None, "--vast-key", help="Vast.ai SSH key (for --upscale)."),
    force: bool = typer.Option(False, "--force", help="Re-download / re-audit / re-decode even if cached."),
    projects_dir: Optional[Path] = typer.Option(
        None, "--projects-dir", help="Override root projects directory."
    ),
) -> None:
    """Ingest URLs or local audio files (zero lossy re-encode) and optionally audit + decode."""
    from dijay.ingest.audit import audit_track
    from dijay.ingest.decoder import decode_track
    from dijay.ingest.downloader import UnsupportedSourceError, ingest_sources

    paths = _resolve_project_paths(project, projects_dir)
    paths.ensure_dirs()
    if not paths.project_json.exists():
        save_project(paths.project_json, ProjectState(project_name=project))

    settings = get_settings()
    if projects_dir is not None:
        settings.projects_dir = projects_dir

    try:
        metas = ingest_sources(
            project_name=project,
            sources=sources,
            settings=settings,
            cookies_file=cookies_file,
            cookies_from_browser=cookies_from_browser,
            force=force,
        )
    except UnsupportedSourceError as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    state = _load_or_fail(paths)
    processed_ids = [m.track_id for m in metas]

    if audit:
        for meta in metas:
            typer.echo(f"[audit] Auditing {meta.track_id} ({meta.title})...")
            track_audit = audit_track(
                paths=paths,
                meta=meta,
                settings=settings,
                force_apollo=force_apollo,
                force=force,
            )
            rec = state.tracks[meta.track_id]
            rec.audit = track_audit
            rec.status = TrackStatus.AUDITED

            if decode:
                typer.echo(f"[decode] Decoding {meta.track_id} to 44.1kHz float32 WAV...")
                track_audit = decode_track(
                    paths=paths,
                    meta=meta,
                    audit=track_audit,
                    settings=settings,
                    declip=soft_declip,
                    force=force,
                )
                rec.audit = track_audit
                rec.status = TrackStatus.DECODED
            save_project(paths.project_json, state)

    state = _load_or_fail(paths)
    _print_audit_summary(paths, state, processed_ids)

    if upscale:
        if not (audit and decode):
            typer.secho(
                "Warning: --upscale requires --audit and --decode; skipping AI upscale.",
                fg=typer.colors.YELLOW,
                err=True,
            )
            return
        from dijay.ai.remote_gpu import run_upscale_pipeline

        prompter = _build_local_fallback_prompter(yes=yes, fallback_local=True)
        try:
            summary = run_upscale_pipeline(
                project=project,
                track_ids=processed_ids,
                mode=upscale_mode,
                force_apollo=force_apollo,
                force=force,
                fallback_to_local=True,
                vast_host=vast_host,
                vast_port=vast_port,
                vast_user=vast_user,
                vast_key=vast_key,
                projects_dir=projects_dir,
                settings=settings,
                confirm_local_fallback_fn=prompter,
            )
            if summary.cancelled:
                typer.secho("Đã hủy chạy AI upscale.", fg=typer.colors.YELLOW)
            else:
                typer.secho(
                    f"AI Upscale hoàn tất ({summary.device_label}): "
                    f"{len(summary.upscaled_tracks)} đã upscale, "
                    f"{len(summary.skipped_lossless_tracks)} lossless bỏ qua, "
                    f"{len(summary.skipped_high_quality_tracks)} chất lượng cao bỏ qua, "
                    f"{len(summary.cached_tracks)} từ cache.",
                    fg=typer.colors.GREEN,
                )
        except Exception as exc:
            typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1) from exc


@app.command("audit")
def audit(
    project: str = typer.Argument(..., help="Target project name."),
    track_id: Optional[str] = typer.Option(
        None, "--track-id", help="Audit only a specific track_id."
    ),
    force_apollo: bool = typer.Option(False, "--force-apollo", help="Force Apollo restoration flag."),
    decode: bool = typer.Option(True, "--decode/--no-decode", help="Decode tracks to 44.1kHz float32 WAV."),
    soft_declip: bool = typer.Option(False, "--soft-declip", help="Run PCHIP soft de-clipper during decode."),
    force: bool = typer.Option(False, "--force", help="Re-audit and re-decode even if cached."),
    projects_dir: Optional[Path] = typer.Option(
        None, "--projects-dir", help="Override root projects directory."
    ),
) -> None:
    """Run forensic audio audit (and float32 decode) on registered tracks in a project."""
    from dijay.ingest.audit import audit_track
    from dijay.ingest.decoder import decode_track

    settings = get_settings()
    if projects_dir is not None:
        settings.projects_dir = projects_dir
    paths = settings.get_project_paths(project)
    state = _load_or_fail(paths)

    if track_id is not None:
        if track_id not in state.tracks:
            typer.secho(f"Track '{track_id}' not found in project '{project}'.", fg=typer.colors.RED, err=True)
            raise typer.Exit(code=1)
        target_ids = [track_id]
    else:
        target_ids = list(state.tracks.keys())

    if not target_ids:
        typer.echo(f"No tracks registered in project '{project}'.")
        return

    for tid in target_ids:
        rec = state.tracks[tid]
        typer.echo(f"[audit] {tid}: {rec.meta.title}")
        track_audit = audit_track(
            paths=paths,
            meta=rec.meta,
            settings=settings,
            force_apollo=force_apollo,
            force=force,
        )
        rec.audit = track_audit
        rec.status = TrackStatus.AUDITED
        if decode:
            typer.echo(f"[decode] {tid} -> {paths.decoded_wav_for(tid)}")
            track_audit = decode_track(
                paths=paths,
                meta=rec.meta,
                audit=track_audit,
                settings=settings,
                declip=soft_declip,
                force=force,
            )
            rec.audit = track_audit
            rec.status = TrackStatus.DECODED
        save_project(paths.project_json, state)

    _print_audit_summary(paths, state, target_ids)


@app.command("upscale")
def upscale(
    project: str = typer.Argument(..., help="Target project name."),
    track_id: Optional[str] = typer.Option(
        None, "--track-id", help="Upscale only a specific track_id."
    ),
    mode: str = typer.Option(
        "auto",
        "--mode",
        help="Execution mode: auto (Vast.ai -> Local GPU/CPU fallback), vast_ssh, local, or local_cpu.",
    ),
    device: str = typer.Option(
        "auto",
        "--device",
        help="Local device when running locally: auto (GPU if available else CPU), cuda, mps, or cpu.",
    ),
    fallback_local: bool = typer.Option(
        True,
        "--fallback-local/--no-fallback-local",
        help="Allow falling back to Local GPU/CPU when Vast.ai server/key is unavailable.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Do not prompt; automatically confirm Local GPU/CPU fallback when Vast.ai is unavailable.",
    ),
    force_apollo: bool = typer.Option(
        False, "--force-apollo", help="Force Apollo AI upscale even for lossless/high-quality tracks."
    ),
    force: bool = typer.Option(False, "--force", help="Recompute Apollo ignoring cached apollo.wav."),
    vast_host: Optional[str] = typer.Option(None, "--vast-host", help="Vast.ai SSH host."),
    vast_port: Optional[int] = typer.Option(None, "--vast-port", help="Vast.ai SSH port."),
    vast_user: Optional[str] = typer.Option(None, "--vast-user", help="Vast.ai SSH user."),
    vast_key: Optional[Path] = typer.Option(None, "--vast-key", help="Vast.ai SSH private key."),
    projects_dir: Optional[Path] = typer.Option(
        None, "--projects-dir", help="Override root projects directory."
    ),
) -> None:
    """Run Apollo Universal AI upscale (auto-skips lossless tracks; falls back to Local GPU/CPU)."""
    import subprocess

    from dijay.ai.remote_gpu import run_upscale_pipeline

    prompter = _build_local_fallback_prompter(yes=yes, fallback_local=fallback_local)
    try:
        summary = run_upscale_pipeline(
            project=project,
            track_ids=[track_id] if track_id is not None else None,
            mode=mode,
            force_apollo=force_apollo,
            force=force,
            fallback_to_local=fallback_local,
            local_device=device,
            vast_host=vast_host,
            vast_port=vast_port,
            vast_user=vast_user,
            vast_key=vast_key,
            projects_dir=projects_dir,
            confirm_local_fallback_fn=prompter,
        )
        if summary.cancelled:
            typer.secho("Đã hủy chạy AI upscale.", fg=typer.colors.YELLOW)
            return
        typer.secho(
            f"AI Upscale hoàn tất ({summary.device_label}): "
            f"{len(summary.upscaled_tracks)} đã upscale, "
            f"{len(summary.skipped_lossless_tracks)} lossless bỏ qua, "
            f"{len(summary.skipped_high_quality_tracks)} chất lượng cao bỏ qua, "
            f"{len(summary.cached_tracks)} từ cache.",
            fg=typer.colors.GREEN,
        )
    except (
        FileNotFoundError,
        KeyError,
        ValueError,
        RuntimeError,
        subprocess.CalledProcessError,
        OSError,
    ) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command("enhance")
def enhance(
    project: str = typer.Argument(..., help="Target project name."),
    mode: str = typer.Option(
        "vast_ssh", "--mode", help="Execution mode: vast_ssh, local (auto GPU/CPU), or local_cpu."
    ),
    preset: str = typer.Option("pro_hybrid", "--preset", help="Stem preset: pro_hybrid or fast_demucs."),
    force_apollo: bool = typer.Option(False, "--force-apollo", help="Force Apollo restoration."),
    fallback_local: bool = typer.Option(
        False,
        "--fallback-local/--no-fallback-local",
        help="Prompt or fall back to Local GPU/CPU if Vast.ai server/key is unavailable.",
    ),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Auto-confirm Local GPU/CPU fallback without prompting (when --fallback-local is set).",
    ),
    vast_host: Optional[str] = typer.Option(None, "--vast-host", help="Vast.ai SSH host."),
    vast_port: Optional[int] = typer.Option(None, "--vast-port", help="Vast.ai SSH port."),
    vast_user: Optional[str] = typer.Option(None, "--vast-user", help="Vast.ai SSH user."),
    vast_key: Optional[Path] = typer.Option(None, "--vast-key", help="Vast.ai SSH private key."),
    projects_dir: Optional[Path] = typer.Option(
        None, "--projects-dir", help="Override root projects directory."
    ),
) -> None:
    """Run Stage 2 GPU/CPU AI restoration (Apollo) + 4-stem separation + beatgrid/lyrics."""
    import subprocess

    from dijay.ai.remote_gpu import run_enhance_pipeline

    prompter = _build_local_fallback_prompter(yes=yes, fallback_local=fallback_local)
    try:
        run_enhance_pipeline(
            project=project,
            mode=mode,
            preset=preset,
            force_apollo=force_apollo,
            vast_host=vast_host,
            vast_port=vast_port,
            vast_user=vast_user,
            vast_key=vast_key,
            projects_dir=projects_dir,
            fallback_to_local=fallback_local,
            confirm_local_fallback_fn=prompter,
        )
    except (FileNotFoundError, ValueError, RuntimeError, subprocess.CalledProcessError, OSError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command("analyze")
def analyze(
    project: str = typer.Argument(..., help="Target project name."),
    mode: str = typer.Option("vast_ssh", "--mode", help="Execution mode: vast_ssh or local_cpu."),
    preset: str = typer.Option("pro_hybrid", "--preset", help="Stem preset."),
    bpm_min: float = typer.Option(124.0, "--bpm-min", help="Minimum BPM normalization target."),
    bpm_max: float = typer.Option(150.0, "--bpm-max", help="Maximum BPM normalization target."),
    force: bool = typer.Option(False, "--force", help="Re-compute cached analysis files."),
    projects_dir: Optional[Path] = typer.Option(
        None, "--projects-dir", help="Override root projects directory."
    ),
) -> None:
    """Run Stage 2/3 musical analysis (structure, Camelot key, vocal map, lyrics, dossiers)."""
    import json

    import soundfile as sf
    from pydantic import ValidationError

    try:
        from dijay.analysis.dossier import analyze_project
    except (ImportError, NotImplementedError) as exc:
        typer.secho(f"Command 'analyze' not yet implemented (M2/M3): {exc}", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(code=1) from exc

    try:
        if mode not in {"vast_ssh", "local_cpu"}:
            raise ValueError(f"Invalid mode '{mode}'. Expected 'vast_ssh' or 'local_cpu'.")
        settings = get_settings()
        if projects_dir is not None:
            settings.projects_dir = projects_dir
        dossiers = analyze_project(
            project=project,
            mode=mode,
            preset=preset,
            bpm_min=bpm_min,
            bpm_max=bpm_max,
            force=force,
            projects_dir=projects_dir,
            settings=settings,
        )
        typer.secho(
            f"Analyzed {len(dossiers)} track(s) in project '{project}'.",
            fg=typer.colors.GREEN,
        )
        for tid, dos in dossiers.items():
            warn_s = f" [{len(dos.warnings)} warning(s)]" if dos.warnings else ""
            typer.echo(f"  - {tid}: {dos.bpm:.2f} BPM, Camelot {dos.camelot} ({dos.musical_key}){warn_s}")
    except (
        ValidationError,
        ValueError,
        FileNotFoundError,
        KeyError,
        RuntimeError,
        OSError,
        sf.SoundFileError,
        json.JSONDecodeError,
    ) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command("plan")
def plan(
    project: str = typer.Argument(..., help="Target project name."),
    mode: str = typer.Option("peak_party", "--mode", help="Planner mode: peak_party or harmonic_smooth."),
    exclude_outliers: bool = typer.Option(True, "--exclude-outliers/--keep-outliers"),
    output: Optional[Path] = typer.Option(None, "--output", help="Optional output path for mix_plan.json."),
    mastering_profile: str = typer.Option(
        "pa_club", "--mastering-profile", help="Default mastering profile: pa_club or youtube."
    ),
    projects_dir: Optional[Path] = typer.Option(
        None, "--projects-dir", help="Override root projects directory."
    ),
) -> None:
    """Generate setlist order, R3 outlier filter report, and mix_plan.json."""
    import json

    from pydantic import ValidationError

    try:
        from dijay.planner.sequencer import build_mix_plan
    except (ImportError, NotImplementedError) as exc:
        typer.secho(f"Command 'plan' not yet implemented (M3): {exc}", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(code=1) from exc

    try:
        settings = get_settings()
        if projects_dir is not None:
            settings.projects_dir = projects_dir
        mix_plan = build_mix_plan(
            project=project,
            mode=mode,
            exclude_outliers=exclude_outliers,
            output=output,
            mastering_profile=mastering_profile,
            projects_dir=projects_dir,
            settings=settings,
        )
        paths = settings.get_project_paths(project)
        plan_dest = output if output is not None else paths.mix_plan_json
        typer.secho(
            f"Planned '{project}' ({mix_plan.mode.value}): "
            f"{len(mix_plan.track_order)} kept, {len(mix_plan.excluded_tracks)} excluded, "
            f"{len(mix_plan.transitions)} transition(s) -> {plan_dest}",
            fg=typer.colors.GREEN,
        )
    except (
        ValidationError,
        ValueError,
        FileNotFoundError,
        IndexError,
        KeyError,
        RuntimeError,
        OSError,
        json.JSONDecodeError,
    ) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command("preview")
def preview(
    project: str = typer.Argument(..., help="Target project name."),
    index: Optional[int] = typer.Option(None, "--index", help="Transition index to preview."),
    all_transitions: bool = typer.Option(True, "--all/--single", help="Render all transitions or single index."),
    qc: bool = typer.Option(True, "--qc/--no-qc", help="Run Automated Transition QC."),
    projects_dir: Optional[Path] = typer.Option(
        None, "--projects-dir", help="Override root projects directory."
    ),
) -> None:
    """Render 30-40s transition preview clips (noi_XX_YY.wav) and run Auto-QC."""
    import json
    import subprocess

    import soundfile as sf
    from pydantic import ValidationError

    try:
        from dijay.mixer.engine import render_previews
    except (ImportError, NotImplementedError) as exc:
        typer.secho(f"Command 'preview' unavailable: {exc}", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(code=1) from exc

    try:
        settings = get_settings()
        if projects_dir is not None:
            settings.projects_dir = projects_dir
        metas = render_previews(
            project=project,
            index=index,
            all_transitions=all_transitions,
            settings=settings,
            run_qc=qc,
        )
        typer.secho(
            f"Rendered {len(metas)} preview(s) for '{project}' (qc={qc}).",
            fg=typer.colors.GREEN,
        )
    except (
        ValidationError,
        ValueError,
        FileNotFoundError,
        IndexError,
        KeyError,
        RuntimeError,
        OSError,
        subprocess.CalledProcessError,
        sf.SoundFileError,
        json.JSONDecodeError,
    ) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command("render")
def render(
    project: str = typer.Argument(..., help="Target project name."),
    output: Optional[Path] = typer.Option(None, "--output", help="Optional output WAV path."),
    projects_dir: Optional[Path] = typer.Option(
        None, "--projects-dir", help="Override root projects directory."
    ),
) -> None:
    """Render the full continuous float32 unmastered set mix."""
    import json
    import subprocess

    import soundfile as sf
    from pydantic import ValidationError

    try:
        from dijay.mixer.engine import render_full_mix
    except (ImportError, NotImplementedError) as exc:
        typer.secho(f"Command 'render' unavailable: {exc}", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(code=1) from exc

    try:
        settings = get_settings()
        if projects_dir is not None:
            settings.projects_dir = projects_dir
        res = render_full_mix(project=project, output=output, settings=settings)
        typer.secho(
            f"Rendered full mix ({res.duration_sec:.2f}s) -> {res.output_wav}",
            fg=typer.colors.GREEN,
        )
    except (
        ValidationError,
        ValueError,
        FileNotFoundError,
        IndexError,
        KeyError,
        RuntimeError,
        OSError,
        subprocess.CalledProcessError,
        sf.SoundFileError,
        json.JSONDecodeError,
    ) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command("master")
def master(
    project: str = typer.Argument(..., help="Target project name."),
    profile: Optional[str] = typer.Option(
        None,
        "--profile",
        help="Mastering profile: pa_club or youtube (defaults to mix_plan.mastering_profile or pa_club).",
    ),
    reference: Optional[Path] = typer.Option(None, "--reference", help="Optional Matchering reference WAV."),
    blend: Optional[float] = typer.Option(
        None, "--blend", help="Matchering blend ratio in [0.30, 0.60]."
    ),
    mp3: bool = typer.Option(False, "--mp3", help="Also export MP3 320kbps CBR."),
    ab: bool = typer.Option(True, "--ab/--no-ab", help="Export -12 LUFS A/B comparison samples."),
    projects_dir: Optional[Path] = typer.Option(
        None, "--projects-dir", help="Override root projects directory."
    ),
) -> None:
    """Master the full mix for PA/Club or YouTube and export WAV/FLAC/CUE/tracklist."""
    import json
    import subprocess

    import soundfile as sf
    from pydantic import ValidationError

    try:
        from dijay.master.exporter import master_and_export
    except (ImportError, NotImplementedError) as exc:
        typer.secho(f"Command 'master' unavailable: {exc}", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(code=1) from exc

    try:
        settings = get_settings()
        if projects_dir is not None:
            settings.projects_dir = projects_dir
        manifest = master_and_export(
            project=project,
            profile=profile,
            reference=reference,
            mp3=mp3,
            ab=ab,
            blend=blend,
            settings=settings,
        )
        typer.secho(
            f"Exported '{project}' ({manifest.profile.value}): "
            f"{manifest.integrated_lufs:.2f} LUFS, {manifest.true_peak_dbtp:.2f} dBTP -> {manifest.pa_wav_path}",
            fg=typer.colors.GREEN,
        )
    except (
        ValidationError,
        ValueError,
        FileNotFoundError,
        IndexError,
        KeyError,
        RuntimeError,
        OSError,
        subprocess.CalledProcessError,
        sf.SoundFileError,
        json.JSONDecodeError,
    ) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc


@app.command("export")
def export_archive_cmd(
    project: str = typer.Argument(..., help="Project name to export."),
    output: Optional[Path] = typer.Option(
        None, "--output", "-o", help="Output .zip path (defaults to ./<project>_<mode>.dijay.zip)."
    ),
    mode: str = typer.Option(
        "lite",
        "--mode",
        "-m",
        help="Archive mode: lite (metadata + raw + samples + analysis JSON), working (+ stems/apollo/decoded), full (everything).",
    ),
    projects_dir: Optional[Path] = typer.Option(
        None, "--projects-dir", help="Override root projects directory."
    ),
) -> None:
    """Export a dijay project to a portable .dijay.zip archive."""
    from dijay.archive import ArchiveError, export_project_archive, format_bytes

    clean_mode = mode.strip().lower()
    if clean_mode not in {"lite", "working", "full"}:
        typer.secho(
            f"Invalid --mode '{mode}'. Choose one of: lite, working, full.",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1)

    paths = _resolve_project_paths(project, projects_dir)
    _load_or_fail(paths)
    out_path = output or Path(f"{project}_{clean_mode}.dijay.zip")
    try:
        manifest = export_project_archive(
            paths.root,
            out_path,
            mode=clean_mode,  # type: ignore[arg-type]
            project_name=project,
        )
    except (ArchiveError, OSError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    archive_size = out_path.stat().st_size if out_path.exists() else manifest.total_bytes
    typer.secho(
        f"Exported '{manifest.project_name}' ({manifest.mode}, {manifest.file_count} files, "
        f"{format_bytes(archive_size)}) -> {out_path.resolve()}",
        fg=typer.colors.GREEN,
    )


@app.command("import")
def import_archive_cmd(
    archive: Path = typer.Argument(..., help="Path to a .dijay.zip or .zip project archive."),
    name: Optional[str] = typer.Option(
        None, "--name", "-n", help="Override target project slug name."
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Replace existing project with the same name."
    ),
    auto_rename: bool = typer.Option(
        False, "--auto-rename", help="Append _2, _3... if target project already exists."
    ),
    projects_dir: Optional[Path] = typer.Option(
        None, "--projects-dir", help="Override root projects directory."
    ),
) -> None:
    """Import a portable dijay project archive (.dijay.zip / .zip)."""
    from dijay.archive import (
        ArchiveConflictError,
        ArchiveError,
        format_bytes,
        import_project_archive,
    )

    settings = get_settings()
    target_dir = projects_dir if projects_dir is not None else settings.projects_dir
    try:
        result = import_project_archive(
            archive,
            target_dir,
            target_project_name=name,
            overwrite=overwrite,
            auto_rename=auto_rename,
        )
    except ArchiveConflictError as exc:
        typer.secho(f"Conflict: {exc}", fg=typer.colors.YELLOW, err=True)
        raise typer.Exit(code=1) from exc
    except (ArchiveError, OSError) as exc:
        typer.secho(f"Error: {exc}", fg=typer.colors.RED, err=True)
        raise typer.Exit(code=1) from exc

    typer.secho(
        f"Imported '{result.project_name}' ({result.mode}, {result.files_extracted} files, "
        f"{format_bytes(result.total_bytes)}) -> {result.root}",
        fg=typer.colors.GREEN,
    )


DEFAULT_SERVE_PORT = 8311


def _find_pids_on_port(port: int) -> list[int]:
    """Return unique PIDs listening on TCP `port`, excluding the current process."""
    import os
    import re
    import shutil
    import subprocess

    my_pid = os.getpid()
    pids: set[int] = set()

    if shutil.which("lsof"):
        proc = subprocess.run(
            ["lsof", "-nP", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"],
            capture_output=True,
            text=True,
            check=False,
        )
        for line in proc.stdout.splitlines():
            line = line.strip()
            if line.isdigit():
                pids.add(int(line))
    elif shutil.which("ss"):
        proc = subprocess.run(
            ["ss", "-ltnp", f"( sport = :{port} )"],
            capture_output=True,
            text=True,
            check=False,
        )
        for match in re.finditer(r"pid=(\d+)", proc.stdout):
            pids.add(int(match.group(1)))

    pids.discard(my_pid)
    return sorted(pids)


def _free_port(port: int, timeout_s: float = 3.0) -> list[int]:
    """Kill any processes currently listening on TCP `port`. Returns killed PIDs."""
    import os
    import signal
    import time

    pids = _find_pids_on_port(port)
    if not pids:
        return []

    for pid in pids:
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass

    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        remaining = _find_pids_on_port(port)
        if not remaining:
            return pids
        time.sleep(0.1)

    for pid in _find_pids_on_port(port):
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass

    time.sleep(0.2)
    return pids


@app.command("serve")
def serve(
    host: str = typer.Option("127.0.0.1", "--host", help="Bind host."),
    port: int = typer.Option(DEFAULT_SERVE_PORT, "--port", help="Bind port."),
    open_browser: bool = typer.Option(
        True, "--open-browser/--no-open-browser", help="Open Web Studio UI."
    ),
    projects_dir: Optional[Path] = typer.Option(
        None, "--projects-dir", help="Override root projects directory."
    ),
) -> None:
    """Start the FastAPI backend and Local Web Studio UI."""
    import os
    import uvicorn
    from dijay.api.server import create_app

    killed_pids = _free_port(port)
    if killed_pids:
        pid_list = ", ".join(str(p) for p in killed_pids)
        typer.secho(
            f"Port {port} was in use; killed existing process(es): {pid_list}",
            fg=typer.colors.YELLOW,
        )

    env_open = os.environ.get("DIJAY_OPEN_BROWSER", "1").strip().lower() not in {
        "0",
        "false",
        "no",
        "off",
    }
    effective_open = bool(open_browser and env_open)
    browser_host = "127.0.0.1" if host in {"0.0.0.0", "::", "[::]"} else host
    fastapi_app = create_app(
        open_browser=effective_open,
        projects_dir=projects_dir,
        browser_url=f"http://{browser_host}:{port}/",
    )
    uvicorn.run(fastapi_app, host=host, port=port)


if __name__ == "__main__":
    app()
