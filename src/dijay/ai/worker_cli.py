"""CLI entrypoint (dijay-worker) delegating batch GPU jobs to worker.gpu_batch."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import typer

worker_app = typer.Typer(
    name="dijay-worker",
    help="Cloud/Local GPU batch worker for dijay (Apollo, Stems, allin1, Whisper).",
    no_args_is_help=True,
)


def _ensure_worker_importable() -> None:
    candidates = [
        Path.cwd(),
        Path(__file__).resolve().parents[3],
    ]
    for candidate in candidates:
        if (candidate / "worker" / "gpu_batch.py").is_file():
            s = str(candidate)
            if s not in sys.path:
                sys.path.insert(0, s)
            return


@worker_app.callback()
def _callback() -> None:
    """Batch worker entrypoint."""


@worker_app.command("process-batch")
def process_batch(
    manifest: Path = typer.Option(..., "--manifest", help="Path to batch manifest JSON."),
    output_dir: Optional[Path] = typer.Option(
        None, "--output-dir", help="Optional override directory for cached outputs."
    ),
    preset: Optional[str] = typer.Option(
        None, "--preset", help="Stem separation preset (pro_hybrid or fast_demucs)."
    ),
    force_apollo: bool = typer.Option(
        False, "--force-apollo", help="Force Apollo restoration regardless of tier."
    ),
    upscale_only: bool = typer.Option(
        False, "--upscale-only", help="Run only Apollo AI upscale (skip stems/structure/lyrics)."
    ),
    device: str = typer.Option("auto", "--device", help="Execution device (auto, cuda, cpu)."),
    force: bool = typer.Option(False, "--force", help="Recompute ignoring cache."),
) -> None:
    """Execute a GPU processing batch defined by a manifest JSON."""
    _ensure_worker_importable()
    try:
        from worker.gpu_batch import run_batch  # type: ignore[import-not-found]
    except ImportError as exc:
        typer.secho(
            f"worker.gpu_batch is not available in this environment: {exc}",
            fg=typer.colors.RED,
            err=True,
        )
        raise typer.Exit(code=1) from exc

    run_batch(
        manifest_path=manifest,
        output_dir=output_dir,
        preset=preset,
        force_apollo=force_apollo,
        device=device,
        force=force,
        upscale_only=upscale_only,
    )


def main() -> None:
    worker_app()


if __name__ == "__main__":
    main()
