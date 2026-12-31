"""Tests for portable project archive export/import (.dijay.zip)."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from dijay.api.server import create_app
from dijay.archive import (
    ARCHIVE_MANIFEST_NAME,
    ArchiveConflictError,
    ArchiveError,
    estimate_archive_sizes,
    export_project_archive,
    import_project_archive,
)
from dijay.cli import app as cli_app
from dijay.config import ProjectPaths
from dijay.models import (
    BaseTransitionType,
    ExportManifest,
    MasteringProfile,
    MixPlan,
    ProjectState,
    SourceTier,
    SourceType,
    TrackAudit,
    TrackMeta,
    TrackRecord,
    TrackStatus,
    TransitionSpec,
    atomic_write_json,
    load_project,
    save_project,
)


def _build_sample_project(projects_dir: Path, name: str = "demo_set") -> ProjectPaths:
    paths = ProjectPaths(root=projects_dir / name)
    paths.ensure_dirs()
    sha = "a" * 64
    meta = TrackMeta(
        track_id="trk_01",
        source_url_or_path="https://example.com/track1",
        source_type=SourceType.YOUTUBE,
        extractor="test",
        original_ext="webm",
        title="Test Track 1",
        sha256=sha,
        raw_path="raw/trk_01.webm",
    )
    audit = TrackAudit(
        track_id="trk_01",
        sha256=sha,
        source_type=SourceType.YOUTUBE,
        source_tier=SourceTier.LOSSY_STREAM,
        needs_apollo=True,
        codec="opus",
        container_ext="webm",
        sample_rate_hz=48000,
        channels=2,
        spectral_cutoff_hz=16500.0,
        integrated_lufs=-10.0,
        true_peak_dbtp=0.5,
        raw_path="raw/trk_01.webm",
        decoded_path="decoded/trk_01.wav",
        spectrogram_path=f"cache/{sha}/spectrogram.png",
    )
    state = ProjectState(
        project_name=name,
        tracks={
            "trk_01": TrackRecord(
                track_id="trk_01",
                status=TrackStatus.READY,
                meta=meta,
                audit=audit,
                analysis_sha256=sha,
            )
        },
        mix_plan_path=f"{projects_dir.name}/{name}/mix_plan.json",
        last_export=ExportManifest(
            project_name=name,
            profile=MasteringProfile.PA_CLUB,
            integrated_lufs=-10.0,
            true_peak_dbtp=-1.0,
            pa_wav_path=f"{projects_dir.name}/{name}/exports/set_final_pa.wav",
            archive_flac_path=f"{projects_dir.name}/{name}/exports/set_final_archive.flac",
            cue_path=f"{projects_dir.name}/{name}/exports/set_final.cue",
            tracklist_path=f"{projects_dir.name}/{name}/exports/tracklist.txt",
        ),
    )
    save_project(paths.project_json, state)

    plan = MixPlan(
        project_name=name,
        track_order=["trk_01"],
        transitions=[
            TransitionSpec(
                index=0,
                track_a_id="trk_01",
                track_b_id="trk_01",
                base_transition=BaseTransitionType.BASS_SWAP,
                cue_out_bar=16,
                cue_in_bar=1,
                target_bpm=138.0,
            )
        ],
    )
    atomic_write_json(paths.mix_plan_json, plan)

    # Populate representative directories
    (paths.raw_dir / "trk_01.webm").write_bytes(b"RAW_AUDIO_BYTES")
    (paths.decoded_dir / "trk_01.wav").write_bytes(b"DECODED_FLOAT32_BYTES" * 10)
    (paths.samples_dir / "airhorn.wav").write_bytes(b"SAMPLE_WAV_BYTES")
    paths.cache_for(sha).mkdir(parents=True, exist_ok=True)
    (paths.cache_for(sha) / "audit.json").write_text('{"ok": true}\n', encoding="utf-8")
    (paths.cache_for(sha) / "spectrogram.png").write_bytes(b"PNG_DATA")
    (paths.cache_for(sha) / "apollo.wav").write_bytes(b"APOLLO_WAV_BYTES" * 10)
    (paths.stems_dir_for(sha)).mkdir(parents=True, exist_ok=True)
    (paths.stems_dir_for(sha) / "vocals.wav").write_bytes(b"VOCALS_STEM_BYTES" * 10)
    (paths.analysis_dir_for(sha)).mkdir(parents=True, exist_ok=True)
    (paths.analysis_dir_for(sha) / "dossier.json").write_text('{"bpm": 138}\n', encoding="utf-8")
    (paths.previews_dir / "noi_01_02.wav").write_bytes(b"PREVIEW_WAV_BYTES" * 10)
    (paths.exports_dir / "set_final_pa.wav").write_bytes(b"EXPORT_WAV_BYTES" * 20)
    # Junk file that should never be packed
    (paths.root / ".project.json.abc.tmp").write_bytes(b"TEMP")
    return paths


def test_export_modes_filter_expected_files(tmp_path: Path) -> None:
    src_projects = tmp_path / "projects"
    paths = _build_sample_project(src_projects, "club_set")

    est = estimate_archive_sizes(paths.root, "club_set")
    assert est.modes["lite"]["total_bytes"] < est.modes["working"]["total_bytes"]
    assert est.modes["working"]["total_bytes"] < est.modes["full"]["total_bytes"]

    lite_zip = tmp_path / "club_set_lite.dijay.zip"
    m_lite = export_project_archive(paths.root, lite_zip, mode="lite")
    assert m_lite.mode == "lite"
    with zipfile.ZipFile(lite_zip, "r") as zf:
        names = set(zf.namelist())
        assert ARCHIVE_MANIFEST_NAME in names
        assert "club_set/project.json" in names
        assert "club_set/mix_plan.json" in names
        assert "club_set/raw/trk_01.webm" in names
        assert "club_set/samples/airhorn.wav" in names
        assert any(n.endswith("/analysis/dossier.json") for n in names)
        assert any(n.endswith("/spectrogram.png") for n in names)
        assert not any("/decoded/" in n for n in names)
        assert not any("/stems/" in n for n in names)
        assert not any(n.endswith("/apollo.wav") for n in names)
        assert not any("/previews/" in n for n in names)
        assert not any("/exports/" in n for n in names)
        assert not any(n.endswith(".tmp") for n in names)

    working_zip = tmp_path / "club_set_working.dijay.zip"
    export_project_archive(paths.root, working_zip, mode="working")
    with zipfile.ZipFile(working_zip, "r") as zf:
        names = set(zf.namelist())
        assert "club_set/decoded/trk_01.wav" in names
        assert any("/stems/vocals.wav" in n for n in names)
        assert any(n.endswith("/apollo.wav") for n in names)
        assert not any("/previews/" in n for n in names)
        assert not any("/exports/" in n for n in names)

    full_zip = tmp_path / "club_set_full.dijay.zip"
    export_project_archive(paths.root, full_zip, mode="full")
    with zipfile.ZipFile(full_zip, "r") as zf:
        names = set(zf.namelist())
        assert "club_set/previews/noi_01_02.wav" in names
        assert "club_set/exports/set_final_pa.wav" in names


def test_import_roundtrip_renames_and_rewrites_paths(tmp_path: Path) -> None:
    src_projects = tmp_path / "projects"
    paths = _build_sample_project(src_projects, "orig_set")
    archive = tmp_path / "orig_set_full.dijay.zip"
    export_project_archive(paths.root, archive, mode="full")

    dst_projects = tmp_path / "other_machine" / "projects"
    result = import_project_archive(archive, dst_projects, target_project_name="copied_set")
    assert result.project_name == "copied_set"
    assert result.source_project_name == "orig_set"
    assert result.mode == "full"

    imported_paths = ProjectPaths(root=dst_projects / "copied_set")
    state = load_project(imported_paths.project_json)
    assert state.project_name == "copied_set"
    assert state.mix_plan_path == "projects/copied_set/mix_plan.json"
    assert state.last_export is not None
    assert state.last_export.project_name == "copied_set"
    assert state.last_export.pa_wav_path == "projects/copied_set/exports/set_final_pa.wav"

    plan = MixPlan.model_validate_json(imported_paths.mix_plan_json.read_text(encoding="utf-8"))
    assert plan.project_name == "copied_set"
    assert (imported_paths.raw_dir / "trk_01.webm").read_bytes() == b"RAW_AUDIO_BYTES"
    assert (imported_paths.samples_dir / "airhorn.wav").read_bytes() == b"SAMPLE_WAV_BYTES"

    # Conflict without overwrite/auto_rename
    with pytest.raises(ArchiveConflictError):
        import_project_archive(archive, dst_projects, target_project_name="copied_set")

    # Auto-rename when target name not forced
    res_auto = import_project_archive(archive, dst_projects, auto_rename=True)
    assert res_auto.project_name == "orig_set"
    res_auto_2 = import_project_archive(archive, dst_projects, auto_rename=True)
    assert res_auto_2.project_name == "orig_set_2"


def test_import_rejects_zip_slip_and_missing_project_json(tmp_path: Path) -> None:
    dst_projects = tmp_path / "dst"

    slip_zip = tmp_path / "slip.zip"
    with zipfile.ZipFile(slip_zip, "w") as zf:
        zf.writestr("../escape.txt", "boom")
        zf.writestr("ok/project.json", "{}")
    with pytest.raises(ArchiveError):
        import_project_archive(slip_zip, dst_projects)

    symlink_zip = tmp_path / "symlink.zip"
    with zipfile.ZipFile(symlink_zip, "w") as zf:
        info = zipfile.ZipInfo("ok/evil_link")
        info.create_system = 3
        info.external_attr = 0o120777 << 16
        zf.writestr(info, "/etc/passwd")
        zf.writestr("ok/project.json", "{}")
    with pytest.raises(ArchiveError):
        import_project_archive(symlink_zip, dst_projects)

    empty_zip = tmp_path / "empty.zip"
    with zipfile.ZipFile(empty_zip, "w") as zf:
        zf.writestr("readme.txt", "not a project")
    with pytest.raises(ArchiveError):
        import_project_archive(empty_zip, dst_projects)

    bad_file = tmp_path / "not_a_zip.zip"
    bad_file.write_bytes(b"NOT_A_ZIP_ARCHIVE")
    with pytest.raises(ArchiveError):
        import_project_archive(bad_file, dst_projects)


def test_api_export_estimate_and_import_endpoints(tmp_path: Path) -> None:
    projects_dir = tmp_path / "projects"
    _build_sample_project(projects_dir, "api_set")
    app = create_app(open_browser=False, projects_dir=projects_dir)

    with TestClient(app) as client:
        est_resp = client.get("/api/projects/api_set/archive/estimate")
        assert est_resp.status_code == 200
        est_data = est_resp.json()
        assert est_data["project_name"] == "api_set"
        assert set(est_data["modes"].keys()) == {"lite", "working", "full"}

        exp_resp = client.get("/api/projects/api_set/archive/export?mode=lite")
        assert exp_resp.status_code == 200
        assert "application/zip" in exp_resp.headers["content-type"]
        assert "api_set_lite.dijay.zip" in exp_resp.headers["content-disposition"]
        zip_bytes = exp_resp.content

        # Async export job with WebSocket progress -> immediate download
        job_resp = client.post("/api/projects/api_set/archive/export/jobs?mode=lite")
        assert job_resp.status_code == 202
        job_data = job_resp.json()
        job_id = job_data["job_id"]
        with client.websocket_connect(job_data["ws_url"]) as ws:
            events = []
            while True:
                ev = ws.receive_json()
                events.append(ev)
                if ev.get("status") in {"completed", "failed"}:
                    break
        assert events[-1]["status"] == "completed"
        dl_resp = client.get(f"/api/projects/api_set/archive/export/jobs/{job_id}/download")
        assert dl_resp.status_code == 200
        assert "application/zip" in dl_resp.headers["content-type"]
        assert len(dl_resp.content) > 0

        # Conflict when importing with same name
        conflict_resp = client.post(
            "/api/projects/import",
            files={"file": ("api_set_lite.dijay.zip", zip_bytes, "application/zip")},
        )
        assert conflict_resp.status_code == 409

        # Auto-rename succeeds
        ok_resp = client.post(
            "/api/projects/import",
            files={"file": ("api_set_lite.dijay.zip", zip_bytes, "application/zip")},
            data={"auto_rename": "true"},
        )
        assert ok_resp.status_code == 201
        payload = ok_resp.json()
        assert payload["import"]["project_name"] == "api_set_2"
        assert payload["project"]["project_name"] == "api_set_2"


def test_cli_export_and_import_commands(tmp_path: Path) -> None:
    src_dir = tmp_path / "src_projects"
    dst_dir = tmp_path / "dst_projects"
    _build_sample_project(src_dir, "cli_set")
    out_zip = tmp_path / "cli_set.dijay.zip"

    runner = CliRunner()
    exp_res = runner.invoke(
        cli_app,
        ["export", "cli_set", "--mode", "lite", "--output", str(out_zip), "--projects-dir", str(src_dir)],
    )
    assert exp_res.exit_code == 0, exp_res.output
    assert out_zip.is_file()

    imp_res = runner.invoke(
        cli_app,
        ["import", str(out_zip), "--name", "cli_restored", "--projects-dir", str(dst_dir)],
    )
    assert imp_res.exit_code == 0, imp_res.output
    restored_pj = dst_dir / "cli_restored" / "project.json"
    assert restored_pj.is_file()
    data = json.loads(restored_pj.read_text(encoding="utf-8"))
    assert data["project_name"] == "cli_restored"


def test_normalize_local_archive_path_and_import_progress(tmp_path: Path) -> None:
    from dijay.archive import normalize_local_archive_path

    src_projects = tmp_path / "src_projects"
    dst_projects = tmp_path / "dst_projects"
    paths = _build_sample_project(src_projects, "prog_set")
    archive = tmp_path / "prog_set.dijay.zip"
    export_project_archive(paths.root, archive, mode="lite")

    assert normalize_local_archive_path(f'  "{archive}"  ') == archive
    assert normalize_local_archive_path(f"'{archive}'") == archive
    with pytest.raises(ArchiveError):
        normalize_local_archive_path("   ")

    events: list[tuple[int, int, int, int, str]] = []
    res = import_project_archive(
        archive,
        dst_projects,
        progress_callback=lambda df, tf, db, tb, rel: events.append((df, tf, db, tb, rel)),
    )
    assert res.project_name == "prog_set"
    assert events
    assert events[-1][0] == events[-1][1]
    assert events[-1][2] == events[-1][3]


def test_api_local_import_and_job_endpoints(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import dijay.api.routes.projects as projects_route
    from dijay.archive import NativePickerUnavailableError

    projects_dir = tmp_path / "projects"
    _build_sample_project(projects_dir, "local_src")
    archive = tmp_path / "local_src_lite.dijay.zip"
    export_project_archive(projects_dir / "local_src", archive, mode="lite")

    app = create_app(open_browser=False, projects_dir=projects_dir)
    with TestClient(app) as client:
        # Mocked native picker: success, cancel, unavailable
        monkeypatch.setattr(projects_route, "pick_archive_file_native", lambda: archive)
        pick_ok = client.post("/api/projects/archive/pick-local")
        assert pick_ok.status_code == 200
        pick_data = pick_ok.json()
        assert pick_data["cancelled"] is False
        assert pick_data["path"] == str(archive)
        assert pick_data["file_name"] == archive.name
        assert pick_data["size_bytes"] == archive.stat().st_size

        monkeypatch.setattr(projects_route, "pick_archive_file_native", lambda: None)
        pick_cancel = client.post("/api/projects/archive/pick-local")
        assert pick_cancel.status_code == 200
        assert pick_cancel.json()["cancelled"] is True

        def _raise_unavail() -> None:
            raise NativePickerUnavailableError("headless")

        monkeypatch.setattr(projects_route, "pick_archive_file_native", _raise_unavail)
        pick_unavail = client.post("/api/projects/archive/pick-local")
        assert pick_unavail.status_code == 501

        # Missing file / non-zip errors
        assert (
            client.post("/api/projects/import-local", json={"archive_path": str(tmp_path / "nope.zip")}).status_code
            == 404
        )
        txt_file = tmp_path / "not_zip.txt"
        txt_file.write_text("hi", encoding="utf-8")
        assert (
            client.post("/api/projects/import-local", json={"archive_path": str(txt_file)}).status_code
            == 400
        )

        # Sync local import with surrounding quotes (Windows "Copy as path" style)
        sync_resp = client.post(
            "/api/projects/import-local",
            json={"archive_path": f'"{archive}"', "auto_rename": True},
        )
        assert sync_resp.status_code == 201
        sync_payload = sync_resp.json()
        assert sync_payload["import"]["project_name"] == "local_src_2"
        assert sync_payload["project"]["project_name"] == "local_src_2"

        # Async local import job with WebSocket progress
        job_resp = client.post(
            "/api/projects/import-local/jobs",
            json={"archive_path": str(archive), "project_name": "local_job_set"},
        )
        assert job_resp.status_code == 202
        job_data = job_resp.json()
        with client.websocket_connect(job_data["ws_url"]) as ws:
            events = []
            while True:
                ev = ws.receive_json()
                events.append(ev)
                if ev.get("status") in {"completed", "failed"}:
                    break
        assert events[-1]["status"] == "completed"
        assert events[-1]["result"]["import"]["project_name"] == "local_job_set"
        assert (projects_dir / "local_job_set" / "project.json").is_file()


def test_pick_archive_file_native_cross_platform(monkeypatch: pytest.MonkeyPatch) -> None:
    import subprocess
    import dijay.archive as archive_mod

    calls: list[list[str]] = []

    def _fake_run(cmd, **kwargs):
        calls.append(cmd)
        return subprocess.CompletedProcess(cmd, 0, stdout="/tmp/demo.dijay.zip\n", stderr="")

    monkeypatch.setattr(archive_mod.subprocess, "run", _fake_run)
    monkeypatch.setattr(archive_mod.shutil, "which", lambda name: f"/usr/bin/{name}")

    # macOS (osascript)
    monkeypatch.setattr(archive_mod.platform, "system", lambda: "Darwin")
    assert archive_mod.pick_archive_file_native() == Path("/tmp/demo.dijay.zip")
    assert calls[-1][0] == "osascript"

    # Windows (PowerShell OpenFileDialog)
    monkeypatch.setattr(archive_mod.platform, "system", lambda: "Windows")
    assert archive_mod.pick_archive_file_native() == Path("/tmp/demo.dijay.zip")
    assert "powershell" in calls[-1][0]
    assert "-STA" in calls[-1]
    assert "OpenFileDialog" in calls[-1][-1]

    # Linux (zenity)
    monkeypatch.setattr(archive_mod.platform, "system", lambda: "Linux")
    monkeypatch.setenv("DISPLAY", ":0")
    assert archive_mod.pick_archive_file_native() == Path("/tmp/demo.dijay.zip")
    assert calls[-1][0] == "zenity"
