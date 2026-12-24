"""Pytest configuration, isolation fixtures, opaque-box harnesses, and audio/artifact oracles."""

from __future__ import annotations

from dataclasses import dataclass
import importlib.util
import json
import math
import os
from pathlib import Path
import re
import selectors
import shutil
import socket
import struct
import subprocess
import sys
import time
from typing import Any, Callable
import urllib.error
import urllib.request

import pytest

_E2E_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _E2E_DIR.parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tests.e2e import synth_audio  # noqa: E402

try:
    import numpy as np  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    np = None  # type: ignore[assignment]

try:
    import soundfile as sf  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    sf = None  # type: ignore[assignment]

try:
    from scipy import signal as sp_signal  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    sp_signal = None  # type: ignore[assignment]

try:
    import pyloudnorm as pyln  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    pyln = None  # type: ignore[assignment]

try:
    import httpx  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]


# ---------------------------------------------------------------------------
# Pytest Marker Registration & Strict Policy Helpers
# ---------------------------------------------------------------------------

def pytest_configure(config: pytest.Config) -> None:
    config.addinivalue_line("markers", "e2e: All opaque-box end-to-end tests under tests/e2e/")
    config.addinivalue_line("markers", "tier1: Tier 1 happy-path feature coverage tests")
    config.addinivalue_line("markers", "tier2: Tier 2 boundary, negative, and safety-guard tests")
    config.addinivalue_line("markers", "tier3: Tier 3 pairwise cross-feature interaction tests")
    config.addinivalue_line("markers", "tier4: Tier 4 full multi-stage real-world scenarios")
    config.addinivalue_line("markers", "network: Tests requiring live network, YouTube, or Vast.ai SSH")
    config.addinivalue_line("markers", "gpu_remote: Tests requiring live Vast.ai SSH GPU worker")

    # Hygiene note: large E2E WAV fixtures can exhaust tight /tmp usrquota limits.
    # Recommend passing `--basetemp=<off-tmp-dir>` and `TMPDIR=<off-tmp-dir>` when needed.
    basetemp = getattr(config.option, "basetemp", None)
    effective_tmp = Path(str(basetemp) if basetemp else os.environ.get("TMPDIR", "/tmp"))
    try:
        resolved_tmp = effective_tmp.resolve()
        if resolved_tmp == Path("/tmp") or resolved_tmp.is_relative_to(Path("/tmp")):
            usage = shutil.disk_usage("/tmp")
            if usage.free < 512 * 1024 * 1024:
                sys.stderr.write(
                    "[dijay-e2e] Warning: /tmp free space is below 512 MiB; "
                    "pass --basetemp and TMPDIR outside /tmp to avoid quota errors.\n"
                )
    except OSError:
        pass


def is_strict_e2e() -> bool:
    return os.environ.get("DIJAY_E2E_STRICT", "0").strip() == "1"


def _skip_or_fail_missing(reason: str) -> None:
    if is_strict_e2e():
        pytest.fail(f"[DIJAY_E2E_STRICT=1] {reason}")
    pytest.skip(reason)


# ---------------------------------------------------------------------------
# Path & Environment Isolation Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="session")
def repo_root() -> Path:
    return _REPO_ROOT


@pytest.fixture
def dijay_projects_dir(tmp_path: Path) -> Path:
    p = tmp_path / "projects"
    p.mkdir(parents=True, exist_ok=True)
    return p


@pytest.fixture
def dijay_env(
    dijay_projects_dir: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, str]:
    env = dict(os.environ)
    if env.get("DIJAY_ALLOW_VAST_ENV") != "1":
        for key in list(env):
            if key.startswith("DIJAY_VAST_"):
                env.pop(key, None)
                monkeypatch.delenv(key, raising=False)

    subproc_tmp = tmp_path / "subproc_tmp"
    subproc_tmp.mkdir(parents=True, exist_ok=True)

    overrides = {
        "DIJAY_PROJECTS_DIR": str(dijay_projects_dir),
        "PYTHONUNBUFFERED": "1",
        "PYTHONUTF8": "1",
        "NO_COLOR": "1",
        "TERM": "dumb",
        "DIJAY_OPEN_BROWSER": "0",
        "TMPDIR": str(subproc_tmp),
        "TEMP": str(subproc_tmp),
        "TMP": str(subproc_tmp),
    }
    for k, v in overrides.items():
        env[k] = v
        monkeypatch.setenv(k, v)
    return env


@pytest.fixture
def e2e_env(dijay_env: dict[str, str]) -> dict[str, str]:
    return dijay_env


@pytest.fixture
def isolated_project(dijay_projects_dir: Path, dijay_env: dict[str, str]) -> Path:
    p = dijay_projects_dir / "e2e_set"
    p.mkdir(parents=True, exist_ok=True)
    return p


@pytest.fixture
def synth_project_factory(dijay_projects_dir: Path) -> Callable[..., dict[str, Any]]:
    def _create(
        project_name: str = "synth_pilot",
        specs: list[synth_audio.SyntheticTrackSpec] | None = None,
        include_outlier: bool = False,
    ) -> dict[str, Any]:
        return synth_audio.create_synthetic_project(
            dijay_projects_dir,
            project_name=project_name,
            specs=specs,
            include_outlier=include_outlier,
        )

    return _create


# ---------------------------------------------------------------------------
# Opaque-Box CLI Harness
# ---------------------------------------------------------------------------

def find_dijay_cmd(root: Path | None = None) -> list[str] | None:
    """Resolve `dijay` CLI executable or module entrypoint without importing private code."""
    base = root or _REPO_ROOT
    venv_bin = base / ".venv" / "bin" / "dijay"
    if venv_bin.is_file() and os.access(venv_bin, os.X_OK):
        return [str(venv_bin)]

    which_cmd = shutil.which("dijay")
    if which_cmd:
        return [which_cmd]

    # Check if `dijay.cli` exists on sys.path without executing dijay.__init__
    spec = importlib.util.find_spec("dijay")
    if spec is not None and spec.origin:
        cli_file = Path(spec.origin).parent / "cli.py"
        if cli_file.is_file():
            return [sys.executable, "-m", "dijay.cli"]

    venv_py = base / ".venv" / "bin" / "python"
    if venv_py.is_file() and os.access(venv_py, os.X_OK):
        src_cli = base / "src" / "dijay" / "cli.py"
        if src_cli.is_file():
            return [str(venv_py), "-m", "dijay.cli"]

    return None


def find_worker_cmd(root: Path | None = None) -> list[str] | None:
    """Resolve `dijay-worker` CLI executable or `worker/gpu_batch.py`."""
    base = root or _REPO_ROOT
    venv_bin = base / ".venv" / "bin" / "dijay-worker"
    if venv_bin.is_file() and os.access(venv_bin, os.X_OK):
        return [str(venv_bin)]

    which_cmd = shutil.which("dijay-worker")
    if which_cmd:
        return [which_cmd]

    worker_script = base / "worker" / "gpu_batch.py"
    if worker_script.is_file():
        venv_py = base / ".venv" / "bin" / "python"
        py = str(venv_py) if venv_py.is_file() else sys.executable
        return [py, str(worker_script)]

    return None


def run_dijay_cli(
    args: list[str],
    env: dict[str, str],
    timeout: float = 60.0,
    root: Path | None = None,
) -> subprocess.CompletedProcess[str]:
    """Invoke `dijay` CLI as a subprocess; raises FileNotFoundError if not installed."""
    cmd = find_dijay_cmd(root)
    if cmd is None:
        raise FileNotFoundError("dijay CLI executable/module is not installed")
    return subprocess.run(
        [*cmd, *args],
        env=env,
        cwd=str(root or _REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )


@dataclass
class CLIResult:
    returncode: int
    stdout: str
    stderr: str
    args: list[str]
    elapsed_s: float

    def json(self) -> Any:
        return json.loads(self.stdout)


class DijayCLI:
    def __init__(self, root: Path, env: dict[str, str]) -> None:
        self.root = root
        self.env = env
        self._cached_commands: set[str] | None = None

    def run(
        self,
        args: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout: float = 120.0,
        check: bool = False,
    ) -> CLIResult:
        cmd = find_dijay_cmd(self.root)
        if cmd is None:
            _skip_or_fail_missing("dijay CLI entrypoint not installed yet (M1)")
        t0 = time.monotonic()
        proc = subprocess.run(
            [*cmd, *args],
            env=env or self.env,
            cwd=str(self.root),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        res = CLIResult(
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            args=args,
            elapsed_s=time.monotonic() - t0,
        )
        if res.returncode != 0:
            combined = f"{res.stdout}\n{res.stderr}".lower()
            if "notimplementederror" in combined or "not implemented" in combined:
                _skip_or_fail_missing(f"dijay {' '.join(args)} returned NotImplemented stub")
            if check:
                raise AssertionError(
                    f"Command `dijay {' '.join(args)}` failed (rc={res.returncode}):\n"
                    f"STDOUT:\n{res.stdout}\nSTDERR:\n{res.stderr}"
                )
        return res

    def run_worker(
        self,
        args: list[str],
        *,
        env: dict[str, str] | None = None,
        timeout: float = 120.0,
    ) -> CLIResult:
        cmd = find_worker_cmd(self.root)
        if cmd is None:
            _skip_or_fail_missing("dijay-worker / worker/gpu_batch.py not implemented yet (M2)")
        t0 = time.monotonic()
        proc = subprocess.run(
            [*cmd, *args],
            env=env or self.env,
            cwd=str(self.root),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return CLIResult(
            returncode=proc.returncode,
            stdout=proc.stdout,
            stderr=proc.stderr,
            args=args,
            elapsed_s=time.monotonic() - t0,
        )

    def available_commands(self) -> set[str]:
        if self._cached_commands is not None:
            return self._cached_commands
        if find_dijay_cmd(self.root) is None:
            return set()
        res = self.run(["--help"], timeout=20.0)
        if res.returncode != 0:
            return set()
        cmds: set[str] = set()
        in_commands = False
        for line in res.stdout.splitlines():
            stripped = line.strip()
            if re.match(r"^(Commands|Subcommands)\s*:?$", stripped, re.IGNORECASE) or "Commands" in stripped and stripped.startswith("╭"):
                in_commands = True
                continue
            if in_commands:
                if not stripped or stripped.startswith("╰"):
                    if cmds:
                        in_commands = False
                    continue
                cleaned = stripped.lstrip("│ ").strip()
                m = re.match(r"^([a-z][a-z0-9_-]*)\b", cleaned)
                if m:
                    cmds.add(m.group(1))
        self._cached_commands = cmds
        return cmds

    def require_command(self, cmd: str) -> None:
        if find_dijay_cmd(self.root) is None:
            _skip_or_fail_missing(f"dijay CLI missing while requiring subcommand `{cmd}`")
        cmds = self.available_commands()
        if cmd not in cmds:
            _skip_or_fail_missing(f"dijay subcommand `{cmd}` not implemented yet (available: {sorted(cmds)})")


@pytest.fixture
def dijay_cli(repo_root: Path, dijay_env: dict[str, str]) -> DijayCLI:
    return DijayCLI(repo_root, dijay_env)


# ---------------------------------------------------------------------------
# Opaque-Box MCP Stdio Harness
# ---------------------------------------------------------------------------

def mcp_stdio_params(env: dict[str, str], root: Path | None = None) -> dict[str, Any]:
    """Return stdio process parameters for `dijay-mcp` (or `python -m dijay.mcp.server`)."""
    base = root or _REPO_ROOT
    venv_mcp = base / ".venv" / "bin" / "dijay-mcp"
    if venv_mcp.is_file() and os.access(venv_mcp, os.X_OK):
        return {"command": str(venv_mcp), "args": [], "env": dict(env)}

    which_mcp = shutil.which("dijay-mcp")
    if which_mcp:
        return {"command": which_mcp, "args": [], "env": dict(env)}

    venv_py = base / ".venv" / "bin" / "python"
    py = str(venv_py) if venv_py.is_file() else sys.executable
    return {"command": py, "args": ["-m", "dijay.mcp.server"], "env": dict(env)}


@dataclass
class MCPResult:
    is_error: bool
    text: str
    data: Any = None


class DijayMCPClient:
    """Synchronous JSON-RPC 2.0 stdio client for `dijay-mcp`."""

    def __init__(self, params: dict[str, Any], timeout: float = 30.0) -> None:
        self.params = params
        self.timeout = timeout
        self._proc: subprocess.Popen[str] | None = None
        self._req_id = 0

    def __enter__(self) -> DijayMCPClient:
        cmd = [self.params["command"], *self.params.get("args", [])]
        # Verify server module exists if invoked as `python -m dijay.mcp.server`
        if len(cmd) >= 3 and cmd[1] == "-m" and cmd[2] == "dijay.mcp.server":
            mcp_file = _REPO_ROOT / "src" / "dijay" / "mcp" / "server.py"
            if not mcp_file.is_file() and importlib.util.find_spec("dijay") is None:
                _skip_or_fail_missing("dijay-mcp server not implemented yet (M3)")

        self._proc = subprocess.Popen(
            cmd,
            env=self.params.get("env"),
            cwd=str(_REPO_ROOT),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        init_resp = self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "dijay-e2e", "version": "0.1.0"},
            },
        )
        if "error" in init_resp:
            raise RuntimeError(f"MCP initialize error: {init_resp['error']}")
        self._notify("notifications/initialized", {})
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is not None:
            try:
                if self._proc.stdin:
                    self._proc.stdin.close()
                self._proc.terminate()
                self._proc.wait(timeout=3.0)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None

    def _notify(self, method: str, params: dict[str, Any]) -> None:
        assert self._proc is not None and self._proc.stdin is not None
        payload = json.dumps({"jsonrpc": "2.0", "method": method, "params": params})
        self._proc.stdin.write(payload + "\n")
        self._proc.stdin.flush()

    def _rpc(self, method: str, params: dict[str, Any]) -> dict[str, Any]:
        assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
        self._req_id += 1
        req_id = self._req_id
        payload = json.dumps({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params})
        self._proc.stdin.write(payload + "\n")
        self._proc.stdin.flush()

        sel = selectors.DefaultSelector()
        sel.register(self._proc.stdout, selectors.EVENT_READ)
        deadline = time.monotonic() + self.timeout
        try:
            while time.monotonic() < deadline:
                remaining = max(0.05, deadline - time.monotonic())
                events = sel.select(timeout=remaining)
                if not events:
                    break
                line = self._proc.stdout.readline()
                if not line:
                    stderr_out = self._proc.stderr.read() if self._proc.stderr else ""
                    if "No module named" in stderr_out or "not implemented" in stderr_out.lower():
                        _skip_or_fail_missing(f"dijay-mcp unavailable: {stderr_out.strip()}")
                    raise RuntimeError(f"MCP server closed stdout unexpectedly. STDERR: {stderr_out}")
                line = line.strip()
                if not line:
                    continue
                msg = json.loads(line)
                if msg.get("id") == req_id:
                    return msg
        finally:
            sel.close()
        raise TimeoutError(f"Timed out waiting for MCP response to {method}")

    def list_tools(self) -> dict[str, Any]:
        resp = self._rpc("tools/list", {})
        if "error" in resp:
            raise RuntimeError(f"tools/list failed: {resp['error']}")
        tools = resp.get("result", {}).get("tools", [])
        return {t["name"]: t for t in tools}

    def require_tool(self, name: str) -> dict[str, Any]:
        tools = self.list_tools()
        if name not in tools:
            _skip_or_fail_missing(f"MCP tool `{name}` not implemented yet (available: {sorted(tools)})")
        return tools[name]

    def call_tool(self, name: str, arguments: dict[str, Any]) -> MCPResult:
        resp = self._rpc("tools/call", {"name": name, "arguments": arguments})
        if "error" in resp:
            return MCPResult(is_error=True, text=json.dumps(resp["error"]), data=resp["error"])
        result = resp.get("result", {})
        is_err = bool(result.get("isError", False))
        contents = result.get("content", [])
        texts = [c.get("text", "") for c in contents if isinstance(c, dict) and c.get("type") == "text"]
        text = "\n".join(texts)
        parsed = result.get("structuredContent")
        if parsed is None and text:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                parsed = text
        return MCPResult(is_error=is_err, text=text, data=parsed)


@pytest.fixture
def dijay_mcp_client(dijay_env: dict[str, str]):
    params = mcp_stdio_params(dijay_env)
    with DijayMCPClient(params) as client:
        yield client


# ---------------------------------------------------------------------------
# Opaque-Box Live FastAPI Server Harness
# ---------------------------------------------------------------------------

def find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


@dataclass
class HTTPResp:
    status_code: int
    headers: dict[str, str]
    body: bytes

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")

    def json(self) -> Any:
        return json.loads(self.text)


class DijayLiveServer:
    def __init__(self, root: Path, env: dict[str, str], startup_timeout: float = 15.0) -> None:
        self.root = root
        self.env = env
        self.startup_timeout = startup_timeout
        self.port = find_free_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self._proc: subprocess.Popen[str] | None = None
        self._openapi: dict[str, Any] | None = None

    def __enter__(self) -> DijayLiveServer:
        cmd = find_dijay_cmd(self.root)
        if cmd is None:
            _skip_or_fail_missing("dijay CLI not installed yet for `dijay serve` (M6)")
        cli = DijayCLI(self.root, self.env)
        cli.require_command("serve")

        self._proc = subprocess.Popen(
            [*cmd, "serve", "--host", "127.0.0.1", "--port", str(self.port)],
            env=self.env,
            cwd=str(self.root),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        deadline = time.monotonic() + self.startup_timeout
        last_err = ""
        while time.monotonic() < deadline:
            if self._proc.poll() is not None:
                out = self._proc.stdout.read() if self._proc.stdout else ""
                err = self._proc.stderr.read() if self._proc.stderr else ""
                if "not implemented" in (out + err).lower():
                    _skip_or_fail_missing("`dijay serve` returned NotImplemented stub (M6)")
                raise RuntimeError(f"`dijay serve` exited early ({self._proc.returncode}):\n{out}\n{err}")
            for probe in ("/openapi.json", "/health", "/"):
                try:
                    resp = self.request("GET", probe, timeout=1.0)
                    if resp.status_code < 500:
                        return self
                except Exception as exc:
                    last_err = str(exc)
            time.sleep(0.15)
        raise TimeoutError(f"`dijay serve` did not become ready within {self.startup_timeout}s: {last_err}")

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self._proc is not None:
            try:
                self._proc.terminate()
                self._proc.wait(timeout=5.0)
            except Exception:
                self._proc.kill()
            finally:
                self._proc = None

    def request(
        self,
        method: str,
        path: str,
        *,
        headers: dict[str, str] | None = None,
        json_body: Any = None,
        data: bytes | None = None,
        timeout: float = 15.0,
    ) -> HTTPResp:
        url = f"{self.base_url}{path}"
        if httpx is not None:
            with httpx.Client(timeout=timeout) as client:
                r = client.request(method, url, headers=headers, json=json_body, content=data)
                return HTTPResp(
                    status_code=r.status_code,
                    headers={k.lower(): v for k, v in r.headers.items()},
                    body=r.content,
                )
        req_headers = dict(headers or {})
        payload = data
        if json_body is not None:
            payload = json.dumps(json_body).encode("utf-8")
            req_headers.setdefault("Content-Type", "application/json")
        req = urllib.request.Request(url, data=payload, headers=req_headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return HTTPResp(
                    status_code=resp.status,
                    headers={k.lower(): v for k, v in resp.headers.items()},
                    body=resp.read(),
                )
        except urllib.error.HTTPError as err:
            return HTTPResp(
                status_code=err.code,
                headers={k.lower(): v for k, v in err.headers.items()},
                body=err.read(),
            )

    def openapi_paths(self) -> set[str]:
        if self._openapi is None:
            r = self.request("GET", "/openapi.json")
            if r.status_code == 200:
                self._openapi = r.json()
            else:
                self._openapi = {}
        return set(self._openapi.get("paths", {}).keys())

    def require_route(self, method: str, path: str) -> None:
        if self._openapi is None:
            self.openapi_paths()
        paths = self._openapi.get("paths", {}) if self._openapi else {}
        if path not in paths or method.lower() not in paths[path]:
            _skip_or_fail_missing(f"API route `{method.upper()} {path}` not implemented yet (M6)")

    def fetch_range(self, path: str, start: int, end: int) -> HTTPResp:
        return self.request("GET", path, headers={"Range": f"bytes={start}-{end}"})

    def ws_collect_events(self, ws_path: str, timeout: float = 15.0) -> list[dict[str, Any] | str]:
        try:
            import asyncio
            import websockets  # type: ignore[import-not-found]
        except ImportError:
            _skip_or_fail_missing("`websockets` package not installed for WebSocket test")

        ws_url = f"ws://127.0.0.1:{self.port}{ws_path}"

        async def _collect() -> list[dict[str, Any] | str]:
            events: list[dict[str, Any] | str] = []
            async with websockets.connect(ws_url, open_timeout=timeout) as ws:
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    try:
                        msg = await asyncio.wait_for(ws.recv(), timeout=max(0.2, deadline - time.monotonic()))
                    except asyncio.TimeoutError:
                        break
                    except Exception:
                        break
                    if isinstance(msg, bytes):
                        msg = msg.decode("utf-8", errors="replace")
                    try:
                        events.append(json.loads(msg))
                    except json.JSONDecodeError:
                        events.append(msg)
            return events

        return asyncio.run(_collect())


@pytest.fixture
def dijay_api_server(repo_root: Path, dijay_env: dict[str, str]):
    with DijayLiveServer(repo_root, dijay_env) as srv:
        yield srv


# ---------------------------------------------------------------------------
# Opaque-Box Audio & Artifact Oracles (with stdlib / ffprobe fallbacks)
# ---------------------------------------------------------------------------

def probe_audio(path: Path | str) -> dict[str, Any]:
    return synth_audio.ffprobe_json(path)


def read_wav_f32(path: Path | str) -> tuple[Any, int, str]:
    """Return (stereo_2xn_float32, sample_rate, subtype_label)."""
    p = Path(path)
    if sf is not None:
        data, sr = sf.read(str(p), dtype="float32", always_2d=True)
        info = sf.info(str(p))
        return data.T.copy(), int(sr), str(info.subtype)
    info = synth_audio.inspect_wav_header(p)
    buf, sr = synth_audio.read_wav_f32(p)
    fmt = info.effective_format if info.effective_format is not None else info.audio_format
    subtype = "FLOAT" if fmt == 3 and info.bits_per_sample == 32 else f"PCM_{info.bits_per_sample}"
    return buf, sr, subtype


def measure_lufs_dbtp(path: Path | str) -> tuple[float, float]:
    """Measure (integrated_lufs, true_peak_dbtp) using pyloudnorm+scipy or ffmpeg ebur128 fallback."""
    p = Path(path)
    if pyln is not None and np is not None and sp_signal is not None:
        buf, sr, _ = read_wav_f32(p)
        if not np.all(np.isfinite(buf)):
            raise ValueError(f"Audio buffer contains NaN or Inf samples: {p}")
        meter = pyln.Meter(sr)
        lufs = float(meter.integrated_loudness(buf.T.astype(np.float64)))
        upsampled = sp_signal.resample_poly(buf.astype(np.float64), up=4, down=1, axis=1)
        if not np.all(np.isfinite(upsampled)):
            raise ValueError(f"4x oversampled buffer contains NaN or Inf samples: {p}")
        peak = float(np.max(np.abs(upsampled)))
        dbtp = 20.0 * math.log10(peak) if peak > 0.0 else float("-inf")
        if math.isnan(lufs) or lufs == float("inf") or math.isnan(dbtp) or dbtp == float("inf"):
            raise ValueError(f"Non-finite/invalid LUFS/dBTP ({lufs}, {dbtp}) for: {p}")
        return lufs, dbtp

    if synth_audio.has_ffmpeg():
        if p.suffix.lower() == ".wav":
            buf, _, _ = read_wav_f32(p)
            assert_no_nan_inf(buf)
        proc = subprocess.run(
            ["ffmpeg", "-nostats", "-i", str(p), "-af", "ebur128=peak=true", "-f", "null", "-"],
            capture_output=True,
            text=True,
            check=False,
        )
        text = proc.stderr + "\n" + proc.stdout
        m_i = re.findall(r"I:\s*(-?\d+(?:\.\d+)?|-?inf|nan)\s*LUFS", text, re.IGNORECASE)
        m_tp = re.findall(r"(?:Peak|True peak):\s*(-?\d+(?:\.\d+)?|-?inf|nan)\s*dBFS", text, re.IGNORECASE)
        if m_i and m_tp:
            lufs_val = float(m_i[-1])
            dbtp_val = float(m_tp[-1])
            if lufs_val == float("-inf") and dbtp_val == float("-inf"):
                return lufs_val, dbtp_val
            if not (math.isfinite(lufs_val) and math.isfinite(dbtp_val)):
                raise ValueError(f"Non-finite ffmpeg ebur128 measurement ({lufs_val}, {dbtp_val}) for: {p}")
            return lufs_val, dbtp_val

    raise RuntimeError("Neither pyloudnorm+scipy nor ffmpeg ebur128 is available to measure LUFS/dBTP")


def band_energy_db(audio: Any, sr: int, f_lo: float, f_hi: float) -> float:
    """Measure relative band energy in dB (10 * log10(band_power / total_power)) or absolute band dBFS."""
    n = synth_audio.buffer_num_frames(audio)
    if n == 0:
        return float("-inf")
    ratio = synth_audio.band_energy_ratio(audio, f_lo, f_hi, sample_rate=sr)
    _, rms_db = synth_audio.measure_peak_rms_dbfs(audio, sample_rate=sr)
    if ratio <= 0.0 or math.isinf(rms_db):
        return float("-inf")
    return rms_db + 10.0 * math.log10(ratio)


def assert_no_nan_inf(audio: Any) -> None:
    if np is not None and isinstance(audio, np.ndarray):
        if not np.all(np.isfinite(audio)):
            raise AssertionError("Audio buffer contains NaN or Inf samples")
        return
    n = synth_audio.buffer_num_frames(audio)
    for ch in (0, 1):
        arr = audio[ch]
        for i in range(n):
            if not math.isfinite(float(arr[i])):
                raise AssertionError(f"Audio buffer contains NaN/Inf at ch={ch}, sample={i}")


def max_boundary_discontinuity(audio: Any, boundary_sample: int, window: int = 64) -> float:
    """Measure max absolute sample-to-sample jump across [boundary_sample - window, boundary_sample + window]."""
    n = synth_audio.buffer_num_frames(audio)
    lo = max(1, boundary_sample - window)
    hi = min(n, boundary_sample + window)
    if hi <= lo:
        return 0.0
    if np is not None and isinstance(audio, np.ndarray):
        diffs = np.abs(np.diff(audio[:, lo - 1 : hi], axis=1))
        return float(np.max(diffs)) if diffs.size else 0.0
    max_jump = 0.0
    for ch in (0, 1):
        arr = audio[ch]
        for i in range(lo, hi):
            d = abs(float(arr[i]) - float(arr[i - 1]))
            if d > max_jump:
                max_jump = d
    return max_jump


def detect_click_times(audio: Any, sr: int, threshold: float = 0.2) -> list[float]:
    """Return timestamps (sec) where per-channel sample-to-sample step exceeds `threshold`."""
    n = synth_audio.buffer_num_frames(audio)
    if n < 2:
        return []
    if np is not None and isinstance(audio, np.ndarray):
        arr = np.atleast_2d(audio)
        max_step = np.max(np.abs(np.diff(arr, axis=1)), axis=0)
        idxs = np.where(max_step > threshold)[0]
        return [float((i + 1) / sr) for i in idxs]
    l_arr, r_arr = audio[0], audio[1]
    hits: list[float] = []
    prev_l = float(l_arr[0])
    prev_r = float(r_arr[0])
    for i in range(1, n):
        cur_l = float(l_arr[i])
        cur_r = float(r_arr[i])
        if max(abs(cur_l - prev_l), abs(cur_r - prev_r)) > threshold:
            hits.append(i / float(sr))
        prev_l, prev_r = cur_l, cur_r
    return hits


def max_beat_offset_ms(audio: Any, sr: int, expected_times: list[float]) -> float:
    if not expected_times:
        raise ValueError("expected_times must be non-empty")
    offsets = synth_audio.detect_impulse_peaks_ms(audio, expected_times, sample_rate=sr)
    return max(abs(o) for o in offsets)


def read_png_size(path: Path | str) -> tuple[int, int]:
    raw = Path(path).read_bytes()
    if len(raw) < 24 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a valid PNG file: {path}")
    ihdr_len, ihdr_tag = struct.unpack_from(">I4s", raw, 8)
    if ihdr_tag != b"IHDR" or ihdr_len < 13:
        raise ValueError(f"Missing/invalid IHDR chunk in PNG: {path}")
    width, height = struct.unpack_from(">II", raw, 16)
    return int(width), int(height)


def parse_cue_file(path: Path | str) -> list[dict[str, Any]]:
    text = Path(path).read_text(encoding="utf-8")
    tracks: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    for raw_line in text.splitlines():
        line = raw_line.strip()
        m_trk = re.match(r'^TRACK\s+(\d+)\s+AUDIO$', line, re.IGNORECASE)
        if m_trk:
            current = {"track": int(m_trk.group(1)), "title": None, "performer": None, "start_sec": None}
            tracks.append(current)
            continue
        if current is None:
            continue
        m_title = re.match(r'^TITLE\s+"(.*)"$', line, re.IGNORECASE)
        if m_title:
            current["title"] = m_title.group(1)
            continue
        m_perf = re.match(r'^PERFORMER\s+"(.*)"$', line, re.IGNORECASE)
        if m_perf:
            current["performer"] = m_perf.group(1)
            continue
        m_idx = re.match(r'^INDEX\s+01\s+(\d+):(\d+):(\d+)$', line, re.IGNORECASE)
        if m_idx:
            mm, ss, ff = int(m_idx.group(1)), int(m_idx.group(2)), int(m_idx.group(3))
            current["start_sec"] = mm * 60.0 + ss + ff / 75.0
    return tracks


def parse_tracklist_file(path: Path | str) -> list[dict[str, Any]]:
    text = Path(path).read_text(encoding="utf-8")
    entries: list[dict[str, Any]] = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        m = re.match(r'^\[?(?:(\d+):)?(\d{1,2}):(\d{2})\]?\s*[-–—]?\s*(.+)$', line)
        if m:
            hh = int(m.group(1) or 0)
            mm = int(m.group(2))
            ss = int(m.group(3))
            entries.append({"start_sec": hh * 3600.0 + mm * 60.0 + ss, "label": m.group(4).strip()})
    return entries
