# `dijay` Vast.ai GPU Worker Runbook

> **Language:** **English** | [Tiếng Việt (README.vi.md)](README.vi.md)

Operational guide for running Stage 2/3A AI workloads (Apollo Universal, 4-stem separation, `allin1` beatgrid/structure, and `faster-whisper` word-level lyrics) on a Vast.ai GPU instance (e.g., RTX 3090).

---

## 1. Cost-Control Policy: Two-Tier Lifecycle (`stop` vs `destroy`)

Follow the two-tier Vast.ai cost policy aligned with `AGENTS.md` §0:

1. **`stop` (`PUT .../instances/<INSTANCE_ID>/` with `{"state": "stopped"}`):**
   - Use **only** when pausing briefly *between* active GPU batches in the same session.
   - Stopping pauses GPU compute billing while preserving `/venv/dijay`, `/workspace/models/` (including `/workspace/models/apollo/`), and Hugging Face caches, though idle disk/storage charges still accrue.
2. **`destroy` (`DELETE https://console.vast.ai/api/v0/instances/<INSTANCE_ID>/` with `Authorization: Bearer $VAST_KEY`):**
   - **Mandatory** as soon as batch AI finishes, `projects/<project>/cache/` is verified synced to local disk, and no GPU work remains.
   - Destroying eliminates all ongoing idle disk/storage billing.
3. **Fresh provisioning criteria for future GPU runs (`AGENTS.md` §0):**
   - **GPU:** RTX 3090 (24 GB VRAM)
   - **Template:** PyTorch CUDA 12.4
   - **Disk:** ~50 GB NVMe SSD (`> 1500 MB/s`)
   - **Network:** `> 1000 Mbps` (≥ 1 Gbps)
   - After provisioning a new instance, run `worker/setup_vast.sh` to install `/venv/dijay` and model weights, run the batch, sync `projects/<project>/cache/` back to local disk, and `destroy` the instance when done.
4. **No hardcoded credentials or SSH endpoints:**
   - Authenticate API calls via `$VAST_KEY` from your shell environment (`Authorization: Bearer $VAST_KEY`). Never commit `$VAST_KEY`, instance IDs, SSH hosts, ports, or private key paths to repo files.
   - After starting or provisioning an instance, always query the current SSH host and port dynamically because mapped ports/IPs can change across restarts.

### Vast.ai Lifecycle Commands (`$VAST_KEY`)

1. **List instances & query current SSH host/port:**
   ```bash
   curl -sS https://console.vast.ai/api/v1/instances/ \
     -H "Authorization: Bearer $VAST_KEY" \
     -H "Accept: application/json" | jq '.instances[] | {id, gpu_name, actual_status, cur_state, public_ipaddr, ssh_host, ssh_port, port_22: .ports["22/tcp"][0].HostPort}'
   ```
   - Direct public SSH uses `public_ipaddr` and `ports["22/tcp"][0].HostPort` (e.g., `-p <HOST_PORT> root@<PUBLIC_IP>`), or proxy SSH uses `ssh_host` and `ssh_port`.

2. **Start instance when GPU work is needed:**
   ```bash
   curl -sS -X PUT "https://console.vast.ai/api/v0/instances/<INSTANCE_ID>/" \
     -H "Authorization: Bearer $VAST_KEY" \
     -H "Content-Type: application/json" \
     -d '{"state": "running"}'
   ```
   Wait until `actual_status == "running"`, then re-run step 1 to get the active SSH host/port.

3. **Stop instance when pausing briefly between active batches in the same session:**
   ```bash
   curl -sS -X PUT "https://console.vast.ai/api/v0/instances/<INSTANCE_ID>/" \
     -H "Authorization: Bearer $VAST_KEY" \
     -H "Content-Type: application/json" \
     -d '{"state": "stopped"}'
   ```
   Poll step 1 until `actual_status` transitions to `"stopped"` or `"exited"`.

4. **Destroy instance once batch AI finishes, local cache is verified, and no GPU work remains (mandatory):**
   ```bash
   curl -sS -X DELETE "https://console.vast.ai/api/v0/instances/<INSTANCE_ID>/" \
     -H "Authorization: Bearer $VAST_KEY"
   ```
   Re-run step 1 (`GET /api/v1/instances/`) to confirm `<INSTANCE_ID>` is no longer listed.

---

## 2. One-Time Instance Setup (`worker/setup_vast.sh`)

`worker/setup_vast.sh` is idempotent and targets CUDA 12.4 + Python 3.11 on Ampere (`sm_86`, RTX 3090):

- Creates `/venv/dijay` (`Python 3.11`) via `uv`.
- Installs `torch==2.5.1+cu124`, `torchaudio==2.5.1+cu124`, `natten==0.17.4+torch250cu124`, `madmom`, `allin1`, `demucs`, `audio-separator[gpu]`, `faster-whisper`, and `onnxruntime-gpu==1.22.0`.
- Installs `dijay` editable (`--no-deps`) if `$DIJAY_VAST_WORKDIR/pyproject.toml` is synced.
- Downloads `apollo_model_uni.ckpt` and `config_apollo_uni.yaml` into `/workspace/models/apollo/`.
- Pre-warms `model_bs_roformer_ep_317_sdr_12.9755.ckpt`, `htdemucs_ft`, `allin1` (`harmonix-all`), and `faster-whisper` (`large-v3-turbo`) unless `--skip-warm` (or `DIJAY_SKIP_WARM=1`) is passed.

Run on the Vast.ai instance (after syncing `worker/` or the repo to `/workspace/dijay_worker`):

```bash
ssh -p <HOST_PORT> root@<PUBLIC_IP> "cd /workspace/dijay_worker && bash worker/setup_vast.sh"
```

Optional environment overrides: `DIJAY_VENV_DIR` (`/venv/dijay`), `DIJAY_VAST_WORKDIR` (`/workspace/dijay_worker`), `DIJAY_MODELS_DIR` (`/workspace/models`), `HF_HOME` (`/workspace/.hf_home`), `DIJAY_SKIP_WARM` (`0`).

---

## 3. Running Batch AI (`dijay enhance` & `worker/gpu_batch.py`)

### Recommended: Local Orchestration (`dijay enhance --mode vast_ssh`)

Configure target SSH dynamically via CLI flags or `DIJAY_VAST_*` environment variables:

```bash
export DIJAY_VAST_HOST="<PUBLIC_IP>"
export DIJAY_VAST_PORT="<HOST_PORT>"
export DIJAY_VAST_USER="root"
# Optional: export DIJAY_VAST_KEY="$HOME/.ssh/id_ed25519"

uv run dijay enhance <project_name> --mode vast_ssh --preset pro_hybrid
```

Or pass flags directly:

```bash
uv run dijay enhance <project_name> \
  --mode vast_ssh \
  --preset pro_hybrid \
  --vast-host <PUBLIC_IP> \
  --vast-port <HOST_PORT> \
  --vast-user root
```

What `dijay enhance --mode vast_ssh` (`src/dijay/ai/remote_gpu.py`) executes:
1. Checks local `projects/<project>/cache/<sha256>/` for existing artifacts; builds `manifest.json` only for uncached tracks.
2. Uploads `worker/`, `src/dijay/`, `pyproject.toml`, uncached `decoded/*.wav`, and `manifest.json` to `$DIJAY_VAST_WORKDIR` via `rsync` (with `tar|ssh` + `scp` fallback).
3. Runs `/venv/dijay/bin/python -m dijay.ai.worker_cli process-batch` on the GPU instance (delegating to `worker/gpu_batch.py`).
4. Syncs `cache/<sha256>/` (`apollo.wav`, `stems/*.wav`, `analysis/structure.json`, `analysis/lyrics.json`) back to local `projects/<project>/cache/` while preserving local `audit.json` and `spectrogram.png` (`batch_summary.json` is written on the worker in `cache/batch_summary.json`).
5. **Clean up the Vast.ai instance immediately afterward:** use `stop` (`PUT`) only if pausing briefly between active batches in the same session; otherwise verify local `projects/<project>/cache/` and **`destroy` (`DELETE`)** the instance using the command above to prevent idle storage billing.

### Direct Worker Execution (`worker/gpu_batch.py`)

On the GPU instance (or locally for debugging with `--device cpu`):

```bash
/venv/dijay/bin/python worker/gpu_batch.py process-batch \
  --manifest /workspace/dijay_worker/projects/<project>/manifest.json \
  --output-dir /workspace/dijay_worker/projects/<project>/cache \
  --preset pro_hybrid \
  --device auto
```

Key flags:
- `--preset`: `pro_hybrid` (BS-RoFormer vocals + `htdemucs_ft` drums/bass/other) or `fast_demucs` (`htdemucs_ft` 4-stem).
- `--force-apollo`: run Apollo Universal even on `lossless_verified` / `high_320_verified` tracks.
- `--device`: `auto` (default, selects `cuda` if available), `cuda`, or `cpu`.
- `--force`: recompute outputs ignoring existing cache.
