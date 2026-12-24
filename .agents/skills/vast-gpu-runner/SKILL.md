---
name: vast-gpu-runner
description: >-
  Manages cost-safe Vast.ai cloud GPU batch runs for Stage 2 AI processing
  (Apollo Universal restoration, BS-RoFormer + htdemucs_ft 4-stem separation,
  allin1 beatgrid/structure, Essentia key, and faster-whisper Vietnamese lyrics).
  Use when processing new tracks on cloud GPU, auto-provisioning or syncing a Vast.ai
  instance via $VAST_KEY, or cleaning up GPU instances after a batch finishes.
---

# Vast.ai GPU Runner — Cost-Safe Cloud GPU Batch Execution

> **Language:** **English** | [Tiếng Việt (SKILL.vi.md)](SKILL.vi.md)

Auto-provisioning is supported **only on Vast.ai** using the user's `$VAST_KEY` environment variable (never hardcode keys). For manually rented GPUs from any other provider (**External Rented GPU (SSH)**), connect directly via the user-supplied SSH command.

---

## Mandatory Instance Selection Criteria (Vast.ai Auto-Provision)
When provisioning a new Vast.ai instance via `$VAST_KEY`:
- **GPU:** Automatically pick the **cheapest & most stable** CUDA GPU instance suitable for audio AI workloads (sufficient VRAM for Apollo + BS-RoFormer/Demucs, typically ≥ 12–16 GB VRAM such as RTX 3060/3080/3090/4060 Ti/4070/4080/4090/A4000/L4 — **RTX 3090 is NOT mandatory**).
- **Template:** PyTorch CUDA 12.x devel (`pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel` or equivalent).
- **Disk:** ~40–50 GB SSD/NVMe with stable I/O.
- **Network & Reliability:** High reliability score (`≥ 0.98`) and good bandwidth (`≥ 500–1000 Mbps`).

## Execution Runbook
1. **Provision & Setup:**
   - Search Vast.ai offers via `$VAST_KEY`, pick the cheapest stable GPU meeting the criteria above, create the instance, and wait for SSH readiness.
   - Run `worker/setup_vast.sh` on the instance to create `/venv/dijay` (Python 3.11 + PyTorch CUDA 12.4 via `uv`) and download model weights.
2. **Sync & Run Batch:**
   - Use `uv run dijay enhance <project> --mode vast_ssh ...` (or `rsync` decoded `float32` WAVs to the instance and run `worker/gpu_batch.py`).
   - Remember: Vast.ai disk is ephemeral overlay storage.
3. **Pull Cache Back to Local & Verify:**
   - `rsync` all generated `cache/` artifacts (Apollo WAVs, 4 stems, `allin1` structure, Essentia harmony, `faster-whisper` words, `dossier.json`) back to `./projects/<project>/cache/` in the cloned repository root.
   - Verify every expected track has its `dossier.json` and 4 stems locally before cleanup.
4. **MANDATORY COST CLEANUP:**
   - As soon as local cache integrity is verified and no further GPU batch is queued, **immediately `destroy` the Vast.ai instance** so it incurs zero idle/storage charges.
   - Confirm destruction status and report total tracks processed + cleanup confirmation to the user.
