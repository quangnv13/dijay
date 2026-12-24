# `dijay` — Sổ Tay Vận Hành GPU Worker Trên Vast.ai

> **Ngôn ngữ:** [English (README.md)](README.md) | **Tiếng Việt**

Hướng dẫn vận hành các tác vụ AI Stage 2/3A (Apollo Universal, tách 4 stems, beatgrid/cấu trúc `allin1`, và lời bài hát theo từng từ `faster-whisper`) trên GPU instance Vast.ai (ví dụ: RTX 3090).

---

## 1. Chính Sách Kiểm Soát Chi Phí: Vòng Đời 2 Tầng (`stop` vs `destroy`)

Tuân thủ chính sách chi phí Vast.ai theo `AGENTS.vi.md` và `DEVELOPMENT.vi.md`:

1. **`stop` (`PUT .../instances/<INSTANCE_ID>/` với `{"state": "stopped"}`):**
   - **Chỉ** dùng khi tạm nghỉ ngắn *giữa các đợt chạy GPU liên tiếp* trong cùng một phiên làm việc.
   - Lệnh `stop` tạm ngưng tính tiền GPU compute nhưng giữ lại `/venv/dijay`, `/workspace/models/` (gồm `/workspace/models/apollo/`) và cache Hugging Face — tuy nhiên phí lưu trữ ổ cứng khi nhàn rỗi vẫn tiếp tục tính.
2. **`destroy` (`DELETE https://console.vast.ai/api/v0/instances/<INSTANCE_ID>/` với `Authorization: Bearer $VAST_KEY`):**
   - **Bắt buộc** thực hiện ngay sau khi chạy xong batch AI, đã xác nhận `projects/<project>/cache/` được đồng bộ đầy đủ về máy local và không còn tác vụ GPU nào khác.
   - Lệnh `destroy` chấm dứt hoàn toàn mọi chi phí ổ cứng/lưu trữ phát sinh.
3. **Tiêu chí tạo mới instance GPU cho các đợt chạy sau:**
   - **GPU:** Chọn GPU CUDA ổn định, chi phí tối ưu (≥ 12–24 GB VRAM, ví dụ RTX 3060/3090/4090/A4000/L4)
   - **Template:** PyTorch CUDA 12.4
   - **Ổ cứng:** ~40–50 GB NVMe SSD tốc độ ổn định
   - **Mạng:** `≥ 500–1000 Mbps`
   - Sau khi tạo instance mới, chạy `worker/setup_vast.sh` để cài `/venv/dijay` và trọng số model, chạy batch, kéo `projects/<project>/cache/` về máy local, rồi `destroy` instance ngay khi xong.
4. **Không hardcode khóa bảo mật hay địa chỉ SSH:**
   - Luôn xác thực API bằng biến môi trường `$VAST_KEY` (`Authorization: Bearer $VAST_KEY`). Tuyệt đối không ghi `$VAST_KEY`, instance ID, host SSH, port hay đường dẫn private key vào file trong repo.
   - Sau khi bật hoặc tạo mới instance, luôn truy vấn lại SSH host và port hiện tại vì IP/port ánh xạ có thể thay đổi sau mỗi lần khởi động lại.

### Các Lệnh Quản Lý Vòng Đời Vast.ai (`$VAST_KEY`)

1. **Liệt kê instance & lấy SSH host/port hiện tại:**
   ```bash
   curl -sS https://console.vast.ai/api/v1/instances/ \
     -H "Authorization: Bearer $VAST_KEY" \
     -H "Accept: application/json" | jq '.instances[] | {id, gpu_name, actual_status, cur_state, public_ipaddr, ssh_host, ssh_port, port_22: .ports["22/tcp"][0].HostPort}'
   ```
   - Kết nối SSH trực tiếp dùng `public_ipaddr` và `ports["22/tcp"][0].HostPort` (ví dụ: `-p <HOST_PORT> root@<PUBLIC_IP>`), hoặc dùng proxy SSH với `ssh_host` và `ssh_port`.

2. **Khởi động instance khi cần chạy GPU:**
   ```bash
   curl -sS -X PUT "https://console.vast.ai/api/v0/instances/<INSTANCE_ID>/" \
     -H "Authorization: Bearer $VAST_KEY" \
     -H "Content-Type: application/json" \
     -d '{"state": "running"}'
   ```
   Chờ đến khi `actual_status == "running"`, sau đó chạy lại bước 1 để lấy SSH host/port đang hoạt động.

3. **Tạm dừng instance khi nghỉ ngắn giữa các batch trong cùng phiên:**
   ```bash
   curl -sS -X PUT "https://console.vast.ai/api/v0/instances/<INSTANCE_ID>/" \
     -H "Authorization: Bearer $VAST_KEY" \
     -H "Content-Type: application/json" \
     -d '{"state": "stopped"}'
   ```
   Kiểm tra lại bước 1 đến khi `actual_status` chuyển sang `"stopped"` hoặc `"exited"`.

4. **Xóa hẳn (`destroy`) instance ngay sau khi hoàn tất batch AI & xác nhận cache local (bắt buộc):**
   ```bash
   curl -sS -X DELETE "https://console.vast.ai/api/v0/instances/<INSTANCE_ID>/" \
     -H "Authorization: Bearer $VAST_KEY"
   ```
   Chạy lại bước 1 (`GET /api/v1/instances/`) để xác nhận `<INSTANCE_ID>` không còn tồn tại trong danh sách.

---

## 2. Cài Đặt Môi Trường Một Lần (`worker/setup_vast.sh`)

`worker/setup_vast.sh` chạy idempotent, nhắm tới CUDA 12.4 + Python 3.11:

- Tạo `/venv/dijay` (`Python 3.11`) qua `uv`.
- Cài `torch==2.5.1+cu124`, `torchaudio==2.5.1+cu124`, `natten==0.17.4+torch250cu124`, `madmom`, `allin1`, `demucs`, `audio-separator[gpu]`, `faster-whisper`, và `onnxruntime-gpu==1.22.0`.
- Cài `dijay` ở chế độ editable (`--no-deps`) nếu đã đồng bộ `$DIJAY_VAST_WORKDIR/pyproject.toml`.
- Tải `apollo_model_uni.ckpt` và `config_apollo_uni.yaml` vào `/workspace/models/apollo/`.
- Tải trước (pre-warm) `model_bs_roformer_ep_317_sdr_12.9755.ckpt`, `htdemucs_ft`, `allin1` (`harmonix-all`), và `faster-whisper` (`large-v3-turbo`), trừ khi truyền `--skip-warm` (hoặc `DIJAY_SKIP_WARM=1`).

Chạy trên instance Vast.ai (sau khi đồng bộ `worker/` hoặc toàn repo lên `/workspace/dijay_worker`):

```bash
ssh -p <HOST_PORT> root@<PUBLIC_IP> "cd /workspace/dijay_worker && bash worker/setup_vast.sh"
```

Các biến môi trường tùy chọn: `DIJAY_VENV_DIR` (`/venv/dijay`), `DIJAY_VAST_WORKDIR` (`/workspace/dijay_worker`), `DIJAY_MODELS_DIR` (`/workspace/models`), `HF_HOME` (`/workspace/.hf_home`), `DIJAY_SKIP_WARM` (`0`).

---

## 3. Chạy Batch AI (`dijay enhance` & `worker/gpu_batch.py`)

### Khuyến nghị: Điều phối từ máy Local (`dijay enhance --mode vast_ssh`)

Cấu hình SSH động qua cờ CLI hoặc biến môi trường `DIJAY_VAST_*`:

```bash
export DIJAY_VAST_HOST="<PUBLIC_IP>"
export DIJAY_VAST_PORT="<HOST_PORT>"
export DIJAY_VAST_USER="root"
# Tùy chọn: export DIJAY_VAST_KEY="$HOME/.ssh/id_ed25519"

uv run dijay enhance <project_name> --mode vast_ssh --preset pro_hybrid
```

Hoặc truyền trực tiếp qua cờ CLI:

```bash
uv run dijay enhance <project_name> \
  --mode vast_ssh \
  --preset pro_hybrid \
  --vast-host <PUBLIC_IP> \
  --vast-port <HOST_PORT> \
  --vast-user root
```

Quy trình mà `dijay enhance --mode vast_ssh` (`src/dijay/ai/remote_gpu.py`) thực thi:
1. Kiểm tra `projects/<project>/cache/<sha256>/` trên máy local để xác định cache đã có; chỉ tạo `manifest.json` cho các bài chưa có cache.
2. Upload `worker/`, `src/dijay/`, `pyproject.toml`, các file `decoded/*.wav` chưa cache và `manifest.json` lên `$DIJAY_VAST_WORKDIR` qua `rsync` (có fallback `tar|ssh` + `scp`).
3. Chạy `/venv/dijay/bin/python -m dijay.ai.worker_cli process-batch` trên GPU instance (gọi `worker/gpu_batch.py`).
4. Đồng bộ `cache/<sha256>/` (`apollo.wav`, `stems/*.wav`, `analysis/structure.json`, `analysis/lyrics.json`) về `projects/<project>/cache/` trên máy local mà vẫn giữ nguyên `audit.json` và `spectrogram.png` local (`batch_summary.json` được ghi trên worker tại `cache/batch_summary.json`).
5. **Dọn dẹp instance Vast.ai ngay sau đó:** chỉ dùng `stop` (`PUT`) nếu tạm nghỉ ngắn giữa các batch trong cùng phiên; nếu đã xong, kiểm tra lại `projects/<project>/cache/` trên máy local rồi **`destroy` (`DELETE`)** instance bằng lệnh ở mục 1 để tránh tốn phí lưu trữ.

### Chạy Trực Tiếp Trên Worker (`worker/gpu_batch.py`)

Trên GPU instance (hoặc chạy cục bộ để debug với `--device cpu`):

```bash
/venv/dijay/bin/python worker/gpu_batch.py process-batch \
  --manifest /workspace/dijay_worker/projects/<project>/manifest.json \
  --output-dir /workspace/dijay_worker/projects/<project>/cache \
  --preset pro_hybrid \
  --device auto
```

Các cờ chính:
- `--preset`: `pro_hybrid` (BS-RoFormer tách vocals + `htdemucs_ft` tách drums/bass/other) hoặc `fast_demucs` (`htdemucs_ft` 4-stem).
- `--force-apollo`: chạy Apollo Universal cả trên track `lossless_verified` / `high_320_verified`.
- `--device`: `auto` (mặc định, tự chọn `cuda` nếu có), `cuda`, hoặc `cpu`.
- `--force`: tính toán lại toàn bộ, bỏ qua cache cũ.
