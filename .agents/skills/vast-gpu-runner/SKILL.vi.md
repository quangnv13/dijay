---
name: vast-gpu-runner
description: >-
  Manages cost-safe Vast.ai cloud GPU batch runs for Stage 2 AI processing
  (Apollo Universal, BS-RoFormer + htdemucs_ft, allin1, Essentia, faster-whisper).
---

# Vast.ai GPU Runner — Tự Động Thuê & Chạy Batch AI Tiết Kiệm

> **Ngôn ngữ:** [English (SKILL.md)](SKILL.md) | **Tiếng Việt**

Tính năng tự động thuê GPU chỉ hỗ trợ **trên Vast.ai** thông qua biến môi trường `$VAST_KEY` của người dùng (tuyệt đối không hardcode key). Với các máy chủ GPU thuê ngoài từ nhà cung cấp khác (**Thuê GPU ngoài (SSH)**), kết nối trực tiếp bằng lệnh SSH do người dùng cung cấp.

---

## Tiêu Chí Bắt Buộc Khi Chọn Instance (Vast.ai Auto-Provision)
Khi tạo instance Vast.ai mới bằng `$VAST_KEY`:
- **GPU:** Tự động chọn GPU CUDA **rẻ nhất & ổn định nhất** đáp ứng tốt tác vụ âm thanh AI (đủ VRAM cho Apollo + BS-RoFormer/Demucs, thường ≥ 12–16 GB VRAM như RTX 3060/3080/3090/4060 Ti/4070/4080/4090/A4000/L4 — **KHÔNG bắt buộc RTX 3090**).
- **Template:** PyTorch CUDA 12.x devel (`pytorch/pytorch:2.5.1-cuda12.4-cudnn9-devel` hoặc tương đương).
- **Ổ cứng:** ~40–50 GB SSD/NVMe I/O ổn định.
- **Mạng & Độ tin cậy:** Độ tin cậy cao (`≥ 0.98`) và băng thông tốt (`≥ 500–1000 Mbps`).

## Quy Trình Thực Thi
1. **Thuê & Cài đặt:**
   - Tìm offer trên Vast.ai bằng `$VAST_KEY`, chọn GPU rẻ và ổn định đáp ứng tiêu chí trên, tạo instance và chờ SSH sẵn sàng.
   - Chạy `worker/setup_vast.sh` trên instance để tạo `/venv/dijay` (Python 3.11 + PyTorch CUDA 12.4 qua `uv`) và tải trọng số model.
2. **Đồng bộ & Chạy Batch:**
   - Chạy `uv run dijay enhance <project> --mode vast_ssh ...` (hoặc `rsync` các file WAV `float32` đã giải mã lên instance và chạy `worker/gpu_batch.py`).
   - Lưu ý: ổ cứng trên Vast.ai là overlay tạm thời.
3. **Kéo Cache Về Máy Local & Kiểm Tra:**
   - `rsync` toàn bộ `cache/` đã tạo (Apollo WAVs, 4 stems, cấu trúc `allin1`, harmony `Essentia`, lyrics `faster-whisper`, `dossier.json`) về `./projects/<project>/cache/` trong thư mục repo.
   - Xác nhận mọi track cần xử lý đều đã có `dossier.json` và đủ 4 stems ở máy local trước khi dọn dẹp.
4. **DỌN DẸP CHI PHÍ (BẮT BUỘC):**
   - Ngay khi xác minh cache local toàn vẹn và không còn batch GPU nào cần chạy, **lập tức `destroy` instance Vast.ai** để tránh phát sinh phí nhàn rỗi/lưu trữ.
   - Kiểm tra lại trạng thái đã xóa và báo cáo tổng số bài đã xử lý + xác nhận đã `destroy` cho người dùng.
