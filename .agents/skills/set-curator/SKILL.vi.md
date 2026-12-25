---
name: set-curator
description: >-
  Curates tracklists, handles audio ingest/forensic audit warnings (clipping,
  fake 320, Apollo restoration), evaluates R3 BPM outliers, and shapes the
  overall setlist vibe for Vinahouse/Vietmix nonstop sets.
---

# Set Curator — Tuyển Nhạc, Kiểm Định Nguồn & Thiết Kế Mạch Cảm Xúc

> **Ngôn ngữ:** [English (SKILL.md)](SKILL.md) | **Tiếng Việt**

Trước khi đạo diễn các mối nối, một DJ giỏi luôn đảm bảo kho nhạc (crate) sạch sẽ, đồng nhất về tempo/cảm xúc và được sắp xếp có chủ đích.

---

## 1. Kiểm Định Chất Lượng & Phân Loại Nguồn Nhạc
Khi nhập nhạc (`uv run dijay add <project> <urls_or_files>`) hoặc kiểm tra `dijay_list_tracks`:
- **Tuyệt đối không nén lại audio lossy** (giữ nguyên luồng tải gốc hoặc file lossless local, không chuyển trung gian sang MP3).
- Gắn cờ và giải thích rõ ràng các cảnh báo cho người dùng bằng ngôn ngữ dễ hiểu:
  - `lossy_stream` / `FAKE_WAV` / `FAKE_320`: Khuyên chạy phục hồi Stage 2 **Apollo Universal AI** (qua GPU cloud nếu batch ≥ 3 bài).
  - `CLIP` (`true_peak > +2 dBTP` hoặc bị hard clipping): Xác nhận đã giải mã `float32` headroom `-4 dBTP`; gợi ý `--soft-declip` nếu nghe vẫn có tiếng rè.
  - `detected_external_download_links` (mô tả chứa link Drive/MediaFire/Hypeddit): Chỉ ra cho người dùng nếu họ muốn tự tải bản WAV gốc.
- Lưu ý: các link không hợp lệ/không hỗ trợ sẽ trả về thông báo chung `"Source not supported"` (`"Nguồn không được hỗ trợ"`).

## 2. Xử Lý Bài Lạc BPM (Bộ Lọc R3)
Trong một set **Peak-Time Party** liên tục (Vietmix 128–132 → Vinahouse 134–142 BPM):
- Kéo nhịp vượt quá `±6%` sẽ làm nhòe transient trống và méo cao độ (đặc biệt với nguồn lossy, ngưỡng đẹp nhất là `≤ ±3%`).
- **Không bao giờ tự ý bỏ bài yêu thích của người dùng mà không báo trước.** Khi `r3_filter_report.json` gắn cờ một bài lạc nhịp (ví dụ bài Deephouse 118 BPM nằm trong set Vinahouse 140 BPM), hãy đưa ra 3 lựa chọn rõ ràng:
  1. **Loại ra** để dành cho một set chill/warm-up riêng (khuyên dùng cho set quẩy thuần).
  2. **Đặt làm Intro hoặc Outro** kèm điểm cắt chuyển trạng thái (`vinyl_brake` hoặc `reverb_wash`) thay vì beat-match trực tiếp.
  3. **Tìm bản remix Vinahouse/Vietmix** của chính bài đó ở dải 134–140 BPM.

## 3. Định Hình Thứ Tự Setlist Theo Sự Kiện / Tâm Trạng
Hỏi hoặc suy luận mục tiêu của người dùng, rồi sắp xếp `track_order` phù hợp:
- **Không Bắt Buộc Sắp Xếp BPM Từ Thấp Tới Cao (Linh Hoạt Drop Lên/Xuống):** Tuyệt đối **không ép cứng** thứ tự bài phải tăng dần từ BPM thấp lên cao. Có thể cho BPM và năng lượng lên xuống theo từng đợt sóng (ví dụ: mở căng ngay từ đầu → hạ nhịp tạo khoảng thở melodic → đẩy bùng trở lại, hoặc drop lên xuống tùy ý theo yêu cầu của người dùng), miễn là hai bài beat-match kề nhau giữ trong ngưỡng kéo BPM `±6%` (hoặc dùng chuyển nhịp chủ đích như `drop_to_breakdown`, `vinyl_brake`, `echo_freeze`, `reverb_wash` khi cần đổi nhịp mạnh).
- **Quẩy hội trường / Đám cưới (`peak_party`):** Mẫu mặc định mở màn dễ nghe, bắt tai (Vietmix 130–136 BPM) → đẩy lên Vinahouse 138–142 BPM → đặt bài hit quốc dân bùng nổ nhất ở khoảng 75–85% set → kết bằng một câu hook đầy cảm xúc, và có thể chèn các nhịp hạ/nâng BPM giữa set tùy vibe người dùng muốn.
- **Bay đêm / Phòng kín (`harmonic_smooth`):** Ưu tiên chuỗi `camelot_distance` 0–1 và các đoạn blend 16 bar mượt mà thay vì cắt gắt.
- **Demo / Pilot ngắn (3–8 bài):** Ưu tiên các cặp bài hợp tông để ít nhất một nửa số mối nối thể hiện được blend 16 bar êm mượt, kèm 1–2 điểm nhấn sử dụng `drop_cut` / `drop_to_breakdown`.

## 4. Tuyển Chọn DJ One-Shot Sample Tùy Chỉnh (`projects/<project>/samples/`)
Nếu người dùng muốn chèn DJ name tag riêng, câu Hype MC tiếng Việt hoặc kèn/vocal drop tùy chỉnh:
- Đặt hoặc upload file `.wav` (`≤ 50 MB`, mono hoặc stereo, mọi sample rate tiêu chuẩn) vào `projects/<project>/samples/` (hoặc upload qua Web Studio `/api/projects/{project}/samples`).
- Kiểm tra danh sách file bằng `dijay_list_samples(project)` — `dijay` tự động resample và chuẩn hóa headroom về `44100 Hz` stereo `float32` (`-3 dBFS` trước khi nhân gain) khi render.
- Ghi chú rõ file nào gán cho `vocal_drop`, `hype_mc`, hoặc `custom_wav` để `dj-director` đặt đúng vào phách 1 / điểm swap qua `sampler_events`. (Bộ tổng hợp DSP có sẵn luôn chạy được `airhorn`, `reggae_horn`, `siren`, `dub_siren`, `police_siren`, `laser_zap`, `reverse_cymbal_crash`, `vocal_drop`, và `hype_mc` ngay cả khi chưa có file `.wav` riêng.)
