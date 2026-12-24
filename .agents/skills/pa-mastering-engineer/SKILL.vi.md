---
name: pa-mastering-engineer
description: >-
  Guides final full-set rendering, PA/Club vs Streaming/Video mastering, Matchering 2.0
  reference mastering, loudness/true-peak verification, and A/B ear checks.
---

# PA Mastering Engineer — Xuất Bản Chuẩn Dàn Loa Hội Trường & Streaming

> **Ngôn ngữ:** [English (SKILL.md)](SKILL.md) | **Tiếng Việt**

Khi người dùng đã nghe thử và ưng ý các đoạn preview mối nối, chạy bước render toàn set 1 lần duy nhất và chuỗi mastering hoàn chỉnh.

---

## Danh Sách Kiểm Tra Trước Khi Master
1. Xác nhận `mix_plan.json` đã chốt (gồm tham số của 17 `fx_overlays` và `sampler_events` đồng bộ nhịp) và các mối nối chính đều đạt Auto-QC (`previews/noi_XX_YY_qc.json`).
2. Nếu `sampler_events` có dùng file `.wav` tùy chỉnh, kiểm tra qua `dijay_list_samples(project)` để chắc chắn mọi `wav_path` đều nằm trong `projects/<project>/samples/`. *(Lưu ý: `dijay_render_master` và trang Export trên Web Studio tự phát hiện timestamp mới của `samples/*.wav` và render lại `mix_unmastered_f32.wav` kèm căn chỉnh pre-flush trước khi master.)*
3. Xác nhận **Mastering Profile** với người dùng nếu chưa chỉ định:
   - **`pa_club` (mặc định — hiển thị "PA Club" trên UI):** `-10.0 LUFS`, trần `-1.0 dBTP` — sub-bass uy lực (40–60 Hz), kick gọn (90–110 Hz), giảm chói dải trung-cao (2.5–4.5 kHz) để đánh căng trên dàn loa đám cưới/club mà không gắt tai.
   - **`youtube` (hiển thị "Đăng Video / Streaming" trên Web Studio):** `-14.0 LUFS`, trần `-1.0 dBTP` — đạt chuẩn loudness trên các nền tảng phát video/streaming, tránh bị ép giảm âm lượng tự động mà vẫn giữ độ động.
4. **Bài mẫu tham chiếu tùy chọn (`Matchering 2.0`)**: Nếu người dùng có một bản WAV Vinahouse master chuẩn làm mẫu, truyền `reference="/path/to/ref.wav"` và mức `blend` vừa phải (`0.4`–`0.6`) để học cân bằng âm sắc mà không bị bóp nghẹt dải động.

---

## Thực Thi
- Qua MCP: gọi `dijay_render_master(project, profile="pa_club", ab=True, reference=..., blend=...)` (tự động re-render `mix_unmastered_f32.wav` nếu thiếu hoặc cũ — kể cả sau khi đổi `samples/*.wav` — rồi master và đóng gói xuất file).
- Qua CLI:
  ```bash
  uv run dijay render <project>
  uv run dijay master <project> --profile pa_club --ab
  ```

## Kiểm Định & Nghe So Sánh A/B
1. Kiểm tra `exports/export_manifest.json` và xác nhận:
   - True Peak `≤ -0.9 dBTP` (không clipping, kể cả tại cú nổ Beat-1 của `impact_downlifter` và đỉnh của `airhorn`/`siren`/`reverse_cymbal_crash`).
   - Integrated LUFS nằm trong khoảng `±0.5 LU` so với mục tiêu (`-10.0` cho `pa_club`, `-14.0` cho `youtube`).
   - Đầy đủ file đầu ra: `set_final_pa.wav` (16-bit 44.1 kHz cắm USB/CDJ/mixer), `set_final_archive.flac` (24-bit), `set_final.cue`, và `tracklist.txt`.
2. Mời người dùng nghe trên **Trình So Sánh A/B** của Web Studio (hoặc `ab_pre_master_12lufs.wav` vs `ab_post_master_12lufs.wav` — cả hai đều đã cân bằng ở mức `-12 LUFS` để đánh giá công bằng độ trong trẻo, lực bass, độ êm tai và headroom mà không bị đánh lừa bởi âm lượng).
