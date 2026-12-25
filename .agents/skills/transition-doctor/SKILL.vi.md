---
name: transition-doctor
description: >-
  Diagnoses and fixes individual DJ transition issues based on user listening
  feedback ("đè lời", "hụt lực", "cắt sớm", "ngang tai", "chưa gắt") or
  Automated Transition QC failures.
---

# Transition Doctor — Chẩn Đoán & Sửa Mối Nối Theo Tai Nghe + Auto-QC

> **Ngôn ngữ:** [English (SKILL.md)](SKILL.md) | **Tiếng Việt**

Khi người dùng nghe thử `noi_XX_YY.wav` (hoặc trên Web Studio) và cảm thấy mối nối chưa ổn, hãy chuyển hóa **phản hồi theo tai nghe** của họ thành **can thiệp âm nhạc & DSP chính xác**, kiểm tra lại bằng Auto-QC + biểu đồ, rồi re-render preview trong vài giây.

---

## Vòng Lặp Chẩn Đoán

1. **Kiểm Tra Hiện Trạng & QC:**
   - Gọi `dijay_qc_transition(project, index)` (hoặc đọc `previews/noi_XX_YY_qc.json`).
   - Đọc ảnh `transition_plot.png` bằng `read_file` để quan sát trực quan Bass A vs Bass B, Vocal A vs Vocal B và Total Energy xuyên suốt vùng chuyển.
   - Đọc `dijay_get_track_dossier` của Bài A và Bài B để tìm các điểm cue sạch lân cận và câu hát, đồng thời kiểm tra `dijay_list_samples(project)` nếu có dùng sampler `.wav`.
2. **Ánh Xạ Cảm Nhận Tai Nghe → Sửa Chữa Chính Xác:**

| Người Dùng Nói (Theo Tai Nghe) | Nguyên Nhân Thường Gặp | Cách Sửa Cụ Thể qua `dijay_update_transition` / `dijay_set_sampler_events` |
| :--- | :--- | :--- |
| **"Bị đè lời / rối giọng"** | Vocal A và Vocal B gối lên nhau | Dịch `cue_out_shift_bars` (`-4` hoặc `+4`) hoặc `cue_in_shift_bars` (`+4`/`+8`) vào đoạn nhạc nền; hoặc chuyển sang `virtual_extended_mix` + `vocal_echo_out` / `long_dub_echo` (`mode: "vocals"`). |
| **"Bị ù / đục bass"** | `bass_clash_db` quá cao hoặc gối bass chậm | Đảm bảo `base_transition` là `bass_swap` hoặc `drop_cut`; thêm `filter_sweep` (`direction: "hpf_up"`) hoặc `long_dub_echo` (HPF bậc 6 ≥ 260 Hz). Lưu ý: `flanger_phaser`, `bitcrush`, `impact_downlifter` tự giữ sạch phần bass swap của bài A. |
| **"Bị hụt lực / tụt mood"** | `energy_dip_db` quá sâu (vào intro trống hoặc ra sau khi trống đã tắt) | Kéo `cue_out_bar` sớm hơn về đoạn còn trống, hoặc đẩy `cue_in_bar` tiến tới (`+8` hoặc `+16`) vào thẳng kick/drop bài B; thêm `riser_build`, `pitch_riser`, `pitched_snare_roll`, hoặc `impact_downlifter`. |
| **"Thiếu cao trào / build chưa đủ dài / Drop chưa nổ"** | Đoạn dựng trước Drop quá ngắn hoặc phẳng | Tăng `transition_bars` lên `16` hoặc `32`; ghép `drop_cut` với `pitch_riser` (`bars: 8` hoặc `16`, `mode: "hybrid"`) hoặc `pitched_snare_roll`, cộng thêm `impact_downlifter` (Beat 1) và/hoặc sampler `reverse_cymbal_crash` (`anchor: "swap"`, `beat_offset: 0.0`). |
| **"Đứt đuôi quá nhanh / chuyển xong bị trống"** | Bài A cắt khô trước khi nhịp bài B kịp vào guồng | Thêm `long_dub_echo` (`tail_beats: 12.0`, `feedback: 0.78–0.82`, `delay_beats: 0.75`) để đuôi bài A ngân theo nhịp qua intro bài B. |
| **"Muốn đóng băng câu cuối rồi thả Drop khô gọn"** | Cần giữ mảng ngân vocal/synth treo trước cú nổ Beat 1 | Dùng `drop_cut` + `echo_freeze` (`target: "vocals"` hoặc `"both"`, `freeze_beats: 4.0–8.0`, `feedback: 0.90`). *(QC cho phép `energy_dip_db <= 12.0 dB` với `echo_freeze`.)* |
| **"Nghe ngang tai / chọi tông"** | Gối nhau quá lâu trên cặp có `camelot_distance >= 3` | Rút ngắn `transition_bars` còn `4` hoặc `8`; đổi từ `bass_swap` sang `drop_cut` kèm `loop_roll`, `echo_freeze`, `scratch_tone_play`, `backspin`, hoặc `vinyl_brake`. |
| **"Cắt sớm / hụt điệp khúc"** | `cue_out_bar` cắt trước khi câu hook bài A hát xong | Tăng `cue_out_shift_bars` thêm `+4` hoặc `+8` (khớp đúng ranh giới phrase trong dossier). |
| **"Vào chậm / intro dài quá"** | `cue_in_bar` bắt đầu ngay bar 1 của đoạn intro rỗng dài | Tăng `cue_in_shift_bars` thêm `+8` hoặc `+16` để vào thẳng đoạn trống/drop. |
| **"Chuyển hiền quá, muốn gắt/cháy/chơi màu hơn"** | Đang dùng `bass_swap` + filter nhẹ | Nâng cấp lên `drop_cut` + `loop_roll` + `pitched_snare_roll`, `bass_swap` + `trans_gate`, `flanger_phaser` (`mode: "jet"`), `bitcrush` (`sweep: true`), hoặc `scratch_tone_play` (`mode: "transform"` / `"combo"`). |
| **"Chuyển gắt quá, muốn mượt/phiêu hơn"** | Cắt đột ngột (`sharp_cut`/`instant` hoặc `fast_slam`/`slam` trên cặp hợp tông) hoặc dùng FX gây sốc mạnh | Đổi sang `bass_swap` (16 bars) hoặc `drop_to_breakdown` + `reverb_wash` / `long_dub_echo` / `spiral_out` / `vocal_echo_out`, đồng thời chỉnh fader sang `crossfader_curve: "smooth_cosine"` hoặc `"equal_power"` với `crossfader_speed: "medium"` hoặc `"slow"` (hoặc đặt lại `"auto"`). |
| **"Mất đoạn mở đầu bài B / vào bị hụt chữ đầu"** | `track_b_entry_mode` đang là `"transition_start"` (tắt tiếng nửa đầu `[0, swap_sample)`), hoặc `cue_in_bar=1` bỏ qua đoạn `0.00s..downbeats[0]` | Đặt `track_b_entry_mode: "start_zero_at_swap"` (giữ trọn đoạn dạo `0.00s..downbeats[0]` tại `swap_sample`) hoặc `"cue_in_at_swap"` (vào đúng `cue_in_bar` tại `swap_sample`). Ghép với `drop_to_breakdown` (`smooth_cosine` / `medium`) hoặc `drop_cut` (`fast_slam` / `slam`). |
| **"Kéo fader lề mề / tụt lực / bài A còn dính sau phách 1"** | `crossfader_speed` đang là `"slow"` hoặc `crossfader_curve: "linear"` trên `drop_cut` hoặc cặp chọi tông | Chuyển `drop_cut` sang `crossfader_curve: "sharp_cut"` + `crossfader_speed: "instant"` (hoặc `fast_slam` + `slam`), hoặc rút gọn `bass_swap` bằng `crossfader_curve: "fast_slam"`, `crossfader_speed: "fast"`, `crossfader_beats: 2.0`. |
| **"Lỗi QC: `Energy dip` / `im lặng sau swap_sample` ở chế độ `at_swap`"** | Bài A tụt lực quá sâu trước `swap_sample` (`slow`+`linear`, brake dài) hoặc bài B bị im lặng/gần EOF sau `swap_sample` | Tránh dùng `slow`+`linear` cho `drop_cut`, rút ngắn `vinyl_brake`/`backspin`, kiểm tra `cue_in_bar` không sát cuối bài, và dùng `"start_zero_at_swap"` (thay vì `"cue_in_at_swap"`) khi bar 1 là intro acoustic/vocal `0.00s` không có kick rõ. |
| **"Sampler bị to / sai nhịp / lấn ca sĩ"** | `gain_db`, `beat_offset` hoặc `pitch_semitones` chưa chuẩn | Chỉnh `sampler_events` qua `dijay_update_transition(..., sampler_events=...)` hoặc `dijay_set_sampler_events`: giảm `gain_db` (`-8.0` đến `-12.0`), snap `beat_offset` theo `snap_subdivision: 0.25` tránh đoạn vocal dày, hoặc chỉnh `pitch_semitones`. |

3. **Áp Dụng, Re-Render & Kiểm Định:**
   - Gọi `dijay_update_transition(project, index, ...)` (hoặc `dijay_set_mix_plan(project, plan)` / `dijay_set_sampler_events(project, ...)`).
   - Gọi `dijay_render_preview(project, index, run_qc=True)`.
   - Xác nhận QC đạt (`passed == true`, `true_peak_dbtp <= 0.0`, `beat_offset_ms < 5.0`, `bass_clash_db <= -12.0`, `vocal_clash_score <= 0.30`). Ngưỡng `energy_dip_db` **tự thích ứng theo chế độ**: `transition_start` dùng `<= 6.0 dB` (hoặc `<= 12.0 dB` cho `drop_to_breakdown` / `vinyl_brake` / `backspin` / `echo_freeze` / `scratch_tone_play`); `cue_in_at_swap` kiểm tra sụt năng lượng bài A trước swap `<= dip_limit`, chống im lặng sau swap (`<= 3.0 dB` suy hao), `beat_offset_ms < 5.0` và trần toàn vùng `<= 18.0 dB`; `start_zero_at_swap` kiểm tra beatgrid bài A (miễn trừ phần intro `0.00s` chưa có kick của bài B), kiểm tra sụt năng lượng trước swap + chống im lặng sau swap, và đặt trần toàn vùng `<= 24.0 dB`. Nếu chưa đạt, chỉnh thêm 1 vòng nữa trước khi trả lời.
4. **Phản Hồi Ngắn Gọn:**
   - Báo cho người dùng trong 2–3 câu những gì đã chỉnh (ví dụ: *"Đã dịch Cue In +8 bar để vào thẳng đoạn trống, đổi sang Drop Cut + Loop Roll 8 bar"*) và mời họ bấm Play trên Web Studio để nghe so sánh.
