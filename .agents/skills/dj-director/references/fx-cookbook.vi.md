# Sổ Tay FX & Sampler Cho DJ Director (`fx-cookbook.vi.md`)

> **Ngôn ngữ:** [English (fx-cookbook.md)](fx-cookbook.md) | **Tiếng Việt**

Danh mục chính xác **5 `base_transition`**, **`track_b_entry_mode`**, **`crossfader_curve` / `crossfader_speed` / `crossfader_beats`**, **17 `fx_overlays`**, **R3 Beat-Synced One-Shot Sampler (`sampler_events`)** và `params` được hỗ trợ trong `src/dijay/mixer/fx.py`, `src/dijay/mixer/transitions.py`, `src/dijay/mixer/sampler.py` và `src/dijay/models.py`.

---

## 1. Base Transitions (`base_transition`)

| Giá trị | Tính chất âm nhạc | `transition_bars` lý tưởng | Dùng tốt nhất khi |
| :--- | :--- | :--- | :--- |
| `bass_swap` | Chuyển bass chuẩn club; đổi sạch bass trong 1 beat ở điểm giữa | `8` hoặc `16` (tối đa `32`) | Hợp tông (`dist <= 2`), giữ nhịp đều đặn |
| `drop_cut` | Dựng căng thẳng cuối bài A → cắt dứt khoát vào thẳng Drop bài B | `4` hoặc `8` (hoặc `16` với R1 riser dài) | Chọi tông (`dist >= 3`), tạo cú nổ bất ngờ |
| `virtual_extended_mix` | Tổng hợp đoạn trống sạch ở cuối A / đầu B | `8` hoặc `16` | Bản edit vào lời ngay lập tức hoặc kết cụt |
| `vocal_bridge_mashup` | Giữ câu vocal của bài này bay trên nền trống+bass bài kia | `16` | Hợp tông khít (`dist <= 1`) có câu hook bắt tai |
| `drop_to_breakdown` | Rút trống/bass bài A để rơi vào đoạn breakdown êm của bài B | `8` hoặc `16` | Tạo khoảng thở sau 2–3 bài căng; chuyển dải cảm xúc |

---

## 1b. Chế Độ Vào Bài B (`track_b_entry_mode`)

Điều khiển thời điểm bài B cất tiếng và mốc bắt đầu đọc audio của bài B (`TrackBEntryMode` trong `src/dijay/models.py`):

| Giá trị | Hành vi `[0, swap_sample)` | Hành vi `[swap_sample, overlap_n)` | `min_cue_out_bar` bài giữa | Dùng tốt nhất khi |
| :--- | :--- | :--- | :--- | :--- |
| `transition_start` *(mặc định)* | Bài B chạy từ `cue_in_bar` nhưng bị tắt/lọc theo `base_transition` | Tiếp tục liền mạch từ giữa đoạn chuyển sang solo | `cue_in_bar + transition_bars` | Intro trống/bộ gõ 16–32 bar sạch dùng để gối dần dưới bài A |
| `cue_in_at_swap` | **Im lặng tuyệt đối (`0.0`)** — giữ nguyên tại `cue_in_bar` | Vào tròn đầy (`1.0`, cạnh chống click `<= 2 ms`), **mở cả 4 stems** từ `cue_in_bar` | `cue_in_bar + post_swap_bars` | Hook vocal, riff synth, hoặc đoạn `break` mở ngay tại `cue_in_bar` không được phép bị nuốt trước `swap_sample` |
| `start_zero_at_swap` | **Im lặng tuyệt đối (`0.0`)** — giữ nguyên tại `0.00s` | Vào tròn đầy (`1.0`, cạnh chống click `<= 2 ms`), **mở cả 4 stems** từ **`0.00s`** (mẫu `0`), trong khi `cue_in_bar` vẫn hiệu chuẩn BPM | `1 + post_swap_bars` *(tinh chỉnh theo `structures.downbeats` so với `post_swap_in_sec`)* | Bài B có **đoạn dạo mở đầu trước phách 1** (`0.00s..downbeats[0]`) hoặc đoạn break nhẹ ở bar 1 (vd: *Thu Cuối Remix* `0.00s..13.60s`) |

*(Ghi chú: `post_swap_bars = 1 if transition_bars <= 1 else transition_bars - (transition_bars // 2)`. Khi `track_b_entry_mode != "transition_start"`, `qc_transition` kiểm tra chặt sụt năng lượng bài A trước swap + chống im lặng sau swap, đồng thời dùng ngưỡng telemetry toàn vùng `18.0 dB` cho `cue_in_at_swap` và `24.0 dB` cho `start_zero_at_swap`.)*

---

## 1c. Đường Cong & Tốc Độ Crossfader (`crossfader_curve`, `crossfader_speed`, `crossfader_beats`)

Điều khiển hình dạng đường bao và bề rộng cửa sổ gạt crossfader từ bài A sang bài B (`CrossfaderCurve`, `CrossfaderSpeed` trong `src/dijay/models.py`, `crossfader_curves()` trong `src/dijay/mixer/fx.py`, `resolve_crossfader_window()` trong `src/dijay/mixer/transitions.py`):

### Đường Cong Crossfader (`crossfader_curve`)

| Giá trị | Công thức (`t trong [0, 1]`) | Cảm giác âm thanh & cặp bài phù hợp |
| :--- | :--- | :--- |
| `auto` *(mặc định)* | Giữ nguyên đường bao cũ theo `base_transition` nếu `speed == "auto"` và `crossfader_beats is None`; ngược lại suy theo tốc độ | Mặc định tương thích ngược 100% |
| `smooth_cosine` | `in = 0.5 * (1 - cos(pi * t))`, `out = 1 - in` | Đường cong chữ S êm mượt; lý tưởng cho `drop_to_breakdown` và Vietmix giàu cảm xúc |
| `equal_power` | `out = cos(0.5 * pi * t)`, `in = sin(0.5 * pi * t)` (`out^2 + in^2 = 1`) | Giữ đều tổng năng lượng; chuẩn cho `bass_swap` và `virtual_extended_mix` |
| `linear` | `out = 1 - t`, `in = t` | Đường thẳng tuyến tính (`-6 dB` ở giữa); chỉ dùng cho blend nhẹ nhàng |
| `fast_slam` | `w = t^3`; `out = cos(0.5 * pi * w)`, `in = sin(0.5 * pi * w)` | Giữ bài A `> 0.98` qua điểm giữa rồi gạt dốc gắt cuối cửa sổ; hợp cặp chọi tông hoặc `drop_cut` kèm snare/freeze/brake |
| `sharp_cut` | Chuyển bậc sắc với viền equal-power chống click (`32..441` mẫu) ở giữa (`1.0/0.0 -> 0.0/1.0`) | Gạt tức thì không tiếng click; hợp `drop_cut` thô hoặc kèm riser |

### Tốc Độ Crossfader (`crossfader_speed`) & `crossfader_beats`

| Giá trị | Bề rộng cửa sổ | Vị trí neo |
| :--- | :--- | :--- |
| `auto` *(mặc định)* | Cửa sổ cũ theo `base_transition` (hoặc suy ra nếu đã đặt `crossfader_curve` / `crossfader_beats`) | Theo từng base transition |
| `slow` | Toàn bộ vùng chuyển `[0, overlap_n)` | Phủ toàn bộ vùng gối |
| `medium` | `min(overlap_n, 8 * beat_n)` (~8 beats / 2 bars) | Lấy tâm tại `swap_sample` |
| `fast` | `min(overlap_n, 2 * beat_n)` (~2 beats) | Lấy tâm tại `swap_sample` |
| `slam` | `max(4 * fade_n, round(0.5 * beat_n))` (~0.5 beat) | **Kết thúc tại `swap_sample`**: `[swap_sample - win, swap_sample)` |
| `instant` | `max(64, round(1.5 * fade_n))` (`~15 ms`) | **Kết thúc tại `swap_sample`**: `[swap_sample - win, swap_sample)` |

- **Quy tắc phân giải `auto`:**
  - Giữ `track_b_entry_mode: "transition_start"`, `crossfader_curve: "auto"`, `crossfader_speed: "auto"`, `crossfader_beats: null` đảm bảo **khớp từng bit** với DSP cũ.
  - Khi `crossfader_curve == "auto"` và `crossfader_speed != "auto"`: `slow`/`medium` → `equal_power`; `fast`/`slam` → `fast_slam`; `instant` → `sharp_cut`.
  - Khi `crossfader_speed == "auto"` và `crossfader_curve != "auto"`: `sharp_cut` → `instant`; `fast_slam` → `slam`; `smooth_cosine` → `slow`; `equal_power`/`linear` → `medium`.
  - Khi đặt `crossfader_beats` (`0 < x <= 64.0`): `win = max(64, min(overlap_n, round(crossfader_beats * beat_n)))` — kết thúc tại `swap_sample` nếu `eff_speed in {"slam", "instant"}`, ngược lại lấy tâm tại `swap_sample`.
- **Lưu ý An Toàn DSP:**
  - Trên `bass_swap` dùng `slam`/`instant` (`xf_end <= swap_sample`), `env_a_bass` vẫn cắt sạch trước `swap_sample` (`>= 30 dB`), và `filter_sweep` / `reverb_wash` tự dời sang `[swap_sample - 4 * beat_n, swap_sample)` để luôn nghe rõ trước khi bài A tắt.
  - **Anti-Pattern:** **TUYỆT ĐỐI KHÔNG ghép `drop_cut` với `crossfader_speed: "slow"` + `crossfader_curve: "linear"`** — bài A bị tụt lực trước `swap_sample` (`1.0 -> 0.5`) và vẫn dính trống/bass đè lên Drop bài B. Luôn dùng `sharp_cut` + `instant` hoặc `fast_slam` + `slam`.

---

## 2. Toàn Bộ 17 FX Overlays & `params` (`fx_overlays`, tối đa 2 mỗi mối nối)

### A. Core DJ FX Overlays (9)

#### `filter_sweep`
Quét bộ lọc SVF có cộng hưởng (`float64` SOS, không nhiễu zipper).
- `direction`: `"hpf_up"` (mặc định — làm mỏng dần bài A) | `"hpf_down"` | `"lpf_down"` (nhấn chìm bài A) | `"lpf_up"` | `"bpf_up"` | `"bpf_down"`
- `fc_start`, `fc_end`: ngưỡng Hz (tùy chọn; vd `30.0 -> 2200.0` cho `hpf_up`, `18000.0 -> 300.0` cho `lpf_down`)
- `q`: `float`, `1.0`–`2.5` (mặc định `1.2`; cao hơn cho tiếng rít Pioneer Color FX)
- `block_size`: `int`, `16`–`128` (mặc định `64`)

#### `vocal_echo_out`
Bắt đuôi stem `vocals` của bài A và tạo tiếng vọng theo nhịp phủ sang bài B.
- `grab_beats`: `float`, `1.0`–`2.0` (mặc định `1.5`)
- `delay_beats`: `float`, `0.5` (1/2 phách) | `0.75` (mặc định) | `1.0` (1 phách)
- `feedback`: `float`, `0.45`–`0.70` (mặc định `0.55`, trần an toàn `0.88`)
- `hpf_hz`: `float`, `250.0`–`450.0` (mặc định `300.0`)
- `tail_beats`: `float`, `4.0`–`8.0` (mặc định `6.0`)
- `wet_level`: `float`, `0.60`–`0.85` (mặc định `0.75`)

#### `spiral_out`
Pioneer DJM Spiral FX: delay đồng bộ BPM tăng/giảm dần cao độ qua từng lần lặp.
- `grab_beats`: `float`, mặc định `1.0`
- `delay_beats`: `float`, `0.5` (mặc định) hoặc `0.75`
- `feedback`: `float`, `0.55`–`0.68` (mặc định `0.58`)
- `pitch_step_semitones`: `float`, `0.5` (bay bổng) | `1.0` (leo cao) | `-0.5` (lắng xuống)
- `num_taps`: `int`, `5`–`8` (mặc định `6`)
- `hpf_hz`: `float`, mặc định `250.0`
- `wet_mix`: `float`, `0.60`–`0.80` (mặc định `0.70`)

#### `loop_roll`
Lặp dồn nhịp/câu hát (`1 -> 1/2 -> 1/4 -> 1/8` beat) kèm quét HPF lên dần trước điểm chuyển.
- `subdivisions`: `list[float]`, mặc định `[1.0, 0.5, 0.25, 0.125]` (gắt hơn: `[0.5, 0.25, 0.125, 0.0625]`)
- `total_beats`: `float`, `2.0`–`4.0` (mặc định `4.0`)
- `hpf_start_hz`: `float`, mặc định `80.0`; `hpf_end_hz`: `float`, mặc định `1800.0`
- `anchor_sample`: `int` (tùy chọn)

#### `trans_gate`
Chặt âm thanh chớp giật theo nhịp kiểu Pioneer Trans ở đuôi bài A.
- `gate_beats`: `float`, `2.0`–`4.0` (mặc định `4.0`)
- `subdivision_beats`: `float`, `0.5` (nốt móc đơn, mặc định) hoặc `0.25` (móc kép)
- `depth`: `float`, `0.80`–`0.95` (mặc định `0.92`)
- `duty_cycle`: `float`, `0.45`–`0.55` (mặc định `0.50`)
- `edge_ms`: `float`, mặc định `6.0`

#### `riser_build`
Tiếng gió trắng quét lên (`150 -> 9500 Hz`) + snare roll tăng tốc vào Drop.
- `include_snare_roll`: `bool`, mặc định `true`
- `level_db`: `float`, `-15.0` đến `-10.0` (mặc định `-12.0`)
- `seed`: `int`, mặc định `42`

#### `reverb_wash`
Mở rộng Reverb bài A (`wet_start -> wet_end`) đồng thời cắt bỏ bass (`30 -> hpf_end_hz`) rồi cắt gọn tại Beat 1.
- `wet_start`: `float`, mặc định `0.10`; `wet_end`: `float`, mặc định `0.85`
- `hpf_end_hz`: `float`, `500.0`–`800.0` (mặc định `600.0`)
- `room_size`: `float`, `0.80`–`0.95` (mặc định `0.88`)

#### `vinyl_brake`
Hiệu ứng tắt mâm đĩa giảm tốc về 0 ở cuối bài A. *(QC cho phép `energy_dip_db <= 12.0`.)*
- `duration_sec`: `float`, `0.45`–`0.90` (mặc định `0.65`)
- `curve_power`: `float`, `1.4`–`2.0` (mặc định `1.6`)
- `stop_fade_ms`: `float`, mặc định `15.0`

#### `backspin`
Kéo mâm đĩa ngược tua nhanh cắt dứt bài A. *(QC cho phép `energy_dip_db <= 12.0`.)*
- `duration_sec`: `float`, `0.35`–`0.55` (mặc định `0.45`)
- `speed`: `float`, `3.0`–`4.5` (mặc định `3.5`)
- `fade_ms`: `float`, mặc định `15.0`

---

### B. R1 — Long Build-Up & Release FX (3)

#### `pitch_riser`
Synth Uplifter 8–16 bar kiểu Pioneer Mobius Saw / Vocal Loop leo cao dần tới `swap_sample` (nên đặt `transition_bars=16` cho build 8 bar hoặc `32` cho build 16 bar).
- `bars`: `int`, `8`–`16` (mặc định `8`)
- `mode`: `"hybrid"` (mặc định — supersaw + vocal/loop quét HPF) | `"synth"` | `"vocal_loop"`
- `start_hz`: `float`, `55.0`–`880.0` (mặc định `110.0`)
- `end_hz`: `float`, `440.0`–`6000.0` (mặc định `1760.0`)
- `pitch_semitones_end`: `float`, `2.0`–`24.0` (mặc định `12.0`)
- `detune_cents`: `float`, `0.0`–`40.0` (mặc định `14.0`)
- `level_db`: `float`, `-24.0` đến `-3.0` (mặc định `-12.0`)

#### `pitched_snare_roll`
Snare roll tăng tốc (`1/4 -> 1/8 -> 1/16`) đồng thời tăng cao độ tới đúng Beat 1 Drop.
- `roll_beats`: `float`, `4.0`–`64.0` (mặc định `16.0`)
- `subdivisions`: `list[float]`, mặc định `[1.0, 0.5, 0.25]` (bật `final_1_32: true` cho 2 beat cuối `1/32`)
- `start_pitch_semitones`: `float`, `-12.0`–`12.0` (mặc định `0.0`)
- `end_pitch_semitones`: `float`, `1.0`–`24.0` (mặc định `12.0`)
- `level_db`: `float`, `-24.0` đến `-3.0` (mặc định `-10.5`)

#### `impact_downlifter`
Sub-boom + đuôi xả gió quét xuống hạ cánh **đúng Beat 1 của Drop bài B (`swap_sample`)**. *(An toàn QC: chỉ cộng vào `mixed`/`bus_b`, giữ `bus_a` `< 120 Hz` sạch.)*
- `downlifter_beats`: `float`, `2.0`–`32.0` (mặc định `8.0` = 2 bars)
- `boom_enabled`: `bool`, mặc định `true`
- `boom_start_hz`: `float`, `50.0`–`150.0` (mặc định `85.0`); `boom_end_hz`: `float`, `24.0`–`55.0` (mặc định `32.0`)
- `sweep_start_hz`: `float`, `4000.0`–`16000.0` (mặc định `11000.0`); `sweep_end_hz`: `float`, `120.0`–`800.0` (mặc định `220.0`)
- `level_db`: `float`, `-24.0` đến `-3.0` (mặc định `-10.5`)

---

### C. R2 — Long Dub Echo & Echo Freeze (2)

#### `long_dub_echo`
Đuôi Dub Echo dài 2–4 bar (`8–16` beats) với feedback cao, tối dần theo từng lần lặp qua intro bài B *(dùng HPF bậc 6 ≥ 260 Hz không làm đục bass bài B)*.
- `mode`: `"both"` (mặc định — vocals + other/drums đã cắt bass) | `"vocals"` | `"full_mix"`
- `grab_beats`: `float`, `0.5`–`4.0` (mặc định `2.0`)
- `delay_beats`: `float`, `0.25`–`2.0` (mặc định `0.75`)
- `feedback`: `float`, `0.75`–`0.85` (mặc định `0.80`; trần `[0.50, 0.88]`)
- `tail_beats`: `float`, `8.0`–`16.0` (mặc định `12.0`)
- `hpf_start_hz`: `float`, `220.0`–`600.0` (mặc định `260.0`)
- `lpf_start_hz`: `float`, `3000.0`–`16000.0` (mặc định `9000.0`); `lpf_end_hz`: `float`, `400.0`–`4000.0` (mặc định `1100.0`)
- `wet_level`: `float`, `0.2`–`1.0` (mặc định `0.70`)
- `ping_pong`: `bool`, mặc định `true`

#### `echo_freeze`
Bắt âm tiết/nốt cuối trước điểm đóng băng, kéo thành mảng âm ngân vang đồng thời nén trống/bass bài A rồi cắt gọn vào Beat 1 Drop bài B. *(QC cho phép `energy_dip_db <= 12.0`.)*
- `target`: `"both"` (mặc định — `vocals + other`) | `"vocals"` | `"other"`
- `grab_beats`: `float`, `0.25`–`2.0` (mặc định `0.75`)
- `freeze_beats`: `float`, `2.0`–`16.0` (mặc định `8.0`)
- `delay_beats`: `float`, `0.125`–`0.5` (mặc định `0.25`)
- `feedback`: `float`, `0.75`–`0.95` (mặc định `0.90`)
- `hpf_hz`: `float`, `150.0`–`800.0` (mặc định `280.0`); `lpf_hz`: `float`, `2500.0`–`12000.0` (mặc định `6500.0`)
- `reverb_wet`: `float`, `0.0`–`1.0` (mặc định `0.55`)
- `cut_fade_ms`: `float`, `5.0`–`20.0` (mặc định `10.0`)

---

### D. R4 — Modulation, Texture & Turntable FX (3)

#### `flanger_phaser`
Quét jet-plane / phaser đồng bộ BPM lên `drums`, `other`, và `vocals` (**tự động trừ `bass`** để giữ sub-bass chắc).
- `mode`: `"flanger"` (mặc định) | `"jet"` (cộng hưởng mạnh `feedback` ~`0.80`) | `"phaser"`
- `cycle_bars`: `float`, `0.5`–`8.0` (mặc định `2.0`)
- `rate_hz`: `float | None`, `0.05`–`8.0` (mặc định `None`)
- `depth`: `float`, `0.0`–`1.0` (mặc định `0.75`)
- `feedback`: `float`, `-0.85`–`0.85` (mặc định `0.65`)
- `centre_frequency_hz`: `float`, `200.0`–`4000.0` (mặc định `1200.0`, phaser)
- `mix`: `float`, `0.0`–`1.0` (mặc định `0.65`)
- `hpf_hz`: `float`, `20.0`–`300.0` (mặc định `120.0`)

#### `bitcrush`
Giảm độ phân giải bit & tần số lấy mẫu kiểu retro/EDM trên `drums`, `other`, `vocals` (**trừ `bass`**).
- `bit_depth`: `float`, `2.0`–`16.0` (mặc định `6.0`)
- `downsample_factor`: `float`, `1.0`–`24.0` (mặc định `4.0`)
- `mix`: `float`, `0.0`–`1.0` (mặc định `0.75`)
- `sweep`: `bool`, mặc định `true`

#### `scratch_tone_play`
Giả lập chà đĩa Baby Scratch, cắt fader Transform hoặc nhảy nốt Tone Play theo nhịp trước Drop.
- `mode`: `"baby_scratch"` (mặc định) | `"transform"` | `"tone_play"` | `"combo"`
- `scratch_beats`: `float`, `1.0`–`16.0` (mặc định `4.0`)
- `subdivision_beats`: `float`, `0.125`–`2.0` (mặc định `0.5`)
- `pitch_pattern`: `list[float]`, bước bán cung (mặc định `[0.0, 2.0, 4.0, 7.0]`)
- `speed_depth`: `float`, `0.5`–`3.5` (mặc định `1.8`)

---

## 3. R3 DJ One-Shot Sampler Đồng Bộ Nhịp (`sampler_events`)

Độc lập với giới hạn `max 2` của `fx_overlays`: gắn tối đa **8 `SamplerEventSpec` mỗi mối nối** (`TransitionSpec.sampler_events`) hoặc **64 toàn set** (`MixPlan.sampler_events`).

### Các `sound` Preset Hỗ Trợ (`SamplerSoundType`)

| `sound` | Tính chất | Ghi chú & `params` |
| :--- | :--- | :--- |
| `airhorn` | Kèn club 3 hồi hoặc 1 hồi | `params.pattern`: `"triple"` (mặc định) hoặc `"single"` |
| `reggae_horn` | Kèn dub/dancehall 1 phát chắc nịch | `params.pattern`: `"single"` (mặc định) |
| `siren` / `dub_siren` | Còi tổng hợp LFO đưa qua dub delay đồng bộ nhịp | Rất hợp đặt trước drop 2–4 phách hoặc đầu breakdown |
| `police_siren` | Còi hú 2 tông (`620 <-> 1480 Hz`) trong 1–2 beat | Tăng kịch tính cho Vinahouse build |
| `laser_zap` | Tiếng laser quét xuống (`3800 -> 110 Hz`) + echo 1/4 | Nhấn nhịp phách 4 hoặc phách nghịch |
| `reverse_cymbal_crash` | Tiếng chũm chọe kéo ngược dồn vào cú nổ Beat 1 | `duration_beats` (mặc định `3.0`) ngân **trước** beat đích; cú nổ rơi **đúng** beat đích |
| `vocal_drop` / `hype_mc` | DJ drop / câu hô hype | Ưu tiên dùng `wav_path` nếu truyền vào (khuyên dùng!), nếu không sẽ dùng tổng hợp DSP |
| `custom_wav` | Bất kỳ file `.wav` tùy chỉnh nào | **Bắt buộc** có `wav_path` nằm trong `projects/<project>/samples/` |

### Trường Dữ Liệu & Ràng Buộc `SamplerEventSpec`
- **Đặt theo mối nối** (trong `TransitionSpec.sampler_events`, hoặc `MixPlan.sampler_events` có `transition_index`):
  - `anchor`: `"transition_start"` | `"swap"` (mặc định — Beat 1 Drop/đổi bass) | `"transition_end"`
  - `beat_offset`: `float`, `-64.0..64.0` (mặc định `0.0`; snap vào `snap_subdivision`)
- **Đặt theo bài hát** (trong `MixPlan.sampler_events` với `transition_index: null`):
  - `track_id`: `str` (phải thuộc `MixPlan.track_order`)
  - `bar`: `int >= 1`, `beat`: `float`, `1.0 <= beat < 5.0` (mặc định `1.0`)
- **Âm thanh & Tinh chỉnh:**
  - `gain_db`: `float`, `-36.0..6.0` (mặc định `-6.0`; nên giữ khoảng `-8.0` đến `-4.0` để rõ mà không clip)
  - `wav_path`: `str | None` (tên file trong `projects/<project>/samples/` hoặc `"samples/foo.wav"`; chỉ nhận `.wav`; cấm `..`, `\`, `\x00`; tối đa 50 MB)
  - `pitch_semitones`: `float`, `-12.0..12.0` (mặc định `0.0`)
  - `duration_beats`: `float | None`, `0 < d <= 32.0`
  - `snap_subdivision`: `float | None`, `0 < s <= 4.0` (mặc định `0.25` = `1/16` beat)

---

## 4. Các Combo Vinahouse / Vietmix Kinh Điển & Mẫu `mix_plan.json`

1. **Club Blend Mê Hoặc (Hợp tông `dist <= 1`, 16 bars):**
   - `bass_swap` + `filter_sweep` (`direction: "hpf_up"`, `q: 1.4`) + `vocal_echo_out` (`delay_beats: 0.75`) | `crossfader_curve: "equal_power"`, `crossfader_speed: "slow"`
2. **Build-Up Lễ Hội 8–16 Bar Nổ Drop (16 hoặc 32 bars):**
   - `drop_cut` + `pitch_riser` (`bars: 8`, `mode: "hybrid"`) + `impact_downlifter` (`downlifter_beats: 8.0`, `boom_enabled: true`) | `crossfader_curve: "sharp_cut"`, `crossfader_speed: "instant"`
   - *Sampler gợi ý:* `reverse_cymbal_crash` (`anchor: "swap"`, `beat_offset: 0.0`, `gain_db: -6.0`)
3. **Snare Roll Tăng Tốc Vào Drop (Chọi tông hoặc đỉnh cao trào, 8 bars):**
   - `drop_cut` + `pitched_snare_roll` (`roll_beats: 16.0`, `end_pitch_semitones: 12.0`) + `impact_downlifter` (`downlifter_beats: 8.0`) | `crossfader_curve: "fast_slam"`, `crossfader_speed: "slam"`
4. **Long Dub Echo Hòa Quyện (16 bars):**
   - `bass_swap` + `long_dub_echo` (`mode: "both"`, `delay_beats: 0.75`, `feedback: 0.80`, `tail_beats: 12.0`) | `crossfader_curve: "equal_power"`, `crossfader_speed: "slow"`
   - *Sampler gợi ý:* `dub_siren` (`anchor: "swap"`, `beat_offset: -4.0`, `gain_db: -8.0`)
5. **Echo Freeze Đóng Băng Câu Hát Rồi Slam Drop (8 bars):**
   - `drop_cut` + `echo_freeze` (`target: "vocals"`, `freeze_beats: 8.0`, `feedback: 0.90`) + `riser_build` (`include_snare_roll: false`) | `crossfader_curve: "fast_slam"`, `crossfader_speed: "slam"`
6. **Build Jet / Retro Texture (8 bars):**
   - `bass_swap` + `flanger_phaser` (`mode: "jet"`, `cycle_bars: 2.0`, `mix: 0.65`) + `trans_gate` (`subdivision_beats: 0.5`) | `crossfader_curve: "equal_power"`, `crossfader_speed: "medium"`
   - *Hoặc* `drop_cut` + `bitcrush` (`bit_depth: 5.5`, `downsample_factor: 5.0`, `sweep: true`) | `crossfader_curve: "sharp_cut"`, `crossfader_speed: "instant"`
7. **Scratch / Tone Play Tạo Điểm Nhấn (Tối đa 1–2× mỗi set, 4–8 bars):**
   - `drop_cut` + `scratch_tone_play` (`mode: "combo"`, `scratch_beats: 4.0`, `pitch_pattern: [0.0, 2.0, 4.0, 7.0]`) | `crossfader_curve: "sharp_cut"`, `crossfader_speed: "instant"`
   - *Sampler gợi ý:* `hype_mc` hoặc `custom_wav` (`anchor: "swap"`, `beat_offset: -2.0`)
8. **Khoảng Thở Cảm Xúc / Giữ Nguyên Intro `0.00s` (8–16 bars):**
   - `drop_to_breakdown` + `reverb_wash` (`room_size: 0.90`) + `long_dub_echo` (hoặc `spiral_out`) | `track_b_entry_mode: "start_zero_at_swap"` (nếu có đoạn dạo trước phách 1) hoặc `"cue_in_at_swap"`, `crossfader_curve: "smooth_cosine"`, `crossfader_speed: "medium"` (`<= 8` bars) / `"slow"` (`> 8` bars)
9. **Cắt Gắt Tạo Bất Ngờ (Tối đa 1–2× mỗi set, 4 bars):**
   - `drop_cut` + `backspin` (`duration_sec: 0.45`) **hoặc** `vinyl_brake` (`duration_sec: 0.65`) | `crossfader_curve: "fast_slam"`, `crossfader_speed: "slam"`

### Mẫu JSON `mix_plan.json` Dùng Ngay

**Mẫu A — Bảo Toàn Intro `0.00s` Giàu Cảm Xúc (kiểu *LAVIEM → Thu Cuối*):**
```json
{
  "base_transition": "drop_to_breakdown",
  "track_b_entry_mode": "start_zero_at_swap",
  "crossfader_curve": "smooth_cosine",
  "crossfader_speed": "medium",
  "cue_out_bar": 80,
  "cue_in_bar": 1,
  "transition_bars": 8,
  "fx_overlays": [
    { "fx_type": "reverb_wash", "params": { "wet_start": 0.12, "wet_end": 0.85, "hpf_end_hz": 650.0, "room_size": 0.9 } },
    { "fx_type": "long_dub_echo", "params": { "mode": "both", "delay_beats": 0.75, "feedback": 0.78, "tail_beats": 12.0 } }
  ]
}
```

**Mẫu B — `cue_in_at_swap` Đánh Thẳng Peak Slam (`drop_cut` + `fast_slam` + `slam`):**
```json
{
  "base_transition": "drop_cut",
  "track_b_entry_mode": "cue_in_at_swap",
  "crossfader_curve": "fast_slam",
  "crossfader_speed": "slam",
  "cue_out_bar": 65,
  "cue_in_bar": 9,
  "transition_bars": 8,
  "fx_overlays": [
    { "fx_type": "pitched_snare_roll", "params": { "roll_beats": 16.0, "end_pitch_semitones": 12.0, "final_1_32": true } },
    { "fx_type": "impact_downlifter", "params": { "downlifter_beats": 8.0, "boom_enabled": true } }
  ]
}
```

**Mẫu C — Chọi Tông / Nguy Cơ Đè Vocal với Bass Swap Nhanh (`crossfader_beats: 2.0`):**
```json
{
  "base_transition": "bass_swap",
  "track_b_entry_mode": "transition_start",
  "crossfader_curve": "fast_slam",
  "crossfader_speed": "fast",
  "crossfader_beats": 2.0,
  "cue_out_bar": 73,
  "cue_in_bar": 1,
  "transition_bars": 8,
  "fx_overlays": [
    { "fx_type": "filter_sweep", "params": { "direction": "hpf_up", "q": 1.4 } }
  ]
}
```
