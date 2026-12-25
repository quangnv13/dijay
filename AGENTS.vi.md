# AGENTS.vi.md — `dijay` (Agent-First Auto-DJ Mix Studio)

> **Ngôn ngữ:** [English (AGENTS.md)](AGENTS.md) | **Tiếng Việt**

> **`dijay`** là ứng dụng **Agent-First Auto-DJ** chuyên tạo **Set Nonstop Quẩy Liên Tục (Vinahouse, Vietmix, Club Remix)**. Người dùng chỉ cần ra lệnh bằng ngôn ngữ tự nhiên và **nghe duyệt bằng tai** — AI Agent đảm nhận toàn bộ luồng từ nhập nhạc chất lượng cao, xử lý AI/Stems, đạo diễn thứ tự bài & hiệu ứng DJ, kiểm định mối nối bằng Auto-QC, cho đến master chuẩn dàn loa hội trường hoặc phát hành streaming/video.

> [!IMPORTANT]
> **Điều Phối Ngôn Ngữ Tự Động (EN / VI):**
> - **Khi người dùng chat bằng Tiếng Việt:** Ưu tiên đọc các bản hướng dẫn tiếng Việt (`SKILL.vi.md`, `references/*.vi.md`, `DEVELOPMENT.vi.md`) khi có sẵn để giữ đúng sắc thái thuật ngữ Vinahouse/Vietmix, và phản hồi bằng Tiếng Việt (giữ nguyên tên lệnh CLI/code/FX).
> - **Khi người dùng chat bằng Tiếng Anh (hoặc ngôn ngữ khác):** Đọc bản tiếng Anh mặc định (`SKILL.md`, `references/*.md`, `DEVELOPMENT.md`) và phản hồi theo ngôn ngữ của người dùng.
> - **Yêu cầu chỉ định:** Nếu người dùng yêu cầu đổi ngôn ngữ cụ thể, tuân theo ngay.
> - **Đồng bộ tài liệu:** Khi cập nhật docs hoặc skills, luôn cập nhật song song cả bản `.md` và `.vi.md`.

---

## 1. Tính Năng Cốt Lõi

- **Ingest Zero-Reencode & Forensic Audit:** Tải luồng audio gốc tốt nhất (loại bỏ luồng nén dải động `-drc`, không nén lại MP3) hoặc nạp file local (`WAV`, `FLAC`, `AIFF`, `MP3`); đo phổ tần phát hiện Fake 320/WAV, đo LUFS/True Peak/Clipping, decode thẳng `float32 44.1 kHz` với headroom `-4 dBTP`.
- **Web Studio Song ngữ & Giao diện Nhập nhạc Tổng quát:** Giao diện React/Vite mặc định tiếng Anh kèm nút chuyển **`EN | VI`** lưu trạng thái qua `localStorage` trên toàn bộ các màn hình (`/`, `/:slug`, `/:slug/play`). Màn hình Nhập nhạc & Kiểm định cung cấp ô dán link nhạc tổng quát (không placeholder URL, báo lỗi chung `"Source not supported"` / `"Nguồn không được hỗ trợ"`) cùng kéo-thả / chọn file local.
- **Phục hồi AI & Tách 4 Stems (External GPU SSH / Vast.ai / Local Fallback):** Phục hồi nguồn lossy bằng **Apollo Universal**, tách 4 stems siêu sạch (`BS-RoFormer` + `htdemucs_ft`), phân tích beatgrid/cấu trúc (`allin1`), khóa nhạc Camelot (`Essentia`), và lời bài hát tiếng Việt theo từng nhịp (`faster-whisper`).
- **AI DJ Director & Composable FX (17 Overlays) + Crossfader / Chế Độ Vào Bài B:** Sắp xếp set quẩy theo Camelot + năng lượng (`peak_party`), phối hợp **5 Base Transitions** (`bass_swap`, `drop_cut`, `virtual_extended_mix`, `vocal_bridge_mashup`, `drop_to_breakdown`) cùng **17 Signature DJ FX Overlays** (tối đa 2 FX/mối nối, tinh chỉnh tham số inline), **Chế độ vào bài B tại `swap_sample`** (`track_b_entry_mode`: `transition_start`, `cue_in_at_swap`, `start_zero_at_swap` giữ trọn đoạn mở đầu `0.00s` hoặc `cue_in_bar`), và **Đường cong & Tốc độ Crossfader** (`crossfader_curve`: `auto`, `smooth_cosine`, `equal_power`, `linear`, `fast_slam`, `sharp_cut`; `crossfader_speed`: `auto`, `slow`, `medium`, `fast`, `slam`, `instant`; tùy chọn `crossfader_beats` trong `(0, 64]`):
  - *Core (9):* `filter_sweep`, `vocal_echo_out`, `spiral_out`, `loop_roll`, `trans_gate`, `riser_build`, `reverb_wash`, `vinyl_brake`, `backspin`.
  - *Long Build-up & Release (R1):* `pitch_riser` (8–16 bar Mobius Saw/vocal uplifter), `pitched_snare_roll` (`1/4 → 1/8 → 1/16` tăng pitch), `impact_downlifter` (boom + exhaust hạ cánh đúng Beat 1 Drop).
  - *Long Dub Echo & Freeze (R2):* `long_dub_echo` (2–4 bars / 8–16 beats feedback cao `0.75–0.85` lọc dần từng lần lặp), `echo_freeze` (đóng băng âm tiết/nốt cuối thành đuôi ngân rồi cắt gọn vào Drop).
  - *Modulation, Texture & Turntable (R4):* `flanger_phaser` (`flanger`/`jet`/`phaser`), `bitcrush` (retro/EDM bit-crushing), `scratch_tone_play` (`baby_scratch`/`transform`/`tone_play`/`combo`).
- **Beat-Synced DJ One-Shot Sampler (R3):** Hệ thống pad/event one-shot khóa chặt beatgrid tích hợp cả **DSP tổng hợp sẵn** (`airhorn`, `reggae_horn`, `siren`, `dub_siren`, `police_siren`, `laser_zap`, `reverse_cymbal_crash`, `vocal_drop`, `hype_mc`) và **nạp file `.wav` tùy chỉnh** (`custom_wav` hoặc ghi đè `wav_path` từ `projects/<project>/samples/`), hỗ trợ `pitch_semitones`, `gain_db`, `snap_subdivision`, đặt theo `transition_index` (`anchor` + `beat_offset`) hoặc theo vị trí bài (`track_id`, `bar`, `beat`).
- **Audition Nhanh, Auto-QC & Live DJ Deck:** Xuất từng clip mối nối ~30s (`previews/noi_XX_YY.wav`), chạy **Auto-QC thích ứng theo chế độ** (lệch nhịp, đè bass, đè vocal, sụt năng lượng trước/toàn vùng + chống im lặng sau swap, true peak) + vẽ biểu đồ `transition_plot.png`; Web Studio hỗ trợ chọn 17 FX + tham số inline, chế độ vào bài B & đường cong/tốc độ crossfader, vạch `swap_sec` trên waveform, upload/nghe thử/gắn DJ Sampler `.wav`, và **Live DJ Deck 60fps** đồng bộ giữ `CUE READY` trước swap cùng chuyển động crossfader theo tốc độ/đường cong.
- **PA-Ready Mastering & Export:** Chuỗi master 1 lần duy nhất (`pa_club`: `-10.0 LUFS` hiển thị là **PA Club / Loa Hội Trường**, hoặc `youtube`: `-14.0 LUFS` hiển thị là **Đăng Video / Streaming**, trần `-1.0 dBTP`), hỗ trợ Matchering 2.0, xuất clip so sánh A/B cùng `-12 LUFS`, đóng gói WAV 16-bit + FLAC 24-bit + `.cue` + `tracklist.txt`.

---

## 2. Tự Động Mở `dijay` Web Studio (Chạy Ngầm Bằng `uv`)

Khi người dùng prompt mở giao diện (ví dụ: *"mở dijay"*, *"bật dijay"*, *"mở web studio"*, *"open dijay"*, *"chạy giao diện"*), chạy tại thư mục gốc của repo (`<repo_dir>`):

1. **Kiểm tra server đang chạy hay chưa** (tránh chạy trùng cổng `8311`):
   ```bash
   ss -ltn '( sport = :8311 )' | grep -q ':8311' && echo "RUNNING" || echo "STOPPED"
   ```
   - Nếu đã `RUNNING`: **không khởi động lại** trừ khi người dùng yêu cầu, báo ngay cho người dùng Web Studio đang sẵn sàng tại `http://127.0.0.1:8311/`.
2. **Đảm bảo frontend bundle đã có** (`web/dist/index.html`):
   - Nếu chưa tồn tại `./web/dist/index.html`, chạy `cd web && npm install && npm run build` trước.
3. **Khởi động ngầm bằng `uv` (chế độ daemon, `IsDaemon=true`):**
   ```bash
   uv run --directory . dijay serve --host 127.0.0.1 --port 8311
   ```
   - Port mặc định là `8311`. Nếu có tiến trình khác đang chiếm port đích, `dijay serve` tự động dừng (`SIGTERM`, sau đó `SIGKILL`) trước khi lắng nghe.
   - Mặc định `dijay serve` tự động mở trình duyệt hệ thống tới `http://127.0.0.1:8311/`.
   - Nếu người dùng chỉ muốn chạy server ngầm mà không tự bật tab trình duyệt, thêm cờ `--no-open-browser` (hoặc `DIJAY_OPEN_BROWSER=0`).
4. Sau khi khởi động xong, luôn gửi link clickable `http://127.0.0.1:8311/` cho người dùng.

---

## 3. Bản Đồ Skills (`.agents/skills/`) — Đọc Trước Khi Thực Thi

Khi nhận yêu cầu từ người dùng, chọn đúng skill tương ứng và đọc hướng dẫn trước khi hành động — áp dụng **Điều Phối Ngôn Ngữ Tự Động** (`SKILL.vi.md` cho prompt Tiếng Việt, `SKILL.md` cho Tiếng Anh/ngôn ngữ khác):

| Tình huống / Ý định của người dùng | Skill cần dùng | Đường dẫn |
| :--- | :--- | :--- |
| Tạo project mới, thêm link nhạc/file local, kiểm định chất lượng (clipping, fake 320, Apollo), xử lý bài lạc BPM, chọn vibe setlist | **`set-curator`** | `.agents/skills/set-curator/SKILL.vi.md` ([EN](.agents/skills/set-curator/SKILL.md)) |
| Chạy Stage 2 AI trên GPU cloud (Apollo, Stems, `allin1`, lyrics), tạo/sync instance Vast.ai qua `$VAST_KEY`, dọn dẹp & `destroy` sau batch | **`vast-gpu-runner`** | `.agents/skills/vast-gpu-runner/SKILL.vi.md` ([EN](.agents/skills/vast-gpu-runner/SKILL.md)) |
| Đạo diễn `mix_plan.json` mới, thiết kế lại bản mix cho "phiêu" hơn, chọn tổ hợp Base Transition + FX Overlays + Sampler, tinh chỉnh cue points | **`dj-director`** | `.agents/skills/dj-director/SKILL.vi.md` ([EN](.agents/skills/dj-director/SKILL.md)) |
| Sửa một mối nối cụ thể theo cảm nhận tai nghe (*"đè lời"*, *"hụt lực"*, *"cắt sớm"*, *"ngang tai"*, *"chưa gắt"*) hoặc lỗi Auto-QC | **`transition-doctor`** | `.agents/skills/transition-doctor/SKILL.vi.md` ([EN](.agents/skills/transition-doctor/SKILL.md)) |
| Render full set, chọn profile PA Club vs Streaming/Video, tinh chỉnh lực bass/loudness, Matchering 2.0, nghe so sánh A/B, xuất WAV/FLAC/CUE | **`pa-mastering-engineer`** | `.agents/skills/pa-mastering-engineer/SKILL.vi.md` ([EN](.agents/skills/pa-mastering-engineer/SKILL.md)) |

---

## 4. MCP Server (`dijay-mcp`) & CLI (`uv run dijay`)

### 4.1. MCP Tools (`dijay-mcp` — cấu hình tại `dijay-mcp.json`)
`dijay-mcp.json` sử dụng đường dẫn tương đối (`--directory .` và `DIJAY_PROJECTS_DIR=./projects`) để dùng chung trên mọi máy clone repo. Nếu client MCP chạy ngoài thư mục workspace, trỏ `--directory` về `<repo_dir>` và `DIJAY_PROJECTS_DIR` về `<repo_dir>/projects`.

Ưu tiên dùng trực tiếp các công cụ MCP khi đạo diễn & tinh chỉnh bản mix:

| MCP Tool | Công dụng |
| :--- | :--- |
| `dijay_list_tracks(project)` | Liệt kê bài hát: BPM, Camelot, năng lượng, chất lượng nguồn & cảnh báo. |
| `dijay_get_track_dossier(project, track_id)` | Đọc hồ sơ từng Bar: intro/drop/outro, vocal map, lời hát theo bar, điểm Cue đẹp. |
| `dijay_check_pair(project, track_a, track_b)` | Kiểm tra độ hợp tông Camelot, `%` kéo BPM, rủi ro đè vocal, gợi ý Base/FX cùng khuyến nghị `track_b_entry_mode`, `crossfader_curve`, `crossfader_speed`, `crossfader_beats`. |
| `dijay_suggest_order(project, mode="peak_party")` | Tạo bản nháp thứ tự bài tham khảo tối ưu BPM + Camelot + Energy Arc (**không** bắt buộc xếp BPM từ thấp tới cao — có thể drop lên xuống linh hoạt theo yêu cầu người dùng). |
| `dijay_list_fx_catalog()` | Liệt kê đầy đủ 5 Base Transitions, 17 FX Overlays (tên tham số, mặc định, dải hợp lệ), Sampler Presets, `track_b_entry_modes`, `crossfader_curves`, `crossfader_speeds` và schema `crossfader_beats`. |
| `dijay_list_samples(project)` | Liệt kê các file `.wav` sampler tùy chỉnh trong `projects/<project>/samples/`. |
| `dijay_set_mix_plan(project, plan)` | Validate và lưu `mix_plan.json` (kiểm tra luật BPM ≤ ±6%, downbeat, giới hạn `crossfader_beats` `(0, 64]`, luật gối bài giữa theo chế độ, không đè bass, đường dẫn `.wav` sampler hợp lệ). |
| `dijay_update_transition(project, index, ...)` | Sửa đúng 1 mối nối (base transition, `track_b_entry_mode`, `crossfader_curve`, `crossfader_speed`, `crossfader_beats`, `clear_crossfader_beats`, `fx_overlays` kèm `params`, dịch cue, `sampler_events`). |
| `dijay_set_sampler_events(project, sampler_events, transition_index=None)` | Gắn/cập nhật danh sách one-shot sampler đồng bộ nhịp cho 1 mối nối (`transition_index`) hoặc toàn set (`None`). |
| `dijay_render_preview(project, index)` | Render nhanh clip mối nối ~30s (`previews/noi_XX_YY.wav`). |
| `dijay_qc_transition(project, index)` | Chạy Auto-QC (lệch nhịp, đè bass, đè vocal, tụt lực, true peak) + tạo `transition_plot.png`. |
| `dijay_render_master(project, profile="pa_club")` | Render full set `float32` + PA/Streaming Mastering + xuất WAV/FLAC/`.cue`/`tracklist.txt`. |

### 4.2. CLI Commands (`uv run --directory . dijay ...`)
Dùng cho bước khởi tạo/ingest/GPU/serve hoặc làm fallback khi phiên chat chưa gắn MCP server:
- `dijay init <project>` / `dijay add <project> <urls_or_files...>` / `dijay audit <project>`
- `dijay upscale <project>` / `dijay enhance <project>` / `dijay analyze <project>`
- `dijay plan <project>` / `dijay preview <project>` / `dijay render <project>` / `dijay master <project>`
- `dijay serve [--host 127.0.0.1] [--port 8311] [--open-browser/--no-open-browser]`

---

## 5. Nguyên Tắc Vận Hành Nhanh (Operator Guardrails)

1. **Môi trường `uv` chuẩn:** Mọi lệnh Python/CLI luôn chạy qua `uv run` (Python 3.11); tuyệt đối không cài gói vào Python hệ thống.
2. **Single Source of Truth (`mix_plan.json`):** Mọi thay đổi thứ tự bài, điểm cue, hiệu ứng DJ (`fx_overlays`), hay one-shot sampler (`sampler_events`) đều cập nhật vào `projects/<project>/mix_plan.json` rồi render lại. File `.wav` sampler đặt tại `projects/<project>/samples/`.
3. **Nghe duyệt trước khi Master:** Luôn kiểm tra Auto-QC + xuất clip preview 30s (`previews/noi_XX_YY.wav`) để người dùng duyệt bằng tai trước khi chạy render & master toàn bộ set.
4. **An toàn chi phí Vast.ai:** Dùng biến môi trường `$VAST_KEY` (không hardcode); sau khi kéo toàn bộ cache kết quả về `projects/` phải **`destroy` instance ngay**.

---

## 6. Chỉnh Sửa & Phát Triển Tính Năng

> [!NOTE]
> Khi người dùng yêu cầu **sửa code, fix bug, refactor, thêm hiệu ứng DSP/FX mới, chỉnh sửa API/Web Studio UI, hoặc phát triển tính năng mới** cho `dijay` (thay vì vận hành mix nhạc), hãy đọc kỹ **[DEVELOPMENT.vi.md](DEVELOPMENT.vi.md)** ([English](DEVELOPMENT.md)) trước khi bắt đầu để tuân thủ kiến trúc 6 Stage, các **Audio Precision Invariants** (`float32` 44.1 kHz, zero-click, caching SHA-256), và tiêu chí kiểm thử (`uv run pytest`).
