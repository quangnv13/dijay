<div align="center">

# `dijay` — Studio Auto-DJ Điều Khiển Bằng AI Agent

[English](README.md) | **Tiếng Việt**

**Đạo diễn set nhạc nonstop quẩy liên tục (Vinahouse, Vietmix, Club Remix) bằng ngôn ngữ tự nhiên — và kiểm duyệt từng mối nối trực tiếp bằng tai nghe.**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![MCP 12 Tools](https://img.shields.io/badge/MCP-12_Tools-6E40C9)](dijay-mcp.json)
[![Web Studio EN/VI](https://img.shields.io/badge/Web_Studio-EN_%7C_VI-0EA5E9)](web/src/i18n/translations.ts)
[![DSP Float32 44.1kHz](https://img.shields.io/badge/DSP-float32_44.1kHz-10B981)](DEVELOPMENT.vi.md)

<br />

![Bàn DJ Live 60fps của dijay](docs/assets/06-live-deck.gif)

</div>

---

## Vì Sao Chọn `dijay`?

Phần lớn công cụ Auto-DJ thông thường chỉ crossfade MP3 máy móc ở số bar cố định, dễ gây đè lời ca sĩ, ù dội sub-bass và tụt năng lượng. **`dijay`** biến quá trình mix thành một **quy trình kỹ thuật âm thanh do AI Agent trực tiếp đạo diễn**, xây dựng trên engine DSP `44.1 kHz` `float32`, phân tích theo 4 stem tách biệt, **MCP Server (`dijay-mcp`)**, cùng **Web Studio song ngữ (`EN | VI`) + Live DJ Deck 60fps**.

Bạn chỉ cần mô tả không khí set nhạc mong muốn, dán link nhạc hoặc kéo-thả file từ máy và **nghe duyệt bằng tai**. AI Agent sẽ tự động lo toàn bộ phần kỹ thuật: cài đặt môi trường, tải/giải mã không nén chồng, phục hồi AI & tách 4 stems, đọc beatgrid & lời hát theo nhịp, phối hiệu ứng DJ, chạy Auto-QC và master chuẩn dàn loa hội trường.

---

## Sử Dụng Toàn Bộ Quy Trình Qua AI Agent (Không Cần Cài Đặt Thủ Công)

Bạn **không cần** tự cài gói Python, tự build giao diện hay nhớ bất kỳ câu lệnh CLI nào. Hãy mở **Claude Code, Cursor, Antigravity, Codex hoặc Windsurf** và dán nguyên đoạn prompt sau:

```text
Hãy clone repo git@github.com:quangnv13/dijay.git về máy và tự động cài đặt hoàn chỉnh dijay giúp tôi:
1. Tự kiểm tra và cài các công cụ hệ thống còn thiếu (uv, ffmpeg, ffprobe, rubberband, Node.js/npm).
2. Chạy `uv sync` và build giao diện Web Studio (`cd web && npm install && npm run build`).
3. Kết nối `dijay-mcp.json` (trỏ đúng về thư mục repo vừa clone và `./projects`) và làm theo hướng dẫn trong AGENTS.vi.md.
4. Khởi động Web Studio (`uv run dijay serve --host 127.0.0.1 --port 8311`) và hướng dẫn tôi từng bước tạo set nonstop đầu tiên!
```

Sau khi giao diện mở lên, bạn chỉ việc ra lệnh bằng tiếng Việt hoặc tiếng Anh tự nhiên:
- *"Tạo project mới tên `friday_club` và nạp các bài này vào giúp mình."*
- *"Chạy Stage 2 AI trên GPU Vast.ai rẻ và ổn định nhất bằng `$VAST_KEY`, kéo hết cache về máy rồi hủy instance ngay sau khi xong."*
- *"Đạo diễn mối nối 3 dùng `pitch_riser` 8 bar, `impact_downlifter` đánh đúng Beat 1 và chèn sampler `reverse_cymbal_crash`."*
- *"Mối nối 2 nghe hơi bị đè lời — soi biểu đồ QC rồi sửa lại giúp mình."*
- *"Master toàn bộ set chuẩn PA Club và xuất kèm 2 đoạn A/B để mình nghe so sánh."*

---

## Tính Năng Cốt Lõi

| Giai Đoạn | `dijay` Tự Động Thực Hiện |
| :--- | :--- |
| **1. Nhập Nhạc Không Nén Chồng & Forensic Audit** | Dán link nhạc vào ô nhập tổng quát (báo lỗi chung `"Nguồn không được hỗ trợ"` / `"Source not supported"` với link không hợp lệ) hoặc kéo-thả file local `WAV` / `FLAC` / `AIFF` / `MP3`. Tự kiểm định codec gốc, phổ tần cắt (phát hiện Fake 320 / Fake WAV), LUFS, True Peak, hard-clipping, rồi giải mã thẳng sang `float32 44.1 kHz` giữ headroom `-4.0 dBTP`. |
| **2. Phục Hồi AI & Tách 4 Stems** | Phục hồi luồng nhạc lossy bằng **Apollo Universal** (chunk 12s, overlap Hann 2s), tách 4 stems siêu sạch (`BS-RoFormer` + `htdemucs_ft`), phân tích downbeat/cấu trúc (`allin1`), khóa tông Camelot (`Essentia`) và lời bài hát theo từng từ (`faster-whisper`). Chạy trực tiếp trên máy hoặc qua GPU thuê ngoài (SSH) / Vast.ai tự động. |
| **3. AI DJ Director (`dijay-mcp`)** | Sắp xếp bài theo vòng hòa âm Camelot + đường cong năng lượng (`peak_party` hoặc `harmonic_smooth`), tự gắn cờ cảnh báo bài lạc BPM (`> ±6%`). Kết hợp **5 Base Transitions** (`bass_swap`, `drop_cut`, `virtual_extended_mix`, `vocal_bridge_mashup`, `drop_to_breakdown`) cùng **17 FX Overlays** và **DJ One-Shot Sampler đồng bộ nhịp**. |
| **4. 17 FX Overlays & R3 DJ Sampler** | **Core (9):** `filter_sweep`, `vocal_echo_out`, `spiral_out`, `loop_roll`, `trans_gate`, `riser_build`, `reverb_wash`, `vinyl_brake`, `backspin` · **Build & Release (3):** `pitch_riser` (8–16 bar), `pitched_snare_roll`, `impact_downlifter` · **Dub Echo & Freeze (2):** `long_dub_echo`, `echo_freeze` · **Modulation & Turntable (3):** `flanger_phaser`, `bitcrush`, `scratch_tone_play` · **Sampler (10):** 9 preset DSP sẵn có + file `.wav` tùy chỉnh tại `projects/<project>/samples/`. |
| **5. Nghe Thử Nhanh & Auto-QC** | Xuất clip mối nối ~30s (`noi_XX_YY.wav`), chạy kiểm định tự động Auto-QC (lệch nhịp `< 5 ms`, đè bass `≤ -12 dB`, đè vocal `≤ 0.30`, tụt lực, true peak `≤ 0.0 dBTP`) và vẽ biểu đồ `transition_plot.png`. Mỗi lần chỉnh sửa chỉ re-render đúng mối nối đó trong ~3 giây. |
| **6. PA Mastering & Bàn DJ Live 60fps** | Master 1 lượt cho **PA Club / Loa Hội Trường** (`-10.0 LUFS`) hoặc **Đăng Video / Streaming** (`-14.0 LUFS`) với trần `-1.0 dBTP`, tùy chọn Matchering 2.0, xuất clip so sánh A/B cân bằng `-12.0 LUFS`, trọn bộ file (`WAV 16-bit`, `FLAC 24-bit`, `.cue`, `tracklist.txt`) và Bàn DJ Live 60fps (`/:slug/play`). |

---

## Hình Ảnh Thực Tế Từ Web Studio (Song Ngữ `EN | VI`)

Toàn bộ ảnh dưới đây được chụp trực tiếp từ giao diện Web Studio đang chạy thực tế (mặc định tiếng Anh, hỗ trợ nút chuyển **`EN | VI`** tức thì trên cả 3 màn hình `/`, `/:slug`, và `/:slug/play`).

<table>
  <tr>
    <td width="50%">
      <strong>Quản Lý Project (<code>/</code>)</strong><br />
      Quản lý các set nhạc, kiểm tra trạng thái Mix Plan & profile xuất file, hoặc mở thẳng Live DJ Deck.<br /><br />
      <img src="docs/assets/01-projects-hub.png" alt="Projects Hub" />
    </td>
    <td width="50%">
      <strong>Bước 1 — Nhập Nhạc &amp; Kiểm Định Phổ Tần</strong><br />
      Ô dán link nhạc tổng quát + kéo thả file từ máy, kiểm định phổ tần cắt và gắn cờ Apollo.<br /><br />
      <img src="docs/assets/02-import-audit.png" alt="Import and Forensic Audit" />
    </td>
  </tr>
  <tr>
    <td width="50%">
      <strong>Bước 2 — Xử Lý AI &amp; Tách 4 Stems</strong><br />
      Chạy Apollo Universal + tách 4 stems + phân tích Beatgrid/Vocal trên máy local hoặc GPU thuê ngoài (SSH).<br /><br />
      <img src="docs/assets/03-ai-runner.png" alt="AI and Stems Runner" />
    </td>
    <td width="50%">
      <strong>Bước 3 — Bàn Nghe Duyệt Mối Nối &amp; 17 FX + Sampler</strong><br />
      Nghe sóng âm WaveSurfer, chọn 5 Base Transitions, tinh chỉnh 17 FX inline, gắn pad <code>.wav</code> và xem Auto-QC.<br /><br />
      <img src="docs/assets/04-transition-deck.png" alt="Transition Deck" />
    </td>
  </tr>
  <tr>
    <td width="50%">
      <strong>Bước 4 — Master Hội Trường &amp; Xuất File</strong><br />
      Chọn PA Club hoặc Streaming / Video, phối Matchering 2.0 và nghe so sánh A/B cân bằng -12 LUFS.<br /><br />
      <img src="docs/assets/05-master-export.png" alt="Master and Export" />
    </td>
    <td width="50%">
      <strong>Bàn DJ Live 60fps (<code>/:slug/play</code>)</strong><br />
      Mâm đĩa đôi 60fps đồng bộ trực quan theo từng điểm chuyển bài, hiệu ứng DJ và one-shot sampler.<br /><br />
      <img src="docs/assets/06-live-deck.png" alt="Live DJ Deck" />
    </td>
  </tr>
</table>

---

## Benchmark Khách Quan: Phục Hồi Opus So Với Bản Gốc Lossless (`Apollo Universal`)

Để kiểm chứng mức độ khôi phục dải tần cao từ nguồn nhạc nén lossy, script [`scripts/benchmark_opus_restoration.py`](scripts/benchmark_opus_restoration.py) tổng hợp một đoạn nhạc club chuẩn `14.0s` `44.1 kHz` stereo lossless (`136 BPM`, seed `20261224`), nén xuống luồng Opus suy hao `64 kbps` (`ffmpeg -c:a libopus -b:a 64k -cutoff 12000` — được `dijay.ingest.audit` phát hiện là `lossy_stream`, `needs_apollo=true`, ngưỡng cắt phổ `11,937.1 Hz`), giải mã qua `dijay.ingest.decoder` (`float32 44.1 kHz`, headroom `-4 dBTP`) và phục hồi bằng `dijay.ai.apollo.restore_with_apollo` (`apollo_model_uni.ckpt`). Cả bản Opus và bản phục hồi đều được căn chỉnh độ trễ codec (`0` sample) và cân bằng âm lượng về mức tham chiếu (`-14.664 LUFS`) trước khi đo.

![Biểu đồ phổ 3 tầng so sánh Lossless, Opus 64k và Apollo Restored](docs/assets/opus-vs-apollo-spectrogram.png)

### Kết Quả Đo Đạc Thực Tế ([`docs/audio/benchmark_metrics.json`](docs/audio/benchmark_metrics.json))

| Chỉ Số Đo Đạc Khách Quan | Opus Suy Hao (`64k`) | Đã Phục Hồi (`Apollo`) | Bản Gốc Lossless | Mức Cải Thiện Đo Được |
| :--- | :---: | :---: | :---: | :---: |
| **Sai Lệch Phổ Dải Cao (`12–21 kHz` LSD)** ↓ | `90.63 dB` | `13.63 dB` | `0.00 dB` | **Giảm `84.96%` sai lệch** |
| **Sai Lệch Phổ Toàn Dải (`50 Hz–21 kHz` LSD)** ↓ | `59.57 dB` | `10.02 dB` | `0.00 dB` | **Giảm `83.18%` sai lệch** |
| **Ngưỡng Cắt Phổ 99.5% Năng Lượng** ↑ | `11,938.5 Hz` (`11.9 kHz`) | `19,168.6 Hz` (`19.2 kHz`) | `21,307.8 Hz` (`21.3 kHz`) | **Khôi phục `77.17%` băng thông** |
| **Tỷ Lệ Năng Lượng Dải Cao (`14–21 kHz`)** ↑ | `0.000` | `0.114` | `1.000` | **Khôi phục `11.4%` năng lượng dải cao** |
| **Multi-Resolution STFT Loss** ↓ | `5.0726` | `1.0017` | `0.0000` | **Giảm `80.25%` tổn thất phổ** |

### Nghe So Sánh & Tự Tái Lập Benchmark

- **1. Bản Gốc Lossless Tham Chiếu:** [`docs/audio/sample_01_lossless_ref.wav`](docs/audio/sample_01_lossless_ref.wav)
- **2. Opus 64k Suy Hao (Đã cân bằng âm lượng):** [`docs/audio/sample_02_opus_64k.wav`](docs/audio/sample_02_opus_64k.wav)
- **3. Opus Sau Phục Hồi Apollo (Đã cân bằng âm lượng):** [`docs/audio/sample_03_opus_apollo_restored.wav`](docs/audio/sample_03_opus_apollo_restored.wav)

```bash
uv run --no-sync --with "torch>=2.4,<2.6" \
  --index https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match \
  python scripts/benchmark_opus_restoration.py
```

---

## Tài Liệu & Bộ Kỹ Năng Cho AI Agent

- **Hướng Dẫn Vận Hành & MCP cho AI Agent:** [AGENTS.vi.md](AGENTS.vi.md) | [English (AGENTS.md)](AGENTS.md)
- **Kiến Trúc, Nguyên Tắc DSP & Lộ Trình Phát Triển:** [DEVELOPMENT.vi.md](DEVELOPMENT.vi.md) | [English (DEVELOPMENT.md)](DEVELOPMENT.md)
- **Sổ Tay Vận Hành GPU Worker:** [worker/README.vi.md](worker/README.vi.md) | [English (worker/README.md)](worker/README.md)
- **Cấu Hình MCP Portable:** [`dijay-mcp.json`](dijay-mcp.json)
- **Skills Của AI Agent (`.agents/skills/`):**
  - [`set-curator`](.agents/skills/set-curator/SKILL.vi.md) ([EN](.agents/skills/set-curator/SKILL.md)) — Tuyển nhạc, cảnh báo phổ tần, xử lý bài lạc BPM, quản lý sample `.wav`
  - [`vast-gpu-runner`](.agents/skills/vast-gpu-runner/SKILL.vi.md) ([EN](.agents/skills/vast-gpu-runner/SKILL.md)) — Tự động thuê & chạy GPU batch tiết kiệm chi phí + bắt buộc `destroy` sau khi xong
  - [`dj-director`](.agents/skills/dj-director/SKILL.vi.md) ([EN](.agents/skills/dj-director/SKILL.md)) + [`fx-cookbook`](.agents/skills/dj-director/references/fx-cookbook.vi.md) ([EN](.agents/skills/dj-director/references/fx-cookbook.md)) — Đạo diễn mạch cảm xúc & sổ tay 17 FX + Sampler
  - [`transition-doctor`](.agents/skills/transition-doctor/SKILL.vi.md) ([EN](.agents/skills/transition-doctor/SKILL.md)) — Chẩn đoán & sửa mối nối theo phản hồi tai nghe + Auto-QC
  - [`pa-mastering-engineer`](.agents/skills/pa-mastering-engineer/SKILL.vi.md) ([EN](.agents/skills/pa-mastering-engineer/SKILL.md)) — Master PA Club / Streaming, Matchering 2.0 & kiểm tra A/B

<details>
<summary><strong>Tham Khảo Lệnh CLI Thủ Công (tùy chọn nếu bạn muốn tự chạy tay)</strong></summary>

```bash
git clone git@github.com:quangnv13/dijay.git && cd dijay
uv sync
cd web && npm install && npm run build && cd ..

# Khởi chạy Web Studio song ngữ EN/VI
uv run dijay serve --host 127.0.0.1 --port 8311

# Hoặc chạy từng bước qua CLI
uv run dijay init my_set
uv run dijay add my_set ./tracks/*.wav
uv run dijay enhance my_set --mode local_cpu --preset fast_demucs
uv run dijay analyze my_set
uv run dijay plan my_set --mode peak_party
uv run dijay preview my_set
uv run dijay render my_set
uv run dijay master my_set --profile pa_club --ab
```

</details>
