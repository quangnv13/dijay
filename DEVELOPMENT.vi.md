# DEVELOPMENT.vi.md — Kiến Trúc, Lộ Trình & Hướng Dẫn Phát Triển `dijay`

> **Ngôn ngữ:** [English (DEVELOPMENT.md)](DEVELOPMENT.md) | **Tiếng Việt**

> **Lưu ý:** Tài liệu này dành cho việc **chỉnh sửa code, fix bug, tối ưu DSP/AI, hoặc phát triển tính năng mới** cho `dijay`. Nếu bạn đang vận hành `dijay` để mix nhạc, chọn hiệu ứng DJ, chạy GPU batch hoặc mở Web Studio, hãy xem [AGENTS.vi.md](AGENTS.vi.md) ([English](AGENTS.md)).

> **Mục tiêu:** Xây dựng ứng dụng **Auto-DJ hoàn chỉnh (`dijay`)** chuyên cho **Set Nonstop Quẩy Liên Tục (Vinahouse, Vietmix, Club Remix)** — tự động tải nhạc chất lượng cao nhất có thể (không nén chồng), phục hồi nguồn lossy bằng AI + DSP, phân tích cấu trúc bài hát + lời vocal theo từng nhịp, tích hợp **MCP Server (`dijay-mcp`)** để **AI Agent trực tiếp đạo diễn thứ tự bài, phối 17 hiệu ứng DJ chuyên nghiệp & Beat-Synced One-Shot Sampler** (Bass Swap, Filter Sweep, Vocal Echo Out, Spiral, Loop Roll lặp chữ, Trans/Gate, Riser Build, Pitch Riser 8–16 bar, Pitched Snare Roll, Impact + Downlifter, Long Dub Echo, Echo Freeze, Flanger/Jet/Phaser, Bitcrush, Scratch/Tone Play, cùng Sampler Airhorn/Reggae Horn/Siren/Dub Siren/Police Siren/Laser Zap/Reverse Cymbal + Crash/Vocal Drop/Hype MC hỗ trợ `.wav` tùy chỉnh), đi kèm **Web Studio UI (EN/VI) + Live DJ Deck** và xuất bản **WAV PA-Ready** đủ lực đánh dàn loa hội trường/club — tối ưu cho người dùng **chỉ cần nghe duyệt bằng tai**.

---

## 0. Trạng Thái Kiến Trúc & Chế Độ Vận Hành (Full Suite + Pilot Mode)

> **Trạng thái hiện tại:** Toàn bộ 6 Phase lõi và bộ **Full Vinahouse/Club DJ FX Suite (17 FX Overlays + Beat-Synced DJ One-Shot Sampler R1–R5)** cùng **Web Studio song ngữ EN/VI** và **Generic Ingest UI (R3)** đã được triển khai đầy đủ trên DSP engine, `mix_plan.json` schema, Planner/MCP Server (`dijay-mcp`), FastAPI backend, và Web Studio UI (`TransitionDeckPage` + `LiveDeck`). Khi thử nghiệm nhạc mới, vẫn khuyến khích quy trình **Pilot 2–4 bài mẫu** để nghe duyệt nhanh bằng tai trước khi chạy batch lớn trên GPU cloud (như Vast.ai).

- **Quy trình Pilot ưu tiên:**
  1. Dựng nhanh lõi Phase 1 (`uv` Python 3.11 + `yt-dlp` zero-reencode + Audit/Spectrogram/True Peak + Decode `float32` headroom `-4 dBTP`) và chạy thử ngay trên 2–4 bài đầu trong list user gửi.
  2. Dựng nhanh `worker/setup_vast.sh` + `worker/gpu_batch.py` cho máy **GPU cloud (Vast.ai CUDA 12.x, vd: RTX 3090)** (dùng `/venv/dijay` Python 3.11 + PyTorch CUDA 12.4 qua `uv`, lưu ý disk trên Vast.ai là overlay tạm → luôn `rsync` cache về máy local `./projects/`).
  3. Chạy thử trọn chuỗi AI trên 2–4 bài đó: **Apollo Universal** (so sánh A/B trước/sau ở cùng `-12 LUFS`) → **Stems** (`BS-RoFormer` + `htdemucs_ft`) → **`allin1` + `Essentia` + `faster-whisper`** → tạo **Track Dossier**.
  4. Dựng nhanh **Mixing Engine + các hiệu ứng DJ đặc sắc + Clip Preview 30s (`noi_01_02.wav`, ...)** để user nghe duyệt trực tiếp bằng tai → tinh chỉnh chất lượng trước khi nhân rộng ra cả set lớn, MCP Server đầy đủ và Web Studio UI.
- **Môi trường GPU cloud / Vast.ai (cấu hình qua CLI/env — không hardcode trong code):**
  - **Quản lý chi phí Vast.ai (bắt buộc):** Biến môi trường `$VAST_KEY` đã kiểm chứng thao tác được với Vast.ai API/CLI. Khi **đã chạy xong batch AI, `rsync` toàn bộ cache kết quả về máy local (`./projects/`) và không còn cần dùng GPU nữa**, hãy **`destroy` luôn instance** để không tốn phí lưu trữ/nhàn rỗi.
  - **Tiêu chí tự chọn & tạo mới instance khi cần dùng lại:**
    - GPU: **RTX 3090 / 4090 / GPU ≥ 12–24 GB VRAM** ổn định, chi phí tối ưu, template PyTorch CUDA 12.4.
    - Ổ cứng: SSD NVMe khoảng **40–50 GB**, tốc độ đọc/ghi ổn định.
    - Băng thông mạng: **`≥ 500–1000 Mbps`**.
    - Sau khi tạo mới, chạy `worker/setup_vast.sh` để cài `/venv/dijay` + trọng số model rồi chạy batch, kéo cache về local và `destroy` sau khi hoàn tất.

---

## 1. Nghiên Cứu Nguồn Nhạc & Quy Tắc "Zero Extra Compression" (`yt-dlp`)

### 1.1. Giải đáp: Tải MP4 (Video) rồi tách nhạc có tốt hơn không?
**Kết luận kỹ thuật: KHÔNG TỐT HƠN — thậm chí thường TỆ HƠN và lãng phí băng thông.**

1. **Nền tảng video DASH tách riêng Audio và Video:**
   - Các video chất lượng cao (1080p/2K/4K) **không có file MP4 gốc chứa audio tốt hơn**. Khi tải MP4 1080p/4K, `yt-dlp` thực chất tải luồng video riêng + luồng audio riêng rồi ghép (mux) lại. Do đó tải video về rồi tách nhạc không bao giờ cho âm thanh tốt hơn tải thẳng luồng audio.
2. **3 cái bẫy khiến tải MP4 dễ bị giảm chất lượng:**
   - **Bẫy Progressive MP4 (format `18`):** File `.mp4` ghép sẵn cũ chỉ chứa audio **AAC 96–128kbps**, chất lượng kém hơn rõ rệt so với Opus.
   - **Bẫy Codec container `.mp4`:** Khi ép chọn `.mp4`, nhiều cấu hình tự rơi về luồng **AAC 128kbps (format `140`)** thay vì **Opus ~130–160kbps VBR (format `251`, container `.webm`)**. Về hiệu quả nén tâm thính học, Opus 130–160kbps vượt trội AAC 128kbps và MP3 128kbps (giữ dải cao ~18–20 kHz, transient tiếng kick gọn hơn).
   - **Bẫy nén chồng (Generation Loss):** Nếu tách nhạc bằng `ffmpeg` mà không dùng `-c:a copy` hoặc convert sang `.mp3`/`.m4a`, âm thanh bị nén lossy lần 2 → đục treble, nhòe kick.
3. **Bẫy luồng `-drc`:**
   - Một số nguồn trả về luồng audio có gắn nhãn `-drc` (*Dynamic Range Compression* — tính năng "Stable Volume"). Luồng này làm bẹt độ nảy của tiếng kick và drop. **Bắt buộc lọc bỏ mọi format `-drc`.**

### 1.2. Chiến lược tải tối ưu chất lượng (Tuyệt đối không nén lại)

| Nguồn | Thứ tự ưu tiên format (`yt-dlp`) | Ghi chú triển khai |
| :--- | :--- | :--- |
| **YouTube / YT Music** | 1. Format `774` (Opus ~256kbps, cần cookie YT Music Premium)<br>2. Format `141` (AAC 256kbps, Premium)<br>3. Format `251` (Opus ~130–160kbps, không DRC)<br>4. Format `140` (AAC 128kbps, không DRC) | • Không dùng `-x --audio-format mp3`!<br>• Giữ nguyên container gốc (`.webm`/`.m4a`/`.opus`) trong `raw/`.<br>• Lệnh chuẩn: `yt-dlp -f "774/141/251/bestaudio[format_id!*=drc]/bestaudio" --no-post-overwrites`<br>• Hỗ trợ tùy chọn `--cookies-from-browser` (hoặc `cookies.txt`) để kéo luồng 256kbps nếu user có Premium. |
| **SoundCloud** | 1. Original Download (`download` — file WAV/FLAC/MP3 320 gốc do producer mở)<br>2. SoundCloud Go+ (`hls_aac_256` / `aac_256`, cần cookie Go+)<br>3. Stream công khai cao nhất (`hls_aac_160` / `hls_opus` bitrate cao nhất) | • Lệnh chuẩn: `yt-dlp -f "download/bestaudio"` (kèm cookies nếu có).<br>• Quét metadata/description phát hiện link tải gốc (Google Drive / MediaFire / Hypeddit) để **gắn thông báo gợi ý** trên UI cho user tự lấy file gốc nếu muốn (không tự bypass cổng download/CAPTCHA). |
| **Local File** | WAV / FLAC / AIFF / MP3 320kbps | • Nhận trực tiếp, không transcode lossy.<br>• Tự động kiểm định phổ tần để phát hiện **Fake 320 / Fake WAV**. |
| **Nguồn không hợp lệ / không hỗ trợ** | Ném `UnsupportedSourceError("Source not supported")` | • `_detect_url_source()` kiểm tra chặt bằng `urllib.parse.urlparse()` (`http`/`https` + khớp host/subdomain chính xác) và bắt `YoutubeDLError` để API trả `422` / WS lỗi chung `"Source not supported"` mà không rò tên nền tảng hay chuỗi extractor. |

### 1.3. Quy tắc Giải mã An Toàn (Cứu Inter-Sample Peak / Clipping)
Nhiều luồng Opus/AAC sau khi giải mã có True Peak vọt lên **+2.6 đến +3.7 dBTP** (do bản gốc master sát 0 dBFS + dịch pha của nén lossy).
- **CẤM** giải mã trực tiếp sang số nguyên `int16` (sẽ gọt cụt toàn bộ phần trên 0 dB thành méo vuông / tiếng rè).
- **BẮT BUỘC** decode thẳng từ container gốc (`.webm`/`.m4a`/`.opus`/`.flac`) sang **32-bit float WAV (`pcm_f32le`), 44.1 kHz, Stereo** ngay bước đầu tiên:
  1. Đo True Peak (`dBTP`) và Integrated Loudness (`LUFS`) trên luồng `float32`.
  2. Áp dụng headroom động: hạ gain đầu vào sao cho đỉnh cao nhất ≤ `-4.0 dBTP` (tối thiểu hạ `-4 dB` nếu peak > `-1 dBTP`).
  3. Toàn bộ pipeline nội bộ (`decode -> Apollo -> Stems -> Time-stretch -> Mix -> Master`) **giữ nguyên `float32` 44.1 kHz**; chỉ chuyển xuống `int16` (kèm TPDF dithering) ở bước xuất file cuối cùng.

---

## 2. Kiến Trúc Hệ Thống & Phân Tầng Phần Cứng (Hybrid Local + Cloud GPU Worker)

### 2.1. Thực trạng phần cứng & ràng buộc môi trường
- **Máy Local (Dev / Orchestrator / DSP / Web UI):**
  - OS: Linux / macOS, CPU đa nhân (vd: Ryzen 7 5700G 8C/16T, 32GB RAM).
  - **Không ép chạy PyTorch ROCm trên iGPU yếu** — thiếu ổn định và chậm do băng thông DDR4. Máy local chạy CPU cho: quản lý tải nhạc, audit phổ tần, DSP (Rubber Band, Filter/Delay/EQ, PA Mastering), Auto-DJ mixing engine, FastAPI + Web Studio UI, và test nhanh 1–2 bài nếu không bật GPU cloud.
  - **Cảnh báo phiên bản Python:** Các thư viện ML/Audio (`torch`, `allin1`, `natten`, `essentia`, `audio-separator`, `pedalboard`, `pyrubberband`) yêu cầu **Python 3.11**. **Bắt buộc dùng `uv` với `.python-version` = `3.11`** để quản lý virtualenv.
  - Công cụ hệ thống cần có: `ffmpeg`, `ffprobe`, `rubberband`, `uv`, `node`, `npm`, `git`. `yt-dlp` nằm sẵn trong `pyproject.toml`.
- **Cloud GPU Worker (Vast.ai hoặc bất kỳ server GPU SSH nào — CUDA 12.1/12.4):**
  - **Template khuyên dùng trên Vast.ai:** Official **PyTorch (cuDNN Devel)** (`pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel` hoặc `2.5.1-cuda12.4-cudnn9-devel`), bật **SSH**, ổ cứng tối thiểu **40–50 GB**, băng thông mạng `≥ 300 Mbps`.
  - Đảm nhận toàn bộ tác vụ Neural Network nặng theo lô (batch) cho cả set 10–25 bài trong ~8–15 phút (tốn < \$0.10):
    1. **Apollo Universal AI** (vá lỗi nén Opus/AAC/MP3).
    2. **Stem Separation** (tách 4 lớp: `drums`, `bass`, `vocals`, `other`).
    3. **Music Structure & Beatgrid (`allin1`)** (phách 1, nhịp, cấu trúc intro/verse/chorus/drop/break/outro).
    4. **Word-Level Vocal Lyrics (`faster-whisper`)** chạy trên riêng stem `vocals` (~2–3 giây/bài trên GPU) → trích xuất chính xác **chữ nào hát ở bar/beat nào** để AI Agent chọn đúng từ làm `loop_roll` / `vocal_echo_out` và hiểu mood tiếng Việt!
  - Giao tiếp qua module `gpu_runner` hỗ trợ 2 chế độ:
    - `mode="vast_ssh"`: Tự động `rsync` các file `float32` chưa có cache lên GPU server qua SSH → chạy 1 lệnh `dijay-worker process-batch` → kéo cache kết quả về máy local.
    - `mode="local_cpu"`: Fallback chạy trực tiếp trên máy local (tự dùng CUDA/MPS nếu có, hoặc CPU).

### 2.2. Sơ đồ Luồng Dữ Liệu End-to-End

```text
[Music Links (Generic Paste) / Local Files]
                │
                ▼  STAGE 1: INGEST & FORENSIC AUDIT (Local CPU)
  • yt-dlp tải luồng gốc tốt nhất (loại -drc, KHÔNG convert MP3) hoặc nhận file local
  • Chặn URL không hợp lệ bằng UnsupportedSourceError ("Source not supported")
  • ffprobe + FFT cutoff + EBU R128 (LUFS, True Peak dBTP) + Hard-clipping scan
  • Tạo Spectrogram PNG + Phân loại: lossless_verified | high_320 | lossy_stream
  • Decode thẳng -> 44.1 kHz Stereo float32 WAV + Headroom (-4 dBTP ceiling)
                │
                ▼  STAGE 2: AI RESTORATION & STEMS (Cloud GPU SSH / Local Fallback)
  • [Chỉ chạy cho lossy_stream] Apollo Universal (apollo_model_uni.ckpt)
    - Overlap-Add: chunk 12s, overlap 2s, Hann window -> chống click & tràn VRAM
  • Tách 4 Stems (drums, bass, vocals, other):
    - Preset "pro" (GPU 24GB+): BS-RoFormer (tách Vocals siêu sạch) + htdemucs_ft (tách Instrumental -> drums/bass/other)
    - Preset "fast": htdemucs_ft 4-stem trực tiếp
  • Cache toàn bộ stems theo SHA-256 của file gốc (FLAC 24-bit hoặc WAV float32)
                │
                ▼  STAGE 3: MUSIC INTELLIGENCE & AI DJ DIRECTOR (MCP Server)
  • allin1: BPM, Beats, Downbeats (phách 1), Segments (intro/verse/chorus/drop/break/outro)
  • Essentia (edma profile): Musical Key -> Camelot Wheel (1A..12B)
  • Vocal Activity Map + faster-whisper Word Timestamps trên stem Vocals
  • Tạo "Track Musical Dossier" (JSON chuẩn theo từng Bar + danh sách điểm Cue đẹp + lời/chữ nổi bật)
  • MCP Server (dijay-mcp): AI Agent đọc hồ sơ toàn bộ bài -> sắp xếp set quẩy (Peak-Time Nonstop:
    Vietmix 128-132 -> Vinahouse 134-140, cảnh báo nếu có bài lạc dải nhịp > ±6%), chọn tổ hợp hiệu ứng,
    track_b_entry_mode & đường cong/tốc độ crossfader theo cặp -> validate gối bài & xuất mix_plan.json
                │
                ▼  STAGE 4: PRO DJ MIXING ENGINE, 17 FX + SAMPLER & AUTO-QC (Local CPU, float32)
  • Time-stretch: pyrubberband (R3 Finer engine, giữ nguyên độ đanh của kick)
  • Base Transitions: bass_swap | drop_cut | virtual_extended_mix | vocal_bridge_mashup | drop_to_breakdown
  • Chế độ vào bài B: transition_start (cũ) | cue_in_at_swap | start_zero_at_swap
  • Đường cong & Tốc độ Crossfader: auto | smooth_cosine | equal_power | linear | fast_slam | sharp_cut
    × auto | slow | medium | fast | slam | instant (+ tùy chọn crossfader_beats trong (0, 64])
  • Signature DJ FX Overlays (17 FX khóa chặt beatgrid, tối đa 2 FX/mối nối):
    - Core (9): filter_sweep | vocal_echo_out | spiral_out | loop_roll | trans_gate
                riser_build | reverb_wash | vinyl_brake | backspin
    - Long Build & Release (R1): pitch_riser (8-16 bar) | pitched_snare_roll | impact_downlifter
    - Echo & Freeze (R2): long_dub_echo (2-4 bar, fb 0.75-0.85) | echo_freeze
    - Modulation & Turntable (R4): flanger_phaser | bitcrush | scratch_tone_play
  • Beat-Synced One-Shot Sampler (R3, DSP + custom .wav tại projects/<project>/samples/):
    - airhorn | reggae_horn | siren | dub_siren | police_siren | laser_zap
      reverse_cymbal_crash | vocal_drop | hype_mc | custom_wav
  • Automated Transition QC (thích ứng theo chế độ): tự đo bass_clash_db, vocal_clash, beat_offset_ms, energy_dip (trước swap + toàn vùng + chống im lặng sau swap), true_peak
    + vẽ biểu đồ transition_plot.png để AI Agent tự sửa lỗi kỹ thuật trước khi đưa user nghe!
                │
                ▼  STAGE 5: FAST AUDITION LOOP (Dành cho người "chỉ biết nghe")
  • Xuất riêng từng clip mối nối ~30s (noi_01_02.wav, noi_02_03.wav...)
  • User nghe lướt 3–5 phút trên Web UI -> chỉnh preset / dịch cue ±4,±8 nhịp -> re-render riêng mối đó trong ~3s
                │
                ▼  STAGE 6: PA-READY MASTERING & EXPORT (Local CPU)
  • Chạy DUY NHẤT 1 LẦN trên file WAV float32 tổng của cả set:
    - Optional Matchering 2.0 (blended reference mastering theo bài Vinahouse WAV mẫu)
    - HPF 28–30 Hz -> Sub-harmonic Bass (40–60 Hz) + Kick Punch (90–110 Hz)
    - Dynamic De-harsh (2.5–4.5 kHz) -> HF Air Exciter (10–18 kHz, 10–15% wet)
    - True Peak Limiter:
      * Profile pa_club (PA Club / Loa Hội Trường): -10.0 LUFS, -1.0 dBTP
      * Profile youtube (Streaming / Video): -14.0 LUFS, -1.0 dBTP
  • Export: WAV 16-bit 44.1kHz (USB/CDJ/Mixer) + FLAC 24-bit + .cue + Tracklist Timestamps
```

---

## 3. Chi Tiết Kỹ Thuật Từng Module

### 3.1. Stage 1 — Ingest & Forensic Audio Audit (`src/dijay/ingest/`)
- **Downloader (`downloader.py`):**
  - Wrapper quanh `yt-dlp` Python API.
  - Ghi lại đầy đủ nguồn gốc trong `track_meta.json` (`source_url`, `extractor`, `format_id`, `acodec`, `abr`, `asr`, `original_ext`, `title`, `uploader`, `duration`, `detected_external_download_links`).
  - Dùng `UnsupportedSourceError("Source not supported")` với `_detect_url_source()` kiểm tra chặt `urlparse()` + khớp host/subdomain chính xác và bắt `YoutubeDLError` để không rò thông tin extractor/nền tảng.
  - Không bao giờ tải video hay nén lại sang MP3.
- **Forensic Auditor (`audit.py`):**
  - Đo `ffprobe` codec/sample_rate/bit_depth.
  - Tính **Spectral Rolloff / Cutoff Frequency (99.5% energy rolloff trên các đoạn high-energy / Drop)** để phân biệt:
    - `lossless_verified`: file PCM/FLAC và năng lượng phổ vươn ≥ 20.5 kHz → **Skip Apollo**.
    - `high_320_verified`: MP3 320 / AAC 256 / Opus 256 và phổ ≥ 19.0 kHz → **Skip Apollo** (có flag `--force-apollo` nếu muốn).
    - `lossy_stream`: luồng Opus/AAC ~128–160k hoặc Fake 320/Fake WAV (cutoff < 19 kHz) → **Enable Apollo**.
  - Đo EBU R128 (`LUFS`, `LRA`, `True Peak dBTP`) và **Hard Clipping Detector** (tỷ lệ mẫu chạm trần liên tiếp ≥ 3 samples) → gắn cờ `warning_clipping` nếu `true_peak > +2.0 dBTP` hoặc bị flat-top sẵn từ nguồn.
  - Xuất `spectrogram.png` (`ffmpeg -lavfi showspectrumpic=s=1280x720:legend=1`) để hiển thị trong Web UI.
- **Safe Decoder (`decoder.py`):**
  - Decode thẳng từ file gốc sang `44100 Hz`, Stereo, `pcm_f32le` (dùng `soxr` resampler của ffmpeg: `-af "aresample=44100:resampler=soxr:precision=28,volume={headroom_db}dB"`).
  - Nếu phát hiện clipping nhẹ, tùy chọn chạy soft de-clipper nhẹ trước khi qua AI.

### 3.2. Stage 2 — AI Restoration & Stem Separation (`src/dijay/ai/` & `worker/`)
- **Apollo Universal (`apollo.py`):**
  - Model chuẩn: **`apollo_model_uni.ckpt`** (~147 MB, Lew's Universal Super Resolution từ `patriotyk/Apollo` trên Hugging Face; mã nguồn kiến trúc từ `JusperLee/Apollo`), phân giải qua `resolve_apollo_checkpoint()` (hỗ trợ cả cache local `models/apollo/` lẫn tự tải từ Hugging Face).
  - **Không dùng** checkpoint MP3-only gốc của JusperLee cho nguồn Opus.
  - Đầu vào bắt buộc: `44.1 kHz float32` đã hạ headroom `-4 dBTP`.
  - **Overlap-Add Engine:** Chia bài thành các chunk 12 giây, overlap 2 giây, dùng cửa sổ Hann/cosine fade-in/out đối xứng để triệt tiêu hoàn toàn tiếng "tách" ở ranh giới chunk.
  - Hỗ trợ `torch.amp.autocast('cuda', dtype=torch.bfloat16)` trên GPU CUDA Ampere+ (RTX 3090/4090) để đạt tốc độ ~10–25 giây/bài.
- **Stem Separation (`stems.py`):**
  - Tách thành đúng 4 stem chuẩn hóa: `drums`, `bass`, `vocals`, `other` (cùng sample rate `44.1 kHz`, cùng độ dài mẫu tuyệt đối).
  - **Chiến lược chất lượng cao nhất (`pro_hybrid`, mặc định trên GPU 24GB+):**
    1. Dùng `audio-separator` + **BS-RoFormer** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt` hoặc bản SOTA tương đương) tách ra `vocals` cực sạch và `instrumental` (= `mix - vocals`).
    2. Dùng **`htdemucs_ft`** chạy trên `instrumental` để tách thành `drums`, `bass`, `other` (đảm bảo tổng 4 stem tái tạo lại rất sạch và vocal gần như không dính nền khi làm Vocal Echo Out / Virtual Extended Mix).
  - **Chiến lược nhanh (`fast_demucs`, dùng cho CPU hoặc chạy gấp):** `htdemucs_ft` 1 lượt ra 4 stem.
  - **Stem-Level Micro-Enhancement (`stem_dsp.py`, chạy nhẹ nhàng trước khi lưu hoặc trong lúc mix):**
    - `bass`: HPF 28 Hz + nén nhẹ kiểm soát sub.
    - `drums`: Transient punch nhẹ (tùy chọn cấu hình theo gu Vinahouse).
    - `vocals`: De-harsh nhẹ vùng 2.5–4 kHz.
    - **Nguyên tắc:** Không đẩy volume kịch trần ở bước từng bài lẻ; giữ headroom sạch để lúc 2 bài đánh chồng không bị méo.

### 3.3. Stage 3 — Music Intelligence, Track Dossier & AI DJ Director (`src/dijay/analysis/`, `planner/`, `mcp/`)
- **Beatgrid & Structure (`structure.py`):**
  - Dùng `allin1` (PyTorch) để trích xuất: `bpm`, `beats[]`, `downbeats[]` (phách 1), và `segments[]` (`start`, `end`, `label`: `intro`, `verse`, `chorus`, `inst`/`drop`, `break`, `outro`).
  - Post-processing chuyên biệt cho nhạc quẩy Việt (Vinahouse/Vietmix):
    - Chuẩn hóa **Half-time / Double-time BPM** (ví dụ bài Vinahouse 138 BPM bị bắt nhầm thành 69 BPM → tự nhân đôi về dải 124–150 BPM).
    - Tính **Energy Curve theo từng bar (4 beats)** trên tổng hợp `drums + bass` để nhận diện chính xác đâu là **Drop thật** (năng lượng kick + bass tăng vọt), **Build-up** và **Breakdown** (mất kick/bass).
- **Key & Camelot (`harmony.py`):**
  - Dùng `Essentia` (`KeyExtractor` với `profileType='edma'`) → chuyển sang mã **Camelot Wheel** (`1A`–`12B`) kèm độ tin cậy `strength`.
- **Vocal Activity Map & Word-Level Lyrics (`vocal_map.py`, `lyrics.py`):**
  - Tính RMS theo từng beat trên riêng stem `vocals` để định vị chính xác câu hát & khoảng lặng giữa 2 câu (`Vocal-Aware Cut`).
  - Chạy **`faster-whisper` (large-v3-turbo, language="vi" / auto)** ngay trên stem `vocals` sạch tại GPU (~2–3s/bài) để trích xuất **word-level timestamps gắn vào đúng số Bar/Beat** → giúp AI Agent thấy rõ:
    - Mood & chủ đề bài hát (nhạc bay sung vs nhạc tình phiêu).
    - **Hook/từ đắt giá ngay trước Drop hoặc cuối điệp khúc** (VD: bar 71 beat 4 có từ *"lên"* / *"bay"* / *"đêm nay"*) để chọn chuẩn xác làm `loop_roll` hoặc `vocal_echo_out` mà không lặp nhầm đuôi chữ vô nghĩa!
- **Hồ Sơ Âm Nhạc cho AI (`Track Musical Dossier`):**
  - Mỗi bài hát được tóm tắt thành 1 file JSON giàu ngữ nghĩa theo từng Bar (nhẹ token, dễ đọc cho LLM):
    - Thông số tổng quan: `bpm`, `camelot`, `energy_avg`, `energy_peak`, `source_tier`, `warnings`.
    - Bản đồ cấu trúc từng đoạn kèm `vocal_density` và `kick_bass_energy`.
    - Danh sách **Clean Exit Candidates** (điểm ra đẹp của bài A) & **Clean Entry Candidates** (điểm vào đẹp của bài B) đã snap sẵn vào Downbeat + khoảng lặng câu hát, kèm 2–3 từ hát cuối ngay trước điểm đó.
- **Thuật toán Sắp Xếp Cơ Sở & Gợi Ý Theo Cặp (`planner/sequencer.py`, `planner/cue_selector.py` — Mặc định `peak_party`):**
  - Tối ưu riêng cho **Set Quẩy Liên Tục (Vietmix 128–132 → Vinahouse 134–140 BPM)**: giữ mạch năng lượng tăng dần và duy trì cao trào xuyên suốt, **không trộn Deephouse chậm chen ngang làm tụt mood** (nếu trong danh sách có bài lạc nhịp quá xa `> ±6%` BPM so với cụm chính, hệ thống tự động **gắn cờ cảnh báo** để user quyết định bỏ ra set khác hoặc đưa về đầu/cuối làm intro/outro riêng).
  - Trong dải BPM quẩy: chạy thuật toán đồ thị tối ưu **Camelot Wheel** (`dist=0` > `±1` > `A↔B` > `+2 energy boost`) + chênh lệch BPM tối thiểu (ưu tiên `< 3%` cho track lossy) + Energy Arc tăng nhiệt dần (Vietmix mở máy → Vinahouse đẩy đỉnh).
  - **Validate Gối Bài Giữa Theo Chế Độ (`sequencer.py`):** Dùng `compute_post_swap_bars(tb) = 1 if tb <= 1 else tb - (tb // 2)` và `compute_next_min_cue_out_bar(prev_tr)` (`cue_in_bar + transition_bars` cho `transition_start`, `cue_in_bar + post_swap_bars` cho `cue_in_at_swap`, `1 + post_swap_bars` tinh chỉnh theo `structures[tid]["downbeats"]` và `post_swap_in_sec` cho `start_zero_at_swap`).
  - **Gợi Ý Crossfader & `at_swap` Theo Cặp (`cue_selector.py`):** `_recommend_crossfader` chọn đường cong/tốc độ/`crossfader_beats` theo `base_transition`, khoảng cách Camelot và `vocal_clash_risk`; `check_pair_compatibility` gợi ý `start_zero_at_swap`/`cue_in_at_swap` khi bar 1 mở nhẹ/có vocal; `build_transition_suggestions` thêm thẻ `swap_cue_in_entry` và `cold_start_0s`, trong khi `select_transition_spec` vẫn giữ mặc định `(transition_start, auto, auto, None)` để tương thích ngược.
- **MCP Server (`src/dijay/mcp/server.py` — `dijay-mcp` dùng `FastMCP` over `stdio`):**
  - Biến AI Agent thành **DJ Director thực thụ** có khả năng tự đọc nhạc, tự xếp setlist, tự phối hiệu ứng và tự kiểm định trước khi đưa bạn nghe:

  | MCP Tool | Chức năng cho AI Agent |
  | :--- | :--- |
  | `dijay_list_tracks(project)` | Liệt kê toàn bộ track: tên, BPM, Camelot, độ dài, năng lượng, chất lượng nguồn & cảnh báo clipping/lạc BPM. |
  | `dijay_get_track_dossier(project, track_id)` | Đọc hồ sơ chi tiết theo từng Bar: cấu trúc intro/drop/outro, vocal map, lời hát theo bar, danh sách điểm Cue-In / Cue-Out đẹp. |
  | `dijay_check_pair(project, track_a, track_b)` | Kiểm tra độ hợp tông Camelot, `%` kéo BPM, rủi ro đè vocal, gợi ý tổ hợp Base/FX cùng `recommended_track_b_entry_mode`, `recommended_crossfader_curve`, `recommended_crossfader_speed`, `recommended_crossfader_beats`. |
  | `dijay_suggest_order(project, mode="peak_party")` | Chạy bộ giải toán học tạo bản nháp thứ tự bài (BPM + Camelot + Energy) để AI Agent xem và tinh chỉnh thêm theo cảm xúc/lời bài hát. |
  | `dijay_list_fx_catalog()` | Liệt kê danh mục đầy đủ 5 Base Transitions, 17 FX Overlays (tên tham số, defaults, dải hợp lệ), Sampler Presets, `track_b_entry_modes`, `crossfader_curves`, `crossfader_speeds` và `crossfader_beats`. |
  | `dijay_list_samples(project)` | Liệt kê các file `.wav` sampler có trong `projects/<project>/samples/`. |
  | `dijay_set_mix_plan(project, plan)` | Lưu `mix_plan.json` sau khi tự động validate toàn bộ luật an toàn (BPM ≤ ±6%, snap downbeat, giới hạn `crossfader_beats` `(0, 64]`, luật gối bài giữa theo chế độ, cấm trùng 2 bass, đa dạng hiệu ứng, validate `wav_path` sampler). |
  | `dijay_update_transition(project, index, ...)` | Sửa **đúng 1 mối nối** (đổi preset, `track_b_entry_mode`, `crossfader_curve`, `crossfader_speed`, `crossfader_beats`, `clear_crossfader_beats`, thêm/bớt FX overlays kèm `params`, dịch cue ±4/±8 nhịp, cập nhật `sampler_events`) theo góp ý tự nhiên của user. |
  | `dijay_set_sampler_events(project, sampler_events, transition_index=None)` | Cập nhật các one-shot sampler events khóa beatgrid cho một mối nối (`transition_index`) hoặc toàn set (`MixPlan.sampler_events`). |
  | `dijay_render_preview(project, index)` | Render nhanh clip mối nối ~30s (`noi_XX_YY.wav`) trong ~2–5 giây. |
  | `dijay_qc_transition(project, index)` | **Tự kiểm định chất lượng mối nối (Auto-QC):** đo `beat_offset_ms`, `bass_clash_db`, `vocal_clash_score`, `energy_dip_db`, `true_peak_dbtp` + sinh ảnh `transition_plot.png` (biểu đồ chồng Bass/Vocal/Energy của bài A & B) để Agent tự soi lỗi và sửa trước khi gửi user nghe! |
  | `dijay_render_master(project, profile="pa_club")` | Render toàn bộ set `float32` (tự nhận diện thay đổi `samples/*.wav`) + chạy PA Mastering + xuất WAV/FLAC/`.cue`/`tracklist.txt`. |

### 3.4. Stage 4 — Pro DJ Mixing Engine & Composable FX (`src/dijay/mixer/`)
- **Time-Stretching (`stretch.py`):**
  - Dùng `pyrubberband` (liên kết thư viện `rubberband` C++ có sẵn trên máy) với tùy chọn **R3 Finer (`--fine` / `engine=finer`)** và giữ nguyên transient trống (`crisp`/percussive) để không làm nhòe tiếng kick Vinahouse.
  - **BPM Ramp thông minh:** Kéo nhịp mượt dần về BPM đích trong suốt đoạn chuyển (không nhảy bậc đột ngột).
  - **Giới hạn an toàn:** Không kéo vượt quá `±6%` (mặc định cảnh báo từ `±5%`).
- **Kiến trúc Trộn 2 Lớp (Composable Transitions = 1 Base Transition + 0..2 FX Overlays):**
  - **Nhóm A — Base Transitions (Cơ chế ghép bài gốc):**
    1. **`bass_swap`:** Gối 16–32 beats; bài B vào tắt stem `bass` (và mute `vocals` nếu bài A đang hát), đúng **phách 1 điểm giữa** cắt sạch `bass` bài A và bật full `bass` bài B trong 1–2 beat.
    2. **`drop_cut` (Slam Drop):** Dựng build-up 4–8 nhịp cuối bài A rồi cắt dứt khoát tại phách 1 để thả thẳng Drop bùng nổ của bài B (cực cháy cho Vinahouse!).
    3. **`virtual_extended_mix`:** Khi bài B vào lời ngay từ bar 1–8, tự động mute stem `vocals` bài B trong đoạn gối trống, đúng phách 1 bài A rút ra mới mở `vocals` bài B trọn câu.
    4. **`vocal_bridge_mashup`:** Khi 2 bài hợp tông Camelot (`dist ≤ 1`), giữ nguyên câu hát/hook cuối của stem `vocals` bài A bay chồng lên nền `drums + bass + other` intro/drop bài B!
    5. **`drop_to_breakdown`:** Tắt hẳn trống bài A rồi thả vào đoạn breakdown không trống / vocal mộc của bài B (dùng để chuyển dải BPM lớn hoặc tạo khoảng nghỉ lấy hơi giữa set).
  - **Nhóm B — Signature DJ FX Overlays (17 hiệu ứng khóa chặt theo BPM/Beatgrid, `max_length=2`/mối nối):**
    - *Core Overlays (9):*
      1. **`filter_sweep`:** Resonant HPF/LPF/BPF quét mượt (SVF `float64` không zipper noise) mặc định `30 Hz → 2200 Hz` (`direction="hpf_up"`, `q=1.2`, `block_size=64`).
      2. **`vocal_echo_out`:** Tách `grab_beats=1.5` cuối stem `vocals` bài A → BPM-synced Stereo Ping-Pong Delay (`delay_beats=0.75`, `feedback=0.55`) + Reverb + HPF `300 Hz`, ngân vang `tail_beats=6.0` phủ lên intro bài B.
      3. **`spiral_out`:** Hiệu ứng Pioneer DJM Spiral — Delay lặp đồng bộ BPM (`delay_beats=0.5`, `feedback=0.58`, `num_taps=6`) kết hợp **pitch-shift nhích cao dần** (`pitch_step_semitones=0.5`).
      4. **`loop_roll`:** Cắt lát 1 beat (snap theo onset chữ vocal hoặc trống), lặp dồn `subdivisions=(1.0, 0.5, 0.25, 0.125)` trong `total_beats=4.0` kèm quét HPF `80 → 1800 Hz` lên dần trước Drop.
      5. **`trans_gate`:** Hiệu ứng Trans / Rhythmic Gate chặt âm thanh chớp giật (`subdivision_beats=0.5`, `depth=0.92`, `duty_cycle=0.5`, cạnh cosine `edge_ms=6.0`) trên `gate_beats=4.0`.
      6. **`riser_build`:** Tự tổng hợp White Noise Up-Sweep (`150 → 9500 Hz`) kèm tùy chọn Snare Roll (`include_snare_roll=True`, `level_db=-12.0`).
      7. **`reverb_wash`:** Tăng dần Wet Reverb (`wet_start=0.10 → wet_end=0.85`, `room_size=0.88`) + cắt dần low-end (`30 → hpf_end_hz=600 Hz`) rồi cắt phách 1 gọn gàng.
      8. **`vinyl_brake` & `backspin`:** Hãm mâm đĩa giảm tốc về 0 (`duration_sec=0.65`, `curve_power=1.6`) hoặc kéo đĩa ngược (`duration_sec=0.45`, `speed=3.5`).
    - *R1 — Long Build-up & Release FX (3):*
      9. **`pitch_riser`:** Synth Uplifter kiểu Pioneer Mobius Saw / Vocal Loop (`bars=8` trong `8..16`, `mode="hybrid"|"synth"|"vocal_loop"`, `start_hz=110.0`, `end_hz=1760.0`, `pitch_semitones_end=12.0`, `detune_cents=14.0`, `level_db=-12.0`), dùng phase-accumulated stereo supersaw + SVF sweep mở dần đến `swap_sample`.
      10. **`pitched_snare_roll`:** Snare Roll tăng tốc theo subdivision `1/4 → 1/8 → 1/16` (`subdivisions=[1.0, 0.5, 0.25]`, tùy chọn `final_1_32`, `roll_beats=16.0`) đồng thời tăng cao độ từ `start_pitch_semitones=0.0` lên `end_pitch_semitones=12.0` (`level_db=-10.5`) ngay trước Drop.
      11. **`impact_downlifter`:** Sub-boom (`boom_enabled=True`, `85 → 32 Hz`) ghép đuôi white-noise exhaust HPF/SVF quét xuống (`11000 → 220 Hz`, `downlifter_beats=8.0`, `level_db=-10.5`), hạ cánh **đúng Beat 1 của Drop bài B (`swap_sample`)**. **QC Invariant:** chỉ cộng vào `mixed` và `bus_b` (không cộng vào `bus_a`) để không làm sai lệch phép đo `bass_swap_attenuation_db` và `bass_clash_db`.
    - *R2 — Long Dub Echo & Echo Freeze (2):*
      12. **`long_dub_echo`:** Dub Echo kéo dài 2–4 bars (`tail_beats=12.0` trong `8..16`, `grab_beats=2.0`, `delay_beats=0.75`, `feedback=0.80` trong dải đặc trưng `0.75..0.85`), áp dụng cho `"vocals"`, `"full_mix"`, hoặc `"both"` (mặc định). Dùng **Butterworth HPF bậc 6 tại `>= 260 Hz`** (`hpf_start_hz`) và LPF giảm dần mỗi tap (`lpf_start_hz=9000 → lpf_end_hz=1100 Hz`) để đuôi echo kéo qua intro bài B mà không rò năng lượng `< 120 Hz` vào `bus_a`.
      13. **`echo_freeze`:** Bắt âm tiết/nốt cuối **trước điểm đóng băng `f0` (causal slice)** (`target="both"|"vocals"|"other"`, `grab_beats=0.75`, `freeze_beats=8.0`, `delay_beats=0.25`, `feedback=0.90`, `hpf_hz=280.0`, `lpf_hz=6500.0`, `reverb_wet=0.55`) thành đuôi ngân ổn định RMS, duck `a_drums`/`a_bass` trong `[f0, swap_sample)` và cắt sạch bằng cosine `cut_fade_ms=10.0` ngay trước Drop.
    - *R4 — Modulation, Texture & Turntable FX (3):*
      14. **`flanger_phaser`:** Quét jet-plane / phaser đồng bộ BPM (`mode="flanger"|"jet"|"phaser"`, `cycle_bars=2.0`, `rate_hz=None`, `depth=0.75`, `feedback=0.65`, `centre_frequency_hz=1200.0`, `mix=0.65`, `hpf_hz=120.0`).
      15. **`bitcrush`:** Giảm bit & decimation kiểu retro/EDM (`bit_depth=6.0`, `downsample_factor=4.0`, `mix=0.75`, `sweep=True` quét tăng dần độ vỡ). Trong `render_transition`, cả `flanger_phaser` và `bitcrush` chỉ xử lý `a_drums`, `a_other`, `a_vocals` (**loại trừ `a_bass`**) để giữ phase và lực sub-bass sạch.
      16. **`scratch_tone_play`:** Giả lập Baby Scratch / Transform fader-chop / Tone Play nhảy cao độ theo nhịp (`mode="baby_scratch"|"transform"|"tone_play"|"combo"`, `scratch_beats=4.0`, `subdivision_beats=0.5`, `pitch_pattern=[0, 2, 4, 7]`, `speed_depth=1.8`).
  - **Nhóm C — Beat-Synced DJ One-Shot Sampler (`src/dijay/mixer/sampler.py`, R3):**
    - Hỗ trợ 10 `SamplerSoundType`: `airhorn`, `reggae_horn`, `siren`, `dub_siren`, `police_siren`, `laser_zap`, `reverse_cymbal_crash`, `vocal_drop`, `hype_mc`, và `custom_wav`.
    - Hai chế độ định vị trong `SamplerEventSpec`:
      1. **Theo mối nối (`TransitionSpec.sampler_events`, max 8/mối nối, hoặc `MixPlan.sampler_events` có `transition_index`):** neo tại `SamplerAnchor` (`transition_start`, `swap`, `transition_end`) + `beat_offset` (`-64..64`) snap vào `snap_subdivision` (mặc định `0.25` = `1/16` beat).
      2. **Theo vị trí bài (`MixPlan.sampler_events`, max 64/set, có `track_id`):** neo theo `(track_id, bar, beat)` (`1.0 <= beat < 5.0`), nội suy tuyến tính chính xác qua map từng đoạn `(src_start, src_end) -> (out_start, out_end)` của `render_full_mix` và preview context.
    - **Tổng hợp DSP & Nạp `.wav` tùy chỉnh (`projects/<project>/samples/`):** `custom_wav` bắt buộc có `wav_path`; mọi preset khác (đặc biệt `vocal_drop`, `hype_mc`) tự động ưu tiên nạp `.wav` nếu `wav_path` được chỉ định, hoặc fallback sang DSP synthesis nếu `wav_path=None`. Hỗ trợ `pitch_semitones` (`-12..12` qua `pedalboard.PitchShift`), `gain_db` (`-36..6`, mặc định `-6.0`), `duration_beats`, chuẩn hóa về `44100 Hz` stereo `float32` (headroom `-3 dBFS` trước khi nhân `gain_db`), chống path-traversal (`..`, `\`, `\x00`, ngoài `samples/` / `project_root`, giới hạn `<= 50 MB`).
    - **Pre-roll Alignment & Rolling Pre-Flush:** `reverse_cymbal_crash` trả về `trigger_offset_samples` để phần swell đi trước beat đích và tiếng crash rơi **đúng vào target beat**; `_StreamingWavWriter` giữ rolling lookback buffer (tối đa `<= 32 beats` + safety margin) để chèn sampler có `beat_offset < 0` hoặc `trigger_offset_samples > 0` xuyên ranh giới chunk mà vẫn đảm bảo streaming RAM thấp.
- **Tự động tránh nhàm chán:** Không lặp lại cùng 1 tổ hợp hiệu ứng quá 2 lần liên tiếp; luân phiên mượt mà giữa chuyển êm (`bass_swap + vocal_echo_out` / `long_dub_echo`) và chuyển bùng nổ (`loop_roll + riser_build + drop_cut`, `pitch_riser + impact_downlifter`, hoặc `echo_freeze` / `scratch_tone_play`).
  - **Chế độ vào bài B & Đường cong / Tốc độ Crossfader (`fx.py`, `transitions.py`, `engine.py`, `exporter.py`):**
    - *Lưới Swap Dùng Chung:* `compute_transition_grid()` và `compute_swap_sample()` trong `transitions.py` được `engine.py` import dùng chung để `build_preview_context_with_buses` và `render_full_mix` tính cùng một `swap_sample` trước khi cắt bài B (`_compute_track_b_entry_window`). `exporter.py` `resolve_track_timings` Priority 3 phản chiếu đúng công thức `start_sample_b` và `solo_start_sample`, và `mix_timeline.json` ghi thêm danh sách `"transitions"` (`start_sec`, `swap_sec`, `end_sec`, `xf_start_sec`, `xf_end_sec`, `track_b_entry_mode`, `crossfader_curve`, `crossfader_speed`, `crossfader_beats`, `resolved_crossfader_curve`) cùng metadata trên các track vào.
    - *Chế độ `at_swap` (`cue_in_at_swap` / `start_zero_at_swap`):* `[0, swap_sample)` giữ toàn bộ stem bài B bằng `0.0`; `[swap_sample, overlap_n)` phát đủ cả 4 stems ở mức `1.0` sau cạnh chống click raised-cosine `<= 2.0 ms` (`<= 88` mẫu ở `44.1 kHz`), bắt đầu từ `cue_in_sample` (`cue_in_at_swap`) hoặc `0.00s` (`start_zero_at_swap`, trong khi hiệu chuẩn BPM vẫn neo quanh `cue_in_bar`).
    - *Đường cong & Tốc độ Crossfader (R3):* `crossfader_curves()` (`fx.py`) triển khai `smooth_cosine`, `equal_power`, `linear`, `fast_slam` (`w = t^3` equal-power), và `sharp_cut` (viền equal-power chống click). `resolve_crossfader_window()` (`transitions.py`) phân giải `slow` (toàn vùng), `medium` (~8 beats ở tâm), `fast` (~2 beats ở tâm), `slam` (~0.5 beat kết thúc tại `swap_sample`), `instant` (~15 ms kết thúc tại `swap_sample`), và `crossfader_beats`. Trên `bass_swap`, `env_a_bass` bị chặn theo `env_a_xf` để sub-bass tắt sạch trước `swap_sample`, còn `filter_sweep` và `reverb_wash` tự dời sang vùng trước swap (`[swap_sample - 4 * beat_n, swap_sample)`) khi `xf_end <= swap_sample`. Khi đặt `(transition_start, auto, auto, None)`, `render_transition` chạy đúng nhánh DSP cũ khớp từng bit.
- **Automated Transition QC (`src/dijay/mixer/qc.py`):**
  - Sau khi render preview mỗi mối nối, tự động phân tích 5 chỉ số kỹ thuật: `beat_offset_ms` (< 5 ms), `bass_clash_db` (≤ -12 dB), `vocal_clash_score` (≤ 0.30), `true_peak_dbtp` (≤ 0.0 dBTP), và `energy_dip_db` **thích ứng theo chế độ** (`transition_start`: `<= 6.0 dB` hoặc `<= 12.0 dB` cho `drop_to_breakdown`/`vinyl_brake`/`backspin`/`echo_freeze`/`scratch_tone_play`; `cue_in_at_swap`: kiểm tra chặt phách 1 `< 5.0 ms`, sụt trước swap `<= dip_limit`, chống im lặng/suy hao sau swap `<= 3.0 dB`, trần toàn vùng `<= 18.0 dB`; `start_zero_at_swap`: giữ chặt beatgrid bài A và miễn trừ intro `0.00s` của bài B, sụt trước swap `<= dip_limit`, chống im lặng sau swap, trần toàn vùng `<= 24.0 dB`), đồng thời xuất ảnh `transition_plot.png` (và đọc `PreviewMetadata.swap_sec` ở chế độ WAV fallback).
  - Lưu `beat_align_bus_a` **một lần duy nhất** ngay sau Step 2 base routing (trước khi các FX Step 3 hoặc `sampler_events` tác động) và lấy `drums_a_bus` từ `a_drums_clean` để phép đo beat offset luôn chính xác; kiểm tra thêm `mtime` của `samples/*.wav` khi đánh giá stale QC/render.

### 3.5. Stage 5 — Human-in-the-Loop Auditioning (`src/dijay/preview/`)
Thiết kế riêng cho workflow **"người dùng chỉ biết nghe"**:
- Lệnh `dijay preview <project>` xuất ra thư mục `previews/`:
  - Mỗi mối nối là 1 file dài ~30–40 giây (`15s trước điểm chuyển + toàn bộ đoạn chuyển + 15s sau điểm chuyển`): `noi_01_02.wav`, `noi_02_03.wav`, ...
  - Kèm metadata JSON tọa độ điểm bắt đầu/kết thúc đoạn chuyển để Web UI vẽ highlight trực quan.
- **Fast Single-Transition Re-render:** Khi user đổi preset (ví dụ `bass_swap -> vocal_echo_out`) hoặc dịch điểm cắt (`cue_out_bar +8`, `transition_bars = 16`), engine chỉ render lại **đúng mối nối đó** (~2–5 giây) thay vì render cả set!

### 3.6. Stage 6 — PA-Ready Mastering & Export (`src/dijay/master/`)
Chạy **1 lần duy nhất** trên bản mix tổng `float32` (cân bằng xuyên suốt cả set, không bị chênh volume giữa các bài):
1. **Optional Reference Mastering (`Matchering 2.0`):** Nếu user cung cấp 1 bài Vinahouse WAV chuẩn làm mẫu, chạy Matchering để lấy đường EQ/spectral target rồi **blend có kiểm soát (30–60%)** tránh quá gắt.
2. **Chuỗi PA-Ready DSP (`pedalboard` + `scipy` + `pyloudnorm`):**
   - **Sub-Rumble Cut:** High-pass Butterworth bậc 4 tại `28–30 Hz` (cắt tần số rác bảo vệ loa sub hội trường, giúp bass gọn hơn).
   - **Sub-Harmonic Bass Enhancer:** Lọc dải `70–120 Hz` → tạo sóng hài chia đôi tần số (octave down) vào vùng `35–60 Hz` → blend `10–15%` (cho cảm giác rung ngực hội trường mà không làm đục vocal).
   - **Kick Body Punch:** Peak EQ nhẹ `+1.0` đến `+1.5 dB` tại `95–105 Hz` (Q = 1.4).
   - **PA De-Harsh (Rất quan trọng cho nguồn lossy trên loa lớn):** Dynamic EQ / Multiband Compressor nhẹ ghìm `-1.5` đến `-2.5 dB` vùng `2.5–4.5 kHz` khi năng lượng vùng này vượt ngưỡng ở đoạn cao trào.
   - **HF Air Exciter:** Lọc dải `6–11 kHz` → soft saturation (`tanh`) → HPF `11 kHz` → blend `10–15%` để tạo độ bay, thoáng cho dải treble `12–18 kHz`.
   - **Loudness & True Peak Ceiling:**
     - `pa_club` (hiển thị **PA Club** / **Loa Hội Trường**): chuẩn hóa `-10.0 LUFS`, True Peak Limiter khóa trần `-1.0 dBTP` (4x oversampling).
     - `youtube` (hiển thị **Đăng Video / Streaming**): chuẩn hóa `-14.0 LUFS`, True Peak Limiter khóa trần `-1.0 dBTP`.
3. **A/B Comparison Tool:** Xuất đoạn sample 20s trước/sau mastering đã **cân bằng cùng `-12 LUFS`** để user nghe so sánh công bằng (tránh ảo giác "to hơn = hay hơn").
4. **Đầu ra hoàn chỉnh:**
   - `set_final_pa.wav` (16-bit / 44.1 kHz, TPDF dither — cắm USB đánh trực tiếp mọi CDJ/Mixer).
   - `set_final_archive.flac` (24-bit / 44.1 kHz, đầy đủ metadata).
   - `set_final.cue` (CUE sheet chuẩn) + `tracklist.txt` (timestamp `00:00`, `03:42`... để mô tả set nhạc).

---

## 4. Thiết Kế Ứng Dụng Hoàn Chỉnh (CLI + Web Studio UI)

### 4.1. Cấu trúc Thư Mục Dự Án (`<repo_dir>`)

```text
<repo_dir>/
├── README.md                       # Showcase tiếng Anh (kèm benchmark, ảnh live UI, zero-install agent workflow)
├── README.vi.md                    # Showcase tiếng Việt song song
├── AGENTS.md                       # Tài liệu vận hành & MCP cho AI Agent (English)
├── AGENTS.vi.md                    # Tài liệu vận hành & MCP cho AI Agent (Tiếng Việt)
├── DEVELOPMENT.md                  # Tài liệu kiến trúc & phát triển (English)
├── DEVELOPMENT.vi.md               # Tài liệu kiến trúc & phát triển (Tiếng Việt)
├── dijay-mcp.json                  # Cấu hình MCP portable (--directory ., DIJAY_PROJECTS_DIR=./projects)
├── docs/
│   └── UPGRADE_PLAN_SWAP_ENTRY_CROSSFADER.md # Tài liệu thiết kế R2/R3 & kết quả kiểm chứng pilot_8tracks
├── pyproject.toml                  # Quản lý bằng uv (Python 3.11)
├── .python-version                 # 3.11
├── src/
│   └── dijay/
│       ├── __init__.py
│       ├── cli.py                  # Typer CLI: init, add, audit, enhance, analyze, plan, preview, render, master, serve
│       ├── config.py               # Pydantic settings (paths, audio params, Vast.ai SSH config, mastering profiles)
│       ├── models.py               # Schema chuẩn: TrackAudit, TrackAnalysis, TransitionSpec, MixPlan, ProjectState
│       ├── ingest/
│       │   ├── downloader.py       # yt-dlp zero-reencode + UnsupportedSourceError (strict urlparse + YoutubeDLError)
│       │   ├── audit.py            # ffprobe, FFT spectral cutoff, LUFS/dBTP, hard-clipping scan, spectrogram PNG
│       │   └── decoder.py          # Decode thẳng float32 44.1kHz + headroom động
│       ├── ai/
│       │   ├── apollo.py           # Apollo Universal (apollo_model_uni.ckpt) + Overlap-Add Hann chunking
│       │   ├── stems.py            # Pro Hybrid (BS-RoFormer + htdemucs_ft) & Fast (htdemucs_ft)
│       │   └── remote_gpu.py       # SSH/rsync GPU batch runner (upload float32 -> run worker -> pull cache)
│       ├── analysis/
│       │   ├── structure.py        # allin1 wrapper + BPM half/double-time normalization + bar energy curve
│       │   ├── harmony.py          # Essentia KeyExtractor (edma) -> Camelot Wheel
  │       │   ├── vocal_map.py        # Vocal stem RMS per-beat & phrase boundary detector
│       │   ├── lyrics.py           # faster-whisper word-level timestamps gắn vào Bar/Beat trên stem vocals
│       │   └── dossier.py          # Tổng hợp Track Musical Dossier (JSON cho AI Agent & MCP)
│       ├── planner/
│       │   ├── sequencer.py        # Peak-party BPM clustering (±5-6% max) + Camelot ordering + Energy Arc
│       │   └── cue_selector.py     # Vocal-aware cue-out/cue-in & auto transition/FX combo selector
│       ├── mixer/
│       │   ├── stretch.py          # pyrubberband (R3 Finer) + smooth BPM ramp
│       │   ├── fx.py               # 17 DSP FX: Core (9) + R1 Build/Impact (3) + R2 Dub Echo/Freeze (2) + R4 Flanger/Bitcrush/Scratch (3)
│       │   ├── sampler.py          # R3 Beat-Synced One-Shot Sampler (DSP synthesis + custom .wav loader + headroom/resample)
│       │   ├── transitions.py      # Composable Base Transitions (5) + FX Overlays (17, max 2) + Sampler scheduling
│       │   ├── qc.py               # Automated Transition QC (bass/vocal clash, beat offset, energy dip, transition_plot.png)
│       │   └── engine.py           # Render 1 mối nối (preview) hoặc toàn bộ set (float32 streaming + rolling pre-flush sampler)
│       ├── mcp/
│       │   └── server.py           # MCP Server (FastMCP over stdio, 12 tools) -> công cụ cho AI Agent làm DJ Director
│       ├── master/
│       │   ├── stem_dsp.py         # Stem-level micro cleanup (Bass HPF, Kick punch, Vocal de-harsh)
│       │   ├── pa_master.py        # PA-ready chain (HPF 28Hz, Sub-harmonic, De-harsh, HF Exciter, True Peak Limiter)
│       │   ├── reference.py        # Optional Matchering 2.0 blended reference mastering
│       │   └── exporter.py         # WAV 16-bit dithered, FLAC 24-bit, MP3 320, .cue, tracklist.txt
│       └── api/
│           ├── server.py           # FastAPI server (REST + WebSocket progress logs + audio streaming)
│           └── routes/             # projects, tracks, gpu_jobs, plan, previews, samples, export
├── worker/
│   ├── README.md / README.vi.md    # Tài liệu vận hành GPU worker (EN/VI)
│   ├── setup_vast.sh               # Script 1-lệnh cài môi trường trên Vast.ai (PyTorch CUDA 12.x) + tải Apollo/RoFormer/Demucs/allin1/Whisper
│   └── gpu_batch.py                # CLI chạy độc lập trên instance GPU (đọc manifest -> chạy Apollo/Stems/allin1 -> ghi output)
├── web/                            # Local Web Studio UI (Vite + React + TypeScript + Tailwind + WaveSurfer.js + i18n EN/VI)
│   └── src/
│       ├── i18n/                   # Từ điển song ngữ EN/VI (mặc định EN, nút chuyển EN | VI ở cả 3 màn hình)
│       ├── pages/                  # ProjectsPage, ImportAuditPage, AiRunnerPage, TransitionDeckPage, MasterExportPage, LiveDeckPage
│       ├── live/                   # 60fps Live DJ Deck choreography cho toàn bộ 17 FX & sampler cues
│       └── components/             # QualityBadge, SpectrogramModal, CamelotPill, WaveformTransitionPlayer, DjMixerCenter
├── scripts/
│   └── benchmark_opus_restoration.py # Benchmark khách quan Opus vs Lossless sau Apollo Universal
├── projects/                       # Dữ liệu từng set nonstop (gitignored)
│   └── <project_name>/
│       ├── project.json
│       ├── mix_plan.json           # Single Source of Truth cho bản mix (fx_overlays + sampler_events; sửa bằng UI, CLI hoặc MCP)
│       ├── raw/                    # File gốc tải về hoặc nạp từ máy (không sửa đổi)
│       ├── decoded/                # float32 44.1kHz WAV đã hạ headroom
│       ├── cache/                  # Cache theo SHA-256: apollo/, stems/, analysis/, spectrograms/
│       ├── samples/                # File .wav one-shot sampler tùy chỉnh (DJ tag, vocal drop, hype MC...)
│       ├── previews/               # noi_01_02.wav, noi_02_03.wav...
│       └── exports/                # set_final_pa.wav, set_final_archive.flac, set_final.cue, tracklist.txt
└── tests/                          # Unit & integration tests với tín hiệu âm thanh tổng hợp (click track, sine, kick, sampler)
```

### 4.2. Trải Nghiệm Người Dùng trên Web Studio UI (Song ngữ `EN | VI`, mặc định `EN`)
1. **Màn hình 1 — Nhập Nhạc & Kiểm Định (`ImportAuditPage`):**
   - Ô dán link nhạc tổng quát (**không chứa URL placeholder**, báo lỗi chung *"Nguồn không được hỗ trợ"* / *"Source not supported"*) + khu vực kéo thả / chọn file local (`.wav`, `.flac`, `.aiff`, `.aif`, `.mp3`).
   - Bảng bài hát hiện rõ: Định dạng thực, Huy hiệu chất lượng (`Lossless`, `High 320 / 256k`, `Luồng Lossy → Apollo`, `⚠️ Clipping +3.7 dBTP`), nút bấm mở ảnh Spectrogram.
2. **Màn hình 2 — Xử Lý AI (`AiRunnerPage`):**
   - Chọn **Local GPU / CPU (Tự nhận diện)** hoặc **Thuê GPU ngoài (SSH)** (dán nguyên lệnh `ssh -p ... root@...` để tự phân tích host/port/user/key), bấm **"Phục hồi, Tách Stem & Phân tích"**, theo dõi thanh tiến trình realtime qua WebSocket. Nếu server GPU ngoài không kết nối được, UI đề xuất chuyển về chạy trên thiết bị local.
3. **Màn hình 3 — Bàn Nghe Duyệt Mối Nối (`TransitionDeckPage`):**
   - Hiển thị danh sách setlist đã tự động gom cụm BPM & sắp theo Camelot Wheel (hỗ trợ kéo thả đổi thứ tự).
   - Mỗi khe nối giữa 2 bài (`Bài 1 -> Bài 2`) có:
     - Trình phát sóng âm **WaveSurfer.js** nghe ngay clip mối nối 30s (`noi_01_02.wav`) kèm vạch mốc `swap_sec`.
     - Bộ chọn **Base Transition** (`Bass Swap`, `Drop Cut`, `Virtual Extended`, `Vocal Bridge Mashup`, `Drop-to-Breakdown`), **Chế độ vào bài B** (`transition_start` / `cue_in_at_swap` / `start_zero_at_swap`) + chỉnh `cue_in_bar`, **Đường cong & Tốc độ Crossfader** (`smooth_cosine`..`sharp_cut` × `slow`..`instant` + `crossfader_beats`), cùng bộ chọn theo nhóm **17 FX Overlays** (tối đa 2 FX, kèm bộ chỉnh tham số inline cho R1/R2/R4 như `bars`, `mode`, `feedback`, `tail_beats`, `bit_depth`, `pitch_pattern`...) kèm huy hiệu QC xanh/vàng (Beat / Bass / Vocal clash).
     - **Beat-Synced DJ Sampler Pad & Custom `.wav` Manager:** Upload/nghe thử/xóa file `.wav` (`/api/projects/{project_name}/samples`), gắn one-shot sampler (`airhorn`, `reggae_horn`, `siren`, `dub_siren`, `police_siren`, `laser_zap`, `reverse_cymbal_crash`, `vocal_drop`, `hype_mc`, `custom_wav`) theo từng mối nối (`anchor`, `beat_offset`, `gain_db`, `pitch_semitones`, `snap_subdivision`) hoặc trên thanh sampler toàn set (`track_id`, `bar`, `beat`).
     - Các nút chỉnh nhanh không cần biết kỹ thuật: `Lùi điểm cắt (-8 / -4 nhịp)`, `Tiến điểm cắt (+4 / +8 nhịp)`, `Độ dài chuyển (8 / 16 / 32 nhịp)`.
     - Nút **"Áp dụng & Nghe lại"** → re-render riêng mối nối đó trong ~3 giây!
4. **Màn hình 4 — Master Hội Trường, Xuất File & Bàn DJ Live (`MasterExportPage` + `LiveDeckPage`):**
   - Chọn profile: **PA Club / Loa Hội Trường (`-10.0 LUFS`)** hoặc **Đăng Video / Streaming (`-14.0 LUFS`)**, tùy chọn nạp 1 bài WAV mẫu cho Matchering 2.0.
   - Nút **So sánh A/B cùng âm lượng (`-12 LUFS`)** giữa bản chưa master và đã master.
   - Xuất trọn gói `.wav` + `.flac` + `.cue` + copy nhanh Tracklist timestamp, và mở **Bàn DJ Live 60fps** (`/:slug/play`, `choreography.ts` + `DjMixerCenter.tsx`) đồng bộ `swap_sec`, giữ trạng thái `CUE READY` trên mâm bài B trước điểm swap, chuyển động crossfader theo đường cong/tốc độ, 17 FX & sampler events qua `GET /api/projects/{project_name}/live`.

---

## 5. Lộ Trình Triển Khai Theo Phase & Tiêu Chí Nghiệm Thu

### Phase 1: Nền tảng Dự án, Ingest Zero-Reencode & Forensic Audit
- Khởi tạo dự án Python 3.11 bằng `uv`, cấu hình `pyproject.toml`, Pydantic schemas (`models.py`), CLI khung (`dijay`).
- Cài đặt `ingest/downloader.py` (`yt-dlp` zero-reencode, kiểm tra URL chặt bằng `UnsupportedSourceError`, nhận file local).
- Cài đặt `ingest/audit.py` (đo codec, LUFS, True Peak dBTP, spectral cutoff frequency, hard-clipping flag, tạo `spectrogram.png`) và `ingest/decoder.py` (decode thẳng `44.1 kHz float32` + headroom động ≤ `-4 dBTP`).
- **Verification Gate 1:**
  - Xác nhận không có transcode sang MP3 trung gian, file decoded là `pcm_f32le 44100Hz`, `true_peak <= -3.9 dBTP`, nhận diện đúng `lossy_stream` vs `lossless_verified`, và nguồn không hợp lệ trả lỗi chung `"Source not supported"`.

### Phase 2: GPU Worker (Vast.ai / SSH GPU) — Apollo Universal, Stems, `allin1` & Lyrics
- Viết `worker/setup_vast.sh` và `worker/gpu_batch.py` chạy trọn gói:
  - `ai/apollo.py` phân giải `apollo_model_uni.ckpt` qua `resolve_apollo_checkpoint()` + xử lý Overlap-Add (chunk 12s, overlap 2s, Hann window), tự động skip track `lossless_verified`/`high_320_verified`.
  - `ai/stems.py` hỗ trợ 2 preset: `pro_hybrid` (`BS-RoFormer` vocal + `htdemucs_ft` drums/bass/other) và `fast_demucs` (`htdemucs_ft`).
  - `analysis/structure.py` (`allin1` + chuẩn hóa half/double-time BPM + bar energy curve) và `analysis/lyrics.py` (`faster-whisper` word-level timestamps trên stem `vocals`).
- Viết `ai/remote_gpu.py` (đồng bộ SSH/rsync + cache SHA-256 + fallback `local_cpu`).
- **Verification Gate 2:**
  - Test unit overlap-add với sóng sin/nhạc mẫu: đảm bảo **0 discontinuity / click** tại ranh giới chunk, độ dài mẫu đầu ra khớp đầu vào chính xác từng sample.
  - Test tổng 4 stem cộng lại khớp phase, không bị lệch thời gian so với bản gốc.
  - Xác nhận script worker tự cài đặt và chạy batch sạch sẽ, kéo cache về đầy đủ.

### Phase 3: Music Intelligence, Track Dossier & MCP Server (`dijay-mcp`)
- Viết `analysis/harmony.py` (Essentia `edma` → Camelot Wheel), `analysis/vocal_map.py` (Vocal RMS per-beat & phrase boundaries) và `analysis/dossier.py` (xuất Track Musical Dossier chuẩn theo Bar kèm lời hát & điểm Cue đẹp).
- Viết `planner/sequencer.py` (mặc định `peak_party`: gom cụm Vietmix 128–132 → Vinahouse 134–140, cảnh báo bài lạc nhịp > ±6%, xếp tối ưu Camelot + Energy Arc) và `planner/cue_selector.py`.
- Viết **`src/dijay/mcp/server.py` (`FastMCP` over `stdio`)** phơi bày đầy đủ bộ 12 tools cho AI Agent (`dijay_list_tracks`, `dijay_get_track_dossier`, `dijay_check_pair`, `dijay_suggest_order`, `dijay_list_fx_catalog`, `dijay_list_samples`, `dijay_set_mix_plan`, `dijay_update_transition`, `dijay_set_sampler_events`, `dijay_render_preview`, `dijay_qc_transition`, `dijay_render_master`) kèm `dijay-mcp.json` portable để gắn trực tiếp vào Antigravity / Claude / Cursor.
- **Verification Gate 3:**
  - Test trên bộ dữ liệu mẫu: xác nhận **không có cặp bài nào bị kéo BPM > 6%**, điểm cue luôn nằm trên downbeat và không cắt ngang câu hát.
  - Test gọi trực tiếp MCP server qua client test: AI Agent đọc được dossier, tự xếp setlist, tạo `mix_plan.json` hợp lệ và chỉnh được từng mối nối.

### Phase 4: Pro DJ Mixing Engine (5 Base + 17 FX Overlays + DJ Sampler), Auto-QC & Fast Previews
- Viết `mixer/stretch.py` dùng `pyrubberband` (R3 Finer) + BPM ramp mượt.
- Viết `mixer/fx.py` đầy đủ **17 FX Overlays**:
  - *Core (9):* SVF `filter_sweep`, `vocal_echo_out`, `spiral_out`, `loop_roll`, `trans_gate` (1/8–1/16), `riser_build` (White Noise Up-Sweep + Snare Roll), `reverb_wash`, `vinyl_brake` & `backspin`.
  - *R1 Build & Release (3):* `pitch_riser` (8–16 bars), `pitched_snare_roll` (`1/4 → 1/8 → 1/16` + pitch climb), `impact_downlifter` (Beat 1 Drop boom + exhaust).
  - *R2 Echo & Freeze (2):* `long_dub_echo` (2–4 bars, `feedback 0.75–0.85`, 6th-order HPF ≥ 260 Hz), `echo_freeze` (causal pre-`f0` capture -> ringing tail -> clean drop cut).
  - *R4 Modulation, Texture & Turntable (3):* `flanger_phaser`, `bitcrush`, `scratch_tone_play` (`baby_scratch`/`transform`/`tone_play`/`combo`).
- Viết `mixer/sampler.py` (**R3 Beat-Synced One-Shot DJ Sampler**): DSP tổng hợp 9 preset (`airhorn`, `reggae_horn`, `siren`, `dub_siren`, `police_siren`, `laser_zap`, `reverse_cymbal_crash`, `vocal_drop`, `hype_mc`) + nạp `custom_wav` / override `wav_path` an toàn (`validate_sample_wav_path`, resample + channel + headroom `-3 dBFS` normalization, `PitchShift`), pre-roll offset alignment.
- Viết `mixer/transitions.py` hỗ trợ kiến trúc **Composable (5 Base Transitions + 17 FX Overlays + Sampler Events)** và `mixer/qc.py` (tự đo `beat_offset_ms`, `bass_clash_db`, `vocal_clash_score`, `energy_dip_db`, `true_peak_dbtp` + sinh ảnh `transition_plot.png`).
- Viết `mixer/engine.py` hỗ trợ 2 chế độ:
  - `render_transition_preview(transition_index)` → xuất `noi_XX_YY.wav` (~30–40s) + báo cáo QC trong ~2–5 giây (kèm các sampler events của mối nối và track-level nằm trong vùng preview).
  - `render_full_mix()` → xuất `mix_unmastered_f32.wav` (float32 toàn bộ set, streaming/chunked kèm rolling pre-flush lookback buffer cho negative `beat_offset` & `trigger_offset_samples > 0`).
- **Verification Gate 4:**
  - Test beat alignment bằng click-track tổng hợp (134 BPM nối 138 BPM): sai lệch phách sau time-stretch & ghép nối phải **< 5 ms**.
  - Test toàn bộ 17 FX overlays (`pitch_riser`, `pitched_snare_roll`, `impact_downlifter`, `long_dub_echo`, `echo_freeze`, `flanger_phaser`, `bitcrush`, `scratch_tone_play`...) và DJ Sampler (DSP + `.wav`): xác nhận chạy ở `44100 Hz` stereo `float32`, snap đúng beatgrid/downbeat, `bass_swap_attenuation_db >= 30 dB`, không có `NaN`/`Inf`/click/hard-clipping (`true_peak_dbtp <= 0.0`), và chặn path-traversal cho `wav_path`.
  - Test `dijay_qc_transition` phát hiện chính xác lỗi khi cố tình cho 2 bass hoặc 2 vocal đè nhau, đồng thời không báo lỗi giả cho `impact_downlifter` hay `echo_freeze`.

### Phase 5: PA-Ready Mastering, A/B Audit & Multi-Format Export
- Viết `master/stem_dsp.py`, `master/pa_master.py` (HPF 28–30 Hz, Sub-harmonic 40–60 Hz, Kick punch 95–105 Hz, Dynamic De-harsh 2.5–4.5 kHz, HF Exciter 10–18 kHz, Oversampled True Peak Limiter).
- Viết `master/reference.py` (tùy chọn Matchering 2.0 blended).
- Viết `master/exporter.py` xuất WAV 16-bit dithered, FLAC 24-bit, optional MP3 320 CBR, `.cue` sheet và `tracklist.txt`, cộng thêm đoạn A/B comparison cùng `-12 LUFS`.
- **Verification Gate 5:**
  - Đo output bằng `ffprobe` + `pyloudnorm`:
    - Profile `pa_club`: Integrated LUFS trong khoảng `-10.5` đến `-9.5 LUFS`, True Peak `<= -0.95 dBTP`.
    - Profile `youtube` (Streaming / Video): Integrated LUFS trong khoảng `-14.5` đến `-13.5 LUFS`, True Peak `<= -0.95 dBTP`.
  - Xác nhận năng lượng dưới 25 Hz suy giảm rõ rệt (bảo vệ loa sub) và file `.cue` / `tracklist.txt` khớp đúng timestamp từng bài.

### Phase 6: Local Web Studio UI (EN/VI), Live DJ Deck & End-to-End Integration
- Xây dựng FastAPI backend (`src/dijay/api/`) với REST endpoints (bao gồm `/samples` upload/list/delete/stream, `/plan/sampler-events`, `/live` trả metadata 17 FX & sampler) + WebSocket streaming log/tiến độ + HTTP Range streaming (`206`/`416`) cho audio preview & samples.
- Xây dựng Frontend (`web/` — React + TypeScript + Vite + Tailwind + WaveSurfer.js) với bộ chuyển ngôn ngữ `EN | VI` (mặc định `EN`), giao diện dán link nhạc tổng quát (R3), bộ chọn 17 FX kèm tham số inline, trình quản lý/pad DJ One-Shot Sampler (DSP + custom `.wav`), và **Live DJ Deck** 60fps.
- Tích hợp lệnh `dijay serve` mở thẳng ứng dụng trên trình duyệt local (`web/dist/`).
- **Verification Gate 6:**
  - Chạy end-to-end từ dán URL → audit → xử lý → nghe preview mối nối → đổi preset, chỉnh tham số FX R1/R2/R4, gắn sampler `.wav` & dịch cue trên UI → re-render mối nối → master & export ra WAV + `.cue` + `tracklist.txt` (tự động re-render khi `samples/*.wav` thay đổi).

---

## 6. Nguyên Tắc Bắt Buộc Cho AI Agent Khi Làm Việc Trong Repo Này

1. **Audio Precision Invariant:**
   - **Không bao giờ** convert trung gian sang MP3/M4A lossy hoặc ép xuống `int16` giữa pipeline. Toàn bộ xử lý nội bộ (bao gồm cả resampling/chuẩn hóa `.wav` sampler trong `mixer/sampler.py`) bắt buộc chạy trên `np.float32` (hoặc `float64` ở bộ lọc IIR SOS và `resample_poly`), sample rate chuẩn `44100 Hz`, quy ước **`(2, N)` `float32`** cho mọi bus/stem DSP và zero `NaN`/`Inf`/hard-clipping (`true_peak_dbtp <= 0.0`).
2. **Zero Phase/Click & Beatgrid Invariants:**
   - Mọi cắt ghép, loop roll, bass swap, bật/tắt stem, vùng FX (R1/R2/R4), và biên cắt của one-shot sampler đều bắt buộc có cosine micro-fade (`5–15 ms`) để không bao giờ phát ra tiếng click/pop trên dàn loa hội trường — riêng cạnh vào Beat 1 của bài B tại `swap_sample` ở chế độ `at_swap` (`cue_in_at_swap` / `start_zero_at_swap`) dùng raised-cosine anti-click `<= 2.0 ms` (`<= 88` mẫu) để giữ onset phách 1 `< 5.0 ms` cho Auto-QC.
   - Mọi bộ lọc quét tần số (Filter Sweep, Pitch Riser, Impact Downlifter, Vinyl Brake) phải cập nhật hệ số mượt theo block nhỏ (`64–128 samples`) bằng SVF (`zi` liên tục) để tránh zipper noise.
   - Giữ **single-capture `beat_align_bus_a` guard** và tách `impact_downlifter` / `sampler_events` khỏi `bus_a` để QC beat/bass-swap luôn phản ánh đúng thực tế.
3. **Caching, Stale Invalidation & Idempotency:**
   - Mọi bước tốn chi phí GPU (Apollo, Stems, `allin1`) phải được cache theo **SHA-256 của file đầu vào + tên model + phiên bản tham số**.
   - Các hàm kiểm tra stale render (`needs_full_render`, `_needs_full_render`, `run_qc_for_project`) phải theo dõi cả `mtime` của `projects/<project>/samples/*.wav` để thay đổi file sample tự động kích hoạt render lại.
4. **Config-Driven (`mix_plan.json`) & Security Invariants:**
   - Tuyệt đối không hardcode điểm chuyển, tham số FX, cửa sổ crossfader hay vị trí sampler trong code; mọi thay đổi cập nhật vào `mix_plan.json` (tương thích ngược 100%: khi thiếu `sampler_events` hoặc thiếu `track_b_entry_mode`, `crossfader_curve`, `crossfader_speed`, `crossfader_beats`, hệ thống tự động giải về `(transition_start, auto, auto, None)` và chạy nhánh DSP cũ khớp từng bit).
   - Mọi `wav_path` của sampler phải được kiểm tra chặt chẽ (chỉ nhận `.wav`, cấm `..`, `\`, `\x00`, ngoài `project_root` / `samples/`).
5. **Environment Discipline:**
   - Luôn dùng `uv run` với Python 3.11. Không cài gói trực tiếp vào Python hệ thống.
   - Tách biệt rõ dependency nặng của GPU (`[project.optional-dependencies] gpu = [...]`) khỏi dependency nhẹ chạy trên máy local để cài đặt nhanh và sạch.
6. **Testing & Objective Verification:**
   - Mặc định `uv run pytest` chạy song song (`-n auto`, giới hạn tối đa ~60% CPU qua `tests/conftest.py` / `DIJAY_PYTEST_CPU_RATIO=0.6`) bộ unit/integration nhanh (loại trừ `e2e` và `slow`, tự dọn `tmp_path` để tránh đầy `/tmp`). Dùng `uv run pytest -m slow`, `uv run pytest -m e2e`, hoặc `uv run pytest -m ""` khi cần kiểm tra toàn bộ các bài test nặng về DSP (17 FX + DJ Sampler), độ chính xác beatgrid/downbeat, True Peak ceiling, LUFS accuracy, schema/API/MCP validation, và zero-clipping.
   - Đối với chất lượng cảm thụ (độ phiêu, độ tròn câu hát), luôn xuất clip preview 30s (`previews/noi_XX_YY.wav`) để người dùng tự nghe duyệt.
