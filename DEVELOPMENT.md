# DEVELOPMENT.md — Architecture, Roadmap & Developer Guide for `dijay`

> **Language:** **English** | [Tiếng Việt (DEVELOPMENT.vi.md)](DEVELOPMENT.vi.md)

> **Note:** This document is for **modifying source code, fixing bugs, optimizing DSP/AI, or developing new features** in `dijay`. If you are operating `dijay` to curate a mix, choreograph transitions, run GPU batches, or open the Web Studio, see [AGENTS.md](AGENTS.md) ([Tiếng Việt](AGENTS.vi.md)).

> **Goal:** Build a complete **Auto-DJ application (`dijay`)** tailored for **continuous club & nonstop DJ sets (Vinahouse, Vietmix, Club Remix)** — fetching native audio streams without generation loss, restoring lossy sources via AI + DSP, analyzing beatgrids, song structure, and word-level vocals, exposing an **MCP Server (`dijay-mcp`)** so an **AI Agent directly choreographs track order, 17 signature DJ FX overlays & Beat-Synced One-Shot Sampler events** (Bass Swap, Filter Sweep, Vocal Echo Out, Spiral, Loop Roll, Trans/Gate, Riser Build, 8–16 bar Pitch Riser, Pitched Snare Roll, Impact + Downlifter, Long Dub Echo, Echo Freeze, Flanger/Jet/Phaser, Bitcrush, Scratch/Tone Play, plus Airhorn/Reggae Horn/Siren/Dub Siren/Police Siren/Laser Zap/Reverse Cymbal + Crash/Vocal Drop/Hype MC with custom `.wav` support), paired with a **Bilingual EN/VI Web Studio UI + 60fps Live DJ Deck** and **PA-Ready mastering** built for club/event sound systems — optimized for users who **just want to listen and approve by ear**.

---

## 0. Architecture Status & Operating Modes (Full Suite + Pilot Mode)

> **Current Status:** All 6 core phases, the **Full Vinahouse/Club DJ FX Suite (17 FX Overlays + Beat-Synced DJ One-Shot Sampler R1–R5)**, the **bilingual EN/VI Web Studio UI**, and the **Generic Ingest UI (R3)** are fully implemented across the DSP engine, `mix_plan.json` schema, Planner/MCP Server (`dijay-mcp`), FastAPI backend, and Web Studio UI (`TransitionDeckPage` + `LiveDeckPage`). When testing new crates, a **2–4 track pilot workflow** is still recommended before dispatching large cloud GPU batches.

- **Recommended Pilot Workflow:**
  1. Verify Stage 1 (`uv` Python 3.11 + zero-reencode `yt-dlp` ingest + Audit/Spectrogram/True Peak + `float32` `-4 dBTP` headroom decode) on 2–4 initial tracks.
  2. Use `worker/setup_vast.sh` + `worker/gpu_batch.py` on a **cloud GPU instance (e.g., Vast.ai CUDA 12.x)** (`/venv/dijay` Python 3.11 + PyTorch CUDA 12.4 via `uv`; remember cloud overlay disks are ephemeral — always `rsync` caches back to local `./projects/`).
  3. Run the Stage 2/3A chain on the pilot tracks: **Apollo Universal** (audition loudness-matched A/B at `-12 LUFS`) → **Stems** (`BS-RoFormer` + `htdemucs_ft`) → **`allin1` + `Essentia` + `faster-whisper`** → **Track Dossier**.
  4. Audition **30s transition previews (`noi_01_02.wav`, ...)** directly by ear before scaling up to full sets, MCP choreography, and final mastering.
- **Cloud GPU / Vast.ai Environment (CLI/env configured — never hardcoded):**
  - **Vast.ai Cost Control (Mandatory):** Authenticate with `$VAST_KEY`. Once batch AI finishes, `rsync` all result caches back to local `./projects/`, and when no GPU work remains, **`destroy` the instance immediately** to eliminate idle storage charges.
  - **Provisioning Criteria:**
    - GPU: Stable CUDA GPU with sufficient VRAM (≥ 12–24 GB VRAM, e.g., RTX 3060/3090/4090/A4000/L4), PyTorch CUDA 12.4 template.
    - Disk: ~40–50 GB NVMe/SSD with reliable I/O.
    - Network: `≥ 500–1000 Mbps`.
    - Run `worker/setup_vast.sh` to install `/venv/dijay` and model weights, run the batch, pull caches to local disk, and `destroy` when finished.

---

## 1. Source Acquisition & "Zero Extra Compression" Rules (`yt-dlp`)

### 1.1. Why Downloading MP4 Video and Extracting Audio Is Worse
**Technical verdict: NEVER BETTER — usually WORSE and wasteful of bandwidth.**

1. **DASH Architecture Separates Audio and Video:**
   - High-resolution video streams (1080p/2K/4K) do **not** carry higher-fidelity audio inside a master MP4. Downloading 1080p/4K MP4 simply fetches separate video and audio streams and muxes them. Extracting audio from a downloaded video never yields better audio than fetching the native audio stream directly.
2. **Three Quality Traps with MP4 Downloads:**
   - **Progressive MP4 Trap (format `18`):** Legacy muxed `.mp4` streams carry **AAC 96–128 kbps**, audibly inferior to Opus.
   - **`.mp4` Container Codec Trap:** Forcing `.mp4` often falls back to **AAC 128 kbps (format `140`)** instead of **Opus ~130–160 kbps VBR (format `251`, `.webm`)**. Psychoacoustically, Opus 130–160 kbps outperforms AAC/MP3 128 kbps (preserving 18–20 kHz air and tighter kick transients).
   - **Generation Loss Trap:** Re-encoding with `ffmpeg` into `.mp3`/`.m4a` instead of keeping native containers introduces a second lossy pass, smearing highs and softening kick punch.
3. **`-drc` Stream Trap:**
   - Some remote sources serve `-drc` (*Dynamic Range Compression* / "Stable Volume") streams that flatten kick punch and drop impact. **All `-drc` formats must be excluded.**

### 1.2. Quality-Optimal Ingest Strategy (Zero Re-Encoding)

| Source Category | Format Priority (`yt-dlp`) | Implementation Notes |
| :--- | :--- | :--- |
| **Premium / Public Opus & AAC Streams** | 1. Format `774` (Opus ~256 kbps, with user cookies)<br>2. Format `141` (AAC 256 kbps, with user cookies)<br>3. Format `251` (Opus ~130–160 kbps, non-DRC)<br>4. Format `140` (AAC 128 kbps, non-DRC) | • Never pass `-x --audio-format mp3`!<br>• Keep the native container (`.webm`/`.m4a`/`.opus`) in `raw/`.<br>• Format selector: `yt-dlp -f "774/141/251/bestaudio[format_id!*=drc]/bestaudio" --no-post-overwrites`<br>• Optional `--cookies-from-browser` (or `cookies.txt`) when the user has authenticated browser access. |
| **Direct Original Downloads & HLS Streams** | 1. `download` (original producer WAV/FLAC/MP3 320 when enabled)<br>2. `hls_aac_256` / `aac_256` (with cookies)<br>3. Highest public stream (`hls_aac_160` / `hls_opus`) | • Format selector: `yt-dlp -f "download/bestaudio"` (with optional cookies).<br>• Scans metadata/descriptions for external download links (Drive / MediaFire / Hypeddit) to surface an informational link in the UI (never bypasses download gates/CAPTCHAs). |
| **Local Audio Files** | WAV / FLAC / AIFF / MP3 320 kbps | • Copied/ingested directly with zero lossy transcoding.<br>• Automatically audited for high-frequency cutoff to detect **Fake 320 / Fake WAV** files. |
| **Unsupported / Invalid Sources** | Raises `UnsupportedSourceError("Source not supported")` | • `_detect_url_source()` strictly validates `urllib.parse.urlparse()` (`http`/`https` + exact host/subdomain match) and wraps `YoutubeDLError` so API `422` and WebSocket errors return generic `"Source not supported"` without leaking extractor or platform names. |

### 1.3. Safe Float32 Decoding (Inter-Sample Peak / Clipping Rescue)
Many decoded Opus/AAC streams exhibit inter-sample peaks between **+2.6 and +3.7 dBTP** due to hot mastering near 0 dBFS combined with lossy phase shifts.
- **NEVER** decode directly to `int16` (hard-clips everything above 0 dBFS into square-wave distortion).
- **ALWAYS** decode straight from the native container (`.webm`/`.m4a`/`.opus`/`.flac`) to **32-bit float WAV (`pcm_f32le`), 44.1 kHz, Stereo**:
  1. Measure True Peak (`dBTP`) and Integrated Loudness (`LUFS`) in `float32`.
  2. Apply dynamic headroom gain so peak amplitude is `≤ -4.0 dBTP` (attenuating at least `-4 dB` if peak > `-1 dBTP`).
  3. Keep the entire internal pipeline (`decode -> Apollo -> Stems -> Time-stretch -> Mix -> Master`) in **`float32` 44.1 kHz**, dithering down to `int16` (TPDF) only on final export.

---

## 2. System Architecture & Hardware Partitioning (Hybrid Local + Cloud GPU Worker)

### 2.1. Hardware & Environment Constraints
- **Local Machine (Dev / Orchestrator / DSP / Web UI):**
  - OS: Linux / macOS, multi-core CPU (e.g., Ryzen 7 5700G 8C/16T, 32 GB RAM).
  - **Do not force PyTorch ROCm on low-bandwidth iGPUs** — local CPU handles ingest, spectral audit, DSP (Rubber Band, SVF filters/delays/EQ, PA mastering), Auto-DJ mixing, FastAPI + Web Studio UI, and quick 1–2 track local fallbacks.
  - **Python Version Pin:** Audio/ML dependencies (`torch`, `allin1`, `natten`, `essentia`, `audio-separator`, `pedalboard`, `pyrubberband`) require **Python 3.11** (`.python-version` = `3.11`) managed via `uv`.
  - System tools: `ffmpeg`, `ffprobe`, `rubberband`, `uv`, `node`, `npm`, `git`.
- **Cloud GPU Worker (Vast.ai or any SSH GPU host — CUDA 12.1/12.4):**
  - **Recommended Vast.ai Template:** Official **PyTorch (cuDNN Devel)** (`pytorch/pytorch:2.4.1-cuda12.1-cudnn9-devel` or `2.5.1-cuda12.4-cudnn9-devel`) with SSH, ≥ 40–50 GB disk, and ≥ 300 Mbps network.
  - Executes heavy neural batch workloads for 10–25 tracks in ~8–15 minutes (< $0.10):
    1. **Apollo Universal AI** (restores lossy high-frequency rolloff/compression artifacts).
    2. **Stem Separation** (4 stems: `drums`, `bass`, `vocals`, `other`).
    3. **Music Structure & Beatgrid (`allin1`)** (downbeats, beats, segments: intro/verse/chorus/drop/break/outro).
    4. **Word-Level Vocal Lyrics (`faster-whisper`)** on the isolated `vocals` stem (~2–3 s/track on GPU) → maps **exact words to Bar/Beat** so the AI Agent picks clean `loop_roll` / `vocal_echo_out` anchors and understands mood.
  - `gpu_runner` supports two modes:
    - `mode="vast_ssh"`: `rsync` uncached `float32` tracks over SSH → run `dijay-worker process-batch` → pull cached artifacts back locally.
    - `mode="local_cpu"`: Local fallback (auto-detects local CUDA/MPS if available, otherwise runs on CPU).

### 2.2. End-to-End Data Flow

```text
[Music Links (Generic Paste) / Local Files]
                │
                ▼  STAGE 1: INGEST & FORENSIC AUDIT (Local CPU)
  • yt-dlp fetches best native stream (-drc excluded, zero MP3 re-encode) or ingests local files
  • Strict URL validation raises UnsupportedSourceError ("Source not supported") for unsupported links
  • ffprobe + FFT cutoff + EBU R128 (LUFS, True Peak dBTP) + Hard-clipping scan
  • Spectrogram PNG + Tier classification: lossless_verified | high_320 | lossy_stream
  • Direct decode -> 44.1 kHz Stereo float32 WAV + Headroom (-4 dBTP ceiling)
                │
                ▼  STAGE 2: AI RESTORATION & STEMS (Cloud GPU SSH / Local Fallback)
  • [lossy_stream only] Apollo Universal (apollo_model_uni.ckpt)
    - Overlap-Add: 12s chunks, 2s overlap, Hann window -> zero clicks & bounded VRAM
  • 4-Stem Separation (drums, bass, vocals, other):
    - "pro_hybrid" preset: BS-RoFormer (clean vocals) + htdemucs_ft (drums/bass/other)
    - "fast_demucs" preset: single-pass htdemucs_ft 4-stem
  • Cache stems & analysis by input SHA-256
                │
                ▼  STAGE 3: MUSIC INTELLIGENCE & AI DJ DIRECTOR (MCP Server)
  • allin1: BPM, Beats, Downbeats, Segments (intro/verse/chorus/drop/break/outro)
  • Essentia (edma profile): Musical Key -> Camelot Wheel (1A..12B)
  • Vocal Activity Map + faster-whisper Word Timestamps on vocals stem
  • Build "Track Musical Dossier" (bar-by-bar JSON + clean cue candidates + hook words)
  • MCP Server (dijay-mcp): AI Agent reads dossiers -> orders set (Peak-Party:
    Vietmix 128-132 -> Vinahouse 134-140, flags > ±6% BPM outliers), choreographs FX,
    track_b_entry_mode & crossfader curve/speed per pair -> validates mode-aware overlaps & saves mix_plan.json
                │
                ▼  STAGE 4: PRO DJ MIXING ENGINE, 17 FX + SAMPLER & AUTO-QC (Local CPU, float32)
  • Time-stretch: pyrubberband (R3 Finer engine, preserves kick transients)
  • Base Transitions: bass_swap | drop_cut | virtual_extended_mix | vocal_bridge_mashup | drop_to_breakdown
  • Track B Entry Modes: transition_start (legacy) | cue_in_at_swap | start_zero_at_swap
  • Crossfader Curves & Speeds: auto | smooth_cosine | equal_power | linear | fast_slam | sharp_cut
    × auto | slow | medium | fast | slam | instant (+ optional crossfader_beats in (0, 64])
  • Signature DJ FX Overlays (17 beatgrid-locked FX, max 2 FX/transition):
    - Core (9): filter_sweep | vocal_echo_out | spiral_out | loop_roll | trans_gate
                riser_build | reverb_wash | vinyl_brake | backspin
    - Long Build & Release (R1): pitch_riser (8-16 bar) | pitched_snare_roll | impact_downlifter
    - Echo & Freeze (R2): long_dub_echo (2-4 bar, fb 0.75-0.85) | echo_freeze
    - Modulation & Turntable (R4): flanger_phaser | bitcrush | scratch_tone_play
  • Beat-Synced One-Shot Sampler (R3, DSP + custom .wav in projects/<project>/samples/):
    - airhorn | reggae_horn | siren | dub_siren | police_siren | laser_zap
      reverse_cymbal_crash | vocal_drop | hype_mc | custom_wav
  • Automated Transition QC (mode-aware): measures bass_clash_db, vocal_clash, beat_offset_ms, energy_dip (pre-swap + full-window + anti-dead-air), true_peak
    + renders transition_plot.png so the AI Agent self-audits before user audition
                │
                ▼  STAGE 5: FAST AUDITION LOOP (Ear-First Workflow)
  • Exports ~30s transition preview clips (noi_01_02.wav, noi_02_03.wav...)
  • User auditions in Web Studio -> swaps presets / shifts cues ±4, ±8 bars -> single transition re-renders in ~3s
                │
                ▼  STAGE 6: PA-READY MASTERING & EXPORT (Local CPU)
  • Single-pass mastering on the full unmastered float32 mix:
    - Optional Matchering 2.0 (blended reference mastering)
    - HPF 28–30 Hz -> Sub-harmonic Bass (40–60 Hz) + Kick Punch (90–110 Hz)
    - Dynamic De-harsh (2.5–4.5 kHz) -> HF Air Exciter (10–18 kHz, 10–15% wet)
    - True Peak Limiter:
      * pa_club profile (PA Club): -10.0 LUFS, -1.0 dBTP
      * youtube profile (Streaming / Video): -14.0 LUFS, -1.0 dBTP
  • Export: 16-bit 44.1 kHz WAV (USB/CDJ/Mixer) + 24-bit FLAC + .cue + Tracklist Timestamps
```

---

## 3. Module-by-Module Technical Details

### 3.1. Stage 1 — Ingest & Forensic Audio Audit (`src/dijay/ingest/`)
- **Downloader (`downloader.py`):**
  - Wraps the `yt-dlp` Python API.
  - Records full provenance in `track_meta.json` (`source_url`, `extractor`, `format_id`, `acodec`, `abr`, `asr`, `original_ext`, `title`, `uploader`, `duration`, `detected_external_download_links`).
  - Uses `UnsupportedSourceError("Source not supported")` with strict `urllib.parse.urlparse()` host/subdomain checks in `_detect_url_source()` and catches `YoutubeDLError` so extractor/platform details never leak into user-facing errors.
  - Never downloads video or transcodes into MP3.
- **Forensic Auditor (`audit.py`):**
  - Inspects `ffprobe` codec, sample rate, and bit depth.
  - Computes **Spectral Rolloff / Cutoff Frequency (99.5% energy rolloff on high-energy / Drop sections)**:
    - `lossless_verified`: PCM/FLAC with spectral energy extending ≥ 20.5 kHz → **Skip Apollo**.
    - `high_320_verified`: MP3 320 / AAC 256 / Opus 256 with cutoff ≥ 19.0 kHz → **Skip Apollo** (unless `--force-apollo`).
    - `lossy_stream`: 128–160 kbps Opus/AAC streams or Fake 320 / Fake WAV (cutoff < 19 kHz) → **Enable Apollo**.
  - Measures EBU R128 (`LUFS`, `LRA`, `True Peak dBTP`) and **Hard Clipping Detector** (consecutive samples pinned at ceiling ≥ 3 samples) → flags `warning_clipping` when `true_peak > +2.0 dBTP` or flat-top clipping is present.
  - Generates `spectrogram.png` (`ffmpeg -lavfi showspectrumpic=s=1280x720:legend=1`) for the Web UI.
- **Safe Decoder (`decoder.py`):**
  - Decodes directly to `44100 Hz`, Stereo, `pcm_f32le` using `soxr` (`-af "aresample=44100:resampler=soxr:precision=28,volume={headroom_db}dB"`).
  - Supports optional soft de-clipping before Stage 2 AI.

### 3.2. Stage 2 — AI Restoration & Stem Separation (`src/dijay/ai/` & `worker/`)
- **Apollo Universal (`apollo.py`):**
  - Model: **`apollo_model_uni.ckpt`** (~147 MB, Lew's Universal Super Resolution from `patriotyk/Apollo` on Hugging Face; architecture from `JusperLee/Apollo`), resolved via `resolve_apollo_checkpoint()` (supporting both local `models/apollo/` and automatic Hugging Face download).
  - **Do not** substitute JusperLee's MP3-only checkpoint for Opus streams.
  - Required input: `44.1 kHz float32` with `-4 dBTP` headroom.
  - **Overlap-Add Engine:** 12s chunks with 2s overlap and symmetric Hann/cosine crossfades to eliminate boundary clicks and bound VRAM.
  - Uses `torch.amp.autocast('cuda', dtype=torch.bfloat16)` on Ampere+ GPUs (~10–25 s/track).
- **Stem Separation (`stems.py`):**
  - Outputs 4 aligned stems: `drums`, `bass`, `vocals`, `other` (`44.1 kHz`, exact sample-length parity).
  - **`pro_hybrid` (default on 24 GB+ GPUs):**
    1. `audio-separator` + **BS-RoFormer** (`model_bs_roformer_ep_317_sdr_12.9755.ckpt` or SOTA equivalent) isolates ultra-clean `vocals` and `instrumental` (`mix - vocals`).
    2. **`htdemucs_ft`** splits `instrumental` into `drums`, `bass`, `other` so vocal bleed during `vocal_echo_out` or `virtual_extended_mix` stays minimal.
  - **`fast_demucs`:** Single-pass `htdemucs_ft` 4-stem separation for CPU or rapid iteration.
  - **Stem-Level Micro-Enhancement (`stem_dsp.py`):** Gentle 28 Hz bass HPF, subtle drum transient polish, and 2.5–4 kHz vocal de-harsh without pushing gain to the ceiling so two summed tracks stay clean.

### 3.3. Stage 3 — Music Intelligence, Track Dossier & AI DJ Director (`src/dijay/analysis/`, `planner/`, `mcp/`)
- **Beatgrid & Structure (`structure.py`):**
  - Runs `allin1` (PyTorch) for `bpm`, `beats[]`, `downbeats[]`, and `segments[]` (`intro`, `verse`, `chorus`, `inst`/`drop`, `break`, `outro`).
  - Club-music post-processing: normalizes **half-time / double-time BPM** (e.g., 69 BPM → 138 BPM) and computes per-bar `drums + bass` energy curves to separate real **Drops** from **Breakdowns**.
- **Key & Camelot (`harmony.py`):**
  - Runs `Essentia` (`KeyExtractor`, `profileType='edma'`) → **Camelot Wheel** (`1A`–`12B`) with `strength`.
- **Vocal Activity Map & Word-Level Lyrics (`vocal_map.py`, `lyrics.py`):**
  - Computes per-beat RMS on the `vocals` stem (`Vocal-Aware Cut`).
  - Runs **`faster-whisper` (`large-v3-turbo`)** on the clean `vocals` stem (~2–3 s/track on GPU) for **word-level Bar/Beat timestamps**, identifying hook words right before drops/chorus ends for accurate `loop_roll` or `vocal_echo_out`.
- **Track Musical Dossier (`dossier.py`):**
  - Token-light JSON summary per track: `bpm`, `camelot`, `energy_avg`, `energy_peak`, `source_tier`, `warnings`, segment map with `vocal_density` and `kick_bass_energy`, plus downbeat-snapped **Clean Exit / Entry Candidates** with trailing hook words.
- **Base Sequencer & Pair Recommendations (`planner/sequencer.py`, `planner/cue_selector.py` — default `peak_party`):**
  - Built for continuous club sets (Vietmix 128–132 → Vinahouse 134–140 BPM): clusters around the dominant energy tempo, flags BPM outliers (`> ±6%`) in `r3_filter_report.json` instead of dropping tracks silently, and orders tracks by **Camelot Wheel** (`dist=0` > `±1` > `A↔B` > `+2 energy boost`), minimal BPM stretch (`< 3%` preferred for lossy tracks), and rising energy arc.
  - **Mode-Aware Middle-Track Overlap Validation (`sequencer.py`):** Uses `compute_post_swap_bars(tb) = 1 if tb <= 1 else tb - (tb // 2)` and `compute_next_min_cue_out_bar(prev_tr)` (`cue_in_bar + transition_bars` for `transition_start`, `cue_in_bar + post_swap_bars` for `cue_in_at_swap`, `1 + post_swap_bars` refined against `structures[tid]["downbeats"]` and `post_swap_in_sec` for `start_zero_at_swap`).
  - **Pair-Aware Crossfader & `at_swap` Suggestions (`cue_selector.py`):** `_recommend_crossfader` selects curve/speed/`crossfader_beats` per `base_transition`, Camelot distance, and `vocal_clash_risk`; `check_pair_compatibility` recommends `start_zero_at_swap`/`cue_in_at_swap` for quiet/vocal bar-1 openings; `build_transition_suggestions` adds `swap_cue_in_entry` and `cold_start_0s` cards while `select_transition_spec` keeps `(transition_start, auto, auto, None)` defaults for backward compatibility.
- **MCP Server (`src/dijay/mcp/server.py` — `dijay-mcp` via `FastMCP` over `stdio`):**
  - Exposes 12 tools so an AI Agent acts as a full **DJ Director**:

  | MCP Tool | Purpose for AI Agent |
  | :--- | :--- |
  | `dijay_list_tracks(project)` | Lists all tracks: BPM, Camelot, duration, energy, source tier, clipping/BPM warnings. |
  | `dijay_get_track_dossier(project, track_id)` | Reads bar-by-bar structure, vocal map, lyrics per bar, and clean cue-in/cue-out candidates. |
  | `dijay_check_pair(project, track_a, track_b)` | Evaluates Camelot compatibility, BPM stretch %, vocal clash risk, and recommended Base/FX combos plus `recommended_track_b_entry_mode`, `recommended_crossfader_curve`, `recommended_crossfader_speed`, and `recommended_crossfader_beats`. |
  | `dijay_suggest_order(project, mode="peak_party")` | Generates an initial mathematical track order (BPM + Camelot + Energy) for creative refinement. |
  | `dijay_list_fx_catalog()` | Returns all 5 Base Transitions, 17 FX Overlays (param names, defaults, bounds), Sampler Presets, `track_b_entry_modes`, `crossfader_curves`, `crossfader_speeds`, and `crossfader_beats` schema. |
  | `dijay_list_samples(project)` | Lists custom `.wav` files in `projects/<project>/samples/`. |
  | `dijay_set_mix_plan(project, plan)` | Validates and saves `mix_plan.json` (BPM ≤ ±6%, downbeat bounds, `crossfader_beats` in `(0, 64]`, mode-aware middle-track overlaps, combo diversity, valid `.wav` paths). |
  | `dijay_update_transition(project, index, ...)` | Updates a single transition (base preset, `track_b_entry_mode`, `crossfader_curve`, `crossfader_speed`, `crossfader_beats`, `clear_crossfader_beats`, `fx_overlays` + `params`, ±4/±8 bar cue shifts, `sampler_events`). |
  | `dijay_set_sampler_events(project, sampler_events, transition_index=None)` | Updates beat-synced one-shot sampler events for one transition or the full set (`MixPlan.sampler_events`). |
  | `dijay_render_preview(project, index)` | Renders a ~30s transition preview (`noi_XX_YY.wav`) in ~2–5s. |
  | `dijay_qc_transition(project, index)` | **Auto-QC:** measures `beat_offset_ms`, `bass_clash_db`, `vocal_clash_score`, `energy_dip_db`, `true_peak_dbtp` + renders `transition_plot.png` so the Agent can inspect & repair technical flaws before user audition. |
  | `dijay_render_master(project, profile="pa_club")` | Renders full `float32` mix (auto-detecting `samples/*.wav` edits), masters, and exports WAV/FLAC/`.cue`/`tracklist.txt`. |

### 3.4. Stage 4 — Pro DJ Mixing Engine & Composable FX (`src/dijay/mixer/`)
- **Time-Stretching (`stretch.py`):**
  - Uses `pyrubberband` with **R3 Finer (`--fine` / `engine=finer`)** and transient preservation so club kicks remain punchy, with smooth BPM ramping across transitions (strictly `≤ ±6%`).
- **Two-Layer Composable Transitions (`1 Base Transition + 0..2 FX Overlays`):**
  - **Group A — Base Transitions (5):**
    1. `bass_swap`: 16–32 beat blend; mutes incoming bass/vocals, executes clean 1–2 beat bass handoff on Beat 1 at midpoint.
    2. `drop_cut` (Slam Drop): Builds tension on Track A then cuts hard on Beat 1 straight into Track B's Drop.
    3. `virtual_extended_mix`: Mutes Track B's early vocals during drum overlap and opens vocals cleanly once Track A exits.
    4. `vocal_bridge_mashup`: On harmonic matches (`dist ≤ 1`), carries Track A's `vocals` stem over Track B's incoming `drums + bass + other` groove.
    5. `drop_to_breakdown`: Pulls Track A drums out into Track B's atmospheric breakdown for contrast or larger tempo resets.
  - **Group B — Signature DJ FX Overlays (17 beatgrid-synced overlays, `max_length=2` per transition):**
    - *Core (9):* `filter_sweep` (SVF `float64`), `vocal_echo_out` (ping-pong delay + reverb + HPF), `spiral_out` (BPM delay + progressive pitch climb), `loop_roll` (`1 → 1/2 → 1/4 → 1/8` stutter + rising HPF), `trans_gate` (1/8–1/16 rhythmic chopper), `riser_build` (white-noise sweep + snare roll), `reverb_wash`, `vinyl_brake`, `backspin`.
    - *R1 — Long Build-Up & Release (3):* `pitch_riser` (8–16 bar phase-accumulated stereo supersaw / vocal uplifter), `pitched_snare_roll` (`1/4 → 1/8 → 1/16` + optional `1/32` with climbing pitch), `impact_downlifter` (Beat-1 Drop sub-boom + exhaust; **QC Invariant:** summed into `mixed` and `bus_b` only, keeping `bus_a` `< 120 Hz` measurement uncontaminated).
    - *R2 — Long Dub Echo & Echo Freeze (2):* `long_dub_echo` (2–4 bars / 8–16 beats, `feedback 0.75–0.85`, 6th-order Butterworth HPF `≥ 260 Hz` + progressive LPF darkening), `echo_freeze` (causal pre-`f0` capture sustained into ringing cloud, ducking `a_drums`/`a_bass`, cosine cut `10 ms` before Drop).
    - *R4 — Modulation, Texture & Turntable (3):* `flanger_phaser` (`flanger`/`jet`/`phaser`), `bitcrush`, `scratch_tone_play` (`baby_scratch`/`transform`/`tone_play`/`combo`). In `render_transition`, `flanger_phaser` and `bitcrush` process `a_drums`, `a_other`, `a_vocals` (**excluding `a_bass`**) to protect sub-bass phase.
  - **Group C — Beat-Synced DJ One-Shot Sampler (`src/dijay/mixer/sampler.py`, R3):**
    - Supports 10 `SamplerSoundType` presets (`airhorn`, `reggae_horn`, `siren`, `dub_siren`, `police_siren`, `laser_zap`, `reverse_cymbal_crash`, `vocal_drop`, `hype_mc`, `custom_wav`).
    - Supports transition-relative placement (`anchor` + `beat_offset` snapped to `snap_subdivision`, max 8/transition) and track-relative placement (`track_id`, `bar`, `beat`, max 64/set) linearly interpolated across segment maps in `render_full_mix` and preview windows.
    - Custom `.wav` files in `projects/<project>/samples/` are validated against path traversal (`..`, `\`, `\x00`, outside `samples/` / `project_root`, `≤ 50 MB`), normalized to `44100 Hz` stereo `float32` (`-3 dBFS` pre-gain), and optionally pitch-shifted via `pedalboard.PitchShift`.
    - `reverse_cymbal_crash` uses `trigger_offset_samples` pre-roll so the crash lands squarely on the target beat; `_StreamingWavWriter` maintains a rolling pre-flush lookback buffer (`≤ 32 beats` + safety margin) so negative `beat_offset` and pre-roll swells work seamlessly across chunk boundaries.
  - **Track B Entry Modes & Crossfader Curves/Speeds (`fx.py`, `transitions.py`, `engine.py`, `exporter.py`):**
    - *Shared Swap Grid:* `compute_transition_grid()` and `compute_swap_sample()` in `transitions.py` are imported by `engine.py` so `build_preview_context_with_buses` and `render_full_mix` compute the exact same `swap_sample` before slicing Track B (`_compute_track_b_entry_window`). `exporter.py` `resolve_track_timings` Priority 3 mirrors the same `start_sample_b` and `solo_start_sample` math, and `mix_timeline.json` records `"transitions"` (`start_sec`, `swap_sec`, `end_sec`, `xf_start_sec`, `xf_end_sec`, `track_b_entry_mode`, `crossfader_curve`, `crossfader_speed`, `crossfader_beats`, `resolved_crossfader_curve`) alongside incoming track timing metadata.
    - *R2 `at_swap` Entry (`cue_in_at_swap` / `start_zero_at_swap`):* `[0, swap_sample)` keeps all Track B stems strictly `0.0`; `[swap_sample, overlap_n)` plays all 4 stems at `1.0` after an anti-click raised-cosine fade-in of `<= 2.0 ms` (`<= 88` samples at `44.1 kHz`), from `cue_in_sample` (`cue_in_at_swap`) or `0.00s` (`start_zero_at_swap`, while BPM calibration still anchors around `cue_in_bar`).
    - *R3 Crossfader Curves & Speeds:* `crossfader_curves()` (`fx.py`) implements `smooth_cosine`, `equal_power`, `linear`, `fast_slam` (`w = t^3` warped equal-power), and `sharp_cut` (anti-click equal-power micro-edge). `resolve_crossfader_window()` (`transitions.py`) resolves `slow` (full overlap), `medium` (~8 beats centered), `fast` (~2 beats centered), `slam` (~0.5 beat ending at `swap_sample`), `instant` (~15 ms ending at `swap_sample`), and explicit `crossfader_beats`. In `bass_swap`, `env_a_bass` stays clamped to `env_a_xf` so sub-bass clears cleanly by `swap_sample`, while `filter_sweep` and `reverb_wash` automatically shift pre-swap (`[swap_sample - 4 * beat_n, swap_sample)`) when `xf_end <= swap_sample`. When `(transition_start, auto, auto, None)` is set, `render_transition` executes the untouched bit-exact legacy path.
- **Automated Transition QC (`src/dijay/mixer/qc.py`):**
  - Verifies `beat_offset_ms < 5.0`, `bass_clash_db <= -12.0`, `vocal_clash_score <= 0.30`, `true_peak_dbtp <= 0.0`, and mode-aware `energy_dip_db` (`transition_start`: `<= 6.0` or `<= 12.0` for `drop_to_breakdown` / `vinyl_brake` / `backspin` / `echo_freeze` / `scratch_tone_play`; `cue_in_at_swap`: strict Beat-1 downbeat `< 5.0 ms`, pre-swap dip `<= dip_limit`, post-swap anti-dead-air/attenuation `<= 3.0 dB`, full-window cap `<= 18.0 dB`; `start_zero_at_swap`: Track A beatgrid enforced while unquantized `0.00s` Track B is exempted, pre-swap dip `<= dip_limit`, post-swap anti-dead-air enforced, full-window cap `<= 24.0 dB`) + renders `transition_plot.png` (and reads `PreviewMetadata.swap_sec` in WAV-only fallback).
  - Uses a single-capture `beat_align_bus_a` snapshot right after Step 2 base routing (before Step 3 FX or `sampler_events`) and inspects `samples/*.wav` `mtime` for stale invalidation.

### 3.5. Stage 5 — Human-in-the-Loop Auditioning (`src/dijay/preview/`)
- `dijay preview <project>` outputs ~30–40s clips (`previews/noi_01_02.wav`, ...) plus transition region coordinates for Web Studio waveform highlights.
- Changing a preset, FX parameter, sampler hit, or cue shift re-renders **only that single transition** in ~2–5 seconds.

### 3.6. Stage 6 — PA-Ready Mastering & Export (`src/dijay/master/`)
Runs **once** on the full unmastered `float32` mix:
1. **Optional Reference Mastering (`Matchering 2.0`):** Controlled blend (`30–60%`) against a user-supplied reference WAV.
2. **PA-Ready DSP Chain (`pedalboard` + `scipy` + `pyloudnorm`):**
   - 4th-order Butterworth HPF at `28–30 Hz` (protects club subwoofers).
   - Octave-down sub-harmonic enhancer (`70–120 Hz` → `35–60 Hz`, `10–15%` blend) + `+1.0–1.5 dB` kick body punch at `95–105 Hz`.
   - Dynamic de-harsh (`2.5–4.5 kHz`) + HF air exciter (`6–11 kHz` → `tanh` → HPF `11 kHz`, `10–15%` blend).
   - Oversampled True Peak Limiter:
     - `pa_club` (**PA Club**): `-10.0 LUFS`, `-1.0 dBTP` ceiling.
     - `youtube` (**Streaming / Video**): `-14.0 LUFS`, `-1.0 dBTP` ceiling.
3. **A/B Comparison Clips:** Outputs 20s pre/post clips loudness-matched at **`-12.0 LUFS`** (`ab_pre_master_12lufs.wav` vs `ab_post_master_12lufs.wav`).
4. **Deliverables:** `set_final_pa.wav` (16-bit / 44.1 kHz TPDF dithered), `set_final_archive.flac` (24-bit), optional `set_final.mp3` (320 kbps CBR), `set_final.cue`, and `tracklist.txt`.

---

## 4. Application Layout (CLI + Bilingual Web Studio UI)

### 4.1. Repository Structure (`<repo_dir>`)

```text
<repo_dir>/
├── README.md                       # English showcase (benchmark, live UI visuals, zero-install agent workflow)
├── README.vi.md                    # Parallel Vietnamese showcase
├── AGENTS.md                       # AI Agent operating & MCP guide (English)
├── AGENTS.vi.md                    # AI Agent operating & MCP guide (Vietnamese)
├── DEVELOPMENT.md                  # Architecture & developer guide (English)
├── DEVELOPMENT.vi.md               # Architecture & developer guide (Vietnamese)
├── dijay-mcp.json                  # Portable MCP config (--directory ., DIJAY_PROJECTS_DIR=./projects)
├── docs/
│   └── UPGRADE_PLAN_SWAP_ENTRY_CROSSFADER.md # R2/R3 Track B entry & crossfader design + pilot_8tracks check
├── pyproject.toml                  # Managed by uv (Python 3.11)
├── .python-version                 # 3.11
├── src/
│   └── dijay/
│       ├── __init__.py
│       ├── cli.py                  # Typer CLI: init, add, audit, enhance, analyze, plan, preview, render, master, serve
│       ├── config.py               # Pydantic settings (paths, audio params, SSH GPU config, mastering profiles)
│       ├── models.py               # Schemas: TrackAudit, TrackAnalysis, TransitionSpec, MixPlan, ProjectState
│       ├── ingest/
│       │   ├── downloader.py       # yt-dlp zero-reencode + UnsupportedSourceError (strict urlparse + YoutubeDLError)
│       │   ├── audit.py            # ffprobe, FFT spectral cutoff, LUFS/dBTP, hard-clipping scan, spectrogram PNG
│       │   └── decoder.py          # Direct float32 44.1 kHz decode + dynamic headroom
│       ├── ai/
│       │   ├── apollo.py           # Apollo Universal (apollo_model_uni.ckpt) + Hann Overlap-Add chunking
│       │   ├── stems.py            # Pro Hybrid (BS-RoFormer + htdemucs_ft) & Fast (htdemucs_ft)
│       │   └── remote_gpu.py       # SSH/rsync GPU batch runner (upload float32 -> run worker -> pull cache)
│       ├── analysis/
│       │   ├── structure.py        # allin1 wrapper + half/double-time BPM normalization + bar energy curve
│       │   ├── harmony.py          # Essentia KeyExtractor (edma) -> Camelot Wheel
│       │   ├── vocal_map.py        # Vocal stem RMS per-beat & phrase boundary detector
│       │   ├── lyrics.py           # faster-whisper word-level timestamps mapped to Bar/Beat on vocals stem
│       │   └── dossier.py          # Track Musical Dossier builder (JSON for AI Agent & MCP)
│       ├── planner/
│       │   ├── sequencer.py        # Peak-party BPM clustering (±5-6% max) + Camelot ordering + Energy Arc
│       │   └── cue_selector.py     # Vocal-aware cue-out/cue-in & auto transition/FX combo selector
│       ├── mixer/
│       │   ├── stretch.py          # pyrubberband (R3 Finer) + smooth BPM ramp
│       │   ├── fx.py               # 17 DSP FX: Core (9) + R1 Build/Impact (3) + R2 Dub Echo/Freeze (2) + R4 Flanger/Bitcrush/Scratch (3)
│       │   ├── sampler.py          # R3 Beat-Synced One-Shot Sampler (DSP synthesis + custom .wav loader + headroom/resample)
│       │   ├── transitions.py      # Composable Base Transitions (5) + FX Overlays (17, max 2) + Sampler scheduling
│       │   ├── qc.py               # Automated Transition QC (bass/vocal clash, beat offset, energy dip, transition_plot.png)
│       │   └── engine.py           # Single-transition preview or full-set float32 streaming render + rolling pre-flush sampler
│       ├── mcp/
│       │   └── server.py           # MCP Server (FastMCP over stdio, 12 tools) for AI Agent DJ direction
│       ├── master/
│       │   ├── stem_dsp.py         # Stem-level micro cleanup (Bass HPF, Kick punch, Vocal de-harsh)
│       │   ├── pa_master.py        # PA-ready chain (HPF 28Hz, Sub-harmonic, De-harsh, HF Exciter, True Peak Limiter)
│       │   ├── reference.py        # Optional Matchering 2.0 blended reference mastering
│       │   └── exporter.py         # 16-bit dithered WAV, 24-bit FLAC, MP3 320, .cue, tracklist.txt
│       └── api/
│           ├── server.py           # FastAPI server (REST + WebSocket progress logs + audio streaming)
│           └── routes/             # projects, tracks, gpu_jobs, plan, previews, samples, export
├── worker/
│   ├── README.md / README.vi.md    # GPU worker runbook (EN/VI)
│   ├── setup_vast.sh               # 1-command Vast.ai CUDA 12.x setup (/venv/dijay + Apollo/RoFormer/Demucs/allin1/Whisper)
│   └── gpu_batch.py                # Standalone GPU batch runner CLI
├── web/                            # Local Web Studio UI (Vite + React + TypeScript + Tailwind + WaveSurfer.js + i18n EN/VI)
│   └── src/
│       ├── i18n/                   # EN/VI translation dictionaries + EN | VI switcher across all 3 views
│       ├── pages/                  # ProjectsPage, ImportAuditPage, AiRunnerPage, TransitionDeckPage, MasterExportPage, LiveDeckPage
│       ├── live/                   # 60fps Live DJ Deck choreography for all 17 FX & sampler cues
│       └── components/             # QualityBadge, SpectrogramModal, CamelotPill, WaveformTransitionPlayer, DjMixerCenter
├── scripts/
│   └── benchmark_opus_restoration.py # Reproducible Opus vs Lossless Apollo Universal benchmark
├── projects/                       # Per-set working directories (gitignored)
│   └── <project_name>/
│       ├── project.json
│       ├── mix_plan.json           # Single Source of Truth (fx_overlays + sampler_events; edited via UI, CLI, or MCP)
│       ├── raw/                    # Untouched native downloaded or local source files
│       ├── decoded/                # float32 44.1 kHz headroom-adjusted WAVs
│       ├── cache/                  # SHA-256 caches: apollo/, stems/, analysis/, spectrograms/
│       ├── samples/                # Custom .wav one-shot sampler files (DJ tags, vocal drops, hype MC...)
│       ├── previews/               # noi_01_02.wav, noi_02_03.wav...
│       └── exports/                # set_final_pa.wav, set_final_archive.flac, set_final.cue, tracklist.txt
└── tests/                          # Automated unit, integration & E2E tests with synthetic signals
```

### 4.2. Web Studio UI Screens (Bilingual `EN | VI`, Default `EN`)
1. **Screen 1 — Import & Audit (`ImportAuditPage`):**
   - Generic music-link paste input (**zero URL placeholders**, generic `"Source not supported"` error mapping) + local file drag-and-drop & file picker (`.wav`, `.flac`, `.aiff`, `.aif`, `.mp3`).
   - Forensic table showing native format, quality badge (`Lossless`, `High 320 / 256k`, `Lossy Stream → Apollo`, `⚠️ Clipping +3.7 dBTP`), and Spectrogram modal.
2. **Screen 2 — AI & Stems (`AiRunnerPage`):**
   - Choose **Local GPU / CPU (Auto-detect)** or **External Rented GPU (SSH)** (paste any `ssh -p ... user@host` command with parsed host/port/user/key preview), start **"Restore, Separate Stems & Analyze"**, and monitor real-time WebSocket progress. Offers local fallback if the external SSH server is unreachable.
3. **Screen 3 — Transition Deck (`TransitionDeckPage`):**
   - Displays the BPM-clustered, Camelot-ordered setlist (with drag/button reorder), WaveSurfer.js 30s preview player (with `swap_sec` marker), **5 Base Transitions**, **Track B Entry Mode** (`transition_start` / `cue_in_at_swap` / `start_zero_at_swap`) + `cue_in_bar` controls, **Crossfader Curve & Speed** (`smooth_cosine`..`sharp_cut` × `slow`..`instant` + `crossfader_beats`), **17 FX Overlays** (max 2, inline parameter controls), Auto-QC status badges + plot modal, **Custom `.WAV` Sampler Library & Beat-Synced Pad Manager**, quick-trim / extended-outro buttons, and **~3s single-transition re-render**.
4. **Screen 4 — Master, Export & Live DJ Deck (`MasterExportPage` + `LiveDeckPage`):**
   - Select **PA Club (`-10.0 LUFS`)** or **Streaming / Video (`-14.0 LUFS`)**, optional Matchering 2.0 reference WAV + blend slider, **-12.0 LUFS loudness-matched A/B Comparison Player**, export downloads (`.wav`, `.flac`, `.mp3`, `.cue`, `tracklist.txt`), and **60fps Live DJ Deck** (`/:slug/play`, `choreography.ts` + `DjMixerCenter.tsx`) synchronized with `swap_sec`, pre-swap Track B `CUE READY` platter hold, and curve/speed crossfader motion.

---

## 5. Phased Implementation Roadmap & Verification Gates

1. **Phase 1 — Ingest & Forensic Audit:** Python 3.11 + `uv`, `downloader.py` (zero re-encode, strict URL `UnsupportedSourceError`), `audit.py` (FFT cutoff, EBU R128, clipping, spectrogram), `decoder.py` (`float32 44.1 kHz`, `true_peak <= -3.9 dBTP`).
2. **Phase 2 — Cloud GPU Worker & Apollo/Stems:** `worker/setup_vast.sh` + `worker/gpu_batch.py`, `apollo.py` (`resolve_apollo_checkpoint()`, 12s/2s Hann overlap-add, 0-click sample-exact output), `stems.py` (`pro_hybrid` BS-RoFormer + `htdemucs_ft` & `fast_demucs`), `remote_gpu.py` SSH/rsync + SHA-256 caching.
3. **Phase 3 — Music Intelligence, Dossier & MCP Server:** `structure.py` (`allin1` + half/double-time BPM), `harmony.py` (Essentia `edma` → Camelot), `vocal_map.py`, `lyrics.py` (`faster-whisper`), `dossier.py`, `sequencer.py` (`peak_party` ≤ ±6% BPM), `mcp/server.py` (12 tools over `stdio`) + portable `dijay-mcp.json`.
4. **Phase 4 — Pro DJ Mixing Engine, 17 FX, DJ Sampler & Auto-QC:** `stretch.py` (`pyrubberband` R3 Finer), `fx.py` (17 FX overlays), `sampler.py` (9 DSP presets + `custom_wav`, path-traversal guard, pre-roll & rolling pre-flush streaming), `transitions.py`, `qc.py` (< 5 ms beat offset, ≤ -12 dB bass clash, ≤ 0.30 vocal clash, `transition_plot.png`), `engine.py`.
5. **Phase 5 — PA-Ready Mastering & Export:** `stem_dsp.py`, `pa_master.py` (`-10 LUFS` PA Club / `-14 LUFS` Streaming/Video, `-1.0 dBTP`), `reference.py` (Matchering 2.0), `exporter.py` (WAV 16-bit, FLAC 24-bit, `.cue`, `tracklist.txt`, `-12 LUFS` A/B clips).
6. **Phase 6 — Bilingual Web Studio UI & Live DJ Deck:** FastAPI REST + WebSocket + HTTP Range streaming, React/Vite/Tailwind/WaveSurfer.js UI with `EN | VI` switcher across all 3 views, generic R3 Ingest UI, 17-FX inline UI, `.wav` sampler manager, and 60fps Live DJ Deck (`dijay serve`).

---

## 6. Mandatory Engineering Invariants for AI Agents

1. **Audio Precision Invariant:** Never convert intermediate audio to lossy MP3/M4A or truncate to `int16` mid-pipeline. All internal DSP (including `.wav` sampler resampling/normalization in `mixer/sampler.py`) operates in **`(2, N)` `np.float32`** at `44100 Hz` (with `float64` IIR SOS filters and `resample_poly`) and guarantees zero `NaN`/`Inf`/hard-clipping (`true_peak_dbtp <= 0.0`).
2. **Zero Phase/Click & Beatgrid Invariants:** Every splice, loop roll, bass swap, stem mute, FX window (R1/R2/R4), and one-shot sampler edge uses `5–15 ms` cosine micro-fades — except `at_swap` (`cue_in_at_swap` / `start_zero_at_swap`) Track B Beat-1 entry at `swap_sample`, which uses a `<= 2.0 ms` (`<= 88` samples) raised-cosine anti-click edge so Beat-1 onset stays `< 5.0 ms` for Auto-QC. Swept filters (`filter_sweep`, `pitch_riser`, `impact_downlifter`, `vinyl_brake`) update SVF coefficients over small blocks (`64–128 samples`) with continuous `zi`. Preserve the **single-capture `beat_align_bus_a` guard** and keep `impact_downlifter` / `sampler_events` out of `bus_a`.
3. **Caching, Stale Invalidation & Idempotency:** GPU-intensive artifacts are cached by **input SHA-256 + model name + parameter version**. Stale-render checks (`needs_full_render`, `_needs_full_render`, `run_qc_for_project`) also track `mtime` on `projects/<project>/samples/*.wav`.
4. **Config-Driven (`mix_plan.json`) & Security Invariants:** Never hardcode cue points, FX params, crossfader windows, or sampler placements; persist everything in `mix_plan.json` (100% backward-compatible: omitting `sampler_events` or omitting `track_b_entry_mode`, `crossfader_curve`, `crossfader_speed`, `crossfader_beats` resolves to `(transition_start, auto, auto, None)` and executes the bit-exact legacy DSP path). Validate every sampler `wav_path` strictly (`.wav` only, reject `..`, `\`, `\x00`, or paths outside `project_root` / `samples/`).
5. **Environment Discipline:** Always invoke Python/CLI via `uv run` (Python 3.11) and keep heavy GPU dependencies isolated under `[project.optional-dependencies] gpu`.
6. **Testing & Objective Verification:** Default `uv run pytest` runs the fast unit/integration suite in parallel (`-n auto`, capped to ~60% of logical CPUs via `tests/conftest.py` / `DIJAY_PYTEST_CPU_RATIO=0.6`, excluding `e2e` and `slow` tests) with automatic `tmp_path` cleanup (`tmp_path_retention_policy = "failed"`). Use `uv run pytest -m slow`, `uv run pytest -m e2e`, or `uv run pytest -m ""` (with off-`/tmp` `TMPDIR` and `--basetemp` when running full WAV suites) to verify long-running DSP invariants, beatgrid alignment, LUFS/True Peak targets, MCP/API contracts, and zero-clipping; export 30s previews (`previews/noi_XX_YY.wav`) for subjective listening checks.
