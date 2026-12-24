<div align="center">

# `dijay` — Agent-First Auto-DJ Mix Studio

**English** | [Tiếng Việt](README.vi.md)

**Direct continuous club & nonstop DJ sets (Vinahouse, Vietmix, Club Remix) in natural language — and audition every transition by ear.**

[![Python 3.11](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![MCP 12 Tools](https://img.shields.io/badge/MCP-12_Tools-6E40C9)](dijay-mcp.json)
[![Web Studio EN/VI](https://img.shields.io/badge/Web_Studio-EN_%7C_VI-0EA5E9)](web/src/i18n/translations.ts)
[![DSP Float32 44.1kHz](https://img.shields.io/badge/DSP-float32_44.1kHz-10B981)](DEVELOPMENT.md)

<br />

![dijay Live DJ Deck in action](docs/assets/06-live-deck.gif)

</div>

---

## Why `dijay`?

Most automated DJ scripts blindly crossfade MP3s at fixed bars, clash vocals, muddy sub-bass, and flatten energy. **`dijay`** treats mixing as an **AI-directed audio engineering workflow** backed by a `44.1 kHz` `float32` DSP engine, stem-aware analysis, an **MCP Server (`dijay-mcp`)**, and a **bilingual (`EN | VI`) Web Studio + 60fps Live DJ Deck**.

You describe the vibe, paste music links or drop local audio files, and judge the mix **by ear**. Your AI Agent handles dependency setup, lossless-preserving ingest, AI restoration & 4-stem separation, beatgrid/lyric intelligence, DJ FX choreography, Auto-QC verification, and PA-ready mastering.

---

## Zero-Manual-Install AI Agent Workflow

You do **not** need to install Python packages, build frontends, or memorize CLI commands yourself. Open **Claude Code, Cursor, Antigravity, Codex, or Windsurf** and paste this single prompt:

```text
Clone git@github.com:quangnv13/dijay.git into a local folder and set up the entire dijay studio automatically for me:
1. Check and install any missing system prerequisites (uv, ffmpeg, ffprobe, rubberband, Node.js/npm).
2. Run `uv sync` and build the Web Studio frontend (`cd web && npm install && npm run build`).
3. Register `dijay-mcp.json` (pointing to the cloned repo and `./projects`) and follow AGENTS.md.
4. Start the Web Studio (`uv run dijay serve --host 127.0.0.1 --port 8000`) and guide me step-by-step to build my first nonstop DJ set!
```

Once running, simply talk to your agent in plain English or Vietnamese:
- *"Create a new nonstop project called `friday_club` and add these tracks."*
- *"Run Stage 2 AI on the cheapest stable Vast.ai GPU via `$VAST_KEY`, pull all caches back, and destroy the instance right after."*
- *"Direct transition 3 with an 8-bar `pitch_riser`, `impact_downlifter` on Beat 1, and a `reverse_cymbal_crash` sampler."*
- *"Transition 2 feels like the vocals clash — inspect the QC plot and fix it."*
- *"Master the full set for a PA Club sound system and generate my A/B comparison clips."*

---

## Key Capabilities

| Stage | What `dijay` Does |
| :--- | :--- |
| **1. Zero-Reencode Ingest & Forensic Audit** | Paste music links in the generic link-paste field (with clean `"Source not supported"` handling for unsupported URLs) or drag & drop local `WAV` / `FLAC` / `AIFF` / `MP3` files. Audits native codec, spectral cutoff (catching Fake 320 / Fake WAV), LUFS, True Peak, and hard clipping, then decodes straight to `float32 44.1 kHz` with `-4.0 dBTP` headroom. |
| **2. AI Restoration & 4-Stem Separation** | Restores lossy streams with **Apollo Universal** (12s chunks, 2s Hann overlap-add), separates 4 clean stems (`BS-RoFormer` + `htdemucs_ft`), and extracts downbeats/structure (`allin1`), Camelot key (`Essentia`), and beat-aligned word-level lyrics (`faster-whisper`). Runs locally or on an External Rented GPU (SSH) / auto-provisioned Vast.ai instance. |
| **3. AI DJ Director (`dijay-mcp`)** | Sequences tracks by Camelot Wheel + energy arc (`peak_party` or `harmonic_smooth`) while flagging BPM outliers (`> ±6%`). Combines **5 Base Transitions** (`bass_swap`, `drop_cut`, `virtual_extended_mix`, `vocal_bridge_mashup`, `drop_to_breakdown`) with **17 Composable FX Overlays** and **Beat-Synced One-Shot Sampler Events**. |
| **4. 17 FX Overlays & R3 DJ Sampler** | **Core (9):** `filter_sweep`, `vocal_echo_out`, `spiral_out`, `loop_roll`, `trans_gate`, `riser_build`, `reverb_wash`, `vinyl_brake`, `backspin` · **Build & Release (3):** `pitch_riser` (8–16 bars), `pitched_snare_roll`, `impact_downlifter` · **Dub Echo & Freeze (2):** `long_dub_echo`, `echo_freeze` · **Modulation & Turntable (3):** `flanger_phaser`, `bitcrush`, `scratch_tone_play` · **Sampler (10):** 9 built-in DSP presets + custom `.wav` drops from `projects/<project>/samples/`. |
| **5. Fast Audition & Auto-QC** | Exports ~30s transition preview clips (`noi_XX_YY.wav`), runs Automated Transition QC (beat offset `< 5 ms`, bass clash `≤ -12 dB`, vocal clash `≤ 0.30`, energy dip, true peak `≤ 0.0 dBTP`), and renders `transition_plot.png`. Editing a transition re-renders only that transition in ~3 seconds. |
| **6. PA Mastering & 60fps Live Deck** | Single-pass mastering for **PA Club** (`-10.0 LUFS`) or **Streaming / Video** (`-14.0 LUFS`) with `-1.0 dBTP` ceiling, optional Matchering 2.0 reference blending, `-12.0 LUFS` loudness-matched A/B clips, full deliverables (`16-bit WAV`, `24-bit FLAC`, `.cue`, `tracklist.txt`), and a 60fps Live DJ Deck (`/:slug/play`). |

---

## Web Studio Showcase (Bilingual `EN | VI`)

All screenshots below were captured directly from the live running Web Studio (defaulting to English with an instant **`EN | VI`** language switcher across `/`, `/:slug`, and `/:slug/play`).

<table>
  <tr>
    <td width="50%">
      <strong>Projects Hub (<code>/</code>)</strong><br />
      Manage sets, check mix readiness & export profiles, or launch the stage Live DJ Deck.<br /><br />
      <img src="docs/assets/01-projects-hub.png" alt="Projects Hub" />
    </td>
    <td width="50%">
      <strong>Stage 1 — Import &amp; Forensic Audit</strong><br />
      Generic music-link paste input + local file dropzone, spectral cutoff audit, and Apollo flags.<br /><br />
      <img src="docs/assets/02-import-audit.png" alt="Import and Forensic Audit" />
    </td>
  </tr>
  <tr>
    <td width="50%">
      <strong>Stage 2 — AI &amp; Stems Runner</strong><br />
      Run Apollo Universal + 4-stem separation + Beatgrid/Vocal analysis locally or over External Rented GPU (SSH).<br /><br />
      <img src="docs/assets/03-ai-runner.png" alt="AI and Stems Runner" />
    </td>
    <td width="50%">
      <strong>Stage 3 — Transition Deck &amp; 17 FX + Sampler</strong><br />
      WaveSurfer previewing, 5 base transitions, 17 inline-tunable FX, custom <code>.wav</code> sampler pads, and Auto-QC.<br /><br />
      <img src="docs/assets/04-transition-deck.png" alt="Transition Deck" />
    </td>
  </tr>
  <tr>
    <td width="50%">
      <strong>Stage 4 — PA Mastering &amp; Export</strong><br />
      PA Club vs Streaming / Video profiles, Matchering 2.0 reference blend, and -12 LUFS A/B ear comparison.<br /><br />
      <img src="docs/assets/05-master-export.png" alt="Master and Export" />
    </td>
    <td width="50%">
      <strong>Live DJ Deck (<code>/:slug/play</code>)</strong><br />
      60fps dual jog-wheel performance deck synced to every transition cue, FX overlay, and sampler hit.<br /><br />
      <img src="docs/assets/06-live-deck.png" alt="Live DJ Deck" />
    </td>
  </tr>
</table>

---

## Objective Opus-vs-Lossless Restoration Benchmark (`Apollo Universal`)

To verify how much high-frequency detail `dijay` recovers from bandwidth-limited lossy audio, [`scripts/benchmark_opus_restoration.py`](scripts/benchmark_opus_restoration.py) synthesizes a deterministic `14.0s` `44.1 kHz` stereo club-groove lossless reference (`136 BPM`, seed `20261224`), encodes a degraded `64 kbps` Opus stream (`ffmpeg -c:a libopus -b:a 64k -cutoff 12000`, flagged by `dijay.ingest.audit` as `lossy_stream` with `needs_apollo=true` and `11,937.1 Hz` spectral cutoff), decodes it via `dijay.ingest.decoder` (`float32 44.1 kHz`, `-4 dBTP` headroom), and restores it through `dijay.ai.apollo.restore_with_apollo` (`apollo_model_uni.ckpt`). Both Opus and restored outputs are priming-delay aligned (`0` samples offset) and loudness-matched to the reference (`-14.664 LUFS`) prior to measurement.

![Opus vs Apollo Restored 3-Panel Spectrogram](docs/assets/opus-vs-apollo-spectrogram.png)

### Measured Results ([`docs/audio/benchmark_metrics.json`](docs/audio/benchmark_metrics.json))

| Objective Metric | Degraded Opus (`64k`) | Apollo Restored (`dijay`) | Lossless Reference | Measured Improvement |
| :--- | :---: | :---: | :---: | :---: |
| **HF Log-Spectral Distance (`12–21 kHz`)** ↓ | `90.63 dB` | `13.63 dB` | `0.00 dB` | **`84.96%` reduction** |
| **Full-Band Log-Spectral Distance (`50 Hz–21 kHz`)** ↓ | `59.57 dB` | `10.02 dB` | `0.00 dB` | **`83.18%` reduction** |
| **99.5% Spectral Cutoff Frequency** ↑ | `11,938.5 Hz` (`11.9 kHz`) | `19,168.6 Hz` (`19.2 kHz`) | `21,307.8 Hz` (`21.3 kHz`) | **`77.17%` bandwidth recovery** |
| **HF Energy Ratio (`14–21 kHz`)** ↑ | `0.000` | `0.114` | `1.000` | **`11.4%` HF energy recovery** |
| **Multi-Resolution STFT Loss** ↓ | `5.0726` | `1.0017` | `0.0000` | **`80.25%` reduction** |

### Listen & Reproduce

- **1. Lossless Reference:** [`docs/audio/sample_01_lossless_ref.wav`](docs/audio/sample_01_lossless_ref.wav)
- **2. Degraded 64k Opus (Loudness-Matched):** [`docs/audio/sample_02_opus_64k.wav`](docs/audio/sample_02_opus_64k.wav)
- **3. Apollo-Restored Opus (Loudness-Matched):** [`docs/audio/sample_03_opus_apollo_restored.wav`](docs/audio/sample_03_opus_apollo_restored.wav)

```bash
uv run --no-sync --with "torch>=2.4,<2.6" \
  --index https://download.pytorch.org/whl/cpu \
  --index-strategy unsafe-best-match \
  python scripts/benchmark_opus_restoration.py
```

---

## Documentation & Agent Skills

- **Agent Operations & MCP Guide:** [AGENTS.md](AGENTS.md) | [Tiếng Việt (AGENTS.vi.md)](AGENTS.vi.md)
- **Architecture, DSP Invariants & Roadmap:** [DEVELOPMENT.md](DEVELOPMENT.md) | [Tiếng Việt (DEVELOPMENT.vi.md)](DEVELOPMENT.vi.md)
- **Cloud GPU Worker Runbook:** [worker/README.md](worker/README.md) | [Tiếng Việt (worker/README.vi.md)](worker/README.vi.md)
- **Portable MCP Configuration:** [`dijay-mcp.json`](dijay-mcp.json)
- **AI Agent Skills (`.agents/skills/`):**
  - [`set-curator`](.agents/skills/set-curator/SKILL.md) ([VI](.agents/skills/set-curator/SKILL.vi.md)) — Track triage, forensic warnings, BPM outlier handling, custom `.wav` samples
  - [`vast-gpu-runner`](.agents/skills/vast-gpu-runner/SKILL.md) ([VI](.agents/skills/vast-gpu-runner/SKILL.vi.md)) — Cost-safe GPU batch provisioning & mandatory `destroy` cleanup
  - [`dj-director`](.agents/skills/dj-director/SKILL.md) ([VI](.agents/skills/dj-director/SKILL.vi.md)) + [`fx-cookbook`](.agents/skills/dj-director/references/fx-cookbook.md) ([VI](.agents/skills/dj-director/references/fx-cookbook.vi.md)) — Emotional set choreography & 17-FX + Sampler reference
  - [`transition-doctor`](.agents/skills/transition-doctor/SKILL.md) ([VI](.agents/skills/transition-doctor/SKILL.vi.md)) — Ear-feedback diagnostics & Auto-QC repair
  - [`pa-mastering-engineer`](.agents/skills/pa-mastering-engineer/SKILL.md) ([VI](.agents/skills/pa-mastering-engineer/SKILL.vi.md)) — PA Club / Streaming mastering, Matchering 2.0 & A/B verification

<details>
<summary><strong>Manual CLI Reference (optional — if you prefer running commands yourself)</strong></summary>

```bash
git clone git@github.com:quangnv13/dijay.git && cd dijay
uv sync
cd web && npm install && npm run build && cd ..

# Launch the bilingual Web Studio UI
uv run dijay serve --host 127.0.0.1 --port 8000

# Or run the pipeline via CLI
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
