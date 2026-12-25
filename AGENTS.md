# AGENTS.md — `dijay` (Agent-First Auto-DJ Mix Studio)

> **Language:** **English** | [Tiếng Việt (AGENTS.vi.md)](AGENTS.vi.md)

> **`dijay`** is an **Agent-First Auto-DJ** application built for **continuous club & nonstop DJ sets (Vinahouse, Vietmix, Club Remix)**. Users simply direct the set in natural language and **audition by ear** — the AI Agent handles the full workflow from zero-reencode audio ingest, AI restoration & stem separation, musical sequencing & DJ FX choreography, and Auto-QC verification, all the way to PA-club or streaming-ready mastering.

> [!IMPORTANT]
> **Automatic Language Routing (EN / VI):**
> - **Vietnamese prompts:** Prefer reading the Vietnamese guides (`SKILL.vi.md`, `references/*.vi.md`, `DEVELOPMENT.vi.md`) when available so Vietnamese club/Vinahouse phrasing is preserved, and reply in Vietnamese (keeping code/CLI/FX identifiers intact).
> - **English or other languages:** Read the default English guides (`SKILL.md`, `references/*.md`, `DEVELOPMENT.md`) and reply in the user's language.
> - **Explicit preference:** If the user asks to switch language, honor it immediately.
> - **Doc parity:** Whenever updating documentation or skills, keep `.md` and `.vi.md` counterparts synchronized.

---

## 1. Core Capabilities

- **Zero-Reencode Ingest & Forensic Audit:** Fetches the best native audio stream without lossy re-encoding (`-drc` streams excluded) or accepts local files (`WAV`, `FLAC`, `AIFF`, `MP3`); inspects spectral cutoff to catch Fake 320 / Fake WAV uploads, measures LUFS / True Peak / hard clipping, and decodes directly to `float32 44.1 kHz` with `-4 dBTP` headroom.
- **Bilingual Web Studio & Generic Ingest UI:** The React/Vite Web Studio defaults to English with an interactive **`EN | VI` language switcher** persisted in `localStorage` across all views (`/`, `/:slug`, `/:slug/play`). The Import & Audit screen provides a generic music-link paste input (no URL placeholders, generic `"Source not supported"` error handling) alongside local file drag-and-drop and file-picker upload.
- **AI Restoration & 4-Stem Separation (External GPU SSH / Vast.ai / Local Fallback):** Restores lossy streams with **Apollo Universal**, separates 4 clean stems (`BS-RoFormer` + `htdemucs_ft`), extracts beatgrid/structure (`allin1`), Camelot key (`Essentia`), and beat-aligned word-level lyrics (`faster-whisper`).
- **AI DJ Director & Composable FX (17 Overlays) + Crossfader / Track B Entry Controls:** Sequences tracks by Camelot Wheel + energy arc (`peak_party`), combining **5 Base Transitions** (`bass_swap`, `drop_cut`, `virtual_extended_mix`, `vocal_bridge_mashup`, `drop_to_breakdown`) with **17 Signature DJ FX Overlays** (max 2 FX per transition, inline parameter tuning), per-transition **Track B Entry Mode** (`track_b_entry_mode`: `transition_start`, `cue_in_at_swap`, `start_zero_at_swap` to preserve `0.00s` or `cue_in_bar` intros cleanly at `swap_sample`), and **Crossfader Curve & Speed** (`crossfader_curve`: `auto`, `smooth_cosine`, `equal_power`, `linear`, `fast_slam`, `sharp_cut`; `crossfader_speed`: `auto`, `slow`, `medium`, `fast`, `slam`, `instant`; optional `crossfader_beats` in `(0, 64]`):
  - *Core (9):* `filter_sweep`, `vocal_echo_out`, `spiral_out`, `loop_roll`, `trans_gate`, `riser_build`, `reverb_wash`, `vinyl_brake`, `backspin`.
  - *Long Build-up & Release (R1):* `pitch_riser` (8–16 bar Mobius Saw / vocal uplifter), `pitched_snare_roll` (`1/4 → 1/8 → 1/16` rising pitch), `impact_downlifter` (boom + exhaust landing on Beat 1 of the Drop).
  - *Long Dub Echo & Freeze (R2):* `long_dub_echo` (2–4 bars / 8–16 beats with `0.75–0.85` feedback and progressive filtering), `echo_freeze` (freezes the final syllable/note into a ringing tail before cutting cleanly into the Drop).
  - *Modulation, Texture & Turntable (R4):* `flanger_phaser` (`flanger`/`jet`/`phaser`), `bitcrush` (retro/EDM bit-crushing), `scratch_tone_play` (`baby_scratch`/`transform`/`tone_play`/`combo`).
- **Beat-Synced DJ One-Shot Sampler (R3):** Beatgrid-locked one-shot pads/events supporting both **built-in DSP synthesis** (`airhorn`, `reggae_horn`, `siren`, `dub_siren`, `police_siren`, `laser_zap`, `reverse_cymbal_crash`, `vocal_drop`, `hype_mc`) and **custom `.wav` samples** (`custom_wav` or overriding `wav_path` from `projects/<project>/samples/`), with `pitch_semitones`, `gain_db`, `snap_subdivision`, and placement by `transition_index` (`anchor` + `beat_offset`) or track position (`track_id`, `bar`, `beat`).
- **Fast Audition, Auto-QC & Live DJ Deck:** Exports ~30s transition preview clips (`previews/noi_XX_YY.wav`), runs **mode-aware Auto-QC** (beat offset, bass clash, vocal clash, pre-swap/full-window energy dip + post-swap anti-dead-air guard, true peak) + generates `transition_plot.png`. The Web Studio supports all 17 FX + inline parameters, Track B entry mode & crossfader curve/speed selectors, `swap_sec` waveform markers, custom `.wav` sampler upload/audition/assignment, and a **60fps Live DJ Deck** synchronized with pre-swap Track B `CUE READY` hold and crossfader curve/speed choreography.
- **PA-Ready Mastering & Export:** Single-pass mastering chain (`pa_club`: `-10.0 LUFS` displayed as **PA Club**, or `youtube`: `-14.0 LUFS` displayed as **Streaming / Video**, `-1.0 dBTP` ceiling), optional Matchering 2.0 reference blending, loudness-matched `-12 LUFS` A/B comparison clips, and full export package (`16-bit WAV` + `24-bit FLAC` + `.cue` + `tracklist.txt`).

---

## 2. Launching the `dijay` Web Studio (Background `uv` Daemon)

When the user asks to launch the UI (e.g., *"open dijay"*, *"start web studio"*, *"mở dijay"*, *"chạy giao diện"*), run from the repository root (`<repo_dir>`):

1. **Check whether port `8311` is already listening** (avoid duplicate servers):
   ```bash
   ss -ltn '( sport = :8311 )' | grep -q ':8311' && echo "RUNNING" || echo "STOPPED"
   ```
   - If `RUNNING`: **do not restart** unless requested — inform the user immediately that Web Studio is ready at `http://127.0.0.1:8311/`.
2. **Ensure the frontend production bundle exists** (`web/dist/index.html`):
   - If `./web/dist/index.html` is missing, run `cd web && npm install && npm run build` first.
3. **Start the background daemon with `uv` (`IsDaemon=true`):**
   ```bash
   uv run --directory . dijay serve --host 127.0.0.1 --port 8311
   ```
   - Default port is `8311`. If another process is already listening on the target port, `dijay serve` automatically terminates it (`SIGTERM`, then `SIGKILL`) before binding.
   - By default, `dijay serve` opens the system browser to `http://127.0.0.1:8311/`.
   - Pass `--no-open-browser` (or `DIJAY_OPEN_BROWSER=0`) if the user wants the server running headless without opening a browser tab.
4. Once started, always share the clickable URL `http://127.0.0.1:8311/` with the user.

---

## 3. Skills Map (`.agents/skills/`) — Read Before Acting

Select the matching skill and read its guide before executing — following **Automatic Language Routing** (`SKILL.vi.md` for Vietnamese prompts, `SKILL.md` for English/other prompts):

| User Intent / Situation | Skill | Path |
| :--- | :--- | :--- |
| Create a new project, add music links or local files, review forensic audit warnings (clipping, fake 320, Apollo), handle BPM outliers, shape setlist vibe | **`set-curator`** | `.agents/skills/set-curator/SKILL.md` ([VI](.agents/skills/set-curator/SKILL.vi.md)) |
| Run Stage 2 AI on cloud GPU (Apollo, Stems, `allin1`, lyrics), auto-provision/sync a Vast.ai instance via `$VAST_KEY`, or `destroy` after batch | **`vast-gpu-runner`** | `.agents/skills/vast-gpu-runner/SKILL.md` ([VI](.agents/skills/vast-gpu-runner/SKILL.vi.md)) |
| Direct a new `mix_plan.json`, redesign an overly safe auto-plan, combine Base Transitions + FX Overlays + Sampler events, tune cue points | **`dj-director`** | `.agents/skills/dj-director/SKILL.md` ([VI](.agents/skills/dj-director/SKILL.vi.md)) |
| Diagnose and repair a specific transition from ear feedback (*"vocal clash"*, *"energy dip"*, *"cut too early"*, *"clashing key"*, *"not hype enough"*) or Auto-QC failures | **`transition-doctor`** | `.agents/skills/transition-doctor/SKILL.md` ([VI](.agents/skills/transition-doctor/SKILL.vi.md)) |
| Render full set, choose `PA Club` vs `Streaming / Video` mastering profile, tune bass/loudness, Matchering 2.0, A/B ear check, export WAV/FLAC/CUE | **`pa-mastering-engineer`** | `.agents/skills/pa-mastering-engineer/SKILL.md` ([VI](.agents/skills/pa-mastering-engineer/SKILL.vi.md)) |

---

## 4. MCP Server (`dijay-mcp`) & CLI (`uv run dijay`)

### 4.1. MCP Tools (`dijay-mcp` — configured in `dijay-mcp.json`)
`dijay-mcp.json` uses portable relative paths (`--directory .` and `DIJAY_PROJECTS_DIR=./projects`). When registering `dijay-mcp` in an external MCP client that resolves paths outside the workspace root, point `--directory` and `DIJAY_PROJECTS_DIR` to `<repo_dir>` and `<repo_dir>/projects`.

Prefer MCP tools when directing and refining a mix:

| MCP Tool | Purpose |
| :--- | :--- |
| `dijay_list_tracks(project)` | List tracks: BPM, Camelot key, energy, source tier, and forensic warnings. |
| `dijay_get_track_dossier(project, track_id)` | Read bar-by-bar dossier: intro/drop/outro segments, vocal map, lyrics per bar, clean cue points. |
| `dijay_check_pair(project, track_a, track_b)` | Check Camelot compatibility, BPM stretch %, vocal clash risk, and suggested Base/FX combos plus pair-aware `track_b_entry_mode`, `crossfader_curve`, `crossfader_speed`, and `crossfader_beats`. |
| `dijay_suggest_order(project, mode="peak_party")` | Generate an optional mathematical draft track order optimizing BPM + Camelot + Energy Arc (strict low-to-high BPM order is **not** required — BPM can rise and drop dynamically per user request). |
| `dijay_list_fx_catalog()` | List all 5 Base Transitions, 17 FX Overlays (parameter names, defaults, valid ranges), Sampler Presets, `track_b_entry_modes`, `crossfader_curves`, `crossfader_speeds`, and `crossfader_beats` schema. |
| `dijay_list_samples(project)` | List custom `.wav` sampler files in `projects/<project>/samples/`. |
| `dijay_set_mix_plan(project, plan)` | Validate and persist `mix_plan.json` (enforces BPM ≤ ±6%, downbeats, `crossfader_beats` bounds `(0, 64]`, mode-aware middle-track overlap, no dual bass, valid `.wav` sampler paths). |
| `dijay_update_transition(project, index, ...)` | Update a single transition (base transition, `track_b_entry_mode`, `crossfader_curve`, `crossfader_speed`, `crossfader_beats`, `clear_crossfader_beats`, `fx_overlays` with `params`, cue shifts, `sampler_events`). |
| `dijay_set_sampler_events(project, sampler_events, transition_index=None)` | Set beat-synced one-shot sampler events for one transition (`transition_index`) or the entire set (`None`). |
| `dijay_render_preview(project, index)` | Render a ~30s transition preview clip (`previews/noi_XX_YY.wav`). |
| `dijay_qc_transition(project, index)` | Run Auto-QC (beat offset, bass clash, vocal clash, energy dip, true peak) + generate `transition_plot.png`. |
| `dijay_render_master(project, profile="pa_club")` | Render full `float32` set + run PA/Streaming Mastering + export WAV/FLAC/`.cue`/`tracklist.txt`. |

### 4.2. CLI Commands (`uv run --directory . dijay ...`)
Use for project initialization, ingest, GPU batching, serving, or when an interactive MCP client is not attached:
- `dijay init <project>` / `dijay add <project> <urls_or_files...>` / `dijay audit <project>`
- `dijay upscale <project>` / `dijay enhance <project>` / `dijay analyze <project>`
- `dijay plan <project>` / `dijay preview <project>` / `dijay render <project>` / `dijay master <project>`
- `dijay serve [--host 127.0.0.1] [--port 8311] [--open-browser/--no-open-browser]`

---

## 5. Operator Guardrails

1. **Clean `uv` Environment:** Always run Python/CLI commands via `uv run` (Python 3.11); never install packages into the system Python.
2. **Single Source of Truth (`mix_plan.json`):** Every change to track order, cue points, DJ FX (`fx_overlays`), or one-shot sampler hits (`sampler_events`) must be persisted to `projects/<project>/mix_plan.json` before re-rendering. Custom `.wav` sampler files live in `projects/<project>/samples/`.
3. **Audition Before Mastering:** Always run Auto-QC + export 30s preview clips (`previews/noi_XX_YY.wav`) for the user to audition by ear before rendering and mastering the full set.
4. **Vast.ai Cost Safety:** Authenticate only with the `$VAST_KEY` environment variable (never hardcode keys); once all caches are pulled back to `projects/`, immediately **`destroy` the GPU instance**.

---

## 6. Code Modification & Feature Development

> [!NOTE]
> When the user asks to **modify source code, fix bugs, refactor, add DSP/FX features, update the FastAPI/Web Studio UI, or run automated tests** (rather than operating a DJ mix), read **[DEVELOPMENT.md](DEVELOPMENT.md)** ([Tiếng Việt](DEVELOPMENT.vi.md)) first to adhere to the 6-Stage architecture, **Audio Precision Invariants** (`float32` 44.1 kHz, zero-click, SHA-256 caching), and test suite (`uv run pytest`).
