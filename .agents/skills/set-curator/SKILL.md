---
name: set-curator
description: >-
  Curates tracklists, handles audio ingest/forensic audit warnings (clipping,
  fake 320, Apollo restoration), evaluates R3 BPM outliers, and shapes the
  overall setlist vibe for Vinahouse/Vietmix nonstop sets. Use when starting a
  new project, adding tracks, deciding what to do with outlier BPM tracks, or
  reordering a set for a specific event or mood.
---

# Set Curator — Track Selection, Forensic Audit & Emotional Arc

> **Language:** **English** | [Tiếng Việt (SKILL.vi.md)](SKILL.vi.md)

Before choreographing transitions, a great DJ makes sure the **crates (tracks)** are clean, cohesive in tempo/vibe, and ordered with intention.

---

## 1. Audio Quality & Forensic Triage
When ingesting tracks (`uv run dijay add <project> <urls_or_files>`) or inspecting `dijay_list_tracks`:
- **Never re-encode lossy audio** (preserve original native streams or lossless local files without intermediate MP3 conversion).
- Flag and explain warnings clearly to the user in plain language:
  - `lossy_stream` / `FAKE_WAV` / `FAKE_320`: Recommend running Stage 2 **Apollo Universal AI** restoration (via cloud GPU if batch ≥ 3 tracks).
  - `CLIP` (`true_peak > +2 dBTP` or hard clipping): Confirm `float32` headroom `-4 dBTP` decode was applied; suggest `--soft-declip` if distortion is audible.
  - `detected_external_download_links` (metadata descriptions containing Drive/MediaFire/Hypeddit links): Point these out so the user can optionally grab the lossless WAV themselves.
- Note that invalid/unsupported remote links return a generic `"Source not supported"` error.

## 2. Handling BPM Outliers (R3 Filter)
In a nonstop **Peak-Time Party** set (Vietmix 128–132 → Vinahouse 134–142 BPM):
- Stretching a track beyond `±6%` ruins transients and pitch (especially on lossy streams, where `≤ ±3%` is the sweet spot).
- **Never silently drop a user's favorite track without telling them.** When `r3_filter_report.json` flags an outlier (e.g., a 118 BPM Deephouse track in a 140 BPM Vinahouse set), present 3 clear options:
  1. **Exclude** it for a separate chill/warm-up set (recommended for pure nonstop energy).
  2. **Place as Intro or Outro** with a creative hard reset (`vinyl_brake` or `reverb_wash` fade) instead of beat-matching.
  3. **Find a Vinahouse/Vietmix remix** of the same song at 134–140 BPM.

## 3. Shaping the Setlist Order by Event / Mood
Ask or infer the user's goal, then shape `track_order` accordingly:
- **No Strict Low-to-High BPM Rule (Dynamic BPM Drops Allowed):** Ordering tracks monotonically from lowest to highest BPM is **not mandatory**. You can raise or drop BPM up and down in waves (e.g., open hot → dip into a melodic breather → surge back up, or follow any custom pacing the user requests), as long as adjacent beat-matched pairs stay within the `±6%` BPM stretch guardrail (or use an intentional tempo-reset transition such as `drop_to_breakdown`, `vinyl_brake`, `echo_freeze`, or `reverb_wash` when changing tempo further).
- **Club / Wedding Peak Energy (`peak_party`):** Default template starts accessible & catchy (Vietmix 130–136 BPM) → ramps into Vinahouse 138–142 BPM → puts the biggest recognizable anthem near 75–85% of the set → closes with a memorable euphoric hook, with optional mid-set BPM/energy dips whenever the user wants breathing room or wave contrast.
- **Late-Night / Intimate Room (`harmonic_smooth`):** Prioritize `camelot_distance` 0–1 chains and hypnotic 16-bar blends over shock cuts.
- **Short Demo / Pilot (3–8 tracks):** Prioritize strong harmonic neighbors where possible so at least half the transitions can showcase smooth 16-bar blends while 1–2 intentional tension points showcase `drop_cut` / `drop_to_breakdown`.

## 4. Curating Custom DJ One-Shot Samples (`projects/<project>/samples/`)
If the user wants personal DJ name tags, Hype MC drops, or custom horn/vocal one-shots in their nonstop set:
- Place or upload `.wav` files (`≤ 50 MB`, mono or stereo, any standard sample rate) into `projects/<project>/samples/` (or upload via Web Studio `/api/projects/{project}/samples`).
- Inspect available files with `dijay_list_samples(project)` — `dijay` automatically resamples and headroom-normalizes them to `44100 Hz` stereo `float32` (`-3 dBFS` pre-gain) at render time.
- Note which files map to `vocal_drop`, `hype_mc`, or `custom_wav` so `dj-director` can place them cleanly on downbeats/swaps via `sampler_events`. (Built-in DSP synthesis is always ready for `airhorn`, `reggae_horn`, `siren`, `dub_siren`, `police_siren`, `laser_zap`, `reverse_cymbal_crash`, `vocal_drop`, and `hype_mc` even without custom `.wav` files.)
