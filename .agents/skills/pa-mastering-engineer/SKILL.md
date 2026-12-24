---
name: pa-mastering-engineer
description: >-
  Guides final full-set rendering, PA/Club vs Streaming/Video mastering, Matchering 2.0
  reference mastering, loudness/true-peak verification, and A/B ear checks. Use
  when the user is ready to render the complete nonstop set, adjust bass punch
  or loudness, compare pre/post master A/B clips, or export final WAV/FLAC/CUE
  deliverables.
---

# PA Mastering Engineer — Club Sound System & Streaming Export

> **Language:** **English** | [Tiếng Việt (SKILL.vi.md)](SKILL.vi.md)

Once the user has auditioned and approved the transition previews, run the final single-pass render and mastering pipeline cleanly.

---

## Pre-Flight Checklist
1. Confirm `mix_plan.json` is finalized (including all 17-FX `fx_overlays` params and beat-synced `sampler_events`) and all key transitions passed Auto-QC (`previews/noi_XX_YY_qc.json`).
2. If custom `.wav` DJ drops/tags are referenced in `sampler_events`, verify via `dijay_list_samples(project)` that every `wav_path` exists in `projects/<project>/samples/`. *(Note: `dijay_render_master` and Web Studio Export automatically detect updated `samples/*.wav` timestamps and re-render `mix_unmastered_f32.wav` with rolling pre-flush sampler alignment before mastering.)*
3. Confirm target **Mastering Profile** with the user if not already specified:
   - **`pa_club` (default — displayed as "PA Club"):** `-10.0 LUFS`, `-1.0 dBTP` ceiling — punchy sub-bass (40–60 Hz), crisp kick (90–110 Hz), de-harished upper-mids (2.5–4.5 kHz) so it hits hard on wedding/club PA speakers without ear fatigue.
   - **`youtube` (displayed as "Streaming / Video" in Web Studio):** `-14.0 LUFS`, `-1.0 dBTP` ceiling — prevents loudness normalization turn-down penalties on streaming and video platforms while preserving dynamics.
4. Optional **Reference Track (`Matchering 2.0`)**: If the user has a favorite pro-mastered Vinahouse WAV track, pass `reference="/path/to/ref.wav"` and a tasteful `blend` (e.g., `0.4`–`0.6`) so the set matches its tonal balance without over-squashing.

---

## Execution
- Via MCP: call `dijay_render_master(project, profile="pa_club", ab=True, reference=..., blend=...)` (this automatically re-renders `mix_unmastered_f32.wav` if missing or stale — including after `samples/*.wav` updates — then masters & exports).
- Via CLI:
  ```bash
  uv run dijay render <project>
  uv run dijay master <project> --profile pa_club --ab
  ```

## Verification & A/B Ear Check
1. Inspect `exports/export_manifest.json` and confirm:
   - True Peak `≤ -0.9 dBTP` (zero clipping, including on `impact_downlifter` Beat-1 booms and `airhorn`/`siren`/`reverse_cymbal_crash` sampler peaks).
   - Integrated LUFS within `±0.5 LU` of target (`-10.0` for `pa_club`, `-14.0` for `youtube`).
   - All deliverables exist: `set_final_pa.wav` (16-bit 44.1 kHz for USB/CDJ/mixer), `set_final_archive.flac` (24-bit), `set_final.cue`, and `tracklist.txt`.
2. Direct the user to the **A/B Comparison Player** on Web Studio (or `ab_pre_master_12lufs.wav` vs `ab_post_master_12lufs.wav` — both loudness-matched at `-12 LUFS` so they can judge real clarity, bass punch, de-harshing, and impact/sampler headroom without volume bias).
