---
name: transition-doctor
description: >-
  Diagnoses and fixes individual DJ transition issues based on user listening
  feedback ("đè lời", "hụt lực", "cắt sớm", "ngang tai", "chưa gắt") or
  Automated Transition QC failures. Use whenever the user critiques a specific
  transition preview or asks to polish/repair a transition in mix_plan.json.
---

# Transition Doctor — Ear-Feedback Diagnostics & Auto-QC Repair

> **Language:** **English** | [Tiếng Việt (SKILL.vi.md)](SKILL.vi.md)

When the user listens to `noi_XX_YY.wav` (or auditions in Web Studio) and says something doesn't feel right, translate their **ear-level feedback** into **precise musical & DSP fixes**, verify with Auto-QC + visual plot inspection, and re-render the preview in seconds.

---

## Diagnostic Loop

1. **Inspect Current State & QC:**
   - Call `dijay_qc_transition(project, index)` (or inspect `previews/noi_XX_YY_qc.json`).
   - Read the generated `transition_plot.png` using `read_file` to visually inspect Bass A vs Bass B, Vocal A vs Vocal B, and Total Energy across the transition window.
   - Read `dijay_get_track_dossier` for Track A and Track B to see nearby clean cue candidates and vocal phrases, and check `dijay_list_samples(project)` if custom `.wav` sampler events are involved.
2. **Map User Complaint → Surgical Fix:**

| User Says (By Ear) | Likely Cause | Concrete Fix via `dijay_update_transition` / `dijay_set_sampler_events` |
| :--- | :--- | :--- |
| **"Vocals clash / messy overlap"** | Vocal A and Vocal B overlap | Shift `cue_out_shift_bars` (`-4` or `+4`) or `cue_in_shift_bars` (`+4`/`+8`) into an instrumental phrase; or switch to `virtual_extended_mix` + `vocal_echo_out` / `long_dub_echo` (`mode: "vocals"`). |
| **"Muddy / boomy bass"** | `bass_clash_db` too high or slow bass overlap | Ensure `base_transition` is `bass_swap` or `drop_cut`; add `filter_sweep` (`direction: "hpf_up"`) or `long_dub_echo` (6th-order HPF ≥ 260 Hz). Note: `flanger_phaser`, `bitcrush`, and `impact_downlifter` preserve Track A bass-swap isolation. |
| **"Energy dip / loses momentum"** | `energy_dip_db` too deep (entering on empty intro or leaving after drums stop) | Shift `cue_out_bar` earlier to a drum-active bar, or shift `cue_in_bar` forward (`+8` or `+16`) to land on Track B's kick/drop; add `riser_build`, `pitch_riser`, `pitched_snare_roll`, or `impact_downlifter`. |
| **"Build feels too short / drop lacks punch"** | Short or flat build before Drop | Extend `transition_bars` to `16` or `32`; pair `drop_cut` with `pitch_riser` (`bars: 8` or `16`, `mode: "hybrid"`) or `pitched_snare_roll`, plus `impact_downlifter` (Beat 1) and/or `reverse_cymbal_crash` sampler (`anchor: "swap"`, `beat_offset: 0.0`). |
| **"Cuts off too dry / empty after swap"** | Track A cuts off dry before B's groove settles | Add `long_dub_echo` (`tail_beats: 12.0`, `feedback: 0.78–0.82`, `delay_beats: 0.75`) so Track A echoes rhythmically across Track B's intro. |
| **"Freeze the last syllable then slam the Drop"** | Needs suspended vocal/synth ring before Beat 1 slam | Use `drop_cut` + `echo_freeze` (`target: "vocals"` or `"both"`, `freeze_beats: 4.0–8.0`, `feedback: 0.90`). *(QC allows `energy_dip_db <= 12.0 dB` for `echo_freeze`.)* |
| **"Sounds jarring / key clash"** | Long overlap on `camelot_distance >= 3` | Shorten `transition_bars` to `4` or `8`; switch from `bass_swap` to `drop_cut` with `loop_roll`, `echo_freeze`, `scratch_tone_play`, `backspin`, or `vinyl_brake`. |
| **"Cut too early / missed the chorus"** | `cue_out_bar` lands before Track A's hook finishes | Increase `cue_out_shift_bars` by `+4` or `+8` (aligned to next phrase boundary in dossier). |
| **"Enters too slowly / long empty intro"** | `cue_in_bar` starts at bar 1 of a long empty intro | Increase `cue_in_shift_bars` by `+8` or `+16` to jump straight into groove/drop. |
| **"Too safe — make it hit harder / more hype"** | Safe `bass_swap` + mild filter | Upgrade to `drop_cut` + `loop_roll` + `pitched_snare_roll`, `bass_swap` + `trans_gate`, `flanger_phaser` (`mode: "jet"`), `bitcrush` (`sweep: true`), or `scratch_tone_play` (`mode: "transform"` / `"combo"`). |
| **"Too abrupt — make it smoother / dreamy"** | Abrupt cut or harsh shock FX (`sharp_cut`/`instant` or `fast_slam`/`slam` on a harmonic pair) | Switch to `bass_swap` (16 bars) or `drop_to_breakdown` + `reverb_wash` / `long_dub_echo` / `spiral_out` / `vocal_echo_out`, and soften fader to `crossfader_curve: "smooth_cosine"` or `"equal_power"` with `crossfader_speed: "medium"` or `"slow"` (or reset both to `"auto"`). |
| **"Track B opening/intro got swallowed or cut mid-phrase"** | `track_b_entry_mode` is `"transition_start"` (muted during `[0, swap_sample)`), or `cue_in_bar=1` skips `0.00s..downbeats[0]` | Set `track_b_entry_mode: "start_zero_at_swap"` (preserves `0.00s..downbeats[0]` pickup at `swap_sample`) or `"cue_in_at_swap"` (starts cleanly from `cue_in_bar` at `swap_sample`). Pair with `drop_to_breakdown` (`smooth_cosine` / `medium`) or `drop_cut` (`fast_slam` / `slam`). |
| **"Crossfade drags / loses energy / bleeds after Beat 1"** | `crossfader_speed` is `"slow"` or `crossfader_curve: "linear"` on `drop_cut` or key-clash pair | Switch `drop_cut` to `crossfader_curve: "sharp_cut"` + `crossfader_speed: "instant"` (or `fast_slam` + `slam`), or tighten `bass_swap` with `crossfader_curve: "fast_slam"`, `crossfader_speed: "fast"`, `crossfader_beats: 2.0`. |
| **"QC fails: `Energy dip` / `post-swap dead air` in `at_swap` mode"** | Excessive pre-swap ducking on Track A (`slow`+`linear`, deep brake) or silent/EOF Track B after `swap_sample` | Avoid `slow`+`linear` on `drop_cut`, shorten `vinyl_brake`/`backspin`, verify `cue_in_bar` is not near EOF, and use `"start_zero_at_swap"` (not `"cue_in_at_swap"`) when bar 1 is an unquantized `0.00s` acoustic/vocal intro. |
| **"Sampler too loud / off-beat / burying vocals"** | One-shot `gain_db`, `beat_offset`, or `pitch_semitones` off | Adjust `sampler_events` via `dijay_update_transition(..., sampler_events=...)` or `dijay_set_sampler_events`: lower `gain_db` (`-8.0` to `-12.0`), snap `beat_offset` to `snap_subdivision: 0.25` away from dense vocals, or tune `pitch_semitones`. |

3. **Apply, Re-Render & Verify:**
   - Call `dijay_update_transition(project, index, ...)` (or `dijay_set_mix_plan(project, plan)` / `dijay_set_sampler_events(project, ...)`).
   - Call `dijay_render_preview(project, index, run_qc=True)`.
   - Verify QC passes (`passed == true`, `true_peak_dbtp <= 0.0`, `beat_offset_ms < 5.0`, `bass_clash_db <= -12.0`, `vocal_clash_score <= 0.30`). Energy-dip thresholds are **mode-aware**: `transition_start` uses `<= 6.0 dB` (or `<= 12.0 dB` for `drop_to_breakdown` / `vinyl_brake` / `backspin` / `echo_freeze` / `scratch_tone_play`); `cue_in_at_swap` enforces pre-swap dip `<= dip_limit`, post-swap anti-dead-air (`<= 3.0 dB` attenuation), strict `beat_offset_ms < 5.0`, and full-window telemetry cap `<= 18.0 dB`; `start_zero_at_swap` checks Track A beatgrid while exempting unquantized `0.00s` Track B, enforces pre-swap dip + post-swap anti-dead-air, and caps full-window telemetry at `<= 24.0 dB`. If still off, iterate once more before replying.
4. **Report Back Briefly:**
   - Tell the user in 2–3 sentences what changed (e.g., *"Shifted Cue In +8 bars to enter straight on the drums and switched to Drop Cut + 8-bar Loop Roll"*) and invite them to hit Play in Web Studio to compare.
