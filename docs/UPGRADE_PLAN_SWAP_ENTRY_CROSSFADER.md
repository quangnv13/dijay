# Upgrade Plan: Track B Entry at `swap_sample` & Flexible Crossfader Curve/Speed

> **Document Scope (F1):** Technical design, mathematical specification, system-wide impact matrix, and backward-compatibility guarantees for upgrading `dijay` with per-transition Track B entry modes (`transition_start`, `cue_in_at_swap`, `start_zero_at_swap`) and flexible crossfader curve/speed controls (`smooth_cosine`, `equal_power`, `linear`, `fast_slam`, `sharp_cut` × `slow`, `medium`, `fast`, `slam`, `instant`, plus `crossfader_beats`).

---

## 1. Motivation & Root-Cause Analysis

### 1.1. Why Track B's Opening Was Swallowed (`R2`)
In legacy `dijay` (`track_b_entry_mode = "transition_start"`), every transition slices Track B starting at `cue_in_sample` (from `cue_in_bar`) for the full `overlap_out_n` transition window (`[0, overlap_out_n)`). During the first half `[0, swap_sample)`:
- `BASS_SWAP`, `VIRTUAL_EXTENDED_MIX`, and `VOCAL_BRIDGE_MASHUP` attenuate or mute Track B's `bass`, `vocals`, and low frequencies (`180 Hz` HPF).
- `DROP_CUT` and `DROP_TO_BREAKDOWN` mute Track B completely (`0.0`) across `[0, swap_sample)`.

Because Track B's slice still advances from sample `cue_in_sample` during the silent/muted `[0, swap_sample)` half, the first half of Track B's opening (`[cue_in_sample, cue_in_sample + swap_sample * rate_b)`) is **consumed while muted** and never heard by the listener. Furthermore, slicing from `cue_in_bar` (`downbeats[0]`) skips any pre-downbeat vocal/piano pickup stored between `0.00s` and `downbeats[0]`.

#### Real-World Case Study: `projects/pilot_8tracks/` Transition 7 → 8 (*LAVIEM Remix → Thu Cuối Remix*)
Inspection of `projects/pilot_8tracks/` artifacts confirms the exact failure mechanism:
- **`mix_plan.json` (transition index 6, pair 7 → 8):** `base_transition = "drop_to_breakdown"`, `fx_overlays = ["reverb_wash", "long_dub_echo"]`, `cue_out_bar = 80`, `cue_in_bar = 1`, `transition_bars = 8`, `target_bpm = 143.0`.
- **Incoming track *Thu Cuối Remix* (`structure.json` / `dossier.json`):**
  - `beats[0] = 6.02s`, `downbeats[0]` (`bar 1`) `= 6.85s`.
  - Segment 1 (`bars 1..4`, label `break`, `kick_bass_energy = -31.22 dB`, `vocal_density = 1.0`) spans `0.37s..13.60s`.
  - Segment 2 (`bar 5+`, label `verse`, `kick_bass_energy = -15.55 dB`) begins at `13.60s`.
- **`exports/mix_timeline.json`:** `entry_sec = 1474.5256`, `solo_start_sec = 1481.2388` (delta `= 6.7132s` = 4 bars at `143.0 BPM`).
- **Result under legacy engine:**
  1. Slicing from `cue_in_bar = 1` started at `6.85s`, discarding `0.00s..6.85s`.
  2. `drop_to_breakdown` muted Track B during `[0, swap_sample)` (`4` bars = `6.7132s`), swallowing `6.85s..13.56s`.
  3. Listener heard Track B enter abruptly at `~13.56s` — missing the entire opening signature intro (`0.00s..13.56s`).

By introducing `track_b_entry_mode`:
- **`cue_in_at_swap`**: Track B stays silent during `[0, swap_sample)` and begins playing cleanly from `cue_in_bar` (`cue_in_sample`) right at `swap_sample`.
- **`start_zero_at_swap`**: Track B stays silent during `[0, swap_sample)` and begins playing from `0.00s` (sample `0`) right at `swap_sample`, preserving pre-downbeat intros (such as *Thu Cuối* `0.00s..13.60s`).

### 1.2. Why Crossfader Curve & Speed Controls Are Needed (`R3`)
Legacy base transitions hardcode a single fade shape and duration per preset (e.g., `10 ms` cosine cut in `DROP_CUT`, full-post-swap equal-power fade in `BASS_SWAP`). Real club DJs vary **both** crossfader **curve** (smooth cosine, equal power, linear, asymmetric fast slam, sharp cut) and **speed/width** (`slow` full-overlap blend, `medium` ~8-beat blend, `fast` ~2-beat cut, `slam` ~0.5-beat slam, `instant` ~15 ms flick, or exact `crossfader_beats`), synchronized across audio rendering, Live DJ Deck platter/fader choreography, and AI DJ Director (`dj-director`) pair recommendations.

---

## 2. Schema Additions (`src/dijay/models.py` & `mix_plan.json`)

### 2.1. New Enums
```python
class TrackBEntryMode(str, Enum):
    AT_TRANSITION_START = "transition_start"  # Default: legacy behavior
    CUE_IN_AT_SWAP = "cue_in_at_swap"         # Silent [0, swap); Track B from cue_in_bar at swap
    START_ZERO_AT_SWAP = "start_zero_at_swap" # Silent [0, swap); Track B from 0.00s at swap


class CrossfaderCurve(str, Enum):
    AUTO = "auto"                   # Default: legacy per-BaseTransitionType curve
    SMOOTH_COSINE = "smooth_cosine" # 0.5 * (1 +- cos(pi * t))
    EQUAL_POWER = "equal_power"     # cos(0.5*pi*t), sin(0.5*pi*t)
    LINEAR = "linear"               # 1 - t, t
    FAST_SLAM = "fast_slam"         # Steep asymmetric hold -> slam (equal-power warped t^3)
    SHARP_CUT = "sharp_cut"         # Near-step cut with anti-click equal-power micro-edge


class CrossfaderSpeed(str, Enum):
    AUTO = "auto"       # Default: legacy per-BaseTransitionType timing
    SLOW = "slow"       # Full transition window [0, overlap_n)
    MEDIUM = "medium"   # Balanced club blend (~8 beats / 2 bars, centered on swap_sample)
    FAST = "fast"       # Snappy ~2 beats centered on swap_sample
    SLAM = "slam"       # Fast slam ~0.5 beat ending at swap_sample
    INSTANT = "instant" # Instant flick (~15 ms / 1.5*fade_n) ending at swap_sample
```

### 2.2. Model Field Additions
- **`TransitionSpec`** (defaults preserve 100% legacy behavior):
  - `track_b_entry_mode: TrackBEntryMode = TrackBEntryMode.AT_TRANSITION_START`
  - `crossfader_curve: CrossfaderCurve = CrossfaderCurve.AUTO`
  - `crossfader_speed: CrossfaderSpeed = CrossfaderSpeed.AUTO`
  - `crossfader_beats: float | None = Field(default=None, gt=0.0, le=64.0)`
- **`TransitionSuggestion`** (optional recommendation metadata):
  - `track_b_entry_mode: TrackBEntryMode | None = None`
  - `crossfader_curve: CrossfaderCurve | None = None`
  - `crossfader_speed: CrossfaderSpeed | None = None`
  - `crossfader_beats: float | None = Field(default=None, gt=0.0, le=64.0)`
- **`PreviewMetadata`** (backward-compatible WAV-fallback & UI metadata):
  - `swap_sec: float | None = None`
  - `xf_start_sec: float | None = None`
  - `xf_end_sec: float | None = None`
  - `track_b_entry_mode: TrackBEntryMode | None = None`
- **`TransitionRenderResult`** (internal DSP telemetry):
  - `xf_start_sample: int | None = None`
  - `xf_end_sample: int | None = None`
  - `resolved_crossfader_curve: str | None = None`

---

## 3. R2 & R3 DSP Mathematics & Engine Parity

### 3.1. Shared Grid & Swap-Point Functions (`transitions.py` ↔ `engine.py` ↔ `exporter.py`)
All modules import `compute_transition_grid` and `compute_swap_sample` from `src/dijay/mixer/transitions.py` so every stage agrees to the exact sample:

```python
beat_sec = 60.0 / float(target_bpm)
beat_n = max(16, int(round(beat_sec * sr)))
total_beats = int(transition_bars) * 4
overlap_n = max(64, int(round(total_beats * beat_sec * sr)))
beat_samples = [min(overlap_n - 1, int(round(k * beat_sec * sr))) for k in range(total_beats)]
downbeat_samples = [beat_samples[k] for k in range(0, len(beat_samples), 4)]
swap_sample = (
    downbeat_samples[len(downbeat_samples) // 2]
    if downbeat_samples and len(downbeat_samples) >= 2
    else overlap_n // 2
)
swap_sample = max(32, min(overlap_n - 32, swap_sample))
```

### 3.2. R2 Track B Entry Slicing & Anti-Click Edge
For `track_b_entry_mode != TrackBEntryMode.AT_TRANSITION_START` (`is_at_swap = True`):
1. **Track B Input Anchor & Calibration:**
   - `start_sample_b = 0` when `START_ZERO_AT_SWAP`, else `cue_in_sample` (`CUE_IN_AT_SWAP`).
   - `_calibrate_cue_and_bpm` always runs around `spec.cue_in_bar` (even in `START_ZERO_AT_SWAP`) so `eff_bpm_b` and `rate_b = target_bpm / eff_bpm_b` remain accurate even when `0.00s..cue_in_bar` is drumless.
2. **Sample Consumption & Solo Continuation Parity:**
   - `active_b_out_n = overlap_out_n - swap_sample`
   - `trans_in_b = max(16, int(round(active_b_out_n * rate_b)))`
   - `b_avail = max(0, total_b_samples - start_sample_b)`
   - If `b_avail < trans_in_b` (short Track B EOF): `active_out_len_b = int(round(b_avail / rate_b))`, `solo_start_sample = total_b_samples`, and `_fit_stems_length` cleanly fades (`15 ms`) and zero-pads to `overlap_out_n`.
   - Otherwise: both `build_preview_context_with_buses` (`post_b_stems = stretched_b[:, active_b_out_n:]`) and `render_full_mix` (`next_entry_tail = sb_st_ext[:, active_b_out_n : active_b_out_n + keep_tail_n]`, `solo_start_sample = start_sample_b + trans_in_b`) continue seamlessly from `start_sample_b + trans_in_b`.
   - `exporter.py` `resolve_track_timings` Priority 3 mirrors this exact formula.
3. **Track B Buses & `2 ms` Anti-Click Edge vs QC `5 ms` Threshold:**
   - `[0, swap_sample)`: all Track B stems (`b_drums`, `b_bass`, `b_vocals`, `b_other`, `bus_b`) are strictly `0.0`.
   - `[swap_sample, overlap_n)`: Track B plays all 4 stems at unity (`1.0`), including `vocals_b` across all 5 base transitions and `drums_b`/`bass_b` in `DROP_TO_BREAKDOWN` (preventing muted vocals or stripped drums at the solo seam).
   - At `swap_sample`, Track B uses an anti-click raised-cosine fade-in of length `anti_click_n = max(16, min(88, fade_n, max(2, overlap_n - swap_sample)))` (`<= 2.0 ms` at `44100 Hz`), instead of a `10 ms` (`441`-sample) fade that would push Beat 1's onset peak past Auto-QC's `< 5.0 ms` threshold (`_onset_envelope` uses `fast_w = 1 ms`).
4. **Track B `MixPlan.sampler_events` Remapping:**
   - Preview (`build_preview_context_with_buses`): events in `[start_sample_b, start_sample_b + b_read_len)` map to `pre_out_n + swap_rel + int(round((s_in - start_sample_b) / rate_b))`.
   - Full mix (`render_full_mix`): `_map_track_segment` maps `[start_sample_b, start_sample_b + min(b_avail, trans_in_b))` onto `[swap_out, trans_end_out)`.

### 3.3. R3 Crossfader Curves (`crossfader_curves`)
Given `n_samples` and `curve` (`CrossfaderCurve.AUTO` defaults safely to `EQUAL_POWER`), all outputs are `np.float32`, bounded in `[0.0, 1.0]`, finite, monotonic (`fade_out` non-increasing, `fade_in` non-decreasing), with normalized ramp `t = np.arange(n_samples, dtype=np.float64) / float(n_samples - 1)`:
- **`smooth_cosine`**: `fade_in = 0.5 * (1 - cos(pi * t))`, `fade_out = 1 - fade_in`.
- **`equal_power`**: `fade_out = cos(0.5 * pi * t)`, `fade_in = sin(0.5 * pi * t)` (`out^2 + in^2 = 1`).
- **`linear`**: `fade_out = 1 - t`, `fade_in = t`.
- **`fast_slam`**: `w = t^3`; `fade_out = cos(0.5 * pi * w)`, `fade_in = sin(0.5 * pi * w)` (constant-power warped slam holding Track A `> 0.98` past `t = 0.5` before slamming in the final third).
- **`sharp_cut`**: For `n_samples <= 512`, uses `equal_power_curves(n_samples)`; otherwise holds `1.0 / 0.0` before `mid - edge // 2`, applies `equal_power_curves(edge)` across `edge = min(n_samples // 4, max(32, min(441, n_samples // 16)))`, and holds `0.0 / 1.0` after (`out^2 + in^2 = 1` with zero sample-step click).

### 3.4. Crossfader Window Resolution (`resolve_crossfader_window`)
Returns `(xf_start, xf_end, resolved_curve)`:
- **Effective speed** (when `speed == AUTO` and `curve != AUTO` or `crossfader_beats is not None`): `MEDIUM` if `crossfader_beats is not None`; `INSTANT` if `curve == SHARP_CUT`; `SLAM` if `curve == FAST_SLAM`; `SLOW` if `curve == SMOOTH_COSINE`; else `MEDIUM`.
- **Resolved curve** (when `curve == AUTO`): `SLOW`/`MEDIUM` → `EQUAL_POWER`; `FAST`/`SLAM` → `FAST_SLAM`; `INSTANT` → `SHARP_CUT`.
- **Window bounds `[xf_start, xf_end)`**:
  - Explicit `crossfader_beats`: `win = max(min(overlap_n, 64), min(overlap_n, int(round(crossfader_beats * beat_n))))`; if `eff_speed in {SLAM, INSTANT}` and `win <= swap_sample`, `[swap_sample - win, swap_sample)`, else centered on `swap_sample` clamped to `[0, overlap_n]`.
  - `SLOW` (no `crossfader_beats`): `[0, overlap_n)`.
  - `MEDIUM`: `win = min(overlap_n, 8 * beat_n)`, centered on `swap_sample` clamped to `[0, overlap_n]`.
  - `FAST`: `win = min(overlap_n, 2 * beat_n)`, centered on `swap_sample` clamped to `[0, overlap_n]`.
  - `SLAM`: `win = min(swap_sample, max(min(swap_sample, 4 * fade_n), int(round(0.5 * beat_n))))`, ending at `swap_sample`: `[swap_sample - win, swap_sample)`.
  - `INSTANT`: `win = min(swap_sample, max(min(swap_sample, 64), int(round(1.5 * fade_n))))` (`~15 ms`), ending at `swap_sample`: `[swap_sample - win, swap_sample)`.

### 3.5. `BASS_SWAP` Sub-Bass Anchor & Pre-Swap FX Cutoff Protection
- **`BASS_SWAP` sub-bass anchor:** `env_a_bass = np.minimum(base_env_a_bass, env_a_xf)` and `env_b_bass = np.minimum(base_env_b_bass, env_b_xf)`. Track A's `< 120 Hz` energy still drops cleanly by `min(sw_end, xf_end)` and passes `bass_swap_attenuation_db >= 30.0 dB` across all speeds (`SLOW`..`INSTANT`) while preventing dual-bass clash (`<= -12.0 dB`).
- **Pre-swap `FILTER_SWEEP` / `REVERB_WASH` cutoff:** Whenever `not is_legacy_xf and xf_end <= swap_sample` (e.g., `SLAM` or `INSTANT` on `BASS_SWAP`), Track A is silent at `>= swap_sample`; therefore Step 1 switches `FILTER_SWEEP` (`is_pre_swap = True`) and `REVERB_WASH` (`cut_at_swap = True`) to `[swap_sample - 4 * beat_n, swap_sample)` so the FX sweep/wash remains audible before Track A cuts.

---

## 4. Mode-Aware Auto-QC & Planner Validation

### 4.1. Auto-QC (`src/dijay/mixer/qc.py`)
- **`AT_TRANSITION_START`:** 100% unchanged strict checks.
- **`CUE_IN_AT_SWAP`:** Beat-1 alignment remains strictly enforced (`beat_offset_ms < 5.0` — passes thanks to `<= 2 ms` anti-click edge); pre-swap Track A energy dip `<= dip_limit`, post-swap anti-dead-air guard (`safe_audio` & `bus_b` non-silent, and `safe_audio` not attenuated `> 3.0 dB` below `bus_b` when `not has_brake` and `!= DROP_TO_BREAKDOWN`), and full-window telemetry cap `<= 18.0 dB`.
- **`START_ZERO_AT_SWAP`:** Track A (`align_a`) remains strictly checked against `valid_exp` (and mix-only fallback restricts to `exp_f < sw_s`), while unquantized `0.00s` Track B (`align_b`) is excluded from Track A's beatgrid check. Pre-swap Track A dip `<= dip_limit`, post-swap anti-dead-air guard enforced, and full-window cap `<= 24.0 dB` (so quiet *Thu Cuối*-style `0.00s` intros pass while silent Track B or Track A dropouts still fail).
- `bass_clash_db <= -12.0`, `bass_swap_attenuation_db >= 30.0` (`BASS_SWAP`), `vocal_clash_score <= 0.30`, and `true_peak_dbtp <= 0.0` remain strictly enforced in all modes.

### 4.2. Sequencer Middle-Track Overlap (`src/dijay/planner/sequencer.py`)
- `compute_post_swap_bars(tb) = 1 if tb <= 1 else tb - (tb // 2)`.
- `compute_next_min_cue_out_bar(prev_tr)`:
  - `AT_TRANSITION_START`: `prev_tr.cue_in_bar + prev_tr.transition_bars`
  - `CUE_IN_AT_SWAP`: `prev_tr.cue_in_bar + compute_post_swap_bars(prev_tr.transition_bars)`
  - `START_ZERO_AT_SWAP`: `1 + compute_post_swap_bars(prev_tr.transition_bars)` (refined with `structures[tid]["downbeats"][cue_out_bar - 1] + 1e-3 >= post_swap_in_sec` when `structures` is available, handling non-zero `downbeats[0]` such as `6.85s` in *Thu Cuối*).

---

## 5. System-Wide Impact Matrix (Milestones M1–M5)

| Milestone | Module / File | Responsibility |
| :--- | :--- | :--- |
| **M1** | `docs/UPGRADE_PLAN_SWAP_ENTRY_CROSSFADER.md` | F1 Architecture & Math specification |
| **M1** | `src/dijay/models.py` | `TrackBEntryMode`, `CrossfaderCurve`, `CrossfaderSpeed`, `TransitionSpec`, `TransitionSuggestion`, `PreviewMetadata` |
| **M1** | `src/dijay/mixer/fx.py`, `__init__.py` | `crossfader_curves()` + exports |
| **M1** | `src/dijay/mixer/transitions.py` | `compute_transition_grid`, `compute_swap_sample`, `resolve_crossfader_window`, R2/R3 DSP + legacy bit-exact path |
| **M1** | `src/dijay/mixer/engine.py`, `master/exporter.py` | Shared `_compute_track_b_entry_window`, preview/full-mix/exporter parity, `mix_timeline.json` `transitions` & `swap_sec`/`xf_start_sec`/`xf_end_sec` |
| **M1** | `src/dijay/mixer/qc.py` | Mode-aware `qc_transition` + `PreviewMetadata` WAV-fallback `swap_sec` |
| **M1** | `src/dijay/planner/{sequencer,cue_selector}.py` | Mode-aware `validate_mix_plan`/`build_mix_plan`, `_recommend_crossfader`, R2/R3 suggestions & `check_pair_compatibility` |
| **M2** | `src/dijay/mcp/server.py`, `src/dijay/api/routes/{plan,export}.py` | Expose R2/R3 params in MCP tools, `PATCH /plan/transitions/{index}`, and `GET /live` (`LiveTransitionWindow`) |
| **M3** | `web/src/{types,api,pages,components,live,i18n}/` | Transition editor controls, waveform `swap_sec` marker, Live DJ Deck `CUE READY` pre-swap hold & crossfader curve/speed animation, EN/VI i18n |
| **M4** | `.agents/skills/{dj-director,transition-doctor}/*`, `AGENTS*.md`, `DEVELOPMENT*.md` | Pair-based crossfader & `at_swap` rules + `pilot_8tracks` transition 7→8 verification |
| **M5** | `tests/e2e/test_*.py` | Opaque-box E2E tests, full `uv run pytest`, `cd web && npm run build`, forensic audit |

---

## 6. Backward Compatibility & Verification Plan

1. **Bit-for-Bit Legacy Invariant:** Any `mix_plan.json` omitting `track_b_entry_mode`, `crossfader_curve`, `crossfader_speed`, and `crossfader_beats` deserializes cleanly to `(AT_TRANSITION_START, AUTO, AUTO, None)`. In `render_transition`, when `(not is_at_swap and is_legacy_xf)`, the exact legacy DSP path executes untouched, guaranteeing bit-for-bit array equality (`np.array_equal`).
2. **Timeline Compatibility:** `mix_timeline.json` retains the `"tracks"` list with existing keys (`index`, `track_id`, `title`, `bpm`, `entry_sec`, `solo_start_sec`, `end_sec`) and adds `"transitions"` plus optional `swap_sec`, `xf_start_sec`, `xf_end_sec`, `track_b_entry_mode` fields on incoming track entries.
3. **Verification Gates:**
   - Full `uv run pytest` (unit + integration + E2E) with zero regressions.
   - Dedicated `tests/test_swap_entry_crossfader.py` covering schema defaults, legacy bit-for-bit parity, `cue_in_at_swap` & `start_zero_at_swap` across all 5 base transitions, preview vs full-mix parity, short EOF, mode-aware Auto-QC, crossfader curve bounds/anti-click, speed duration ordering, `BASS_SWAP` QC across all speeds/curves, `FILTER_SWEEP`/`REVERB_WASH` pre-swap cutoffs, and planner overlap/suggestion tests.

---

## 7. Real-World Verification: `pilot_8tracks` Transition 7 → 8 (`index = 6`)

A non-destructive in-memory verification was executed against the real `projects/pilot_8tracks/` stems and analysis caches (`yt_DXRwhieJMkc` *LAVIEM Remix* → `yt_A2jn_O7JKjI` *Thu Cuối Remix*, `base_transition="drop_to_breakdown"`, `fx_overlays=["reverb_wash", "long_dub_echo"]`, `cue_out_bar=80`, `cue_in_bar=1`, `transition_bars=8`, `target_bpm=143.0`) using `build_preview_context_with_buses` + `qc_transition(..., save_plot=False)`.

### 7.1. Measured Comparison Table

| Variant | `track_b_entry_mode` | `crossfader_curve` / `speed` | `swap_sec` | `xf_start_sec` → `xf_end_sec` | Pre-Swap `bus_b` RMS / Peak (dB) | Post-Swap `0..6.85s` `bus_b` RMS / Peak (dB) | `beat_offset_ms` | `bass_clash_db` / `attenuation_db` | `vocal_clash_score` | `energy_dip_db` | `true_peak_dbtp` | QC Result |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `baseline_legacy` | `transition_start` | `auto` / `auto` (`null`) | `21.7133` | `null` → `null` | `-120.0` / `-120.0` | `-19.0364` / `-3.5582` | `0.1361` | `-65.4006` / `75.5762` | `0.0` | `5.0964` | `-1.2651` | **PASS** *(swallows `0.00s..13.56s`)* |
| `candidate_a_start_zero_slow_cosine` | `start_zero_at_swap` | `smooth_cosine` / `slow` | `21.7133` | `15.0` → `28.4266` | `-120.0` / `-120.0` | `-20.0002` / `-2.2099` | `0.1361` | `-65.3394` / `74.2826` | `0.0` | `20.388` | `-1.2651` | **PASS** *(preserves `0.00s..6.85s` intro)* |
| `candidate_a_start_zero_medium_cosine` | `start_zero_at_swap` | `smooth_cosine` / `medium` | `21.7133` | `20.035` → `23.3916` | `-120.0` / `-120.0` | `-20.0002` / `-2.2099` | `0.1361` | `-65.432` / `75.48` | `0.0` | `20.388` | `-1.2651` | **PASS** *(8-beat smooth center blend)* |
| `candidate_b_cue_in_slow_cosine` | `cue_in_at_swap` | `smooth_cosine` / `slow` | `21.7133` | `15.0` → `28.4266` | `-120.0` / `-120.0` | `-15.5737` / `-3.6334` | `38.254` | `-65.3394` / `74.2826` | `0.0` | `5.21` | `-1.2651` | **FAIL** *(Beat misalignment `38.25 ms >= 5.0 ms`)* |

*(Shared preview window across all 4 runs: `duration_sec = 43.4266`, `transition_start_sec = 15.0`, `transition_end_sec = 28.4266`.)*

### 7.2. Key Findings & Disk Fixture Decision

1. **`start_zero_at_swap` Preserves *Thu Cuối*'s Opening & Passes Auto-QC:** Under both `slow` (`15.0..28.4266s`) and `medium` (`20.035..23.3916s`, matching `_recommend_crossfader` for an 8-bar `drop_to_breakdown`) with `smooth_cosine`, Track B remains strictly silent pre-swap (`-120.0 dB`), enters cleanly from `0.00s` at `swap_sec = 21.7133s` (`-20.0002 dB` RMS / `-2.2099 dB` peak across the `0.00s..6.85s` piano/vocal pickup), achieves `beat_offset_ms = 0.1361 ms`, `bass_clash_db <= -65.33 dB`, `vocal_clash_score = 0.0`, `true_peak_dbtp = -1.2651`, and passes mode-aware Auto-QC (`energy_dip_db = 20.388 <= 24.0 dB`).
2. **Why `cue_in_at_swap` Failed Here (`38.254 ms`):** *Thu Cuối Remix*'s `downbeats[0] = 6.85s` sits inside a beatless acoustic/vocal `break` (`kick_bass_energy = -31.22 dB`, `vocal_density = 1.0`) rather than a percussive kick transient, so `cue_in_at_swap` misses the strict `< 5.0 ms` Beat-1 onset check while still skipping `0.00s..6.85s`. This empirically confirms the `dj-director` rule: use `start_zero_at_swap` whenever Track B has a pre-downbeat or drumless `0.00s` intro.
3. **`projects/pilot_8tracks/` Remains Untouched on Disk:** Pre/post directory snapshot (`find projects/pilot_8tracks -maxdepth 3 -printf "%T@ %s %p\n" | sort`) confirmed **zero modified, added, or deleted files**. `projects/pilot_8tracks/mix_plan.json` is intentionally kept untouched so existing rendered previews, exports (`set_final_pa.wav`, `set_final.cue`, `tracklist.txt`, `mix_timeline.json`), and `tests/e2e/test_tier4_workloads.py` fixtures remain 100% consistent.
