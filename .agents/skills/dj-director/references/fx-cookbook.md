# DJ Director FX & Sampler Cookbook

> **Language:** **English** | [Tiếng Việt (fx-cookbook.vi.md)](fx-cookbook.vi.md)

Exact `base_transition`, **17 `fx_overlays`**, **R3 Beat-Synced One-Shot Sampler (`sampler_events`)**, and `params` supported by `src/dijay/mixer/fx.py`, `src/dijay/mixer/sampler.py`, and `src/dijay/models.py`.

---

## 1. Base Transitions (`base_transition`)

| Value | Musical Character | Ideal `transition_bars` | Best Used When |
| :--- | :--- | :--- | :--- |
| `bass_swap` | Classic club blend; clean 1-beat bass handoff at midpoint | `8` or `16` (up to `32`) | Harmonic match (`dist <= 2`), steady groove |
| `drop_cut` | High-tension build on A → instant impact cut to B's drop | `4` or `8` (or `16` with long R1 riser) | Key clash (`dist >= 3`), surprise energy spike |
| `virtual_extended_mix` | Synthesizes clean drum/instrumental runway on A out / B in | `8` or `16` | Radio/YouTube edits with immediate vocals or abrupt endings |
| `vocal_bridge_mashup` | Carries vocal stem over incoming/outgoing drum+bass groove | `16` | Perfect/adjacent Camelot (`dist <= 1`) with catchy hook |
| `drop_to_breakdown` | Pulls drums/bass out of A's peak into B's atmospheric breakdown | `8` or `16` | Breathing room after 2–3 intense tracks; emotional reset |

---

## 2. All 17 FX Overlays & Tunable `params` (`fx_overlays`, max 2 per transition)

### A. Core DJ FX Overlays (9)

#### `filter_sweep`
Sweeps resonant SVF filter across transition (`float64` SOS, zero zipper noise).
- `direction`: `"hpf_up"` (default — thins Track A into airy highs) | `"hpf_down"` | `"lpf_down"` (submerges Track A) | `"lpf_up"` | `"bpf_up"` | `"bpf_down"`
- `fc_start`, `fc_end`: Hz bounds (optional; e.g. `30.0 -> 2200.0` for `hpf_up`, `18000.0 -> 300.0` for `lpf_down`)
- `q`: `float`, `1.0`–`2.5` (default `1.2`; higher = Pioneer Color FX whistle)
- `block_size`: `int`, `16`–`128` (default `64`)

#### `vocal_echo_out`
Grabs the tail of Track A's `vocals` stem and echoes it rhythmically over Track B.
- `grab_beats`: `float`, `1.0`–`2.0` (default `1.5`)
- `delay_beats`: `float`, `0.5` (1/2 beat) | `0.75` (dotted 8th, default) | `1.0` (1 beat)
- `feedback`: `float`, `0.45`–`0.70` (default `0.55`, safety cap `0.88`)
- `hpf_hz`: `float`, `250.0`–`450.0` (default `300.0`)
- `tail_beats`: `float`, `4.0`–`8.0` (default `6.0`)
- `wet_level`: `float`, `0.60`–`0.85` (default `0.75`)

#### `spiral_out`
Pioneer DJM Spiral FX: BPM-synced delay taps with progressive pitch shift per tap.
- `grab_beats`: `float`, default `1.0`
- `delay_beats`: `float`, `0.5` (default) or `0.75`
- `feedback`: `float`, `0.55`–`0.68` (default `0.58`)
- `pitch_step_semitones`: `float`, `0.5` (default dreamy lift) | `1.0` (sci-fi climb) | `-0.5` (dark descent)
- `num_taps`: `int`, `5`–`8` (default `6`)
- `hpf_hz`: `float`, default `250.0`
- `wet_mix`: `float`, `0.60`–`0.80` (default `0.70`)

#### `loop_roll`
Accelerating beat/vocal stutter (`1 -> 1/2 -> 1/4 -> 1/8` beat) into the handoff with rising HPF.
- `subdivisions`: `list[float]`, default `[1.0, 0.5, 0.25, 0.125]` (frenetic: `[0.5, 0.25, 0.125, 0.0625]`)
- `total_beats`: `float`, `2.0`–`4.0` (default `4.0`)
- `hpf_start_hz`: `float`, default `80.0`; `hpf_end_hz`: `float`, default `1800.0`
- `anchor_sample`: `int` (optional sample offset)

#### `trans_gate`
Rhythmic Pioneer Trans chopper on the tail of Track A.
- `gate_beats`: `float`, `2.0`–`4.0` (default `4.0`)
- `subdivision_beats`: `float`, `0.5` (1/8 note, default) or `0.25` (1/16 note)
- `depth`: `float`, `0.80`–`0.95` (default `0.92`)
- `duty_cycle`: `float`, `0.45`–`0.55` (default `0.50`)
- `edge_ms`: `float`, default `6.0` (cosine edge smoothness)

#### `riser_build`
White-noise sweep (`150 -> 9500 Hz`) + optional accelerating snare roll into the drop.
- `include_snare_roll`: `bool`, default `true`
- `level_db`: `float`, `-15.0` to `-10.0` (default `-12.0`)
- `seed`: `int`, default `42`

#### `reverb_wash`
Expands Track A into a lush hall reverb (`wet_start -> wet_end`) while high-passing lows away (`30 -> hpf_end_hz`), cutting cleanly on Beat 1.
- `wet_start`: `float`, default `0.10`; `wet_end`: `float`, default `0.85`
- `hpf_end_hz`: `float`, `500.0`–`800.0` (default `600.0`)
- `room_size`: `float`, `0.80`–`0.95` (default `0.88`)

#### `vinyl_brake`
Turntable power-down pitch drop on the tail of Track A. *(QC allows `energy_dip_db <= 12.0`.)*
- `duration_sec`: `float`, `0.45`–`0.90` (default `0.65`)
- `curve_power`: `float`, `1.4`–`2.0` (default `1.6`)
- `stop_fade_ms`: `float`, default `15.0`

#### `backspin`
Fast reverse platter spin-back cutting Track A abruptly. *(QC allows `energy_dip_db <= 12.0`.)*
- `duration_sec`: `float`, `0.35`–`0.55` (default `0.45`)
- `speed`: `float`, `3.0`–`4.5` (default `3.5`)
- `fade_ms`: `float`, default `15.0`

---

### B. R1 — Long Build-Up & Release FX (3)

#### `pitch_riser`
8–16 bar Pioneer Mobius Saw / Vocal Loop uplifter climbing continuously up to `swap_sample` (use `transition_bars=16` for 8-bar build or `32` for 16-bar build).
- `bars`: `int`, `8`–`16` (default `8`; clamped to `[4, 16]` or available pre-swap runway)
- `mode`: `"hybrid"` (default — synth supersaw + rising HPF'd vocal/loop) | `"synth"` (pure stereo detuned supersaw + SVF sweep) | `"vocal_loop"`
- `start_hz`: `float`, `55.0`–`880.0` (default `110.0`)
- `end_hz`: `float`, `440.0`–`6000.0` (default `1760.0`, 4 octaves)
- `pitch_semitones_end`: `float`, `2.0`–`24.0` (default `12.0` for `vocal_loop`/`hybrid`)
- `detune_cents`: `float`, `0.0`–`40.0` (default `14.0`)
- `level_db`: `float`, `-24.0` to `-3.0` (default `-12.0`)

#### `pitched_snare_roll`
Accelerating electronic snare roll (`1/4 -> 1/8 -> 1/16`) climbing in pitch per beat right up to Beat 1 of the Drop.
- `roll_beats`: `float`, `4.0`–`64.0` (default `16.0`, or `bars * 4`; clamps to pre-swap runway)
- `subdivisions`: `list[float]`, default `[1.0, 0.5, 0.25]` (set `final_1_32: true` for final 2-beat `1/32` sprint)
- `start_pitch_semitones`: `float`, `-12.0`–`12.0` (default `0.0`)
- `end_pitch_semitones`: `float`, `1.0`–`24.0` (default `12.0`)
- `level_db`: `float`, `-24.0` to `-3.0` (default `-10.5`)

#### `impact_downlifter`
Sub-boom impact + extended white-noise exhaust landing **precisely on Beat 1 of incoming Drop (`swap_sample`)** to release build tension. *(QC safe: summed into `mixed`/`bus_b` only, keeping Track A `< 120 Hz` swap clean.)*
- `downlifter_beats`: `float`, `2.0`–`32.0` (default `8.0` = 2 bars)
- `boom_enabled`: `bool`, default `true`
- `boom_start_hz`: `float`, `50.0`–`150.0` (default `85.0`); `boom_end_hz`: `float`, `24.0`–`55.0` (default `32.0`)
- `sweep_start_hz`: `float`, `4000.0`–`16000.0` (default `11000.0`); `sweep_end_hz`: `float`, `120.0`–`800.0` (default `220.0`)
- `level_db`: `float`, `-24.0` to `-3.0` (default `-10.5`)

---

### C. R2 — Long Dub Echo & Echo Freeze (2)

#### `long_dub_echo`
Extended 2–4 bar (`8–16` beats) high-feedback dub echo tail with progressive darkening per repeat across the incoming intro. *(Uses 6th-order HPF ≥ 260 Hz so sub-bass never leaks into `bus_a` post-swap.)*
- `mode`: `"both"` (default — vocals + HPF'd other/drums) | `"vocals"` | `"full_mix"`
- `grab_beats`: `float`, `0.5`–`4.0` (default `2.0`)
- `delay_beats`: `float`, `0.25`–`2.0` (default `0.75` dotted 8th; `0.5` or `1.0` also great)
- `feedback`: `float`, `0.75`–`0.85` (default `0.80`; safety cap `[0.50, 0.88]`)
- `tail_beats`: `float`, `8.0`–`16.0` (default `12.0` = 3 bars)
- `hpf_start_hz`: `float`, `220.0`–`600.0` (default `260.0`)
- `lpf_start_hz`: `float`, `3000.0`–`16000.0` (default `9000.0`); `lpf_end_hz`: `float`, `400.0`–`4000.0` (default `1100.0`)
- `wet_level`: `float`, `0.2`–`1.0` (default `0.70`)
- `ping_pong`: `bool`, default `true`

#### `echo_freeze`
Captures the final syllable or tonal note prior to freeze onset, sustains a ringing delay+reverb cloud, ducks Track A drums/bass, and cuts cleanly into Beat 1 of Track B's Drop. *(QC allows `energy_dip_db <= 12.0`.)*
- `target`: `"both"` (default — `vocals + other`) | `"vocals"` | `"other"`
- `grab_beats`: `float`, `0.25`–`2.0` (default `0.75`)
- `freeze_beats`: `float`, `2.0`–`16.0` (default `8.0`)
- `delay_beats`: `float`, `0.125`–`0.5` (default `0.25` tight 1/16 smear)
- `feedback`: `float`, `0.75`–`0.95` (default `0.90`)
- `hpf_hz`: `float`, `150.0`–`800.0` (default `280.0`); `lpf_hz`: `float`, `2500.0`–`12000.0` (default `6500.0`)
- `reverb_wet`: `float`, `0.0`–`1.0` (default `0.55`)
- `cut_fade_ms`: `float`, `5.0`–`20.0` (default `10.0`)

---

### D. R4 — Modulation, Texture & Turntable FX (3)

#### `flanger_phaser`
BPM-synced sweeping jet-plane / phaser modulation applied to `drums`, `other`, and `vocals` (**strictly excludes `bass`** to preserve low-end punch).
- `mode`: `"flanger"` (default) | `"jet"` (higher resonance `feedback` ~`0.80`) | `"phaser"`
- `cycle_bars`: `float`, `0.5`–`8.0` (default `2.0` — BPM-synced LFO period; overridden if `rate_hz` is set)
- `rate_hz`: `float | None`, `0.05`–`8.0` (default `None`)
- `depth`: `float`, `0.0`–`1.0` (default `0.75`)
- `feedback`: `float`, `-0.85`–`0.85` (default `0.65`)
- `centre_frequency_hz`: `float`, `200.0`–`4000.0` (default `1200.0`, phaser)
- `mix`: `float`, `0.0`–`1.0` (default `0.65`)
- `hpf_hz`: `float`, `20.0`–`300.0` (default `120.0` on wet path)

#### `bitcrush`
Retro/EDM digital bit-depth reduction + sample-rate decimation applied to `drums`, `other`, and `vocals` (**excludes `bass`**).
- `bit_depth`: `float`, `2.0`–`16.0` (default `6.0`)
- `downsample_factor`: `float`, `1.0`–`24.0` (default `4.0`)
- `mix`: `float`, `0.0`–`1.0` (default `0.75`)
- `sweep`: `bool`, default `true` (progressively intensifies crush from `16-bit/1x` to target across the window)

#### `scratch_tone_play`
Turntable platter scratching, rhythmic fader transform chops, or beat-synced pitch jumps before the Drop.
- `mode`: `"baby_scratch"` (default) | `"transform"` | `"tone_play"` | `"combo"`
- `scratch_beats`: `float`, `1.0`–`16.0` (default `4.0`)
- `subdivision_beats`: `float`, `0.125`–`2.0` (default `0.5` = `1/8` beat)
- `pitch_pattern`: `list[float]`, semitone offsets per step (default `[0.0, 2.0, 4.0, 7.0]`)
- `speed_depth`: `float`, `0.5`–`3.5` (default `1.8`)

---

## 3. R3 Beat-Synced DJ One-Shot Sampler (`sampler_events`)

Separate from the `max 2` `fx_overlays` limit: attach up to **8 `SamplerEventSpec` items per transition** (`TransitionSpec.sampler_events`) or up to **64 per set** (`MixPlan.sampler_events`).

### Supported `sound` Presets (`SamplerSoundType`)

| `sound` | Character | Notes & `params` |
| :--- | :--- | :--- |
| `airhorn` | Classic club triple-blast brass horn | `params.pattern`: `"triple"` (default) or `"single"` |
| `reggae_horn` | Single punchy dub/dancehall horn stab | `params.pattern`: `"single"` (default) |
| `siren` / `dub_siren` | LFO-wobbled synth siren into BPM dub delay | Great 2–4 beats before drop or on breakdown entry |
| `police_siren` | Dual-tone wail (`620 <-> 1480 Hz`) over 1–2 beats | High-tension Vinahouse build accent |
| `laser_zap` | Fast downward chirp (`3800 -> 110 Hz`) + 1/4 echo | Clean rhythmic hit on beat 4 or off-beat |
| `reverse_cymbal_crash` | Reverse shimmer swelling into Beat 1 crash | `duration_beats` (default `3.0`) swells **before** target beat; crash lands **on** target beat |
| `vocal_drop` / `hype_mc` | DJ drop / hype callout | Uses `wav_path` if provided (recommended!), else built-in formant synth |
| `custom_wav` | Any custom `.wav` file | **Requires** `wav_path` inside `projects/<project>/samples/` |

### `SamplerEventSpec` Fields & Constraints
- **Transition-relative placement** (inside `TransitionSpec.sampler_events`, or `MixPlan.sampler_events` with `transition_index` set):
  - `anchor`: `"transition_start"` | `"swap"` (default — Beat 1 of incoming Drop/handoff) | `"transition_end"`
  - `beat_offset`: `float`, `-64.0..64.0` (default `0.0`; snapped to `snap_subdivision`)
- **Track-relative placement** (inside `MixPlan.sampler_events` with `transition_index: null`):
  - `track_id`: `str` (must be in `MixPlan.track_order`)
  - `bar`: `int >= 1`, `beat`: `float`, `1.0 <= beat < 5.0` (default `1.0`)
- **Audio & Tuning:**
  - `gain_db`: `float`, `-36.0..6.0` (default `-6.0`; keep around `-8.0` to `-4.0` so it punches without clipping)
  - `wav_path`: `str | None` (relative filename in `projects/<project>/samples/` or `"samples/foo.wav"`; `.wav` only; no `..`, `\`, or `\x00`; max 50 MB)
  - `pitch_semitones`: `float`, `-12.0..12.0` (default `0.0`)
  - `duration_beats`: `float | None`, `0 < d <= 32.0`
  - `snap_subdivision`: `float | None`, `0 < s <= 4.0` (default `0.25` = `1/16` beat)

---

## 4. Signature Vinahouse / Vietmix Combos

1. **Hypnotic Club Blend (Harmonic Match `dist <= 1`, 16 bars):**
   - `bass_swap` + `filter_sweep` (`direction: "hpf_up"`, `q: 1.4`) + `vocal_echo_out` (`delay_beats: 0.75`)
2. **Festival 8–16 Bar Uplifter Drop (Climax Build, 16 or 32 bars):**
   - `drop_cut` + `pitch_riser` (`bars: 8`, `mode: "hybrid"`) + `impact_downlifter` (`downlifter_beats: 8.0`, `boom_enabled: true`)
   - *Optional Sampler:* `reverse_cymbal_crash` (`anchor: "swap"`, `beat_offset: 0.0`, `gain_db: -6.0`)
3. **Accelerating Snare Sprint Drop (Key Clash or High Peak, 8 bars):**
   - `drop_cut` + `pitched_snare_roll` (`roll_beats: 16.0`, `end_pitch_semitones: 12.0`) + `impact_downlifter` (`downlifter_beats: 8.0`)
4. **Long Dub Echo Melt (Harmonic or Emotional Blend, 16 bars):**
   - `bass_swap` + `long_dub_echo` (`mode: "both"`, `delay_beats: 0.75`, `feedback: 0.80`, `tail_beats: 12.0`)
   - *Optional Sampler:* `dub_siren` (`anchor: "swap"`, `beat_offset: -4.0`, `gain_db: -8.0`)
5. **Echo Freeze Slam Drop (Hook Word Capture, 8 bars):**
   - `drop_cut` + `echo_freeze` (`target: "vocals"`, `freeze_beats: 8.0`, `feedback: 0.90`) + `riser_build` (`include_snare_roll: false`)
6. **Jet / Retro Texture Build (8 bars):**
   - `bass_swap` + `flanger_phaser` (`mode: "jet"`, `cycle_bars: 2.0`, `mix: 0.65`) + `trans_gate` (`subdivision_beats: 0.5`)
   - *Or* `drop_cut` + `bitcrush` (`bit_depth: 5.5`, `downsample_factor: 5.0`, `sweep: true`)
7. **Turntable Scratch / Tone Play Cut (Max 1–2× per set, 4–8 bars):**
   - `drop_cut` + `scratch_tone_play` (`mode: "combo"`, `scratch_beats: 4.0`, `pitch_pattern: [0.0, 2.0, 4.0, 7.0]`)
   - *Optional Sampler:* `hype_mc` or `custom_wav` (`anchor: "swap"`, `beat_offset: -2.0`)
8. **Emotional Breathing Room (Mid-Set Reset, 16 bars):**
   - `drop_to_breakdown` + `reverb_wash` (`room_size: 0.90`) + `spiral_out` (`pitch_step_semitones: 0.5`)
9. **Hard Reset / Surprise Cut (Use max 1–2× per set, 4 bars):**
   - `drop_cut` + `backspin` (`duration_sec: 0.45`) **or** `vinyl_brake` (`duration_sec: 0.65`)
