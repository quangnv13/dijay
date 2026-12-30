import type { FxPadKey, SamplerPadKey } from './choreography';

export type LiveCrossfaderMode = 'cut' | 'wash';

export const BUILTIN_SAMPLER_PAD_WAVS: Partial<Record<SamplerPadKey, string>> = {
  reggae_horn: 'vocal_hey_short.wav',
  siren: 'siren_riser_keo4.wav',
  dub_siren: 'fx_jet_sweep_riu3.wav',
  laser_zap: 'fx_sword_unsheathe.wav',
  reverse_cymbal_crash: 'siren_wind_whistle.wav',
  vocal_drop: 'vocal_are_you_ready.wav',
  custom_wav: 'mc_hey_to_len.wav',
};

const RISER_WAV = 'fx_club_buildup_keogio.wav';

interface ActiveVoice {
  key: string;
  stopFn: (fadeSec: number) => void;
}

/**
 * Real-time Web Audio Live Performance Engine (Momentary Press-and-Hold / Gate mode).
 * Sits transparently in-line between the HTMLAudioElement source and AnalyserNode.
 * When `enabled === false`, the audio path is 100% unity-gain bypass.
 * When `enabled === true`, holding any Sampler or FX pad engages real audio/DSP
 * overlaid in parallel on top of the playing set, and releasing immediately cuts it cleanly.
 */
export class LiveAudioPerformanceEngine {
  private ctx: AudioContext;
  private inputNode: GainNode;
  private outputNode: GainNode;

  // Master insert chain (dry music): 3-Band Isolator EQ -> Master Sweep Filter -> Gate Gain -> Crossfader Wash HPF -> Crossfader Post-Fader Gain
  private lowKillFilter: BiquadFilterNode;
  private eqMidFilter: BiquadFilterNode;
  private eqHighFilter: BiquadFilterNode;
  private masterFilter: BiquadFilterNode;
  private gateGain: GainNode;
  private xfWashHpf: BiquadFilterNode;
  private crossfaderGain: GainNode;

  // Parallel FX sends
  private echoSend: GainNode;
  private xfWashEchoSend: GainNode;
  private echoDelay: DelayNode;
  private echoFeedback: GainNode;
  private echoTone: BiquadFilterNode;

  private reverbSend: GainNode;
  private xfWashReverbSend: GainNode;
  private reverbConvolver: ConvolverNode;

  // Parallel one-shot sampler bus
  private samplerBus: GainNode;

  private enabled = false;
  private lowKillActive = false;
  private eqValues = { hi: 0, mid: 0, low: 0 }; // -1..+1
  private masterFilterValue = 0; // -1..+1
  private samplerVolume = 0.85;

  private bufferCache = new Map<string, AudioBuffer>();
  private loadingPromises = new Map<string, Promise<AudioBuffer | null>>();
  private activeVoices = new Map<string, ActiveVoice>();
  private heldKeys = new Set<string>();
  private pressTokens = new Map<string, number>();
  private fxIntervals = new Map<string, number>();

  constructor(ctx: AudioContext, source: AudioNode, destination: AudioNode) {
    this.ctx = ctx;

    this.inputNode = ctx.createGain();
    this.outputNode = ctx.createGain();

    // 1. Master insert chain: 3-Band EQ (LOW/MID/HI) -> Master Sweep Filter -> Gate Gain
    this.lowKillFilter = ctx.createBiquadFilter();
    this.lowKillFilter.type = 'lowshelf';
    this.lowKillFilter.frequency.value = 250;
    this.lowKillFilter.gain.value = 0;

    this.eqMidFilter = ctx.createBiquadFilter();
    this.eqMidFilter.type = 'peaking';
    this.eqMidFilter.frequency.value = 1100;
    this.eqMidFilter.Q.value = 0.85;
    this.eqMidFilter.gain.value = 0;

    this.eqHighFilter = ctx.createBiquadFilter();
    this.eqHighFilter.type = 'highshelf';
    this.eqHighFilter.frequency.value = 3600;
    this.eqHighFilter.gain.value = 0;

    this.masterFilter = ctx.createBiquadFilter();
    this.masterFilter.type = 'allpass';
    this.masterFilter.frequency.value = 1000;
    this.masterFilter.Q.value = 1.0;

    this.gateGain = ctx.createGain();
    this.gateGain.gain.value = 1.0;

    this.xfWashHpf = ctx.createBiquadFilter();
    this.xfWashHpf.type = 'allpass';
    this.xfWashHpf.frequency.value = 1000;
    this.xfWashHpf.Q.value = 1.0;

    this.crossfaderGain = ctx.createGain();
    this.crossfaderGain.gain.value = 1.0;

    // 2. Parallel BPM-synced Dub Echo bus
    this.echoSend = ctx.createGain();
    this.echoSend.gain.value = 0;

    this.xfWashEchoSend = ctx.createGain();
    this.xfWashEchoSend.gain.value = 0;

    this.echoDelay = ctx.createDelay(2.0);
    this.echoDelay.delayTime.value = 0.33;

    this.echoFeedback = ctx.createGain();
    this.echoFeedback.gain.value = 0.58;

    this.echoTone = ctx.createBiquadFilter();
    this.echoTone.type = 'bandpass';
    this.echoTone.frequency.value = 1800;
    this.echoTone.Q.value = 0.7;

    // 3. Parallel Club Reverb Wash bus
    this.reverbSend = ctx.createGain();
    this.reverbSend.gain.value = 0;

    this.xfWashReverbSend = ctx.createGain();
    this.xfWashReverbSend.gain.value = 0;

    this.reverbConvolver = ctx.createConvolver();
    this.reverbConvolver.buffer = this.createClubImpulse(2.2, 2.8);

    // 4. Parallel One-Shot Sampler bus
    this.samplerBus = ctx.createGain();
    this.samplerBus.gain.value = this.samplerVolume;

    // Wire graph
    source.connect(this.inputNode);
    this.inputNode.connect(this.lowKillFilter);
    this.lowKillFilter.connect(this.eqMidFilter);
    this.eqMidFilter.connect(this.eqHighFilter);
    this.eqHighFilter.connect(this.masterFilter);
    this.masterFilter.connect(this.gateGain);
    this.gateGain.connect(this.xfWashHpf);
    this.xfWashHpf.connect(this.crossfaderGain);
    this.crossfaderGain.connect(this.outputNode);

    // Parallel Echo loop (pre-crossfader so Echo tails ring out on Post-Fader Cut!)
    this.masterFilter.connect(this.echoSend);
    this.echoSend.connect(this.echoDelay);
    this.masterFilter.connect(this.xfWashEchoSend);
    this.xfWashEchoSend.connect(this.echoDelay);
    this.echoDelay.connect(this.echoTone);
    this.echoTone.connect(this.echoFeedback);
    this.echoFeedback.connect(this.echoDelay);
    this.echoTone.connect(this.outputNode);

    // Parallel Reverb (pre-crossfader so Reverb tails ring out on Post-Fader Cut!)
    this.masterFilter.connect(this.reverbSend);
    this.reverbSend.connect(this.reverbConvolver);
    this.masterFilter.connect(this.xfWashReverbSend);
    this.xfWashReverbSend.connect(this.reverbConvolver);
    this.reverbConvolver.connect(this.outputNode);

    // Parallel Sampler Bus
    this.samplerBus.connect(this.outputNode);

    // Feed into AnalyserNode -> AudioDestinationNode
    this.outputNode.connect(destination);
  }

  private createClubImpulse(durationSec: number, decay: number): AudioBuffer {
    const sr = this.ctx.sampleRate;
    const len = Math.floor(sr * durationSec);
    const buf = this.ctx.createBuffer(2, len, sr);
    for (let ch = 0; ch < 2; ch++) {
      const data = buf.getChannelData(ch);
      for (let i = 0; i < len; i++) {
        const t = i / len;
        data[i] = (Math.random() * 2 - 1) * Math.pow(1 - t, decay);
      }
    }
    return buf;
  }

  public setEnabled(next: boolean): void {
    this.enabled = next;
    if (next) {
      this.preloadBuiltinSamples();
      this.applyMasterFilter(this.masterFilterValue);
      this.applyLowEq();
      this.applyEqBand('mid', this.eqValues.mid);
      this.applyEqBand('hi', this.eqValues.hi);
    } else {
      this.heldKeys.clear();
      this.resetAllFx();
      this.stopAllSamples();
    }
  }

  public isEnabled(): boolean {
    return this.enabled;
  }

  public setSamplerVolume(vol: number): void {
    this.samplerVolume = Math.max(0, Math.min(1.5, vol));
    const now = this.ctx.currentTime;
    this.samplerBus.gain.setTargetAtTime(this.samplerVolume, now, 0.02);
  }

  public setLowKill(killed: boolean): void {
    if (!this.enabled) return;
    this.lowKillActive = killed;
    this.applyLowEq();
  }

  private mapEqKnobToDb(val: number, maxCutDb: number, maxBoostDb = 8.0): number {
    if (Math.abs(val) < 0.015) return 0.0;
    if (val < 0) {
      return -Math.pow(-val, 1.3) * maxCutDb;
    }
    return val * maxBoostDb;
  }

  private applyLowEq(): void {
    const now = this.ctx.currentTime;
    const gainDb = !this.enabled
      ? 0.0
      : this.lowKillActive
      ? -26.0
      : this.mapEqKnobToDb(this.eqValues.low, 26.0, 8.0);
    this.lowKillFilter.gain.cancelScheduledValues(now);
    this.lowKillFilter.gain.setTargetAtTime(gainDb, now, 0.018);
  }

  private applyEqBand(band: 'hi' | 'mid' | 'low', val: number): void {
    if (band === 'low') {
      this.applyLowEq();
      return;
    }
    const now = this.ctx.currentTime;
    const node = band === 'hi' ? this.eqHighFilter : this.eqMidFilter;
    const gainDb = this.enabled ? this.mapEqKnobToDb(val, 24.0, 8.0) : 0.0;
    node.gain.cancelScheduledValues(now);
    node.gain.setTargetAtTime(gainDb, now, 0.018);
  }

  public setEqBand(band: 'hi' | 'mid' | 'low', val: number): void {
    if (!this.enabled) return;
    const clamped = Math.max(-1, Math.min(1, val));
    this.eqValues[band] = clamped;
    this.applyEqBand(band, clamped);
  }

  public setMasterFilter(val: number): void {
    if (!this.enabled) return;
    this.masterFilterValue = Math.max(-1, Math.min(1, val));
    this.applyMasterFilter(this.masterFilterValue);
  }

  private applyMasterFilter(val: number): void {
    const now = this.ctx.currentTime;
    this.masterFilter.frequency.cancelScheduledValues(now);
    this.masterFilter.Q.cancelScheduledValues(now);

    if (!this.enabled || Math.abs(val) < 0.04) {
      this.masterFilter.type = 'allpass';
      this.masterFilter.frequency.setTargetAtTime(1000, now, 0.02);
      this.masterFilter.Q.setTargetAtTime(1.0, now, 0.02);
      return;
    }

    if (val < 0) {
      const norm = Math.abs(val);
      const freq = 18000 * Math.pow(180 / 18000, norm);
      this.masterFilter.type = 'lowpass';
      this.masterFilter.frequency.setTargetAtTime(freq, now, 0.02);
      this.masterFilter.Q.setTargetAtTime(1.2 + norm * 3.5, now, 0.02);
    } else {
      const norm = val;
      const freq = 35 * Math.pow(5200 / 35, norm);
      this.masterFilter.type = 'highpass';
      this.masterFilter.frequency.setTargetAtTime(freq, now, 0.02);
      this.masterFilter.Q.setTargetAtTime(1.2 + norm * 3.2, now, 0.02);
    }
  }

  public preloadBuiltinSamples(): void {
    const allFiles = new Set<string>([
      ...Object.values(BUILTIN_SAMPLER_PAD_WAVS).filter((x): x is string => Boolean(x)),
      RISER_WAV,
    ]);
    for (const fname of allFiles) {
      void this.loadWavBuffer(fname);
    }
  }

  private async loadWavBuffer(filename: string): Promise<AudioBuffer | null> {
    const cached = this.bufferCache.get(filename);
    if (cached) return cached;
    const inflight = this.loadingPromises.get(filename);
    if (inflight) return inflight;

    const url = `/api/builtin-samples/${encodeURIComponent(filename)}/audio`;
    const p = fetch(url)
      .then((res) => {
        if (!res.ok) throw new Error(`HTTP ${res.status}`);
        return res.arrayBuffer();
      })
      .then((arr) => this.ctx.decodeAudioData(arr))
      .then((decoded) => {
        this.bufferCache.set(filename, decoded);
        this.loadingPromises.delete(filename);
        return decoded;
      })
      .catch(() => {
        this.loadingPromises.delete(filename);
        return null;
      });

    this.loadingPromises.set(filename, p);
    return p;
  }

  private stopVoice(key: string, fadeSec = 0.03): boolean {
    const existing = this.activeVoices.get(key);
    if (!existing) return false;
    this.activeVoices.delete(key);
    existing.stopFn(fadeSec);
    return true;
  }

  private startBufferVoice(key: string, buf: AudioBuffer, gainVal: number): void {
    this.stopVoice(key, 0.015);
    const src = this.ctx.createBufferSource();
    src.buffer = buf;

    const g = this.ctx.createGain();
    const now = this.ctx.currentTime;
    g.gain.setValueAtTime(0.0001, now);
    g.gain.linearRampToValueAtTime(gainVal, now + 0.008);

    src.connect(g);
    g.connect(this.samplerBus);

    const voice: ActiveVoice = {
      key,
      stopFn: (fadeSec: number) => {
        const t = this.ctx.currentTime;
        try {
          const gp = g.gain as AudioParam & { cancelAndHoldAtTime?: (time: number) => AudioParam };
          if (typeof gp.cancelAndHoldAtTime === 'function') {
            gp.cancelAndHoldAtTime(t);
          } else {
            g.gain.cancelScheduledValues(t);
            g.gain.setValueAtTime(Math.max(0.0001, g.gain.value), t);
          }
          g.gain.linearRampToValueAtTime(0.0001, t + fadeSec);
          src.stop(t + fadeSec + 0.012);
        } catch {
          try {
            src.stop();
          } catch {
            // ignore
          }
        }
      },
    };
    this.activeVoices.set(key, voice);

    src.onended = () => {
      if (this.activeVoices.get(key) === voice) {
        this.activeVoices.delete(key);
      }
      try {
        src.disconnect();
        g.disconnect();
      } catch {
        // ignore
      }
    };

    src.start(now);
  }

  private playWavMomentary(key: string, filename: string, gainVal = 1.0, token = 0): void {
    if (!this.enabled) return;

    // Fast synchronous path when AudioContext is running and buffer is already cached
    const cached = this.bufferCache.get(filename);
    if (cached && this.ctx.state === 'running') {
      if (!this.heldKeys.has(key) || this.pressTokens.get(key) !== token) return;
      this.startBufferVoice(key, cached, gainVal);
      return;
    }

    // Async path (first load or suspended context) — strictly guarded by heldKeys + pressTokens
    void (async () => {
      if (this.ctx.state === 'suspended') {
        await this.ctx.resume().catch(() => {});
      }
      const buf = cached ?? (await this.loadWavBuffer(filename));
      if (!buf || !this.enabled || !this.heldKeys.has(key) || this.pressTokens.get(key) !== token) {
        return;
      }
      this.startBufferVoice(key, buf, gainVal);
    })();
  }

  private startAirhornMomentary(key: string): void {
    this.stopVoice(key, 0.015);
    const now = this.ctx.currentTime;
    const baseHz = 466.16;
    const ratios = [0.994, 1.0, 1.007, 1.498];

    const masterG = this.ctx.createGain();
    masterG.gain.setValueAtTime(0.0001, now);
    masterG.gain.linearRampToValueAtTime(0.26, now + 0.015);

    const bp = this.ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.value = 1350;
    bp.Q.value = 1.1;

    masterG.connect(bp);
    bp.connect(this.samplerBus);

    const oscs: OscillatorNode[] = [];
    for (const r of ratios) {
      const osc = this.ctx.createOscillator();
      osc.type = 'sawtooth';
      osc.frequency.setValueAtTime(baseHz * r * 0.95, now);
      osc.frequency.exponentialRampToValueAtTime(baseHz * r, now + 0.035);
      osc.connect(masterG);
      osc.start(now);
      oscs.push(osc);
    }

    this.activeVoices.set(key, {
      key,
      stopFn: (fadeSec: number) => {
        const t = this.ctx.currentTime;
        try {
          masterG.gain.cancelScheduledValues(t);
          masterG.gain.setValueAtTime(Math.max(0.0001, masterG.gain.value), t);
          masterG.gain.linearRampToValueAtTime(0.0001, t + fadeSec);
          for (const osc of oscs) {
            osc.stop(t + fadeSec + 0.01);
          }
        } catch {
          // ignore
        }
      },
    });
  }

  private startImpactBoomMomentary(key: string): void {
    this.stopVoice(key, 0.015);
    const now = this.ctx.currentTime;

    const busG = this.ctx.createGain();
    busG.gain.value = 1.0;
    busG.connect(this.samplerBus);

    // Sub drop sine sweep 95Hz -> 30Hz
    const osc = this.ctx.createOscillator();
    osc.type = 'sine';
    osc.frequency.setValueAtTime(95, now);
    osc.frequency.exponentialRampToValueAtTime(30, now + 0.95);

    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.001, now);
    g.gain.linearRampToValueAtTime(0.75, now + 0.015);
    g.gain.exponentialRampToValueAtTime(0.001, now + 1.35);

    osc.connect(g);
    g.connect(busG);
    osc.start(now);
    osc.stop(now + 1.4);

    // White noise exhaust sweep
    const len = Math.floor(this.ctx.sampleRate * 1.5);
    const nBuf = this.ctx.createBuffer(2, len, this.ctx.sampleRate);
    for (let ch = 0; ch < 2; ch++) {
      const d = nBuf.getChannelData(ch);
      for (let i = 0; i < len; i++) {
        d[i] = (Math.random() * 2 - 1) * Math.exp(-i / (this.ctx.sampleRate * 0.5));
      }
    }
    const nSrc = this.ctx.createBufferSource();
    nSrc.buffer = nBuf;
    const lp = this.ctx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(9000, now);
    lp.frequency.exponentialRampToValueAtTime(220, now + 1.45);

    const ng = this.ctx.createGain();
    ng.gain.value = 0.28;
    nSrc.connect(lp);
    lp.connect(ng);
    ng.connect(busG);
    nSrc.start(now);
    nSrc.stop(now + 1.5);

    this.activeVoices.set(key, {
      key,
      stopFn: (fadeSec: number) => {
        const t = this.ctx.currentTime;
        try {
          busG.gain.cancelScheduledValues(t);
          busG.gain.setValueAtTime(Math.max(0.0001, busG.gain.value), t);
          busG.gain.linearRampToValueAtTime(0.0001, t + fadeSec);
          osc.stop(t + fadeSec + 0.01);
          nSrc.stop(t + fadeSec + 0.01);
        } catch {
          // ignore
        }
      },
    });
  }

  private clearFxInterval(key: string): void {
    const id = this.fxIntervals.get(key);
    if (id !== undefined) {
      window.clearInterval(id);
      this.fxIntervals.delete(key);
    }
  }

  public startSamplerPad(key: SamplerPadKey): void {
    if (!this.enabled) return;
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
    const voiceKey = `sampler:${key}`;
    const token = (this.pressTokens.get(voiceKey) ?? 0) + 1;
    this.pressTokens.set(voiceKey, token);
    this.heldKeys.add(voiceKey);

    const wav = BUILTIN_SAMPLER_PAD_WAVS[key];
    if (wav) {
      this.playWavMomentary(voiceKey, wav, 0.95, token);
    } else if (key === 'airhorn') {
      this.startAirhornMomentary(voiceKey);
    }
  }

  public releaseSamplerPad(key: SamplerPadKey): void {
    const voiceKey = `sampler:${key}`;
    this.pressTokens.set(voiceKey, (this.pressTokens.get(voiceKey) ?? 0) + 1);
    this.heldKeys.delete(voiceKey);
    this.stopVoice(voiceKey, 0.03);
  }

  public startFxPad(key: FxPadKey, bpm: number): void {
    if (!this.enabled) return;
    if (this.ctx.state === 'suspended') {
      void this.ctx.resume();
    }
    const fxKey = `fx:${key}`;
    const token = (this.pressTokens.get(fxKey) ?? 0) + 1;
    this.pressTokens.set(fxKey, token);
    this.heldKeys.add(fxKey);

    const now = this.ctx.currentTime;
    const beatSec = 60 / Math.max(80, bpm || 136);

    switch (key) {
      case 'filter_sweep': {
        this.masterFilter.type = 'highpass';
        this.masterFilter.Q.cancelScheduledValues(now);
        this.masterFilter.frequency.cancelScheduledValues(now);
        this.masterFilter.Q.setValueAtTime(3.2, now);
        this.masterFilter.frequency.setValueAtTime(140, now);
        this.masterFilter.frequency.exponentialRampToValueAtTime(4200, now + beatSec * 1.8);
        break;
      }

      case 'vocal_echo_out': {
        this.echoDelay.delayTime.setTargetAtTime(Math.min(1.5, beatSec * 0.75), now, 0.01);
        this.echoFeedback.gain.setTargetAtTime(0.64, now, 0.01);
        this.echoSend.gain.cancelScheduledValues(now);
        this.echoSend.gain.setTargetAtTime(0.8, now, 0.015);
        break;
      }

      case 'spiral_out': {
        this.echoDelay.delayTime.setTargetAtTime(Math.min(1.5, beatSec * 0.5), now, 0.01);
        this.echoFeedback.gain.setTargetAtTime(0.72, now, 0.01);
        this.echoSend.gain.cancelScheduledValues(now);
        this.echoSend.gain.setTargetAtTime(0.75, now, 0.015);
        this.reverbSend.gain.cancelScheduledValues(now);
        this.reverbSend.gain.setTargetAtTime(0.62, now, 0.02);
        break;
      }

      case 'loop_roll':
      case 'trans_gate': {
        this.clearFxInterval('gate');
        const stepSec = key === 'loop_roll' ? beatSec * 0.25 : beatSec * 0.125;
        const duckVal = key === 'loop_roll' ? 0.12 : 0.04;
        const scheduleStep = () => {
          const t0 = this.ctx.currentTime;
          const g = this.gateGain.gain;
          g.cancelScheduledValues(t0);
          g.setValueAtTime(1.0, t0);
          g.setValueAtTime(duckVal, t0 + stepSec * 0.5);
          g.setValueAtTime(1.0, t0 + stepSec);
        };
        scheduleStep();
        const tid = window.setInterval(scheduleStep, Math.max(30, Math.round(stepSec * 1000)));
        this.fxIntervals.set('gate', tid);
        break;
      }

      case 'riser_build': {
        this.playWavMomentary(fxKey, RISER_WAV, 0.88, token);
        break;
      }

      case 'reverb_wash': {
        this.reverbSend.gain.cancelScheduledValues(now);
        this.reverbSend.gain.setTargetAtTime(0.78, now, 0.025);
        break;
      }

      case 'brake_spin': {
        this.startImpactBoomMomentary(fxKey);
        break;
      }
    }
  }

  public releaseFxPad(key: FxPadKey): void {
    const fxKey = `fx:${key}`;
    this.pressTokens.set(fxKey, (this.pressTokens.get(fxKey) ?? 0) + 1);
    this.heldKeys.delete(fxKey);
    if (!this.enabled) return;
    const now = this.ctx.currentTime;

    switch (key) {
      case 'filter_sweep': {
        this.applyMasterFilter(this.masterFilterValue);
        break;
      }
      case 'vocal_echo_out': {
        this.echoSend.gain.cancelScheduledValues(now);
        this.echoSend.gain.setTargetAtTime(0.0, now, 0.02);
        this.echoFeedback.gain.setTargetAtTime(0.25, now, 0.02);
        break;
      }
      case 'spiral_out': {
        this.echoSend.gain.cancelScheduledValues(now);
        this.echoSend.gain.setTargetAtTime(0.0, now, 0.02);
        this.echoFeedback.gain.setTargetAtTime(0.25, now, 0.02);
        this.reverbSend.gain.cancelScheduledValues(now);
        this.reverbSend.gain.setTargetAtTime(0.0, now, 0.025);
        break;
      }
      case 'loop_roll':
      case 'trans_gate': {
        this.clearFxInterval('gate');
        this.gateGain.gain.cancelScheduledValues(now);
        this.gateGain.gain.setTargetAtTime(1.0, now, 0.01);
        break;
      }
      case 'riser_build':
      case 'brake_spin': {
        this.stopVoice(fxKey, 0.03);
        break;
      }
      case 'reverb_wash': {
        this.reverbSend.gain.cancelScheduledValues(now);
        this.reverbSend.gain.setTargetAtTime(0.0, now, 0.025);
        break;
      }
    }
  }

  /**
   * Live Crossfader performance DSP (Post-Fader Cut or Tension/Release Wash).
   * Strictly active ONLY when DJ Live (`this.enabled`) is true; otherwise forced to unity bypass.
   */
  public setCrossfaderPerformance(cutAmount: number, mode: LiveCrossfaderMode): void {
    const now = this.ctx.currentTime;
    const clamped = Math.max(0, Math.min(1, cutAmount));

    if (!this.enabled || clamped <= 0.015) {
      this.crossfaderGain.gain.cancelScheduledValues(now);
      this.crossfaderGain.gain.setTargetAtTime(1.0, now, 0.008);

      this.xfWashEchoSend.gain.cancelScheduledValues(now);
      this.xfWashEchoSend.gain.setTargetAtTime(0.0, now, 0.02);

      this.xfWashReverbSend.gain.cancelScheduledValues(now);
      this.xfWashReverbSend.gain.setTargetAtTime(0.0, now, 0.02);

      if (this.xfWashHpf.type !== 'allpass') {
        this.xfWashHpf.frequency.cancelScheduledValues(now);
        this.xfWashHpf.Q.cancelScheduledValues(now);
        this.xfWashHpf.type = 'allpass';
        this.xfWashHpf.frequency.setTargetAtTime(1000, now, 0.015);
        this.xfWashHpf.Q.setTargetAtTime(1.0, now, 0.015);
      }
      return;
    }

    if (mode === 'cut') {
      // Sharp turntablist post-fader cut: full dry up to 12%, snappy cut to silence by 65%
      let dryGain = 1.0;
      if (clamped >= 0.65) {
        dryGain = 0.0;
      } else if (clamped > 0.12) {
        const t = (clamped - 0.12) / (0.65 - 0.12);
        dryGain = Math.cos(t * Math.PI * 0.5);
      }

      this.crossfaderGain.gain.cancelScheduledValues(now);
      this.crossfaderGain.gain.setTargetAtTime(dryGain, now, 0.006);

      this.xfWashEchoSend.gain.cancelScheduledValues(now);
      this.xfWashEchoSend.gain.setTargetAtTime(0.0, now, 0.015);

      this.xfWashReverbSend.gain.cancelScheduledValues(now);
      this.xfWashReverbSend.gain.setTargetAtTime(0.0, now, 0.015);

      if (this.xfWashHpf.type !== 'allpass') {
        this.xfWashHpf.frequency.cancelScheduledValues(now);
        this.xfWashHpf.type = 'allpass';
      }
      return;
    }

    // 'wash' mode: pull dry music back while sweeping HPF + pumping parallel Echo/Reverb wash
    const dryGain = Math.max(0.08, Math.pow(1 - clamped, 1.35));
    const hpfFreq = 65 * Math.pow(2400 / 65, clamped);

    this.crossfaderGain.gain.cancelScheduledValues(now);
    this.crossfaderGain.gain.setTargetAtTime(dryGain, now, 0.015);

    this.xfWashHpf.frequency.cancelScheduledValues(now);
    this.xfWashHpf.Q.cancelScheduledValues(now);
    this.xfWashHpf.type = 'highpass';
    this.xfWashHpf.frequency.setTargetAtTime(hpfFreq, now, 0.02);
    this.xfWashHpf.Q.setTargetAtTime(1.0 + clamped * 1.6, now, 0.02);

    this.xfWashEchoSend.gain.cancelScheduledValues(now);
    this.xfWashEchoSend.gain.setTargetAtTime(clamped * 0.58, now, 0.02);

    this.xfWashReverbSend.gain.cancelScheduledValues(now);
    this.xfWashReverbSend.gain.setTargetAtTime(clamped * 0.72, now, 0.025);
  }

  public stopAllSamples(): void {
    this.heldKeys.clear();
    for (const key of Array.from(this.activeVoices.keys())) {
      this.stopVoice(key, 0.03);
    }
  }

  public resetAllFx(): void {
    for (const id of this.fxIntervals.values()) {
      window.clearInterval(id);
    }
    this.fxIntervals.clear();

    const now = this.ctx.currentTime;
    this.lowKillActive = false;
    this.eqValues = { hi: 0, mid: 0, low: 0 };
    this.masterFilterValue = 0;

    this.lowKillFilter.gain.cancelScheduledValues(now);
    this.lowKillFilter.gain.setTargetAtTime(0, now, 0.02);

    this.eqMidFilter.gain.cancelScheduledValues(now);
    this.eqMidFilter.gain.setTargetAtTime(0, now, 0.02);

    this.eqHighFilter.gain.cancelScheduledValues(now);
    this.eqHighFilter.gain.setTargetAtTime(0, now, 0.02);

    this.masterFilter.frequency.cancelScheduledValues(now);
    this.masterFilter.Q.cancelScheduledValues(now);
    this.masterFilter.type = 'allpass';

    this.gateGain.gain.cancelScheduledValues(now);
    this.gateGain.gain.setTargetAtTime(1.0, now, 0.015);

    this.crossfaderGain.gain.cancelScheduledValues(now);
    this.crossfaderGain.gain.setTargetAtTime(1.0, now, 0.01);

    this.xfWashHpf.frequency.cancelScheduledValues(now);
    this.xfWashHpf.Q.cancelScheduledValues(now);
    this.xfWashHpf.type = 'allpass';

    this.echoSend.gain.cancelScheduledValues(now);
    this.echoSend.gain.setTargetAtTime(0.0, now, 0.02);

    this.xfWashEchoSend.gain.cancelScheduledValues(now);
    this.xfWashEchoSend.gain.setTargetAtTime(0.0, now, 0.02);

    this.reverbSend.gain.cancelScheduledValues(now);
    this.reverbSend.gain.setTargetAtTime(0.0, now, 0.02);

    this.xfWashReverbSend.gain.cancelScheduledValues(now);
    this.xfWashReverbSend.gain.setTargetAtTime(0.0, now, 0.02);
  }

  public dispose(): void {
    this.resetAllFx();
    this.stopAllSamples();
    try {
      this.inputNode.disconnect();
      this.outputNode.disconnect();
    } catch {
      // ignore
    }
  }
}
