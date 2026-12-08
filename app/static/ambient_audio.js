/**
 * AndeanAmbientAudio — Sintetizador procedural Web Audio API (100% offline).
 *
 * Genera una atmósfera alpina sutil inspirada en la Cordillera Blanca:
 *  - Pad armónico en Re dórico / pentatónica andina (voces seno/triángulo con leve desafinación
 *    orgánica, LFO lento de respiración, filtro paso-bajo cálido y reverberación estéreo
 *    por convolución procedural).
 *  - Brisa de alta montaña basada en ruido rosa filtrado (bandpass + lowpass) cuya frecuencia
 *    y amplitud responden en tiempo real al progreso narrativo y la intensidad del viento 3D.
 */

const PENTATONIC_RATIOS = [
  // D2, A2, D3, F3, A3, C4, E4 (Re dórico abierto — cálido, espacioso, sin tensión dura)
  { freq: 73.42, type: 'sine', baseGain: 0.24, detune: -3.5, lfoHz: 0.055, lfoDepth: 0.14 },
  { freq: 110.0, type: 'triangle', baseGain: 0.12, detune: 4.0, lfoHz: 0.071, lfoDepth: 0.16 },
  { freq: 146.83, type: 'sine', baseGain: 0.18, detune: -5.0, lfoHz: 0.083, lfoDepth: 0.18 },
  { freq: 174.61, type: 'sine', baseGain: 0.11, detune: 6.0, lfoHz: 0.047, lfoDepth: 0.24 },
  { freq: 220.0, type: 'triangle', baseGain: 0.075, detune: -4.5, lfoHz: 0.062, lfoDepth: 0.22 },
  { freq: 261.63, type: 'sine', baseGain: 0.045, detune: 5.5, lfoHz: 0.039, lfoDepth: 0.30 },
  { freq: 329.63, type: 'sine', baseGain: 0.035, detune: -3.0, lfoHz: 0.051, lfoDepth: 0.32 },
];

export class AndeanAmbientAudio {
  constructor() {
    this.ctx = null;
    this.enabled = false;
    this.initialized = false;
    this.disposed = false;

    this.masterGain = null;
    this.padBus = null;
    this.padFilter = null;
    this.reverbSend = null;
    this.convolver = null;

    this.windSource = null;
    this.windBandpass = null;
    this.windLowpass = null;
    this.windGain = null;
    this.windSwellOsc = null;
    this.windSwellGain = null;

    this.voices = [];
    this._lastProgress = 0;
    this._lastWind01 = 0.25;
    this._suspendTimer = null;
  }

  /**
   * Crea una respuesta al impulso estéreo sintética (3.4 s) para acústica de valle andino.
   */
  _createAlpineImpulse(ctx, durationSec = 3.4, decay = 2.6) {
    const sampleRate = ctx.sampleRate;
    const length = Math.floor(sampleRate * durationSec);
    const impulse = ctx.createBuffer(2, length, sampleRate);

    for (let ch = 0; ch < 2; ch++) {
      const data = impulse.getChannelData(ch);
      let lp = 0;
      for (let i = 0; i < length; i++) {
        const t = i / length;
        // Envolvente con leve pre-ataque suave y decaimiento exponencial natural
        const attack = Math.min(1, i / (sampleRate * 0.04));
        const env = attack * Math.pow(1 - t, decay);
        const white = Math.random() * 2 - 1;
        // Filtro paso-bajo simple para evitar brillo metálico
        lp = lp * 0.72 + white * 0.28;
        data[i] = lp * env * 0.55;
      }
    }
    return impulse;
  }

  /**
   * Crea un buffer de ruido rosa (4 s) con crossfade en bordes para bucle sin saltos.
   */
  _createPinkNoiseBuffer(ctx, durationSec = 4.0) {
    const sampleRate = ctx.sampleRate;
    const length = Math.floor(sampleRate * durationSec);
    const buffer = ctx.createBuffer(2, length, sampleRate);
    const fadeSamples = Math.floor(sampleRate * 0.15);

    for (let ch = 0; ch < 2; ch++) {
      const out = buffer.getChannelData(ch);
      let b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0, b5 = 0, b6 = 0;
      for (let i = 0; i < length; i++) {
        const white = Math.random() * 2 - 1;
        b0 = 0.99886 * b0 + white * 0.0555179;
        b1 = 0.99332 * b1 + white * 0.0750759;
        b2 = 0.96900 * b2 + white * 0.1538520;
        b3 = 0.86650 * b3 + white * 0.3104856;
        b4 = 0.55000 * b4 + white * 0.5329522;
        b5 = -0.7616 * b5 - white * 0.0168980;
        const pink = (b0 + b1 + b2 + b3 + b4 + b5 + b6 + white * 0.5362) * 0.045;
        b6 = white * 0.115926;
        out[i] = pink;
      }

      // Crossfade circular en los últimos fadeSamples para bucle perfectamente continuo
      for (let i = 0; i < fadeSamples; i++) {
        const k = i / fadeSamples;
        const tailIdx = length - fadeSamples + i;
        out[tailIdx] = out[tailIdx] * (1 - k) + out[i] * k;
      }
    }
    return buffer;
  }

  _ensureGraph() {
    if (this.initialized || this.disposed) return this.initialized;

    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return false;

    try {
      const ctx = new AudioCtx();
      this.ctx = ctx;

      // Bus maestro con compresor suave para evitar recortes
      const compressor = ctx.createDynamicsCompressor();
      compressor.threshold.value = -18;
      compressor.knee.value = 18;
      compressor.ratio.value = 3.5;
      compressor.attack.value = 0.04;
      compressor.release.value = 0.3;

      this.masterGain = ctx.createGain();
      this.masterGain.gain.setValueAtTime(0.0001, ctx.currentTime);
      this.masterGain.connect(compressor);
      compressor.connect(ctx.destination);

      // Reverberación alpina estéreo
      this.convolver = ctx.createConvolver();
      this.convolver.buffer = this._createAlpineImpulse(ctx);
      const wetGain = ctx.createGain();
      wetGain.gain.value = 0.42;
      this.convolver.connect(wetGain);
      wetGain.connect(this.masterGain);

      // Bus de pad armónico
      this.padFilter = ctx.createBiquadFilter();
      this.padFilter.type = 'lowpass';
      this.padFilter.frequency.value = 540;
      this.padFilter.Q.value = 0.75;

      this.padBus = ctx.createGain();
      this.padBus.gain.value = 0.42;
      this.padBus.connect(this.padFilter);
      this.padFilter.connect(this.masterGain);
      this.padFilter.connect(this.convolver);

      // Voces armónicas con paneo estéreo sutil y respiración LFO
      PENTATONIC_RATIOS.forEach((cfg, idx) => {
        const osc = ctx.createOscillator();
        osc.type = cfg.type;
        osc.frequency.value = cfg.freq;
        osc.detune.value = cfg.detune;

        const voiceGain = ctx.createGain();
        voiceGain.gain.value = cfg.baseGain;

        // LFO lento de respiración orgánica
        const lfo = ctx.createOscillator();
        lfo.type = 'sine';
        lfo.frequency.value = cfg.lfoHz;
        const lfoGain = ctx.createGain();
        lfoGain.gain.value = cfg.baseGain * cfg.lfoDepth;
        lfo.connect(lfoGain);
        lfoGain.connect(voiceGain.gain);

        let tailNode = voiceGain;
        if (typeof ctx.createStereoPanner === 'function') {
          const panner = ctx.createStereoPanner();
          panner.pan.value = ((idx % 2 === 0 ? -1 : 1) * (0.12 + idx * 0.06));
          voiceGain.connect(panner);
          tailNode = panner;
        }
        tailNode.connect(this.padBus);

        osc.connect(voiceGain);
        osc.start();
        lfo.start();

        this.voices.push({ osc, voiceGain, lfo, cfg });
      });

      // Brisa de cordillera (ruido rosa -> bandpass modulable -> lowpass -> gain)
      const noiseBuf = this._createPinkNoiseBuffer(ctx);
      this.windSource = ctx.createBufferSource();
      this.windSource.buffer = noiseBuf;
      this.windSource.loop = true;

      this.windBandpass = ctx.createBiquadFilter();
      this.windBandpass.type = 'bandpass';
      this.windBandpass.frequency.value = 420;
      this.windBandpass.Q.value = 1.15;

      this.windLowpass = ctx.createBiquadFilter();
      this.windLowpass.type = 'lowpass';
      this.windLowpass.frequency.value = 1100;

      this.windGain = ctx.createGain();
      this.windGain.gain.value = 0.08;

      // Ráfaga muy lenta para dar sensación de aire vivo en quebradas
      this.windSwellOsc = ctx.createOscillator();
      this.windSwellOsc.type = 'sine';
      this.windSwellOsc.frequency.value = 0.09;
      this.windSwellGain = ctx.createGain();
      this.windSwellGain.gain.value = 95;
      this.windSwellOsc.connect(this.windSwellGain);
      this.windSwellGain.connect(this.windBandpass.frequency);

      this.windSource.connect(this.windBandpass);
      this.windBandpass.connect(this.windLowpass);
      this.windLowpass.connect(this.windGain);
      this.windGain.connect(this.masterGain);
      this.windGain.connect(this.convolver);

      this.windSource.start();
      this.windSwellOsc.start();

      this.initialized = true;
      this.update(this._lastProgress, this._lastWind01);
      return true;
    } catch {
      return false;
    }
  }

  isEnabled() {
    return this.enabled;
  }

  async setEnabled(nextEnabled) {
    if (this.disposed) return false;
    const target = Boolean(nextEnabled);

    if (this._suspendTimer) {
      window.clearTimeout(this._suspendTimer);
      this._suspendTimer = null;
    }

    if (target) {
      if (!this._ensureGraph()) {
        this.enabled = false;
        return false;
      }
      try {
        if (this.ctx.state === 'suspended') {
          await this.ctx.resume();
        }
      } catch {
        this.enabled = false;
        return false;
      }

      const now = this.ctx.currentTime;
      this.masterGain.gain.cancelScheduledValues(now);
      this.masterGain.gain.setValueAtTime(Math.max(this.masterGain.gain.value, 0.0001), now);
      this.masterGain.gain.linearRampToValueAtTime(0.36, now + 0.4);
      this.enabled = true;
      this.update(this._lastProgress, this._lastWind01);
      return true;
    }

    this.enabled = false;
    if (this.ctx && this.masterGain) {
      const now = this.ctx.currentTime;
      this.masterGain.gain.cancelScheduledValues(now);
      this.masterGain.gain.setValueAtTime(this.masterGain.gain.value, now);
      this.masterGain.gain.linearRampToValueAtTime(0.0001, now + 0.4);
      this._suspendTimer = window.setTimeout(() => {
        if (!this.enabled && this.ctx && this.ctx.state === 'running') {
          this.ctx.suspend().catch(() => {});
        }
      }, 480);
    }
    return false;
  }

  async toggle() {
    return this.setEnabled(!this.enabled);
  }

  /**
   * Modula el timbre armónico y la brisa según la altitud/capítulo y el viento del gemelo 3D.
   * @param {number} progress - Progreso de scroll en [0, 1]
   * @param {number} wind01   - Intensidad normalizada del viento en [0, 1]
   */
  update(progress = 0, wind01 = 0.25) {
    const p = Math.max(0, Math.min(1, Number.isFinite(progress) ? progress : 0));
    const w = Math.max(0, Math.min(1, Number.isFinite(wind01) ? wind01 : 0.25));
    this._lastProgress = p;
    this._lastWind01 = w;

    if (!this.initialized || !this.ctx || !this.enabled || this.disposed) return;

    const now = this.ctx.currentTime;

    // Evolución tímbrica sutil:
    // - Hero (0.0) y Amanecer Huascarán (1.0): filtro cálido y armónicos altos luminosos
    // - Problemática/Crisis (0.20–0.48): filtro algo más cerrado y brisa fría más presente
    // - Solución/Viento 3 km (0.50–0.70): brisa más definida siguiendo corrientes de valle
    const dawnGlow = Math.max(1 - p * 4.5, (p - 0.78) / 0.22, 0);
    const filterCutoff = 430 + dawnGlow * 340 + w * 210;
    this.padFilter.frequency.setTargetAtTime(filterCutoff, now, 0.25);

    // Armónicos superiores se abren en amanecer y soluciones 3 km
    if (this.voices.length >= 7) {
      const shimmer = 0.55 + 0.75 * dawnGlow + 0.25 * Math.sin(p * Math.PI);
      this.voices[5].voiceGain.gain.setTargetAtTime(
        this.voices[5].cfg.baseGain * shimmer,
        now,
        0.35
      );
      this.voices[6].voiceGain.gain.setTargetAtTime(
        this.voices[6].cfg.baseGain * (0.4 + 0.9 * dawnGlow),
        now,
        0.35
      );
    }

    // Brisa de alta montaña vinculada a altitud y wind01
    const windCenterHz = 280 + p * 340 + w * 520;
    const windLevel = 0.045 + w * 0.14 + (p > 0.48 && p < 0.72 ? 0.03 : 0);
    this.windBandpass.frequency.setTargetAtTime(windCenterHz, now, 0.22);
    this.windLowpass.frequency.setTargetAtTime(Math.min(2200, windCenterHz * 2.1), now, 0.22);
    this.windGain.gain.setTargetAtTime(windLevel, now, 0.22);
  }

  dispose() {
    this.disposed = true;
    this.enabled = false;
    if (this._suspendTimer) {
      window.clearTimeout(this._suspendTimer);
      this._suspendTimer = null;
    }
    try {
      this.voices.forEach((v) => {
        try { v.osc.stop(); } catch {}
        try { v.lfo.stop(); } catch {}
      });
      if (this.windSource) {
        try { this.windSource.stop(); } catch {}
      }
      if (this.windSwellOsc) {
        try { this.windSwellOsc.stop(); } catch {}
      }
      if (this.ctx) {
        this.ctx.close().catch(() => {});
      }
    } catch {
      // Silencioso en limpieza
    }
    this.voices = [];
    this.ctx = null;
    this.initialized = false;
  }
}
