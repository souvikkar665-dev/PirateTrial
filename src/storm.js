import * as THREE from 'three/webgpu';
import {
  abs,
  cameraPosition,
  color,
  cross,
  float,
  fract,
  hash,
  instanceIndex,
  length,
  max,
  mix,
  normalize,
  positionLocal,
  pow,
  select,
  smoothstep,
  uint,
  uniform,
  uv,
  vec3,
  vec4,
} from 'three/tsl';
import { getWaveHeightAt } from './ocean.js';
import { spawnOceanSplash } from './splash.js';

const RAIN_COUNT = 14000;
const MAIN_BOLT_IMPACT_TIME = 0.105; // after initial flash (0.045) + 60ms dark pause

/**
 * Cinema-grade 4-layer acoustic thunder synthesizer routed through a master
 * DynamicsCompressorNode (prevents speaker distortion) and StereoPannerNode
 * matched to the bolt's azimuth:
 *  1. Supersonic electrical tear/crack (1400Hz -> 450Hz, 180ms) with stepped-leader
 *     micro-stutters at 0ms, 35ms, and 85ms
 *  2. Pressure shockwave punch (70Hz–160Hz brown noise + 95Hz -> 32Hz sine thud, 450ms)
 *  3. Cascading cloud-to-cloud rolling echoes (4–6 staggered bursts over 0.25s–2.4s,
 *     randomized stereo pan, sweeping low-pass 380Hz -> 95Hz, noise-modulated swell)
 *  4. Deep sub-bass horizon rumble (30Hz–75Hz heavily filtered brown noise, 4.5–6.0s)
 *
 * Initialized immediately on startup with silent one-time autoplay-unlock
 * listeners on pointerdown, keydown, touchstart, and wheel.
 */
class ThunderAudio {
  constructor() {
    this.ctx = null;
    this.compressor = null;
    this.whiteBuffer = null;
    this.brownBuffer = null;
    this.rollingBuffer = null;
    this.enabled = false;
    this._unlockAttached = false;
    this._waterNodesReady = false;
    this._swellGain = null;
    this._bowGain = null;
    this._bowBP = null;
    this._splashTimer = 1.6;
    this.initAutoplay();
  }

  initAutoplay() {
    const AudioCtx = window.AudioContext || window.webkitAudioContext;
    if (!AudioCtx) return false;

    if (!this.ctx) {
      this.ctx = new AudioCtx();
      this.compressor = this.ctx.createDynamicsCompressor();
      this.compressor.threshold.setValueAtTime(-14, this.ctx.currentTime);
      this.compressor.knee.setValueAtTime(18, this.ctx.currentTime);
      this.compressor.ratio.setValueAtTime(8, this.ctx.currentTime);
      this.compressor.attack.setValueAtTime(0.004, this.ctx.currentTime);
      this.compressor.release.setValueAtTime(0.25, this.ctx.currentTime);
      this.compressor.connect(this.ctx.destination);
      this._createNoiseBuffers();
    }

    this.enabled = true;
    this._initWaterAudioLoops();
    this.ctx.resume().catch(() => {});

    // Silent invisible fallback resuming AudioContext on first user gesture if autoplay suspended it
    if (!this._unlockAttached) {
      this._unlockAttached = true;
      const resumeSilent = () => {
        if (this.ctx && this.ctx.state !== 'running') {
          this.ctx.resume().catch(() => {});
        }
      };
      const opts = { once: true, passive: true };
      window.addEventListener('pointerdown', resumeSilent, opts);
      window.addEventListener('keydown', resumeSilent, opts);
      window.addEventListener('touchstart', resumeSilent, opts);
      window.addEventListener('wheel', resumeSilent, opts);
    }
    return true;
  }

  /**
   * Speed-reactive continuous ocean swell wash + rushing bow-wave hiss
   * (600Hz–1800Hz filtered noise) routed automatically through compressor.
   */
  _initWaterAudioLoops() {
    if (this._waterNodesReady || !this.ctx || !this.compressor || !this.rollingBuffer) return;
    this._waterNodesReady = true;
    const now = this.ctx.currentTime;

    // Continuous deep ocean swell wash
    const swellSrc = this.ctx.createBufferSource();
    swellSrc.buffer = this.rollingBuffer;
    swellSrc.loop = true;
    const swellLP = this.ctx.createBiquadFilter();
    swellLP.type = 'lowpass';
    swellLP.frequency.setValueAtTime(240, now);
    swellLP.Q.setValueAtTime(0.6, now);
    const swellGain = this.ctx.createGain();
    swellGain.gain.setValueAtTime(0.08, now);
    swellSrc.connect(swellLP);
    swellLP.connect(swellGain);
    swellGain.connect(this.compressor);
    swellSrc.start(now);

    // Rushing bow-wave water hiss (600Hz–1800Hz bandpass white/rolling noise)
    const bowSrc = this.ctx.createBufferSource();
    bowSrc.buffer = this.whiteBuffer;
    bowSrc.loop = true;
    const bowBP = this.ctx.createBiquadFilter();
    bowBP.type = 'bandpass';
    bowBP.frequency.setValueAtTime(750, now);
    bowBP.Q.setValueAtTime(0.85, now);
    const bowGain = this.ctx.createGain();
    bowGain.gain.setValueAtTime(0.008, now);
    bowSrc.connect(bowBP);
    bowBP.connect(bowGain);
    bowGain.connect(this.compressor);
    bowSrc.start(now);

    this._swellGain = swellGain;
    this._bowGain = bowGain;
    this._bowBP = bowBP;
  }

  updateWaterAudio(shipSpeed = 0, dt = 0.016, elapsedTime = 0) {
    if (!this.ctx || !this._waterNodesReady || this.ctx.state !== 'running') return;
    const now = this.ctx.currentTime;
    const absSpd = Math.abs(shipSpeed);
    const spdNorm = THREE.MathUtils.clamp(absSpd / 18.0, 0.0, 1.0);

    // Ambient ocean swell wash breathing with storm rollers
    const swellWave = 0.5 + 0.5 * Math.sin(elapsedTime * 0.52);
    const targetSwell = 0.065 + swellWave * 0.055 + spdNorm * 0.06;
    this._swellGain.gain.setTargetAtTime(targetSwell, now, 0.18);

    // Rushing bow-wave water hiss (600Hz -> 1800Hz dynamically scaled by shipSpeed)
    const bowFreq = 600 + spdNorm * 1200 + swellWave * 140;
    const bowVol = 0.006 + spdNorm * spdNorm * 0.095;
    this._bowBP.frequency.setTargetAtTime(bowFreq, now, 0.14);
    this._bowGain.gain.setTargetAtTime(bowVol, now, 0.16);

    // Periodic hull-slap splash thumps scaled dynamically by shipSpeed
    if (absSpd > 2.8) {
      this._splashTimer -= dt * (0.65 + spdNorm * 1.45);
      if (this._splashTimer <= 0) {
        this._splashTimer = 1.6 + Math.random() * 1.8;
        this._playHullSplashThump(spdNorm);
      }
    }
  }

  _playHullSplashThump(spdNorm) {
    const now = this.ctx.currentTime;
    // Wet foam burst
    const src = this.ctx.createBufferSource();
    src.buffer = this.brownBuffer;
    const bp = this.ctx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.frequency.setValueAtTime(220 + spdNorm * 320, now);
    bp.Q.setValueAtTime(0.9, now);
    const g = this.ctx.createGain();
    g.gain.setValueAtTime(0.0001, now);
    g.gain.linearRampToValueAtTime(0.11 + spdNorm * 0.18, now + 0.035);
    g.gain.exponentialRampToValueAtTime(0.0001, now + 0.42);
    src.connect(bp);
    bp.connect(g);
    g.connect(this.compressor);
    src.start(now, Math.random() * 1.2);
    src.stop(now + 0.46);

    // Low wooden bow thump
    const thud = this.ctx.createOscillator();
    thud.type = 'sine';
    thud.frequency.setValueAtTime(88 + spdNorm * 24, now);
    thud.frequency.exponentialRampToValueAtTime(34, now + 0.22);
    const tg = this.ctx.createGain();
    tg.gain.setValueAtTime(0.0001, now);
    tg.gain.linearRampToValueAtTime(0.08 + spdNorm * 0.12, now + 0.015);
    tg.gain.exponentialRampToValueAtTime(0.0001, now + 0.24);
    thud.connect(tg);
    tg.connect(this.compressor);
    thud.start(now);
    thud.stop(now + 0.28);
  }

  /**
   * Synthesizes heavy wood-on-stone crunch when ship hull scrapes rocky cliffs.
   */
  playRockCrunch(impactSpeed = 6) {
    if (!this.ctx || !this.compressor || !this.whiteBuffer) return;
    if (this.ctx.state !== 'running') this.ctx.resume().catch(() => {});
    const now = this.ctx.currentTime;
    const scale = THREE.MathUtils.clamp(impactSpeed / 14, 0.35, 1.0);

    // Splintering wood crack
    const crack = this.ctx.createBufferSource();
    crack.buffer = this.whiteBuffer;
    const cBP = this.ctx.createBiquadFilter();
    cBP.type = 'bandpass';
    cBP.frequency.setValueAtTime(680, now);
    cBP.frequency.exponentialRampToValueAtTime(190, now + 0.34);
    cBP.Q.setValueAtTime(1.1, now);
    const cGain = this.ctx.createGain();
    cGain.gain.setValueAtTime(0.0001, now);
    cGain.gain.linearRampToValueAtTime(0.68 * scale, now + 0.012);
    cGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.38);
    crack.connect(cBP);
    cBP.connect(cGain);
    cGain.connect(this.compressor);
    crack.start(now, Math.random() * 0.8);
    crack.stop(now + 0.42);

    // Grinding rock bass scrape
    const grind = this.ctx.createBufferSource();
    grind.buffer = this.brownBuffer;
    const gLP = this.ctx.createBiquadFilter();
    gLP.type = 'lowpass';
    gLP.frequency.setValueAtTime(160, now);
    gLP.frequency.exponentialRampToValueAtTime(52, now + 0.65);
    const gGain = this.ctx.createGain();
    gGain.gain.setValueAtTime(0.0001, now);
    gGain.gain.linearRampToValueAtTime(0.85 * scale, now + 0.025);
    gGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.68);
    grind.connect(gLP);
    gLP.connect(gGain);
    gGain.connect(this.compressor);
    grind.start(now, Math.random() * 0.8);
    grind.stop(now + 0.72);
  }

  unlock() {
    return this.initAutoplay();
  }

  _createNoiseBuffers() {
    const sr = this.ctx.sampleRate;
    const len = Math.floor(sr * 6.8);

    const white = this.ctx.createBuffer(1, len, sr);
    const wData = white.getChannelData(0);

    const brown = this.ctx.createBuffer(1, len, sr);
    const bData = brown.getChannelData(0);

    const rolling = this.ctx.createBuffer(1, len, sr);
    const rData = rolling.getChannelData(0);

    // Slow multi-octave organic modulation so cloud echoes grumble & swell naturally
    let br = 0;
    let b0 = 0, b1 = 0, b2 = 0;
    for (let i = 0; i < len; i++) {
      const t = i / sr;
      const wn = Math.random() * 2 - 1;
      wData[i] = wn;

      br = (br + 0.032 * wn) / 1.032;
      bData[i] = Math.max(-1, Math.min(1, br * 3.8));

      b0 = 0.997 * b0 + wn * 0.029;
      b1 = 0.985 * b1 + wn * 0.032;
      b2 = 0.950 * b2 + wn * 0.048;
      const pink = b0 + b1 + b2 + wn * 0.02;

      const mod =
        0.58 +
        0.24 * Math.sin(t * 7.3 + Math.sin(t * 1.9) * 2.1) +
        0.18 * Math.sin(t * 13.7 + Math.cos(t * 3.4) * 1.6);
      rData[i] = Math.max(-1, Math.min(1, (pink * 0.65 + br * 2.9) * mod));
    }

    this.whiteBuffer = white;
    this.brownBuffer = brown;
    this.rollingBuffer = rolling;
  }

  /**
   * @param {number} pan - Stereo bolt azimuth (-1 left .. +1 right).
   * @param {number} distanceMeters - Strike distance from the ship.
   */
  play(pan = 0, distanceMeters = 55) {
    if (!this.enabled || !this.ctx || !this.compressor || !this.whiteBuffer) return;
    if (this.ctx.state !== 'running') {
      this.ctx.resume().catch(() => {});
    }

    const isNear = distanceMeters < 82;
    const delay = isNear
      ? 0.04 + (distanceMeters / 82) * 0.14
      : 0.5 + Math.min((distanceMeters - 82) / 110, 1.0) * 0.9;
    const gainScale = THREE.MathUtils.clamp(1.12 - distanceMeters / 260, 0.52, 1.05);
    const crackScale = isNear ? 1.0 : 0.42;
    const baseNow = this.ctx.currentTime + delay;

    // Master bolt panner routed through DynamicsCompressorNode
    const boltBus = this.ctx.createGain();
    boltBus.gain.setValueAtTime(0.95 * gainScale, baseNow);
    const boltPan = this.ctx.createStereoPanner();
    boltPan.pan.setValueAtTime(THREE.MathUtils.clamp(pan, -0.85, 0.85), baseNow);
    boltBus.connect(boltPan);
    boltPan.connect(this.compressor);

    // ── Layer 1: Supersonic Electrical Tear / Crack (micro-stutters: 0ms, 35ms, 85ms) ──
    const stutters = [
      { off: 0.0, peak: 0.82, dur: 0.075, f0: 1400, f1: 720 },
      { off: 0.035, peak: 0.95, dur: 0.095, f0: 1320, f1: 560 },
      { off: 0.085, peak: 0.68, dur: 0.095, f0: 1100, f1: 450 },
    ];
    for (const s of stutters) {
      const start = baseNow + s.off;
      const src = this.ctx.createBufferSource();
      src.buffer = this.whiteBuffer;

      const bp = this.ctx.createBiquadFilter();
      bp.type = 'bandpass';
      bp.frequency.setValueAtTime(s.f0, start);
      bp.frequency.exponentialRampToValueAtTime(s.f1, start + s.dur);
      bp.Q.setValueAtTime(1.4, start);

      const g = this.ctx.createGain();
      g.gain.setValueAtTime(0.0001, start);
      g.gain.linearRampToValueAtTime(s.peak * crackScale, start + 0.005);
      g.gain.exponentialRampToValueAtTime(0.0001, start + s.dur);

      src.connect(bp);
      bp.connect(g);
      g.connect(boltBus);
      src.start(start, Math.random() * 1.5);
      src.stop(start + s.dur + 0.03);
    }

    // ── Layer 2: Pressure Shockwave Punch (70–160Hz brown noise + 95->32Hz sine thud, 450ms) ──
    const punchSrc = this.ctx.createBufferSource();
    punchSrc.buffer = this.brownBuffer;
    const punchBP = this.ctx.createBiquadFilter();
    punchBP.type = 'bandpass';
    punchBP.frequency.setValueAtTime(160, baseNow);
    punchBP.frequency.exponentialRampToValueAtTime(70, baseNow + 0.45);
    punchBP.Q.setValueAtTime(0.95, baseNow);
    const punchGain = this.ctx.createGain();
    punchGain.gain.setValueAtTime(0.0001, baseNow);
    punchGain.gain.linearRampToValueAtTime(1.0 * (isNear ? 1.0 : 0.65), baseNow + 0.022);
    punchGain.gain.exponentialRampToValueAtTime(0.0001, baseNow + 0.45);
    punchSrc.connect(punchBP);
    punchBP.connect(punchGain);
    punchGain.connect(boltBus);
    punchSrc.start(baseNow, Math.random() * 0.8);
    punchSrc.stop(baseNow + 0.5);

    const thudOsc = this.ctx.createOscillator();
    thudOsc.type = 'sine';
    thudOsc.frequency.setValueAtTime(95, baseNow);
    thudOsc.frequency.exponentialRampToValueAtTime(32, baseNow + 0.45);
    const thudGain = this.ctx.createGain();
    thudGain.gain.setValueAtTime(0.0001, baseNow);
    thudGain.gain.linearRampToValueAtTime(0.62 * (isNear ? 1.0 : 0.6), baseNow + 0.018);
    thudGain.gain.exponentialRampToValueAtTime(0.0001, baseNow + 0.46);
    thudOsc.connect(thudGain);
    thudGain.connect(boltBus);
    thudOsc.start(baseNow);
    thudOsc.stop(baseNow + 0.5);

    // ── Layer 3: Cascading Cloud-to-Cloud Rolling Echoes (4–6 bursts, 0.25s..2.4s) ──
    const echoCount = 4 + Math.floor(Math.random() * 3);
    for (let i = 0; i < echoCount; i++) {
      const frac = i / Math.max(1, echoCount - 1);
      const echoDelay = 0.25 + frac * 1.95 + Math.random() * 0.2;
      const start = baseNow + echoDelay;
      const dur = 1.15 + Math.random() * 1.15;

      const src = this.ctx.createBufferSource();
      src.buffer = this.rollingBuffer;

      const lp = this.ctx.createBiquadFilter();
      lp.type = 'lowpass';
      const startFreq = 380 - frac * 110 + Math.random() * 45;
      lp.frequency.setValueAtTime(startFreq, start);
      lp.frequency.exponentialRampToValueAtTime(95, start + dur);
      lp.Q.setValueAtTime(0.75, start);

      const g = this.ctx.createGain();
      const peak = (0.72 - frac * 0.28) * (0.8 + Math.random() * 0.35);
      g.gain.setValueAtTime(0.0001, start);
      g.gain.linearRampToValueAtTime(peak, start + 0.14 + Math.random() * 0.12);
      g.gain.exponentialRampToValueAtTime(peak * 0.42, start + dur * 0.52);
      g.gain.exponentialRampToValueAtTime(0.0001, start + dur);

      const echoPan = this.ctx.createStereoPanner();
      echoPan.pan.setValueAtTime(THREE.MathUtils.clamp(pan * 0.5 + (Math.random() * 2 - 1) * 0.65, -0.9, 0.9), start);

      src.connect(lp);
      lp.connect(g);
      g.connect(echoPan);
      echoPan.connect(this.compressor);
      src.start(start, Math.random() * 2.0);
      src.stop(start + dur + 0.1);
    }

    // ── Layer 4: Deep Sub-Bass Horizon Rumble (30–75Hz brown noise, 4.5–6.0s tail) ──
    const tailDur = 4.5 + Math.random() * 1.5;
    const subSrc = this.ctx.createBufferSource();
    subSrc.buffer = this.brownBuffer;
    const subLP = this.ctx.createBiquadFilter();
    subLP.type = 'lowpass';
    subLP.frequency.setValueAtTime(75, baseNow);
    subLP.frequency.exponentialRampToValueAtTime(30, baseNow + tailDur);
    subLP.Q.setValueAtTime(0.65, baseNow);
    const subGain = this.ctx.createGain();
    subGain.gain.setValueAtTime(0.0001, baseNow);
    subGain.gain.linearRampToValueAtTime(0.88 * gainScale, baseNow + 0.16);
    subGain.gain.exponentialRampToValueAtTime(0.32 * gainScale, baseNow + tailDur * 0.42);
    subGain.gain.exponentialRampToValueAtTime(0.0001, baseNow + tailDur);
    subSrc.connect(subLP);
    subLP.connect(subGain);
    subGain.connect(boltBus);
    subSrc.start(baseNow, Math.random() * 0.5);
    subSrc.stop(baseNow + tailDur + 0.1);
  }
}

/**
 * Recursive midpoint-displacement 3D lightning polyline generator.
 */
function subdivideBolt(start, end, depth, maxOffset) {
  let pts = [start.clone(), end.clone()];
  let offset = maxOffset;
  for (let d = 0; d < depth; d++) {
    const next = [pts[0]];
    for (let i = 0; i < pts.length - 1; i++) {
      const a = pts[i];
      const b = pts[i + 1];
      const mid = new THREE.Vector3().lerpVectors(a, b, 0.5);
      // Slight lateral jaggedness perpendicular to drop direction
      mid.x += (Math.random() - 0.5) * offset * 2.0;
      mid.z += (Math.random() - 0.5) * offset * 2.0;
      mid.y += (Math.random() - 0.5) * offset * 0.35;
      next.push(mid, b);
    }
    pts = next;
    offset *= 0.52;
  }
  return pts;
}

/**
 * Adds crossed 3D ribbon quads along a polyline so bolt thickness stays
 * crisp on WebGPU (where lineWidth is fixed at 1px).
 */
function appendRibbon(target, pts, baseWidth, taperFactor = 0.4) {
  const { positions, uvs, indices } = target;
  let vOff = target.vOff;

  for (let i = 0; i < pts.length - 1; i++) {
    const a = pts[i];
    const b = pts[i + 1];
    const t = i / (pts.length - 1);
    const w = baseWidth * (1.0 - t * taperFactor);

    for (const axis of [new THREE.Vector3(1, 0, 0), new THREE.Vector3(0, 0, 1)]) {
      const ox = axis.x * w;
      const oy = axis.y * w;
      const oz = axis.z * w;
      positions.push(
        a.x - ox, a.y - oy, a.z - oz,
        a.x + ox, a.y + oy, a.z + oz,
        b.x - ox, b.y - oy, b.z - oz,
        b.x + ox, b.y + oy, b.z + oz
      );
      uvs.push(0, 0, 1, 0, 0, 1, 1, 1);
      indices.push(vOff, vOff + 1, vOff + 2, vOff + 1, vOff + 3, vOff + 2);
      vOff += 4;
    }
  }
  target.vOff = vOff;
}

/**
 * Builds paired core (#e6f3ff) and wider electric halo (#5ea8ff) geometries
 * with a main recursive midpoint-displacement trunk and 3–5 forked branches.
 */
function buildBranchingBoltGeometries(start, end) {
  const coreBuf = { positions: [], uvs: [], indices: [], vOff: 0 };
  const haloBuf = { positions: [], uvs: [], indices: [], vOff: 0 };

  const mainPts = subdivideBolt(start, end, 5, 11.5);
  appendRibbon(coreBuf, mainPts, 0.34, 0.32);
  appendRibbon(haloBuf, mainPts, 1.35, 0.25);

  const branchCount = 3 + Math.floor(Math.random() * 3); // 3–5 secondary forked branches
  for (let b = 0; b < branchCount; b++) {
    const forkIdx = 3 + Math.floor(Math.random() * (mainPts.length - 10));
    const forkStart = mainPts[forkIdx].clone();
    const angle = Math.random() * Math.PI * 2;
    const horizSpan = 16 + Math.random() * 24;
    const drop = 20 + Math.random() * 34;
    const forkEnd = new THREE.Vector3(
      forkStart.x + Math.cos(angle) * horizSpan,
      Math.max(4, forkStart.y - drop),
      forkStart.z + Math.sin(angle) * horizSpan
    );

    const bPts = subdivideBolt(forkStart, forkEnd, 4, 6.2);
    appendRibbon(coreBuf, bPts, 0.16, 0.55);
    appendRibbon(haloBuf, bPts, 0.68, 0.45);

    // Optional tertiary fork off larger branches
    if (b < 2 && bPts.length > 6) {
      const subStart = bPts[4].clone();
      const subAngle = angle + (Math.random() > 0.5 ? 0.65 : -0.65);
      const subEnd = new THREE.Vector3(
        subStart.x + Math.cos(subAngle) * (8 + Math.random() * 10),
        Math.max(5, subStart.y - (10 + Math.random() * 14)),
        subStart.z + Math.sin(subAngle) * (8 + Math.random() * 10)
      );
      const sPts = subdivideBolt(subStart, subEnd, 3, 2.8);
      appendRibbon(coreBuf, sPts, 0.09, 0.6);
      appendRibbon(haloBuf, sPts, 0.38, 0.55);
    }
  }

  const toGeo = (buf) => {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(buf.positions, 3));
    g.setAttribute('uv', new THREE.Float32BufferAttribute(buf.uvs, 2));
    g.setIndex(buf.indices);
    return g;
  };

  return { coreGeo: toGeo(coreBuf), haloGeo: toGeo(haloBuf) };
}

/**
 * Phases 2 & 3 storm system:
 *  - Depth-layered 14,000-streak film rain (~17° tilt, opacity 0.07–0.24)
 *  - Recursive multi-branching core + halo lightning bolts with authentic
 *    multi-stroke restrike timing (initial -> 60ms pause -> main strike -> 90ms flicker)
 *  - Ring-free 3-part physical ocean strike explosion:
 *      (a) 1,000-particle ballistic water geyser (vy 15..26, gravity -24 m/s²)
 *      (b) 28 soft radial atomized sea-spray mist plume billboard sprites
 *      (c) Impact Flash PointLight (0x99ccff, intensity 40, distance 75, 200ms decay)
 *  - Multi-layered distance-delayed Web Audio thunder
 */
export function createStorm(scene, env) {
  const identity = new THREE.Matrix4();
  const uTime = uniform(0);
  const uCameraPos = uniform(new THREE.Vector3());
  const uRainFlash = uniform(0);
  const uLantern0 = uniform(new THREE.Vector3(0, 6, 12));
  const uLantern1 = uniform(new THREE.Vector3(2.6, 8.5, 0.2));
  const uLantern2 = uniform(new THREE.Vector3(0, 13, -16));

  // ── 14,000 Depth-Layered Film Rain (~17° tilt: sin/tan(17°) ≈ 0.3057) ──
  const rainGeo = new THREE.PlaneGeometry(1, 1);
  const seedX = hash(instanceIndex.add(uint(101)));
  const seedY = hash(instanceIndex.add(uint(4099)));
  const seedZ = hash(instanceIndex.add(uint(8191)));
  const seedW = hash(instanceIndex.add(uint(12289)));
  const seedLayer = hash(instanceIndex.add(uint(16381)));

  const isFar = seedLayer.greaterThan(0.66);
  const isNear = seedLayer.lessThan(0.30);

  // Near/mid/far box dimensions & opacities (0.07 distant mist -> 0.14 mid -> 0.24 foreground)
  const layerSpan = select(isNear, float(68.0), select(isFar, float(185.0), float(122.0)));
  const layerHeight = select(isNear, float(50.0), select(isFar, float(92.0), float(72.0)));
  const baseLayerAlpha = select(isNear, float(0.24), select(isFar, float(0.07), float(0.14)));

  const boxSize = vec3(layerSpan, layerHeight, layerSpan);
  // Exact ~17-degree wind slant
  const fallDir = normalize(vec3(-0.292, -0.956, -0.095));
  const fallSpeed = mix(float(28.0), float(52.0), seedW).mul(select(isFar, float(0.75), float(1.0)));

  const baseSeed = vec3(seedX, seedY, seedZ);
  const wrapped = fract(
    baseSeed.add(fallDir.mul(fallSpeed).mul(uTime).sub(uCameraPos).div(boxSize))
  ).sub(0.5);
  const dropCenter = uCameraPos.add(wrapped.mul(boxSize));

  const toCam = normalize(cameraPosition.sub(dropCenter));
  const sideDir = normalize(cross(fallDir, toCam).add(vec3(0.0001, 0.0, 0.0001)));
  const dropWidth = mix(float(0.014), float(0.028), seedW).mul(select(isFar, float(1.35), float(1.0)));
  const dropLength = mix(float(1.65), float(3.25), seedW);

  const rainVertexPos = dropCenter
    .add(sideDir.mul(positionLocal.x.mul(dropWidth)))
    .add(fallDir.mul(positionLocal.y.mul(dropLength)));

  const lProx = (lPos) => {
    const d = length(dropCenter.sub(lPos));
    return float(1.0).sub(smoothstep(float(2.0), float(20.0), d));
  };
  const warmGlow = max(max(lProx(uLantern0), lProx(uLantern1)), lProx(uLantern2));

  const rainUV = uv();
  const across = abs(rainUV.x.sub(0.5)).mul(2.0);
  const streakMask = pow(float(1.0).sub(across).clamp(0.0001, 1.0), float(1.9))
    .mul(smoothstep(float(0.0), float(0.22), rainUV.y))
    .mul(float(1.0).sub(smoothstep(float(0.45), float(1.0), rainUV.y)));

  const rainCool = mix(color(0x88a8c4), color(0xdaf0ff), uRainFlash);
  const rainColor = mix(rainCool, color(0xff9c42), warmGlow.mul(0.9));
  const rainAlpha = streakMask.mul(
    baseLayerAlpha.add(uRainFlash.mul(0.26)).add(warmGlow.mul(0.20))
  );

  const rainMat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    fog: false,
  });
  rainMat.positionNode = rainVertexPos;
  rainMat.fragmentNode = vec4(rainColor, rainAlpha);

  const rainMesh = new THREE.InstancedMesh(rainGeo, rainMat, RAIN_COUNT);
  rainMesh.name = 'DepthLayeredFilmRain';
  rainMesh.frustumCulled = false;
  for (let i = 0; i < RAIN_COUNT; i++) rainMesh.setMatrixAt(i, identity);
  rainMesh.instanceMatrix.needsUpdate = true;
  scene.add(rainMesh);

  // ── Multi-Branching Lightning Core (#e6f3ff) + Electric Halo (#5ea8ff) ──
  const lightningLight = new THREE.DirectionalLight(0xbce0ff, 0);
  lightningLight.position.set(-40, 86, -75);
  lightningLight.castShadow = false;
  scene.add(lightningLight);

  const uBoltOpacity = uniform(0);
  const boltCoreMat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    fog: false,
  });
  boltCoreMat.fragmentNode = vec4(vec3(3.6, 4.4, 6.2), uBoltOpacity); // HDR #e6f3ff

  const boltHaloMat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
    fog: false,
  });
  boltHaloMat.fragmentNode = vec4(vec3(0.55, 1.35, 2.7), uBoltOpacity.mul(0.36)); // soft #5ea8ff glow

  const boltCoreMesh = new THREE.Mesh(new THREE.BufferGeometry(), boltCoreMat);
  boltCoreMesh.name = 'LightningCore';
  boltCoreMesh.visible = false;
  boltCoreMesh.frustumCulled = false;
  boltCoreMesh.renderOrder = 7;

  const boltHaloMesh = new THREE.Mesh(new THREE.BufferGeometry(), boltHaloMat);
  boltHaloMesh.name = 'LightningHalo';
  boltHaloMesh.visible = false;
  boltHaloMesh.frustumCulled = false;
  boltHaloMesh.renderOrder = 6;
  scene.add(boltHaloMesh, boltCoreMesh);

  // ── Impact Flash PointLight (0x99ccff, intensity 40, distance 75, 200ms decay) ──
  const impactLight = new THREE.PointLight(0x99ccff, 0, 75, 1.6);
  impactLight.position.set(0, 2.0, -1000);
  scene.add(impactLight);

  // Thunder audio & multi-stroke flicker scheduler
  const thunderAudio = new ThunderAudio();
  const flashFogColor = new THREE.Color(0x647b92);
  const workingFogColor = new THREE.Color();
  const strikePos = new THREE.Vector3(0, 0, -1000);
  const camForward = new THREE.Vector3();

  // First dramatic ocean strike happens quickly (~2.8s), then every 6–12 seconds
  let nextStrikeIn = 2.8;
  let strikeAge = 10.0;
  let strikePeak = 1.0;
  let currentLightningStrength = 0;
  let splashTriggered = false;
  let latestElapsedTime = 0;

  /**
   * Authentic multi-stroke restrike flicker sequence:
   *  0.000–0.045s: initial flash
   *  0.045–0.105s: 60ms dark pause
   *  0.105–0.210s: intense main bolt + 4-stage liquid splash
   *  0.210–0.270s: short dip
   *  0.270–0.360s: 90ms secondary restrike flicker
   */
  function evaluateMultiStroke(t) {
    if (t < 0 || t > 0.48) return 0;
    if (t < 0.045) return (0.72 * Math.sin((t / 0.045) * Math.PI)) * strikePeak;
    if (t < MAIN_BOLT_IMPACT_TIME) return 0.03 * strikePeak; // 60ms dark pause
    if (t < 0.21) {
      const u = (t - MAIN_BOLT_IMPACT_TIME) / 0.105;
      return (1.28 * Math.exp(-u * 1.45)) * strikePeak;
    }
    if (t < 0.27) return 0.10 * strikePeak;
    if (t < 0.36) {
      const u = (t - 0.27) / 0.09;
      return (0.90 * Math.sin(u * Math.PI)) * strikePeak; // 90ms secondary flicker
    }
    const tail = (t - 0.36) / 0.12;
    return 0.26 * Math.exp(-tail * 3.0) * strikePeak;
  }

  function triggerLightning(force = false, shipPos = null, cameraDir = null) {
    if (strikeAge < 0.65 && !force) return;

    strikeAge = 0;
    splashTriggered = false;
    strikePeak = 0.92 + Math.random() * 0.28;
    nextStrikeIn = 6 + Math.random() * 6;

    const anchorX = shipPos ? shipPos.x : 0;
    const anchorZ = shipPos ? shipPos.z : 0;
    const baseAngle = cameraDir ? Math.atan2(cameraDir.z, cameraDir.x) : -Math.PI * 0.65;
    const spreadAngle = baseAngle + (Math.random() - 0.5) * 1.4;
    const dist = 50 + Math.random() * 64;

    const sx = anchorX + Math.cos(spreadAngle) * dist;
    const sz = anchorZ + Math.sin(spreadAngle) * dist;
    const waveY = getWaveHeightAt(sx, sz, latestElapsedTime);
    strikePos.set(sx, waveY, sz);

    const startCloud = new THREE.Vector3(
      sx + (Math.random() - 0.5) * 28,
      105 + Math.random() * 20,
      sz + (Math.random() - 0.5) * 28
    );

    boltCoreMesh.geometry.dispose();
    boltHaloMesh.geometry.dispose();
    const { coreGeo, haloGeo } = buildBranchingBoltGeometries(startCloud, strikePos);
    boltCoreMesh.geometry = coreGeo;
    boltHaloMesh.geometry = haloGeo;
    boltCoreMesh.visible = true;
    boltHaloMesh.visible = true;

    lightningLight.position.set(sx, 92, sz);
    impactLight.position.set(sx, waveY + 2.0, sz);

    const pan = Math.sin(spreadAngle - baseAngle) * 0.72;
    thunderAudio.play(pan, dist);
  }

  return {
    rainMesh,
    boltCoreMesh,
    boltHaloMesh,
    lightningLight,
    impactLight,
    audioCtx: thunderAudio.ctx,
    masterCompressor: thunderAudio.compressor,
    unlockAudio: () => thunderAudio.unlock(),
    playRockCrunch: (impactSpeed) => thunderAudio.playRockCrunch(impactSpeed),
    triggerLightning: (force, shipPos, camera) => {
      if (camera) camera.getWorldDirection(camForward);
      triggerLightning(force, shipPos, camera ? camForward : null);
    },
    getLightningStrength: () => currentLightningStrength,
    getLightningPosition: () => lightningLight.position,
    isAudioEnabled: () => thunderAudio.enabled,
    update(elapsedTime, delta, camera, shipPos = null, lanternPositions = null, shipSpeed = 0) {
      latestElapsedTime = elapsedTime;
      uTime.value = elapsedTime;
      uCameraPos.value.copy(camera.position);
      thunderAudio.updateWaterAudio(shipSpeed, delta, elapsedTime);

      if (lanternPositions && lanternPositions.length >= 3) {
        uLantern0.value.copy(lanternPositions[0]);
        uLantern1.value.copy(lanternPositions[1]);
        uLantern2.value.copy(lanternPositions[2]);
      }

      nextStrikeIn -= delta;
      if (nextStrikeIn <= 0) {
        camera.getWorldDirection(camForward);
        triggerLightning(false, shipPos, camForward);
      }

      if (strikeAge < 5.0) {
        strikeAge += delta;
        currentLightningStrength = evaluateMultiStroke(strikeAge);
        uBoltOpacity.value = currentLightningStrength;

        // Trigger shared 4-stage liquid ocean splash precisely on main bolt impact
        if (strikeAge >= MAIN_BOLT_IMPACT_TIME) {
          const postImpact = strikeAge - MAIN_BOLT_IMPACT_TIME;
          if (!splashTriggered) {
            splashTriggered = true;
            const liveY = getWaveHeightAt(strikePos.x, strikePos.z, elapsedTime);
            strikePos.y = liveY;
            impactLight.position.set(strikePos.x, liveY + 2.0, strikePos.z);
            spawnOceanSplash(scene, strikePos, 1.35, 0x99ccff);
          }

          // Bright 200ms impact flash PointLight illuminating water crown & waves
          impactLight.intensity = postImpact < 0.24 ? 40.0 * Math.exp(-postImpact / 0.08) : 0;
        } else {
          impactLight.intensity = 0;
        }

        if (currentLightningStrength < 0.015) {
          boltCoreMesh.visible = false;
          boltHaloMesh.visible = false;
        }
      } else {
        currentLightningStrength = 0;
        uBoltOpacity.value = 0;
        impactLight.intensity = 0;
        boltCoreMesh.visible = false;
        boltHaloMesh.visible = false;
      }

      const clampedFlash = Math.min(1, currentLightningStrength);
      uRainFlash.value = clampedFlash;
      lightningLight.color.setHex(0xd8ecff);
      lightningLight.intensity = currentLightningStrength * 22.0;
      scene.environmentIntensity = env.baseEnvIntensity + currentLightningStrength * 0.85;

      workingFogColor.copy(env.baseFogColor).lerp(flashFogColor, clampedFlash * 0.58);
      env.fog.color.copy(workingFogColor);
    },
  };
}
