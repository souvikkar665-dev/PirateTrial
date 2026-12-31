import * as THREE from 'three/webgpu';
import {
  abs,
  cameraPosition,
  clamp,
  color,
  cos,
  dot,
  float,
  length,
  max,
  min,
  mix,
  mx_noise_float,
  normalize,
  normalLocal,
  normalWorldGeometry,
  positionLocal,
  positionWorld,
  pow,
  sin,
  smoothstep,
  texture,
  transformNormalToView,
  uniform,
  uv,
  varying,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { safeLoadAsset } from './safeLoad.js';

const SCROLL_W = 2.58;
const SCROLL_H = 1.94;
const INNER_HALF_X = SCROLL_W * 0.43; // Keeps all islands clear of left/right wooden rollers & rim
const INNER_HALF_Z = SCROLL_H * 0.37; // Keeps bottom/top peaks safely inside torn parchment frame!
const DEFAULT_WORLD_FIT_HALF = 960;
const ISLAND_Y_RELIEF = 1.32; // Subtle crisp tabletop height relief on miniature copies ONLY (live world untouched)
const SCROLL_DIST = 3.22; // Safely inside OrbitControls minDistance (10m) -> zero mast clipping
const MIN_TILT_DEG = 60;
const MAX_TILT_DEG = 70;
const DEFAULT_TILT_DEG = 65; // Clamped 60°-70° front-top perspective
const UNROLL_SPEED = 2.15;
const MINI_SYNC_INTERVAL_SEC = 1 / 30; // Predictable 30 Hz cadence on Intel UHD while open

const TEX_BASE = './assets/map-scroll';
const ISLAND_DISPLAY_NAMES = {
  HarborCoveIsland: 'Skull Island',
  NorthEastBasaltIsle: 'NE Basalt Isle',
  NorthWestTempestAtoll: 'NW Tempest Atoll',
  SouthEastCragIsle: 'SE Crag Isle',
  SouthWestStormReach: 'SW Storm Reach',
};

function makeFallbackTex(r, g, b, isSRGB = false) {
  const tex = new THREE.DataTexture(new Uint8Array([r, g, b, 255]), 1, 1, THREE.RGBAFormat);
  tex.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.needsUpdate = true;
  return tex;
}

function configureMapTex(tex, { isSRGB = false, repeatX = 1, repeatY = 1, rotation = 0 } = {}) {
  if (!tex) return null;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.repeat.set(repeatX, repeatY);
  if (rotation !== 0) {
    tex.center.set(0.5, 0.5);
    tex.rotation = rotation;
  }
  // Strict color-space lock: sRGB on albedo/ink/parchment; linear on AO/ARM/normal/rough/mask
  tex.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  return tex;
}

/** Procedural linear deckled torn-edge alpha mask (R = alpha, G = edge frame strip, B = scorch). */
function createTornEdgeMaskTexture() {
  const w = 512;
  const h = 384;
  const c = document.createElement('canvas');
  c.width = w;
  c.height = h;
  const ctx = c.getContext('2d');
  const img = ctx.createImageData(w, h);
  const data = img.data;

  const hash = (x, y) => {
    const s = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
    return s - Math.floor(s);
  };
  const vnoise = (x, y) => {
    const ix = Math.floor(x);
    const iy = Math.floor(y);
    const fx = x - ix;
    const fy = y - iy;
    const u = fx * fx * (3 - 2 * fx);
    const v = fy * fy * (3 - 2 * fy);
    return (hash(ix, iy) * (1 - u) + hash(ix + 1, iy) * u) * (1 - v)
      + (hash(ix, iy + 1) * (1 - u) + hash(ix + 1, iy + 1) * u) * v;
  };
  const fbm = (x, y) =>
    vnoise(x, y) * 0.55 + vnoise(x * 2.1, y * 2.1) * 0.28 + vnoise(x * 4.3, y * 4.3) * 0.17;

  for (let y = 0; y < h; y++) {
    const ny = y / (h - 1);
    for (let x = 0; x < w; x++) {
      const nx = x / (w - 1);
      const edgeTop = ny;
      const edgeBot = 1 - ny;
      const edgeSide = Math.min(nx, 1 - nx);
      const tearN = fbm(nx * 14.5, ny * 11.0);
      const fiberN = fbm(nx * 38.0 + 3.1, ny * 26.0 - 1.7);
      const cornerDist = Math.min(
        Math.hypot(nx, ny),
        Math.hypot(1 - nx, ny),
        Math.hypot(nx, 1 - ny),
        Math.hypot(1 - nx, 1 - ny)
      );
      const cornerChip = Math.max(0, 0.11 - cornerDist) * (0.62 + tearN * 0.72);
      const tearDepth = 0.016 + tearN * 0.042 + fiberN * 0.012 + cornerChip;
      const tbMask = Math.min(edgeTop, edgeBot) - tearDepth;
      const sideMask = edgeSide - (0.003 + tearN * 0.007);
      // Soft feathered edge transition (blends worn parchment fibers into stormy backdrop)
      const alpha = Math.max(0, Math.min(1, Math.min(tbMask * 26.0, sideMask * 95.0)));
      // Thin antique parchment rim band ONLY around outer edges (interior = live dark stormy FFT sea!)
      const frameDist = Math.min(Math.min(edgeTop, edgeBot) * 1.0, edgeSide * 1.25);
      const borderAmt = Math.max(0, Math.min(1, 1 - (frameDist - 0.042 - tearN * 0.022) / 0.042));
      const scorch = Math.max(0, Math.min(1, Math.min(edgeTop, edgeBot) / 0.15));
      const p = (y * w + x) * 4;
      data[p] = Math.round(alpha * 255);
      data[p + 1] = Math.round(borderAmt * 255);
      data[p + 2] = Math.round(scorch * 255);
      data[p + 3] = 255;
    }
  }
  ctx.putImageData(img, 0, 0);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.NoColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.needsUpdate = true;
  return tex;
}

/** Crisp standalone top-left antique brass-and-ink compass rose medallion (N/S/E/W unobstructed!). */
function createCompassMedallionTexture() {
  const S = 256;
  const c = document.createElement('canvas');
  c.width = S;
  c.height = S;
  const ctx = c.getContext('2d');
  const cx = S * 0.5;
  const cy = S * 0.5;

  ctx.clearRect(0, 0, S, S);

  // Dark weathered circular medallion plate
  const bg = ctx.createRadialGradient(cx - 10, cy - 12, 8, cx, cy, 118);
  bg.addColorStop(0.0, 'rgba(32, 24, 16, 0.96)');
  bg.addColorStop(0.75, 'rgba(18, 13, 9, 0.97)');
  bg.addColorStop(1.0, 'rgba(10, 7, 5, 0.98)');
  ctx.beginPath();
  ctx.arc(cx, cy, 116, 0, Math.PI * 2);
  ctx.fillStyle = bg;
  ctx.fill();

  // Outer antique brass bezel ring + fine degree ticks
  ctx.lineWidth = 5;
  ctx.strokeStyle = '#b98f40';
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(cx, cy, 108, 0, Math.PI * 2);
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = 'rgba(240, 206, 126, 0.65)';
  ctx.stroke();

  for (let deg = 0; deg < 360; deg += 15) {
    const r = (deg * Math.PI) / 180;
    const major = deg % 90 === 0;
    const med = deg % 45 === 0;
    const r1 = major ? 80 : med ? 90 : 98;
    const r2 = 107;
    ctx.beginPath();
    ctx.moveTo(cx + Math.sin(r) * r1, cy - Math.cos(r) * r1);
    ctx.lineTo(cx + Math.sin(r) * r2, cy - Math.cos(r) * r2);
    ctx.lineWidth = major ? 2.4 : 1.2;
    ctx.strokeStyle = major ? '#f5d684' : 'rgba(218, 184, 112, 0.52)';
    ctx.stroke();
  }

  // 8-point nautical star (bold crimson North needle!)
  for (let p = 0; p < 8; p++) {
    const ang = (p * Math.PI) / 4;
    const len = p % 2 === 0 ? 70 : 48;
    ctx.save();
    ctx.translate(cx, cy);
    ctx.rotate(ang);
    ctx.beginPath();
    ctx.moveTo(0, -len);
    ctx.lineTo(13, 0);
    ctx.lineTo(0, 0);
    ctx.closePath();
    ctx.fillStyle = p === 0 ? '#d93222' : '#9c7838';
    ctx.fill();
    ctx.beginPath();
    ctx.moveTo(0, -len);
    ctx.lineTo(-13, 0);
    ctx.lineTo(0, 0);
    ctx.closePath();
    ctx.fillStyle = p === 0 ? '#ff6a4c' : '#ebd08a';
    ctx.fill();
    ctx.restore();
  }

  ctx.beginPath();
  ctx.arc(cx, cy, 11, 0, Math.PI * 2);
  ctx.fillStyle = '#3b2814';
  ctx.fill();
  ctx.lineWidth = 2.2;
  ctx.strokeStyle = '#f2d27a';
  ctx.stroke();

  // Clear unobstructed N / E / S / W cardinal plaques with dark backing
  ctx.font = '800 30px Cinzel, Georgia, serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  const cards = [
    ['N', cx, cy - 86, '#ff7854'],
    ['S', cx, cy + 87, '#f8e0a2'],
    ['E', cx + 88, cy, '#f8e0a2'],
    ['W', cx - 88, cy, '#f8e0a2'],
  ];
  for (const [ch, lx, ly, col] of cards) {
    ctx.lineWidth = 5;
    ctx.strokeStyle = '#0d0906';
    ctx.strokeText(ch, lx, ly);
    ctx.fillStyle = col;
    ctx.fillText(ch, lx, ly);
  }

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 4;
  tex.needsUpdate = true;
  return tex;
}

/** Subtle shoreline-only SDF texture for crisp white contact foam around ALL islands (zero tan blobs!). */
function createLandMaskTexture(landGrid) {
  if (!landGrid?.sdf || !landGrid.gridRes) return makeFallbackTex(255, 0, 0, false);
  const res = landGrid.gridRes;
  const src = landGrid.sdf;
  const data = new Uint8Array(res * res * 4);
  for (let i = 0; i < res * res; i++) {
    const d = src[i];
    // R = normalized distance, G = tight shoreline foam ring around d ≈ 0..14m
    const norm = Math.max(0, Math.min(1, (d + 40) / 120));
    const shoreFoam = d >= -2 && d <= 22 ? Math.max(0, 1 - Math.abs(d - 5) / 16) : 0;
    const p = i * 4;
    data[p] = Math.round(norm * 255);
    data[p + 1] = Math.round(shoreFoam * 255);
    data[p + 2] = d <= 1.0 ? 255 : 0;
    data[p + 3] = 255;
  }
  const tex = new THREE.DataTexture(data, res, res, THREE.RGBAFormat);
  tex.colorSpace = THREE.NoColorSpace;
  tex.wrapS = THREE.ClampToEdgeWrapping;
  tex.wrapT = THREE.ClampToEdgeWrapping;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.generateMipmaps = false;
  tex.needsUpdate = true;
  return tex;
}

/** Stepped antique brass urn finial profile (textured with brass_vase_03_1k patina maps!). */
function createBrassFinialGeometry() {
  const pts = [
    new THREE.Vector2(0.0, 0.0),
    new THREE.Vector2(0.106, 0.0),
    new THREE.Vector2(0.114, 0.016),
    new THREE.Vector2(0.108, 0.028),
    new THREE.Vector2(0.086, 0.036),
    new THREE.Vector2(0.082, 0.052),
    new THREE.Vector2(0.098, 0.068),
    new THREE.Vector2(0.092, 0.084),
    new THREE.Vector2(0.054, 0.104),
    new THREE.Vector2(0.062, 0.122),
    new THREE.Vector2(0.048, 0.144),
    new THREE.Vector2(0.024, 0.166),
    new THREE.Vector2(0.012, 0.184),
    new THREE.Vector2(0.0, 0.194),
  ];
  return new THREE.LatheGeometry(pts, 24);
}

/**
 * High-presence procedural Web Audio scroll foley matched to BGM loudness (audio.volume = 1.0)
 * through a dedicated peak-limiting DynamicsCompressorNode so there is zero clipping.
 */
function createScrollFoley(audioCtx, masterCompressor, getAudioState) {
  let noiseBuf = null;
  let limiter = null;

  const ensureNodes = () => {
    if (!audioCtx) return false;
    if (!limiter && masterCompressor) {
      limiter = audioCtx.createDynamicsCompressor();
      limiter.threshold.setValueAtTime(-5, audioCtx.currentTime);
      limiter.knee.setValueAtTime(6, audioCtx.currentTime);
      limiter.ratio.setValueAtTime(14, audioCtx.currentTime);
      limiter.attack.setValueAtTime(0.002, audioCtx.currentTime);
      limiter.release.setValueAtTime(0.14, audioCtx.currentTime);
      limiter.connect(masterCompressor);
    }
    if (!noiseBuf) {
      const len = Math.floor(audioCtx.sampleRate * 0.75);
      noiseBuf = audioCtx.createBuffer(1, len, audioCtx.sampleRate);
      const ch = noiseBuf.getChannelData(0);
      let last = 0;
      for (let i = 0; i < len; i++) {
        const w = Math.random() * 2 - 1;
        last = (last + 0.05 * w) / 1.05;
        ch[i] = Math.max(-1, Math.min(1, w * 0.78 + last * 0.85));
      }
    }
    return Boolean(limiter && noiseBuf);
  };

  const getGainScale = () => {
    const st = getAudioState ? getAudioState() : null;
    if (st?.muted) return 0;
    const vol = typeof st?.volume === 'number' ? st.volume : 1.0;
    return Math.max(0, Math.min(1, vol));
  };

  const play = (isOpening) => {
    const gainScale = getGainScale();
    if (!audioCtx || !masterCompressor || gainScale <= 0.001) return;
    if (audioCtx.state !== 'running') audioCtx.resume().catch(() => {});
    if (!ensureNodes()) return;

    const now = audioCtx.currentTime;
    const bus = audioCtx.createGain();
    // Boosted to match BGM loudness cleanly behind peak limiter
    bus.gain.setValueAtTime(gainScale * (isOpening ? 1.55 : 1.25), now);
    bus.connect(limiter);

    // 1. Crisp parchment snap & rustle (upper-mid presence punches cleanly through music)
    const rustle = audioCtx.createBufferSource();
    rustle.buffer = noiseBuf;
    const bp = audioCtx.createBiquadFilter();
    bp.type = 'bandpass';
    bp.Q.setValueAtTime(1.0, now);
    bp.frequency.setValueAtTime(isOpening ? 2450 : 1450, now);
    bp.frequency.exponentialRampToValueAtTime(isOpening ? 1050 : 2800, now + (isOpening ? 0.34 : 0.22));
    const rGain = audioCtx.createGain();
    rGain.gain.setValueAtTime(0.001, now);
    rGain.gain.linearRampToValueAtTime(0.95, now + 0.032);
    rGain.gain.exponentialRampToValueAtTime(0.001, now + (isOpening ? 0.42 : 0.26));
    rustle.connect(bp);
    bp.connect(rGain);
    rGain.connect(bus);
    rustle.start(now);
    rustle.stop(now + 0.46);

    // 2. Old oak roller creak & tension (resonant stick-slip sweep)
    const creak = audioCtx.createBufferSource();
    creak.buffer = noiseBuf;
    const cb = audioCtx.createBiquadFilter();
    cb.type = 'bandpass';
    cb.Q.setValueAtTime(3.2, now);
    cb.frequency.setValueAtTime(isOpening ? 420 : 320, now);
    cb.frequency.exponentialRampToValueAtTime(isOpening ? 190 : 480, now + (isOpening ? 0.38 : 0.22));
    const cGain = audioCtx.createGain();
    cGain.gain.setValueAtTime(0.001, now);
    cGain.gain.linearRampToValueAtTime(0.88, now + 0.05);
    cGain.gain.linearRampToValueAtTime(0.45, now + 0.16);
    cGain.gain.exponentialRampToValueAtTime(0.001, now + (isOpening ? 0.44 : 0.24));
    creak.connect(cb);
    cb.connect(cGain);
    cGain.connect(bus);
    creak.start(now);
    creak.stop(now + 0.48);

    // 3. Weighted wooden roller & brass end-cap settle thud
    const t0 = now + (isOpening ? 0.28 : 0.14);
    const osc = audioCtx.createOscillator();
    osc.type = 'triangle';
    osc.frequency.setValueAtTime(isOpening ? 132 : 168, t0);
    osc.frequency.exponentialRampToValueAtTime(isOpening ? 48 : 68, t0 + 0.13);
    const sGain = audioCtx.createGain();
    sGain.gain.setValueAtTime(0.001, t0);
    sGain.gain.linearRampToValueAtTime(0.72, t0 + 0.01);
    sGain.gain.exponentialRampToValueAtTime(0.001, t0 + 0.16);
    osc.connect(sGain);
    sGain.connect(bus);
    osc.start(t0);
    osc.stop(t0 + 0.18);
  };

  return { playOpen: () => play(true), playClose: () => play(false) };
}

/**
 * Copies visible mesh geometry references read-only (zero texture/material mutation,
 * skips PointLights, sprites, mist & hidden bow cannons).
 */
function buildReadOnlyMiniatureProxy(sourceObj, { targetMatFactory = null, skipNameRe = null } = {}) {
  const proxy = new THREE.Group();
  if (!sourceObj) return proxy;

  sourceObj.updateMatrixWorld(true);
  const invRoot = new THREE.Matrix4().copy(sourceObj.matrixWorld).invert();
  const relMat = new THREE.Matrix4();

  sourceObj.traverse((obj) => {
    if (!obj.isMesh || !obj.visible || !obj.geometry) return;
    if (skipNameRe && skipNameRe.test(obj.name || '')) return;

    const mesh = new THREE.Mesh(
      obj.geometry,
      targetMatFactory ? targetMatFactory(obj) : (Array.isArray(obj.material) ? obj.material[0] : obj.material)
    );
    mesh.castShadow = false;
    mesh.receiveShadow = false;
    mesh.userData.sharedAssetGeo = true;

    relMat.multiplyMatrices(invRoot, obj.matrixWorld);
    relMat.decompose(mesh.position, mesh.quaternion, mesh.scale);
    proxy.add(mesh);
  });
  return proxy;
}

/** Solid opaque S++ ship material preserving original planks/sails with edge-only Fresnel rim. */
function makeSolidShipMiniMat(origMat, rimHex, rimGain) {
  const mat = new THREE.MeshStandardNodeMaterial({
    color: 0xffffff,
    map: origMat?.map || null,
    roughness: 0.48,
    metalness: 0.16,
    transparent: false,
    depthWrite: true,
    depthTest: true,
    side: THREE.DoubleSide,
    fog: false,
    envMapIntensity: 0.95,
  });
  const viewDir = normalize(cameraPosition.sub(positionWorld));
  const ndv = clamp(dot(normalWorldGeometry, viewDir), float(0.0), float(1.0));
  const rim = pow(max(float(1.0).sub(ndv), float(0.0001)), float(2.5));
  // Crisp directional lift so sails/hulls read bold and solid over dark stormy ocean (NO hologram wash!)
  const sunFill = clamp(dot(normalWorldGeometry, normalize(vec3(0.35, 0.85, 0.42))), float(0.0), float(1.0));
  const rimGlow = color(rimHex).mul(rim.mul(rimGain));
  mat.emissiveNode = min(
    vec3(0.14, 0.15, 0.17).mul(sunFill.mul(0.85).add(0.35)).add(rimGlow),
    vec3(1.05, 0.98, 0.92)
  );
  return mat;
}

function getSafeSeaPosition(isl, landGrid) {
  if (isl.isSkullHero) return { x: 0, z: -132, heading: Math.PI };
  const dx = 0 - isl.x;
  const dz = -60 - isl.z;
  const len = Math.max(1, Math.hypot(dx, dz));
  const nx = dx / len;
  const nz = dz / len;
  let dist = (isl.radius || 64) + 38;
  for (let step = 0; step < 6; step++) {
    const tx = isl.x + nx * dist;
    const tz = isl.z + nz * dist;
    if (!landGrid?.queryLandSDF || landGrid.queryLandSDF(tx, tz) > 16) {
      return { x: tx, z: tz, heading: Math.atan2(-nx, -nz) };
    }
    dist += 16;
  }
  return { x: isl.x + nx * dist, z: isl.z + nz * dist, heading: Math.atan2(-nx, -nz) };
}

export function createScrollMap({
  scene,
  camera,
  world,
  ocean,
  ship,
  enemiesProxy,
  gameState,
  audioCtx = null,
  masterCompressor = null,
  getAudioState = null,
  onTravel,
  setOrbitEnabled,
  setCannonsLocked,
}) {
  const toggleBtn = document.getElementById('scroll-map-btn');
  const hudPill = document.getElementById('scroll-map-hud');
  const hoverLabel = document.getElementById('scroll-map-hover');
  const foley = createScrollFoley(audioCtx, masterCompressor, getAudioState);

  const scrollRoot = new THREE.Group();
  scrollRoot.name = 'PirateScrollWorldMap';
  scrollRoot.visible = false;
  scene.add(scrollRoot);

  const backdropMat = new THREE.MeshBasicNodeMaterial({
    color: 0x03060a,
    transparent: true,
    opacity: 0.0,
    depthWrite: false,
    fog: false,
  });
  const backdrop = new THREE.Mesh(new THREE.PlaneGeometry(14, 9), backdropMat);
  backdrop.position.set(0, 0, -1.7);
  backdrop.renderOrder = 900;
  scrollRoot.add(backdrop);

  let currentTiltDeg = DEFAULT_TILT_DEG;
  let targetTiltDeg = DEFAULT_TILT_DEG;
  const tiltPivot = new THREE.Group();
  tiltPivot.rotation.x = THREE.MathUtils.degToRad(DEFAULT_TILT_DEG);
  scrollRoot.add(tiltPivot);

  const uUnroll = uniform(0.0);
  const uDockPulse = uniform(0.32);
  const uDockPosXZ = uniform(new THREE.Vector2(world?.harborDockPos?.x ?? 0, world?.harborDockPos?.z ?? -150));

  const fbParch = makeFallbackTex(170, 142, 102, true);
  const fbLeather = makeFallbackTex(48, 28, 16, true);
  const fbWood = makeFallbackTex(68, 42, 24, true);
  const fbBrass = makeFallbackTex(176, 134, 58, true);
  const fbLinear = makeFallbackTex(128, 128, 255, false);
  const fbWhiteLin = makeFallbackTex(255, 255, 255, false);
  const tearMaskTex = createTornEdgeMaskTexture();
  const compassTex = createCompassMedallionTexture();
  const landMaskTex = createLandMaskTexture(world?.landGrid);

  // Standalone top-left Compass Rose medallion (clear of ALL islands, mountains & borders!)
  const compassMat = new THREE.MeshBasicNodeMaterial({
    map: compassTex,
    transparent: true,
    depthTest: false,
    depthWrite: false,
    fog: false,
  });
  const compassMesh = new THREE.Mesh(new THREE.PlaneGeometry(0.32, 0.32), compassMat);
  compassMesh.name = 'ScrollCompassTopLeft';
  compassMesh.position.set(-1.02, 0.67, 0.32); // Upper-left inside viewport corner
  compassMesh.renderOrder = 960;
  scrollRoot.add(compassMesh);

  // Read-only live Ocean FFT state (zero duplication of GPU compute/render targets!)
  const fftRead = ocean?.getReadOnlyFFTState ? ocean.getReadOnlyFFTState() : null;
  const landGridHalf = world?.landGrid?.worldHalf || 920;

  // Single-source isotropic world-to-map projection shared by shader SDF/FFT, islands, dockyard, ships & raycast!
  let mapScale = INNER_HALF_Z / DEFAULT_WORLD_FIT_HALF;
  let mapCenterX = 0;
  let mapCenterZ = 0;
  let mapFitRadius = DEFAULT_WORLD_FIT_HALF;
  {
    const refs = world?.getMapSceneRefs ? world.getMapSceneRefs() : null;
    if (refs) {
      let minWX = -520, maxWX = 520, minWZ = -520, maxWZ = 520;
      const expand = (x, z, r) => {
        if (x - r < minWX) minWX = x - r;
        if (x + r > maxWX) maxWX = x + r;
        if (z - r < minWZ) minWZ = z - r;
        if (z + r > maxWZ) maxWZ = z + r;
      };
      for (const isl of refs.islands || []) expand(isl.x, isl.z, (isl.radius || 70) * 1.05);
      for (const hm of refs.horizonMountains || []) expand(hm.x, hm.z, (hm.radius || 160) * 1.02);
      if (refs.harborDockPos) expand(refs.harborDockPos.x, refs.harborDockPos.z, 70);
      mapCenterX = (minWX + maxWX) * 0.5;
      mapCenterZ = (minWZ + maxWZ) * 0.5;
      const halfSpanX = Math.max(400, (maxWX - minWX) * 0.5) * 1.06;
      const halfSpanZ = Math.max(400, (maxWZ - minWZ) * 0.5) * 1.08;
      mapScale = Math.min(INNER_HALF_X / halfSpanX, INNER_HALF_Z / halfSpanZ);
      mapFitRadius = Math.max(halfSpanX, halfSpanZ);
    }
  }
  const uMapScale = uniform(mapScale);
  const uMapCenterXZ = uniform(new THREE.Vector2(mapCenterX, mapCenterZ));

  let oceanSheetMat = null;
  let leatherMat = null;
  let woodMat = null;
  let brassMat = null;

  /**
   * Unlit MeshBasicNodeMaterial mirroring ocean.js exact dark-navy stormy palette & FFT foam
   * (immune to scene directional/IBL washout — ZERO faded gray-blue paper sheet, ZERO brown tears!).
   */
  function buildScrollOceanMaterial(deps = {}) {
    const wallDiff = deps.wallDiff || fbParch;
    const parchPng = deps.parchPng || fbParch;
    const inkWash = deps.inkWash || fbWhiteLin;

    const uv0 = uv();
    const localX = positionLocal.x;
    const localZ = positionLocal.z;
    const halfW = float(SCROLL_W * 0.5);
    const openHalfW = max(float(0.06), halfW.mul(uUnroll));

    // Exact inverse of worldToMapX/Z — guarantees millimeter lock between islands & shoreline foam rings!
    const worldXZ0 = vec2(
      localX.div(uMapScale).add(uMapCenterXZ.x),
      localZ.div(uMapScale).add(uMapCenterXZ.y)
    );
    const vWorldXZ = varying(worldXZ0, 'vScrollWorldXZ');

    const pal = fftRead?.palette || {};
    const windScale = float(Math.max(0.55, Math.min(1.65, (fftRead?.windSpeed ?? 14.0) / 14.0)));
    let waveVertH = float(0.0);
    if (fftRead?.dispTex0) {
      const uv0v = worldXZ0.div(float(fftRead.L0 || 256.0));
      waveVertH = texture(fftRead.dispTex0, uv0v).y;
    }

    const tearVert = texture(tearMaskTex, uv0);
    const frameMaskVert = tearVert.g;
    const distFromEdgeVert = max(float(0.0), openHalfW.sub(abs(localX)));
    const curlBandVert = float(1.0).sub(smoothstep(float(0.0), float(0.16), distFromEdgeVert));
    const curlLift = curlBandVert.mul(curlBandVert).mul(0.056);
    const gentleBow = cos(clamp(localX.div(halfW), float(-1.0), float(1.0)).mul(1.5708)).mul(0.012);
    // Clamped well above leather backingMesh (-0.044) -> ZERO dark brown punch-through tears!
    const waveDispY = clamp(waveVertH.mul(0.006).mul(windScale), float(-0.010), float(0.012))
      .mul(float(1.0).sub(frameMaskVert))
      .mul(uUnroll);

    const mat = new THREE.MeshBasicNodeMaterial({
      toneMapped: true,
      transparent: true,
      alphaTest: 0.06,
      side: THREE.DoubleSide,
      fog: false,
    });
    mat.positionNode = vec3(
      clamp(localX, openHalfW.negate(), openHalfW),
      positionLocal.y.add(curlLift).add(gentleBow).add(waveDispY),
      localZ
    );

    // Fragment-stage exact world XZ (never distorted by aspect ratio or unroll clamp!)
    const wx = vWorldXZ.x;
    const wz = vWorldXZ.y;
    const sdfUV = vec2(
      clamp(wx.div(float(landGridHalf * 2.0)).add(0.5), float(0.0), float(1.0)),
      clamp(wz.div(float(landGridHalf * 2.0)).add(0.5), float(0.0), float(1.0))
    );
    const landSample = texture(landMaskTex, sdfUV);
    const shoreFoamBand = landSample.g;

    let waveH = float(0.0);
    let sx = float(0.0);
    let sz = float(0.0);
    let liveFoam = float(0.0);
    if (fftRead?.dispTex0 && fftRead?.foamTexA && fftRead?.foamTexB && fftRead?.uFoamPing) {
      const uv0f = vWorldXZ.div(float(fftRead.L0 || 256.0));
      waveH = texture(fftRead.dispTex0, uv0f).y.mul(0.65);
      if (fftRead.dispTex1) {
        const uv1f = vWorldXZ.div(float(fftRead.L1 || 64.0));
        waveH = waveH.add(texture(fftRead.dispTex1, uv1f).y.mul(0.35));
      }
      if (fftRead.slopeTex0) {
        const s0 = texture(fftRead.slopeTex0, uv0f);
        sx = s0.x.mul(1.15);
        sz = s0.y.mul(1.15);
      }
      if (fftRead.slopeTex1) {
        const uv1s = vWorldXZ.div(float(fftRead.L1 || 64.0));
        const s1 = texture(fftRead.slopeTex1, uv1s);
        sx = sx.add(s1.x.mul(0.65));
        sz = sz.add(s1.y.mul(0.65));
      }
      const fA = texture(fftRead.foamTexA, uv0f).r;
      const fB = texture(fftRead.foamTexB, uv0f).r;
      liveFoam = clamp(
        mix(fA, fB, fftRead.uFoamPing).mul(fftRead.uFoamGain || float(1.0)),
        float(0.0),
        float(1.0)
      );
    }

    let skullFoam = float(0.0);
    if (fftRead?.skullShoreTex && fftRead?.uSkullBounds && fftRead?.uSkullShoreActive) {
      const b = fftRead.uSkullBounds;
      const su = wx.sub(b.x).div(b.z.mul(2.0)).add(0.5);
      const sv = wz.sub(b.y).div(b.z.mul(2.0)).add(0.5);
      const inBox = smoothstep(float(0.0), float(0.05), su)
        .mul(float(1.0).sub(smoothstep(float(0.95), float(1.0), su)))
        .mul(smoothstep(float(0.0), float(0.05), sv))
        .mul(float(1.0).sub(smoothstep(float(0.95), float(1.0), sv)));
      const sDist = texture(fftRead.skullShoreTex, vec2(clamp(su, float(0.0), float(1.0)), clamp(sv, float(0.0), float(1.0)))).r;
      skullFoam = float(1.0).sub(smoothstep(float(0.18), float(0.45), sDist))
        .mul(smoothstep(float(0.08), float(0.24), sDist))
        .mul(inBox)
        .mul(fftRead.uSkullShoreActive);
    }

    const tearSample = texture(tearMaskTex, uv0);
    const frameMask = tearSample.g;
    const scorch = tearSample.b;

    // ── Exact Dark-Navy Stormy FFT Ocean Color Sync (matching ocean.js!) ──
    const N = normalize(vec3(sx.negate().mul(windScale), float(1.0), sz.negate().mul(windScale)));
    const V = normalize(cameraPosition.sub(positionWorld));
    const NdotV = clamp(dot(N, V), float(0.001), float(1.0));
    const F = float(0.02).add(float(0.98).mul(pow(max(float(1.0).sub(NdotV), float(0.0001)), float(5.0))));

    const deepWater = color(pal.deepHex ?? 0x030a0d);
    const midWater = color(pal.midHex ?? 0x07151b);
    const sssCrest = color(pal.sssHex ?? 0x183d40);
    const stormSky = mix(fftRead?.uFogColor || color(0x16222c), color(0x283440), float(0.35)).mul(0.36);

    const hMix = clamp(waveH.mul(0.26).add(0.48), float(0.0), float(1.0));
    let seaCol = mix(deepWater, midWater, hMix);
    seaCol = mix(seaCol, sssCrest, smoothstep(float(0.56), float(0.94), hMix).mul(0.42));

    // Restrained cool specular ripple sheen (never pale/chalky!)
    const specDir = normalize(vec3(-0.35, 0.72, 0.58));
    const spec = pow(max(dot(N, specDir), float(0.0001)), float(38.0));
    const lightning = fftRead?.uLightningBoost || float(0.0);
    seaCol = seaCol.add(stormSky.mul(F.mul(0.42).add(spec.mul(0.32))).mul(float(1.0).add(lightning.mul(0.85))));

    // Moody dark-lit storm foam (matching ocean.js foamAmbient 0x6e8090, toned down so sea stays deep dark navy!)
    const foamAmt = clamp(
      max(liveFoam.mul(0.40), max(shoreFoamBand.mul(0.50), skullFoam.mul(0.62))),
      float(0.0),
      float(0.62)
    );
    const foamAmbient = mix(fftRead?.uFogColor || color(0x1c2833), color(pal.foamAmbientHex ?? 0x6e8090), float(0.55)).mul(0.46);
    const foamBolt = color(pal.foamBoltHex ?? 0xdceeff).mul(lightning.mul(1.15));
    seaCol = mix(seaCol, foamAmbient.add(foamBolt), foamAmt);

    // Subtle diegetic warm-amber lantern water reflection around the Harbor Dockyard anchorage (NO 2D rings!)
    const dockDist = length(vWorldXZ.sub(uDockPosXZ));
    const dockWaterGlow = float(1.0).sub(smoothstep(float(14.0), float(88.0), dockDist));
    seaCol = seaCol.add(vec3(0.44, 0.25, 0.06).mul(dockWaterGlow.mul(dockWaterGlow)).mul(uDockPulse));

    // Aged dark-edged parchment border with soft sepia-to-char edge erosion (zero hard cutouts!)
    const paperUV = uv0.mul(vec2(1.9, 1.45));
    let frameCol = mix(texture(parchPng, uv0).rgb, texture(wallDiff, paperUV).rgb, float(0.48))
      .mul(vec3(0.56, 0.44, 0.30));
    const stain = texture(inkWash, uv0).rgb;
    const sepiaBand = smoothstep(float(0.0), float(0.85), scorch);
    const charEdge = smoothstep(float(0.18), float(0.88), tearSample.r);
    frameCol = mix(frameCol.mul(vec3(0.28, 0.16, 0.08)), frameCol, sepiaBand);
    frameCol = mix(vec3(0.055, 0.032, 0.018), frameCol, charEdge);
    frameCol = frameCol.mul(mix(vec3(1.0), stain, float(0.36)));

    // Subtle radial corner vignette across the parchment rim for museum-grade depth
    const cornerVig = smoothstep(float(0.46), float(0.86), length(uv0.sub(vec2(0.5, 0.5))));
    frameCol = frameCol.mul(float(1.0).sub(cornerVig.mul(0.28)));

    let finalCol = mix(seaCol, frameCol, frameMask);
    const innerEdge = smoothstep(float(0.06), float(0.18), frameMask).mul(float(1.0).sub(smoothstep(float(0.24), float(0.42), frameMask)));
    finalCol = mix(finalCol, vec3(0.02, 0.015, 0.01), innerEdge.mul(0.84));

    // Grounded dual-band ambient-occlusion contact shadow where wooden rollers meet parchment
    const distFromEdge = max(float(0.0), openHalfW.sub(abs(localX)));
    const tightSeamAO = float(0.40).add(smoothstep(float(0.0), float(0.065), distFromEdge).mul(0.60));
    const broadCastAO = float(0.76).add(smoothstep(float(0.0), float(0.26), distFromEdge).mul(0.24));
    finalCol = finalCol.mul(tightSeamAO).mul(broadCastAO);

    // Feathered outer tear alpha blending smoothly into stormy backdrop
    const softTearAlpha = smoothstep(float(0.04), float(0.88), tearSample.r);
    mat.fragmentNode = vec4(finalCol, softTearAlpha.mul(smoothstep(float(0.01), float(0.09), uUnroll)));
    mat.needsUpdate = true;
    return mat;
  }

  oceanSheetMat = buildScrollOceanMaterial();
  const parchmentGeo = new THREE.PlaneGeometry(SCROLL_W, SCROLL_H, 72, 54);
  parchmentGeo.rotateX(-Math.PI / 2);
  const parchmentMesh = new THREE.Mesh(parchmentGeo, oceanSheetMat);
  parchmentMesh.name = 'ScrollLiveFFTOceanSheet';
  parchmentMesh.renderOrder = 910;
  tiltPivot.add(parchmentMesh);

  // Dark weathered leather backing seated WELL BELOW FFT wave troughs (-0.044 vs min -0.010!)
  leatherMat = new THREE.MeshStandardNodeMaterial({
    color: 0x3b2415,
    map: fbLeather,
    roughness: 0.78,
    metalness: 0.05,
    fog: false,
    envMapIntensity: 0.55,
  });
  leatherMat.emissiveNode = vec3(0.03, 0.02, 0.01);
  const backingMesh = new THREE.Mesh(new THREE.BoxGeometry(SCROLL_W - 0.04, 0.018, SCROLL_H - 0.16), leatherMat);
  backingMesh.position.y = -0.044;
  backingMesh.renderOrder = 908;
  tiltPivot.add(backingMesh);

  // Twin leather closing straps (slide cleanly out during unroll)
  const strapGeo = new THREE.BoxGeometry(0.105, 0.044, SCROLL_H + 0.08);
  const strapL = new THREE.Mesh(strapGeo, leatherMat);
  const strapR = new THREE.Mesh(strapGeo, leatherMat);
  strapL.renderOrder = 918;
  strapR.renderOrder = 918;
  tiltPivot.add(strapL, strapR);

  // Heavy dark-stained timber rollers (wood_planks_1k, grain lengthwise + micro-normal bump!)
  woodMat = new THREE.MeshStandardNodeMaterial({
    color: 0x624026,
    map: fbWood,
    roughness: 0.80,
    metalness: 0.04,
    fog: false,
    envMapIntensity: 0.52,
  });
  {
    const wUV = uv().mul(vec2(10.0, 2.2));
    const nC = mx_noise_float(wUV);
    const nX = mx_noise_float(wUV.add(vec2(0.18, 0.0))).sub(nC);
    const nZ = mx_noise_float(wUV.add(vec2(0.0, 0.18))).sub(nC);
    woodMat.normalNode = transformNormalToView(normalize(normalWorldGeometry.add(vec3(nX, float(0.0), nZ).mul(0.55))));
  }
  woodMat.emissiveNode = vec3(0.04, 0.025, 0.012);

  // Clamped antique patina brass (NO whiteout plastic specular!)
  brassMat = new THREE.MeshStandardNodeMaterial({
    color: 0xc2974a,
    map: fbBrass,
    normalMap: fbLinear,
    normalScale: new THREE.Vector2(0.85, 0.85),
    roughness: 0.40,
    metalness: 0.76,
    fog: false,
    envMapIntensity: 0.82,
  });
  brassMat.emissiveNode = vec3(0.06, 0.042, 0.016);

  const rollerLen = SCROLL_H + 0.16;
  const rollerGeo = new THREE.CylinderGeometry(0.076, 0.076, rollerLen, 28);
  rollerGeo.rotateX(Math.PI / 2);
  const capGeo = createBrassFinialGeometry();
  const cuffGeo = new THREE.CylinderGeometry(0.083, 0.083, 0.125, 24);
  cuffGeo.rotateX(Math.PI / 2);
  const collarRingGeo = new THREE.TorusGeometry(0.085, 0.012, 10, 28);

  const makeRollerAssembly = (sideSign) => {
    const g = new THREE.Group();
    const wood = new THREE.Mesh(rollerGeo, woodMat);
    wood.renderOrder = 914;
    g.add(wood);

    // 3 dark leather wrap cuffs + paired brass collar rings per roller (kills smooth cylinder look!)
    for (const cz of [-(SCROLL_H * 0.44), 0.0, SCROLL_H * 0.44]) {
      const cuff = new THREE.Mesh(cuffGeo, leatherMat);
      cuff.position.z = cz;
      cuff.renderOrder = 915;
      g.add(cuff);
      for (const dz of [-0.062, 0.062]) {
        const ring = new THREE.Mesh(collarRingGeo, brassMat);
        ring.position.z = cz + dz;
        ring.renderOrder = 916;
        g.add(ring);
      }
    }

    // Stepped turned antique-brass urn finials on top (North) and bottom (South)
    const capNorth = new THREE.Mesh(capGeo, brassMat);
    capNorth.rotation.x = -Math.PI / 2;
    capNorth.position.z = -(rollerLen * 0.5 - 0.01);
    capNorth.renderOrder = 916;

    const capSouth = new THREE.Mesh(capGeo, brassMat);
    capSouth.rotation.x = Math.PI / 2;
    capSouth.position.z = rollerLen * 0.5 - 0.01;
    capSouth.renderOrder = 916;
    g.add(capNorth, capSouth);

    g.position.set(sideSign * (SCROLL_W * 0.5), 0.022, 0);
    return g;
  };
  const rollerL = makeRollerAssembly(-1);
  const rollerR = makeRollerAssembly(1);
  tiltPivot.add(rollerL, rollerR);

  const buckleGeo = new THREE.BoxGeometry(0.125, 0.052, 0.088);
  strapL.add(new THREE.Mesh(buckleGeo, brassMat));
  strapR.add(new THREE.Mesh(buckleGeo, brassMat));

  // ── Data-Driven Destination Registry (future ports/islands drop right in!) ──
  const destinationRegistry = new Map();
  const registerDestination = (entry) => {
    if (!entry?.id) return;
    destinationRegistry.set(entry.id, {
      id: entry.id,
      label: entry.label || entry.id,
      type: entry.type || 'island',
      priority: entry.priority ?? 10,
      worldAnchor: entry.worldAnchor || { x: 0, z: 0 },
      radius: entry.radius ?? 60,
      isl: entry.isl || null,
      travelHook: entry.travelHook || null,
    });
  };

  // ── Solid Grounded 3D Miniatures (NO 2D cutout blobs, NO diamond pips, NO crates/barrels!) ──
  const miniatureRoot = new THREE.Group();
  miniatureRoot.name = 'ScrollMiniatures';
  tiltPivot.add(miniatureRoot);

  const hitTargets = [];
  // Single-source isotropic world-to-map projection shared identically with ocean shader!
  const worldToMapX = (wx) => (wx - mapCenterX) * mapScale;
  const worldToMapZ = (wz) => (wz - mapCenterZ) * mapScale;

  let miniaturesBuilt = false;
  let playerMini = null;
  let playerMiniShipId = null;
  let hoveredDestId = null;
  const enemyMinis = new Map();
  const islandMiniEntries = [];
  const destHoverUniforms = new Map(); // id -> uniform(0..1) for subtle diegetic hover highlight
  let miniSyncAccum = MINI_SYNC_INTERVAL_SEC;

  /**
   * Unlit MeshBasicNodeMaterial preserving exact live Skull Island GLB textures &
   * Poly Haven dark basalt/forest/grass/sand colors (ZERO chalky whiteout or double exposure!).
   */
  const makeSolidRockIslandMat = (origMap = null, isSkull = false, terrainLayers = null, uHover = null) => {
    const mat = new THREE.MeshBasicNodeMaterial({
      toneMapped: true,
      transparent: false,
      depthWrite: true,
      depthTest: true,
      fog: false,
    });

    const sunDir = normalize(vec3(0.42, 0.78, 0.36));
    // Pure local-space normal & height (immune to camera rotation & 65° scroll tilt!)
    const lambert = clamp(dot(normalLocal, sunDir), float(0.0), float(1.0));
    // Crisp moody storm shading (never bleached white!)
    const stormShade = float(0.42).add(lambert.mul(0.72));
    const hoverAmt = uHover || float(0.0);

    if (isSkull) {
      const glbCol = origMap ? texture(origMap).rgb : color(0x2d322c);
      const lum = dot(glbCol, vec3(0.2126, 0.7152, 0.0722));
      // Mirror skullIsland.js dark-stormy scalar luminance parity (zero hue shift, zero chalky lift!)
      const parityGain = mix(float(1.65), float(1.02), smoothstep(float(0.008), float(0.12), lum));
      const baseCol = glbCol.mul(parityGain).mul(float(0.54).add(lambert.mul(0.60)));
      mat.colorNode = mix(baseCol, baseCol.mul(1.22).add(vec3(0.12, 0.08, 0.025)), hoverAmt);
      return mat;
    }

    // Surrounding islands & horizon peaks: exact dark basalt / jungle forest / grass / wet sand
    const nUp = clamp(normalLocal.y, float(0.0), float(1.0));
    // Use local-space mesh Y in original world meters (zero tilt contamination!)
    const worldY = positionLocal.y;
    const pUV = positionLocal.xz.mul(0.025);

    const rockBase = terrainLayers?.rock?.diff
      ? texture(terrainLayers.rock.diff, pUV).rgb.mul(0.78)
      : color(0x242a2e);
    const forestBase = terrainLayers?.forest?.diff
      ? texture(terrainLayers.forest.diff, pUV).rgb.mul(0.72)
      : color(0x1b2b18);
    const grassBase = terrainLayers?.grass?.diff
      ? texture(terrainLayers.grass.diff, pUV).rgb.mul(0.68)
      : color(0x23381c);
    const sandBase = terrainLayers?.sand?.diff
      ? texture(terrainLayers.sand.diff, pUV).rgb.mul(0.48)
      : color(0x3a3226);

    const slopeMask = float(1.0).sub(smoothstep(float(0.54), float(0.76), nUp));
    const ridgeMask = smoothstep(float(12.0), float(46.0), worldY).mul(smoothstep(float(0.62), float(0.84), nUp));
    const shoreMask = float(1.0).sub(smoothstep(float(0.0), float(4.2), worldY));

    let col = mix(forestBase, grassBase, ridgeMask);
    col = mix(col, rockBase, slopeMask);
    col = mix(col, sandBase, shoreMask.mul(0.72));
    // Subtle dark wet waterline darkening at sea contact
    const wetBase = float(1.0).sub(smoothstep(float(-0.5), float(6.0), worldY));
    col = col.mul(mix(float(1.0), float(0.62), wetBase));

    const shaded = col.mul(stormShade);
    mat.colorNode = mix(shaded, shaded.mul(1.22).add(vec3(0.11, 0.075, 0.025)), hoverAmt);
    return mat;
  };

  function buildPlayerMiniature() {
    if (playerMini) {
      miniatureRoot.remove(playerMini);
      playerMini = null;
    }
    const hull = ship?.hullGroup;
    if (!hull) return;
    playerMini = new THREE.Group();
    const shipProxy = buildReadOnlyMiniatureProxy(hull, {
      skipNameRe: /lantern|light|trail|ribbon|aura|ghost/i,
      targetMatFactory: (o) => makeSolidShipMiniMat(Array.isArray(o.material) ? o.material[0] : o.material, 0x62ccff, 0.72),
    });
    shipProxy.scale.setScalar(mapScale * 4.4);
    playerMini.add(shipProxy);
    playerMini.renderOrder = 928;
    playerMiniShipId = ship?.shipDef?.id || 'player';
    miniatureRoot.add(playerMini);
  }

  function buildStaticMiniatures() {
    if (miniaturesBuilt) return;
    miniaturesBuilt = true;

    const refs = world?.getMapSceneRefs ? world.getMapSceneRefs() : null;
    if (!refs) return;

    // 1. Harbor Dockyard pier miniature (highest tap-to-travel priority; pier planks ONLY!)
    if (refs.harborDockPos) {
      const dockId = 'harbor_dock';
      registerDestination({
        id: dockId,
        label: 'Harbor Dock (Safe Anchorage)',
        type: 'dockyard',
        priority: 100,
        worldAnchor: refs.harborDockPos,
        radius: 62,
        travelHook: () => ({ x: refs.harborDockPos.x, z: refs.harborDockPos.z + 18, heading: 0, toast: 'Anchored at Harbor Dock' }),
      });

      const dockGroup = new THREE.Group();
      const uDockHover = uniform(0.0);
      destHoverUniforms.set(dockId, uDockHover);
      const dockTimberMat = new THREE.MeshStandardNodeMaterial({
        color: 0xc28e48,
        roughness: 0.56,
        metalness: 0.14,
        transparent: false,
        depthWrite: true,
        fog: false,
      });
      // Diegetic warm-brass/ember lantern pulse directly on real 3D pier planks (ZERO 2D blobs/boxes!)
      dockTimberMat.emissiveNode = vec3(0.95, 0.62, 0.20).mul(uDockPulse.add(uDockHover.mul(0.65)));

      const pPos = new THREE.Vector3();
      const pQuat = new THREE.Quaternion();
      const pScale = new THREE.Vector3();
      for (const pierObj of refs.pierObjects || []) {
        const pProxy = buildReadOnlyMiniatureProxy(pierObj, {
          skipNameRe: /crate|barrel|bucket|cannon|lantern|light|sprite/i,
          targetMatFactory: () => dockTimberMat,
        });
        pierObj.updateMatrixWorld(true);
        pierObj.matrixWorld.decompose(pPos, pQuat, pScale);
        pProxy.position.set(worldToMapX(pPos.x), Math.max(0.012, pPos.y * mapScale * ISLAND_Y_RELIEF), worldToMapZ(pPos.z));
        pProxy.quaternion.copy(pQuat);
        pProxy.scale.set(pScale.x * mapScale * 1.35, pScale.y * mapScale * 1.55, pScale.z * mapScale * 1.35);
        dockGroup.add(pProxy);
      }

      const dockHit = new THREE.Mesh(
        new THREE.CylinderGeometry(0.115, 0.115, 0.14, 12),
        new THREE.MeshBasicNodeMaterial({ transparent: true, opacity: 0.0, depthWrite: false, fog: false })
      );
      dockHit.position.set(worldToMapX(refs.harborDockPos.x), 0.055, worldToMapZ(refs.harborDockPos.z));
      dockGroup.add(dockHit);

      dockGroup.traverse((o) => { if (o.isMesh) o.userData.destinationId = dockId; });
      miniatureRoot.add(dockGroup);
      islandMiniEntries.push({ group: dockGroup, localX: worldToMapX(refs.harborDockPos.x) });
      hitTargets.push(dockGroup);
    }

    // 2. Exact Hero Skull Island GLB miniature (solid opaque sculpted silhouette, native GLB colors!)
    if (refs.skullIsland?.modelRoot) {
      let skullBaseMap = null;
      refs.skullIsland.modelRoot.traverse((o) => {
        if (!skullBaseMap && o.isMesh && o.material?.map) skullBaseMap = o.material.map;
      });
      const uSkullHover = uniform(0.0);
      destHoverUniforms.set('skull_island', uSkullHover);
      const skullMiniMat = makeSolidRockIslandMat(skullBaseMap, true, refs.terrainLayers, uSkullHover);
      const skullGroup = new THREE.Group();
      const sProxy = buildReadOnlyMiniatureProxy(refs.skullIsland.modelRoot, {
        targetMatFactory: () => skullMiniMat,
      });
      refs.skullIsland.modelRoot.updateMatrixWorld(true);
      const sPos = new THREE.Vector3();
      const sQuat = new THREE.Quaternion();
      const sScale = new THREE.Vector3();
      refs.skullIsland.modelRoot.matrixWorld.decompose(sPos, sQuat, sScale);
      sProxy.position.set(worldToMapX(sPos.x), sPos.y * mapScale * ISLAND_Y_RELIEF, worldToMapZ(sPos.z));
      sProxy.quaternion.copy(sQuat);
      sProxy.scale.set(sScale.x * mapScale, sScale.y * mapScale * ISLAND_Y_RELIEF, sScale.z * mapScale);
      skullGroup.add(sProxy);

      const skullIsl = refs.islands.find((i) => i.isSkullHero) || {
        name: 'HarborCoveIsland',
        x: 0,
        z: -270,
        radius: 95,
        isSkullHero: true,
      };
      registerDestination({
        id: 'skull_island',
        label: 'Skull Island',
        type: 'island',
        priority: 80,
        worldAnchor: { x: skullIsl.x, z: skullIsl.z },
        radius: skullIsl.radius || 95,
        isl: skullIsl,
      });
      skullGroup.traverse((o) => { if (o.isMesh) o.userData.destinationId = 'skull_island'; });
      miniatureRoot.add(skullGroup);
      islandMiniEntries.push({ group: skullGroup, localX: worldToMapX(skullIsl.x) });
      hitTargets.push(skullGroup);
    }

    // 3. Solid 3D procedural archipelago islands (4) + towering horizon mountain peaks (10)!
    const solidRockMat = makeSolidRockIslandMat(null, false, refs.terrainLayers);
    for (const entry of refs.proceduralIslandMeshes || []) {
      const { isl, mesh } = entry;
      if (!mesh?.geometry) continue;
      const id = isl.name.toLowerCase();
      const label = ISLAND_DISPLAY_NAMES[isl.name] || isl.name;
      registerDestination({
        id,
        label,
        type: 'island',
        priority: 60,
        worldAnchor: { x: isl.x, z: isl.z },
        radius: isl.radius || 64,
        isl,
      });
      const g = new THREE.Group();
      const uIslHover = uniform(0.0);
      destHoverUniforms.set(id, uIslHover);
      const islMat = makeSolidRockIslandMat(null, false, refs.terrainLayers, uIslHover);
      const mini = new THREE.Mesh(mesh.geometry, islMat);
      mini.position.set(worldToMapX(isl.x), -0.004, worldToMapZ(isl.z));
      mini.scale.set(mapScale, mapScale * ISLAND_Y_RELIEF, mapScale);
      mini.userData.sharedAssetGeo = true;
      mini.userData.destinationId = id;
      g.add(mini);
      miniatureRoot.add(g);
      islandMiniEntries.push({ group: g, localX: worldToMapX(isl.x) });
      hitTargets.push(g);
    }

    // Surroundings stay anchored seamlessly below wave troughs (-0.006 -> zero flat skirt)
    for (const hm of refs.horizonMountains || []) {
      if (!hm?.mesh?.geometry) continue;
      const g = new THREE.Group();
      const mini = new THREE.Mesh(hm.mesh.geometry, solidRockMat);
      mini.position.set(worldToMapX(hm.x), -0.006, worldToMapZ(hm.z));
      mini.scale.set(mapScale, mapScale * ISLAND_Y_RELIEF, mapScale);
      mini.userData.sharedAssetGeo = true;
      g.add(mini);
      miniatureRoot.add(g);
      islandMiniEntries.push({ group: g, localX: worldToMapX(hm.x) });
    }

    buildPlayerMiniature();
  }

  let texturesRequested = false;
  async function lazyLoadScrollTextures() {
    if (texturesRequested) return;
    texturesRequested = true;
    const tl = new THREE.TextureLoader();
    const loadImg = (url, opts) =>
      safeLoadAsset(tl.loadAsync(url), null, 15000, url).then((t) => configureMapTex(t, opts));

    const [
      wallDiff, parchPng, inkWash,
      leatherDiff, leatherAO, leatherARM,
      woodDiff, woodAO, woodARM,
      brassDiff, brassARM, brassNor,
    ] = await Promise.all([
      loadImg(`${TEX_BASE}/parchment/decrepit_wallpaper_diff_1k.jpg`, { isSRGB: true, repeatX: 2, repeatY: 1.5 }),
      loadImg('./ui/parchment-grain.png', { isSRGB: true }),
      loadImg('./ui/ink-wash.png', { isSRGB: true }),
      loadImg(`${TEX_BASE}/leather/fabric_leather_02_diff_1k.jpg`, { isSRGB: true, repeatX: 1.2, repeatY: 0.6 }),
      loadImg(`${TEX_BASE}/leather/fabric_leather_02_ao_1k.jpg`, { isSRGB: false, repeatX: 1.2, repeatY: 0.6 }),
      loadImg(`${TEX_BASE}/leather/fabric_leather_02_arm_1k.jpg`, { isSRGB: false, repeatX: 1.2, repeatY: 0.6 }),
      // Rotate wood grain 90° so timber planks run lengthwise along the roller cylinders (NO ladder rings!)
      loadImg(`${TEX_BASE}/wood/wood_planks_diff_1k.jpg`, { isSRGB: true, repeatX: 0.85, repeatY: 0.42, rotation: Math.PI / 2 }),
      loadImg(`${TEX_BASE}/wood/wood_planks_ao_1k.jpg`, { isSRGB: false, repeatX: 0.85, repeatY: 0.42, rotation: Math.PI / 2 }),
      loadImg(`${TEX_BASE}/wood/wood_planks_arm_1k.jpg`, { isSRGB: false, repeatX: 0.85, repeatY: 0.42, rotation: Math.PI / 2 }),
      loadImg(`${TEX_BASE}/brass/brass_vase_03_diff_1k.jpg`, { isSRGB: true }),
      loadImg(`${TEX_BASE}/brass/brass_vase_03_arm_1k.jpg`, { isSRGB: false }),
      loadImg(`${TEX_BASE}/brass/brass_vase_03_nor_gl_1k.jpg`, { isSRGB: false }),
    ]);

    const oldSheet = oceanSheetMat;
    oceanSheetMat = buildScrollOceanMaterial({
      wallDiff: wallDiff || fbParch,
      parchPng: parchPng || fbParch,
      inkWash: inkWash || fbWhiteLin,
    });
    parchmentMesh.material = oceanSheetMat;
    oldSheet.dispose();

    if (leatherDiff) leatherMat.map = leatherDiff;
    if (leatherAO) leatherMat.aoMap = leatherAO;
    if (leatherARM) leatherMat.roughnessMap = leatherARM;
    leatherMat.needsUpdate = true;

    if (woodDiff) woodMat.map = woodDiff;
    if (woodAO) woodMat.aoMap = woodAO;
    if (woodARM) woodMat.roughnessMap = woodARM;
    woodMat.needsUpdate = true;

    if (brassDiff) brassMat.map = brassDiff;
    if (brassARM) {
      brassMat.aoMap = brassARM;
      brassMat.roughnessMap = brassARM;
      brassMat.metalnessMap = brassARM;
    }
    if (brassNor) brassMat.normalMap = brassNor;
    brassMat.needsUpdate = true;
  }

  let isOpen = false;
  let animProgress = 0.0;
  const _fwd = new THREE.Vector3();
  const _raycaster = new THREE.Raycaster();
  const _ndc = new THREE.Vector2();
  const _localHit = new THREE.Vector3();

  function setOpen(next) {
    const flag = !!next;
    if (flag === isOpen) return;
    isOpen = flag;
    if (isOpen) {
      buildStaticMiniatures();
      lazyLoadScrollTextures();
      scrollRoot.visible = true;
      miniSyncAccum = MINI_SYNC_INTERVAL_SEC;
      toggleBtn?.classList.add('is-open');
      toggleBtn?.setAttribute('aria-expanded', 'true');
      if (hudPill) hudPill.hidden = false;
      setOrbitEnabled?.(false);
      setCannonsLocked?.(true);
      foley.playOpen();
    } else {
      toggleBtn?.classList.remove('is-open');
      toggleBtn?.setAttribute('aria-expanded', 'false');
      hoveredDestId = null;
      if (hudPill) hudPill.hidden = true;
      if (hoverLabel) hoverLabel.hidden = true;
      setOrbitEnabled?.(true);
      setCannonsLocked?.(false);
      foley.playClose();
    }
  }

  function pickTravelTarget(clientX, clientY) {
    if (!isOpen || animProgress < 0.65) return null;
    _ndc.set((clientX / window.innerWidth) * 2 - 1, -(clientY / window.innerHeight) * 2 + 1);
    _raycaster.setFromCamera(_ndc, camera);

    const hits = _raycaster.intersectObjects(hitTargets, true);
    let bestDest = null;
    for (const h of hits) {
      const id = h.object?.userData?.destinationId;
      if (!id) continue;
      const dest = destinationRegistry.get(id);
      if (dest && (!bestDest || dest.priority > bestDest.priority)) {
        bestDest = dest;
      }
    }
    if (bestDest) return bestDest;

    const pHits = _raycaster.intersectObject(parchmentMesh, false);
    if (pHits.length > 0) {
      _localHit.copy(pHits[0].point);
      tiltPivot.worldToLocal(_localHit);
      const wx = _localHit.x / mapScale + mapCenterX;
      const wz = _localHit.z / mapScale + mapCenterZ;
      if (Math.hypot(wx - mapCenterX, wz - mapCenterZ) <= mapFitRadius * 1.1) {
        let nearDest = null;
        for (const d of destinationRegistry.values()) {
          if (Math.hypot(wx - d.worldAnchor.x, wz - d.worldAnchor.z) < d.radius) {
            if (!nearDest || d.priority > nearDest.priority) nearDest = d;
          }
        }
        if (nearDest) return nearDest;
        return {
          id: 'open_sea',
          type: 'sea',
          x: wx,
          z: wz,
          label: `Open Sea (${Math.abs(Math.round(wz))}${wz <= 0 ? 'N' : 'S'} · ${Math.abs(Math.round(wx))}${wx >= 0 ? 'E' : 'W'})`,
        };
      }
    }
    return null;
  }

  const onBtnClick = (e) => {
    e.stopPropagation();
    toggleBtn?.blur?.();
    if (gameState?.state?.shipyardOpen) return;
    setOpen(!isOpen);
  };

  let lastHoverText = '';
  const onPointerMove = (e) => {
    if (!isOpen || animProgress < 0.65 || !hoverLabel) return;
    const hit = pickTravelTarget(e.clientX, e.clientY);
    if (hit) {
      hoveredDestId = hit.id !== 'open_sea' ? hit.id : null;
      hoverLabel.hidden = false;
      hoverLabel.style.transform = `translate(${e.clientX + 14}px, ${e.clientY - 26}px)`;
      if (lastHoverText !== hit.label) {
        lastHoverText = hit.label;
        hoverLabel.textContent = hit.label;
      }
    } else {
      hoveredDestId = null;
      hoverLabel.hidden = true;
    }
  };

  const onWheel = (e) => {
    if (!isOpen) return;
    e.preventDefault();
    targetTiltDeg = Math.max(MIN_TILT_DEG, Math.min(MAX_TILT_DEG, targetTiltDeg + Math.sign(e.deltaY) * 2.0));
  };

  const onPointerDown = (e) => {
    if (!isOpen || animProgress < 0.65) return;
    if (e.target.closest?.('#scroll-map-btn, #scroll-map-hud, #sea-chart-wrap')) return;
    const hit = pickTravelTarget(e.clientX, e.clientY);
    if (!hit) return;

    e.stopPropagation();
    let destX = 0;
    let destZ = 0;
    let destHeading = ship?.getHeading?.() || 0;
    let toastMsg = '';

    if (hit.travelHook) {
      const res = hit.travelHook();
      destX = res.x;
      destZ = res.z;
      destHeading = res.heading ?? destHeading;
      toastMsg = res.toast || `Sailed to ${hit.label}`;
    } else if (hit.type === 'island' && hit.isl) {
      const berth = getSafeSeaPosition(hit.isl, world?.landGrid);
      destX = berth.x;
      destZ = berth.z;
      destHeading = berth.heading;
      toastMsg = `Sailed to ${hit.label}`;
    } else {
      destX = hit.x;
      destZ = hit.z;
      if (world?.landGrid?.queryLandSDF && world.landGrid.queryLandSDF(destX, destZ) < 18) {
        const len = Math.max(1, Math.hypot(destX, destZ));
        for (let k = 1; k <= 8; k++) {
          const sx = destX - (destX / len) * k * 14;
          const sz = destZ - (destZ / len) * k * 14;
          if (world.landGrid.queryLandSDF(sx, sz) >= 18) {
            destX = sx;
            destZ = sz;
            break;
          }
        }
      }
      if (ship?.position) {
        destHeading = Math.atan2(destX - ship.position.x, destZ - ship.position.z);
      }
      toastMsg = `Course set — ${hit.label}`;
    }

    onTravel?.(destX, destZ, destHeading, toastMsg);
    setOpen(false);
  };

  toggleBtn?.addEventListener('click', onBtnClick);
  window.addEventListener('pointermove', onPointerMove, { passive: true });
  window.addEventListener('pointerdown', onPointerDown, true);
  window.addEventListener('wheel', onWheel, { passive: false });

  return {
    isOpen: () => isOpen,
    open: () => setOpen(true),
    close: () => setOpen(false),
    toggle: () => setOpen(!isOpen),
    getTiltDeg: () => currentTiltDeg,
    registerDestination,
    getDestinations: () => Array.from(destinationRegistry.values()),
    update(dt, elapsedTime) {
      const target = isOpen ? 1.0 : 0.0;
      if (animProgress !== target) {
        const step = dt * UNROLL_SPEED;
        if (animProgress < target) animProgress = Math.min(target, animProgress + step);
        else animProgress = Math.max(target, animProgress - step);
      }
      if (animProgress <= 0.001 && !isOpen) {
        if (scrollRoot.visible) scrollRoot.visible = false;
        return;
      }

      const ease = 1 - Math.pow(1 - animProgress, 3);
      uUnroll.value = ease;
      // Restrained diegetic brass/ember lantern pulse on Harbor Dock + smooth hover fade on islands
      uDockPulse.value = 0.28 + 0.14 * Math.sin(elapsedTime * 2.4);
      for (const [destId, uH] of destHoverUniforms) {
        const tgt = destId === hoveredDestId ? 1.0 : 0.0;
        uH.value += (tgt - uH.value) * Math.min(1, dt * 10.0);
      }
      backdropMat.opacity = ease * 0.62;
      compassMesh.visible = ease > 0.25;
      compassMat.opacity = Math.min(1, (ease - 0.25) / 0.35);

      currentTiltDeg += (targetTiltDeg - currentTiltDeg) * Math.min(1, dt * 9.0);
      tiltPivot.rotation.x = THREE.MathUtils.degToRad(
        Math.max(MIN_TILT_DEG, Math.min(MAX_TILT_DEG, currentTiltDeg))
      );

      _fwd.set(0, 0, -1).applyQuaternion(camera.quaternion);
      scrollRoot.position.copy(camera.position).addScaledVector(_fwd, SCROLL_DIST);
      scrollRoot.quaternion.copy(camera.quaternion);
      const aspectFit = Math.min(1.0, (camera.aspect / 1.65) * 0.96);
      scrollRoot.scale.setScalar(aspectFit * (0.94 + ease * 0.06));

      const curHalfW = SCROLL_W * 0.5 * Math.max(0.04, ease);
      rollerL.position.x = -curHalfW;
      rollerR.position.x = curHalfW;
      const rollAngle = (1 - ease) * Math.PI * 3.4;
      rollerL.rotation.z = rollAngle;
      rollerR.rotation.z = -rollAngle;

      const showStraps = ease < 0.72;
      strapL.visible = showStraps;
      strapR.visible = showStraps;
      if (showStraps) {
        const off = 0.08 + ease * curHalfW * 0.85;
        strapL.position.set(-off, 0.012, 0);
        strapR.position.set(off, 0.012, 0);
      }

      for (let i = 0; i < islandMiniEntries.length; i++) {
        const entry = islandMiniEntries[i];
        entry.group.visible = Math.abs(entry.localX) <= curHalfW - 0.05;
      }

      miniSyncAccum += dt;
      if (miniSyncAccum < MINI_SYNC_INTERVAL_SEC) return;
      miniSyncAccum = 0;

      const curShipId = ship?.shipDef?.id || 'player';
      if (miniaturesBuilt && curShipId !== playerMiniShipId) buildPlayerMiniature();
      if (playerMini && ship?.position) {
        const px = worldToMapX(ship.position.x);
        playerMini.visible = Math.abs(px) <= curHalfW - 0.04;
        playerMini.position.set(px, 0.014, worldToMapZ(ship.position.z));
        playerMini.rotation.y = ship.getHeading?.() || 0;
      }

      // Solid opaque S++ alive enemy ships (zero crates, zero barrels, zero holograms!)
      const enemyList = enemiesProxy?.getEnemiesList ? enemiesProxy.getEnemiesList() : null;
      const locked = enemiesProxy?.getLockedEnemy ? enemiesProxy.getLockedEnemy() : null;
      if (miniaturesBuilt && enemyList) {
        for (let i = 0; i < enemyList.length; i++) {
          const e = enemyList[i];
          if (!e) continue;
          let rec = enemyMinis.get(e.id);
          if (!rec && e.hullGroup) {
            const g = new THREE.Group();
            const isBoss = !!e.def?.isBoss;
            const eProxy = buildReadOnlyMiniatureProxy(e.hullGroup, {
              skipNameRe: /lantern|light|trail|ribbon|aura|ghost/i,
              targetMatFactory: (o) =>
                makeSolidShipMiniMat(
                  Array.isArray(o.material) ? o.material[0] : o.material,
                  isBoss ? 0xffbf42 : 0xff3b28,
                  isBoss ? 0.85 : 0.78
                ),
            });
            eProxy.scale.setScalar(mapScale * (isBoss ? 4.9 : 4.1));
            g.add(eProxy);
            g.renderOrder = 927;
            miniatureRoot.add(g);
            rec = { group: g, proxy: eProxy, isBoss };
            enemyMinis.set(e.id, rec);
          }
          if (rec) {
            const alive = e.state === 'alive' && e.pivot;
            if (!alive) {
              rec.group.visible = false;
            } else {
              const ex = worldToMapX(e.pivot.position.x);
              rec.group.visible = Math.abs(ex) <= curHalfW - 0.04;
              rec.group.position.set(ex, 0.014, worldToMapZ(e.pivot.position.z));
              rec.group.rotation.y = e.heading || 0;
              const isLocked = locked && e.id === locked.id;
              const baseS = rec.isBoss ? 4.9 : 4.1;
              rec.proxy.scale.setScalar(mapScale * (isLocked ? baseS * (1.14 + Math.sin(elapsedTime * 5.0) * 0.06) : baseS));
            }
          }
        }
      }
    },
    dispose() {
      toggleBtn?.removeEventListener('click', onBtnClick);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerdown', onPointerDown, true);
      window.removeEventListener('wheel', onWheel);
      scene.remove(scrollRoot);
    },
  };
}
