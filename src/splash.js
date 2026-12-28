import * as THREE from 'three/webgpu';
import { attribute, color, float, Fn, texture, uniform, uv, vec4 } from 'three/tsl';
import { getWaveHeightAt } from './ocean.js';
import { appendHullDiscardCheck, isPointInsideAnyHull } from './hullMask.js';

const GRAVITY = 26.0;
const STREAK_TIME = 0.035;
const WIND_DRIFT_X = -1.9;
const WIND_DRIFT_Z = -0.8;
const MAX_ACTIVE_SPLASHES = 20;

const _baseWaterColor = new THREE.Color(0x7f9bb3);
const _tempColor = new THREE.Color();

// Cached procedural textures (created lazily once)
let _mistTexture = null;
let _foamTexture = null;
let _foamGeo = null;

const _activeSplashes = [];

/**
 * Generates a soft low-contrast radial gradient texture for sea-spray mist sprites.
 */
function getMistTexture() {
  if (_mistTexture) return _mistTexture;
  const size = 128;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const grad = ctx.createRadialGradient(size / 2, size / 2, 0, size / 2, size / 2, size / 2);
  grad.addColorStop(0.0, 'rgba(205, 224, 240, 0.92)');
  grad.addColorStop(0.32, 'rgba(155, 182, 206, 0.48)');
  grad.addColorStop(0.68, 'rgba(110, 140, 168, 0.14)');
  grad.addColorStop(1.0, 'rgba(80, 108, 134, 0.0)');
  ctx.fillStyle = grad;
  ctx.fillRect(0, 0, size, size);
  _mistTexture = new THREE.CanvasTexture(canvas);
  _mistTexture.needsUpdate = true;
  return _mistTexture;
}

/**
 * Generates an organic cellular/FBM broken seafoam CanvasTexture with NO hard
 * geometric circular edge so Stage 4 foam patches dissolve organically into dark waves.
 */
function getFoamTexture() {
  if (_foamTexture) return _foamTexture;
  const size = 256;
  const canvas = document.createElement('canvas');
  canvas.width = size;
  canvas.height = size;
  const ctx = canvas.getContext('2d');
  const img = ctx.createImageData(size, size);
  const data = img.data;

  // Deterministic tile-free pseudo-noise helpers for cellular broken foam webbing
  const hash2 = (x, y) => {
    const h = Math.sin(x * 127.1 + y * 311.7) * 43758.5453123;
    return h - Math.floor(h);
  };
  const valueNoise = (x, y) => {
    const ix = Math.floor(x);
    const iy = Math.floor(y);
    const fx = x - ix;
    const fy = y - iy;
    const ux = fx * fx * (3 - 2 * fx);
    const uy = fy * fy * (3 - 2 * fy);
    const a = hash2(ix, iy);
    const b = hash2(ix + 1, iy);
    const c = hash2(ix, iy + 1);
    const d = hash2(ix + 1, iy + 1);
    return a + (b - a) * ux + (c - a) * uy + (a - b - c + d) * ux * uy;
  };
  const fbm = (x, y) =>
    valueNoise(x, y) * 0.5 +
    valueNoise(x * 2.13 + 5.7, y * 2.13 - 3.2) * 0.28 +
    valueNoise(x * 4.41 - 1.9, y * 4.41 + 8.1) * 0.14 +
    valueNoise(x * 8.83 + 3.4, y * 8.83 + 2.6) * 0.08;

  for (let py = 0; py < size; py++) {
    for (let px = 0; px < size; px++) {
      const nx = (px / size) * 2 - 1;
      const ny = (py / size) * 2 - 1;
      const r = Math.hypot(nx, ny);
      const nLow = fbm(nx * 2.6 + 4.1, ny * 2.6 - 2.3);
      const nCell = Math.abs(valueNoise(nx * 7.8 + nLow * 1.9, ny * 7.8 - nLow * 1.6) - 0.5) * 2.0;

      // Irregularly warped radial envelope (eliminates any circular border)
      const warpedR = r + (nLow - 0.5) * 0.58;
      const edgeFade = Math.max(0, Math.min(1, 1 - (warpedR - 0.18) / 0.72));
      const smoothEdge = edgeFade * edgeFade * (3 - 2 * edgeFade);

      // Lacy aerated foam webbing: bright streaks with dark seawater openings
      const coreChurn = Math.max(0, 1 - warpedR * 2.1) * 0.45;
      const web = Math.pow(Math.max(0, 1 - nCell * 1.15), 1.6) * 0.85 + (nLow * 0.35);
      const alpha = Math.max(0, Math.min(1, smoothEdge * (web + coreChurn)));

      const idx = (py * size + px) * 4;
      data[idx] = 204;
      data[idx + 1] = 221;
      data[idx + 2] = 234;
      data[idx + 3] = Math.round(alpha * 225);
    }
  }
  ctx.putImageData(img, 0, 0);
  _foamTexture = new THREE.CanvasTexture(canvas);
  _foamTexture.needsUpdate = true;
  return _foamTexture;
}

function getFoamGeometry() {
  if (_foamGeo) return _foamGeo;
  _foamGeo = new THREE.PlaneGeometry(1, 1, 1, 1);
  _foamGeo.rotateX(-Math.PI / 2);
  return _foamGeo;
}

function disposeSplash(splash) {
  splash.scene.remove(splash.group);
  splash.lineGeo.dispose();
  splash.lineMat.dispose();
  for (const m of splash.mistSprites) {
    m.sprite.material.dispose();
  }
  splash.foamMat.dispose();
}

/**
 * Spawns a 4-stage liquid ocean impact splash at `position` (snapped to live wave height):
 *  - Stage 1: `600 * scale` velocity-stretched liquid crown jets (`THREE.LineSegments`)
 *  - Stage 2: Translucent wet seawater shading (`#7f9bb3` base, `flashColor` for first 180ms)
 *  - Stage 3: 16 wind-drifted soft sea-spray mist sprites (`opacity: 0.11`, 2.2s)
 *  - Stage 4: Organic cellular/FBM churning surface foam patch (`y = waveHeight + 0.08`, 3.5s)
 */
export function spawnOceanSplash(scene, position, scale = 1.0, flashColor = 0xd8ecff) {
  // Enforce cap so intense double-broadsides + lightning never stall integrated GPUs
  while (_activeSplashes.length >= MAX_ACTIVE_SPLASHES) {
    disposeSplash(_activeSplashes.shift());
  }

  const group = new THREE.Group();
  group.name = 'OceanSplash4Stage';
  const ox = position.x;
  const oz = position.z;
  const baseY = position.y !== undefined ? position.y : 0;

  // ── Stages 1 & 2: Velocity-Stretched Liquid Crown Jets (THREE.LineSegments) ──
  const count = Math.max(80, Math.round(600 * scale));
  const posArr = new Float32Array(count * 2 * 3);
  const colArr = new Float32Array(count * 2 * 3);
  const alphaArr = new Float32Array(count * 2);

  const px = new Float32Array(count);
  const py = new Float32Array(count);
  const pz = new Float32Array(count);
  const vx = new Float32Array(count);
  const vy = new Float32Array(count);
  const vz = new Float32Array(count);
  const maxLife = new Float32Array(count);

  const flashCol = new THREE.Color(flashColor);

  for (let i = 0; i < count; i++) {
    const az = Math.random() * Math.PI * 2;
    const isCentralGeyser = i >= count * 0.68;

    let upSpeed;
    let radSpeed;
    let spawnRad;

    if (isCentralGeyser) {
      // Tall central erupting geyser column
      const tilt = (Math.random() * 11 * Math.PI) / 180;
      upSpeed = (18 + Math.random() * 11) * scale;
      radSpeed = Math.tan(tilt) * upSpeed;
      spawnRad = Math.random() * 0.85 * scale;
    } else {
      // V-shaped angled liquid water crown (15°–38°)
      const tilt = ((15 + Math.random() * 23) * Math.PI) / 180;
      upSpeed = (14 + Math.random() * 11) * scale;
      radSpeed = Math.tan(tilt) * upSpeed;
      spawnRad = (0.4 + Math.random() * 1.15) * scale;
    }

    const sx = ox + Math.cos(az) * spawnRad;
    const sz = oz + Math.sin(az) * spawnRad;
    px[i] = sx;
    py[i] = baseY + 0.08 + Math.random() * 0.35;
    pz[i] = sz;

    vx[i] = Math.cos(az) * radSpeed;
    vy[i] = upSpeed;
    vz[i] = Math.sin(az) * radSpeed;
    maxLife[i] = 1.6 + Math.random() * 1.4;

    const p6 = i * 6;
    posArr[p6] = sx;
    posArr[p6 + 1] = py[i];
    posArr[p6 + 2] = pz[i];
    posArr[p6 + 3] = sx;
    posArr[p6 + 4] = py[i];
    posArr[p6 + 5] = pz[i];

    colArr[p6] = flashCol.r;
    colArr[p6 + 1] = flashCol.g;
    colArr[p6 + 2] = flashCol.b;
    colArr[p6 + 3] = _baseWaterColor.r;
    colArr[p6 + 4] = _baseWaterColor.g;
    colArr[p6 + 5] = _baseWaterColor.b;

    alphaArr[i * 2] = 0.72;
    alphaArr[i * 2 + 1] = 0.14;
  }

  const lineGeo = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(posArr, 3);
  const colAttr = new THREE.BufferAttribute(colArr, 3);
  const alphaAttr = new THREE.BufferAttribute(alphaArr, 1);
  posAttr.setUsage(THREE.DynamicDrawUsage);
  colAttr.setUsage(THREE.DynamicDrawUsage);
  alphaAttr.setUsage(THREE.DynamicDrawUsage);
  lineGeo.setAttribute('position', posAttr);
  lineGeo.setAttribute('aColor', colAttr);
  lineGeo.setAttribute('aAlpha', alphaAttr);

  const lineMat = new THREE.LineBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.NormalBlending,
  });
  lineMat.fragmentNode = vec4(attribute('aColor', 'vec3'), attribute('aAlpha', 'float'));

  const lines = new THREE.LineSegments(lineGeo, lineMat);
  lines.frustumCulled = false;
  lines.renderOrder = 5;
  group.add(lines);

  // ── Stage 3: 16 Wind-Drifted Sea-Spray Mist Billboards (opacity 0.11, 2.2s) ──
  const mistTex = getMistTexture();
  const mistSprites = [];
  for (let i = 0; i < 16; i++) {
    const mat = new THREE.SpriteMaterial({
      map: mistTex,
      color: flashCol.clone().lerp(_baseWaterColor, 0.45),
      transparent: true,
      opacity: 0.11,
      depthWrite: false,
    });
    const sprite = new THREE.Sprite(mat);
    const angle = Math.random() * Math.PI * 2;
    const rad = (0.4 + Math.random() * 2.8) * scale;
    sprite.position.set(
      ox + Math.cos(angle) * rad,
      baseY + (1.0 + Math.random() * 3.8) * scale,
      oz + Math.sin(angle) * rad
    );
    const startSize = (3.4 + Math.random() * 4.2) * scale;
    sprite.scale.set(startSize, startSize * (0.85 + Math.random() * 0.35), 1);
    sprite.renderOrder = 4;
    group.add(sprite);

    mistSprites.push({
      sprite,
      vx: Math.cos(angle) * (0.9 + Math.random() * 1.4) * scale + WIND_DRIFT_X * 1.4,
      vy: (0.7 + Math.random() * 1.4) * scale,
      vz: Math.sin(angle) * (0.9 + Math.random() * 1.4) * scale + WIND_DRIFT_Z * 1.4,
      startSize,
      endSize: startSize * (2.25 + Math.random() * 0.85),
    });
  }

  // ── Stage 4: Organic Churning Surface Foam Patch (y = waveHeight + 0.08, 3.5s) ──
  const uFoamOpacity = uniform(0.72);
  const foamTex = getFoamTexture();
  const foamMat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    polygonOffset: true,
    polygonOffsetFactor: -2,
  });
  const foamFrag = Fn(() => {
    const t = texture(foamTex, uv());
    const col = t.rgb.mul(color(0xcfe0ec));
    const a = t.a.mul(uFoamOpacity);
    appendHullDiscardCheck();
    return vec4(col, a);
  });
  foamMat.fragmentNode = foamFrag();
  const foamMesh = new THREE.Mesh(getFoamGeometry(), foamMat);
  const foamStartSize = 5.4 * scale;
  const foamEndSize = 16.5 * scale;
  foamMesh.position.set(ox, baseY + 0.08, oz);
  foamMesh.rotation.y = Math.random() * Math.PI * 2;
  foamMesh.scale.set(foamStartSize, 1, foamStartSize);
  foamMesh.renderOrder = 3;
  group.add(foamMesh);

  scene.add(group);

  _activeSplashes.push({
    scene,
    group,
    originX: ox,
    originZ: oz,
    scale,
    age: 0,
    maxAge: 3.5,
    flashColor: flashCol,
    count,
    px, py, pz, vx, vy, vz, maxLife,
    posAttr, colAttr, alphaAttr,
    lineGeo, lineMat, lines,
    mistSprites,
    foamMesh, foamMat, uFoamOpacity, foamStartSize, foamEndSize,
  });
}

/**
 * Advances all active 4-stage liquid ocean splashes each animation frame.
 */
export function updateSplashes(dt, elapsedTime) {
  for (let sIdx = _activeSplashes.length - 1; sIdx >= 0; sIdx--) {
    const s = _activeSplashes[sIdx];
    s.age += dt;

    if (s.age >= s.maxAge) {
      disposeSplash(s);
      _activeSplashes.splice(sIdx, 1);
      continue;
    }

    // ── Update Stages 1 & 2: Ballistic liquid streaks with 180ms flash shading ──
    const flashMix = s.age < 0.18 ? 1.0 - s.age / 0.18 : 0.0;
    const flashFactor = flashMix * flashMix;
    _tempColor.copy(_baseWaterColor).lerp(s.flashColor, flashFactor);

    if (s.age < 2.8) {
      const pArr = s.posAttr.array;
      const cArr = s.colAttr.array;
      const aArr = s.alphaAttr.array;
      let anyVisible = false;

      for (let i = 0; i < s.count; i++) {
        s.vy[i] -= GRAVITY * dt;
        s.vx[i] += WIND_DRIFT_X * dt;
        s.vz[i] += WIND_DRIFT_Z * dt;

        s.px[i] += s.vx[i] * dt;
        s.py[i] += s.vy[i] * dt;
        s.pz[i] += s.vz[i] * dt;

        const waveY = getWaveHeightAt(s.px[i], s.pz[i], elapsedTime);
        const heightAboveWave = s.py[i] - waveY;
        const lifeNorm = 1.0 - s.age / s.maxLife;
        const waveFade = Math.max(0, Math.min(1, (heightAboveWave + 0.65) / 1.25));
        const inHull = isPointInsideAnyHull(s.px[i], s.py[i], s.pz[i]);
        const headAlpha = inHull ? 0 : Math.max(0, lifeNorm) * waveFade * 0.72;

        if (headAlpha > 0.005) anyVisible = true;

        const p6 = i * 6;
        pArr[p6] = s.px[i];
        pArr[p6 + 1] = s.py[i];
        pArr[p6 + 2] = s.pz[i];
        // Velocity-stretched liquid trail connecting pos to pos - velocity * 0.035
        pArr[p6 + 3] = s.px[i] - s.vx[i] * STREAK_TIME;
        pArr[p6 + 4] = s.py[i] - s.vy[i] * STREAK_TIME;
        pArr[p6 + 5] = s.pz[i] - s.vz[i] * STREAK_TIME;

        // Head carries wet seawater + brief initial flash; tail fades softly darker
        cArr[p6] = _tempColor.r;
        cArr[p6 + 1] = _tempColor.g;
        cArr[p6 + 2] = _tempColor.b;
        cArr[p6 + 3] = _baseWaterColor.r * 0.78;
        cArr[p6 + 4] = _baseWaterColor.g * 0.78;
        cArr[p6 + 5] = _baseWaterColor.b * 0.78;

        aArr[i * 2] = headAlpha;
        aArr[i * 2 + 1] = headAlpha * 0.14;
      }

      s.lines.visible = anyVisible;
      s.posAttr.needsUpdate = true;
      s.colAttr.needsUpdate = true;
      s.alphaAttr.needsUpdate = true;
    } else {
      s.lines.visible = false;
    }

    // ── Update Stage 3: Wind-drifted sea-spray mist billboards (2.2s lifetime) ──
    const mistT = s.age / 2.2;
    if (mistT < 1.0) {
      const mistFade =
        Math.min(1, s.age / 0.14) * Math.pow(Math.max(0, 1 - mistT), 1.4);
      const mistAlpha = 0.11 * mistFade;
      for (const m of s.mistSprites) {
        m.sprite.position.x += m.vx * dt;
        m.sprite.position.y += m.vy * dt;
        m.sprite.position.z += m.vz * dt;
        m.vy *= Math.exp(-dt * 1.15);
        const sz = m.startSize + (m.endSize - m.startSize) * mistT;
        m.sprite.scale.set(sz, sz * 0.92, 1);
        m.sprite.material.opacity = mistAlpha;
        m.sprite.visible = !isPointInsideAnyHull(m.sprite.position.x, m.sprite.position.y, m.sprite.position.z);
      }
    } else {
      for (const m of s.mistSprites) m.sprite.visible = false;
    }

    // ── Update Stage 4: Organic cellular/FBM surface foam patch (3.5s lifetime) ──
    const foamT = s.age / 3.5;
    const waveY = getWaveHeightAt(s.originX, s.originZ, elapsedTime);
    const sz = s.foamStartSize + (s.foamEndSize - s.foamStartSize) * (1 - Math.pow(1 - foamT, 2.2));
    s.foamMesh.position.y = waveY + 0.08;
    s.foamMesh.scale.set(sz, 1, sz);
    const foamIn = Math.min(1, s.age / 0.12);
    const foamOut = Math.pow(Math.max(0, 1 - foamT), 1.65);
    s.uFoamOpacity.value = 0.72 * foamIn * foamOut;
  }
}
