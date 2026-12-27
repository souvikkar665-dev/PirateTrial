import * as THREE from 'three/webgpu';
import {
  abs,
  attribute,
  cameraPosition,
  clamp,
  color,
  cos,
  cross,
  dot,
  float,
  Fn,
  length,
  max,
  min,
  mix,
  mx_noise_float,
  normalize,
  positionLocal,
  positionWorld,
  pow,
  reflect,
  sin,
  smoothstep,
  transformNormalToView,
  uniform,
  uv,
  varying,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';

const OCEAN_SIZE = 1800;
const OCEAN_SEGMENTS = 220;
const GRID_CELL = OCEAN_SIZE / OCEAN_SEGMENTS;

/**
 * Directional Unreal Engine 5 storm wave spectrum (CPU + GPU synced):
 *  - 2 massive primary storm swells (wavelength 94–118 units, height 2.76–3.20 units)
 *  - 4 medium angled cross-waves (wavelength 26.5–46 units, height 0.82–1.24 units)
 * Total sum(k * steepness) ≈ 0.59 < 1.0 guarantees crisp trochoidal crests with
 * zero self-intersection or pinching across the entire storm sea.
 */
export const WAVE_COMPONENTS = [
  // 2 Massive Primary Storm Swells (k = 2π/λ)
  { dirX: 0.8988, dirZ: 0.4384, amp: 1.60, k: 0.05325, speed: 1.12, steepness: 2.00 }, // λ = 118m, H = 3.20m (26°)
  { dirX: -0.3907, dirZ: 0.9205, amp: 1.38, k: 0.06684, speed: 1.28, steepness: 1.65 }, // λ = 94m,  H = 2.76m (113°)
  // 4 Medium Angled Cross-Waves
  { dirX: 0.9455, dirZ: -0.3256, amp: 0.62, k: 0.13659, speed: 1.76, steepness: 0.72 }, // λ = 46m,  H = 1.24m (-19°)
  { dirX: 0.2756, dirZ: -0.9613, amp: 0.52, k: 0.16535, speed: 2.02, steepness: 0.58 }, // λ = 38m,  H = 1.04m (-74°)
  { dirX: -0.7771, dirZ: -0.6293, amp: 0.44, k: 0.20268, speed: 2.34, steepness: 0.46 }, // λ = 31m,  H = 0.88m (-141°)
  { dirX: 0.4695, dirZ: 0.8829, amp: 0.41, k: 0.23710, speed: 2.58, steepness: 0.36 }, // λ = 26.5m, H = 0.82m (62°)
];

export const MAX_WAVE_AMP = WAVE_COMPONENTS.reduce((sum, w) => sum + w.amp, 0);

const WAKE_NODE_COUNT = 22;
const WAKE_MAX_AGE = 2.2;
const WAKE_EMIT_INTERVAL = 0.105;
const WAKE_SPREAD_RATE = 1.3;
const WAKE_MAX_OPACITY = 0.30;
const WAKE_ASH_COLOR = 0x63798a;

const smoothstepJS = (low, high, x) => {
  const t = Math.max(0, Math.min(1, (x - low) / Math.max(0.0001, high - low)));
  return t * t * (3 - 2 * t);
};

/**
 * Lightweight 22-node world-space curved seafoam wake ribbon shared by the player
 * ship and every active enemy warship.
 *  - Pinned at exact world (x, z) breadcrumbs (curves naturally when turning)
 *  - Vertical position tracks live Gerstner wave height (`y = waveHeight + 0.05`)
 *  - Width spreads smoothly (`spread += dt * 1.3`) as bubbles age out over 2.2s
 *  - Emission scales by live forward speed (`smoothstep(0.5, maxSpeed * 0.6, speed)`)
 *    and drops to 0 when stopped so existing foam dissolves completely in 2.2s
 *  - Muted stormy ash-silver tint (#63798a), fine cellular bubble breakup, capped <= 0.30 opacity
 */
export function createShipWakeRibbon(scene, options = {}) {
  let halfWidthBase = Math.max(1.8, (options.beam || 8) * 0.42);
  let sternOffset = Math.max(4.5, (options.halfLength || 15) * 0.56);
  const maxAge = options.maxAge ?? WAKE_MAX_AGE;

  // 3 vertices per cross-section (port, center, starboard) so wide trails conform to rolling wave crests
  const vertCount = WAKE_NODE_COUNT * 3;
  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const alphas = new Float32Array(vertCount);
  const indices = [];

  for (let i = 0; i < WAKE_NODE_COUNT - 1; i++) {
    const r0 = i * 3;
    const r1 = (i + 1) * 3;
    // Left half strip (port -> center)
    indices.push(r0, r1, r0 + 1);
    indices.push(r0 + 1, r1, r1 + 1);
    // Right half strip (center -> starboard)
    indices.push(r0 + 1, r1 + 1, r0 + 2);
    indices.push(r0 + 2, r1 + 1, r1 + 2);
  }

  const geo = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(positions, 3);
  const uvAttr = new THREE.BufferAttribute(uvs, 2);
  const alphaAttr = new THREE.BufferAttribute(alphas, 1);
  posAttr.setUsage(THREE.DynamicDrawUsage);
  uvAttr.setUsage(THREE.DynamicDrawUsage);
  alphaAttr.setUsage(THREE.DynamicDrawUsage);

  geo.setAttribute('position', posAttr);
  geo.setAttribute('uv', uvAttr);
  geo.setAttribute('aWakeAlpha', alphaAttr);
  geo.setIndex(indices);

  const uTime = uniform(0);
  const aWakeAlpha = attribute('aWakeAlpha', 'float');
  const vWakeAlpha = varying(aWakeAlpha, 'vWakeAlpha');

  const wakeFrag = Fn(() => {
    const wuv = uv();
    const across = wuv.x; // 0 = port outer edge, 0.5 = centerline, 1 = starboard outer edge
    const arcLen = wuv.y; // cumulative world-pinned trail coordinate

    // Feather outer edges to 0 + form natural dual turbulent wake ribbons behind hull
    const outerFade = smoothstep(float(0.0), float(0.16), across)
      .mul(float(1.0).sub(smoothstep(float(0.84), float(1.0), across)));
    const twinDist = min(abs(across.sub(0.24)), abs(across.sub(0.76)));
    const twinBands = float(1.0).sub(smoothstep(float(0.08), float(0.26), twinDist));
    const centerLace = float(1.0).sub(smoothstep(float(0.0), float(0.36), abs(across.sub(0.5)))).mul(0.72);
    const ribbonProfile = max(twinBands, centerLace).mul(outerFade);

    // Fine cellular bubble noise locked to world-space arc coordinate
    const p1 = vec2(across.mul(5.2), arcLen.mul(0.28).add(uTime.mul(0.08)));
    const p2 = vec2(across.mul(11.4).add(7.3), arcLen.mul(0.62).sub(uTime.mul(0.11)));
    const fbm = mx_noise_float(p1).mul(0.5).add(0.5);
    const cellA = mx_noise_float(p2);
    const cellB = mx_noise_float(p2.mul(1.9).add(vec2(-4.1, 9.7)));
    const bubbleA = float(1.0).sub(smoothstep(float(0.0), float(0.58), abs(cellA)));
    const bubbleB = float(1.0).sub(smoothstep(float(0.0), float(0.52), abs(cellB)));
    const foamBreakup = smoothstep(
      float(0.14),
      float(0.56),
      fbm.mul(0.46).add(bubbleA.mul(0.32)).add(bubbleB.mul(0.22))
    );

    const alpha = clamp(
      ribbonProfile.mul(foamBreakup).mul(vWakeAlpha).mul(float(WAKE_MAX_OPACITY)),
      0.0,
      float(WAKE_MAX_OPACITY)
    );
    return vec4(color(WAKE_ASH_COLOR), alpha);
  });

  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    fog: true,
    polygonOffset: true,
    polygonOffsetFactor: -4,
    polygonOffsetUnits: -4,
  });
  mat.fragmentNode = wakeFrag();

  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = options.name || 'WorldSpaceWakeRibbon';
  mesh.frustumCulled = false;
  mesh.renderOrder = 2;
  mesh.visible = false;
  scene.add(mesh);

  // Pre-allocate 22 breadcrumb nodes (index 0 = live stern head, index 21 = oldest tail)
  const nodes = Array.from({ length: WAKE_NODE_COUNT }, () => ({
    x: 0,
    z: 0,
    rx: 1,
    rz: 0,
    baseHalfW: halfWidthBase,
    spread: 0,
    age: maxAge + 1,
    strength: 0,
    arcDist: 0,
  }));

  let initialized = false;
  let emitTimer = 0;
  let totalArc = 0;
  let lastAnchorX = 0;
  let lastAnchorZ = 0;

  function reset() {
    initialized = false;
    emitTimer = 0;
    totalArc = 0;
    for (let i = 0; i < WAKE_NODE_COUNT; i++) {
      nodes[i].age = maxAge + 1;
      nodes[i].strength = 0;
      nodes[i].spread = 0;
      alphas[i * 3] = 0;
      alphas[i * 3 + 1] = 0;
      alphas[i * 3 + 2] = 0;
    }
    alphaAttr.needsUpdate = true;
    mesh.visible = false;
  }

  function setDimensions(beam, halfLength) {
    halfWidthBase = Math.max(1.8, (beam || 8) * 0.42);
    sternOffset = Math.max(4.5, (halfLength || 15) * 0.56);
  }

  function update(elapsedTime, dt, shipPos, forward, right, currentSpeed, maxSpeed = 14) {
    uTime.value = elapsedTime;
    const stepDt = Math.min(Math.max(dt, 0), 0.1);
    const sx = shipPos.x - forward.x * sternOffset;
    const sz = shipPos.z - forward.z * sternOffset;
    const wakeStrength = smoothstepJS(0.5, Math.max(1.2, maxSpeed * 0.6), Math.max(0, currentSpeed));

    // Reset if uninitialized or after a sudden teleport / respawn jump
    if (!initialized || Math.hypot(sx - lastAnchorX, sz - lastAnchorZ) > 45) {
      for (let i = 0; i < WAKE_NODE_COUNT; i++) {
        const n = nodes[i];
        n.x = sx;
        n.z = sz;
        n.rx = right.x;
        n.rz = right.z;
        n.baseHalfW = halfWidthBase;
        n.spread = 0;
        n.age = i === 0 && wakeStrength > 0.001 ? 0 : maxAge + 1;
        n.strength = i === 0 ? wakeStrength : 0;
        n.arcDist = 0;
      }
      lastAnchorX = sx;
      lastAnchorZ = sz;
      initialized = true;
      emitTimer = 0;
    } else {
      // Advance age & widen existing world-space foam breadcrumbs
      for (let i = 0; i < WAKE_NODE_COUNT; i++) {
        const n = nodes[i];
        if (n.age <= maxAge) {
          n.age += stepDt;
          n.spread += stepDt * WAKE_SPREAD_RATE;
        }
      }

      const movedDist = Math.hypot(sx - lastAnchorX, sz - lastAnchorZ);
      emitTimer += stepDt;
      const emitSpacing = Math.max(1.15, Math.min(3.2, halfWidthBase * 0.55));
      if (wakeStrength > 0.001 && (movedDist >= emitSpacing || emitTimer >= WAKE_EMIT_INTERVAL)) {
        totalArc += movedDist;
        const recycled = nodes.pop();
        recycled.x = lastAnchorX;
        recycled.z = lastAnchorZ;
        recycled.rx = nodes[0].rx;
        recycled.rz = nodes[0].rz;
        recycled.baseHalfW = nodes[0].baseHalfW;
        recycled.spread = nodes[0].spread;
        const prevAlive = nodes[0].strength > 0.001 && nodes[0].age < maxAge;
        recycled.age = prevAlive ? nodes[0].age : maxAge + 1;
        recycled.strength = prevAlive ? nodes[0].strength : 0;
        recycled.arcDist = Math.max(0, totalArc - movedDist);
        nodes.splice(1, 0, recycled);

        lastAnchorX = sx;
        lastAnchorZ = sz;
        emitTimer = 0;
      }

      // Pin head node ONLY while moving; when stopped keep all existing nodes aging to 0 over 2.2s
      const head = nodes[0];
      if (wakeStrength > 0.001) {
        head.x = sx;
        head.z = sz;
        head.rx = right.x;
        head.rz = right.z;
        head.baseHalfW = halfWidthBase;
        head.spread = 0;
        head.age = 0;
        head.strength = wakeStrength;
        head.arcDist = totalArc;
      }
    }

    let anyVisible = false;
    for (let i = 0; i < WAKE_NODE_COUNT; i++) {
      const n = nodes[i];
      const life = Math.max(0, 1 - n.age / maxAge);
      // Softly ramp in right behind stern (i=0) and dissolve completely to 0 by 2.2s
      const headSoft = i === 0 ? 0.85 : 1.0;
      const tailFade = Math.pow(life, 1.35) * headSoft * n.strength;
      if (tailFade > 0.003) anyVisible = true;

      const halfW = n.baseHalfW + n.spread;
      const lx = n.x - n.rx * halfW;
      const lz = n.z - n.rz * halfW;
      const rxP = n.x + n.rx * halfW;
      const rzP = n.z + n.rz * halfW;

      const ly = getWaveHeightAt(lx, lz, elapsedTime) + 0.05;
      const cy = getWaveHeightAt(n.x, n.z, elapsedTime) + 0.05;
      const ry = getWaveHeightAt(rxP, rzP, elapsedTime) + 0.05;

      const vi = i * 3;
      const v3 = vi * 3;
      positions[v3] = lx;     positions[v3 + 1] = ly; positions[v3 + 2] = lz;
      positions[v3 + 3] = n.x; positions[v3 + 4] = cy; positions[v3 + 5] = n.z;
      positions[v3 + 6] = rxP; positions[v3 + 7] = ry; positions[v3 + 8] = rzP;

      const u2 = vi * 2;
      uvs[u2] = 0.0; uvs[u2 + 1] = n.arcDist;
      uvs[u2 + 2] = 0.5; uvs[u2 + 3] = n.arcDist;
      uvs[u2 + 4] = 1.0; uvs[u2 + 5] = n.arcDist;

      alphas[vi] = tailFade;
      alphas[vi + 1] = tailFade;
      alphas[vi + 2] = tailFade;
    }

    mesh.visible = anyVisible;
    if (anyVisible) {
      posAttr.needsUpdate = true;
      uvAttr.needsUpdate = true;
      alphaAttr.needsUpdate = true;
    }
  }

  function dispose() {
    scene.remove(mesh);
    geo.dispose();
    mat.dispose();
  }

  return { mesh, update, reset, setDimensions, dispose };
}

const invSmoothstep = (low, high, x) => float(1.0).sub(smoothstep(low, high, x));

// Precomputed 2D rotation helpers for non-harmonic capillary octaves (17°, -34°, 61°, -112°)
const rot2 = (p, c, s) =>
  vec2(p.x.mul(c).sub(p.y.mul(s)), p.x.mul(s).add(p.y.mul(c)));

const ROT_17_C = 0.95630475596;
const ROT_17_S = 0.29237170472;
const ROT_M34_C = 0.82903757255;
const ROT_M34_S = -0.55919290347;
const ROT_61_C = 0.48480962024;
const ROT_61_S = 0.87461970713;
const ROT_M112_C = -0.37460659341;
const ROT_M112_S = -0.92718385456;

// Primary storm wind axis (26°) for wind-sheared crest foam
const WIND_C = 0.89879404629;
const WIND_S = 0.43837114678;

function warpXZCPU(x, z, t) {
  const wx = x + Math.sin(z * 0.013 + t * 0.15) * 5.8 + Math.cos(x * 0.010 - t * 0.10) * 3.7;
  const wz = z + Math.cos(x * 0.012 - t * 0.14) * 5.8 + Math.sin(z * 0.011 + t * 0.11) * 3.7;
  return [wx, wz];
}

/**
 * World-space ocean vertical wave height sampled identically to the GPU vertex
 * displacement so ships, splashes, and floating props ride the rolling swells.
 */
export function sampleOceanHeight(x, z, t) {
  const [wx, wz] = warpXZCPU(x, z, t);
  let sx = wx;
  let sz = wz;
  for (let i = 0; i < WAVE_COMPONENTS.length; i++) {
    const w = WAVE_COMPONENTS[i];
    const phase = w.k * (w.dirX * wx + w.dirZ * wz) - w.speed * t;
    const horiz = w.steepness * Math.cos(phase);
    sx -= w.dirX * horiz;
    sz -= w.dirZ * horiz;
  }

  let y = 0;
  for (let i = 0; i < WAVE_COMPONENTS.length; i++) {
    const w = WAVE_COMPONENTS[i];
    const phase = w.k * (w.dirX * sx + w.dirZ * sz) - w.speed * t;
    y += w.amp * Math.sin(phase);
  }
  return y;
}

export const getWaveHeightAt = sampleOceanHeight;

/**
 * Unreal Engine 5 Storm Ocean Shader (220x220 WebGPU/TSL):
 *  - 2 massive primary storm swells + 4 medium angled cross-waves
 *  - 4 non-harmonic, domain-warped, anisotropically stretched capillary octaves
 *    rotated at 17°, -34°, 61°, -112° with per-octave distance anti-aliasing
 *    (eliminating repeating tiled / curly-carpet / waffle patterns)
 *  - Balanced stormy dark-navy & charcoal-ash (#050d18) + muted slate-ash crest SSS (#0d2030)
 *    strictly in tall upper crests (waveHeight > 0.65) at grazing angles
 *  - Physical Schlick Fresnel (F0=0.02, pow 5) + wet liquid gloss (roughness 0.065)
 *    with glare clamped <= 1.15 so enemy ship silhouettes remain crisp and readable
 *  - Subtle wind-sheared ash-silver breaking peak foam (crestFactor > 0.84, max 0.30 opacity);
 *    rigid ship-locked wake removed in favor of world-space curved breadcrumb ribbons
 */
export function createOcean(sunDirection) {
  const uTime = uniform(0);
  const uLightningBoost = uniform(0);
  const uLightningDir = uniform(new THREE.Vector3(-0.35, 0.35, -0.85).normalize());
  const uSunDir = uniform(sunDirection.clone().normalize());
  const uFogColor = uniform(new THREE.Color(0x080d14));
  const uMeshSnapXZ = uniform(new THREE.Vector2(0, 0));

  const uShipPosXZ = uniform(new THREE.Vector2(0, 0));
  const uShipForwardXZ = uniform(new THREE.Vector2(0, 1));
  const uShipRightXZ = uniform(new THREE.Vector2(1, 0));
  const uShipSpeed = uniform(0);
  const uHullHalfBeam = uniform(4.1);
  const uHullHalfLen = uniform(9.2);

  const uLantern0 = uniform(new THREE.Vector3(0, 6, 12));
  const uLantern1 = uniform(new THREE.Vector3(2.6, 8.5, 0.2));
  const uLantern2 = uniform(new THREE.Vector3(0, 13, -16));
  const uLanternCol0 = uniform(new THREE.Color(0xff841f));
  const uLanternCol1 = uniform(new THREE.Color(0xff841f));
  const uLanternCol2 = uniform(new THREE.Color(0xff841f));
  const uLanternGlow = uniform(1.0);

  const geometry = new THREE.PlaneGeometry(OCEAN_SIZE, OCEAN_SIZE, OCEAN_SEGMENTS, OCEAN_SEGMENTS);
  geometry.rotateX(-Math.PI / 2);

  const worldRestXZ = positionLocal.xz.add(uMeshSnapXZ);

  const evaluateGerstner = (xz, t) => {
    const wx = xz.x
      .add(sin(xz.y.mul(0.013).add(t.mul(0.15))).mul(5.8))
      .add(cos(xz.x.mul(0.010).sub(t.mul(0.10))).mul(3.7));
    const wz = xz.y
      .add(cos(xz.x.mul(0.012).sub(t.mul(0.14))).mul(5.8))
      .add(sin(xz.y.mul(0.011).add(t.mul(0.11))).mul(3.7));
    const warpedXZ = vec2(wx, wz);

    let dx = float(0);
    let dy = float(0);
    let dz = float(0);

    let dXdX = float(1);
    let dYdX = float(0);
    let dZdX = float(0);

    let dXdZ = float(0);
    let dYdZ = float(0);
    let dZdZ = float(1);

    const localDist = length(positionLocal.xz);
    const fade = invSmoothstep(float(290.0), float(840.0), localDist);

    for (const w of WAVE_COMPONENTS) {
      const dirX = float(w.dirX);
      const dirZ = float(w.dirZ);
      const amp = float(w.amp).mul(fade);
      const k = float(w.k);
      const steep = float(w.steepness).mul(fade);
      const phase = k.mul(dirX.mul(warpedXZ.x).add(dirZ.mul(warpedXZ.y))).sub(float(w.speed).mul(t));

      const s = sin(phase);
      const c = cos(phase);

      dx = dx.add(steep.mul(dirX).mul(c));
      dy = dy.add(amp.mul(s));
      dz = dz.add(steep.mul(dirZ).mul(c));

      const khS = k.mul(steep).mul(s);
      const kaC = k.mul(amp).mul(c);

      dXdX = dXdX.sub(khS.mul(dirX).mul(dirX));
      dXdZ = dXdZ.sub(khS.mul(dirX).mul(dirZ));
      dZdX = dZdX.sub(khS.mul(dirZ).mul(dirX));
      dZdZ = dZdZ.sub(khS.mul(dirZ).mul(dirZ));

      dYdX = dYdX.add(kaC.mul(dirX));
      dYdZ = dYdZ.add(kaC.mul(dirZ));
    }

    const tangentX = vec3(dXdX, dYdX, dZdX);
    const tangentZ = vec3(dXdZ, dYdZ, dZdZ);
    const normal = normalize(cross(tangentZ, tangentX));

    return { offset: vec3(dx, dy, dz), normal, height: dy, fade };
  };

  const waveData = evaluateGerstner(worldRestXZ, uTime);
  const vWaveNormal = varying(waveData.normal, 'vWaveNormal');
  const vWaveHeight = varying(waveData.height, 'vWaveHeight');
  const vWaveFade = varying(waveData.fade, 'vWaveFade');
  const vWorldRestXZ = varying(worldRestXZ, 'vWorldRestXZ');

  // 4 non-harmonic, domain-warped, anisotropically-stretched capillary ripple octaves
  // scrolling at rotated angles (17°, -34°, 61°, -112°) with per-octave Nyquist distance fade
  const evalCapillaryHeight = (p, warpOff, t, w0, w1, w2, w3) => {
    const wp = p.add(warpOff);

    // Anisotropic directional wavelets (elongated across wind so no square waffle/carpet appears!)
    const uv0 = rot2(wp, ROT_17_C, ROT_17_S).mul(vec2(0.085, 0.165)).add(vec2(t.mul(0.38), t.mul(-0.11)));
    const uv1 = rot2(wp, ROT_M34_C, ROT_M34_S).mul(vec2(0.185, 0.340)).add(vec2(t.mul(-0.52), t.mul(0.27)));
    const uv2 = rot2(wp, ROT_61_C, ROT_61_S).mul(vec2(0.415, 0.720)).add(vec2(t.mul(0.76), t.mul(0.41)));
    const uv3 = rot2(wp, ROT_M112_C, ROT_M112_S).mul(vec2(0.960, 1.620)).add(vec2(t.mul(-1.08), t.mul(-0.69)));

    return mx_noise_float(uv0).mul(w0)
      .add(mx_noise_float(uv1).mul(w1))
      .add(mx_noise_float(uv2).mul(w2))
      .add(mx_noise_float(uv3).mul(w3));
  };

  const perturbedWorldNormal = Fn(() => {
    const baseN = normalize(vWaveNormal);
    const camDist = length(positionWorld.sub(cameraPosition));

    // Shared low-frequency domain warp breaking up any long-range linearity or tiling
    const warpX = mx_noise_float(vWorldRestXZ.mul(0.032).add(vec2(uTime.mul(0.07), uTime.mul(-0.04))));
    const warpZ = mx_noise_float(vWorldRestXZ.mul(0.029).add(vec2(17.3, -9.1)).add(vec2(uTime.mul(-0.05), uTime.mul(0.06))));
    const warpOff = vec2(warpX, warpZ).mul(4.2);

    // Wind-gust patchiness: glossy slick patches alternate naturally with ruffled liquid ripples
    const gustPatch = smoothstep(
      float(-0.35),
      float(0.65),
      mx_noise_float(vWorldRestXZ.mul(0.048).add(vec2(uTime.mul(0.09), uTime.mul(0.04))))
    );

    // Per-octave anti-aliased falloff (prevents distant waffle/carpet shimmer while staying crisp up close!)
    const baseFade = float(0.22).add(vWaveFade.mul(0.78));
    const w0 = float(0.38).mul(invSmoothstep(float(210.0), float(640.0), camDist)).mul(baseFade);
    const w1 = float(0.30).mul(invSmoothstep(float(125.0), float(410.0), camDist)).mul(baseFade);
    const w2 = float(0.21).mul(invSmoothstep(float(68.0), float(240.0), camDist)).mul(baseFade);
    const w3 = float(0.14).mul(invSmoothstep(float(28.0), float(130.0), camDist)).mul(baseFade);

    const eps = float(0.09);
    const hC = evalCapillaryHeight(vWorldRestXZ, warpOff, uTime, w0, w1, w2, w3);
    const hX = evalCapillaryHeight(vWorldRestXZ.add(vec2(eps, 0.0)), warpOff, uTime, w0, w1, w2, w3);
    const hZ = evalCapillaryHeight(vWorldRestXZ.add(vec2(0.0, eps)), warpOff, uTime, w0, w1, w2, w3);

    const gradX = hX.sub(hC).div(eps);
    const gradZ = hZ.sub(hC).div(eps);

    // Crisp organic liquid micro-facets (zero repeating waffle/carpet grid!)
    const strength = mix(float(0.15), float(0.27), gustPatch).mul(
      invSmoothstep(float(290.0), float(740.0), camDist)
    );

    return normalize(baseN.add(vec3(gradX.negate().mul(strength), 0.0, gradZ.negate().mul(strength))));
  })();

  // Open-ocean wind-sheared breaking peak foam only (muted ash-silver #63798a, capped <= 0.30).
  // Rigid ship-locked V-wake removed — player & enemy hulls emit curved world-space ribbons.
  const foamMask = Fn(() => {
    const heightNorm = clamp(vWaveHeight.div(float(MAX_WAVE_AMP * 0.72)).mul(0.5).add(0.5), 0.0, 1.0);
    const slopeFactor = clamp(float(1.0).sub(vWaveNormal.y).mul(2.8), 0.0, 1.0);
    const crestFactor = clamp(heightNorm.mul(0.84).add(slopeFactor.mul(0.24)), 0.0, 1.0);

    const windUV = rot2(vWorldRestXZ, WIND_C, WIND_S);
    const nShearA = mx_noise_float(windUV.mul(vec2(0.09, 0.24)).add(vec2(uTime.mul(-0.22), uTime.mul(0.06)))).mul(0.5).add(0.5);
    const nShearB = mx_noise_float(rot2(vWorldRestXZ, ROT_M34_C, ROT_M34_S).mul(vec2(0.32, 0.58)).add(vec2(uTime.mul(0.30), uTime.mul(-0.18)))).mul(0.5).add(0.5);
    const nBreak = mx_noise_float(rot2(vWorldRestXZ, ROT_61_C, ROT_61_S).mul(1.18).add(vec2(uTime.mul(-0.42), uTime.mul(0.26)))).mul(0.5).add(0.5);
    const windNoise = nShearA.mul(0.46).add(nShearB.mul(0.34)).add(nBreak.mul(0.20));

    const peakGate = smoothstep(float(0.84), float(0.97), crestFactor.add(nShearA.sub(0.5).mul(0.11)));
    const highContrastCap = smoothstep(float(0.48), float(0.82), windNoise);
    const crestFoam = peakGate.mul(highContrastCap).mul(0.30);

    const distFade = invSmoothstep(float(160.0), float(540.0), length(positionWorld.sub(cameraPosition)));
    return clamp(crestFoam.mul(distFade), 0.0, 0.30);
  })();

  const horizonDist = length(positionWorld.xz.sub(cameraPosition.xz));
  const horizonFade = smoothstep(float(270.0), float(740.0), horizonDist);

  // ── Unreal Engine 5 Optical Water Shading ──
  const viewDir = normalize(cameraPosition.sub(positionWorld));
  const ndotv = clamp(dot(perturbedWorldNormal, viewDir), 0.0, 1.0);

  // Physical Schlick Fresnel (water IOR 1.333 => F0 = 0.02, pow 5.0)
  const schlickFresnel = float(0.02).add(
    float(0.98).mul(pow(max(float(0.0001), float(1.0).sub(ndotv)), float(5.0)))
  );

  // Dark storm-navy & charcoal-ash (#050d18) troughs and muted stormy slate-ash (#0d2030) crests
  const darkNavyAsh = color(0x050d18);
  const deepOceanBody = color(0x081523);
  const crestSlateAsh = color(0x0d2030);
  const foamColor = color(WAKE_ASH_COLOR);

  const downFaceDarken = clamp(perturbedWorldNormal.y.mul(0.65).add(0.35), 0.0, 1.0);
  const waveDepthMix = clamp(vWaveHeight.div(float(MAX_WAVE_AMP * 0.65)).mul(0.5).add(0.5), 0.0, 1.0);
  const waterBody = mix(darkNavyAsh, deepOceanBody, waveDepthMix.mul(downFaceDarken).mul(0.88));

  // Subsurface scattering strictly inside tall upper wave crests (waveHeight > 0.65) at grazing angles
  const backLightDir = normalize(mix(uSunDir, uLightningDir, clamp(uLightningBoost, 0.0, 1.0)));
  const grazingView = pow(max(float(0.0001), float(1.0).sub(abs(viewDir.y))), float(1.8));
  const sssBackAlign = pow(clamp(dot(viewDir.negate(), backLightDir), 0.0001, 1.0), float(2.4));
  const tallCrestMask = smoothstep(float(0.65), float(2.45), vWaveHeight);
  const sssMask = tallCrestMask
    .mul(grazingView.mul(0.68).add(sssBackAlign.mul(0.78)))
    .mul(float(0.68).add(uLightningBoost.mul(0.85)));

  const waterWithSSS = mix(waterBody, crestSlateAsh, clamp(sssMask, 0.0, 0.78));
  const waterWithFoam = mix(waterWithSSS, foamColor, foamMask);
  const albedoNode = mix(waterWithFoam, uFogColor, horizonFade);

  // Clean silver-ash storm cloud reflection scaled to 0.28 + clamped wet liquid specular (<= 1.15)
  const reflDir = reflect(viewDir.negate(), perturbedWorldNormal);
  const cloudReflectNoise = mx_noise_float(
    reflDir.xz.div(max(abs(reflDir.y).add(0.22), float(0.22))).mul(1.45).add(vec2(uTime.mul(0.015), 0.0))
  ).mul(0.5).add(0.5);
  const horizonCloudTint = mix(color(0x070d16), color(0x1e2833), smoothstep(float(0.0), float(0.44), reflDir.y));
  const silverAshClouds = mix(
    horizonCloudTint,
    color(0x36424f),
    smoothstep(float(0.28), float(0.82), cloudReflectNoise).mul(0.48).mul(smoothstep(float(0.02), float(0.32), reflDir.y))
  );

  // Sharp liquid specular glints clamped strictly <= 1.15 for zero eye glare
  const sunBreakSpec = min(pow(max(dot(reflDir, uSunDir), float(0.0001)), float(150.0)).mul(0.28), float(0.42));
  const boltSpec = min(
    pow(max(dot(reflDir, uLightningDir), float(0.0001)), float(56.0)).mul(uLightningBoost).mul(1.05),
    float(1.15)
  );

  // Rotated capillary breakup for delicate vertical shimmering lantern reflections
  const shimmerBreak = smoothstep(
    float(0.28),
    float(0.86),
    mx_noise_float(rot2(vWorldRestXZ, ROT_17_C, ROT_17_S).mul(vec2(0.85, 2.65)).add(vec2(uTime.mul(0.65), uTime.mul(-0.92)))).mul(0.5).add(0.5)
  );

  const lanternSpec = (lPos, lCol) => {
    const toL = lPos.sub(positionWorld);
    const d = length(toL);
    const lDir = toL.div(max(d, float(0.001)));
    const att = float(1.0).div(float(1.0).add(d.mul(d).mul(0.022)));
    const sharp = pow(max(dot(reflDir, lDir), float(0.0001)), float(118.0));
    const verticalTail = pow(max(dot(reflDir, lDir), float(0.0001)), float(34.0)).mul(0.06);
    const raw = sharp.add(verticalTail).mul(att).mul(1.38).mul(float(0.38).add(shimmerBreak.mul(0.65)));
    return lCol.mul(min(raw, float(0.58)));
  };

  const clampedLanternGlint = min(
    lanternSpec(uLantern0, uLanternCol0)
      .add(lanternSpec(uLantern1, uLanternCol1))
      .add(lanternSpec(uLantern2, uLanternCol2))
      .mul(uLanternGlow),
    vec3(0.68, 0.68, 0.68)
  );

  // Comfortable stormy dark-navy & silver-ash Fresnel sky reflection (linear-space clamped)
  const clampedSkyRefl = min(silverAshClouds.mul(0.28), vec3(0.034, 0.044, 0.058));
  const stormReflection = clampedSkyRefl
    .add(color(0x475c73).mul(sunBreakSpec))
    .add(color(0x9bc0e6).mul(boltSpec.add(uLightningBoost.mul(0.16))))
    .mul(float(0.30).add(schlickFresnel.mul(0.70)));

  // Subtle dark storm-navy & charcoal-ash scatter so overhead waves stay clearly readable
  const waterBaseEmit = mix(
    vec3(0.0032, 0.0072, 0.0145),
    vec3(0.010, 0.021, 0.034),
    waveDepthMix.mul(downFaceDarken)
  );

  // Muted stormy slate-ash (#0d2030) subsurface crest glow
  const sssEmit = crestSlateAsh.mul(clamp(sssMask, 0.0, 0.78)).mul(0.82);

  // Subtle cool ash ambient bounce strictly for breaking crest foam
  const foamAmbient = foamColor.mul(foamMask).mul(float(0.24).add(uLightningBoost.mul(0.20)));

  const emissiveNode = min(
    waterBaseEmit.add(stormReflection).add(clampedLanternGlint).add(sssEmit)
      .mul(float(1.0).sub(foamMask.mul(0.75)))
      .add(foamAmbient),
    vec3(1.15, 1.15, 1.15)
  ).mul(float(1.0).sub(horizonFade));

  // Crisp wet liquid gloss (roughness 0.065 on open water, matte 0.88 on breaking foam)
  const wetRoughness = mix(float(0.065), float(0.88), foamMask);
  const roughnessNode = mix(wetRoughness, float(1.0), horizonFade);
  // Dielectric liquid water
  const metalnessNode = mix(mix(float(0.06), float(0.0), foamMask), float(0.0), horizonFade);

  const material = new THREE.MeshStandardNodeMaterial({
    roughness: 0.065,
    metalness: 0.06,
    envMapIntensity: 0.28,
  });

  // In Three.js r188 WebGPU, material.envMapIntensity is ignored when material.envMap is unset
  // (it falls back to scene.environmentIntensity, flooding glossy waves with ungraded sky.hdr!).
  // Drive balanced stormy dark-navy & charcoal-ash directional cloud IBL scaled by 0.28 via envNode.
  const baseReflDir = reflect(viewDir.negate(), normalize(vWaveNormal));
  const envCloudNoise = mx_noise_float(
    baseReflDir.xz.div(max(abs(baseReflDir.y).add(0.26), float(0.26))).mul(1.35).add(vec2(uTime.mul(0.012), 0.0))
  ).mul(0.5).add(0.5);
  const envBaseGrad = mix(
    vec3(0.030, 0.054, 0.084),
    vec3(0.145, 0.175, 0.212),
    smoothstep(float(-0.10), float(0.48), baseReflDir.y)
  );
  const envCloudBreak = vec3(0.075, 0.095, 0.118)
    .mul(smoothstep(float(0.30), float(0.82), envCloudNoise))
    .mul(smoothstep(float(-0.02), float(0.34), baseReflDir.y));
  material.envNode = envBaseGrad.add(envCloudBreak).mul(0.28);

  material.positionNode = positionLocal.add(waveData.offset);
  material.normalNode = transformNormalToView(perturbedWorldNormal);
  material.colorNode = albedoNode;
  material.roughnessNode = roughnessNode;
  material.metalnessNode = metalnessNode;
  material.emissiveNode = emissiveNode;

  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'SculptedStormOcean';
  mesh.receiveShadow = true;
  mesh.castShadow = false;
  mesh.frustumCulled = false;

  return {
    mesh,
    material,
    update(
      elapsedTime,
      lightningStrength,
      lightningPos,
      fogColor,
      shipMotion,
      lanternPositions,
      lanternFlicker,
      lanternColors = null
    ) {
      uTime.value = elapsedTime;
      uLightningBoost.value = lightningStrength;
      if (lightningPos) uLightningDir.value.copy(lightningPos).normalize();
      if (fogColor) uFogColor.value.copy(fogColor);
      if (shipMotion) {
        const snapX = Math.floor(shipMotion.position.x / GRID_CELL) * GRID_CELL;
        const snapZ = Math.floor(shipMotion.position.z / GRID_CELL) * GRID_CELL;
        mesh.position.set(snapX, 0, snapZ);
        uMeshSnapXZ.value.set(snapX, snapZ);

        uShipPosXZ.value.set(shipMotion.position.x, shipMotion.position.z);
        uShipForwardXZ.value.set(shipMotion.forward.x, shipMotion.forward.z);
        uShipRightXZ.value.set(shipMotion.right.x, shipMotion.right.z);
        uShipSpeed.value = shipMotion.speed;
        if (shipMotion.wakeHalfBeam !== undefined) uHullHalfBeam.value = shipMotion.wakeHalfBeam;
        if (shipMotion.wakeHalfLen !== undefined) uHullHalfLen.value = shipMotion.wakeHalfLen;
      }
      if (lanternPositions && lanternPositions.length >= 3) {
        uLantern0.value.copy(lanternPositions[0]);
        uLantern1.value.copy(lanternPositions[1]);
        uLantern2.value.copy(lanternPositions[2]);
        uLanternGlow.value = lanternFlicker ?? 1.0;
      }
      if (lanternColors && lanternColors.length > 0) {
        uLanternCol0.value.setHex(lanternColors[0 % lanternColors.length]);
        uLanternCol1.value.setHex(lanternColors[1 % lanternColors.length]);
        uLanternCol2.value.setHex(lanternColors[2 % lanternColors.length]);
      }
    },
    sampleHeight: sampleOceanHeight,
  };
}
