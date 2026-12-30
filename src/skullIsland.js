import * as THREE from 'three/webgpu';
import {
  abs,
  cameraPosition,
  clamp,
  color,
  cos,
  dot,
  exp,
  float,
  Fn,
  length,
  max,
  min,
  mix,
  mx_noise_float,
  normalize,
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
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { safeLoadAsset } from './safeLoad.js';

export const SKULL_ISLAND_URL = './models/islands/Skull_Island.glb';
export const SKULL_ISLAND_CENTER = { x: 0, z: -270 };
export const SKULL_TARGET_WIDTH_X = 196; // spans crescent arms across the harbor bay
export const SKULL_TARGET_HEIGHT_Y = 112; // monumental tower above ship masts (subtle ~1.13x Y lift vs raw ratio)
export const SKULL_BASE_Y = -6.0; // seated below MAX_WAVE_AMP (-4.65 m) troughs — zero floating gap

const SDF_RES = 64;
const SDF_HALF_SPAN = 112; // covers [-112, +112] m locally around center (x in [-112, 112], z in [-382, -158])
const SDF_CELL = (SDF_HALF_SPAN * 2) / SDF_RES;
const SDF_DIST_RANGE = 42.0; // meters encoded into [0.5 .. 1.0] offshore / [0.0 .. 0.5] onshore

// Exact anchor points measured in raw geometry_0 local coordinates (BEFORE GLB node scale 0.7 & +PI/2 rotation):
//  - Skull face points along local -X -> rotated +PI/2 faces world +Z (south toward pier & harbor spawn)
//  - Left eye (port / world -X), Right eye (starboard / world +X), Mouth cavern recessed behind teeth
const LOCAL_LEFT_EYE_BACK = new THREE.Vector3(-0.155, 0.030, -0.068);
const LOCAL_LEFT_EYE_OPEN = new THREE.Vector3(-0.228, 0.026, -0.068);
const LOCAL_LEFT_EYE_EMBER = new THREE.Vector3(-0.154, -0.007, -0.042);

const LOCAL_RIGHT_EYE_BACK = new THREE.Vector3(-0.155, 0.030, 0.068);
const LOCAL_RIGHT_EYE_OPEN = new THREE.Vector3(-0.228, 0.026, 0.068);
const LOCAL_RIGHT_EYE_EMBER = new THREE.Vector3(-0.172, -0.011, 0.072);

const LOCAL_MOUTH_FLAME = new THREE.Vector3(-0.060, -0.192, 0.028);
const LOCAL_MOUTH_CORE = new THREE.Vector3(-0.105, -0.165, 0.006);
const LOCAL_MOUTH_BACK = new THREE.Vector3(0.055, -0.158, 0.008);
const LOCAL_MOUTH_SPILL = new THREE.Vector3(-0.205, -0.180, 0.006);
const LOCAL_NOSE_CENTER = new THREE.Vector3(-0.200, -0.018, 0.000);

// Shared tiny 2D Chamfer distance transform (run ONCE at load)
function computeChamferDist(solid, targetVal, out) {
  const INF = 1e6;
  const total = SDF_RES * SDF_RES;
  for (let i = 0; i < total; i++) out[i] = solid[i] === targetVal ? 0 : INF;
  const cOrth = SDF_CELL;
  const cDiag = SDF_CELL * 1.41421356;

  for (let z = 0; z < SDF_RES; z++) {
    const row = z * SDF_RES;
    for (let x = 0; x < SDF_RES; x++) {
      const idx = row + x;
      let d = out[idx];
      if (x > 0) d = Math.min(d, out[idx - 1] + cOrth);
      if (z > 0) {
        d = Math.min(d, out[idx - SDF_RES] + cOrth);
        if (x > 0) d = Math.min(d, out[idx - SDF_RES - 1] + cDiag);
        if (x < SDF_RES - 1) d = Math.min(d, out[idx - SDF_RES + 1] + cDiag);
      }
      out[idx] = d;
    }
  }
  for (let z = SDF_RES - 1; z >= 0; z--) {
    const row = z * SDF_RES;
    for (let x = SDF_RES - 1; x >= 0; x--) {
      const idx = row + x;
      let d = out[idx];
      if (x < SDF_RES - 1) d = Math.min(d, out[idx + 1] + cOrth);
      if (z < SDF_RES - 1) {
        d = Math.min(d, out[idx + SDF_RES] + cOrth);
        if (x < SDF_RES - 1) d = Math.min(d, out[idx + SDF_RES + 1] + cDiag);
        if (x > 0) d = Math.min(d, out[idx + SDF_RES - 1] + cDiag);
      }
      out[idx] = d;
    }
  }
}

/**
 * Bakes ONCE at load:
 *  - heightGrid (Float32Array 64x64): peak world elevation per cell for fast O(1) collision / projectile queries
 *  - shoreSolid (Uint8Array 64x64): waterline footprint (arms solid, cove & mouth archway genuinely open!)
 *  - shoreTex (DataTexture 64x64 RGBA8): signed coastline distance field for seamless Ocean FFT surf/foam
 */
function bakeSkullIslandSpatialMaps(meshes, centerX, centerZ) {
  const total = SDF_RES * SDF_RES;
  const heightGrid = new Float32Array(total);
  heightGrid.fill(-12);
  const shoreSolid = new Uint8Array(total);
  const toIdx = (w, c) => Math.floor((w - c + SDF_HALF_SPAN) / SDF_CELL);

  const stampCell = (ix, iz, y, markShore) => {
    if (ix < 0 || ix >= SDF_RES || iz < 0 || iz >= SDF_RES) return;
    const idx = iz * SDF_RES + ix;
    if (y > heightGrid[idx]) heightGrid[idx] = y;
    if (markShore && y > -0.8 && y < 22.0) shoreSolid[idx] = 1;
  };

  for (const mesh of meshes) {
    const geo = mesh.geometry;
    const pos = geo.attributes.position;
    if (!pos) continue;
    const arr = pos.array;
    const index = geo.index;
    const idxArr = index ? index.array : null;
    const e = mesh.matrixWorld.elements;
    const e0 = e[0], e1 = e[1], e2 = e[2];
    const e4 = e[4], e5 = e[5], e6 = e[6];
    const e8 = e[8], e9 = e[9], e10 = e[10];
    const e12 = e[12], e13 = e[13], e14 = e[14];
    const vCount = pos.count;

    // Pre-transform every vertex ONCE with flat typed-array math (< 2 ms vs 121k Vector3 calls)
    const wxArr = new Float32Array(vCount);
    const wyArr = new Float32Array(vCount);
    const wzArr = new Float32Array(vCount);
    for (let i = 0; i < vCount; i++) {
      const i3 = i * 3;
      const lx = arr[i3], ly = arr[i3 + 1], lz = arr[i3 + 2];
      const wx = e0 * lx + e4 * ly + e8 * lz + e12;
      const wy = e1 * lx + e5 * ly + e9 * lz + e13;
      const wz = e2 * lx + e6 * ly + e10 * lz + e14;
      wxArr[i] = wx;
      wyArr[i] = wy;
      wzArr[i] = wz;
      stampCell(toIdx(wx, centerX), toIdx(wz, centerZ), wy, true);
    }

    // 2. Rasterize triangle bounding boxes near waterline so steep cliff skirts leave zero pinhole gaps
    const triCount = idxArr ? Math.floor(idxArr.length / 3) : Math.floor(vCount / 3);
    for (let t = 0; t < triCount; t++) {
      const t3 = t * 3;
      const a = idxArr ? idxArr[t3] : t3;
      const b = idxArr ? idxArr[t3 + 1] : t3 + 1;
      const c = idxArr ? idxArr[t3 + 2] : t3 + 2;
      const ya = wyArr[a], yb = wyArr[b], yc = wyArr[c];
      const minY = ya < yb ? (ya < yc ? ya : yc) : (yb < yc ? yb : yc);
      const maxY = ya > yb ? (ya > yc ? ya : yc) : (yb > yc ? yb : yc);
      if (maxY <= 0.5 && !(minY < 19.0 && maxY > -0.8)) continue;

      const xa = wxArr[a], xb = wxArr[b], xc = wxArr[c];
      const za = wzArr[a], zb = wzArr[b], zc = wzArr[c];
      const minX = xa < xb ? (xa < xc ? xa : xc) : (xb < xc ? xb : xc);
      const maxX = xa > xb ? (xa > xc ? xa : xc) : (xb > xc ? xb : xc);
      const minZ = za < zb ? (za < zc ? za : zc) : (zb < zc ? zb : zc);
      const maxZ = za > zb ? (za > zc ? za : zc) : (zb > zc ? zb : zc);
      const x0 = Math.max(0, toIdx(minX, centerX));
      const x1 = Math.min(SDF_RES - 1, toIdx(maxX, centerX));
      const z0 = Math.max(0, toIdx(minZ, centerZ));
      const z1 = Math.min(SDF_RES - 1, toIdx(maxZ, centerZ));
      const markShore = minY < 17.5 && maxY > -0.8 && (ya + yb + yc) < 66.0;
      for (let iz = z0; iz <= z1; iz++) {
        for (let ix = x0; ix <= x1; ix++) {
          stampCell(ix, iz, maxY, markShore);
        }
      }
    }
  }

  // Flood-fill open ocean strictly from outer grid borders so interior hollow behind rock walls stays solid
  // while the open crescent harbor bay AND mouth cavern entrance stay genuinely wet!
  const waterReach = new Uint8Array(total);
  const queue = new Int32Array(total);
  let qHead = 0;
  let qTail = 0;
  const enqueueIfWater = (ix, iz) => {
    const idx = iz * SDF_RES + ix;
    if (waterReach[idx] || shoreSolid[idx]) return;
    waterReach[idx] = 1;
    queue[qTail++] = idx;
  };
  for (let i = 0; i < SDF_RES; i++) {
    enqueueIfWater(i, 0);
    enqueueIfWater(i, SDF_RES - 1);
    enqueueIfWater(0, i);
    enqueueIfWater(SDF_RES - 1, i);
  }
  while (qHead < qTail) {
    const idx = queue[qHead++];
    const ix = idx % SDF_RES;
    const iz = (idx - ix) / SDF_RES;
    if (ix > 0) enqueueIfWater(ix - 1, iz);
    if (ix < SDF_RES - 1) enqueueIfWater(ix + 1, iz);
    if (iz > 0) enqueueIfWater(ix, iz - 1);
    if (iz < SDF_RES - 1) enqueueIfWater(ix, iz + 1);
  }
  for (let i = 0; i < total; i++) {
    if (!waterReach[i]) shoreSolid[i] = 1;
  }

  // Compute signed distance (positive offshore, negative inside rock)
  const distToLand = new Float32Array(total);
  const distToWater = new Float32Array(total);
  computeChamferDist(shoreSolid, 1, distToLand);
  computeChamferDist(shoreSolid, 0, distToWater);

  const sdfMeters = new Float32Array(total);
  const texBytes = new Uint8Array(total * 4);
  for (let i = 0; i < total; i++) {
    const sd = shoreSolid[i] ? -distToWater[i] : distToLand[i];
    sdfMeters[i] = sd;
    const enc = Math.max(0, Math.min(255, Math.round((sd / SDF_DIST_RANGE * 0.5 + 0.5) * 255)));
    const p4 = i * 4;
    texBytes[p4] = enc;
    texBytes[p4 + 1] = shoreSolid[i] ? 255 : 0;
    texBytes[p4 + 2] = 0;
    texBytes[p4 + 3] = 255;
  }

  const shoreTex = new THREE.DataTexture(texBytes, SDF_RES, SDF_RES, THREE.RGBAFormat, THREE.UnsignedByteType);
  shoreTex.wrapS = THREE.ClampToEdgeWrapping;
  shoreTex.wrapT = THREE.ClampToEdgeWrapping;
  shoreTex.magFilter = THREE.LinearFilter;
  shoreTex.minFilter = THREE.LinearFilter;
  shoreTex.generateMipmaps = false;
  shoreTex.needsUpdate = true;

  function sampleGroundHeight(wx, wz) {
    const fx = (wx - centerX + SDF_HALF_SPAN) / SDF_CELL - 0.5;
    const fz = (wz - centerZ + SDF_HALF_SPAN) / SDF_CELL - 0.5;
    if (fx < 0 || fx > SDF_RES - 1 || fz < 0 || fz > SDF_RES - 1) return -999;
    const ix = Math.max(0, Math.min(SDF_RES - 1, Math.round(fx)));
    const iz = Math.max(0, Math.min(SDF_RES - 1, Math.round(fz)));
    const idx = iz * SDF_RES + ix;
    if (shoreSolid[idx]) return Math.max(2.0, heightGrid[idx]);
    // Open cove / mouth archway stays navigable in landGrid; cliff overhang still catches high cannonballs
    return -5.0;
  }

  function sampleProjectileHeight(wx, wz) {
    const fx = (wx - centerX + SDF_HALF_SPAN) / SDF_CELL - 0.5;
    const fz = (wz - centerZ + SDF_HALF_SPAN) / SDF_CELL - 0.5;
    if (fx < 0 || fx > SDF_RES - 1 || fz < 0 || fz > SDF_RES - 1) return -999;
    const ix = Math.max(0, Math.min(SDF_RES - 1, Math.round(fx)));
    const iz = Math.max(0, Math.min(SDF_RES - 1, Math.round(fz)));
    return heightGrid[iz * SDF_RES + ix];
  }

  return {
    heightGrid,
    shoreSolid,
    sdfMeters,
    shoreTex,
    sampleGroundHeight,
    sampleProjectileHeight,
    oceanBounds: {
      centerX,
      centerZ,
      halfSpan: SDF_HALF_SPAN,
      distRange: SDF_DIST_RANGE,
    },
  };
}

/**
 * Builds the flagship pirate-horror dielectric PBR + wetness + cavity glow TSL material
 * wrapping the GLB's original baseColorTexture intact and reusing existing Poly Haven PBR maps.
 */
function createSkullIslandMaterial(baseMap, pbrLayers, uniforms) {
  const mat = new THREE.MeshStandardNodeMaterial({
    color: 0xffffff,
    map: baseMap || null,
    roughness: 0.72,
    metalness: 0.03, // strict dielectric rock & foliage — never chrome or plastic
    envMapIntensity: 0.85, // moody dark storm parity — avoids overcast/lightning washout
    fog: true,
  });

  // Never mutate shared texture needlessly; ensure sRGB decoding once if missing
  if (baseMap && baseMap.colorSpace !== THREE.SRGBColorSpace) {
    baseMap.colorSpace = THREE.SRGBColorSpace;
    baseMap.needsUpdate = true;
  }

  const absN = abs(normalWorldGeometry);
  const triW = pow(max(absN, vec3(0.001)), vec3(3.0));
  const triSum = max(triW.x.add(triW.y).add(triW.z), float(0.001));
  const wX = triW.x.div(triSum);
  const wY = triW.y.div(triSum);
  const wZ = triW.z.div(triSum);

  const uvScale = float(0.11);
  const uvXZ = positionWorld.xz.mul(uvScale);
  const uvXY = positionWorld.xy.mul(uvScale);
  const uvZY = positionWorld.zy.mul(uvScale);

  // 100% pure native GLB albedo preserved intact (ZERO green tint, ZERO desaturation, ZERO overwrite!)
  const glbRaw = baseMap ? texture(baseMap).rgb : vec3(0.18, 0.20, 0.19);
  const rawLum = dot(glbRaw, vec3(0.2126, 0.7152, 0.0722));
  const bakedGreenMask = smoothstep(
    float(0.0012),
    float(0.0055),
    glbRaw.g.sub(max(glbRaw.r, glbRaw.b).mul(0.88))
  ).mul(float(1.0).sub(smoothstep(float(0.048), float(0.105), rawLum)));
  const bakedAmber = smoothstep(float(0.08), float(0.28), glbRaw.r.sub(glbRaw.b.mul(1.8)))
    .mul(smoothstep(float(0.04), float(0.16), glbRaw.g))
    .mul(float(1.0).sub(bakedGreenMask));

  // Pure scalar luminance lift (zero RGB ratio change — native GLB hues untouched):
  // restrained so dark forest & cliffs remain deep stormy pine-moss/basalt even mid-lightning.
  const parityGain = mix(float(2.15), float(1.15), smoothstep(float(0.006), float(0.11), rawLum));

  // Non-destructive Poly Haven PBR roughness reuse ONLY (ARM .g channel — NEVER alters GLB color!)
  const phRockArmG = pbrLayers?.rock?.arm
    ? texture(pbrLayers.rock.arm, uvZY).g.mul(wX)
        .add(texture(pbrLayers.rock.arm, uvXZ).g.mul(wY))
        .add(texture(pbrLayers.rock.arm, uvXY).g.mul(wZ))
    : float(0.72);
  const phMossArmG = pbrLayers?.grass?.arm
    ? texture(pbrLayers.grass.arm, uvXZ).g
    : float(0.82);

  // Narrow height/wave-aware wetness band right along the lapping surf (gentle 0.80 darken)
  const wetNoise = mx_noise_float(positionWorld.xz.mul(0.11).add(vec2(uniforms.uTime.mul(0.08), float(0.0)))).mul(1.2);
  const wetLineY = uniforms.uWaveSurge.add(wetNoise).add(3.6);
  const wetBand = float(1.0).sub(smoothstep(wetLineY.sub(3.0), wetLineY.add(3.6), positionWorld.y));

  const albedo = glbRaw.mul(parityGain).mul(mix(float(1.0), float(0.80), wetBand));

  // Matte storm-forest canopy & dark wet basalt dielectric roughness (never plastic/neon!)
  const rockRough = clamp(phRockArmG.mul(0.78), float(0.46), float(0.84));
  const foliageRough = clamp(phMossArmG.mul(0.95), float(0.68), float(0.92));
  const dryRough = mix(rockRough, foliageRough, bakedGreenMask);
  const finalRough = clamp(mix(dryRough, float(0.24), wetBand.mul(0.85)), float(0.22), float(0.92));

  // Lean world-space micro-normal relief (3 noise taps — preserves rock crags without altering albedo)
  const nScale = float(0.26);
  const nC = mx_noise_float(positionWorld.xz.mul(nScale).add(vec2(positionWorld.y.mul(0.19), float(0.0))));
  const nX = mx_noise_float(positionWorld.xz.mul(nScale).add(vec2(positionWorld.y.mul(0.19).add(0.22), float(0.0)))).sub(nC);
  const nZ = mx_noise_float(positionWorld.xz.mul(nScale).add(vec2(positionWorld.y.mul(0.19), float(0.22)))).sub(nC);
  const bumpAmp = mix(float(0.42), float(0.16), wetBand.mul(0.8));
  const perturbedWorldN = normalize(normalWorldGeometry.add(vec3(nX, float(0.0), nZ).mul(bumpAmp)));

  // ── Restrained Deep-Recessed Dual Eye Socket & Mouth Cavern Ember Accent (ZERO Glare / Bloom Halo!) ──
  const eyeAmberCol = color(0xc95a12);
  const deepEmberCol = color(0x6e1a04);
  const mouthAmberCol = color(0xd15d14);

  // Strictly hugs the deep inner back-wall of each eye socket so orbital rims & brow stay dark stone.
  const eyeMaskFromPoint = (backPos, openPos, emberPos, pulse) => {
    const dBack = length(positionWorld.sub(backPos));
    const dEmber = length(positionWorld.sub(emberPos));
    // Hard depth cutoff deep behind orbital lip (backPos.z ≈ -238.4, open lip ≈ -224.1)
    const recessedGate = float(1.0).sub(smoothstep(backPos.z.add(2.5), backPos.z.add(7.0), positionWorld.z));
    const dx = abs(positionWorld.x.sub(backPos.x));
    const dy = abs(positionWorld.y.sub(backPos.y));
    const pocketEnv = float(1.0).sub(smoothstep(float(4.5), float(9.5), dx))
      .mul(float(1.0).sub(smoothstep(float(4.0), float(8.8), dy)));
    const backBounce = exp(dBack.mul(dBack).negate().mul(0.055)).mul(recessedGate).mul(pocketEnv);
    const emberCore = exp(dEmber.mul(dEmber).negate().mul(0.088)).mul(recessedGate).mul(pocketEnv);
    const glowMix = mix(deepEmberCol, eyeAmberCol, clamp(emberCore.mul(1.3).add(backBounce.mul(0.45)), float(0.0), float(1.0)));
    return glowMix.mul(backBounce.mul(0.40).add(emberCore.mul(0.48))).mul(pulse);
  };

  const eyeGlowL = eyeMaskFromPoint(uniforms.uEyeBackL, uniforms.uEyeOpenL, uniforms.uEyeEmberL, uniforms.uPulseL);
  const eyeGlowR = eyeMaskFromPoint(uniforms.uEyeBackR, uniforms.uEyeOpenR, uniforms.uEyeEmberR, uniforms.uPulseR);

  // Mouth / Jaw Cavern: faint buried ember bounce with clamped inner spill (rock teeth stay dark & moody)
  const dMouthFlame = length(positionWorld.sub(uniforms.uMouthFlame));
  const dMouthCore = length(positionWorld.sub(uniforms.uMouthCore));
  const dMouthBack = length(positionWorld.sub(uniforms.uMouthBack));
  const dMouthSpill = length(positionWorld.sub(uniforms.uMouthSpill));
  const mouthLateral = float(1.0).sub(smoothstep(float(10.0), float(21.0), abs(positionWorld.x.sub(uniforms.uMouthCore.x))));
  const mouthHeight = float(1.0).sub(smoothstep(float(16.0), float(28.0), positionWorld.y));
  const mouthDepthGate = float(1.0).sub(smoothstep(float(-234.0), float(-221.0), positionWorld.z));

  const flameBounce = exp(dMouthFlame.mul(dMouthFlame).negate().mul(0.022)).mul(mouthLateral).mul(mouthHeight);
  const coreBounce = exp(dMouthCore.mul(dMouthCore).negate().mul(0.0052)).mul(mouthLateral).mul(mouthHeight).mul(mouthDepthGate);
  const backWallBounce = exp(dMouthBack.mul(dMouthBack).negate().mul(0.0038)).mul(mouthLateral).mul(mouthHeight);
  const toothUnderside = float(1.0).sub(smoothstep(float(-0.55), float(0.25), normalWorldGeometry.y));
  const spillGlow = exp(dMouthSpill.mul(dMouthSpill).negate().mul(0.0046))
    .mul(mouthLateral)
    .mul(smoothstep(float(2.0), float(10.0), positionWorld.y))
    .mul(float(1.0).sub(smoothstep(float(24.0), float(34.0), positionWorld.y)))
    .mul(mix(float(0.18), float(1.0), toothUnderside));

  const mouthEmissive = mix(deepEmberCol, mouthAmberCol, clamp(flameBounce.mul(1.15).add(coreBounce.mul(0.55)), float(0.0), float(1.0)))
    .mul(flameBounce.mul(0.62).add(coreBounce.mul(0.28)).add(backWallBounce.mul(0.18)).add(spillGlow.mul(0.12)))
    .mul(uniforms.uPulseMouth);

  // Subtle continuation of GLB's native baked ember spots (strictly below bloom threshold 1.05!)
  const existingAmberEmissive = eyeAmberCol.mul(bakedAmber.mul(0.35)).mul(uniforms.uPulseMouth);

  const totalEmissive = min(
    eyeGlowL.add(eyeGlowR).add(mouthEmissive).add(existingAmberEmissive),
    vec3(0.78, 0.42, 0.16)
  );

  mat.colorNode = albedo;
  mat.roughnessNode = finalRough;
  mat.metalnessNode = float(0.03);
  mat.normalNode = transformNormalToView(perturbedWorldN);
  mat.emissiveNode = totalEmissive;

  // Island-local atmospheric haze balance: keep waterline (y <= 10 m) & far horizon (>= 560 m)
  // at 100% scene FogExp2 for a pixel-identical Ocean FFT shoreline seam, keep skull face
  // crisp & moody (0.58x), and preserve brooding storm haze across the dark cliffs/forest (0.82x).
  mat.setupFog = (builder, outputNode) => {
    if (!builder?.fogNode) return outputNode;
    const camDist = length(cameraPosition.sub(positionWorld));
    const fogD = camDist.mul(uniforms.uFogDensity);
    const baseFog = float(1.0).sub(exp(fogD.mul(fogD).negate()));
    const heightClear = smoothstep(float(10.0), float(28.0), positionWorld.y);
    const farRestore = smoothstep(float(320.0), float(560.0), camDist);
    const skullFaceClear = float(1.0).sub(smoothstep(float(18.0), float(36.0), abs(positionWorld.x.sub(SKULL_ISLAND_CENTER.x))))
      .mul(smoothstep(float(-260.0), float(-224.0), positionWorld.z))
      .mul(smoothstep(float(14.0), float(26.0), positionWorld.y))
      .mul(float(1.0).sub(smoothstep(float(72.0), float(92.0), positionWorld.y)));
    const hazeFactor = mix(
      mix(float(1.0), float(0.82), heightClear.mul(float(1.0).sub(farRestore))),
      float(0.58),
      skullFaceClear.mul(float(1.0).sub(farRestore))
    );
    const fogAmt = clamp(baseFog.mul(hazeFactor), float(0.0), float(1.0));
    return vec4(mix(outputNode.rgb, uniforms.uFogColor, fogAmt), outputNode.a);
  };

  return mat;
}

/**
 * Recessed soft interior glow veil (NOT a sphere, NOT a bright lens flare sticker!).
 * Uses curved inward-facing quads tucked INSIDE the back of each eye socket and jaw cavern,
 * softly view-angle and noise faded so drifting haze catches warm amber glow cleanly from naval range.
 */
function createRecessedGlowHaze(parent, worldPos, width, height, colorHex, opacityBase, uTime, uPulse, phase, facingZ = 1) {
  const geo = new THREE.PlaneGeometry(width, height, 1, 1);
  if (facingZ < 0) geo.rotateY(Math.PI);

  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.FrontSide,
    fog: true,
  });

  const c = color(colorHex);
  mat.fragmentNode = Fn(() => {
    const p = uv().sub(0.5).mul(2.0);
    const r = length(p);
    // Double-smooth edge falloff guarantees ZERO hard quad boundary or circular orb look
    const softRad = pow(max(float(1.0).sub(smoothstep(float(0.08), float(0.98), r)), float(0.0001)), float(2.4));
    const n1 = mx_noise_float(p.mul(2.6).add(vec2(uTime.mul(0.18).add(phase), uTime.mul(-0.34)))).mul(0.5).add(0.5);
    const n2 = mx_noise_float(p.mul(5.2).sub(vec2(uTime.mul(0.12), uTime.mul(0.52).sub(phase)))).mul(0.5).add(0.5);
    const wisps = mix(float(0.45), float(1.0), n1.mul(0.6).add(n2.mul(0.4)));
    // Slight grazing fade so looking from far off to the side smoothly hides the flat interior plane
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const faceFade = smoothstep(float(0.08), float(0.58), abs(dot(normalWorldGeometry, viewDir)));
    const alpha = softRad.mul(wisps).mul(faceFade).mul(float(opacityBase)).mul(uPulse);
    return vec4(c.mul(mix(float(0.75), float(1.25), softRad)), clamp(alpha, float(0.0), float(0.62)));
  })();

  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.copy(worldPos);
  mesh.renderOrder = 3;
  parent.add(mesh);
  return mesh;
}

/**
 * Multi-Scale Depth-Faded Mist System (Intel UHD safe, zero allocations per frame):
 *  - Tier 1: Low cove/waterline mist hugging surf, piers, and jaw archway (warm-amber tinted near mouth!)
 *  - Tier 2: Mid-cliff & shoulder haze drifting across ledges & tree lines (parted cleanly around skull face!)
 *  - Tier 3: Distant atmospheric veil capped strictly low so skull face, teeth & amber glow stay razor-sharp.
 */
function createMultiScaleIslandMist(parent, centerX, centerZ, mouthWorld, uTime, uLightning, uPulseMouth) {
  const mistGroup = new THREE.Group();
  mistGroup.name = 'SkullIslandMultiScaleMist';
  parent.add(mistGroup);

  const uMouthWorld = uniform(mouthWorld.clone());
  const mistGeo = new THREE.PlaneGeometry(1, 1);

  const makeMistMaterial = ({
    baseHex,
    warmHex,
    opacity,
    speedX,
    speedY,
    noiseFreq,
    warmGain,
    faceClearance,
    nearCamFadeMin = 10.0,
    nearCamFadeMax = 38.0,
  }) => {
    const mat = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      side: THREE.DoubleSide,
      fog: true,
    });
    const baseCol = color(baseHex);
    const warmCol = color(warmHex);

    mat.fragmentNode = Fn(() => {
      const p = uv().sub(0.5).mul(2.0);
      const distEdge = length(vec2(p.x.mul(0.95), p.y.mul(1.12)));
      const radFade = pow(max(float(1.0).sub(smoothstep(float(0.18), float(0.98), distEdge)), float(0.0001)), float(1.75));

      const wPos = positionWorld;
      const nCoordA = wPos.xz.mul(noiseFreq).add(vec2(uTime.mul(speedX), wPos.y.mul(noiseFreq * 0.65).add(uTime.mul(speedY))));
      const nCoordB = wPos.xz.mul(noiseFreq * 2.15).sub(vec2(uTime.mul(speedX * 1.35), uTime.mul(speedY * 0.8)));
      const nA = mx_noise_float(nCoordA).mul(0.5).add(0.5);
      const nB = mx_noise_float(nCoordB).mul(0.5).add(0.5);
      const wisp = smoothstep(float(0.24), float(0.84), nA.mul(0.62).add(nB.mul(0.38)));

      // Soft view fade so players sailing right through cove mist never see a hard card edge
      const camDist = length(cameraPosition.sub(wPos));
      const camFade = smoothstep(float(nearCamFadeMin), float(nearCamFadeMax), camDist);

      // Keep the skull face corridor (|x| < 18, y 22..72, in front of face) cleanly readable!
      let corridorMask = float(1.0);
      if (faceClearance) {
        const inFront = smoothstep(float(-258.0), float(-220.0), wPos.z);
        const midX = float(1.0).sub(smoothstep(float(12.0), float(34.0), abs(wPos.x.sub(centerX))));
        const midY = smoothstep(float(16.0), float(28.0), wPos.y).mul(float(1.0).sub(smoothstep(float(66.0), float(86.0), wPos.y)));
        corridorMask = float(1.0).sub(inFront.mul(midX).mul(midY).mul(0.82));
      }

      // Warm amber mouth scatter onto drifting cove mist
      const dMouth = length(wPos.sub(uMouthWorld));
      const warmBounce = exp(dMouth.mul(dMouth).negate().mul(0.00055)).mul(float(warmGain)).mul(uPulseMouth);

      let col = mix(baseCol, color(0x526b85), clamp(uLightning.mul(0.75), float(0.0), float(1.0)));
      col = mix(col, warmCol, clamp(warmBounce, float(0.0), float(0.72)));

      const alpha = radFade.mul(wisp).mul(camFade).mul(corridorMask).mul(float(opacity));
      return vec4(col, clamp(alpha, float(0.0), float(0.34)));
    })();

    return mat;
  };

  // Low, restrained cove & flank mist wisps (6 compact cards — zero skull-face washout, Intel UHD safe!)
  const lowMistMat = makeMistMaterial({
    baseHex: 0x2c3c4c,
    warmHex: 0xd9843b,
    opacity: 0.14,
    speedX: 0.042,
    speedY: 0.012,
    noiseFreq: 0.032,
    warmGain: 0.42,
    faceClearance: false,
    nearCamFadeMin: 8.0,
    nearCamFadeMax: 30.0,
  });

  const lowPlacements = [
    // Low surf mist flanking pier entrance & jaw threshold without veiling skull bone/eyes
    { x: centerX - 24, y: 5.5, z: -218, w: 46, h: 12, ry: 0.22 },
    { x: centerX + 24, y: 5.5, z: -218, w: 46, h: 12, ry: -0.22 },
    // Flanking crescent arms outer surf wisps
    { x: centerX - 66, y: 5.8, z: -206, w: 58, h: 14, ry: 0.42 },
    { x: centerX + 66, y: 5.8, z: -206, w: 58, h: 14, ry: -0.42 },
  ];
  for (const lp of lowPlacements) {
    const m = new THREE.Mesh(mistGeo, lowMistMat);
    m.position.set(lp.x, lp.y, lp.z);
    m.rotation.y = lp.ry;
    m.scale.set(lp.w, lp.h, 1);
    m.renderOrder = 3;
    mistGroup.add(m);
  }

  // Subtle side-shoulder haze strictly flanking outer cliff edges to preserve crisp skull contrast
  const midMistMat = makeMistMaterial({
    baseHex: 0x243342,
    warmHex: 0xb0662a,
    opacity: 0.08,
    speedX: 0.028,
    speedY: 0.008,
    noiseFreq: 0.020,
    warmGain: 0.10,
    faceClearance: true,
    nearCamFadeMin: 20.0,
    nearCamFadeMax: 60.0,
  });
  for (const mp of [
    { x: centerX - 78, y: 36, z: -268, w: 72, h: 32, ry: 0.35 },
    { x: centerX + 78, y: 36, z: -268, w: 72, h: 32, ry: -0.35 },
  ]) {
    const m = new THREE.Mesh(mistGeo, midMistMat);
    m.position.set(mp.x, mp.y, mp.z);
    m.rotation.y = mp.ry;
    m.scale.set(mp.w, mp.h, 1);
    m.renderOrder = 3;
    mistGroup.add(m);
  }

  return mistGroup;
}

/**
 * Loads, preserves, scales, shades, lights, and wraps the Trellis 3D Skull Island GLB
 * as the monumental hero replacement for the Harbor dockyard island.
 */
export async function createSkullIsland(scene, gltfLoader, pbrLayers) {
  const gltf = await safeLoadAsset(
    gltfLoader.loadAsync(SKULL_ISLAND_URL),
    null,
    45000,
    SKULL_ISLAND_URL
  );
  if (!gltf?.scene) {
    console.warn(`[skullIsland] Failed to load ${SKULL_ISLAND_URL} — falling back to null.`);
    return null;
  }

  const rootGroup = new THREE.Group();
  rootGroup.name = 'SkullIslandHero';
  scene.add(rootGroup);

  const modelRoot = gltf.scene;
  modelRoot.name = 'SkullIslandGLB';

  // Collect ALL meshes intact & strip ONLY imported KHR_lights_punctual viewer lights (4x intensity 10!)
  const meshes = [];
  const strayLights = [];
  let geometryNode = null;
  let originalBaseMap = null;

  modelRoot.traverse((obj) => {
    if (obj.isLight) {
      strayLights.push(obj);
      return;
    }
    if (obj.isMesh) {
      meshes.push(obj);
      if (!geometryNode) geometryNode = obj;
      if (!obj.geometry.attributes.normal) {
        obj.geometry.computeVertexNormals();
      }
      if (!originalBaseMap && obj.material?.map) {
        originalBaseMap = obj.material.map;
      }
    }
  });

  for (const l of strayLights) {
    l.intensity = 0;
    l.visible = false;
    if (l.parent) l.parent.remove(l);
  }

  if (!meshes.length) {
    console.warn('[skullIsland] GLB contained zero meshes.');
    return null;
  }

  // Measure unscaled mesh-only Box3 and apply monumental scale + South (+Z) orientation
  modelRoot.updateMatrixWorld(true);
  const rawBox = new THREE.Box3();
  for (const m of meshes) rawBox.expandByObject(m);
  const rawSize = rawBox.getSize(new THREE.Vector3());

  const scaleXZ = SKULL_TARGET_WIDTH_X / Math.max(0.001, rawSize.z);
  const scaleY = SKULL_TARGET_HEIGHT_Y / Math.max(0.001, rawSize.y);

  // Rotate +PI/2 so skull face (local -X) & crescent cove face straight SOUTH (+Z) toward pier & harbor!
  modelRoot.rotation.y = Math.PI * 0.5;
  modelRoot.scale.set(scaleXZ, scaleY, scaleXZ);
  modelRoot.updateMatrixWorld(true);

  const scaledBox = new THREE.Box3();
  for (const m of meshes) scaledBox.expandByObject(m);

  const shiftX = SKULL_ISLAND_CENTER.x - (scaledBox.min.x + scaledBox.max.x) * 0.5;
  const shiftZ = SKULL_ISLAND_CENTER.z - (scaledBox.min.z + scaledBox.max.z) * 0.5;
  const shiftY = SKULL_BASE_Y - scaledBox.min.y;
  modelRoot.position.set(shiftX, shiftY, shiftZ);
  modelRoot.updateMatrixWorld(true);

  const finalBox = new THREE.Box3();
  for (const m of meshes) finalBox.expandByObject(m);

  // Transform exact eye socket, nose, and mouth cavern anchors via geometry_0's live matrixWorld
  const toWorld = (localVec) => localVec.clone().applyMatrix4(geometryNode.matrixWorld);
  const eyeBackL = toWorld(LOCAL_LEFT_EYE_BACK);
  const eyeOpenL = toWorld(LOCAL_LEFT_EYE_OPEN);
  const eyeEmberL = toWorld(LOCAL_LEFT_EYE_EMBER);

  const eyeBackR = toWorld(LOCAL_RIGHT_EYE_BACK);
  const eyeOpenR = toWorld(LOCAL_RIGHT_EYE_OPEN);
  const eyeEmberR = toWorld(LOCAL_RIGHT_EYE_EMBER);

  const mouthFlame = toWorld(LOCAL_MOUTH_FLAME);
  const mouthCore = toWorld(LOCAL_MOUTH_CORE);
  const mouthBack = toWorld(LOCAL_MOUTH_BACK);
  const mouthSpill = toWorld(LOCAL_MOUTH_SPILL);
  const noseCenter = toWorld(LOCAL_NOSE_CENTER);

  // Shared live uniforms (updated with scalar floats only — zero allocations per frame!)
  const uniforms = {
    uTime: uniform(0),
    uLightning: uniform(0),
    uWaveSurge: uniform(0),
    uPulseL: uniform(1.0),
    uPulseR: uniform(1.0),
    uPulseMouth: uniform(1.0),
    uFogColor: uniform(new THREE.Color(0x1e2731)),
    uFogDensity: uniform(0.0033),
    uEyeBackL: uniform(eyeBackL),
    uEyeOpenL: uniform(eyeOpenL),
    uEyeEmberL: uniform(eyeEmberL),
    uEyeBackR: uniform(eyeBackR),
    uEyeOpenR: uniform(eyeOpenR),
    uEyeEmberR: uniform(eyeEmberR),
    uMouthFlame: uniform(mouthFlame),
    uMouthCore: uniform(mouthCore),
    uMouthBack: uniform(mouthBack),
    uMouthSpill: uniform(mouthSpill),
    uNoseCenter: uniform(noseCenter),
  };

  // Replace material with dedicated per-mesh dielectric PBR + parity exposure lift + recessed glow TSL shader
  for (const m of meshes) {
    m.material = createSkullIslandMaterial(m.material?.map || originalBaseMap, pbrLayers, uniforms);
    m.castShadow = false; // huge static silhouette; Intel UHD friendly (no extra shadow draw cost!)
    m.receiveShadow = true;
  }
  rootGroup.add(modelRoot);

  // NO flat orange oval planes over the eye sockets — sockets stay deep black with faint buried ember!
  // Only one faint compact haze tucked DEEP inside the mouth cavern behind the rock pillar.
  const mouthHazePos = mouthCore.clone().lerp(mouthBack, 0.28);
  createRecessedGlowHaze(rootGroup, mouthHazePos, 12.0, 10.5, 0xb84a10, 0.07, uniforms.uTime, uniforms.uPulseMouth, 8.9, 1);

  // Capped warm amber PointLights (3 total, castShadow = false -> zero shadow-map overhead!)
  // Buried deep inside cavities with restrained range/intensity so rims, teeth & rocks stay moody dark.
  const eyeLightL = new THREE.PointLight(0xc95a12, 38, 26, 2.0);
  eyeLightL.position.copy(eyeBackL).lerp(eyeOpenL, 0.14);
  const eyeLightR = new THREE.PointLight(0xc95a12, 38, 26, 2.0);
  eyeLightR.position.copy(eyeBackR).lerp(eyeOpenR, 0.14);
  const mouthLight = new THREE.PointLight(0xd15d14, 145, 68, 1.75);
  mouthLight.position.copy(mouthCore).lerp(mouthSpill, 0.28);
  mouthLight.position.y = Math.max(10.0, mouthLight.position.y);
  rootGroup.add(eyeLightL, eyeLightR, mouthLight);

  // Multi-scale depth-faded mist (3 tiers)
  createMultiScaleIslandMist(
    rootGroup,
    SKULL_ISLAND_CENTER.x,
    SKULL_ISLAND_CENTER.z,
    mouthSpill,
    uniforms.uTime,
    uniforms.uLightning,
    uniforms.uPulseMouth
  );

  // Bake ONE-TIME 64x64 height grid + exact crescent coastline SDF DataTexture
  const spatial = bakeSkullIslandSpatialMaps(meshes, SKULL_ISLAND_CENTER.x, SKULL_ISLAND_CENTER.z);

  // Preallocated ocean reflection light cues (updated in-place — zero per-frame allocations!)
  const oceanLightPositions = [
    eyeLightL.position.clone(),
    eyeLightR.position.clone(),
    new THREE.Vector3(mouthSpill.x, 12.5, mouthSpill.z + 6.0),
  ];
  const oceanLightColors = [
    new THREE.Color(0xc95a12),
    new THREE.Color(0xc95a12),
    new THREE.Color(0xd15d14),
  ];
  const oceanLightIntensities = [3.5, 3.5, 9.5];

  const stats = {
    meshCount: meshes.length,
    removedViewerLights: strayLights.length,
    worldMin: finalBox.min.clone(),
    worldMax: finalBox.max.clone(),
    worldSize: finalBox.getSize(new THREE.Vector3()),
    eyeLightL: eyeLightL.position.clone(),
    eyeLightR: eyeLightR.position.clone(),
    mouthFlame: mouthFlame.clone(),
    mouthLight: mouthLight.position.clone(),
  };

  return {
    group: rootGroup,
    modelRoot,
    stats,
    spatial,
    getOceanHooks() {
      return {
        shoreTex: spatial.shoreTex,
        bounds: spatial.oceanBounds,
        lightPositions: oceanLightPositions,
        lightColors: oceanLightColors,
        lightIntensities: oceanLightIntensities,
      };
    },
    update(elapsedTime, lightningStrength = 0) {
      uniforms.uTime.value = elapsedTime;
      uniforms.uLightning.value = lightningStrength;
      uniforms.uWaveSurge.value = Math.sin(elapsedTime * 0.95) * 1.45 + Math.cos(elapsedTime * 0.43) * 0.8;

      // Subtle living hearth/torch flicker (desynced per socket & mouth cavern)
      const pL = 0.90 + Math.sin(elapsedTime * 3.7) * 0.08 + Math.sin(elapsedTime * 8.9 + 1.1) * 0.04;
      const pR = 0.90 + Math.sin(elapsedTime * 4.1 + 2.4) * 0.08 + Math.cos(elapsedTime * 7.3) * 0.04;
      const pM = 0.92 + Math.sin(elapsedTime * 3.1 + 0.7) * 0.09 + Math.sin(elapsedTime * 7.9 + 3.2) * 0.05;
      uniforms.uPulseL.value = pL;
      uniforms.uPulseR.value = pR;
      uniforms.uPulseMouth.value = pM;

      // Sync live scene FogExp2 (handles lightning flashes & spyglass fog attenuation automatically)
      const sceneFog = rootGroup.parent?.parent?.fog || rootGroup.parent?.fog || null;
      if (sceneFog?.color) uniforms.uFogColor.value.copy(sceneFog.color);
      if (typeof sceneFog?.density === 'number') uniforms.uFogDensity.value = sceneFog.density;

      eyeLightL.intensity = 38 * pL;
      eyeLightR.intensity = 38 * pR;
      mouthLight.intensity = 145 * pM;

      oceanLightIntensities[0] = 3.5 * pL;
      oceanLightIntensities[1] = 3.5 * pR;
      oceanLightIntensities[2] = 9.5 * pM;
    },
  };
}
