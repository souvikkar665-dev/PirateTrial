import * as THREE from 'three/webgpu';
import {
  abs,
  cameraPosition,
  clamp,
  color,
  cos,
  dot,
  float,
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
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { getWaveHeightAt } from './ocean.js';
import { spawnOceanSplash } from './splash.js';
import { HARBOR_DOCK_POS, HARBOR_SAFE_RADIUS } from './gameState.js';
import { buildLandCollisionGrid } from './collision.js';
import {
  createSkullIsland,
  SKULL_ISLAND_CENTER,
  SKULL_TARGET_WIDTH_X,
  SKULL_TARGET_HEIGHT_Y,
} from './skullIsland.js';
import {
  safeLoadAsset,
  runWithConcurrency,
  createSolidDataTexture,
} from './safeLoad.js';
import { loadLanternPrototype, createLanternInstance } from './lanternAsset.js';

function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Fast deterministic 2D value noise & ridged-multifractal fBM for jagged coastal peaks
function hash2(ix, iz, seed) {
  const n = Math.sin(ix * 127.1 + iz * 311.7 + seed * 74.7) * 43758.5453123;
  return n - Math.floor(n);
}

function vNoise2(x, z, seed) {
  const ix = Math.floor(x);
  const iz = Math.floor(z);
  const fx = x - ix;
  const fz = z - iz;
  const ux = fx * fx * (3 - 2 * fx);
  const uz = fz * fz * (3 - 2 * fz);
  const a = hash2(ix, iz, seed);
  const b = hash2(ix + 1, iz, seed);
  const c = hash2(ix, iz + 1, seed);
  const d = hash2(ix + 1, iz + 1, seed);
  return a + (b - a) * ux + (c - a) * uz + (a - b - c + d) * ux * uz;
}

function ridgedMF(x, z, seed, octaves = 5) {
  let sum = 0;
  let amp = 0.56;
  let freq = 1.0;
  let weight = 1.0;
  let norm = 0;
  for (let i = 0; i < octaves; i++) {
    const n = vNoise2(x * freq, z * freq, seed + i * 19.3) * 2 - 1;
    let ridge = 1.0 - Math.abs(n);
    ridge *= ridge;
    ridge *= weight;
    weight = Math.max(0.2, Math.min(1.0, ridge * 1.85));
    sum += ridge * amp;
    norm += amp;
    freq *= 2.07;
    amp *= 0.5;
  }
  return sum / Math.max(norm, 0.001);
}

/**
 * Evaluates asymmetric ridged mountain peaks, craggy sea cliffs, sheltered
 * jungle valleys, and sloped sandy cove beaches at local (lx, lz).
 */
function sampleIslandHeightLocal(isl, lx, lz) {
  const R = isl.radius;
  const s = isl.seed;

  const wx = (lx + (vNoise2(lx * 0.032, lz * 0.032, s + 3.1) - 0.5) * R * 0.56) / R;
  const wz = (lz + (vNoise2(lx * 0.032, lz * 0.032, s + 9.7) - 0.5) * R * 0.56) / R;

  // Asymmetric twin-peak / ridge silhouette carving deep sheltered valleys between peaks
  const d1 = Math.hypot(wx - Math.cos(s) * 0.22, wz - Math.sin(s) * 0.16);
  const d2 = Math.hypot(wx + Math.cos(s * 1.4) * 0.30, wz + Math.sin(s * 1.4) * 0.26);
  const d = Math.min(d1, d2 * 1.12);

  const edgeNoise = (vNoise2(wx * 3.1, wz * 3.1, s + 41.2) - 0.5) * 0.38;
  const radial = d + edgeNoise;

  if (radial > 1.18) return -5.5;

  const baseT = Math.max(0, 1 - radial / 1.15);
  const cliffFalloff = Math.pow(baseT, 0.60);
  const ridge = ridgedMF(wx * 2.25 + 1.3, wz * 2.25 - 0.9, s, 5);
  const terrace = Math.sin(baseT * 10.5 + ridge * 2.4) * 0.065 * baseT;

  let h = -4.8 + (isl.height + 4.8) * cliffFalloff * (0.46 + ridge * 0.80 + terrace);

  // Towering craggy summit spire
  if (d1 < 0.44) {
    const sp = 1 - d1 / 0.44;
    h += sp * sp * isl.height * 0.40 * (0.58 + ridge * 0.84);
  }

  // Sheltered sandy beach & shallow harbor cove on +Z side facing the wooden pier
  if (isl.isHarbor && lz > R * 0.04 && Math.abs(lx) < R * 0.60) {
    const coveT = Math.max(0, 1 - Math.abs(lx) / (R * 0.60));
    const southT = Math.min(1, (lz - R * 0.04) / (R * 0.64));
    const scoop = coveT * coveT * southT;
    h = THREE.MathUtils.lerp(h, -1.8, scoop * 0.90);
    // Gentle sloped tidal beach shelf right behind the cove opening
    if (lz > R * 0.02 && lz < R * 0.34 && Math.abs(lx) < R * 0.46) {
      h = Math.min(h, 2.2 + (R * 0.34 - lz) * 0.14);
    }
  }

  return h;
}

/**
 * Exact mathematical height query matching EVERY displaced vertex of both the
 * 5 main ridged mountain islands AND all 10 far-horizon mountains.
 * Returns -999 if (worldX, worldZ) falls outside that island's terrain bounds.
 */
function getIslandGroundHeight(island, worldX, worldZ) {
  const lx = worldX - island.x;
  const lz = worldZ - island.z;

  if (island.isHorizonMountain) {
    const r = island.radius;
    const halfBound = r * 1.1;
    if (Math.abs(lx) > halfBound || Math.abs(lz) > halfBound) return -999;
    const nx = lx / r;
    const nz = lz / r;
    const d = Math.hypot(nx, nz);
    if (d > 1.05) return -999;
    const ridge = ridgedMF(nx * 2.3 + island.seed, nz * 2.3 - island.seed * 0.6, island.seed, 4);
    const falloff = Math.pow(Math.max(0, 1 - d / 1.05), 0.72);
    return -10 + island.height * falloff * (0.42 + ridge * 0.94);
  }

  const halfBound = island.radius * 1.3;
  if (Math.abs(lx) > halfBound || Math.abs(lz) > halfBound) return -999;
  return sampleIslandHeightLocal(island, lx, lz);
}

/**
 * Exact terrain slope normal Y (cosine of slope angle) in world coordinates.
 */
function getIslandSlopeNormalY(island, worldX, worldZ) {
  const eps = 1.6;
  const hL = getIslandGroundHeight(island, worldX - eps, worldZ);
  const hR = getIslandGroundHeight(island, worldX + eps, worldZ);
  const hD = getIslandGroundHeight(island, worldX, worldZ - eps);
  const hU = getIslandGroundHeight(island, worldX, worldZ + eps);
  if (hL < -900 || hR < -900 || hD < -900 || hU < -900) return 0;
  const gx = (hR - hL) / (eps * 2);
  const gz = (hU - hD) / (eps * 2);
  return 1.0 / Math.hypot(gx, 1.0, gz);
}

/**
 * High-resolution 128x128 ridged-multifractal island mountain mesh grounded from
 * y = -3.5 underwater up to peak height.
 */
function createRidgedIslandGeometry(isl) {
  const segs = 128;
  const size = isl.radius * 2.6;
  const geo = new THREE.PlaneGeometry(size, size, segs, segs);
  geo.rotateX(-Math.PI / 2);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const h = getIslandGroundHeight(isl, isl.x + pos.getX(i), isl.z + pos.getZ(i));
    pos.setY(i, h < -900 ? -3.5 : Math.max(-3.5, h));
  }
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds towering jagged distant mountain-island silhouettes along the far
 * horizon (750–1,350 units out) using the EXACT SAME 5-layer height-and-slope
 * PBR triplanar terrain shader and unrotated world coordinates so every placed
 * cliff, boulder, tree, and fern aligns to the millimeter with getIslandGroundHeight!
 */
function createHorizonMountainRanges(scene, terrainMat) {
  const rangeGroup = new THREE.Group();
  rangeGroup.name = 'HorizonMountainSilhouettes';

  // Pull horizon mountains cleanly inside OCEAN_SIZE radius (900m) so they never clip off the ocean edge
  const peaks = [
    { ang: -2.65, dist: 560, r: 155, h: 155, seed: 2.1 },
    { ang: -2.05, dist: 690, r: 175, h: 185, seed: 5.4 },
    { ang: -1.45, dist: 620, r: 160, h: 165, seed: 8.7 },
    { ang: -0.78, dist: 720, r: 180, h: 195, seed: 12.2 },
    { ang: -0.18, dist: 590, r: 150, h: 150, seed: 15.9 },
    { ang: 0.48, dist: 670, r: 165, h: 175, seed: 19.3 },
    { ang: 1.18, dist: 640, r: 160, h: 168, seed: 23.6 },
    { ang: 1.92, dist: 730, r: 185, h: 205, seed: 27.8 },
    { ang: 2.55, dist: 650, r: 165, h: 172, seed: 31.4 },
    { ang: 3.02, dist: 740, r: 185, h: 200, seed: 35.1 },
  ];

  const mountainInfos = [];
  for (const p of peaks) {
    const mx = Math.cos(p.ang) * p.dist;
    const mz = Math.sin(p.ang) * p.dist;
    const islDesc = { x: mx, z: mz, radius: p.r, height: p.h, seed: p.seed, isHorizonMountain: true };

    const geo = new THREE.PlaneGeometry(p.r * 2.2, p.r * 2.2, 64, 64);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const h = getIslandGroundHeight(islDesc, mx + pos.getX(i), mz + pos.getZ(i));
      pos.setY(i, h < -900 ? -12 : h);
    }
    geo.computeVertexNormals();
    const m = new THREE.Mesh(geo, terrainMat);
    m.position.set(mx, 0, mz);
    rangeGroup.add(m);

    islDesc.mesh = m;
    mountainInfos.push(islDesc);
  }

  scene.add(rangeGroup);
  return mountainInfos;
}

function createSoulMistTexture() {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(64, 64, 4, 64, 64, 64);
  g.addColorStop(0.0, 'rgba(255, 206, 118, 0.56)');
  g.addColorStop(0.32, 'rgba(232, 162, 68, 0.28)');
  g.addColorStop(0.68, 'rgba(182, 108, 34, 0.08)');
  g.addColorStop(1.0, 'rgba(92, 48, 12, 0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

function createEmberMoteTexture() {
  const c = document.createElement('canvas');
  c.width = 64;
  c.height = 64;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(32, 32, 0, 32, 32, 32);
  g.addColorStop(0.0, 'rgba(255, 250, 224, 1.0)');
  g.addColorStop(0.24, 'rgba(255, 214, 148, 0.72)');
  g.addColorStop(0.60, 'rgba(255, 164, 88, 0.16)');
  g.addColorStop(1.0, 'rgba(255, 120, 40, 0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 64, 64);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Single crossed-quad billboard geometry (2 perpendicular planes = 4 tris, 360° visible)
 * so WebGPU/WGSL motes never hit the 1px gl_PointSize hardware clamp.
 */
function createCrossedMoteGeometry() {
  const pos = new Float32Array([
    -0.5, -0.5, 0,  0.5, -0.5, 0,  0.5,  0.5, 0, -0.5,  0.5, 0,
     0, -0.5, -0.5, 0, -0.5,  0.5, 0,  0.5,  0.5, 0,  0.5, -0.5,
  ]);
  const uv = new Float32Array([
    0, 0, 1, 0, 1, 1, 0, 1,
    0, 0, 1, 0, 1, 1, 0, 1,
  ]);
  const idx = new Uint16Array([
    0, 1, 2, 0, 2, 3,
    4, 5, 6, 4, 6, 7,
  ]);
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setAttribute('uv', new THREE.BufferAttribute(uv, 2));
  geo.setIndex(new THREE.BufferAttribute(idx, 1));
  return geo;
}

/**
 * Generates a soft radial surf-mist texture for crashing shoreline sea spray.
 */
function createSurfMistTexture() {
  const c = document.createElement('canvas');
  c.width = 128;
  c.height = 128;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  g.addColorStop(0.0, 'rgba(205, 224, 240, 0.75)');
  g.addColorStop(0.45, 'rgba(150, 178, 200, 0.34)');
  g.addColorStop(1.0, 'rgba(90, 120, 145, 0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, 128, 128);
  const tex = new THREE.CanvasTexture(c);
  tex.needsUpdate = true;
  return tex;
}

/**
 * Configures tiling repeat settings on color/ARM JPG textures or EXR normal maps
 * (disabling mipmaps on HalfFloat EXR maps for Intel Iris Xe WebGPU safety).
 */
function prepTilingTex(tex, isSRGB = false, isEXR = false) {
  if (!tex) return null;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  if (isEXR) {
    tex.generateMipmaps = false;
    tex.minFilter = THREE.LinearFilter;
    tex.magFilter = THREE.LinearFilter;
  } else {
    tex.anisotropy = 4;
  }
  tex.needsUpdate = true;
  return tex;
}

/**
 * Builds the 5-Layer Height & Slope `three/tsl` PBR Terrain Shader from the 5
 * extracted Poly Haven texture packs (sand, cliff_rock, mud, forest, grass):
 *  - World-space tiling scale 0.12 (with triplanar cliff projection!)
 *  - Tidal shoreline (y < 1.6): wet coast_sand_01 (roughness 0.14)
 *  - Steep cliffs (normal.y < 0.68): coast_land_rocks_01 * 0.75 basalt relief
 *  - Shaded valleys (normal.y >= 0.68, low/mid elev): mud_forest + forest_ground_04
 *  - Upper ridges/clearings (normal.y >= 0.72, high elev): leafy_grass + forest_ground_04
 */
function createFiveLayerTerrainMaterial(layers) {
  const mat = new THREE.MeshStandardNodeMaterial({
    color: 0xffffff,
    roughness: 0.45,
    metalness: 0.06,
    envMapIntensity: 1.45,
  });

  const uvScale = float(0.12);
  const uvXZ = positionWorld.xz.mul(uvScale);
  const uvXY = positionWorld.xy.mul(uvScale);
  const uvZY = positionWorld.zy.mul(uvScale);

  // Triplanar weights from unperturbed vertex normal so steep cliff faces NEVER stretch or cycle normalNode
  const absN = abs(normalWorldGeometry);
  const triW = pow(max(absN, vec3(0.001)), vec3(3.0));
  const triSum = max(triW.x.add(triW.y).add(triW.z), float(0.001));
  const wX = triW.x.div(triSum);
  const wY = triW.y.div(triSum);
  const wZ = triW.z.div(triSum);

  const sampleTriRGB = (tex) =>
    texture(tex, uvZY).rgb.mul(wX)
      .add(texture(tex, uvXZ).rgb.mul(wY))
      .add(texture(tex, uvXY).rgb.mul(wZ));

  // Macro variation noise eliminating visible tile repetition across big mountains
  const macroA = mx_noise_float(positionWorld.xz.mul(0.045)).mul(0.5).add(0.5);
  const macroB = mx_noise_float(positionWorld.xz.mul(0.095).add(vec2(13.7, -8.3))).mul(0.5).add(0.5);

  // 1. Diffuse layers (sRGB — tuned so real 2K Poly Haven sand/rock/mud/forest/grass read vividly in storm light)
  const sandCol = texture(layers.sand.diff, uvXZ).rgb;
  const rockCol = sampleTriRGB(layers.rock.diff).mul(0.95); // wet basalt detail visible
  const mudCol = texture(layers.mud.diff, uvXZ).rgb;
  const forestCol = texture(layers.forest.diff, uvXZ).rgb;
  const grassCol = texture(layers.grass.diff, uvXZ).rgb;

  // 2. Real Roughness extracted from green channel (.g) of Poly Haven ARM maps
  const sandR = texture(layers.sand.arm, uvXZ).g;
  const rockR = texture(layers.rock.arm, uvXZ).g.mul(0.55); // rain-slick basalt
  const mudR = texture(layers.mud.arm, uvXZ).g.mul(0.52);   // damp jungle mud
  const forestR = texture(layers.forest.arm, uvXZ).g.mul(0.68);
  const grassR = texture(layers.grass.arm, uvXZ).g.mul(0.72);

  // 3. Height & slope blend masks (using geometry normal to avoid normalNode recursion)
  const nY = clamp(normalWorldGeometry.y, 0.0, 1.0);
  const posY = positionWorld.y;

  // Shaded valleys & trail beds: mud_forest + forest_ground_04
  const valleyAlbedo = mix(mudCol, forestCol, smoothstep(float(0.32), float(0.68), macroA));
  const valleyRough = mix(mudR, forestR, smoothstep(float(0.32), float(0.68), macroA));

  // Upper island ridges & clearings: leafy_grass + forest_ground_04
  const ridgeAlbedo = mix(forestCol, grassCol, smoothstep(float(0.28), float(0.72), macroB));
  const ridgeRough = mix(forestR, grassR, smoothstep(float(0.28), float(0.72), macroB));

  const highMask = smoothstep(float(9.0), float(18.0), posY).mul(smoothstep(float(0.70), float(0.80), nY));
  let groundAlbedo = mix(valleyAlbedo, ridgeAlbedo, highMask);
  let groundRough = mix(valleyRough, ridgeRough, highMask);

  // Steep cliff faces (worldNormal.y < 0.68): coast_land_rocks_01 with basalt contrast
  const cliffMask = float(1.0).sub(smoothstep(float(0.54), float(0.72), nY));
  groundAlbedo = mix(groundAlbedo, rockCol, cliffMask);
  groundRough = mix(groundRough, rockR, cliffMask);

  // Tidal shoreline (worldPos.y < 1.6): wet coast_sand_01 (roughness 0.14)
  const shoreMask = float(1.0).sub(smoothstep(float(0.6), float(2.4), posY));
  const wetSandTint = mix(sandCol.mul(0.58), sandCol.mul(0.85), smoothstep(float(-0.4), float(1.6), posY));
  const finalAlbedo = mix(groundAlbedo, wetSandTint, shoreMask).mul(vec3(1.05, 1.12, 1.16));
  const wetShoreRough = mix(float(0.14), sandR.mul(0.65), smoothstep(float(0.4), float(2.2), posY));
  const finalRough = clamp(mix(groundRough, wetShoreRough, shoreMask), float(0.12), float(0.78));

  // 4. Strong normal relief from real EXR GL normal maps (falls back cleanly if any EXR fails)
  const sampleNorPerturb = (norTex, uvCoord, strength) => {
    if (!norTex) return vec3(0.0, 0.0, 0.0);
    const nSample = texture(norTex, uvCoord).rgb.mul(2.0).sub(1.0);
    return vec3(nSample.x.mul(strength), 0.0, nSample.y.mul(strength));
  };

  let norPerturb = vec3(0.0, 0.0, 0.0);
  if (layers.rock.nor && layers.sand.nor && layers.mud.nor && layers.forest.nor && layers.grass.nor) {
    const pSand = sampleNorPerturb(layers.sand.nor, uvXZ, 0.55);
    const pRock = sampleNorPerturb(layers.rock.nor, uvXY.mul(wZ).add(uvZY.mul(wX)).add(uvXZ.mul(wY)), 1.05);
    const pMud = sampleNorPerturb(layers.mud.nor, uvXZ, 0.72);
    const pFor = sampleNorPerturb(layers.forest.nor, uvXZ, 0.75);
    const pGra = sampleNorPerturb(layers.grass.nor, uvXZ, 0.65);

    const pValley = mix(pMud, pFor, smoothstep(float(0.32), float(0.68), macroA));
    const pRidge = mix(pFor, pGra, smoothstep(float(0.28), float(0.72), macroB));
    const pGround = mix(pValley, pRidge, highMask);
    norPerturb = mix(mix(pGround, pRock, cliffMask), pSand, shoreMask);
  } else {
    // Fallback procedural micro-relief if EXR texture unavailable
    const hC = mx_noise_float(uvXZ.mul(6.0));
    const gx = mx_noise_float(uvXZ.mul(6.0).add(vec2(0.18, 0.0))).sub(hC);
    const gz = mx_noise_float(uvXZ.mul(6.0).add(vec2(0.0, 0.18))).sub(hC);
    norPerturb = vec3(gx, 0.0, gz).mul(mix(0.35, 0.75, cliffMask));
  }

  mat.colorNode = finalAlbedo;
  mat.roughnessNode = finalRough;
  mat.normalNode = transformNormalToView(normalize(normalWorldGeometry.add(norPerturb)));
  return mat;
}

/**
 * Preserves REAL Poly Haven .gltf rock material (map, normalMap, roughnessMap)
 * intact while applying wet dark basalt storm tinting.
 */
function preserveWetRockMaterial(origMat) {
  if (!origMat) {
    return new THREE.MeshStandardMaterial({
      color: 0x444e57,
      roughness: 0.24,
      metalness: 0.08,
      envMapIntensity: 1.55,
    });
  }
  const mat = origMat.clone();
  if (mat.map) {
    mat.map.colorSpace = THREE.SRGBColorSpace;
    mat.map.needsUpdate = true;
  }
  mat.color.setHex(0x3e4852);
  mat.roughness = 0.34;
  mat.metalness = 0.08;
  mat.envMapIntensity = 1.25;
  mat.needsUpdate = true;
  return mat;
}

/**
 * Preserves REAL Poly Haven timber/brass material (pier, crates, barrels, cannons, buckets, lanterns).
 */
function preserveWetWoodMaterial(origMat, tintHex = 0x9c9288, metalness = 0.12) {
  if (!origMat) {
    return new THREE.MeshStandardMaterial({ color: tintHex, roughness: 0.26, metalness });
  }
  const mat = origMat.clone();
  if (mat.map) {
    mat.map.colorSpace = THREE.SRGBColorSpace;
    mat.map.needsUpdate = true;
  }
  mat.color.setHex(tintHex);
  mat.roughness = Math.min(mat.roughness || 0.55, 0.28);
  mat.metalness = metalness;
  mat.envMapIntensity = 1.5;
  mat.needsUpdate = true;
  return mat;
}

/**
 * Creates a storm wind-swaying material for undergrowth (`fern_02`, `grass_medium_01`,
 * `moss_01`) anchored at y = 0 (`positionNode`), preserving real Poly Haven textures.
 * Set `keyBlackBG = true` ONLY for JPG leaf/grass/moss atlases with black backgrounds.
 */
function createWindClutterMaterial(origMat, uWindTime, swayAmp = 0.42, swayHeight = 1.1, keyBlackBG = false) {
  const mat = new THREE.MeshStandardNodeMaterial({
    color: 0xffffff,
    map: origMat?.map || null,
    normalMap: origMat?.normalMap || null,
    roughness: 0.34,
    metalness: 0.04,
    envMapIntensity: 1.4,
    side: THREE.DoubleSide,
    alphaTest: keyBlackBG ? 0.4 : 0.0,
  });

  if (origMat?.map) {
    origMat.map.colorSpace = THREE.SRGBColorSpace;
    origMat.map.needsUpdate = true;
    const texCol = texture(origMat.map).rgb;
    mat.colorNode = texCol.mul(vec3(0.68, 0.80, 0.64));
    if (keyBlackBG) {
      const peakC = max(max(texCol.r, texCol.g), texCol.b);
      mat.opacityNode = smoothstep(float(0.05), float(0.18), peakC);
    }
  } else {
    mat.colorNode = color(0x284222);
  }

  // Vertex wind sway strictly pinned at root y = 0
  const anchor = smoothstep(float(0.02), float(swayHeight), positionLocal.y);
  const gust = sin(uWindTime.mul(2.4).add(positionWorld.x.mul(0.25)).add(positionWorld.z.mul(0.21)))
    .mul(0.7)
    .add(cos(uWindTime.mul(4.8).add(positionWorld.z.mul(0.45))).mul(0.3));
  mat.positionNode = positionLocal.add(
    vec3(gust.mul(swayAmp).mul(anchor), float(0.0), gust.mul(swayAmp * 0.48).mul(anchor))
  );
  return mat;
}

/**
 * Organic animated coastal surf foam hugging rocky cliff perimeters.
 */
function createShoreFoamRing(radius, seed) {
  const geo = new THREE.RingGeometry(radius * 0.80, radius * 1.24, 52, 1);
  geo.rotateX(-Math.PI / 2);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    const ang = Math.atan2(z, x);
    const wobble =
      1.0 +
      Math.sin(ang * 5 + seed) * 0.11 +
      Math.cos(ang * 9 - seed * 0.7) * 0.07 +
      Math.sin(ang * 13 + seed * 1.8) * 0.04;
    pos.setX(i, x * wobble);
    pos.setZ(i, z * wobble);
  }

  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const n = mx_noise_float(positionWorld.xz.mul(0.22)).mul(0.5).add(0.5);
  const ringAlpha = smoothstep(float(0.30), float(0.76), n).mul(0.32);
  mat.fragmentNode = vec4(color(0xc6dae8), ringAlpha);

  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.y = 0.28;
  mesh.renderOrder = 2;
  return mesh;
}

/**
 * Full-scale coastal jungle tree geometry (2.4x–3.8x instance scale!) textured
 * with REAL Poly Haven 2K bark & botanical leaf maps + TSL storm wind-sway
 * (`positionNode` anchored at trunk root y = 0) + crisp alphaTest: 0.4 cutout.
 */
function createWindSwayTreeParts(trunkTex, trunkNormal, leafTex, uWindTime, variant = 'island') {
  const swayHeight = variant === 'jacaranda' ? 6.2 : variant === 'fir' ? 3.8 : 4.8;
  const rootAnchor = smoothstep(float(0.1), float(swayHeight), positionLocal.y);
  const windGust = sin(uWindTime.mul(1.85).add(positionWorld.x.mul(0.06)).add(positionWorld.z.mul(0.05)))
    .mul(0.65)
    .add(cos(uWindTime.mul(3.4).add(positionWorld.x.mul(0.14))).mul(0.28));
  const swayOffset = vec3(
    windGust.mul(variant === 'fir' ? 0.34 : 0.56).mul(rootAnchor.mul(rootAnchor)),
    float(0.0),
    windGust.mul(0.26).mul(rootAnchor.mul(rootAnchor))
  );

  const trunkMat = new THREE.MeshStandardNodeMaterial({
    color: 0x625a52,
    map: trunkTex || null,
    normalMap: trunkNormal || null,
    roughness: 0.42,
    metalness: 0.04,
    envMapIntensity: 1.25,
  });
  if (trunkNormal) trunkMat.normalScale = new THREE.Vector2(1.15, 1.15);
  trunkMat.positionNode = positionLocal.add(swayOffset.mul(0.65));

  const leafMat = new THREE.MeshStandardNodeMaterial({
    color: 0xffffff,
    map: leafTex || null,
    roughness: 0.30,
    metalness: 0.04,
    envMapIntensity: 1.45,
    side: THREE.DoubleSide,
    alphaTest: 0.4,
  });
  if (leafTex) {
    const texCol = texture(leafTex).rgb;
    const peakC = max(max(texCol.r, texCol.g), texCol.b);
    const wetTint = variant === 'jacaranda' ? vec3(0.55, 0.72, 0.52) : vec3(0.48, 0.68, 0.44);
    leafMat.colorNode = texCol.mul(wetTint);
    leafMat.opacityNode = smoothstep(float(0.06), float(0.18), peakC);
  } else {
    leafMat.colorNode = color(0x213b24);
  }
  leafMat.positionNode = positionLocal.add(swayOffset);

  const trunkPositions = [];
  const trunkNormals = [];
  const trunkUVs = [];
  const trunkIndices = [];
  let vBase = 0;

  const appendBranch = (pts, r0, r1, segs = 6) => {
    for (let i = 0; i < pts.length; i++) {
      const p = pts[i];
      const t = i / (pts.length - 1);
      const r = THREE.MathUtils.lerp(r0, r1, t);
      for (let s = 0; s < segs; s++) {
        const a = (s / segs) * Math.PI * 2;
        const cx = Math.cos(a);
        const cz = Math.sin(a);
        trunkPositions.push(p.x + cx * r, p.y, p.z + cz * r);
        trunkNormals.push(cx, 0.2, cz);
        trunkUVs.push(s / segs, t * 2.5);
      }
    }
    for (let i = 0; i < pts.length - 1; i++) {
      for (let s = 0; s < segs; s++) {
        const s2 = (s + 1) % segs;
        const a = vBase + i * segs + s;
        const b = vBase + i * segs + s2;
        const c = vBase + (i + 1) * segs + s;
        const d = vBase + (i + 1) * segs + s2;
        trunkIndices.push(a, c, b, b, c, d);
      }
    }
    vBase += pts.length * segs;
  };

  appendBranch(
    [
      new THREE.Vector3(0, -0.7, 0),
      new THREE.Vector3(0.24, swayHeight * 0.28, -0.14),
      new THREE.Vector3(-0.18, swayHeight * 0.65, 0.22),
      new THREE.Vector3(0.14, swayHeight, -0.10),
    ],
    variant === 'fir' ? 0.19 : 0.34,
    variant === 'fir' ? 0.05 : 0.12,
    6
  );

  const boughCount = variant === 'fir' ? 4 : 3;
  for (let b = 0; b < boughCount; b++) {
    const ang = (b / boughCount) * Math.PI * 2 + 0.5;
    const len = variant === 'jacaranda' ? 2.8 : variant === 'fir' ? 1.35 : 2.0;
    const startY = swayHeight * (0.48 + b * 0.11);
    appendBranch(
      [
        new THREE.Vector3(0, startY, 0),
        new THREE.Vector3(Math.cos(ang) * len * 0.55, startY + len * 0.25, Math.sin(ang) * len * 0.55),
        new THREE.Vector3(Math.cos(ang) * len, startY + len * 0.12, Math.sin(ang) * len),
      ],
      0.13,
      0.045,
      5
    );
  }

  const trunkGeo = new THREE.BufferGeometry();
  trunkGeo.setAttribute('position', new THREE.Float32BufferAttribute(trunkPositions, 3));
  trunkGeo.setAttribute('normal', new THREE.Float32BufferAttribute(trunkNormals, 3));
  trunkGeo.setAttribute('uv', new THREE.Float32BufferAttribute(trunkUVs, 2));
  trunkGeo.setIndex(trunkIndices);
  trunkGeo.computeVertexNormals();

  const lPos = [];
  const lNrm = [];
  const lUV = [];
  const lIdx = [];
  let lv = 0;
  const fronds = variant === 'jacaranda' ? 16 : variant === 'fir' ? 12 : 14;
  for (let f = 0; f < fronds; f++) {
    const ang = (f / fronds) * Math.PI * 2 + (f % 2) * 0.35;
    const ringR =
      variant === 'jacaranda'
        ? 1.35 + (f % 3) * 0.72
        : variant === 'fir'
          ? 0.38 + (f % 3) * 0.26
          : 0.85 + (f % 3) * 0.54;
    const fy = swayHeight * (0.56 + (f % 4) * 0.11);
    const size = variant === 'jacaranda' ? 3.1 : variant === 'fir' ? 1.65 : 2.35;
    const tilt = 0.25 + (f % 3) * 0.24;

    const dirX = Math.cos(ang);
    const dirZ = Math.sin(ang);
    const sideX = -dirZ;
    const sideZ = dirX;

    const cx = dirX * ringR;
    const cz = dirZ * ringR;
    const halfW = size * 0.52;
    const halfL = size * 0.62;
    const archDrop = -size * 0.24;

    lPos.push(
      cx - sideX * halfW - dirX * halfL * 0.4, fy + halfL * tilt, cz - sideZ * halfW - dirZ * halfL * 0.4,
      cx + sideX * halfW - dirX * halfL * 0.4, fy + halfL * tilt, cz + sideZ * halfW - dirZ * halfL * 0.4,
      cx - sideX * halfW + dirX * halfL, fy + archDrop, cz - sideZ * halfW + dirZ * halfL,
      cx + sideX * halfW + dirX * halfL, fy + archDrop, cz + sideZ * halfW + dirZ * halfL
    );
    lNrm.push(0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0);
    lUV.push(0, 0, 1, 0, 0, 1, 1, 1);
    lIdx.push(lv, lv + 1, lv + 2, lv + 1, lv + 3, lv + 2);
    lv += 4;
  }

  const leafGeo = new THREE.BufferGeometry();
  leafGeo.setAttribute('position', new THREE.Float32BufferAttribute(lPos, 3));
  leafGeo.setAttribute('normal', new THREE.Float32BufferAttribute(lNrm, 3));
  leafGeo.setAttribute('uv', new THREE.Float32BufferAttribute(lUV, 2));
  leafGeo.setIndex(lIdx);

  return { trunkGeo, trunkMat, leafGeo, leafMat, canopyHeight: swayHeight };
}

function bakeCenteredGeometry(meshObj, centerBottom = false) {
  meshObj.updateMatrixWorld(true);
  const g = meshObj.geometry.clone();
  g.applyMatrix4(meshObj.matrixWorld);
  g.computeBoundingBox();
  const box = g.boundingBox;
  const c = box.getCenter(new THREE.Vector3());
  g.translate(-c.x, centerBottom ? -box.min.y : -c.y, -c.z);
  g.computeBoundingBox();
  g.computeBoundingSphere();
  return g;
}

/**
 * Creates the 90% UE5 AAA tropical stormy archipelago:
 *  - 160x160 ridged mountain islands with 5-layer TSL PBR textures + triplanar cliffs
 *  - Massive 2.4x–5.0x overlapping photogrammetry rock/cliff InstancedMeshes
 *  - Full-scale 2.4x–3.8x jungle trees + 3D ferns, grass clumps, moss, fallen logs
 *  - Harbor wooden pier + bucket, barrel, crate, cannon & lantern props
 *  - Horizon mountain silhouettes (800–1,350 units) + surf mist + full physics
 */
export async function createWorld(scene, gameState, hooks = {}) {
  const gltfLoader = new GLTFLoader();
  const texLoader = new THREE.TextureLoader();

  const worldGroup = new THREE.Group();
  worldGroup.name = 'ArchipelagoWorld';
  scene.add(worldGroup);

  const uWindTime = uniform(0);

  // Bounded 4-wide concurrency queue: timeout starts ONLY when a request actually begins,
  // eliminating HTTP/1.1 connection starvation and false simultaneous timeouts!
  // Also skip CPU-freezing 49 MB 2K .exr normal map decoding at boot (crisp procedural micro-relief
  // pairs with ALL 10 real 2K Poly Haven diff+arm JPGs and ALL 13 real Poly Haven .gltf models!).
  const safeGltfTask = (url) => () =>
    safeLoadAsset(gltfLoader.loadAsync(url), null, 30000, url);
  const safeTexTask = (url, r, g, b, isSRGB) => () =>
    safeLoadAsset(texLoader.loadAsync(url), createSolidDataTexture(r, g, b, isSRGB), 30000, url);

  if (hooks.onProgress) hooks.onProgress('RAISING HARBOR ISLANDS...');

  const loadTasks = [
    safeGltfTask('./models/cliff/namaqualand_cliff_02_2k.gltf'),
    safeGltfTask('./models/boulder/namaqualand_boulder_02_2k.gltf'),
    safeGltfTask('./models/rock_moss/rock_moss_set_01_2k.gltf'),
    safeGltfTask('./models/pier/modular_wooden_pier_2k.gltf'),
    safeGltfTask('./models/cannon/cannon_01_2k.gltf'),
    safeGltfTask('./models/barrel/wine_barrel_01_2k.gltf'),
    safeGltfTask('./models/crate/wooden_crate_01_2k.gltf'),
    () => loadLanternPrototype(),
    safeGltfTask('./models/fern/fern_02_2k.gltf'),
    safeGltfTask('./models/grass_clump/grass_medium_01_2k.gltf'),
    safeGltfTask('./models/branches/dry_branches_medium_01_2k.gltf'),
    safeGltfTask('./models/moss/moss_01_2k.gltf'),
    safeGltfTask('./models/bucket/wooden_bucket_01_2k.gltf'),
    safeTexTask('./models/island_tree/textures/island_tree_01_diff_2k.jpg', 92, 78, 66, true),
    safeTexTask('./models/island_tree/textures/island_tree_01_nor_gl_2k.jpg', 128, 128, 255, false),
    safeTexTask('./models/island_tree/textures/island_tree_01_leaves_diff_2k.jpg', 48, 78, 42, true),
    safeTexTask('./models/jacaranda/textures/jacaranda_tree_trunk_diff_2k.jpg', 88, 74, 62, true),
    safeTexTask('./models/jacaranda/textures/jacaranda_tree_trunk_nor_gl_2k.jpg', 128, 128, 255, false),
    safeTexTask('./models/jacaranda/textures/jacaranda_tree_leaves_diff_2k.jpg', 54, 86, 48, true),
    safeTexTask('./textures/sand/textures/coast_sand_01_diff_2k.jpg', 132, 118, 96, true),
    safeTexTask('./textures/sand/textures/coast_sand_01_arm_2k.jpg', 255, 165, 0, false),
    safeTexTask('./textures/cliff_rock/textures/coast_land_rocks_01_diff_2k.jpg', 86, 92, 98, true),
    safeTexTask('./textures/cliff_rock/textures/coast_land_rocks_01_arm_2k.jpg', 255, 155, 0, false),
    safeTexTask('./textures/mud/textures/mud_forest_diff_2k.jpg', 68, 56, 42, true),
    safeTexTask('./textures/mud/textures/mud_forest_arm_2k.jpg', 255, 150, 0, false),
    safeTexTask('./textures/forest/textures/forest_ground_04_diff_2k.jpg', 64, 72, 46, true),
    safeTexTask('./textures/forest/textures/forest_ground_04_arm_2k.jpg', 255, 170, 0, false),
    safeTexTask('./textures/grass/textures/leafy_grass_diff_2k.jpg', 56, 82, 44, true),
    safeTexTask('./textures/grass/textures/leafy_grass_arm_2k.jpg', 255, 175, 0, false),
  ];

  const [
    cliffGltf,
    boulderGltf,
    rockMossGltf,
    pierGltf,
    cannonGltf,
    barrelGltf,
    crateGltf,
    lanternGltf,
    fernGltf,
    grassClumpGltf,
    branchesGltf,
    mossGltf,
    bucketGltf,
    islandBarkTex,
    islandBarkNor,
    islandLeafTex,
    jacarandaBarkTex,
    jacarandaBarkNor,
    jacarandaLeafTex,
    sandDiff, sandArm,
    rockDiff, rockArm,
    mudDiff, mudArm,
    forestDiff, forestArm,
    grassDiff, grassArm,
  ] = await runWithConcurrency(loadTasks, 4, (done, total) => {
    if (hooks.onProgress) hooks.onProgress(`RAISING HARBOR ISLANDS (${done}/${total})...`);
  });

  const sandNor = null;
  const rockNor = null;
  const mudNor = null;
  const forestNor = null;
  const grassNor = null;

  if (islandLeafTex) islandLeafTex.colorSpace = THREE.SRGBColorSpace;
  if (jacarandaLeafTex) jacarandaLeafTex.colorSpace = THREE.SRGBColorSpace;
  if (islandBarkTex) islandBarkTex.colorSpace = THREE.SRGBColorSpace;
  if (jacarandaBarkTex) jacarandaBarkTex.colorSpace = THREE.SRGBColorSpace;

  const terrainLayers = {
    sand: { diff: prepTilingTex(sandDiff, true), arm: prepTilingTex(sandArm, false), nor: prepTilingTex(sandNor, false, true) },
    rock: { diff: prepTilingTex(rockDiff, true), arm: prepTilingTex(rockArm, false), nor: prepTilingTex(rockNor, false, true) },
    mud: { diff: prepTilingTex(mudDiff, true), arm: prepTilingTex(mudArm, false), nor: prepTilingTex(mudNor, false, true) },
    forest: { diff: prepTilingTex(forestDiff, true), arm: prepTilingTex(forestArm, false), nor: prepTilingTex(forestNor, false, true) },
    grass: { diff: prepTilingTex(grassDiff, true), arm: prepTilingTex(grassArm, false), nor: prepTilingTex(grassNor, false, true) },
  };
  const terrainMat = createFiveLayerTerrainMaterial(terrainLayers);

  const findOrigMat = (gltf) => {
    if (!gltf?.scene) return null;
    let found = null;
    gltf.scene.traverse((o) => {
      if (!found && o.isMesh && o.material) found = o.material;
    });
    return found;
  };

  // Preserve real Poly Haven textures on cliffs, boulders, moss rocks & fallen branches
  const wetCliffMat = preserveWetRockMaterial(findOrigMat(cliffGltf));
  const wetBoulderMat = preserveWetRockMaterial(findOrigMat(boulderGltf));
  const wetMossRockMat = preserveWetRockMaterial(findOrigMat(rockMossGltf));
  const branchMat = preserveWetWoodMaterial(findOrigMat(branchesGltf), 0x615245, 0.05);

  // Storm-wind-animated undergrowth materials (fern_02 is solid 3D leaves -> keyBlackBG = false!)
  const fernMat = createWindClutterMaterial(findOrigMat(fernGltf), uWindTime, 0.45, 0.85, false);
  const grassClumpMat = createWindClutterMaterial(findOrigMat(grassClumpGltf), uWindTime, 0.36, 0.65, true);
  const mossMat = createWindClutterMaterial(findOrigMat(mossGltf), uWindTime, 0.08, 0.35, true);

  let cliffGeo = null;
  if (cliffGltf?.scene) cliffGltf.scene.traverse((o) => { if (!cliffGeo && o.isMesh) cliffGeo = bakeCenteredGeometry(o, true); });
  let boulderGeo = null;
  if (boulderGltf?.scene) boulderGltf.scene.traverse((o) => { if (!boulderGeo && o.isMesh) boulderGeo = bakeCenteredGeometry(o, true); });
  const mossRockGeos = [];
  if (rockMossGltf?.scene) rockMossGltf.scene.traverse((o) => { if (o.isMesh) mossRockGeos.push(bakeCenteredGeometry(o, true)); });

  // Pick compact undergrowth geometries for crisp silhouettes at Intel Iris Xe FPS
  const fernGeos = [];
  if (fernGltf?.scene) {
    fernGltf.scene.traverse((o) => {
      if (o.isMesh && o.geometry.index && o.geometry.index.count / 3 < 1000) {
        fernGeos.push(bakeCenteredGeometry(o, true));
      }
    });
    if (!fernGeos.length) {
      fernGltf.scene.traverse((o) => { if (!fernGeos.length && o.isMesh) fernGeos.push(bakeCenteredGeometry(o, true)); });
    }
  }

  const grassGeos = [];
  if (grassClumpGltf?.scene) {
    grassClumpGltf.scene.traverse((o) => {
      if (o.isMesh && grassGeos.length < 3) {
        const tris = (o.geometry.index ? o.geometry.index.count : o.geometry.attributes.position.count) / 3;
        if (tris >= 240 && tris <= 520) grassGeos.push(bakeCenteredGeometry(o, true));
      }
    });
    if (!grassGeos.length) {
      grassClumpGltf.scene.traverse((o) => { if (!grassGeos.length && o.isMesh) grassGeos.push(bakeCenteredGeometry(o, true)); });
    }
  }

  const branchGeos = [];
  if (branchesGltf?.scene) branchesGltf.scene.traverse((o) => { if (o.isMesh) branchGeos.push(bakeCenteredGeometry(o, true)); });

  const mossPatchGeos = [];
  if (mossGltf?.scene) mossGltf.scene.traverse((o) => { if (o.isMesh && mossPatchGeos.length < 3) mossPatchGeos.push(bakeCenteredGeometry(o, true)); });

  // ── Mount Trellis 3D Skull Island GLB as Hero Replacement for the Dockyard Island ──
  if (hooks.onProgress) hooks.onProgress('AWAKENING SKULL ISLAND...');
  const skullIsland = await createSkullIsland(worldGroup, gltfLoader, terrainLayers);
  const skullActive = !!skullIsland;

  // ── 5 Islands (Hero Skull Island at Harbor + 4 Ridged Mountain Archipelago Islands) ──
  const islands = [
    skullActive
      ? {
          name: 'HarborCoveIsland',
          x: SKULL_ISLAND_CENTER.x,
          z: SKULL_ISLAND_CENTER.z,
          radius: SKULL_TARGET_WIDTH_X * 0.54,
          height: SKULL_TARGET_HEIGHT_Y,
          collisionRadius: 88,
          isHarbor: true,
          isSkullHero: true,
          seed: 1.7,
        }
      : { name: 'HarborCoveIsland', x: 0, z: -252, radius: 68, height: 36, collisionRadius: 56, isHarbor: true, seed: 1.7 },
    { name: 'NorthEastBasaltIsle', x: 430, z: -410, radius: 64, height: 44, collisionRadius: 52, seed: 4.3 },
    { name: 'NorthWestTempestAtoll', x: -510, z: -360, radius: 72, height: 41, collisionRadius: 58, seed: 7.9 },
    { name: 'SouthEastCragIsle', x: 490, z: 390, radius: 60, height: 46, collisionRadius: 50, seed: 11.2 },
    { name: 'SouthWestStormReach', x: -640, z: 460, radius: 78, height: 50, collisionRadius: 65, seed: 15.6 },
  ];

  const getWorldGroundHeight = (isl, wx, wz) => {
    if (isl.isSkullHero && skullIsland) {
      return skullIsland.spatial.sampleGroundHeight(wx, wz);
    }
    return getIslandGroundHeight(isl, wx, wz);
  };

  const rockColliders = [];
  const rockShapes = [];
  const treeColliders = [];
  const surfMistSprites = [];
  const proceduralIslandMeshes = [];
  const surfTex = createSurfMistTexture();

  for (const isl of islands) {
    if (isl.isSkullHero && skullIsland) continue;

    const geo = createRidgedIslandGeometry(isl);
    const mesh = new THREE.Mesh(geo, terrainMat);
    mesh.position.set(isl.x, 0, isl.z);
    mesh.receiveShadow = true;
    mesh.castShadow = false;
    worldGroup.add(mesh);
    proceduralIslandMeshes.push({ isl, mesh });

    const foam = createShoreFoamRing(isl.radius * 0.96, isl.seed);
    foam.position.set(isl.x, 0.28, isl.z);
    worldGroup.add(foam);

    rockColliders.push({ x: isl.x, z: isl.z, r: isl.collisionRadius * 0.84, isl });
  }

  // Towering jagged horizon mountain silhouettes (750–1,350 units) with SAME 5-layer PBR shader!
  const horizonMountains = createHorizonMountainRanges(scene, terrainMat);

  // ── Massive Overlapping 3D Cliffs & Boulders on ALL 5 Islands + Far Horizon Mountains ──
  const rand = mulberry32(90210);
  const dummy = new THREE.Object3D();

  // Helper returning exact local bounding height so rocks sink cleanly by 25% of their height
  const getGeoHeight = (g) => {
    if (!g) return 1.0;
    if (!g.boundingBox) g.computeBoundingBox();
    return Math.max(0.1, g.boundingBox.max.y - g.boundingBox.min.y);
  };
  const cliffBaseH = getGeoHeight(cliffGeo);
  const boulderBaseH = getGeoHeight(boulderGeo);
  const mossRockBaseHs = mossRockGeos.map(getGeoHeight);

  const cliffTransforms = [];
  const boulderTransforms = [];
  const mossRockBuckets = mossRockGeos.map(() => []);

  for (const isl of islands) {
    if (isl.isSkullHero && skullIsland) continue;

    const cliffTarget = isl.isHarbor ? 9 : 8;
    for (let attempt = 0, placed = 0; attempt < cliffTarget * 6 && placed < cliffTarget; attempt++) {
      let ang;
      if (isl.isHarbor) {
        ang = Math.PI * 0.72 + ((placed + (rand() - 0.5) * 0.35) / Math.max(1, cliffTarget - 1)) * Math.PI * 1.56;
      } else {
        ang = (placed / cliffTarget) * Math.PI * 2 + (rand() - 0.5) * 0.55;
      }
      const dist = isl.radius * (0.42 + rand() * 0.34);
      const wx = isl.x + Math.cos(ang) * dist;
      const wz = isl.z + Math.sin(ang) * dist;
      const groundY = getIslandGroundHeight(isl, wx, wz);
      if (groundY < 0.0) continue;

      const sx = 2.4 + rand() * 2.2;
      const sy = 2.4 + rand() * 2.4;
      const sz = 2.4 + rand() * 2.0;
      const rockHeight = cliffBaseH * sy;
      // Embed rock base deeply into terrain (-30% height) — zero floating edges over surf!
      const seatedY = Math.max(groundY, -0.4) - rockHeight * 0.30;

      cliffTransforms.push({
        x: wx, y: seatedY, z: wz,
        rx: (rand() - 0.5) * 0.14,
        ry: ang + Math.PI * 0.5 + (rand() - 0.5) * 0.85,
        rz: (rand() - 0.5) * 0.14,
        sx, sy, sz,
      });
      rockColliders.push({ x: wx, z: wz, r: 9.0 + sx * 3.4, isl });
      const cBox = cliffGeo?.boundingBox;
      const cHalfX = cBox ? Math.max(4.0, (cBox.max.x - cBox.min.x) * 0.44 * sx) : 7.5 + sx * 2.5;
      const cHalfZ = cBox ? Math.max(4.0, (cBox.max.z - cBox.min.z) * 0.44 * sz) : 7.5 + sz * 2.5;
      rockShapes.push({ x: wx, z: wz, rx: cHalfX, rz: cHalfZ, ry: cliffTransforms[cliffTransforms.length - 1].ry });
      placed++;
    }

    const boulderTarget = isl.isHarbor ? 12 : 10;
    for (let attempt = 0, placed = 0; attempt < boulderTarget * 6 && placed < boulderTarget; attempt++) {
      let ang = rand() * Math.PI * 2;
      if (isl.isHarbor && Math.sin(ang) > 0.50 && Math.abs(Math.cos(ang)) < 0.54) ang += Math.PI;
      const dist = isl.radius * (0.62 + rand() * 0.30);
      const wx = isl.x + Math.cos(ang) * dist;
      const wz = isl.z + Math.sin(ang) * dist;
      const groundY = getIslandGroundHeight(isl, wx, wz);
      if (groundY < 0.0) continue;

      const s = 2.6 + rand() * 2.2;
      const rockHeight = boulderBaseH * s;
      const seatedY = Math.max(groundY, -0.4) - rockHeight * 0.30;

      boulderTransforms.push({
        x: wx, y: seatedY, z: wz,
        rx: (rand() - 0.5) * 0.22, ry: rand() * Math.PI * 2, rz: (rand() - 0.5) * 0.22, s,
      });
      if (dist > isl.radius * 0.68) {
        rockColliders.push({ x: wx, z: wz, r: 3.4 + s * 1.2, isl });
        const bBox = boulderGeo?.boundingBox;
        const bR = bBox ? Math.max(2.6, Math.max(bBox.max.x - bBox.min.x, bBox.max.z - bBox.min.z) * 0.42 * s) : 3.2 + s * 1.1;
        rockShapes.push({ x: wx, z: wz, r: bR });
      }
      placed++;
    }

    if (mossRockGeos.length) {
      const mossRockTarget = isl.isHarbor ? 28 : 20;
      for (let attempt = 0, placed = 0; attempt < mossRockTarget * 6 && placed < mossRockTarget; attempt++) {
        let ang = rand() * Math.PI * 2;
        if (isl.isHarbor && Math.sin(ang) > 0.52 && Math.abs(Math.cos(ang)) < 0.50) ang += Math.PI;
        const dist = isl.radius * (0.62 + rand() * 0.32);
        const wx = isl.x + Math.cos(ang) * dist;
        const wz = isl.z + Math.sin(ang) * dist;
        const groundY = getIslandGroundHeight(isl, wx, wz);
        if (groundY < 0.0) continue;

        const bIdx = placed % mossRockGeos.length;
        const s = 2.2 + rand() * 2.4;
        const rockHeight = mossRockBaseHs[bIdx] * s;
        const seatedY = Math.max(groundY, -0.4) - rockHeight * 0.30;

        mossRockBuckets[bIdx].push({
          x: wx, y: seatedY, z: wz,
          rx: (rand() - 0.5) * 0.20, ry: rand() * Math.PI * 2, rz: (rand() - 0.5) * 0.20, s,
        });
        placed++;
      }
    }

    const mistCount = isl.isHarbor ? 6 : 4;
    for (let i = 0; i < mistCount; i++) {
      let ang = (i / mistCount) * Math.PI * 2 + rand() * 0.5;
      if (isl.isHarbor && Math.sin(ang) > 0.5 && Math.abs(Math.cos(ang)) < 0.5) ang += Math.PI;
      const dist = isl.radius * (0.94 + rand() * 0.14);
      const sm = new THREE.SpriteMaterial({
        map: surfTex, color: 0xaec8dc, transparent: true, opacity: 0.16, depthWrite: false,
      });
      const sp = new THREE.Sprite(sm);
      const sz = 22 + rand() * 16;
      sp.position.set(isl.x + Math.cos(ang) * dist, 3.8 + rand() * 3.0, isl.z + Math.sin(ang) * dist);
      sp.scale.set(sz, sz * 0.58, 1);
      sp.renderOrder = 3;
      worldGroup.add(sp);
      surfMistSprites.push({ sp, baseY: sp.position.y, baseSize: sz, phase: rand() * 6.28 });
    }
  }

  // Far-horizon mountain cliffs & boulders strictly seated via getIslandGroundHeight!
  for (const hm of horizonMountains) {
    for (let attempt = 0, placed = 0; attempt < 24 && placed < 3; attempt++) {
      const ang = rand() * Math.PI * 2;
      const dist = hm.radius * (0.35 + rand() * 0.42);
      const wx = hm.x + Math.cos(ang) * dist;
      const wz = hm.z + Math.sin(ang) * dist;
      const groundY = getIslandGroundHeight(hm, wx, wz);
      if (groundY < 0.0) continue;

      const sx = 5.5 + rand() * 3.5;
      const sy = 6.5 + rand() * 4.5;
      const sz = 5.5 + rand() * 3.0;
      const seatedY = Math.max(groundY, -0.4) - cliffBaseH * sy * 0.30;
      cliffTransforms.push({
        x: wx, y: seatedY, z: wz,
        rx: (rand() - 0.5) * 0.14, ry: ang + Math.PI * 0.5, rz: (rand() - 0.5) * 0.14,
        sx, sy, sz,
      });
      placed++;
    }
    for (let attempt = 0, placed = 0; attempt < 24 && placed < 3; attempt++) {
      const ang = rand() * Math.PI * 2;
      const dist = hm.radius * (0.55 + rand() * 0.36);
      const wx = hm.x + Math.cos(ang) * dist;
      const wz = hm.z + Math.sin(ang) * dist;
      const groundY = getIslandGroundHeight(hm, wx, wz);
      if (groundY < 0.0) continue;

      const s = 7.5 + rand() * 5.5;
      const seatedY = Math.max(groundY, -0.4) - boulderBaseH * s * 0.30;
      boulderTransforms.push({
        x: wx, y: seatedY, z: wz,
        rx: (rand() - 0.5) * 0.20, ry: rand() * Math.PI * 2, rz: (rand() - 0.5) * 0.20, s,
      });
      placed++;
    }
  }

  if (cliffGeo && cliffTransforms.length) {
    const inst = new THREE.InstancedMesh(cliffGeo, wetCliffMat, cliffTransforms.length);
    inst.receiveShadow = true;
    cliffTransforms.forEach((t, i) => {
      dummy.position.set(t.x, t.y, t.z);
      dummy.rotation.set(t.rx, t.ry, t.rz);
      dummy.scale.set(t.sx, t.sy, t.sz);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
    });
    inst.instanceMatrix.needsUpdate = true;
    worldGroup.add(inst);
  }

  if (boulderGeo && boulderTransforms.length) {
    const inst = new THREE.InstancedMesh(boulderGeo, wetBoulderMat, boulderTransforms.length);
    inst.receiveShadow = true;
    boulderTransforms.forEach((t, i) => {
      dummy.position.set(t.x, t.y, t.z);
      dummy.rotation.set(t.rx, t.ry, t.rz);
      dummy.scale.setScalar(t.s);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
    });
    inst.instanceMatrix.needsUpdate = true;
    worldGroup.add(inst);
  }

  mossRockBuckets.forEach((bucket, idx) => {
    if (!bucket.length) return;
    const inst = new THREE.InstancedMesh(mossRockGeos[idx], wetMossRockMat, bucket.length);
    inst.receiveShadow = true;
    bucket.forEach((t, i) => {
      dummy.position.set(t.x, t.y, t.z);
      dummy.rotation.set(t.rx, t.ry, t.rz);
      dummy.scale.setScalar(t.s);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
    });
    inst.instanceMatrix.needsUpdate = true;
    worldGroup.add(inst);
  });

  // ── Full-Scale 2.4x–3.8x Valley-Clustered Jungle Trees + Dense 3D Undergrowth ──
  const islandTreeParts = createWindSwayTreeParts(islandBarkTex, islandBarkNor, islandLeafTex, uWindTime, 'island');
  const jacarandaParts = createWindSwayTreeParts(jacarandaBarkTex, jacarandaBarkNor, jacarandaLeafTex, uWindTime, 'jacaranda');
  const firParts = createWindSwayTreeParts(islandBarkTex, islandBarkNor, jacarandaLeafTex, uWindTime, 'fir');

  const treeGroups = { island: [], jacaranda: [], fir: [] };
  const fernBuckets = fernGeos.map(() => []);
  const grassBuckets = grassGeos.map(() => []);
  const branchBuckets = branchGeos.map(() => []);
  const mossPatchBuckets = mossPatchGeos.map(() => []);

  for (const isl of islands) {
    if (isl.isSkullHero && skullIsland) continue;

    const clusters = [];
    for (let c = 0; c < 3; c++) {
      const ca = rand() * Math.PI * 2;
      const cd = isl.radius * (0.16 + rand() * 0.28);
      clusters.push([Math.cos(ca) * cd, Math.sin(ca) * cd]);
    }

    // 1. Full-scale jungle trees (2.4x–3.8x!) — strict dry-land & slope guards
    const targetTrees = isl.isHarbor ? 24 : 13;
    let placedTrees = 0;
    for (let attempt = 0; attempt < 320 && placedTrees < targetTrees; attempt++) {
      const cl = clusters[attempt % clusters.length];
      const lx = cl[0] + (rand() - 0.5) * isl.radius * 0.48;
      const lz = cl[1] + (rand() - 0.5) * isl.radius * 0.48;
      if (isl.isHarbor && lz > isl.radius * 0.10 && Math.abs(lx) < isl.radius * 0.48) continue;

      const wx = isl.x + lx;
      const wz = isl.z + lz;
      const groundY = getIslandGroundHeight(isl, wx, wz);
      if (groundY < 1.1 || groundY > isl.height * 0.90) continue;
      if (getIslandSlopeNormalY(isl, wx, wz) < 0.65) continue;

      const s = 2.4 + rand() * 1.4;
      const entry = { x: wx, y: groundY - 0.18, z: wz, ry: rand() * Math.PI * 2, s };
      const pick = placedTrees % 3;
      const parts = pick === 0 ? jacarandaParts : pick === 1 ? islandTreeParts : firParts;
      if (pick === 0) treeGroups.jacaranda.push(entry);
      else if (pick === 1) treeGroups.island.push(entry);
      else treeGroups.fir.push(entry);

      treeColliders.push({
        x: entry.x,
        y: entry.y + parts.canopyHeight * s * 0.72,
        z: entry.z,
        r: 2.3 * s,
      });
      placedTrees++;
    }

    // 2. Tropical fern clusters (fern_02), wild grass tufts, moss patches — strict dry-land & slope guards
    if (fernGeos.length) {
      const fernTarget = isl.isHarbor ? 44 : 20;
      for (let a = 0, p = 0; a < fernTarget * 8 && p < fernTarget; a++) {
        const lx = (rand() - 0.5) * isl.radius * 1.55;
        const lz = (rand() - 0.5) * isl.radius * 1.55;
        if (isl.isHarbor && lz > isl.radius * 0.08 && Math.abs(lx) < isl.radius * 0.50) continue;
        const wx = isl.x + lx, wz = isl.z + lz;
        const groundY = getIslandGroundHeight(isl, wx, wz);
        if (groundY < 1.1 || getIslandSlopeNormalY(isl, wx, wz) < 0.65) continue;
        fernBuckets[p % fernBuckets.length].push({
          x: wx, y: groundY - 0.18, z: wz,
          ry: rand() * Math.PI * 2, s: 2.6 + rand() * 2.4,
        });
        p++;
      }
    }

    if (grassGeos.length) {
      const grassTarget = isl.isHarbor ? 60 : 28;
      for (let a = 0, p = 0; a < grassTarget * 8 && p < grassTarget; a++) {
        const lx = (rand() - 0.5) * isl.radius * 1.55;
        const lz = (rand() - 0.5) * isl.radius * 1.55;
        if (isl.isHarbor && lz > isl.radius * 0.08 && Math.abs(lx) < isl.radius * 0.50) continue;
        const wx = isl.x + lx, wz = isl.z + lz;
        const groundY = getIslandGroundHeight(isl, wx, wz);
        if (groundY < 1.1 || getIslandSlopeNormalY(isl, wx, wz) < 0.65) continue;
        grassBuckets[p % grassBuckets.length].push({
          x: wx, y: groundY - 0.18, z: wz,
          ry: rand() * Math.PI * 2, s: 3.0 + rand() * 2.6,
        });
        p++;
      }
    }

    if (mossPatchGeos.length) {
      const mossTarget = isl.isHarbor ? 40 : 22;
      for (let a = 0, p = 0; a < mossTarget * 8 && p < mossTarget; a++) {
        const lx = (rand() - 0.5) * isl.radius * 1.65;
        const lz = (rand() - 0.5) * isl.radius * 1.65;
        const wx = isl.x + lx, wz = isl.z + lz;
        const groundY = getIslandGroundHeight(isl, wx, wz);
        if (groundY < 1.1 || groundY > 18 || getIslandSlopeNormalY(isl, wx, wz) < 0.65) continue;
        mossPatchBuckets[p % mossPatchBuckets.length].push({
          x: wx, y: groundY - 0.18, z: wz,
          ry: rand() * Math.PI * 2, s: 4.5 + rand() * 4.5,
        });
        p++;
      }
    }

    // 3. Fallen storm branches / logs (dry_branches_medium_01)
    if (branchGeos.length) {
      const logTarget = isl.isHarbor ? 6 : 3;
      for (let a = 0, p = 0; a < logTarget * 8 && p < logTarget; a++) {
        const lx = (rand() - 0.5) * isl.radius * 1.3;
        const lz = (rand() - 0.5) * isl.radius * 1.3;
        const wx = isl.x + lx, wz = isl.z + lz;
        const groundY = getIslandGroundHeight(isl, wx, wz);
        if (groundY < 1.1 || getIslandSlopeNormalY(isl, wx, wz) < 0.65) continue;
        branchBuckets[p % branchBuckets.length].push({
          x: wx, y: groundY - 0.18, z: wz,
          rx: (rand() - 0.5) * 0.20, ry: rand() * Math.PI * 2, rz: (rand() - 0.5) * 0.20,
          s: 3.2 + rand() * 2.2,
        });
        p++;
      }
    }
  }

  // Far-horizon mountain foliage strictly grounded via getIslandGroundHeight & slope guard!
  for (const hm of horizonMountains) {
    for (let attempt = 0, placed = 0; attempt < 60 && placed < 6; attempt++) {
      const ang = rand() * Math.PI * 2;
      const d = hm.radius * (0.14 + rand() * 0.44);
      const wx = hm.x + Math.cos(ang) * d;
      const wz = hm.z + Math.sin(ang) * d;
      const groundY = getIslandGroundHeight(hm, wx, wz);
      if (groundY < 1.1 || getIslandSlopeNormalY(hm, wx, wz) < 0.65) continue;
      const entry = { x: wx, y: groundY - 0.18, z: wz, ry: rand() * Math.PI * 2, s: 5.5 + rand() * 3.0 };
      const pick = placed % 3;
      if (pick === 0) treeGroups.jacaranda.push(entry);
      else if (pick === 1) treeGroups.island.push(entry);
      else treeGroups.fir.push(entry);
      placed++;
    }
    for (let attempt = 0, placed = 0; attempt < 40 && placed < 4; attempt++) {
      const ang = rand() * Math.PI * 2;
      const d = hm.radius * (0.18 + rand() * 0.44);
      const wx = hm.x + Math.cos(ang) * d;
      const wz = hm.z + Math.sin(ang) * d;
      const groundY = getIslandGroundHeight(hm, wx, wz);
      if (groundY < 1.1 || getIslandSlopeNormalY(hm, wx, wz) < 0.65) continue;
      if (fernBuckets.length) fernBuckets[placed % fernBuckets.length].push({ x: wx, y: groundY - 0.18, z: wz, ry: rand() * Math.PI * 2, s: 7.0 + rand() * 4.0 });
      if (grassBuckets.length) grassBuckets[placed % grassBuckets.length].push({ x: wx, y: groundY - 0.18, z: wz, ry: rand() * Math.PI * 2, s: 7.5 + rand() * 4.5 });
      placed++;
    }
  }

  const addInstancedGroup = (geos, buckets, mat) => {
    buckets.forEach((list, idx) => {
      if (!list.length || !geos[idx]) return;
      const inst = new THREE.InstancedMesh(geos[idx], mat, list.length);
      inst.castShadow = false;
      inst.receiveShadow = false;
      list.forEach((tr, i) => {
        dummy.position.set(tr.x, tr.y, tr.z);
        dummy.rotation.set(tr.rx || 0, tr.ry, tr.rz || 0);
        dummy.scale.setScalar(tr.s);
        dummy.updateMatrix();
        inst.setMatrixAt(i, dummy.matrix);
      });
      inst.instanceMatrix.needsUpdate = true;
      worldGroup.add(inst);
    });
  };

  for (const [parts, list] of [
    [islandTreeParts, treeGroups.island],
    [jacarandaParts, treeGroups.jacaranda],
    [firParts, treeGroups.fir],
  ]) {
    if (!list.length) continue;
    const tInst = new THREE.InstancedMesh(parts.trunkGeo, parts.trunkMat, list.length);
    const lInst = new THREE.InstancedMesh(parts.leafGeo, parts.leafMat, list.length);
    tInst.castShadow = false;
    lInst.castShadow = false;
    list.forEach((tr, i) => {
      dummy.position.set(tr.x, tr.y, tr.z);
      dummy.rotation.set(0, tr.ry, 0);
      dummy.scale.setScalar(tr.s);
      dummy.updateMatrix();
      tInst.setMatrixAt(i, dummy.matrix);
      lInst.setMatrixAt(i, dummy.matrix);
    });
    tInst.instanceMatrix.needsUpdate = true;
    lInst.instanceMatrix.needsUpdate = true;
    worldGroup.add(tInst, lInst);
  }

  addInstancedGroup(fernGeos, fernBuckets, fernMat);
  addInstancedGroup(grassGeos, grassBuckets, grassClumpMat);
  addInstancedGroup(mossPatchGeos, mossPatchBuckets, mossMat);
  addInstancedGroup(branchGeos, branchBuckets, branchMat);

  // ── Main Harbor Wooden Pier (modular_wooden_pier_2k.gltf) + Seabed Pilings & Grounded Props ──
  const harborGroup = new THREE.Group();
  harborGroup.name = 'SafeZoneHarborPier';
  harborGroup.position.set(HARBOR_DOCK_POS.x, 0, HARBOR_DOCK_POS.z - 36);
  worldGroup.add(harborGroup);

  const pierScale = 2.35;
  // Raise dock cleanly ABOVE MAX_WAVE_AMP (4.16m) so deck, cannons & crates never sink under swells!
  const pierYOffset = -0.55;
  // Exact top deck height from modular_wooden_pier_2k.gltf planks (max.y = 2.67)
  const pierDeckY = 2.67 * pierScale + pierYOffset; // ≈ 5.72m
  const keepPierSections = new Set([
    'modular_wooden_pier_poles',
    'modular_wooden_pier_section_01',
    'modular_wooden_pier_section_02',
    'modular_wooden_pier_section_03',
    'modular_wooden_pier_section_04',
    'modular_wooden_pier_section_05',
  ]);
  const makePierClone = () => {
    if (!pierGltf?.scene) return null;
    const c = pierGltf.scene.clone(true);
    c.traverse((o) => {
      if (o.name && o.name.startsWith('modular_wooden_pier_') && !keepPierSections.has(o.name)) {
        o.visible = false;
      }
      if (o.isMesh) {
        o.material = preserveWetWoodMaterial(o.material, 0x8f8478, 0.08);
        o.castShadow = true;
        o.receiveShadow = true;
      }
    });
    c.scale.setScalar(pierScale);
    return c;
  };
  const mainPier = makePierClone();
  if (mainPier) {
    mainPier.rotation.y = Math.PI;
    mainPier.position.set(0, pierYOffset, 2.0);
    harborGroup.add(mainPier);
  }

  const pierEnd = makePierClone();
  if (pierEnd) {
    pierEnd.rotation.y = Math.PI;
    pierEnd.position.set(0, pierYOffset, -22.0);
    harborGroup.add(pierEnd);
  }

  // Solid wet-timber seabed support pilings extending from y = -5.5 seabed up into raised pier deck
  const pilingHeight = pierDeckY + 0.05 - (-5.5);
  const pilingGeo = new THREE.CylinderGeometry(0.32, 0.36, pilingHeight, 8);
  const pilingMat = new THREE.MeshStandardMaterial({ color: 0x3b3128, roughness: 0.32, metalness: 0.06, envMapIntensity: 1.35 });
  const pilingZStops = [-20, -14, -8, -2, 4, 10, 16, 22, 28];
  const pilingInst = new THREE.InstancedMesh(pilingGeo, pilingMat, pilingZStops.length * 2);
  pilingInst.receiveShadow = true;
  let pi = 0;
  for (const pz of pilingZStops) {
    for (const px of [-2.45, 2.45]) {
      dummy.position.set(px, -5.5 + pilingHeight * 0.5, pz);
      dummy.rotation.set(0, 0, 0);
      dummy.scale.set(1, 1, 1);
      dummy.updateMatrix();
      pilingInst.setMatrixAt(pi++, dummy.matrix);
    }
  }
  pilingInst.instanceMatrix.needsUpdate = true;
  harborGroup.add(pilingInst);

  // Helper seating ANY prop's exact Box3 bottom directly flush onto targetY (pierDeckY)
  const seatOnDeck = (obj, x, z, targetY = pierDeckY, rotY = 0) => {
    obj.position.set(x, 0, z);
    obj.rotation.y = rotY;
    obj.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(obj);
    obj.position.y += targetY - box.min.y;
    harborGroup.add(obj);
  };

  // Grounded harbor lanterns using ./models/lantern/lantern.glb (strictly on pier deck, |x| <= 2.15)
  const harborLampWorldPositions = [];
  const harborLanternRefs = [];
  const pierDeckLanternCoords = [
    [-2.05, 25.0],
    [2.05, 25.0],
    [-2.05, 11.5],
    [2.05, 11.5],
  ];
  for (const [lx, lz] of pierDeckLanternCoords) {
    const inst = lanternGltf?.scene
      ? createLanternInstance(lanternGltf, {
          height: 1.95,
          hangFromTop: false,
          colorHex: 0xffa642,
          hdrColor: [3.1, 1.56, 0.40],
          emissiveIntensity: 1.05,
          envMapIntensity: 1.35,
        })
      : null;
    if (inst) {
      seatOnDeck(inst.group, lx, lz, pierDeckY - 0.02, 0);
      harborLanternRefs.push({ emissiveMats: inst.emissiveMats, hdr: [3.1, 1.56, 0.40] });
    }
    harborLampWorldPositions.push(
      new THREE.Vector3(harborGroup.position.x + lx, pierDeckY + (inst ? inst.centerY : 1.0), harborGroup.position.z + lz)
    );
  }

  // Harbor Beacon Lantern mounted directly on top of section_05 wooden arch crossbeam (no sphere orb!)
  const archZ = 2.0 + 5.76 * pierScale;
  const archTopY = 6.30 * pierScale + pierYOffset;
  const archBeacon = lanternGltf?.scene
    ? createLanternInstance(lanternGltf, {
        height: 2.95,
        hangFromTop: false,
        colorHex: 0xffaa44,
        hdrColor: [3.5, 1.72, 0.46],
        emissiveIntensity: 1.15,
        envMapIntensity: 1.35,
      })
    : null;
  if (archBeacon) {
    seatOnDeck(archBeacon.group, 0, archZ, archTopY - 0.14, 0);
    harborLanternRefs.push({ emissiveMats: archBeacon.emissiveMats, hdr: [3.5, 1.72, 0.46] });
  }
  harborLampWorldPositions.unshift(
    new THREE.Vector3(harborGroup.position.x, archTopY + (archBeacon ? archBeacon.centerY : 1.05), harborGroup.position.z + archZ)
  );

  const harborLights = [
    new THREE.Vector3(0, archTopY + 0.8, archZ),
    new THREE.Vector3(0, pierDeckY + 1.8, 22.0),
  ].map((p, idx) => {
    const pl = new THREE.PointLight(0xff9b38, idx === 0 ? 34 : 24, 58, 1.8);
    pl.position.copy(p);
    harborGroup.add(pl);
    return pl;
  });

  // Coastal defense cannons firmly seated inside pier deck bounds (|x| <= 1.85)
  if (cannonGltf?.scene) {
    for (const [cx, cz, ry] of [
      [-1.7, 21.0, -Math.PI * 0.14],
      [1.7, 21.0, Math.PI * 0.14],
    ]) {
      const cClone = cannonGltf.scene.clone(true);
      cClone.traverse((o) => {
        if (o.isMesh) o.material = preserveWetWoodMaterial(o.material, 0x90969c, 0.65);
      });
      cClone.scale.setScalar(1.65);
      seatOnDeck(cClone, cx, cz, pierDeckY - 0.02, ry);
    }
  }

  const cratePrototype = crateGltf?.scene || null;
  if (cratePrototype) {
    cratePrototype.traverse((o) => {
      if (o.isMesh) o.material = preserveWetWoodMaterial(o.material, 0xa89580, 0.08);
    });
  }
  const barrelPrototype = barrelGltf?.scene || null;
  if (barrelPrototype) {
    barrelPrototype.traverse((o) => {
      if (o.isMesh) o.material = preserveWetWoodMaterial(o.material, 0x9e7d64, 0.12);
    });
  }
  const bucketPrototype = bucketGltf?.scene || null;
  if (bucketPrototype) {
    bucketPrototype.traverse((o) => {
      if (o.isMesh) o.material = preserveWetWoodMaterial(o.material, 0x9b8269, 0.18);
    });
  }

  // Crates, barrels & wooden buckets seated strictly on top of pier deck planks (|x| <= 2.0)
  if (cratePrototype) {
    for (const [px, pz, ry] of [[-1.65, 7.2, 0.3], [-1.55, 9.0, -0.2], [1.75, 5.5, 0.8]]) {
      const cr = cratePrototype.clone(true);
      cr.scale.setScalar(2.3);
      seatOnDeck(cr, px, pz, pierDeckY - 0.02, ry);
    }
  }
  if (barrelPrototype) {
    for (const [px, pz] of [[1.65, 13.0], [1.85, 14.6], [-1.85, 13.4]]) {
      const br = barrelPrototype.clone(true);
      br.scale.setScalar(1.75);
      seatOnDeck(br, px, pz, pierDeckY - 0.02, 0);
    }
  }
  if (bucketPrototype) {
    for (const [px, pz, ry] of [[1.25, 15.2, 0.4], [-1.65, 15.0, -0.7], [1.8, 7.1, 1.2]]) {
      const bk = bucketPrototype.clone(true);
      bk.scale.setScalar(2.1);
      seatOnDeck(bk, px, pz, pierDeckY - 0.02, ry);
    }
  }

  const pierDockRect = (() => {
    let minX = Infinity, maxX = -Infinity, minZ = Infinity, maxZ = -Infinity;
    harborGroup.updateMatrixWorld(true);
    for (const pObj of [mainPier, pierEnd]) {
      if (!pObj) continue;
      const b = new THREE.Box3().setFromObject(pObj);
      if (b.min.x < minX) minX = b.min.x;
      if (b.max.x > maxX) maxX = b.max.x;
      if (b.min.z < minZ) minZ = b.min.z;
      if (b.max.z > maxZ) maxZ = b.max.z;
    }
    if (!Number.isFinite(minX)) {
      return { x: harborGroup.position.x, z: harborGroup.position.z + 2.0, halfW: 3.6, halfL: 28.0 };
    }
    return {
      x: (minX + maxX) * 0.5,
      z: (minZ + maxZ) * 0.5,
      halfW: Math.max(3.2, (maxX - minX) * 0.5),
      halfL: Math.max(20.0, (maxZ - minZ) * 0.5),
    };
  })();

  // Built ONCE at loading from real island heightfields, Skull Island crescent footprint, cliffs & pier rect
  const landGrid = buildLandCollisionGrid({
    islands,
    horizonMountains,
    getGroundHeight: getWorldGroundHeight,
    rockShapes,
    dockRect: pierDockRect,
  });

  // ── Harbor Safe-Zone 3D Soul-Tempering Sanctuary (NO ground RingGeometry, NO extra lights!) ──
  // 8 weathered lantern.glb anchorage beacons + low drifting warm-amber spirit mist + rising ember motes.
  const buoys = [];
  const mooringLanternRefs = [];
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    const bx = HARBOR_DOCK_POS.x + Math.cos(a) * HARBOR_SAFE_RADIUS;
    const bz = HARBOR_DOCK_POS.z + Math.sin(a) * HARBOR_SAFE_RADIUS;
    const mInst = lanternGltf?.scene
      ? createLanternInstance(lanternGltf, {
          height: 2.15,
          hangFromTop: false,
          colorHex: 0xe6a13c,
          hdrColor: [2.15, 1.12, 0.28],
          emissiveIntensity: 0.88,
          envMapIntensity: 1.25,
        })
      : null;
    if (mInst) {
      mInst.group.position.set(bx, 0.14, bz);
      worldGroup.add(mInst.group);
      buoys.push({ mesh: mInst.group, x: bx, z: bz, phase: i * 0.8 });
      mooringLanternRefs.push({ emissiveMats: mInst.emissiveMats, hdr: [2.15, 1.12, 0.28] });
    }
  }

  const soulMistTex = createSoulMistTexture();
  const emberMoteTex = createEmberMoteTexture();
  const crossedMoteGeo = createCrossedMoteGeometry();
  const moteDummy = new THREE.Object3D();

  // Layer A: Low-lying drifting golden-amber soul-tempering mist around anchorage & pier approach
  const soulMistSprites = [];
  const soulMistCount = 14;
  for (let i = 0; i < soulMistCount; i++) {
    const isOuter = i < 8;
    const ang = isOuter ? (i / 8) * Math.PI * 2 + 0.18 : ((i - 8) / 6) * Math.PI * 2;
    const rad = isOuter ? HARBOR_SAFE_RADIUS * (0.72 + (i % 2) * 0.16) : 9 + (i % 3) * 8;
    const baseX = HARBOR_DOCK_POS.x + Math.cos(ang) * rad;
    const baseZ = HARBOR_DOCK_POS.z + Math.sin(ang) * rad + (isOuter ? 0 : -14);
    const sm = new THREE.SpriteMaterial({
      map: soulMistTex,
      color: i % 2 === 0 ? 0xe6a444 : 0xcf822b,
      transparent: true,
      opacity: isOuter ? 0.085 : 0.105,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const sp = new THREE.Sprite(sm);
    const baseSize = isOuter ? 28 + (i % 3) * 6 : 20 + (i % 2) * 5;
    sp.scale.set(baseSize, baseSize * 0.36, 1);
    sp.position.set(baseX, 2.0, baseZ);
    sp.renderOrder = 3;
    worldGroup.add(sp);
    soulMistSprites.push({
      sp,
      ang,
      rad,
      zBias: isOuter ? 0 : -14,
      baseSize,
      baseOp: isOuter ? 0.072 : 0.095,
      speed: isOuter ? 0.045 : -0.06,
      phase: i * 1.13,
      yOff: isOuter ? 1.55 : 2.35,
    });
  }

  // Layer B: Soft warm-gold lantern ground/pier bounce sprites (strictly non-occluding, no flat discs)
  for (const [bx, by, bz, sz, op] of [
    [0, pierDeckY + 0.85, 22.0, 26, 0.11],
    [0, archTopY + 1.0, archZ, 18, 0.13],
  ]) {
    const bm = new THREE.SpriteMaterial({
      map: soulMistTex,
      color: 0xffb856,
      transparent: true,
      opacity: op,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const bSp = new THREE.Sprite(bm);
    bSp.position.set(bx, by, bz);
    bSp.scale.set(sz, sz * 0.56, 1);
    bSp.renderOrder = 4;
    harborGroup.add(bSp);
  }

  // Layer C: Rising Wukong/Phantom-Blade style soul-tempering amber embers (1 draw call, 56 motes)
  const SOUL_MOTE_COUNT = 56;
  const soulMoteMat = new THREE.MeshBasicNodeMaterial({
    color: 0xffc85e,
    map: emberMoteTex,
    transparent: true,
    opacity: 0.78,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
  const soulMotesInst = new THREE.InstancedMesh(crossedMoteGeo, soulMoteMat, SOUL_MOTE_COUNT);
  soulMotesInst.frustumCulled = false;
  soulMotesInst.renderOrder = 5;
  soulMotesInst.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  worldGroup.add(soulMotesInst);

  const soulMoteSeeds = [];
  for (let i = 0; i < SOUL_MOTE_COUNT; i++) {
    const onRim = i < 36;
    const ang = onRim ? (i / 36) * Math.PI * 2 + rand() * 0.25 : rand() * Math.PI * 2;
    const rad = onRim ? HARBOR_SAFE_RADIUS * (0.82 + rand() * 0.22) : 6 + rand() * 26;
    soulMoteSeeds.push({
      ang,
      rad,
      zBias: onRim ? 0 : -16,
      speed: 0.10 + rand() * 0.12,
      phase: rand(),
      size: 0.55 + rand() * 0.65,
      heightSpan: onRim ? 9.5 + rand() * 5.0 : 12.0 + rand() * 6.0,
      drift: 0.04 + rand() * 0.06,
    });
  }

  // ── Floating Supply Crates (YELLOW/GOLD rim) & Powder Kegs (RED/CRIMSON rim) ──
  // Pure Poly Haven wood faces (baseEmissive = 0 — ZERO glowing boxes/shells/rings!)
  // paired with tight Fresnel edge rims & lightweight distance-readable rising beacon motes.
  const makeSemanticPickupMaterial = (origMat, tintHex, rimColorHex, rimEmissive, clampVec) => {
    const mat = new THREE.MeshStandardNodeMaterial({
      color: tintHex,
      map: origMat?.map || null,
      normalMap: origMat?.normalMap || null,
      roughness: 0.44,
      metalness: 0.10,
      envMapIntensity: 1.25,
    });
    if (mat.map && mat.map.colorSpace !== THREE.SRGBColorSpace) {
      mat.map.colorSpace = THREE.SRGBColorSpace;
      mat.map.needsUpdate = true;
    }
    const viewDir = normalize(cameraPosition.sub(positionWorld));
    const ndv = clamp(dot(normalWorldGeometry, viewDir), float(0.0), float(1.0));
    // Crisp grazing silhouette rim ONLY — wood grain/staves stay completely unwashed
    const rim = pow(max(float(1.0).sub(ndv), float(0.0001)), float(3.0));
    mat.emissiveNode = min(
      color(rimColorHex).mul(rim.mul(rimEmissive)),
      vec3(clampVec[0], clampVec[1], clampVec[2])
    );
    return mat;
  };

  // Crates ONLY: warm yellow/gold rim; Barrels ONLY: crisp crimson/red rim (below bloom blowout 1.05)
  const floatingCrateMat = makeSemanticPickupMaterial(findOrigMat(crateGltf), 0xc2ab84, 0xf5c83b, 0.94, [0.98, 0.80, 0.24]);
  const floatingBarrelMat = makeSemanticPickupMaterial(findOrigMat(barrelGltf), 0x9e7d64, 0xe62918, 0.96, [0.96, 0.22, 0.12]);

  // Pre-allocated single-draw-call rising beacon motes for long-range naval spotting (zero runtime allocs)
  const MAX_CRATE_MOTES = 80; // 2 motes × up to 40 crates (including enemy drops)
  const crateMoteMat = new THREE.MeshBasicNodeMaterial({
    color: 0xffd24a,
    map: emberMoteTex,
    transparent: true,
    opacity: 0.82,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
  const crateMotesInst = new THREE.InstancedMesh(crossedMoteGeo, crateMoteMat, MAX_CRATE_MOTES);
  crateMotesInst.frustumCulled = false;
  crateMotesInst.renderOrder = 5;
  crateMotesInst.count = 0;
  crateMotesInst.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  worldGroup.add(crateMotesInst);

  const MAX_BARREL_MOTES = 60; // 2 motes × up to 30 barrels
  const barrelMoteMat = new THREE.MeshBasicNodeMaterial({
    color: 0xf23822,
    map: emberMoteTex,
    transparent: true,
    opacity: 0.84,
    depthWrite: false,
    blending: THREE.AdditiveBlending,
    side: THREE.DoubleSide,
  });
  const barrelMotesInst = new THREE.InstancedMesh(crossedMoteGeo, barrelMoteMat, MAX_BARREL_MOTES);
  barrelMotesInst.frustumCulled = false;
  barrelMotesInst.renderOrder = 5;
  barrelMotesInst.count = 0;
  barrelMotesInst.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
  worldGroup.add(barrelMotesInst);

  const supplyCrates = [];
  const powderBarrels = [];

  function spawnSupplyCrateAt(x, z, fromDrop = false) {
    if (!cratePrototype) return;
    const mesh = cratePrototype.clone(true);
    mesh.traverse((o) => {
      if (o.isMesh) {
        o.material = floatingCrateMat;
        o.userData.sharedAssetGeo = true;
      }
    });
    mesh.scale.setScalar(fromDrop ? 4.2 : 3.7);
    mesh.position.set(x, 0.4, z);
    worldGroup.add(mesh);
    supplyCrates.push({ mesh, x, z, phase: Math.random() * 6.28, collected: false });
  }

  function spawnPowderBarrelAt(x, z, isTutorial = false) {
    if (!barrelPrototype) return;
    const mesh = barrelPrototype.clone(true);
    mesh.traverse((o) => {
      if (o.isMesh) {
        o.material = floatingBarrelMat;
        o.userData.sharedAssetGeo = true;
      }
    });
    mesh.scale.setScalar(isTutorial ? 4.6 : 4.1);
    mesh.position.set(x, 0.3, z);
    worldGroup.add(mesh);
    powderBarrels.push({ mesh, x, z, phase: Math.random() * 6.28, isTutorial, alive: true, respawnTimer: 0 });
  }

  // Strictly keep ALL floating sea crates & explosive barrels outside every island radius + 25!
  const isClearOfIslands = (x, z, pad = 25) => {
    for (const isl of islands) {
      if (Math.hypot(x - isl.x, z - isl.z) < isl.radius + pad) return false;
    }
    for (const hm of horizonMountains) {
      if (Math.hypot(x - hm.x, z - hm.z) < hm.radius + pad) return false;
    }
    for (const rc of rockColliders) {
      if (Math.hypot(x - rc.x, z - rc.z) < rc.r + 14) return false;
    }
    if (Math.hypot(x - HARBOR_DOCK_POS.x, z - HARBOR_DOCK_POS.z) < HARBOR_SAFE_RADIUS + 8) return false;
    return true;
  };

  for (let i = 0; i < 25; i++) {
    let x = 0, z = 0;
    for (let tries = 0; tries < 60; tries++) {
      const ang = rand() * Math.PI * 2;
      const d = 80 + rand() * 540;
      x = Math.cos(ang) * d;
      z = Math.sin(ang) * d - 80;
      if (isClearOfIslands(x, z, 25)) break;
    }
    spawnSupplyCrateAt(x, z);
  }

  for (const [tx, tz] of [[-22, -48], [22, -74], [-20, -96]]) {
    spawnPowderBarrelAt(tx, tz, true);
  }

  for (let i = 0; i < 22; i++) {
    let x = 0, z = 0;
    for (let tries = 0; tries < 60; tries++) {
      const ang = rand() * Math.PI * 2;
      const d = 85 + rand() * 560;
      x = Math.cos(ang) * d;
      z = Math.sin(ang) * d - 80;
      if (isClearOfIslands(x, z, 25)) break;
    }
    spawnPowderBarrelAt(x, z, false);
  }

  function playPickupChime() {
    const ctx = hooks.audioCtx;
    const comp = hooks.masterCompressor;
    if (!ctx || !comp || ctx.state !== 'running') return;
    const now = ctx.currentTime;
    for (const [freq, off] of [[523.25, 0], [659.25, 0.08], [783.99, 0.16]]) {
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = 'triangle';
      osc.frequency.setValueAtTime(freq, now + off);
      g.gain.setValueAtTime(0.0001, now + off);
      g.gain.linearRampToValueAtTime(0.16, now + off + 0.02);
      g.gain.exponentialRampToValueAtTime(0.0001, now + off + 0.42);
      osc.connect(g);
      g.connect(comp);
      osc.start(now + off);
      osc.stop(now + off + 0.45);
    }
  }

  function resolveIslandCollision(pos, shipRadius, velocity = null) {
    let anyHit = false;
    let maxImpactSpeed = 0;
    let impactPos = null;
    const normal = new THREE.Vector3();

    for (let iter = 0; iter < 2; iter++) {
      for (const rc of rockColliders) {
        const dx = pos.x - rc.x;
        const dz = pos.z - rc.z;
        const dist = Math.hypot(dx, dz);
        const minDist = rc.r + shipRadius;
        if (dist < minDist && dist > 0.001) {
          const nx = dx / dist;
          const nz = dz / dist;
          pos.x = rc.x + nx * minDist;
          pos.z = rc.z + nz * minDist;
          anyHit = true;
          normal.set(nx, 0, nz);
          if (velocity) {
            const vn = velocity.x * nx + velocity.z * nz;
            if (vn < 0) {
              if (-vn > maxImpactSpeed) {
                maxImpactSpeed = -vn;
                impactPos = new THREE.Vector3(rc.x + nx * rc.r, Math.max(1.8, pos.y + 2.2), rc.z + nz * rc.r);
              }
              velocity.x -= nx * vn * 1.18;
              velocity.z -= nz * vn * 1.18;
            }
          }
        }
      }
    }

    const r = Math.hypot(pos.x, pos.z);
    if (r > 960) {
      const s = 960 / r;
      pos.x *= s;
      pos.z *= s;
      anyHit = true;
    }

    return anyHit ? { hit: true, impactPos, normal, impactSpeed: maxImpactSpeed } : null;
  }

  function checkEnvironmentHit(projectile) {
    const px = projectile.pos.x;
    const py = projectile.pos.y;
    const pz = projectile.pos.z;

    for (const tc of treeColliders) {
      const dx = px - tc.x;
      const dy = py - tc.y;
      const dz = pz - tc.z;
      if (dx * dx + dy * dy + dz * dz < tc.r * tc.r) {
        return { type: 'tree', pos: projectile.pos.clone() };
      }
    }

    for (const isl of islands) {
      if (isl.isSkullHero && skullIsland) {
        const skullY = skullIsland.spatial.sampleProjectileHeight(px, pz);
        if (skullY > 0.2 && py <= skullY + 0.6) {
          return { type: 'rock', pos: new THREE.Vector3(px, Math.max(py, Math.min(py + 2, skullY)), pz) };
        }
        continue;
      }
      const lx = px - isl.x;
      const lz = pz - isl.z;
      if (lx * lx + lz * lz > (isl.radius * 1.28) ** 2) continue;
      const terrY = sampleIslandHeightLocal(isl, lx, lz);
      if (terrY > 0.2 && py <= terrY + 0.6) {
        return { type: 'rock', pos: new THREE.Vector3(px, Math.max(py, terrY), pz) };
      }
    }

    if (py < 22) {
      for (const rc of rockColliders) {
        const dx = px - rc.x;
        const dz = pz - rc.z;
        if (dx * dx + dz * dz < rc.r * rc.r) {
          return { type: 'rock', pos: projectile.pos.clone() };
        }
      }
    }
    return null;
  }

  function detonateBarrel(b, elapsedTime, onEnemySplash = null) {
    if (!b.alive) return;
    b.alive = false;
    b.mesh.visible = false;
    b.respawnTimer = b.isTutorial ? 9999 : 40.0;

    const waveY = getWaveHeightAt(b.x, b.z, elapsedTime);
    const blastPos = new THREE.Vector3(b.x, waveY + 0.5, b.z);
    spawnOceanSplash(scene, blastPos, 1.85, 0xff8833);
    if (hooks.onBarrelExplosion) hooks.onBarrelExplosion(blastPos);

    if (b.isTutorial || gameState.state.mode === 'tutorial') {
      gameState.recordTutorialBarrelHit();
    }
    gameState.showToast('Powder Keg Detonated!', 'gold', 2.2);

    if (onEnemySplash) {
      onEnemySplash(blastPos, 38.0, 260);
    }
  }

  function checkBarrelHit(projectile, elapsedTime, onEnemySplash = null) {
    for (const b of powderBarrels) {
      if (!b.alive) continue;
      const dx = projectile.pos.x - b.x;
      const dz = projectile.pos.z - b.z;
      const dy = projectile.pos.y - b.mesh.position.y;
      if (dx * dx + dz * dz < 4.6 * 4.6 && Math.abs(dy) < 5.2) {
        detonateBarrel(b, elapsedTime, onEnemySplash);
        return true;
      }
    }
    return false;
  }

  let latestLightning = 0;

  return {
    worldGroup,
    islands,
    skullIsland,
    landGrid,
    queryLandSDF: landGrid.queryLandSDF,
    harborDockPos: HARBOR_DOCK_POS,
    harborSafeRadius: HARBOR_SAFE_RADIUS,
    resolveIslandCollision,
    checkEnvironmentHit,
    spawnSupplyCrateAt,
    checkBarrelHit,
    setLightning: (strength = 0) => { latestLightning = strength; },
    getHarborLampPositions: () => harborLampWorldPositions,
    getMapMarkers: () => ({
      islands,
      crates: supplyCrates,
      barrels: powderBarrels,
      harbor: HARBOR_DOCK_POS,
    }),
    /** Read-only references for the 3D pirate scroll map miniatures (excludes crates & barrels). */
    getMapSceneRefs: () => ({
      islands,
      proceduralIslandMeshes,
      horizonMountains,
      skullIsland,
      terrainLayers,
      harborDockPos: HARBOR_DOCK_POS,
      harborSafeRadius: HARBOR_SAFE_RADIUS,
      pierObjects: [mainPier, pierEnd].filter(Boolean),
    }),
    getSkullIslandOceanHooks: () => (skullIsland ? skullIsland.getOceanHooks() : null),
    getOceanObstacles: () => ({
      islands: islands.map((i) => ({
        x: i.x,
        z: i.z,
        radius: i.isSkullHero && skullIsland ? -100 : i.radius * 0.92,
      })),
      dockRect: {
        x: pierDockRect.x,
        z: pierDockRect.z,
        halfW: pierDockRect.halfW,
        halfL: pierDockRect.halfL,
      },
    }),
    getDistanceToHarbor(pos) {
      return Math.hypot(pos.x - HARBOR_DOCK_POS.x, pos.z - HARBOR_DOCK_POS.z);
    },
    update(dt, elapsedTime, shipPos, shipBeam = 8) {
      uWindTime.value = elapsedTime;
      if (skullIsland) skullIsland.update(elapsedTime, latestLightning);

      harborLights[0].intensity = 38 * (0.9 + Math.sin(elapsedTime * 5.2) * 0.1);
      harborLights[1].intensity = 28 * (0.92 + Math.cos(elapsedTime * 4.7) * 0.08);

      for (let i = 0; i < harborLanternRefs.length; i++) {
        const hl = harborLanternRefs[i];
        const f = 0.90 + Math.sin(elapsedTime * 4.6 + i * 1.7) * 0.10;
        for (let ei = 0; ei < hl.emissiveMats.length; ei++) {
          hl.emissiveMats[ei].emissive.setRGB(hl.hdr[0] * f, hl.hdr[1] * f, hl.hdr[2] * f);
        }
      }
      for (let i = 0; i < mooringLanternRefs.length; i++) {
        const ml = mooringLanternRefs[i];
        const f = 0.86 + Math.sin(elapsedTime * 2.8 + i * 0.9) * 0.14;
        for (let ei = 0; ei < ml.emissiveMats.length; ei++) {
          ml.emissiveMats[ei].emissive.setRGB(ml.hdr[0] * f, ml.hdr[1] * f, ml.hdr[2] * f);
        }
      }

      for (const bu of buoys) {
        bu.mesh.position.y = getWaveHeightAt(bu.x, bu.z, elapsedTime) + 0.14;
      }

      // Animate drifting 3D soul-tempering mist over cove waves
      for (let i = 0; i < soulMistSprites.length; i++) {
        const sm = soulMistSprites[i];
        const curAng = sm.ang + elapsedTime * sm.speed;
        const sx = HARBOR_DOCK_POS.x + Math.cos(curAng) * sm.rad;
        const sz = HARBOR_DOCK_POS.z + Math.sin(curAng) * sm.rad + sm.zBias;
        const w = 0.5 + 0.5 * Math.sin(elapsedTime * 0.72 + sm.phase);
        sm.sp.position.set(sx, getWaveHeightAt(sx, sz, elapsedTime) + sm.yOff + w * 1.4, sz);
        const s = sm.baseSize * (0.92 + w * 0.18);
        sm.sp.scale.set(s, s * 0.36, 1);
        sm.sp.material.opacity = sm.baseOp * (0.72 + w * 0.45);
      }

      // Animate rising warm-gold soul-tempering ember motes (zero allocations)
      for (let i = 0; i < SOUL_MOTE_COUNT; i++) {
        const s = soulMoteSeeds[i];
        const life = (elapsedTime * s.speed + s.phase) % 1.0;
        const curAng = s.ang + elapsedTime * s.drift;
        const mx = HARBOR_DOCK_POS.x + Math.cos(curAng) * (s.rad + Math.sin(elapsedTime * 1.1 + i) * 1.6);
        const mz = HARBOR_DOCK_POS.z + Math.sin(curAng) * (s.rad + Math.cos(elapsedTime * 0.9 + i) * 1.6) + s.zBias;
        const wy = getWaveHeightAt(mx, mz, elapsedTime);
        const env = Math.sin(life * Math.PI);
        moteDummy.position.set(mx, wy + 0.5 + life * s.heightSpan, mz);
        moteDummy.rotation.set(0, elapsedTime * 0.9 + i * 0.7, 0);
        moteDummy.scale.setScalar(s.size * env * 1.15);
        moteDummy.updateMatrix();
        soulMotesInst.setMatrixAt(i, moteDummy.matrix);
      }
      soulMotesInst.instanceMatrix.needsUpdate = true;

      for (const m of surfMistSprites) {
        const w = 0.5 + 0.5 * Math.sin(elapsedTime * 0.95 + m.phase);
        m.sp.position.y = m.baseY + w * 2.4;
        const sz = m.baseSize * (0.9 + w * 0.22);
        m.sp.scale.set(sz, sz * 0.58, 1);
        m.sp.material.opacity = 0.10 + w * 0.12;
      }

      const pickupRad = Math.max(10.5, shipBeam * 1.15);
      let crateMoteCount = 0;

      for (let i = supplyCrates.length - 1; i >= 0; i--) {
        const c = supplyCrates[i];
        if (c.collected) continue;
        const wy = getWaveHeightAt(c.x, c.z, elapsedTime);
        c.mesh.position.y = wy - 0.12;
        c.mesh.rotation.y += dt * 0.25;
        c.mesh.rotation.z = Math.sin(elapsedTime * 1.8 + c.phase) * 0.18;

        if (Math.hypot(shipPos.x - c.x, shipPos.z - c.z) < pickupRad) {
          c.collected = true;
          worldGroup.remove(c.mesh);
          const healed = gameState.healPlayer(0.25);
          playPickupChime();
          gameState.showToast(`Supply Crate Collected! +${healed} HP & Heated Shot`, 'gold', 2.8);
          supplyCrates.splice(i, 1);
          continue;
        }

        // Long-range warm yellow/gold rising beacon motes (2 per uncollected crate)
        for (let k = 0; k < 2 && crateMoteCount < MAX_CRATE_MOTES; k++) {
          const life = (elapsedTime * (0.34 + k * 0.08) + c.phase + k * 0.5) % 1.0;
          const env = Math.sin(life * Math.PI);
          moteDummy.position.set(
            c.x + Math.sin(elapsedTime * 1.5 + c.phase + k * 2.4) * 0.85,
            wy + 1.35 + life * 6.2,
            c.z + Math.cos(elapsedTime * 1.3 + c.phase + k * 2.4) * 0.85
          );
          moteDummy.rotation.set(0, elapsedTime * 1.2 + k, 0);
          moteDummy.scale.setScalar((0.88 + env * 0.72) * (env > 0.02 ? 1 : 0));
          moteDummy.updateMatrix();
          crateMotesInst.setMatrixAt(crateMoteCount++, moteDummy.matrix);
        }
      }
      crateMotesInst.count = crateMoteCount;
      crateMotesInst.instanceMatrix.needsUpdate = true;

      let barrelMoteCount = 0;
      for (const b of powderBarrels) {
        if (!b.alive) {
          b.respawnTimer -= dt;
          if (b.respawnTimer <= 0) {
            b.alive = true;
            b.mesh.visible = true;
          }
          continue;
        }
        const wy = getWaveHeightAt(b.x, b.z, elapsedTime);
        b.mesh.position.y = wy - 0.12;
        b.mesh.rotation.y += dt * 0.32;
        b.mesh.rotation.x = Math.cos(elapsedTime * 2.1 + b.phase) * 0.16;

        // Long-range crisp crimson/red rising ember motes (2 per alive barrel)
        for (let k = 0; k < 2 && barrelMoteCount < MAX_BARREL_MOTES; k++) {
          const life = (elapsedTime * (0.38 + k * 0.09) + b.phase + k * 0.5) % 1.0;
          const env = Math.sin(life * Math.PI);
          moteDummy.position.set(
            b.x + Math.sin(elapsedTime * 1.7 + b.phase + k * 2.1) * 0.80,
            wy + 1.35 + life * 6.4,
            b.z + Math.cos(elapsedTime * 1.4 + b.phase + k * 2.1) * 0.80
          );
          moteDummy.rotation.set(0, elapsedTime * 1.3 + k, 0);
          moteDummy.scale.setScalar((0.90 + env * 0.74) * (env > 0.02 ? 1 : 0));
          moteDummy.updateMatrix();
          barrelMotesInst.setMatrixAt(barrelMoteCount++, moteDummy.matrix);
        }
      }
      barrelMotesInst.count = barrelMoteCount;
      barrelMotesInst.instanceMatrix.needsUpdate = true;
    },
  };
}
