import * as THREE from 'three/webgpu';
import {
  abs,
  cameraViewMatrix,
  clamp,
  color,
  cos,
  float,
  max,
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
  uniform,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { EXRLoader } from 'three/addons/loaders/EXRLoader.js';
import { getWaveHeightAt } from './ocean.js';
import { spawnOceanSplash } from './splash.js';
import { HARBOR_DOCK_POS, HARBOR_SAFE_RADIUS } from './gameState.js';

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
 * Computes surface normal Y (slope cosine) via finite differences on the terrain.
 */
function sampleIslandNormalY(isl, lx, lz) {
  const eps = 1.6;
  const gx = (sampleIslandHeightLocal(isl, lx + eps, lz) - sampleIslandHeightLocal(isl, lx - eps, lz)) / (eps * 2);
  const gz = (sampleIslandHeightLocal(isl, lx, lz + eps) - sampleIslandHeightLocal(isl, lx, lz - eps)) / (eps * 2);
  return 1.0 / Math.hypot(gx, 1.0, gz);
}

/**
 * High-resolution 160x160 ridged-multifractal island mountain mesh.
 */
function createRidgedIslandGeometry(isl) {
  const segs = 160;
  const size = isl.radius * 2.6;
  const geo = new THREE.PlaneGeometry(size, size, segs, segs);
  geo.rotateX(-Math.PI / 2);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    pos.setY(i, sampleIslandHeightLocal(isl, pos.getX(i), pos.getZ(i)));
  }
  geo.computeVertexNormals();
  return geo;
}

/**
 * Builds towering jagged distant mountain-island silhouettes along the far
 * horizon (800–1,350 units out) veiled in atmospheric storm haze.
 */
function createHorizonMountainRanges(scene) {
  const rand = mulberry32(77312);
  const rangeGroup = new THREE.Group();
  rangeGroup.name = 'HorizonMountainSilhouettes';

  const mat = new THREE.MeshStandardMaterial({
    color: 0x101822,
    roughness: 0.72,
    metalness: 0.04,
    envMapIntensity: 0.35,
  });

  const peaks = [
    { ang: -2.65, dist: 920, r: 175, h: 175, seed: 2.1 },
    { ang: -2.05, dist: 1120, r: 220, h: 205, seed: 5.4 },
    { ang: -1.45, dist: 980, r: 195, h: 185, seed: 8.7 },
    { ang: -0.78, dist: 1160, r: 235, h: 225, seed: 12.2 },
    { ang: -0.18, dist: 910, r: 165, h: 160, seed: 15.9 },
    { ang: 0.48, dist: 1060, r: 205, h: 195, seed: 19.3 },
    { ang: 1.18, dist: 950, r: 185, h: 180, seed: 23.6 },
    { ang: 1.92, dist: 1220, r: 245, h: 235, seed: 27.8 },
    { ang: 2.55, dist: 990, r: 195, h: 185, seed: 31.4 },
    { ang: 3.02, dist: 1320, r: 260, h: 245, seed: 35.1 },
  ];

  for (const p of peaks) {
    const geo = new THREE.PlaneGeometry(p.r * 2.2, p.r * 2.2, 48, 48);
    geo.rotateX(-Math.PI / 2);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const lx = pos.getX(i);
      const lz = pos.getZ(i);
      const nx = lx / p.r;
      const nz = lz / p.r;
      const d = Math.hypot(nx, nz);
      if (d > 1.05) {
        pos.setY(i, -12);
        continue;
      }
      const r = ridgedMF(nx * 2.3 + p.seed, nz * 2.3 - p.seed * 0.6, p.seed, 4);
      const falloff = Math.pow(Math.max(0, 1 - d / 1.05), 0.72);
      pos.setY(i, -10 + p.h * falloff * (0.42 + r * 0.94));
    }
    geo.computeVertexNormals();
    const m = new THREE.Mesh(geo, mat);
    m.position.set(Math.cos(p.ang) * p.dist, 0, Math.sin(p.ang) * p.dist);
    m.rotation.y = rand() * Math.PI * 2;
    rangeGroup.add(m);
  }

  scene.add(rangeGroup);
  return rangeGroup;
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

  // 1. Diffuse layers (sRGB -> darkened naturally for overcast storm lighting)
  const sandCol = texture(layers.sand.diff, uvXZ).rgb;
  const rockCol = sampleTriRGB(layers.rock.diff).mul(0.75); // wet basalt darkening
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
  const finalAlbedo = mix(groundAlbedo, wetSandTint, shoreMask).mul(vec3(0.72, 0.78, 0.84));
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
  mat.normalNode = normalize(normalWorldGeometry.add(norPerturb)).transformNormalByViewMatrix(cameraViewMatrix);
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
  mat.color.setHex(0x4b5660);
  mat.roughness = 0.24;
  mat.metalness = 0.10;
  mat.envMapIntensity = 1.55;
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
  const exrLoader = new EXRLoader();
  exrLoader.setDataType(THREE.HalfFloatType);

  const worldGroup = new THREE.Group();
  worldGroup.name = 'ArchipelagoWorld';
  scene.add(worldGroup);

  const uWindTime = uniform(0);

  const safeLoadEXR = (url) => exrLoader.loadAsync(url).catch(() => null);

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
    sandDiff, sandArm, sandNor,
    rockDiff, rockArm, rockNor,
    mudDiff, mudArm, mudNor,
    forestDiff, forestArm, forestNor,
    grassDiff, grassArm, grassNor,
  ] = await Promise.all([
    gltfLoader.loadAsync('/models/cliff/namaqualand_cliff_02_2k.gltf'),
    gltfLoader.loadAsync('/models/boulder/namaqualand_boulder_02_2k.gltf'),
    gltfLoader.loadAsync('/models/rock_moss/rock_moss_set_01_2k.gltf'),
    gltfLoader.loadAsync('/models/pier/modular_wooden_pier_2k.gltf'),
    gltfLoader.loadAsync('/models/cannon/cannon_01_2k.gltf'),
    gltfLoader.loadAsync('/models/barrel/wine_barrel_01_2k.gltf'),
    gltfLoader.loadAsync('/models/crate/wooden_crate_01_2k.gltf'),
    gltfLoader.loadAsync('/models/lantern/Lantern_01_2k.gltf'),
    gltfLoader.loadAsync('/models/fern/fern_02_2k.gltf'),
    gltfLoader.loadAsync('/models/grass_clump/grass_medium_01_2k.gltf'),
    gltfLoader.loadAsync('/models/branches/dry_branches_medium_01_2k.gltf'),
    gltfLoader.loadAsync('/models/moss/moss_01_2k.gltf'),
    gltfLoader.loadAsync('/models/bucket/wooden_bucket_01_2k.gltf'),
    texLoader.loadAsync('/models/island_tree/textures/island_tree_01_diff_2k.jpg'),
    texLoader.loadAsync('/models/island_tree/textures/island_tree_01_nor_gl_2k.jpg'),
    texLoader.loadAsync('/models/island_tree/textures/island_tree_01_leaves_diff_2k.jpg'),
    texLoader.loadAsync('/models/jacaranda/textures/jacaranda_tree_trunk_diff_2k.jpg'),
    texLoader.loadAsync('/models/jacaranda/textures/jacaranda_tree_trunk_nor_gl_2k.jpg'),
    texLoader.loadAsync('/models/jacaranda/textures/jacaranda_tree_leaves_diff_2k.jpg'),
    texLoader.loadAsync('/textures/sand/textures/coast_sand_01_diff_2k.jpg'),
    texLoader.loadAsync('/textures/sand/textures/coast_sand_01_arm_2k.jpg'),
    safeLoadEXR('/textures/sand/textures/coast_sand_01_nor_gl_2k.exr'),
    texLoader.loadAsync('/textures/cliff_rock/textures/coast_land_rocks_01_diff_2k.jpg'),
    texLoader.loadAsync('/textures/cliff_rock/textures/coast_land_rocks_01_arm_2k.jpg'),
    safeLoadEXR('/textures/cliff_rock/textures/coast_land_rocks_01_nor_gl_2k.exr'),
    texLoader.loadAsync('/textures/mud/textures/mud_forest_diff_2k.jpg'),
    texLoader.loadAsync('/textures/mud/textures/mud_forest_arm_2k.jpg'),
    safeLoadEXR('/textures/mud/textures/mud_forest_nor_gl_2k.exr'),
    texLoader.loadAsync('/textures/forest/textures/forest_ground_04_diff_2k.jpg'),
    texLoader.loadAsync('/textures/forest/textures/forest_ground_04_arm_2k.jpg'),
    safeLoadEXR('/textures/forest/textures/forest_ground_04_nor_gl_2k.exr'),
    texLoader.loadAsync('/textures/grass/textures/leafy_grass_diff_2k.jpg'),
    texLoader.loadAsync('/textures/grass/textures/leafy_grass_arm_2k.jpg'),
    safeLoadEXR('/textures/grass/textures/leafy_grass_nor_gl_2k.exr'),
  ]);

  islandLeafTex.colorSpace = THREE.SRGBColorSpace;
  jacarandaLeafTex.colorSpace = THREE.SRGBColorSpace;
  islandBarkTex.colorSpace = THREE.SRGBColorSpace;
  jacarandaBarkTex.colorSpace = THREE.SRGBColorSpace;

  const terrainMat = createFiveLayerTerrainMaterial({
    sand: { diff: prepTilingTex(sandDiff, true), arm: prepTilingTex(sandArm, false), nor: prepTilingTex(sandNor, false, true) },
    rock: { diff: prepTilingTex(rockDiff, true), arm: prepTilingTex(rockArm, false), nor: prepTilingTex(rockNor, false, true) },
    mud: { diff: prepTilingTex(mudDiff, true), arm: prepTilingTex(mudArm, false), nor: prepTilingTex(mudNor, false, true) },
    forest: { diff: prepTilingTex(forestDiff, true), arm: prepTilingTex(forestArm, false), nor: prepTilingTex(forestNor, false, true) },
    grass: { diff: prepTilingTex(grassDiff, true), arm: prepTilingTex(grassArm, false), nor: prepTilingTex(grassNor, false, true) },
  });

  const findOrigMat = (gltf) => {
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
  cliffGltf.scene.traverse((o) => { if (!cliffGeo && o.isMesh) cliffGeo = bakeCenteredGeometry(o, true); });
  let boulderGeo = null;
  boulderGltf.scene.traverse((o) => { if (!boulderGeo && o.isMesh) boulderGeo = bakeCenteredGeometry(o, true); });
  const mossRockGeos = [];
  rockMossGltf.scene.traverse((o) => { if (o.isMesh) mossRockGeos.push(bakeCenteredGeometry(o, true)); });

  // Pick compact undergrowth geometries for crisp silhouettes at Intel Iris Xe FPS
  const fernGeos = [];
  fernGltf.scene.traverse((o) => {
    if (o.isMesh && o.geometry.index && o.geometry.index.count / 3 < 1000) {
      fernGeos.push(bakeCenteredGeometry(o, true));
    }
  });
  if (!fernGeos.length) {
    fernGltf.scene.traverse((o) => { if (!fernGeos.length && o.isMesh) fernGeos.push(bakeCenteredGeometry(o, true)); });
  }

  const grassGeos = [];
  grassClumpGltf.scene.traverse((o) => {
    if (o.isMesh && grassGeos.length < 3) {
      const tris = (o.geometry.index ? o.geometry.index.count : o.geometry.attributes.position.count) / 3;
      if (tris >= 240 && tris <= 520) grassGeos.push(bakeCenteredGeometry(o, true));
    }
  });
  if (!grassGeos.length) {
    grassClumpGltf.scene.traverse((o) => { if (!grassGeos.length && o.isMesh) grassGeos.push(bakeCenteredGeometry(o, true)); });
  }

  const branchGeos = [];
  branchesGltf.scene.traverse((o) => { if (o.isMesh) branchGeos.push(bakeCenteredGeometry(o, true)); });

  const mossPatchGeos = [];
  mossGltf.scene.traverse((o) => { if (o.isMesh && mossPatchGeos.length < 3) mossPatchGeos.push(bakeCenteredGeometry(o, true)); });

  // ── 5 High-Res 160x160 Ridged Mountain Islands ──
  const islands = [
    { name: 'HarborCoveIsland', x: 0, z: -252, radius: 68, height: 36, collisionRadius: 56, isHarbor: true, seed: 1.7 },
    { name: 'NorthEastBasaltIsle', x: 430, z: -410, radius: 64, height: 44, collisionRadius: 52, seed: 4.3 },
    { name: 'NorthWestTempestAtoll', x: -510, z: -360, radius: 72, height: 41, collisionRadius: 58, seed: 7.9 },
    { name: 'SouthEastCragIsle', x: 490, z: 390, radius: 60, height: 46, collisionRadius: 50, seed: 11.2 },
    { name: 'SouthWestStormReach', x: -640, z: 460, radius: 78, height: 50, collisionRadius: 65, seed: 15.6 },
  ];

  const rockColliders = [];
  const treeColliders = [];
  const surfMistSprites = [];
  const surfTex = createSurfMistTexture();

  for (const isl of islands) {
    const geo = createRidgedIslandGeometry(isl);
    const mesh = new THREE.Mesh(geo, terrainMat);
    mesh.position.set(isl.x, 0, isl.z);
    mesh.receiveShadow = true;
    mesh.castShadow = false;
    worldGroup.add(mesh);

    const foam = createShoreFoamRing(isl.radius * 0.96, isl.seed);
    foam.position.set(isl.x, 0.28, isl.z);
    worldGroup.add(foam);

    rockColliders.push({ x: isl.x, z: isl.z, r: isl.collisionRadius * 0.84, isl });
  }

  // Towering jagged horizon mountain silhouettes (800–1,350 units)
  createHorizonMountainRanges(scene);

  // ── Massive Overlapping 3D Cliffs & Boulders (2.4x to 5.0x scale!) ──
  const rand = mulberry32(90210);
  const dummy = new THREE.Object3D();

  const cliffTransforms = [];
  const boulderTransforms = [];
  const mossRockBuckets = mossRockGeos.map(() => []);

  for (const isl of islands) {
    const cliffCount = isl.isHarbor ? 9 : 6;
    for (let i = 0; i < cliffCount; i++) {
      let ang;
      if (isl.isHarbor) {
        ang = Math.PI * 0.72 + (i / Math.max(1, cliffCount - 1)) * Math.PI * 1.56;
      } else {
        ang = (i / cliffCount) * Math.PI * 2 + (rand() - 0.5) * 0.42;
      }
      const dist = isl.radius * (0.50 + rand() * 0.30);
      const lx = Math.cos(ang) * dist;
      const lz = Math.sin(ang) * dist;
      const gy = Math.max(-3.0, sampleIslandHeightLocal(isl, lx, lz) - 3.5);
      // Massive 2.4x–5.0x photogrammetry cliffs forming the real coastline & ridges
      const sx = 2.4 + rand() * 2.4;
      const sy = 2.4 + rand() * 2.6;
      const sz = 2.4 + rand() * 2.2;

      cliffTransforms.push({
        x: isl.x + lx, y: gy, z: isl.z + lz,
        rx: (rand() - 0.5) * 0.16,
        ry: ang + Math.PI * 0.5 + (rand() - 0.5) * 0.85,
        rz: (rand() - 0.5) * 0.16,
        sx, sy, sz,
      });

      rockColliders.push({ x: isl.x + lx, z: isl.z + lz, r: 9.0 + sx * 3.6, isl });
    }

    const boulderCount = isl.isHarbor ? 12 : 8;
    for (let i = 0; i < boulderCount; i++) {
      let ang = rand() * Math.PI * 2;
      if (isl.isHarbor && Math.sin(ang) > 0.50 && Math.abs(Math.cos(ang)) < 0.54) ang += Math.PI;
      const dist = isl.radius * (0.76 + rand() * 0.24);
      const lx = Math.cos(ang) * dist;
      const lz = Math.sin(ang) * dist;
      const gy = Math.max(-2.0, sampleIslandHeightLocal(isl, lx, lz) - 1.6);
      const s = 2.8 + rand() * 2.4;

      boulderTransforms.push({
        x: isl.x + lx, y: gy, z: isl.z + lz,
        rx: (rand() - 0.5) * 0.28, ry: rand() * Math.PI * 2, rz: (rand() - 0.5) * 0.28, s,
      });

      if (dist > isl.radius * 0.72) {
        rockColliders.push({ x: isl.x + lx, z: isl.z + lz, r: 3.4 + s * 1.25, isl });
      }
    }

    const mossRockCount = isl.isHarbor ? 28 : 16;
    for (let i = 0; i < mossRockCount; i++) {
      let ang = rand() * Math.PI * 2;
      if (isl.isHarbor && Math.sin(ang) > 0.52 && Math.abs(Math.cos(ang)) < 0.50) ang += Math.PI;
      const dist = isl.radius * (0.76 + rand() * 0.28);
      const lx = Math.cos(ang) * dist;
      const lz = Math.sin(ang) * dist;
      mossRockBuckets[i % mossRockBuckets.length].push({
        x: isl.x + lx, y: -1.0 + rand() * 2.0, z: isl.z + lz,
        rx: (rand() - 0.5) * 0.25, ry: rand() * Math.PI * 2, rz: (rand() - 0.5) * 0.25,
        s: 2.4 + rand() * 2.6,
      });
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
    const clusters = [];
    for (let c = 0; c < 3; c++) {
      const ca = rand() * Math.PI * 2;
      const cd = isl.radius * (0.16 + rand() * 0.28);
      clusters.push([Math.cos(ca) * cd, Math.sin(ca) * cd]);
    }

    // 1. Full-scale jungle trees (2.4x–3.8x!)
    const targetTrees = isl.isHarbor ? 24 : 13;
    let placedTrees = 0;
    for (let attempt = 0; attempt < 260 && placedTrees < targetTrees; attempt++) {
      const cl = clusters[attempt % clusters.length];
      const lx = cl[0] + (rand() - 0.5) * isl.radius * 0.48;
      const lz = cl[1] + (rand() - 0.5) * isl.radius * 0.48;
      if (isl.isHarbor && lz > isl.radius * 0.10 && Math.abs(lx) < isl.radius * 0.48) continue;

      const y = sampleIslandHeightLocal(isl, lx, lz);
      if (y < 4.2 || y > isl.height * 0.90) continue;
      if (sampleIslandNormalY(isl, lx, lz) < 0.70) continue;

      const s = 2.4 + rand() * 1.4; // 2.4x to 3.8x full-scale canopy!
      const entry = { x: isl.x + lx, y: y - 0.45, z: isl.z + lz, ry: rand() * Math.PI * 2, s };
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

    // 2. Tropical fern clusters (fern_02), wild grass tufts (grass_medium_01), moss patches (moss_01)
    const fernTarget = isl.isHarbor ? 44 : 20;
    for (let a = 0, p = 0; a < fernTarget * 4 && p < fernTarget; a++) {
      const lx = (rand() - 0.5) * isl.radius * 1.55;
      const lz = (rand() - 0.5) * isl.radius * 1.55;
      if (isl.isHarbor && lz > isl.radius * 0.08 && Math.abs(lx) < isl.radius * 0.50) continue;
      const y = sampleIslandHeightLocal(isl, lx, lz);
      if (y < 3.0 || sampleIslandNormalY(isl, lx, lz) < 0.68) continue;
      fernBuckets[p % fernBuckets.length].push({
        x: isl.x + lx, y: y - 0.12, z: isl.z + lz,
        ry: rand() * Math.PI * 2, s: 2.6 + rand() * 2.4,
      });
      p++;
    }

    const grassTarget = isl.isHarbor ? 60 : 28;
    for (let a = 0, p = 0; a < grassTarget * 4 && p < grassTarget; a++) {
      const lx = (rand() - 0.5) * isl.radius * 1.55;
      const lz = (rand() - 0.5) * isl.radius * 1.55;
      if (isl.isHarbor && lz > isl.radius * 0.08 && Math.abs(lx) < isl.radius * 0.50) continue;
      const y = sampleIslandHeightLocal(isl, lx, lz);
      if (y < 3.2 || sampleIslandNormalY(isl, lx, lz) < 0.72) continue;
      grassBuckets[p % grassBuckets.length].push({
        x: isl.x + lx, y: y - 0.08, z: isl.z + lz,
        ry: rand() * Math.PI * 2, s: 3.0 + rand() * 2.6,
      });
      p++;
    }

    const mossTarget = isl.isHarbor ? 40 : 22;
    for (let a = 0, p = 0; a < mossTarget * 4 && p < mossTarget; a++) {
      const lx = (rand() - 0.5) * isl.radius * 1.65;
      const lz = (rand() - 0.5) * isl.radius * 1.65;
      const y = sampleIslandHeightLocal(isl, lx, lz);
      if (y < 1.8 || y > 18) continue;
      mossPatchBuckets[p % mossPatchBuckets.length].push({
        x: isl.x + lx, y: y + 0.04, z: isl.z + lz,
        ry: rand() * Math.PI * 2, s: 4.5 + rand() * 4.5,
      });
      p++;
    }

    // 3. Fallen storm branches / logs (dry_branches_medium_01)
    const logTarget = isl.isHarbor ? 6 : 3;
    for (let a = 0, p = 0; a < logTarget * 5 && p < logTarget; a++) {
      const lx = (rand() - 0.5) * isl.radius * 1.3;
      const lz = (rand() - 0.5) * isl.radius * 1.3;
      const y = sampleIslandHeightLocal(isl, lx, lz);
      if (y < 2.2 || sampleIslandNormalY(isl, lx, lz) < 0.72) continue;
      branchBuckets[p % branchBuckets.length].push({
        x: isl.x + lx, y: y - 0.06, z: isl.z + lz,
        rx: (rand() - 0.5) * 0.25, ry: rand() * Math.PI * 2, rz: (rand() - 0.5) * 0.25,
        s: 3.2 + rand() * 2.2,
      });
      p++;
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

  // ── Main Harbor Wooden Pier (modular_wooden_pier_2k.gltf) + Props ──
  const harborGroup = new THREE.Group();
  harborGroup.name = 'SafeZoneHarborPier';
  harborGroup.position.set(HARBOR_DOCK_POS.x, 0, HARBOR_DOCK_POS.z - 36);
  worldGroup.add(harborGroup);

  const pierScale = 2.35;
  const pierDeckY = 2.61 * pierScale - 3.0;
  const keepPierSections = new Set([
    'modular_wooden_pier_section_01',
    'modular_wooden_pier_section_02',
    'modular_wooden_pier_section_03',
    'modular_wooden_pier_section_04',
    'modular_wooden_pier_section_05',
  ]);
  const makePierClone = () => {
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
  mainPier.rotation.y = Math.PI;
  mainPier.position.set(0, -3.0, 2.0);
  harborGroup.add(mainPier);

  const pierEnd = makePierClone();
  pierEnd.rotation.y = Math.PI;
  pierEnd.position.set(0, -3.0, -22.0);
  harborGroup.add(pierEnd);

  const beaconGlowMat = new THREE.MeshStandardNodeMaterial({
    color: 0xffaa44,
    emissive: new THREE.Color(3.2, 1.55, 0.42),
    roughness: 0.2,
  });
  for (const pos of [
    new THREE.Vector3(-4.2, pierDeckY + 0.65, 22.0),
    new THREE.Vector3(4.2, pierDeckY + 0.65, 22.0),
    new THREE.Vector3(-4.2, pierDeckY + 0.65, 10.0),
    new THREE.Vector3(4.2, pierDeckY + 0.65, 10.0),
    new THREE.Vector3(0.0, pierDeckY + 7.2, 18.0),
  ]) {
    const lClone = lanternGltf.scene.clone(true);
    lClone.traverse((o) => {
      if (o.isMesh) {
        if ((o.name || '').toLowerCase().includes('glass')) o.material = beaconGlowMat;
        else o.material = preserveWetWoodMaterial(o.material, 0xb58f48, 0.85);
      }
    });
    lClone.scale.setScalar(4.8);
    lClone.position.copy(pos);
    harborGroup.add(lClone);
  }
  const harborLights = [
    new THREE.Vector3(0, pierDeckY + 6.8, 22.0),
    new THREE.Vector3(0, pierDeckY + 2.4, 12.0),
  ].map((p, idx) => {
    const pl = new THREE.PointLight(0xff9b38, idx === 0 ? 34 : 24, 58, 1.8);
    pl.position.copy(p);
    harborGroup.add(pl);
    return pl;
  });

  const beaconOrb = new THREE.Mesh(new THREE.SphereGeometry(1.1, 12, 12), beaconGlowMat);
  beaconOrb.position.set(0, 14.5, 22.0);
  harborGroup.add(beaconOrb);

  for (const [cx, cz, ry] of [
    [-3.1, 18.5, -Math.PI * 0.18],
    [3.1, 18.5, Math.PI * 0.18],
  ]) {
    const cClone = cannonGltf.scene.clone(true);
    cClone.traverse((o) => {
      if (o.isMesh) o.material = preserveWetWoodMaterial(o.material, 0x90969c, 0.65);
    });
    cClone.scale.setScalar(1.85);
    cClone.position.set(cx, pierDeckY + 0.05, cz);
    cClone.rotation.y = ry;
    harborGroup.add(cClone);
  }

  const cratePrototype = crateGltf.scene;
  cratePrototype.traverse((o) => {
    if (o.isMesh) o.material = preserveWetWoodMaterial(o.material, 0xa89580, 0.08);
  });
  const barrelPrototype = barrelGltf.scene;
  barrelPrototype.traverse((o) => {
    if (o.isMesh) o.material = preserveWetWoodMaterial(o.material, 0x9e7d64, 0.12);
  });
  const bucketPrototype = bucketGltf.scene;
  bucketPrototype.traverse((o) => {
    if (o.isMesh) o.material = preserveWetWoodMaterial(o.material, 0x9b8269, 0.18);
  });

  for (const [px, pz, ry] of [[-2.4, 7.2, 0.3], [-2.2, 8.8, -0.2], [2.6, 5.5, 0.8]]) {
    const cr = cratePrototype.clone(true);
    cr.scale.setScalar(2.4);
    cr.position.set(px, pierDeckY, pz);
    cr.rotation.y = ry;
    harborGroup.add(cr);
  }
  for (const [px, pz] of [[2.5, 13.0], [3.6, 13.8], [-2.9, 12.2]]) {
    const br = barrelPrototype.clone(true);
    br.scale.setScalar(1.85);
    br.position.set(px, pierDeckY, pz);
    harborGroup.add(br);
  }
  // Wooden buckets alongside dock barrels & crates
  for (const [px, pz, ry] of [[1.9, 14.2, 0.4], [-3.2, 13.4, -0.7], [3.1, 6.9, 1.2]]) {
    const bk = bucketPrototype.clone(true);
    bk.scale.setScalar(2.2);
    bk.position.set(px, pierDeckY, pz);
    bk.rotation.y = ry;
    harborGroup.add(bk);
  }

  // ── Golden Safe-Zone Mooring Ring (radius 48) ──
  const ringGeo = new THREE.RingGeometry(HARBOR_SAFE_RADIUS - 0.85, HARBOR_SAFE_RADIUS + 0.85, 64);
  ringGeo.rotateX(-Math.PI / 2);
  const ringMat = new THREE.MeshBasicNodeMaterial({
    color: 0xffb347,
    transparent: true,
    opacity: 0.44,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
  });
  const safeZoneRing = new THREE.Mesh(ringGeo, ringMat);
  safeZoneRing.position.set(HARBOR_DOCK_POS.x, 0.65, HARBOR_DOCK_POS.z);
  safeZoneRing.renderOrder = 3;
  worldGroup.add(safeZoneRing);

  const buoyGeo = new THREE.SphereGeometry(0.65, 8, 8);
  const buoyMat = new THREE.MeshStandardNodeMaterial({
    color: 0xffb84d,
    emissive: new THREE.Color(2.4, 1.25, 0.25),
    roughness: 0.25,
  });
  const buoys = [];
  for (let i = 0; i < 8; i++) {
    const a = (i / 8) * Math.PI * 2;
    const bx = HARBOR_DOCK_POS.x + Math.cos(a) * HARBOR_SAFE_RADIUS;
    const bz = HARBOR_DOCK_POS.z + Math.sin(a) * HARBOR_SAFE_RADIUS;
    const bm = new THREE.Mesh(buoyGeo, buoyMat);
    bm.position.set(bx, 0.5, bz);
    worldGroup.add(bm);
    buoys.push({ mesh: bm, x: bx, z: bz, phase: i * 0.8 });
  }

  // ── Floating Supply Crates (25) & Red-Banded Powder Kegs (25) ──
  const supplyCrates = [];
  const powderBarrels = [];

  const redBandGeo = new THREE.TorusGeometry(0.39, 0.065, 6, 16);
  redBandGeo.rotateX(Math.PI / 2);
  const redBandMat = new THREE.MeshStandardNodeMaterial({
    color: 0xc42010,
    emissive: new THREE.Color(2.6, 0.28, 0.10),
    roughness: 0.28,
    metalness: 0.2,
  });

  function spawnSupplyCrateAt(x, z, fromDrop = false) {
    const mesh = cratePrototype.clone(true);
    mesh.scale.setScalar(fromDrop ? 4.2 : 3.7);
    mesh.position.set(x, 0.4, z);
    const glowDisc = new THREE.Mesh(
      new THREE.RingGeometry(1.5, 2.3, 18).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({
        color: 0xffd066, transparent: true, opacity: 0.35, depthWrite: false,
        blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
      })
    );
    glowDisc.position.y = 0.08;
    mesh.add(glowDisc);
    worldGroup.add(mesh);
    supplyCrates.push({ mesh, x, z, phase: Math.random() * 6.28, collected: false });
  }

  function spawnPowderBarrelAt(x, z, isTutorial = false) {
    const mesh = barrelPrototype.clone(true);
    const band = new THREE.Mesh(redBandGeo, redBandMat);
    band.position.y = 0.44;
    mesh.add(band);
    const glowHalo = new THREE.Mesh(
      new THREE.RingGeometry(0.65, 1.05, 16).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({
        color: 0xff451f, transparent: true, opacity: 0.42, depthWrite: false,
        blending: THREE.AdditiveBlending, side: THREE.DoubleSide,
      })
    );
    glowHalo.position.y = 0.25;
    mesh.add(glowHalo);
    mesh.scale.setScalar(isTutorial ? 4.6 : 4.1);
    mesh.position.set(x, 0.3, z);
    worldGroup.add(mesh);
    powderBarrels.push({ mesh, x, z, phase: Math.random() * 6.28, isTutorial, alive: true, respawnTimer: 0 });
  }

  const isClearOfIslands = (x, z, pad = 20) => {
    for (const rc of rockColliders) {
      if (Math.hypot(x - rc.x, z - rc.z) < rc.r + pad) return false;
    }
    if (Math.hypot(x - HARBOR_DOCK_POS.x, z - HARBOR_DOCK_POS.z) < HARBOR_SAFE_RADIUS + 8) return false;
    return true;
  };

  for (let i = 0; i < 25; i++) {
    let x = 0, z = 0;
    for (let tries = 0; tries < 50; tries++) {
      const ang = rand() * Math.PI * 2;
      const d = 80 + rand() * 540;
      x = Math.cos(ang) * d;
      z = Math.sin(ang) * d - 80;
      if (isClearOfIslands(x, z, 22)) break;
    }
    spawnSupplyCrateAt(x, z);
  }

  for (const [tx, tz] of [[-22, -48], [22, -74], [-20, -96]]) {
    spawnPowderBarrelAt(tx, tz, true);
  }

  for (let i = 0; i < 22; i++) {
    let x = 0, z = 0;
    for (let tries = 0; tries < 50; tries++) {
      const ang = rand() * Math.PI * 2;
      const d = 85 + rand() * 560;
      x = Math.cos(ang) * d;
      z = Math.sin(ang) * d - 80;
      if (isClearOfIslands(x, z, 22)) break;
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

  return {
    worldGroup,
    islands,
    harborDockPos: HARBOR_DOCK_POS,
    harborSafeRadius: HARBOR_SAFE_RADIUS,
    resolveIslandCollision,
    checkEnvironmentHit,
    spawnSupplyCrateAt,
    checkBarrelHit,
    getDistanceToHarbor(pos) {
      return Math.hypot(pos.x - HARBOR_DOCK_POS.x, pos.z - HARBOR_DOCK_POS.z);
    },
    update(dt, elapsedTime, shipPos, shipBeam = 8) {
      uWindTime.value = elapsedTime;

      const pulse = 0.85 + Math.sin(elapsedTime * 2.2) * 0.15;
      ringMat.opacity = 0.26 + pulse * 0.22;
      harborLights[0].intensity = 34 * (0.9 + Math.sin(elapsedTime * 5.2) * 0.1);
      harborLights[1].intensity = 24 * (0.92 + Math.cos(elapsedTime * 4.7) * 0.08);
      beaconGlowMat.emissive.setRGB(3.1 * pulse, 1.5 * pulse, 0.42 * pulse);

      for (const bu of buoys) {
        bu.mesh.position.y = getWaveHeightAt(bu.x, bu.z, elapsedTime) + 0.35;
      }

      for (const m of surfMistSprites) {
        const w = 0.5 + 0.5 * Math.sin(elapsedTime * 0.95 + m.phase);
        m.sp.position.y = m.baseY + w * 2.4;
        const sz = m.baseSize * (0.9 + w * 0.22);
        m.sp.scale.set(sz, sz * 0.58, 1);
        m.sp.material.opacity = 0.10 + w * 0.12;
      }

      const pickupRad = Math.max(10.5, shipBeam * 1.15);

      for (let i = supplyCrates.length - 1; i >= 0; i--) {
        const c = supplyCrates[i];
        if (c.collected) continue;
        const wy = getWaveHeightAt(c.x, c.z, elapsedTime);
        c.mesh.position.y = wy + 0.15;
        c.mesh.rotation.y += dt * 0.25;
        c.mesh.rotation.z = Math.sin(elapsedTime * 1.8 + c.phase) * 0.18;

        if (Math.hypot(shipPos.x - c.x, shipPos.z - c.z) < pickupRad) {
          c.collected = true;
          worldGroup.remove(c.mesh);
          const healed = gameState.healPlayer(0.25);
          playPickupChime();
          gameState.showToast(`Supply Crate Collected! +${healed} HP & Heated Shot`, 'gold', 2.8);
          supplyCrates.splice(i, 1);
        }
      }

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
        b.mesh.position.y = wy + 0.05;
        b.mesh.rotation.y += dt * 0.32;
        b.mesh.rotation.x = Math.cos(elapsedTime * 2.1 + b.phase) * 0.16;
      }
    },
  };
}
