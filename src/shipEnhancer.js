import * as THREE from 'three/webgpu';
import {
  abs,
  attribute,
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
  normalLocal,
  positionLocal,
  pow,
  sin,
  smoothstep,
  texture,
  transformNormalToView,
  uniform,
  vec2,
  vec3,
} from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';
import { safeLoadAsset, createFallbackShipGltf } from './safeLoad.js';
import { extractHullShape } from './hullMask.js';
import { loadLanternPrototype, createLanternInstance } from './lanternAsset.js';

const _gltfCache = new Map();

async function loadRawGltf(url) {
  const encodedUrl = encodeURI(url);
  if (_gltfCache.has(encodedUrl)) {
    return _gltfCache.get(encodedUrl);
  }

  // Each GLB gets an isolated GLTFLoader instance during loadRawGltf so concurrent
  // loads can never share resourcePath or parser state, and cached scenes stay untouched.
  const makeIsolatedLoader = () => {
    const loader = new GLTFLoader();
    const draco = new DRACOLoader();
    draco.setDecoderPath('https://www.gstatic.com/draco/versioned/decoders/1.5.7/');
    loader.setDRACOLoader(draco);
    return { loader, draco };
  };

  const p = (async () => {
    const { loader, draco } = makeIsolatedLoader();
    try {
      const gltf = await safeLoadAsset(loader.loadAsync(encodedUrl), null, 90000, url);
      if (gltf?.scene) return { gltf, usedFallback: false, url: encodedUrl };

      // Retry ONCE via fetch + parse (recovers from transient main-thread stalls during shader compile)
      try {
        const res = await fetch(encodedUrl);
        if (res.ok) {
          const buf = await res.arrayBuffer();
          const basePath = encodedUrl.slice(0, encodedUrl.lastIndexOf('/') + 1);
          const retryGltf = await new Promise((resolve, reject) =>
            loader.parse(buf, basePath, resolve, reject)
          );
          if (retryGltf?.scene) return { gltf: retryGltf, usedFallback: false, url: encodedUrl };
        }
      } catch (retryErr) {
        console.warn(`[shipEnhancer] Retry parse failed for ${url}:`, retryErr?.message || retryErr);
      }

      // Never cache failures AND NEVER bleed the tutorial ./ship.glb onto distinct fleet/enemy classes!
      _gltfCache.delete(encodedUrl);
      console.error(`[shipEnhancer] FAILED to load ship GLB URL: ${url} (encoded: ${encodedUrl}) — using isolated procedural fallback hull (no ./ship.glb bleed).`);
      return { gltf: createFallbackShipGltf(), usedFallback: true, url: encodedUrl };
    } finally {
      draco.dispose();
    }
  })();

  _gltfCache.set(encodedUrl, p);
  return p;
}

/**
 * Mesh-level flat display-slab / water-pedestal removal pass executed BEFORE
 * bounding-box calculation. Hides/removes any child mesh whose horizontal
 * footprint is much wider than the hull (width > hullW*1.35 || depth > hullD*1.35)
 * and whose thickness is flat (height < totalHeight*0.22).
 */
function removeFlatSlabChildMeshes(modelRoot) {
  modelRoot.updateMatrixWorld(true);
  const fullBox = new THREE.Box3().setFromObject(modelRoot);
  const fullSize = fullBox.getSize(new THREE.Vector3());
  const totalHeight = Math.max(fullSize.y, 0.001);

  const meshInfos = [];
  modelRoot.traverse((obj) => {
    if (!obj.isMesh || !obj.visible || !obj.geometry) return;
    const b = new THREE.Box3().setFromObject(obj);
    const s = b.getSize(new THREE.Vector3());
    meshInfos.push({ obj, box: b, size: s, maxY: b.max.y });
  });

  if (meshInfos.length <= 1) return false;

  // Estimate real hull footprint from the tallest ship mesh(es)
  const sortedByH = [...meshInfos].sort((a, b) => b.size.y - a.size.y);
  const hullRef = sortedByH[0].size;
  const hullWidth = Math.min(hullRef.x, hullRef.z);
  const hullDepth = Math.max(hullRef.x, hullRef.z);

  let removedAny = false;
  for (const info of meshInfos) {
    if (info.obj === sortedByH[0].obj) continue;
    const mW = Math.min(info.size.x, info.size.z);
    const mD = Math.max(info.size.x, info.size.z);
    const isMuchWider = mW > hullWidth * 1.45 || mD > hullDepth * 1.45;
    const isFlat = info.size.y < totalHeight * 0.22;
    const nameMatch = /base|plinth|pedestal|slab|water|stand|display/i.test(info.obj.name || '');

    if ((isMuchWider && isFlat) || (nameMatch && isFlat)) {
      info.obj.visible = false;
      info.obj.castShadow = false;
      info.obj.receiveShadow = false;
      info.obj.userData.isHiddenSlab = true;
      removedAny = true;
    }
  }
  return removedAny;
}

/**
 * Detects fused bottom flat display slabs / white pedestals on AI warship GLBs
 * WITHOUT deleting any vertices or meshes. Catches both:
 *  - Wide protruding base slabs (bandW > hullMedianWidth * 1.45 in bottom 0..6%)
 *  - Flat horizontal pedestal shelves (upward-facing area > 0.05 in bottom 0..8%,
 *    catching crimson-corsair-cutter, cursed-ghost-galleon, marauder-gun-brig,
 *    and leviathan-pirate-dreadnought-boss with zero false positives on clean hulls).
 */
function detectWideBottomSlabCutoffY(srcGeo) {
  const pos = srcGeo.attributes.position;
  if (!pos || pos.count < 90) return null;

  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
    if (x < minX) minX = x; if (x > maxX) maxX = x;
    if (y < minY) minY = y; if (y > maxY) maxY = y;
    if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
  }

  const dy = maxY - minY;
  if (dy < 0.001) return null;
  const alongX = (maxX - minX) > (maxZ - minZ);

  const bandCount = 25; // 0%..50% in 2% bands
  const bandMinW = new Float32Array(bandCount).fill(Infinity);
  const bandMaxW = new Float32Array(bandCount).fill(-Infinity);
  const bandCnt = new Int32Array(bandCount);

  for (let i = 0; i < pos.count; i++) {
    const rel = (pos.getY(i) - minY) / dy;
    if (rel < 0 || rel >= 0.50) continue;
    const b = Math.min(bandCount - 1, Math.floor(rel / 0.02));
    const wVal = alongX ? pos.getZ(i) : pos.getX(i);
    if (wVal < bandMinW[b]) bandMinW[b] = wVal;
    if (wVal > bandMaxW[b]) bandMaxW[b] = wVal;
    bandCnt[b]++;
  }

  const bandW = new Float32Array(bandCount);
  for (let b = 0; b < bandCount; b++) {
    bandW[b] = bandCnt[b] > 10 ? (bandMaxW[b] - bandMinW[b]) : 0;
  }

  const hullSamples = [];
  for (let b = 9; b <= 20; b++) {
    if (bandW[b] > 0) hullSamples.push(bandW[b]);
  }
  hullSamples.sort((a, b) => a - b);
  const hullMedianWidth = hullSamples[Math.floor(hullSamples.length / 2)] || 0;
  if (hullMedianWidth <= 0.001) return null;

  let baseSlabFound = false;
  let cutRatio = 0;

  // Check 1: Wide base plinth anchored in bottom 0..6%
  let slabTopBand = -1;
  for (let b = 0; b <= 2; b++) {
    if (bandCnt[b] > 40 && bandW[b] > hullMedianWidth * 1.45) {
      baseSlabFound = true;
      slabTopBand = b;
    }
  }
  if (baseSlabFound) {
    for (let b = slabTopBand + 1; b <= 7; b++) {
      if (bandCnt[b] > 40 && bandW[b] > hullMedianWidth * 1.38) slabTopBand = b;
      else break;
    }
    cutRatio = Math.min(0.16, (slabTopBand + 1) * 0.02);
  }

  // Check 2: Flat horizontal upward-facing water-display shelf inside bottom 0..8%
  const idx = srcGeo.index;
  const triCount = idx ? Math.floor(idx.count / 3) : Math.floor(pos.count / 3);
  const getIdx = (k) => (idx ? idx.getX(k) : k);
  const horizSpanSq = Math.max(1e-4, Math.pow(Math.max(maxX - minX, maxZ - minZ), 2));
  const areaUp = new Float32Array(10);
  for (let t = 0; t < triCount; t++) {
    const i0 = getIdx(t * 3), i1 = getIdx(t * 3 + 1), i2 = getIdx(t * 3 + 2);
    const y0 = pos.getY(i0), y1 = pos.getY(i1), y2 = pos.getY(i2);
    const cy = ((y0 + y1 + y2) / 3 - minY) / dy;
    if (cy < 0 || cy >= 0.09) continue;
    const x0 = pos.getX(i0), z0 = pos.getZ(i0);
    const ax = pos.getX(i1) - x0, ay = y1 - y0, az = pos.getZ(i1) - z0;
    const bx = pos.getX(i2) - x0, by = y2 - y0, bz = pos.getZ(i2) - z0;
    const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
    const len = Math.hypot(nx, ny, nz);
    if (len < 1e-9) continue;
    if (ny / len > 0.85) {
      const bin = Math.min(9, Math.max(0, Math.floor(cy / 0.01)));
      areaUp[bin] += (0.5 * len) / horizSpanSq;
    }
  }
  let topShelfBin = -1;
  for (let b = 0; b <= 8; b++) {
    if (areaUp[b] > 0.05) topShelfBin = b;
  }
  if (topShelfBin >= 0) {
    baseSlabFound = true;
    cutRatio = Math.max(cutRatio, Math.min(0.16, (topShelfBin + 1) * 0.01 + 0.012));
  }

  return baseSlabFound ? minY + dy * cutRatio : null;
}

/**
 * Computes object-space Box3 strictly across non-hidden vertices (y >= slabHideLocalY)
 * without deleting or modifying any geometry buffers.
 */
function computeVisibleObjectBox(rootObj) {
  rootObj.updateMatrixWorld(true);
  const box = new THREE.Box3();
  const v = new THREE.Vector3();
  rootObj.traverse((obj) => {
    if (!obj.isMesh || !obj.visible || obj.userData.isHiddenSlab || !obj.geometry?.attributes?.position) return;
    const pos = obj.geometry.attributes.position;
    const hideY = obj.userData.slabHideLocalY;
    const hasHide = hideY !== null && hideY !== undefined;
    for (let i = 0; i < pos.count; i++) {
      const ly = pos.getY(i);
      if (hasHide && ly < hideY) continue;
      v.fromBufferAttribute(pos, i).applyMatrix4(obj.matrixWorld);
      box.expandByPoint(v);
    }
  });
  if (box.isEmpty()) box.setFromObject(rootObj);
  return box;
}

/**
 * Area-weighted smooth vertex normals welded across UV seams.
 */
function computeSmoothNormals(geometry) {
  const pos = geometry.attributes.position;
  if (!pos || pos.count < 3) return;
  const idx = geometry.index;
  const triCount = idx ? Math.floor(idx.count / 3) : Math.floor(pos.count / 3);
  const getIdx = (k) => (idx ? idx.getX(k) : k);

  const vKey = (i) =>
    `${Math.round(pos.getX(i) * 2000)}_${Math.round(pos.getY(i) * 2000)}_${Math.round(pos.getZ(i) * 2000)}`;

  const accum = new Map();
  const keys = new Array(pos.count);
  for (let i = 0; i < pos.count; i++) {
    const k = vKey(i);
    keys[i] = k;
    if (!accum.has(k)) accum.set(k, [0, 0, 0]);
  }

  for (let t = 0; t < triCount; t++) {
    const i0 = getIdx(t * 3), i1 = getIdx(t * 3 + 1), i2 = getIdx(t * 3 + 2);
    const ax = pos.getX(i1) - pos.getX(i0), ay = pos.getY(i1) - pos.getY(i0), az = pos.getZ(i1) - pos.getZ(i0);
    const bx = pos.getX(i2) - pos.getX(i0), by = pos.getY(i2) - pos.getY(i0), bz = pos.getZ(i2) - pos.getZ(i0);
    const nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
    for (const vi of [i0, i1, i2]) {
      const a = accum.get(keys[vi]);
      a[0] += nx; a[1] += ny; a[2] += nz;
    }
  }

  const normals = new Float32Array(pos.count * 3);
  for (let i = 0; i < pos.count; i++) {
    const a = accum.get(keys[i]);
    const len = Math.hypot(a[0], a[1], a[2]) || 1;
    normals[i * 3] = a[0] / len;
    normals[i * 3 + 1] = a[1] / len;
    normals[i * 3 + 2] = a[2] / len;
  }
  geometry.setAttribute('normal', new THREE.BufferAttribute(normals, 3));
}

function detectForwardRotationY(rawRoot, overrideRotY = null) {
  if (overrideRotY !== null && overrideRotY !== undefined) return overrideRotY;

  rawRoot.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(rawRoot);
  const size = box.getSize(new THREE.Vector3());
  const alongX = size.x > size.z;
  const lenMin = alongX ? box.min.x : box.min.z;
  const lenSpan = alongX ? size.x : size.z;
  const yCut = box.min.y + size.y * 0.42;

  let negW = 0, negC = 0, posW = 0, posC = 0;
  const v = new THREE.Vector3();

  rawRoot.traverse((obj) => {
    if (!obj.isMesh || !obj.geometry?.attributes?.position) return;
    const p = obj.geometry.attributes.position;
    for (let i = 0; i < p.count; i += 2) {
      v.fromBufferAttribute(p, i).applyMatrix4(obj.matrixWorld);
      if (v.y > yCut) continue;
      const l = alongX ? v.x : v.z;
      const w = Math.abs(alongX ? v.z - (box.min.z + size.z * 0.5) : v.x - (box.min.x + size.x * 0.5));
      const t = (l - lenMin) / Math.max(lenSpan, 0.001);
      if (t < 0.25) { negW += w; negC++; }
      else if (t > 0.75) { posW += w; posC++; }
    }
  });

  const bowIsPos = (posW / Math.max(1, posC)) <= (negW / Math.max(1, negC));
  if (alongX) return bowIsPos ? -Math.PI / 2 : Math.PI / 2;
  return bowIsPos ? 0 : Math.PI;
}

/**
 * Computes spatial + texture-luminance vertex wind weights for ALL player and
 * enemy ships (even merged single-mesh AI GLBs with generic node names!):
 *  - aSailWeight: 0 below gun deck (relY <= 0.34), pinned near 0 along spar/yardarm
 *                 bands above deck, peaking across sailcloth bellies & lower edges.
 *  - aRigWeight:  0 below gun deck (relY <= 0.34), smoothly ramping upward so
 *                 rigging ropes, shrouds, topmasts & pennants whip in storm gusts.
 */
function addSpatialWindAttributes(geometry, origMat) {
  const pos = geometry.attributes.position;
  const uv = geometry.attributes.uv;
  const count = pos.count;
  const sailArr = new Float32Array(count);
  const rigArr = new Float32Array(count);

  if (!pos || count === 0) {
    geometry.setAttribute('aSailPin', new THREE.BufferAttribute(sailArr, 1));
    geometry.setAttribute('aRigWeight', new THREE.BufferAttribute(rigArr, 1));
    return;
  }

  let minY = Infinity, maxY = -Infinity;
  for (let i = 0; i < count; i++) {
    const y = pos.getY(i);
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
  }
  const dy = Math.max(maxY - minY, 0.001);
  const deckCutoff = 0.34;

  // Sample baked diffuse map once on a small 128x128 canvas to boost true sailcloth
  let texPixels = null;
  const texW = 128, texH = 128;
  const img = origMat?.map?.image;
  if (img && uv && typeof document !== 'undefined') {
    try {
      const c = document.createElement('canvas');
      c.width = texW;
      c.height = texH;
      const ctx = c.getContext('2d', { willReadFrequently: true });
      ctx.drawImage(img, 0, 0, texW, texH);
      texPixels = ctx.getImageData(0, 0, texW, texH).data;
    } catch {
      texPixels = null;
    }
  }

  for (let i = 0; i < count; i++) {
    const relY = (pos.getY(i) - minY) / dy;
    // Hull Lock: keep keels, lower hull planks, gun deck & cannons 100% rigid
    if (relY <= deckCutoff) continue;

    const above = Math.min(1, (relY - deckCutoff) / (1.0 - deckCutoff));

    // Smooth lateral sway & harmonic whip weight for rigging, ropes, shrouds & topmasts
    rigArr[i] = Math.pow(above, 1.35);

    // Luminance/color detection boosts actual cloth sails while keeping dark pirate sails moving too!
    let clothBoost = 0.72;
    if (texPixels && uv) {
      const u = ((uv.getX(i) % 1) + 1) % 1;
      const v = ((uv.getY(i) % 1) + 1) % 1;
      const px = Math.min(texW - 1, Math.floor(u * texW));
      const py = Math.min(texH - 1, Math.floor((1 - v) * texH));
      const p4 = (py * texW + px) * 4;
      const r = texPixels[p4] / 255;
      const g = texPixels[p4 + 1] / 255;
      const b = texPixels[p4 + 2] / 255;
      const lum = 0.2126 * r + 0.7152 * g + 0.0722 * b;
      const mx = Math.max(r, g, b);
      const mn = Math.min(r, g, b);
      const sat = (mx - mn) / Math.max(mx, 0.001);
      const isLightCloth = lum > 0.30 && sat < 0.38;
      const isBannerSail = r > 0.36 && r > g * 1.35;
      clothBoost = isLightCloth || isBannerSail ? 1.0 : 0.45;
    }

    // Pin horizontal yardarm/spar heights via sin(localNorm * yardarmFreq)
    const yardarmBand = Math.abs(Math.sin(above * Math.PI * 3.0));
    const sparPin = Math.pow(yardarmBand, 0.75);
    // Softly ramp in above deck rail and taper gently at very tip of mainmast pennant
    const vertEnv = Math.min(1, above / 0.14) * (relY > 0.94 ? Math.max(0.25, (1.0 - relY) / 0.06) : 1.0);

    sailArr[i] = Math.max(0, Math.min(1, clothBoost * sparPin * vertEnv));
  }

  geometry.setAttribute('aSailPin', new THREE.BufferAttribute(sailArr, 1));
  geometry.setAttribute('aRigWeight', new THREE.BufferAttribute(rigArr, 1));
}

/**
 * Full AAA WebGPU/TSL Ship Material Enhancer:
 *  - Strictly preserves original baked map (sRGB), normalMap, roughnessMap & aoMap
 *  - Multiplicative storm weathering (0.86, 0.89, 0.94 on wood; storm canvas on bright sails)
 *  - Triplanar wood-plank grooves, timber grain & cross-hatched woven canvas micro-normals
 *  - Rain-streak specular roughness variation (0.16..0.28 hull, ~0.55 damp sailcloth)
 *  - Live physics-driven wind-billowing sails (`positionNode` pinned at yardarms!)
 */
function createAAAShipMaterial(origMat, sailTheme, uWindTime, uShipSpeed, bowLocalDir, slabHideLocalY = null) {
  const baseMap = origMat?.map ?? null;
  if (baseMap && baseMap.colorSpace !== THREE.SRGBColorSpace) {
    baseMap.colorSpace = THREE.SRGBColorSpace;
    baseMap.needsUpdate = true;
  }
  if (origMat?.emissiveMap && origMat.emissiveMap.colorSpace !== THREE.SRGBColorSpace) {
    origMat.emissiveMap.colorSpace = THREE.SRGBColorSpace;
    origMat.emissiveMap.needsUpdate = true;
  }

  const sailTintHex =
    sailTheme === 'crimson'
      ? 0x5e1919
      : sailTheme === 'ghost'
        ? 0x242930
        : sailTheme === 'boss'
          ? 0x421515
          : 0x5a6470;
  const sailTargetMult = color(sailTintHex);

  const mat = new THREE.MeshStandardNodeMaterial({
    color: 0xffffff,
    map: baseMap,
    normalMap: origMat?.normalMap ?? null,
    roughnessMap: origMat?.roughnessMap ?? null,
    aoMap: origMat?.aoMap ?? null,
    roughness: 0.24,
    metalness: 0.16,
    envMapIntensity: 1.85,
    side: THREE.DoubleSide,
    alphaTest: slabHideLocalY !== null ? 0.5 : 0.0,
  });

  // Hide fused flat white display-slab pixels completely (no color, no reflection, no shadows)
  // while keeping EVERY vertex/triangle intact in the buffer!
  if (slabHideLocalY !== null) {
    mat.opacityNode = positionLocal.y.lessThan(float(slabHideLocalY)).select(float(0.0), float(1.0));
  }

  // Preserve original baked texture pixels 100% — ONLY multiplicative weathering!
  const rawTex = baseMap ? texture(baseMap).rgb : color(0xc8c8c8);
  const lum = dot(rawTex, vec3(0.2126, 0.7152, 0.0722));
  const maxC = max(max(rawTex.r, rawTex.g), rawTex.b);
  const minC = clamp(min(min(rawTex.r, rawTex.g), rawTex.b), 0.0, 1.0);
  const sat = maxC.sub(minC).div(max(maxC, float(0.001)));

  // Detect bright low-saturation white/cream sails AND saturated crimson/burgundy pirate sails
  // so red-sailed cutters/gun-brigs get matte damp canvas instead of glossy timber reflections!
  const isPaleSail = smoothstep(float(0.36), float(0.62), lum).mul(
    float(1.0).sub(smoothstep(float(0.20), float(0.42), sat))
  );
  const isCrimsonSail = smoothstep(float(0.05), float(0.18), rawTex.r)
    .mul(smoothstep(float(0.03), float(0.10), rawTex.r.sub(max(rawTex.g, rawTex.b).mul(1.20))));
  const isSail = max(isPaleSail, isCrimsonSail);

  // Triplanar weights in object/world space for seamless wood planks & woven cloth across curved hulls
  const absN = abs(normalLocal);
  const triW = pow(max(absN, vec3(0.001)), vec3(3.0));
  const triSum = max(triW.x.add(triW.y).add(triW.z), float(0.001));
  const wX = triW.x.div(triSum);
  const wY = triW.y.div(triSum);
  const wZ = triW.z.div(triSum);

  // ── Wood-Plank Grooves & Timber Grain (Hull / Deck / Masts) ──
  const plankFreq = float(64.0);
  const plankGroove = pow(abs(sin(positionLocal.y.mul(plankFreq))), float(0.35));
  const grainRaw = mx_noise_float(vec3(positionLocal.x.mul(22.0), positionLocal.y.mul(6.0), positionLocal.z.mul(28.0)));
  const rainStreak = mx_noise_float(vec3(positionLocal.x.mul(8.5), positionLocal.y.mul(2.2), positionLocal.z.mul(8.5)))
    .mul(0.5).add(0.5);

  // ── Cross-Hatched Heavy Woven Canvas (Sails & Rigging) ──
  const weaveU = sin(positionLocal.x.add(positionLocal.z).mul(95.0)).mul(0.5).add(0.5);
  const weaveV = sin(positionLocal.y.mul(95.0)).mul(0.5).add(0.5);
  const clothWeave = weaveU.mul(0.5).add(weaveV.mul(0.5));
  const sailGrime = mx_noise_float(vec2(positionLocal.z.mul(9.0), positionLocal.y.mul(9.0))).mul(0.5).add(0.5);

  // Multiplicative storm weathering preserving all original planks, emblems, ropes & carvings
  const woodAlbedos = rawTex
    .mul(vec3(0.86, 0.89, 0.94))
    .mul(float(0.86).add(plankGroove.mul(0.14)).add(grainRaw.mul(0.08)));
  const sailAlbedos = rawTex
    .mul(mix(vec3(1.0), sailTargetMult.mul(1.22), float(0.58)))
    .mul(float(0.88).add(clothWeave.mul(0.12)).sub(sailGrime.mul(0.08)));

  mat.colorNode = mix(woodAlbedos, sailAlbedos, isSail);

  // Rain-streak specular roughness variation: 0.16..0.28 hull timber, ~0.55 damp canvas
  const hullRough = mix(float(0.16), float(0.28), rainStreak.mul(0.62).add(plankGroove.mul(0.38)));
  const sailRough = mix(float(0.48), float(0.62), clothWeave.mul(0.6).add(sailGrime.mul(0.4)));
  mat.roughnessNode = mix(hullRough, sailRough, isSail);
  mat.metalnessNode = mix(float(0.20), float(0.04), isSail);

  // Additive triplanar procedural micro-normals in local space -> transformNormalToView (zero double-rotation!)
  const gX = mx_noise_float(vec3(positionLocal.x.mul(22.0).add(0.14), positionLocal.y.mul(6.0), positionLocal.z.mul(28.0))).sub(grainRaw);
  const gZ = mx_noise_float(vec3(positionLocal.x.mul(22.0), positionLocal.y.mul(6.0), positionLocal.z.mul(28.0).add(0.14))).sub(grainRaw);
  const plankEdge = cos(positionLocal.y.mul(plankFreq)).mul(0.075);
  const woodBump = vec3(gX.mul(0.11).mul(wY.add(wZ)), plankEdge, gZ.mul(0.11).mul(wX.add(wY)));
  const canvasBump = vec3(weaveU.sub(0.5).mul(0.09), weaveV.sub(0.5).mul(0.09), float(0.0));
  mat.normalNode = transformNormalToView(normalize(normalLocal.add(mix(woodBump, canvasBump, isSail))));

  if (sailTheme === 'ghost') {
    mat.emissiveNode = color(0x0d4228).mul(float(0.22).add(isSail.mul(0.20)));
  } else if (sailTheme === 'boss') {
    mat.emissiveNode = color(0x2e0b08).mul(float(0.18).add(isSail.mul(0.12)));
  }

  // ── Live Spatial + Color Wind Physics (Sails Billow + Rigging/Ropes/Masts Sway!) ──
  // Raw GLB length ≈ 1.0 (scaled 26–54x): 0.045..0.095 raw ≈ 1.6m–4.0m crisp cloth billowing!
  const pin = attribute('aSailPin', 'float');
  const rigW = attribute('aRigWeight', 'float');
  const speedBoost = float(1.0).add(clamp(abs(uShipSpeed).div(float(14.0)), float(0.0), float(1.0)).mul(0.85));

  // Heavy forward storm-wind gusts, rolling vertical cloth waves & trailing-edge luffing
  const gust = sin(uWindTime.mul(1.75).add(positionLocal.z.mul(5.2))).mul(0.5).add(0.5);
  const clothWave = sin(uWindTime.mul(4.8).add(positionLocal.y.mul(16.0)).add(positionLocal.x.mul(12.0))).mul(0.016);
  const luffFlutter = cos(uWindTime.mul(9.2).add(positionLocal.z.mul(22.0)).sub(positionLocal.y.mul(10.0))).mul(0.009);
  const forwardPush = float(0.028).add(gust.mul(0.036)).add(clothWave).add(luffFlutter).mul(speedBoost).mul(pin);

  // Subtle realistic lateral sway & harmonic whip on upper masts, shrouds, ropes & pennants
  const sideAxis = vec3(-bowLocalDir.z, 0.0, bowLocalDir.x);
  const rigGust = sin(uWindTime.mul(1.45).add(positionLocal.y.mul(3.5))).mul(0.016)
    .add(sin(uWindTime.mul(3.9).add(positionLocal.x.mul(14.0)).add(positionLocal.z.mul(11.0))).mul(0.0075));
  const rigWhip = rigGust.mul(speedBoost).mul(rigW);

  const uBow = vec3(bowLocalDir.x, bowLocalDir.y, bowLocalDir.z);
  mat.positionNode = positionLocal.add(uBow.mul(forwardPush)).add(sideAxis.mul(rigWhip));

  return mat;
}

function buildAnchorsForBox(hullBox, cannonsPerSide, hasBowChasers = true, shipDef = null) {
  const size = hullBox.getSize(new THREE.Vector3());
  const halfX = Math.max(2.2, size.x * 0.44);
  const deckY = Math.max(2.2, hullBox.min.y + size.y * 0.19);
  const bowZ = hullBox.max.z;
  const sternZ = hullBox.min.z;

  const portTips = [];
  const starboardTips = [];
  const bowTips = [];

  const gunSpanStart = sternZ + size.z * 0.24;
  const gunSpanEnd = bowZ - size.z * 0.26;
  const count = Math.max(1, cannonsPerSide);
  for (let i = 0; i < count; i++) {
    const t = count === 1 ? 0.5 : i / (count - 1);
    const z = gunSpanStart + (gunSpanEnd - gunSpanStart) * t;
    const arch = 0.88 + 0.14 * Math.sin(t * Math.PI);
    const xOut = halfX * arch + 0.25;
    const yOff = deckY + (1 - t) * size.y * 0.025;
    portTips.push(new THREE.Vector3(xOut, yOff, z));
    starboardTips.push(new THREE.Vector3(-xOut, yOff, z));
  }

  if (hasBowChasers) {
    const chaserZ = bowZ - size.z * 0.18;
    const chaserY = deckY + size.y * 0.05;
    const chaserX = Math.max(0.95, halfX * 0.26);
    bowTips.push(
      new THREE.Vector3(-chaserX, chaserY, chaserZ),
      new THREE.Vector3(chaserX, chaserY, chaserZ)
    );
  }

  const baseInt = shipDef?.lanternIntensity ?? 17;
  const lanternMounts = [
    { name: 'BowLantern', mountPos: new THREE.Vector3(0, Math.max(4.8, hullBox.min.y + size.y * 0.26), bowZ - size.z * 0.20), chainLen: 0.65, baseIntensity: baseInt * 0.9, phase: 0.4, bulbRadius: 0.24 },
    { name: 'MidDeckLantern', mountPos: new THREE.Vector3(halfX * 0.58, Math.max(6.4, hullBox.min.y + size.y * 0.35), (bowZ + sternZ) * 0.5), chainLen: 0.65, baseIntensity: baseInt, phase: 2.1, bulbRadius: 0.26 },
    { name: 'SternCabinLantern', mountPos: new THREE.Vector3(0, Math.max(8.8, hullBox.min.y + size.y * 0.44), sternZ + size.z * 0.14), chainLen: 0.72, baseIntensity: Math.min(20, baseInt * 1.05), phase: 4.3, bulbRadius: 0.30 },
  ];

  return { portTips, starboardTips, bowTips, lanternMounts };
}

function attachShipLanterns(hullTiltGroup, lanternMounts, options = {}) {
  const {
    isPlayer = true,
    lanternColors = [0xff841f],
    lanternHDRs = [[3.5, 1.4, 0.35]],
    lanternProto = null,
  } = options;

  const chainGeo = lanternProto ? null : new THREE.CylinderGeometry(0.035, 0.035, 1, 6);
  const ironMat = lanternProto ? null : new THREE.MeshStandardMaterial({ color: 0x16181c, roughness: 0.26, metalness: 0.85, envMapIntensity: 1.4 });
  const bulbGeo = lanternProto ? null : new THREE.SphereGeometry(1, 10, 10);
  const capGeo = lanternProto ? null : new THREE.ConeGeometry(1.18, 0.95, 6);

  return lanternMounts.map((cfg, idx) => {
    const colorHex = lanternColors[idx % lanternColors.length];
    const hdrColor = lanternHDRs[idx % lanternHDRs.length];

    const pendulumPivot = new THREE.Group();
    pendulumPivot.name = cfg.name;
    pendulumPivot.position.copy(cfg.mountPos);

    const lanternBody = new THREE.Group();
    let light = null;
    let bulb = null;
    let bulbMat = null;
    let emissiveMats = [];

    const glbLantern = lanternProto
      ? createLanternInstance(lanternProto, {
          height: cfg.bulbRadius * (isPlayer ? 4.8 : 5.6),
          hangFromTop: true,
          colorHex,
          hdrColor,
          emissiveIntensity: isPlayer ? 0.85 : 0.90,
          envMapIntensity: 1.35,
        })
      : null;

    if (glbLantern) {
      lanternBody.position.y = glbLantern.centerY;
      pendulumPivot.add(glbLantern.group);
      pendulumPivot.add(lanternBody);
      if (isPlayer) {
        light = new THREE.PointLight(colorHex, Math.min(20, Math.max(14, cfg.baseIntensity)), 24, 2);
        lanternBody.add(light);
      }
      bulbMat = glbLantern.primaryEmissiveMat;
      emissiveMats = glbLantern.emissiveMats;
    } else {
      const chain = new THREE.Mesh(chainGeo, ironMat);
      chain.scale.y = cfg.chainLen;
      chain.position.y = -cfg.chainLen * 0.5;
      pendulumPivot.add(chain);

      lanternBody.position.y = -cfg.chainLen;
      pendulumPivot.add(lanternBody);

      if (isPlayer) {
        light = new THREE.PointLight(colorHex, Math.min(20, Math.max(14, cfg.baseIntensity)), 24, 2);
        lanternBody.add(light);
      }

      bulbMat = new THREE.MeshStandardMaterial({
        color: colorHex,
        emissive: new THREE.Color(hdrColor[0], hdrColor[1], hdrColor[2]),
        emissiveIntensity: 0.72,
        roughness: 0.2,
        metalness: 0.0,
      });
      bulb = new THREE.Mesh(bulbGeo, bulbMat);
      bulb.scale.setScalar(cfg.bulbRadius * (isPlayer ? 1.0 : 1.25));
      lanternBody.add(bulb);

      const cap = new THREE.Mesh(capGeo, ironMat);
      cap.scale.setScalar(cfg.bulbRadius);
      cap.position.y = cfg.bulbRadius * 1.05;
      lanternBody.add(cap);
    }

    hullTiltGroup.add(pendulumPivot);

    return {
      ...cfg,
      colorHex,
      pendulumPivot,
      lanternBody,
      light,
      bulb,
      bulbMat,
      emissiveMats,
      hdrColor,
      swayX: 0, swayZ: 0, velX: 0, velZ: 0,
      worldPos: new THREE.Vector3(),
    };
  });
}

/**
 * Loads, strips embedded white lights, clips AI display plinths, smooths vertex
 * normals, applies AAA TSL wood/canvas micro-normals + multiplicative storm
 * weathering + physics-driven wind-billowing sails, submerges keels below y=0,
 * and mounts distinct ship-specific pendulum lanterns.
 */
export async function loadEnhancedShip(shipDef, options = {}) {
  const {
    isPlayer = true,
    sailTheme = isPlayer ? 'player' : shipDef.sailTheme || 'crimson',
  } = options;

  const lanternColors = shipDef.lanternColors || [shipDef.lanternColor ?? 0xff841f];
  const lanternHDRs = shipDef.lanternHDRs || [shipDef.lanternHDR ?? [3.5, 1.4, 0.35]];

  const [{ gltf, usedFallback }, lanternProto] = await Promise.all([
    loadRawGltf(shipDef.modelUrl),
    loadLanternPrototype(),
  ]);
  const modelRoot = gltf.scene.clone(true);

  // Strip embedded KHR_lights_punctual directional lights (blinding 4x intensity=10 sun units!)
  const embeddedLightsOrCams = [];
  modelRoot.traverse((obj) => {
    if (obj.isLight || obj.isCamera) embeddedLightsOrCams.push(obj);
  });
  for (const node of embeddedLightsOrCams) {
    if (node.parent) node.parent.remove(node);
  }

  // MANDATORY PRE-BOUNDS PASS 1: Hide/remove flat display-slab child meshes before measuring
  let clippedPedestal = removeFlatSlabChildMeshes(modelRoot);

  // Hide ghost/water/ribbon VFX nodes without deleting them from the scene graph
  modelRoot.traverse((obj) => {
    if (!obj.isMesh) return;
    const objName = (obj.name || '').toLowerCase();
    const origMatCheck = Array.isArray(obj.material) ? obj.material[0] : obj.material;
    const matName = (origMatCheck?.name || '').toLowerCase();
    if (/ghost|trail|ribbon|aura|spirit|vfx|effect|water|plinth|pedestal|slab/i.test(objName) || /ghost|trail|ribbon|aura|spirit|vfx|effect|water/i.test(matName)) {
      obj.visible = false;
      obj.castShadow = false;
      obj.receiveShadow = false;
      obj.userData.isHiddenSlab = true;
    }
  });

  const uWindTime = uniform(0);
  const uShipSpeed = uniform(0);

  // PASS 2: Detect fused flat white slabs WITHOUT deleting vertices — hide per-pixel with zero shadows/reflections!
  let primaryHull = null;
  const pendingMaterialJobs = [];
  modelRoot.traverse((obj) => {
    if (!obj.isMesh || obj.userData.isHiddenSlab) return;
    obj.castShadow = true;
    obj.receiveShadow = true;

    const geo = obj.geometry.clone();
    geo.computeBoundingBox();
    geo.computeBoundingSphere();

    let slabHideLocalY = null;
    if (!usedFallback && shipDef.modelUrl !== './ship.glb') {
      slabHideLocalY = detectWideBottomSlabCutoffY(geo);
      if (slabHideLocalY !== null) clippedPedestal = true;
    }
    obj.userData.slabHideLocalY = slabHideLocalY;

    if (!geo.attributes.normal) {
      computeSmoothNormals(geo);
    }

    const origMat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
    addSpatialWindAttributes(geo, origMat);
    obj.geometry = geo;

    if (!primaryHull) primaryHull = obj;
    pendingMaterialJobs.push({ obj, origMat, slabHideLocalY });
  });

  // Now compute orientation, bowLocalDir, and scale strictly from non-slab bounds!
  // Never inherit an archetype's hardcoded rotationOffsetY onto a fallback hull!
  modelRoot.updateMatrixWorld(true);
  const rotY = detectForwardRotationY(modelRoot, usedFallback ? null : shipDef.rotationOffsetY);
  const bowLocalDir = new THREE.Vector3(0, 0, 1).applyAxisAngle(new THREE.Vector3(0, 1, 0), -rotY).normalize();

  for (const job of pendingMaterialJobs) {
    job.obj.material = createAAAShipMaterial(
      job.origMat,
      sailTheme,
      uWindTime,
      uShipSpeed,
      bowLocalDir,
      job.slabHideLocalY
    );
  }

  modelRoot.updateMatrixWorld(true);
  const rawBox = computeVisibleObjectBox(modelRoot);
  const rawSize = rawBox.getSize(new THREE.Vector3());
  const horizLength = Math.max(rawSize.x, rawSize.z);
  const targetLen = shipDef.length || 34;
  const scaleFactor = targetLen / Math.max(horizLength, 0.001);

  const orientContainer = new THREE.Group();
  orientContainer.name = 'ShipOrientWrapper';
  modelRoot.scale.setScalar(scaleFactor);
  modelRoot.updateMatrixWorld(true);

  const scaledBox = computeVisibleObjectBox(modelRoot);
  const scaledCenter = scaledBox.getCenter(new THREE.Vector3());
  const scaledSize = scaledBox.getSize(new THREE.Vector3());

  // Compute single reliable waterline offset: bottom 10% keel submerged below y = 0,
  // 90% (full wooden hull, gunports, deck & railings) sitting cleanly ABOVE water!
  const finalBox = scaledBox;
  const hullHeight = finalBox.max.y - finalBox.min.y;
  modelRoot.userData.seatOffsetY = -finalBox.min.y - (hullHeight * 0.10);
  modelRoot.userData.hullHeight = hullHeight;
  modelRoot.position.set(
    -scaledCenter.x,
    modelRoot.userData.seatOffsetY,
    -scaledCenter.z
  );
  orientContainer.add(modelRoot);
  orientContainer.rotation.y = rotY;
  orientContainer.updateMatrixWorld(true);

  const normalizedBox = computeVisibleObjectBox(orientContainer);
  const normalizedSize = normalizedBox.getSize(new THREE.Vector3());

  const { portTips, starboardTips, bowTips, lanternMounts } = buildAnchorsForBox(
    normalizedBox,
    shipDef.cannonsPerSide || 3,
    isPlayer,
    shipDef
  );

  const hullTiltGroup = new THREE.Group();
  hullTiltGroup.name = `Hull_${shipDef.id}`;
  hullTiltGroup.userData.seatOffsetY = modelRoot.userData.seatOffsetY;
  hullTiltGroup.userData.hullHeight = modelRoot.userData.hullHeight;
  hullTiltGroup.add(orientContainer);

  const lanterns = attachShipLanterns(hullTiltGroup, lanternMounts, {
    isPlayer,
    lanternColors,
    lanternHDRs,
    lanternProto,
  });

  hullTiltGroup.updateMatrixWorld(true);
  const hullShape = extractHullShape(hullTiltGroup, normalizedBox);

  const dispose = () => {
    hullTiltGroup.traverse((obj) => {
      if (obj.isMesh) {
        if (obj.geometry && !obj.userData?.sharedAssetGeo) obj.geometry.dispose();
        const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
        for (const m of mats) {
          if (m && m.dispose) m.dispose();
        }
      }
    });
  };

  return {
    hullGroup: hullTiltGroup,
    hullMesh: primaryHull,
    hullLocalBox: normalizedBox,
    capsule: hullShape.capsule,
    hullMask: hullShape.hullMask,
    clippedPedestal,
    usedFallback,
    seatOffsetY: modelRoot.userData.seatOffsetY,
    hullHeight: modelRoot.userData.hullHeight,
    dimensions: {
      length: normalizedSize.z,
      beam: normalizedSize.x,
      height: normalizedSize.y,
    },
    muzzleData: {
      portTips,
      starboardTips,
      bowTips,
    },
    lanterns,
    lanternColors,
    uWindTime,
    uShipSpeed,
    dispose,
  };
}
