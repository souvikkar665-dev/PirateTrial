import * as THREE from 'three/webgpu';
import {
  clamp,
  color,
  dot,
  float,
  max,
  min,
  mix,
  mx_noise_float,
  normalize,
  normalWorld,
  positionLocal,
  positionWorld,
  smoothstep,
  texture,
  transformNormalToView,
  vec2,
  vec3,
} from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';

const _gltfCache = new Map();
let _loader = null;

function getLoader() {
  if (!_loader) {
    _loader = new GLTFLoader();
    const draco = new DRACOLoader();
    draco.setDecoderPath('https://www.gstatic.com/draco/versioned/decoders/1.5.7/');
    _loader.setDRACOLoader(draco);
  }
  return _loader;
}

/**
 * Loads and caches raw GLB scene prototypes so Shipyard switching & enemy
 * spawns never re-fetch or re-parse the same binary.
 */
async function loadRawGltf(url) {
  const encodedUrl = encodeURI(url);
  if (!_gltfCache.has(encodedUrl)) {
    _gltfCache.set(encodedUrl, getLoader().loadAsync(encodedUrl));
  }
  return _gltfCache.get(encodedUrl);
}

/**
 * Detects flat rectangular water-display pedestals fused onto the bottom of
 * Image-to-3D AI warship GLBs by scanning the lower 16% of vertex height in 2%
 * slices for a sharp step drop in horizontal footprint (width or length).
 */
function detectPedestalCutoffY(geometry, minClipRatio = 0) {
  const pos = geometry.attributes.position;
  if (!pos || pos.count < 60) return null;

  let minX = Infinity, maxX = -Infinity;
  let minY = Infinity, maxY = -Infinity;
  let minZ = Infinity, maxZ = -Infinity;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const y = pos.getY(i);
    const z = pos.getZ(i);
    if (x < minX) minX = x;
    if (x > maxX) maxX = x;
    if (y < minY) minY = y;
    if (y > maxY) maxY = y;
    if (z < minZ) minZ = z;
    if (z > maxZ) maxZ = z;
  }

  const dy = maxY - minY;
  if (dy < 0.001) return null;
  const alongX = maxX - minX > maxZ - minZ;

  // Compute 8 horizontal slices from 0% to 16% height
  const bands = 8;
  const maxW = new Float32Array(bands);
  const maxL = new Float32Array(bands);
  const cnt = new Int32Array(bands);

  for (let i = 0; i < pos.count; i++) {
    const y = pos.getY(i);
    const rel = (y - minY) / dy;
    if (rel >= 0.16) continue;
    const b = Math.min(bands - 1, Math.max(0, Math.floor(rel / 0.02)));
    const w = Math.abs(alongX ? pos.getZ(i) : pos.getX(i));
    const l = Math.abs(alongX ? pos.getX(i) : pos.getZ(i));
    if (w > maxW[b]) maxW[b] = w;
    if (l > maxL[b]) maxL[b] = l;
    cnt[b]++;
  }

  // Detect sharp step reduction from wide base slab to tapered ship hull
  let detectedRatio = 0;
  for (let b = 1; b < bands; b++) {
    const prevW = maxW[b - 1];
    const prevL = maxL[b - 1];
    if (prevW < 0.01 || prevL < 0.01) continue;
    const dropW = (prevW - maxW[b]) / prevW;
    const dropL = (prevL - maxL[b]) / prevL;
    if (cnt[b - 1] > 180 && (dropL > 0.095 || dropW > 0.22)) {
      detectedRatio = Math.max(detectedRatio, (b + 0.55) * 0.02);
    }
  }

  // Also trigger if bottom slice spans nearly 100% of total ship length/width AND caller passed a hint
  const fullL = alongX ? (maxX - minX) * 0.5 : (maxZ - minZ) * 0.5;
  const hasWideBase =
    (maxL[0] > fullL * 0.90 || maxL[1] > fullL * 0.90) &&
    cnt[0] + cnt[1] > pos.count * 0.10;

  if (hasWideBase) {
    detectedRatio = Math.max(detectedRatio, minClipRatio || 0.085);
  } else if (minClipRatio > 0 && maxL[0] > fullL * 0.85) {
    detectedRatio = Math.max(detectedRatio, minClipRatio);
  }

  if (detectedRatio <= 0) return null;
  // Cap maximum slice cleanly at 14% height
  return minY + dy * Math.min(detectedRatio, 0.14);
}

/**
 * Discards triangles sitting on or below a detected water-pedestal plinth Y
 * plane, returning a clean clipped BufferGeometry with recomputed bounds.
 */
function clipGeometryBelowY(srcGeo, cutoffY) {
  const pos = srcGeo.attributes.position;
  const nrm = srcGeo.attributes.normal;
  const uv = srcGeo.attributes.uv;
  const col = srcGeo.attributes.color;
  const idx = srcGeo.index;

  const triCount = idx ? Math.floor(idx.count / 3) : Math.floor(pos.count / 3);
  const keepIndices = [];

  const getIdx = (k) => (idx ? idx.getX(k) : k);
  for (let t = 0; t < triCount; t++) {
    const i0 = getIdx(t * 3);
    const i1 = getIdx(t * 3 + 1);
    const i2 = getIdx(t * 3 + 2);
    const y0 = pos.getY(i0);
    const y1 = pos.getY(i1);
    const y2 = pos.getY(i2);
    // Discard any triangle dipping into the pedestal slab so no ragged bottom skirt remains
    const minTriY = Math.min(y0, y1, y2);
    const avgTriY = (y0 + y1 + y2) / 3;
    if (avgTriY < cutoffY || minTriY < cutoffY - 0.015) continue;
    keepIndices.push(i0, i1, i2);
  }

  if (keepIndices.length < 90) {
    return srcGeo;
  }

  const out = new THREE.BufferGeometry();
  out.setAttribute('position', pos.clone());
  if (nrm) out.setAttribute('normal', nrm.clone());
  if (uv) out.setAttribute('uv', uv.clone());
  if (col) out.setAttribute('color', col.clone());
  out.setIndex(keepIndices);
  out.computeBoundingBox();
  out.computeBoundingSphere();
  if (!nrm) out.computeVertexNormals();
  return out;
}

/**
 * Automatically determines whether the ship model faces +X, -X, +Z, or -Z by
 * finding the longer horizontal axis and comparing lower-mid hull width at both
 * ends (bow tapers narrower than stern).
 */
function detectForwardRotationY(rawRoot, overrideRotY = null) {
  if (overrideRotY !== null && overrideRotY !== undefined) {
    return overrideRotY;
  }

  rawRoot.updateMatrixWorld(true);
  const box = new THREE.Box3().setFromObject(rawRoot);
  const size = box.getSize(new THREE.Vector3());
  const alongX = size.x > size.z;
  const lenMin = alongX ? box.min.x : box.min.z;
  const lenSpan = alongX ? size.x : size.z;
  const yCut = box.min.y + size.y * 0.42;

  let negW = 0, negC = 0;
  let posW = 0, posC = 0;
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
      if (t < 0.25) {
        negW += w;
        negC++;
      } else if (t > 0.75) {
        posW += w;
        posC++;
      }
    }
  });

  const negAvg = negW / Math.max(1, negC);
  const posAvg = posW / Math.max(1, posC);
  const bowIsPos = posAvg <= negAvg;

  if (alongX) {
    // Rotate +X -> +Z by -PI/2; rotate -X -> +Z by +PI/2
    return bowIsPos ? -Math.PI / 2 : Math.PI / 2;
  }
  // Along Z: rotate -Z -> +Z by PI
  return bowIsPos ? 0 : Math.PI;
}

/**
 * Builds the unified 85%–95% UE5 storm-drenched TSL material for any AI ship:
 *  - High-frequency wood-plank streaks & woven-canvas micro-normals
 *  - Automatic storm-weathering of overly bright cream/white AI sails:
 *      player  -> storm-stained slate canvas (#5a6470)
 *      crimson -> blood-crimson sails (#5e1919)
 *      ghost   -> shredded charcoal-teal (#242930)
 *      boss    -> charred ember-black/crimson (#381414)
 *  - Rain-drenched glossy specular roughness variation (0.16–0.28)
 */
/**
 * Computes area-weighted smooth vertex normals by welding coincident spatial
 * positions (fixes flat faceted origami look on AI GLBs lacking NORMAL attrs).
 */
function computeSmoothNormals(geometry) {
  const pos = geometry.attributes.position;
  if (!pos || pos.count < 3) return;
  const idx = geometry.index;
  const triCount = idx ? Math.floor(idx.count / 3) : Math.floor(pos.count / 3);
  const getIdx = (k) => (idx ? idx.getX(k) : k);

  // Quantize spatial positions so UV seams share averaged smooth normals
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
    const i0 = getIdx(t * 3);
    const i1 = getIdx(t * 3 + 1);
    const i2 = getIdx(t * 3 + 2);
    const ax = pos.getX(i1) - pos.getX(i0);
    const ay = pos.getY(i1) - pos.getY(i0);
    const az = pos.getZ(i1) - pos.getZ(i0);
    const bx = pos.getX(i2) - pos.getX(i0);
    const by = pos.getY(i2) - pos.getY(i0);
    const bz = pos.getZ(i2) - pos.getZ(i0);
    // Cross product magnitude scales naturally with triangle area
    const nx = ay * bz - az * by;
    const ny = az * bx - ax * bz;
    const nz = ax * by - ay * bx;
    for (const vi of [i0, i1, i2]) {
      const a = accum.get(keys[vi]);
      a[0] += nx;
      a[1] += ny;
      a[2] += nz;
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

function createStormShipMaterial(origMat, sailTheme = 'player') {
  const baseMap = origMat?.map ?? null;
  const baseColor = origMat?.color ? origMat.color.clone() : new THREE.Color(0xc8c8c8);

  const sailTintHex =
    sailTheme === 'crimson'
      ? 0x5e1919
      : sailTheme === 'ghost'
        ? 0x242930
        : sailTheme === 'boss'
          ? 0x421515
          : 0x5a6470;
  const sailTargetTint = color(sailTintHex);

  const mat = new THREE.MeshStandardNodeMaterial({
    color: 0xffffff,
    roughness: 0.28,
    metalness: 0.12,
    envMapIntensity: 1.55,
    side: THREE.DoubleSide,
  });

  // Procedural wet-wood grain + woven canvas micro-noise in object space
  const woodFreq = vec3(positionLocal.x.mul(18.0), positionLocal.y.mul(4.5), positionLocal.z.mul(22.0));
  const grainRaw = mx_noise_float(woodFreq);
  const plankGrain = grainRaw.mul(0.5).add(0.5);
  const rainStreak = mx_noise_float(
    vec3(positionLocal.x.mul(6.5), positionLocal.y.mul(1.8), positionLocal.z.mul(6.5))
  )
    .mul(0.5)
    .add(0.5);
  const clothWeave = mx_noise_float(
    vec2(positionLocal.z.mul(36.0), positionLocal.y.mul(36.0))
  )
    .mul(0.5)
    .add(0.5);

  const rawTex = baseMap ? texture(baseMap).rgb : color(baseColor);
  const lum = dot(rawTex, vec3(0.2126, 0.7152, 0.0722));
  const maxC = max(max(rawTex.r, rawTex.g), rawTex.b);
  const minC = clamp(min(min(rawTex.r, rawTex.g), rawTex.b), 0.0, 1.0);
  const sat = maxC.sub(minC).div(max(maxC, float(0.001)));

  // Bright low-saturation pixels (cream/white AI sails) weather cleanly to storm canvas
  const isSailLike = smoothstep(float(0.32), float(0.62), lum).mul(
    float(1.0).sub(smoothstep(float(0.22), float(0.48), sat))
  );
  const timberDarkened = rawTex.mul(float(0.76).add(plankGrain.mul(0.22))).mul(vec3(0.88, 0.92, 0.98));
  const weatheredSail = mix(rawTex.mul(0.55), sailTargetTint, float(0.78)).mul(
    float(0.86).add(clothWeave.mul(0.24))
  );

  // Subtle wet darkening toward the lower hull waterline
  const wetZone = float(1.0).sub(smoothstep(float(0.2), float(5.5), positionLocal.y));
  const baseAlbedo = mix(timberDarkened, weatheredSail, isSailLike);
  const finalAlbedo = mix(baseAlbedo, baseAlbedo.mul(0.62), wetZone.mul(0.55));

  // Rain-drenched specular roughness variation (wet timber glossy, cloth sails matte-damp)
  const hullRough = mix(float(0.20), float(0.32), rainStreak.mul(0.65).add(plankGrain.mul(0.35)));
  const sailRough = mix(float(0.42), float(0.58), clothWeave);
  const finalRough = mix(mix(hullRough, sailRough, isSailLike), float(0.16), wetZone.mul(0.45));

  // Subtle procedural micro-normal relief for close-up wet planks & sails
  const gX = mx_noise_float(woodFreq.add(vec3(0.12, 0.0, 0.0))).sub(grainRaw);
  const gZ = mx_noise_float(woodFreq.add(vec3(0.0, 0.0, 0.12))).sub(grainRaw);
  const microPerturb = vec3(gX, float(0.0), gZ).mul(mix(float(0.12), float(0.07), isSailLike));
  const perturbedNormal = normalize(normalWorld.add(microPerturb));

  mat.colorNode = finalAlbedo;
  mat.roughnessNode = finalRough;
  mat.metalnessNode = mix(float(0.18), float(0.04), isSailLike);
  mat.normalNode = transformNormalToView(perturbedNormal);

  // Optional eerie green spectral rim glow for Cursed Ghost Galleon
  if (sailTheme === 'ghost') {
    mat.emissiveNode = color(0x16603b).mul(float(0.18).add(isSailLike.mul(0.24)));
  } else if (sailTheme === 'boss') {
    mat.emissiveNode = color(0x501208).mul(wetZone.mul(0.22));
  }

  return mat;
}

/**
 * Generates evenly spaced hull-perimeter cannon muzzle anchor coordinates and
 * pendulum lantern mount positions in normalized ship local space (+Z = Bow).
 */
function buildAnchorsForBox(hullBox, cannonsPerSide, hasBowChasers = true) {
  const size = hullBox.getSize(new THREE.Vector3());
  const halfX = Math.max(2.2, size.x * 0.44);
  const deckY = Math.max(2.2, hullBox.min.y + size.y * 0.17);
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
    // Slight hull waist curve (fuller midship, narrower toward bow)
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

  // Lantern mounts: Bow, Mid-Deck, and elevated Stern Cabin
  const lanternMounts = [
    {
      name: 'BowLantern',
      mountPos: new THREE.Vector3(0, Math.max(4.5, hullBox.min.y + size.y * 0.25), bowZ - size.z * 0.20),
      chainLen: 0.68,
      baseIntensity: 42,
      phase: 0.4,
      bulbRadius: 0.26,
    },
    {
      name: 'MidDeckLantern',
      mountPos: new THREE.Vector3(halfX * 0.58, Math.max(6.2, hullBox.min.y + size.y * 0.34), (bowZ + sternZ) * 0.5),
      chainLen: 0.68,
      baseIntensity: 46,
      phase: 2.1,
      bulbRadius: 0.28,
    },
    {
      name: 'SternCabinLantern',
      mountPos: new THREE.Vector3(0, Math.max(8.5, hullBox.min.y + size.y * 0.44), sternZ + size.z * 0.14),
      chainLen: 0.78,
      baseIntensity: 56,
      phase: 4.3,
      bulbRadius: 0.34,
    },
  ];

  return { portTips, starboardTips, bowTips, lanternMounts };
}

/**
 * Builds swaying pendulum lanterns mounted to a ship hull.
 * Player ships get real PointLights (3 lights total for Intel Iris Xe);
 * enemy ships use vivid HDR bloom-emissive bulbs + soft additive halo sprites
 * to avoid WebGPU light-count shader recompiles.
 */
function attachShipLanterns(hullTiltGroup, lanternMounts, options = {}) {
  const {
    isPlayer = true,
    lightHex = 0xff841f,
    hdrColor = [5.2, 2.0, 0.36],
  } = options;

  const chainGeo = new THREE.CylinderGeometry(0.035, 0.035, 1, 6);
  const ironMat = new THREE.MeshStandardNodeMaterial({
    color: 0x16181c,
    roughness: 0.18,
    metalness: 0.9,
    envMapIntensity: 1.9,
  });
  const bulbGeo = new THREE.SphereGeometry(1, 10, 10);
  const capGeo = new THREE.ConeGeometry(1.18, 0.95, 6);

  return lanternMounts.map((cfg) => {
    const pendulumPivot = new THREE.Group();
    pendulumPivot.name = cfg.name;
    pendulumPivot.position.copy(cfg.mountPos);

    const chain = new THREE.Mesh(chainGeo, ironMat);
    chain.scale.y = cfg.chainLen;
    chain.position.y = -cfg.chainLen * 0.5;
    pendulumPivot.add(chain);

    const lanternBody = new THREE.Group();
    lanternBody.position.y = -cfg.chainLen;
    pendulumPivot.add(lanternBody);

    let light = null;
    if (isPlayer) {
      light = new THREE.PointLight(lightHex, cfg.baseIntensity, 32, 2);
      lanternBody.add(light);
    }

    const bulbMat = new THREE.MeshStandardNodeMaterial({
      color: 0x000000,
      emissive: new THREE.Color(hdrColor[0], hdrColor[1], hdrColor[2]),
      emissiveIntensity: 1.0,
      roughness: 0.2,
      metalness: 0.0,
    });
    const bulb = new THREE.Mesh(bulbGeo, bulbMat);
    bulb.scale.setScalar(cfg.bulbRadius * (isPlayer ? 1.0 : 1.35));
    lanternBody.add(bulb);

    const cap = new THREE.Mesh(capGeo, ironMat);
    cap.scale.setScalar(cfg.bulbRadius);
    cap.position.y = cfg.bulbRadius * 1.05;
    lanternBody.add(cap);

    hullTiltGroup.add(pendulumPivot);

    return {
      ...cfg,
      pendulumPivot,
      lanternBody,
      light,
      bulb,
      bulbMat,
      hdrColor,
      swayX: 0,
      swayZ: 0,
      velX: 0,
      velZ: 0,
      worldPos: new THREE.Vector3(),
    };
  });
}

/**
 * Loads, clips any AI display pedestal, orients (+Z forward), scales to class
 * length, seats waterline at y=0, injects TSL storm-drenched PBR shaders, and
 * computes dynamic cannon muzzle anchors + swinging lanterns.
 */
export async function loadEnhancedShip(shipDef, options = {}) {
  const {
    isPlayer = true,
    sailTheme = isPlayer ? 'player' : shipDef.sailTheme || 'crimson',
    lanternColor = shipDef.lanternColor ?? 0xff841f,
    lanternHDR = shipDef.lanternHDR ?? [5.2, 2.0, 0.36],
  } = options;

  const gltf = await loadRawGltf(shipDef.modelUrl);
  const modelRoot = gltf.scene.clone(true);

  // CRITICAL: Strip embedded KHR_lights_punctual directional lights (4x intensity=10
  // white lights per ship = 280+ blinding white sun units across the fleet!)
  const embeddedLightsOrCams = [];
  modelRoot.traverse((obj) => {
    if (obj.isLight || obj.isCamera) embeddedLightsOrCams.push(obj);
  });
  for (const node of embeddedLightsOrCams) {
    if (node.parent) node.parent.remove(node);
  }

  let primaryHull = null;
  let clippedPedestal = false;

  modelRoot.traverse((obj) => {
    if (!obj.isMesh) return;
    obj.castShadow = true;
    obj.receiveShadow = true;

    // Clone geometry so pedestal clipping never mutates the cached prototype
    let geo = obj.geometry;
    const cutoffY = detectPedestalCutoffY(geo, shipDef.minClipRatio || 0);
    if (cutoffY !== null) {
      geo = clipGeometryBelowY(geo, cutoffY);
      clippedPedestal = true;
    } else {
      geo = geo.clone();
    }
    // AI GLB ships ship without vertex normals -> weld & smooth to fix faceted origami shading
    if (!geo.attributes.normal || !gltf.scene.userData?.hasNormals) {
      computeSmoothNormals(geo);
    }
    obj.geometry = geo;

    if (!primaryHull) primaryHull = obj;

    const origMat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
    obj.material = createStormShipMaterial(origMat, sailTheme);
  });

  // Measure normalized bounding box after pedestal clipping
  modelRoot.updateMatrixWorld(true);
  const rawBox = new THREE.Box3().setFromObject(modelRoot);
  const rawSize = rawBox.getSize(new THREE.Vector3());
  const horizLength = Math.max(rawSize.x, rawSize.z);
  const targetLen = shipDef.length || 34;
  const scaleFactor = targetLen / Math.max(horizLength, 0.001);

  const orientContainer = new THREE.Group();
  orientContainer.name = 'ShipOrientWrapper';
  modelRoot.scale.setScalar(scaleFactor);
  modelRoot.updateMatrixWorld(true);

  const scaledBox = new THREE.Box3().setFromObject(modelRoot);
  const scaledCenter = scaledBox.getCenter(new THREE.Vector3());
  const scaledSize = scaledBox.getSize(new THREE.Vector3());

  const draftRatio = shipDef.draftRatio ?? 0.14;
  const draftOffset = Math.max(0.6, scaledSize.y * draftRatio);
  modelRoot.position.set(
    -scaledCenter.x,
    -scaledBox.min.y - draftOffset,
    -scaledCenter.z
  );
  orientContainer.add(modelRoot);

  // Align bow strictly to +Z
  const rotY = detectForwardRotationY(modelRoot, shipDef.rotationOffsetY);
  orientContainer.rotation.y = rotY;
  orientContainer.updateMatrixWorld(true);

  const normalizedBox = new THREE.Box3().setFromObject(orientContainer);
  const normalizedSize = normalizedBox.getSize(new THREE.Vector3());

  const { portTips, starboardTips, bowTips, lanternMounts } = buildAnchorsForBox(
    normalizedBox,
    shipDef.cannonsPerSide || 3,
    isPlayer
  );

  // Keep hull half-beam & length strictly matching physical normalized mesh
  const hullTiltGroup = new THREE.Group();
  hullTiltGroup.name = `Hull_${shipDef.id}`;
  hullTiltGroup.add(orientContainer);

  const lanterns = attachShipLanterns(hullTiltGroup, lanternMounts, {
    isPlayer,
    lightHex: lanternColor,
    hdrColor: lanternHDR,
  });

  // Dispose helper for clean ship hot-swapping
  const dispose = () => {
    hullTiltGroup.traverse((obj) => {
      if (obj.isMesh) {
        if (obj.geometry) obj.geometry.dispose();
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
    clippedPedestal,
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
    dispose,
  };
}
