import * as THREE from 'three/webgpu';
import {
  color,
  dot,
  float,
  max,
  mix,
  mx_noise_float,
  normalize,
  normalWorld,
  positionLocal,
  positionWorld,
  smoothstep,
  texture,
  transformNormalToView,
  vec3,
  vec4,
} from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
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

/**
 * Applies unified rain-soaked dark coastal basalt/granite PBR shading with
 * procedural rock micro-bump detail so cliffs & boulders match the UE5 storm look.
 */
function makeWetRockMaterial(baseMap = null, normalMap = null) {
  const mat = new THREE.MeshStandardNodeMaterial({
    color: 0x3b444d,
    roughness: 0.22,
    metalness: 0.08,
    envMapIntensity: 1.6,
  });

  const nFreq = positionWorld.mul(0.55);
  const microRaw = mx_noise_float(nFreq);
  const micro = microRaw.mul(0.5).add(0.5);
  const streaks = mx_noise_float(vec3(positionWorld.x.mul(0.42), positionWorld.y.mul(0.14), positionWorld.z.mul(0.42)))
    .mul(0.5)
    .add(0.5);

  const wetLine = float(1.0).sub(smoothstep(float(0.0), float(4.2), positionWorld.y));
  const srcCol = baseMap ? texture(baseMap).rgb : color(0x5b646e);
  const lum = dot(srcCol, vec3(0.2126, 0.7152, 0.0722));
  const cooled = mix(vec3(lum), srcCol, float(0.45)).mul(vec3(0.42, 0.48, 0.54));
  const darkened = mix(cooled.mul(float(0.75).add(micro.mul(0.32))), cooled.mul(0.42), wetLine.mul(0.65));

  mat.colorNode = darkened;
  mat.roughnessNode = mix(mix(float(0.18), float(0.30), streaks), float(0.10), wetLine.mul(0.7));

  if (normalMap) {
    mat.normalMap = normalMap;
    mat.normalScale = new THREE.Vector2(1.15, 1.15);
  } else {
    const gx = mx_noise_float(nFreq.add(vec3(0.15, 0, 0))).sub(microRaw);
    const gz = mx_noise_float(nFreq.add(vec3(0, 0, 0.15))).sub(microRaw);
    mat.normalNode = transformNormalToView(normalize(normalWorld.add(vec3(gx, 0, gz).mul(0.28))));
  }
  return mat;
}

/**
 * Applies dark wet storm-drenched timber shading to pier planks, poles, crates, and barrels.
 */
function makeWetWoodMaterial(baseMap = null, normalMap = null, tintHex = 0x5c534a, isRedBand = false) {
  const mat = new THREE.MeshStandardNodeMaterial({
    color: tintHex,
    roughness: 0.24,
    metalness: 0.10,
    envMapIntensity: 1.55,
  });
  if (baseMap) mat.map = baseMap;
  if (normalMap) {
    mat.normalMap = normalMap;
    mat.normalScale = new THREE.Vector2(1.0, 1.0);
  }
  if (isRedBand) {
    mat.emissive = new THREE.Color(0x521006);
    mat.emissiveIntensity = 0.65;
  }
  return mat;
}

/**
 * Builds an organic volcanic island terrain mesh rising from -4m below sea level
 * to a rugged coastal peak while keeping a sheltered harbor bay side open.
 */
function createIslandTerrainGeometry(radius, height, seed, carveHarborSouth = false) {
  const segs = 32;
  const geo = new THREE.PlaneGeometry(radius * 2.25, radius * 2.25, segs, segs);
  geo.rotateX(-Math.PI / 2);
  const pos = geo.attributes.position;

  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    const nx = x / radius;
    const nz = z / radius;
    const r = Math.hypot(nx, nz);

    const ridge =
      Math.sin(nx * 2.7 + seed) * Math.cos(nz * 2.3 - seed * 0.6) * 0.26 +
      Math.sin(nx * 5.2 - nz * 4.4 + seed * 1.9) * 0.12 +
      Math.cos((nx + nz) * 7.1 + seed * 0.4) * 0.06;

    const radialEff = r + ridge * 0.28;
    let elev = -4.2;
    if (radialEff < 1.08) {
      const t = Math.max(0, 1 - radialEff / 1.08);
      const dome = t * t * (3 - 2 * t);
      elev = -4.2 + (height + 4.2) * Math.pow(dome, 0.85) + ridge * height * 0.35 * t;
    }

    // Carve sheltered sandy harbor cove on the +Z (south) side facing the pier
    if (carveHarborSouth && z > radius * 0.12 && Math.abs(x) < radius * 0.58) {
      const coveT = Math.max(0, 1 - Math.abs(x) / (radius * 0.58));
      const southT = Math.min(1, (z - radius * 0.12) / (radius * 0.68));
      const scoop = coveT * coveT * southT;
      elev = Math.min(elev, THREE.MathUtils.lerp(elev, -1.6, scoop * 0.85));
    }

    pos.setY(i, elev);
  }
  geo.computeVertexNormals();
  return geo;
}

/**
 * Generates an organic multi-part shoreline contact-foam ring hugging an island.
 */
function createShoreFoamRing(radius, seed) {
  const geo = new THREE.RingGeometry(radius * 0.86, radius * 1.18, 44, 1);
  geo.rotateX(-Math.PI / 2);
  const pos = geo.attributes.position;
  for (let i = 0; i < pos.count; i++) {
    const x = pos.getX(i);
    const z = pos.getZ(i);
    const ang = Math.atan2(z, x);
    const wobble = 1.0 + Math.sin(ang * 5 + seed) * 0.08 + Math.cos(ang * 9 - seed * 0.7) * 0.05;
    pos.setX(i, x * wobble);
    pos.setZ(i, z * wobble);
  }

  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
  });
  const n = mx_noise_float(positionWorld.xz.mul(0.18)).mul(0.5).add(0.5);
  const ringAlpha = smoothstep(float(0.32), float(0.78), n).mul(0.28);
  mat.fragmentNode = vec4(color(0xbcd3e3), ringAlpha);

  const mesh = new THREE.Mesh(geo, mat);
  mesh.position.y = 0.25;
  mesh.renderOrder = 2;
  return mesh;
}

/**
 * Builds lightweight gnarled tropical coastal tree geometries textured with the
 * REAL extracted Poly Haven 2K bark & botanical leaf-spray maps so Intel Iris Xe
 * stays at high FPS (avoiding the 280 MB / 5.9M-triangle raw tree .bin files!).
 */
function createTropicalTreeParts(trunkTex, trunkNormal, leafTex, variant = 'island') {
  const trunkMat = new THREE.MeshStandardNodeMaterial({
    color: 0x3b352e,
    roughness: 0.42,
    metalness: 0.04,
    envMapIntensity: 1.25,
  });
  if (trunkTex) trunkMat.map = trunkTex;
  if (trunkNormal) {
    trunkMat.normalMap = trunkNormal;
    trunkMat.normalScale = new THREE.Vector2(1.1, 1.1);
  }

  // Alpha-cutout wet dark emerald-olive botanical leaf shader discarding black JPG backdrop
  const leafMat = new THREE.MeshStandardNodeMaterial({
    color: 0xffffff,
    roughness: 0.30,
    metalness: 0.04,
    envMapIntensity: 1.45,
    side: THREE.DoubleSide,
    alphaTest: 0.14,
  });
  if (leafTex) {
    const texNode = texture(leafTex).rgb;
    const lum = max(max(texNode.r, texNode.g), texNode.b);
    const wetTint = variant === 'jacaranda' ? vec3(0.24, 0.36, 0.22) : vec3(0.20, 0.34, 0.19);
    const alphaCut = smoothstep(float(0.05), float(0.22), lum);
    leafMat.colorNode = mix(wetTint.mul(0.65), texNode.mul(vec3(0.46, 0.62, 0.42)), float(0.75));
    leafMat.opacityNode = alphaCut;
  } else {
    leafMat.colorNode = color(0x1f3622);
  }

  // Build merged twisted trunk + 3 splayed branches geometry (~240 tris!)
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

  const h = variant === 'jacaranda' ? 11.5 : variant === 'fir' ? 6.5 : 8.5;
  appendBranch(
    [
      new THREE.Vector3(0, -0.8, 0),
      new THREE.Vector3(0.4, h * 0.3, -0.2),
      new THREE.Vector3(-0.3, h * 0.65, 0.35),
      new THREE.Vector3(0.2, h, -0.15),
    ],
    variant === 'fir' ? 0.32 : 0.62,
    variant === 'fir' ? 0.08 : 0.22,
    6
  );

  // Secondary boughs framing lush storm canopy
  const boughCount = variant === 'fir' ? 4 : 3;
  for (let b = 0; b < boughCount; b++) {
    const ang = (b / boughCount) * Math.PI * 2 + 0.5;
    const len = variant === 'jacaranda' ? 5.2 : variant === 'fir' ? 2.4 : 3.6;
    const startY = h * (0.48 + b * 0.11);
    appendBranch(
      [
        new THREE.Vector3(0, startY, 0),
        new THREE.Vector3(Math.cos(ang) * len * 0.55, startY + len * 0.25, Math.sin(ang) * len * 0.55),
        new THREE.Vector3(Math.cos(ang) * len, startY + len * 0.12, Math.sin(ang) * len),
      ],
      0.24,
      0.08,
      5
    );
  }

  const trunkGeo = new THREE.BufferGeometry();
  trunkGeo.setAttribute('position', new THREE.Float32BufferAttribute(trunkPositions, 3));
  trunkGeo.setAttribute('normal', new THREE.Float32BufferAttribute(trunkNormals, 3));
  trunkGeo.setAttribute('uv', new THREE.Float32BufferAttribute(trunkUVs, 2));
  trunkGeo.setIndex(trunkIndices);
  trunkGeo.computeVertexNormals();

  // Build arched crossed botanical frond cards (~96 tris per tree canopy!)
  const lPos = [];
  const lNrm = [];
  const lUV = [];
  const lIdx = [];
  let lv = 0;
  const fronds = variant === 'jacaranda' ? 14 : variant === 'fir' ? 10 : 12;
  for (let f = 0; f < fronds; f++) {
    const ang = (f / fronds) * Math.PI * 2 + (f % 2) * 0.35;
    const ringR = variant === 'jacaranda' ? 2.6 + (f % 3) * 1.4 : variant === 'fir' ? 0.6 + (f % 3) * 0.45 : 1.6 + (f % 3) * 1.0;
    const fy = h * (0.58 + (f % 4) * 0.11);
    const size = variant === 'jacaranda' ? 5.6 : variant === 'fir' ? 2.8 : 4.2;
    const tilt = 0.25 + (f % 3) * 0.24;

    const dirX = Math.cos(ang);
    const dirZ = Math.sin(ang);
    const sideX = -dirZ;
    const sideZ = dirX;

    const cx = dirX * ringR;
    const cz = dirZ * ringR;
    const halfW = size * 0.52;
    const halfL = size * 0.62;
    const archDrop = -size * 0.22;

    lPos.push(
      cx - sideX * halfW - dirX * halfL * 0.4, fy + halfL * tilt, cz - sideZ * halfW - dirZ * halfL * 0.4,
      cx + sideX * halfW - dirX * halfL * 0.4, fy + halfL * tilt, cz + sideZ * halfW - dirZ * halfL * 0.4,
      cx - sideX * halfW + dirX * halfL, fy + archDrop, cz - sideZ * halfW + dirZ * halfL,
      cx + sideX * halfW + dirX * halfL, fy + archDrop, cz + sideZ * halfW + dirZ * halfL
    );
    lNrm.push(0, 1, 0, 0, 1, 0, 0, 1, 0, 0, 1, 0);
    // Select full botanical spray region from leaf texture atlas
    lUV.push(0, 0, 1, 0, 0, 1, 1, 1);
    lIdx.push(lv, lv + 1, lv + 2, lv + 1, lv + 3, lv + 2);
    lv += 4;
  }

  const leafGeo = new THREE.BufferGeometry();
  leafGeo.setAttribute('position', new THREE.Float32BufferAttribute(lPos, 3));
  leafGeo.setAttribute('normal', new THREE.Float32BufferAttribute(lNrm, 3));
  leafGeo.setAttribute('uv', new THREE.Float32BufferAttribute(lUV, 2));
  leafGeo.setIndex(lIdx);

  return { trunkGeo, trunkMat, leafGeo, leafMat };
}

/**
 * Normalizes a GLTF mesh child into a centered BufferGeometry with baked node matrix.
 */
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
 * Creates the full stormy archipelago, Safe-Zone Harbor Cove & Wooden Pier,
 * 4 distant rocky jungle islands, instanced coastal rocks & real-texture
 * jungle canopies, plus 25 floating supply crates & 25 red-banded powder kegs.
 */
export async function createWorld(scene, gameState, hooks = {}) {
  const gltfLoader = new GLTFLoader();
  const texLoader = new THREE.TextureLoader();

  const worldGroup = new THREE.Group();
  worldGroup.name = 'ArchipelagoWorld';
  scene.add(worldGroup);

  // Load real Poly Haven GLTF props/rocks + tree 2K botanical textures in parallel
  const [
    cliffGltf,
    boulderGltf,
    rockMossGltf,
    pierGltf,
    cannonGltf,
    barrelGltf,
    crateGltf,
    lanternGltf,
    islandBarkTex,
    islandBarkNor,
    islandLeafTex,
    jacarandaBarkTex,
    jacarandaBarkNor,
    jacarandaLeafTex,
  ] = await Promise.all([
    gltfLoader.loadAsync('/models/cliff/namaqualand_cliff_02_2k.gltf'),
    gltfLoader.loadAsync('/models/boulder/namaqualand_boulder_02_2k.gltf'),
    gltfLoader.loadAsync('/models/rock_moss/rock_moss_set_01_2k.gltf'),
    gltfLoader.loadAsync('/models/pier/modular_wooden_pier_2k.gltf'),
    gltfLoader.loadAsync('/models/cannon/cannon_01_2k.gltf'),
    gltfLoader.loadAsync('/models/barrel/wine_barrel_01_2k.gltf'),
    gltfLoader.loadAsync('/models/crate/wooden_crate_01_2k.gltf'),
    gltfLoader.loadAsync('/models/lantern/Lantern_01_2k.gltf'),
    texLoader.loadAsync('/models/island_tree/textures/island_tree_01_diff_2k.jpg'),
    texLoader.loadAsync('/models/island_tree/textures/island_tree_01_nor_gl_2k.jpg'),
    texLoader.loadAsync('/models/island_tree/textures/island_tree_01_leaves_diff_2k.jpg'),
    texLoader.loadAsync('/models/jacaranda/textures/jacaranda_tree_trunk_diff_2k.jpg'),
    texLoader.loadAsync('/models/jacaranda/textures/jacaranda_tree_trunk_nor_gl_2k.jpg'),
    texLoader.loadAsync('/models/jacaranda/textures/jacaranda_tree_leaves_diff_2k.jpg'),
  ]);

  islandLeafTex.colorSpace = THREE.SRGBColorSpace;
  jacarandaLeafTex.colorSpace = THREE.SRGBColorSpace;
  islandBarkTex.colorSpace = THREE.SRGBColorSpace;
  jacarandaBarkTex.colorSpace = THREE.SRGBColorSpace;

  // Shared wet rock materials sourced from real Poly Haven textures
  const extractTex = (gltf, key) => {
    let found = null;
    gltf.scene.traverse((o) => {
      if (!found && o.isMesh && o.material && o.material[key]) found = o.material[key];
    });
    return found;
  };

  const wetCliffMat = makeWetRockMaterial(extractTex(cliffGltf, 'map'), extractTex(cliffGltf, 'normalMap'));
  const wetBoulderMat = makeWetRockMaterial(extractTex(boulderGltf, 'map'), extractTex(boulderGltf, 'normalMap'));
  const wetMossRockMat = makeWetRockMaterial(extractTex(rockMossGltf, 'map'), extractTex(rockMossGltf, 'normalMap'));

  // Extract normalized rock geometries
  let cliffGeo = null;
  cliffGltf.scene.traverse((o) => {
    if (!cliffGeo && o.isMesh) cliffGeo = bakeCenteredGeometry(o, true);
  });
  let boulderGeo = null;
  boulderGltf.scene.traverse((o) => {
    if (!boulderGeo && o.isMesh) boulderGeo = bakeCenteredGeometry(o, true);
  });
  const mossRockGeos = [];
  rockMossGltf.scene.traverse((o) => {
    if (o.isMesh) mossRockGeos.push(bakeCenteredGeometry(o, true));
  });

  // ── Island Definitions (Main Safe-Zone Harbor + 4 Distant Storm Islands) ──
  const islands = [
    {
      name: 'HarborCoveIsland',
      x: 0,
      z: -242,
      radius: 62,
      height: 19.5,
      collisionRadius: 56,
      isHarbor: true,
      seed: 1.7,
    },
    {
      name: 'NorthEastBasaltIsle',
      x: 430,
      z: -410,
      radius: 56,
      height: 24,
      collisionRadius: 50,
      seed: 4.3,
    },
    {
      name: 'NorthWestTempestAtoll',
      x: -510,
      z: -360,
      radius: 64,
      height: 22,
      collisionRadius: 58,
      seed: 7.9,
    },
    {
      name: 'SouthEastCragIsle',
      x: 490,
      z: 390,
      radius: 54,
      height: 26,
      collisionRadius: 48,
      seed: 11.2,
    },
    {
      name: 'SouthWestStormReach',
      x: -640,
      z: 460,
      radius: 72,
      height: 28,
      collisionRadius: 65,
      seed: 15.6,
    },
  ];

  const terrainMat = new THREE.MeshStandardNodeMaterial({
    color: 0x262e36,
    roughness: 0.35,
    metalness: 0.06,
    envMapIntensity: 1.35,
  });
  const tn = mx_noise_float(positionWorld.xz.mul(0.09)).mul(0.5).add(0.5);
  const wetShore = float(1.0).sub(smoothstep(float(0.0), float(3.2), positionWorld.y));
  terrainMat.colorNode = mix(
    mix(color(0x28322a), color(0x242c33), tn),
    color(0x131920),
    wetShore.mul(0.75)
  );
  terrainMat.roughnessNode = mix(float(0.36), float(0.14), wetShore);

  for (const isl of islands) {
    const geo = createIslandTerrainGeometry(isl.radius, isl.height, isl.seed, !!isl.isHarbor);
    const mesh = new THREE.Mesh(geo, terrainMat);
    mesh.position.set(isl.x, 0, isl.z);
    mesh.receiveShadow = true;
    mesh.castShadow = false;
    worldGroup.add(mesh);

    const foam = createShoreFoamRing(isl.radius * 0.98, isl.seed);
    foam.position.set(isl.x, 0.25, isl.z);
    worldGroup.add(foam);
  }

  // ── Instanced Coastal Cliffs, Boulders & Mossy Rocks (Intel Iris Xe safe!) ──
  const rand = mulberry32(90210);
  const dummy = new THREE.Object3D();

  const cliffTransforms = [];
  const boulderTransforms = [];
  const mossBuckets = mossRockGeos.map(() => []);

  for (const isl of islands) {
    const cliffCount = isl.isHarbor ? 4 : 2;
    for (let i = 0; i < cliffCount; i++) {
      // On harbor island, keep the southern cove opening (+Z) clear for the wooden pier!
      let ang;
      if (isl.isHarbor) {
        ang = Math.PI * 0.72 + (i / Math.max(1, cliffCount - 1)) * Math.PI * 1.56;
      } else {
        ang = (i / cliffCount) * Math.PI * 2 + rand() * 0.8;
      }
      const dist = isl.radius * (0.58 + rand() * 0.20);
      cliffTransforms.push({
        x: isl.x + Math.cos(ang) * dist,
        y: -1.5,
        z: isl.z + Math.sin(ang) * dist,
        ry: ang + Math.PI * 0.5 + (rand() - 0.5) * 0.6,
        sx: 1.55 + rand() * 0.85,
        sy: 1.6 + rand() * 1.1,
        sz: 1.45 + rand() * 0.8,
      });
    }

    const boulderCount = isl.isHarbor ? 6 : 3;
    for (let i = 0; i < boulderCount; i++) {
      let ang = rand() * Math.PI * 2;
      if (isl.isHarbor && Math.sin(ang) > 0.55 && Math.abs(Math.cos(ang)) < 0.52) ang += Math.PI;
      const dist = isl.radius * (0.76 + rand() * 0.16);
      boulderTransforms.push({
        x: isl.x + Math.cos(ang) * dist,
        y: -0.6 + rand() * 1.2,
        z: isl.z + Math.sin(ang) * dist,
        ry: rand() * Math.PI * 2,
        s: 3.4 + rand() * 3.8,
      });
    }

    const mossCount = isl.isHarbor ? 22 : 12;
    for (let i = 0; i < mossCount; i++) {
      let ang = rand() * Math.PI * 2;
      if (isl.isHarbor && Math.sin(ang) > 0.55 && Math.abs(Math.cos(ang)) < 0.48) ang += Math.PI;
      const dist = isl.radius * (0.68 + rand() * 0.26);
      const bIdx = i % mossBuckets.length;
      mossBuckets[bIdx].push({
        x: isl.x + Math.cos(ang) * dist,
        y: -0.9 + rand() * 2.1,
        z: isl.z + Math.sin(ang) * dist,
        rx: (rand() - 0.5) * 0.25,
        ry: rand() * Math.PI * 2,
        rz: (rand() - 0.5) * 0.25,
        s: 2.2 + rand() * 2.8,
      });
    }
  }

  if (cliffGeo && cliffTransforms.length) {
    const inst = new THREE.InstancedMesh(cliffGeo, wetCliffMat, cliffTransforms.length);
    inst.receiveShadow = true;
    cliffTransforms.forEach((t, i) => {
      dummy.position.set(t.x, t.y, t.z);
      dummy.rotation.set(0, t.ry, 0);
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
      dummy.rotation.set(0, t.ry, 0);
      dummy.scale.setScalar(t.s);
      dummy.updateMatrix();
      inst.setMatrixAt(i, dummy.matrix);
    });
    inst.instanceMatrix.needsUpdate = true;
    worldGroup.add(inst);
  }

  mossBuckets.forEach((bucket, idx) => {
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

  // ── Instanced Coastal Jungle Trees (Real Poly Haven 2K Bark + Botanical Leaf Atlases) ──
  const islandTreeParts = createTropicalTreeParts(islandBarkTex, islandBarkNor, islandLeafTex, 'island');
  const jacarandaParts = createTropicalTreeParts(jacarandaBarkTex, jacarandaBarkNor, jacarandaLeafTex, 'jacaranda');
  const firParts = createTropicalTreeParts(islandBarkTex, islandBarkNor, jacarandaLeafTex, 'fir');

  const treeGroups = { island: [], jacaranda: [], fir: [] };
  for (const isl of islands) {
    const nTrees = isl.isHarbor ? 18 : 10;
    for (let i = 0; i < nTrees; i++) {
      let ang = rand() * Math.PI * 2;
      if (isl.isHarbor && Math.sin(ang) > 0.45 && Math.abs(Math.cos(ang)) < 0.5) ang += Math.PI;
      const rr = isl.radius * (0.14 + rand() * 0.46);
      const t = Math.max(0, 1 - rr / (isl.radius * 1.05));
      const estY = -4.2 + (isl.height + 4.2) * Math.pow(t * t * (3 - 2 * t), 0.85) - 0.6;
      const entry = {
        x: isl.x + Math.cos(ang) * rr,
        y: Math.max(2.5, estY),
        z: isl.z + Math.sin(ang) * rr,
        ry: rand() * Math.PI * 2,
        s: 1.0 + rand() * 0.72,
      };
      if (i % 3 === 0) treeGroups.jacaranda.push(entry);
      else if (i % 3 === 1) treeGroups.island.push(entry);
      else treeGroups.fir.push(entry);
    }
  }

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

  // ── Main Harbor Wooden Pier (modular_wooden_pier_2k.gltf) + Props ──
  const harborGroup = new THREE.Group();
  harborGroup.name = 'SafeZoneHarborPier';
  harborGroup.position.set(HARBOR_DOCK_POS.x, 0, HARBOR_DOCK_POS.z - 36);
  worldGroup.add(harborGroup);

  const pierScale = 2.35;
  const pierDeckY = 2.61 * pierScale - 3.0; // ≈ 3.13 above sea level (accessible alongside ship decks)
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
        const orig = o.material;
        o.material = makeWetWoodMaterial(orig?.map, orig?.normalMap, 0x615549);
        o.castShadow = true;
        o.receiveShadow = true;
      }
    });
    c.scale.setScalar(pierScale);
    return c;
  };
  const mainPier = makePierClone();
  // Rotate so the pier extends cleanly out south (+Z) from shoreline into the Harbor Dock mooring zone
  mainPier.rotation.y = Math.PI;
  mainPier.position.set(0, -3.0, 2.0);
  harborGroup.add(mainPier);

  // Landward extension anchoring pier cleanly back into Harbor Cove beach
  const pierEnd = makePierClone();
  pierEnd.rotation.y = Math.PI;
  pierEnd.position.set(0, -3.0, -22.0);
  harborGroup.add(pierEnd);

  // Glowing brass Harbor Beacon Lanterns (Lantern_01_2k.gltf) + 2 warm harbor PointLights
  const beaconGlowMat = new THREE.MeshStandardNodeMaterial({
    color: 0x000000,
    emissive: new THREE.Color(6.0, 2.5, 0.55),
    emissiveIntensity: 1.0,
    roughness: 0.15,
  });
  const harborLanternPositions = [
    new THREE.Vector3(-4.2, pierDeckY + 0.65, 22.0),
    new THREE.Vector3(4.2, pierDeckY + 0.65, 22.0),
    new THREE.Vector3(-4.2, pierDeckY + 0.65, 10.0),
    new THREE.Vector3(4.2, pierDeckY + 0.65, 10.0),
    new THREE.Vector3(0.0, pierDeckY + 7.2, 18.0),
  ];
  const beaconLightCoords = [
    new THREE.Vector3(0, pierDeckY + 6.8, 22.0),
    new THREE.Vector3(0, pierDeckY + 2.4, 12.0),
  ];
  for (const pos of harborLanternPositions) {
    const lClone = lanternGltf.scene.clone(true);
    lClone.traverse((o) => {
      if (o.isMesh) {
        const lower = (o.name || '').toLowerCase();
        if (lower.includes('glass')) o.material = beaconGlowMat;
        else {
          o.material = makeWetWoodMaterial(o.material?.map, o.material?.normalMap, 0x8f6b32);
          o.material.metalness = 0.85;
          o.material.roughness = 0.25;
        }
      }
    });
    lClone.scale.setScalar(4.8);
    lClone.position.copy(pos);
    harborGroup.add(lClone);
  }
  const harborLights = beaconLightCoords.map((p, idx) => {
    const pl = new THREE.PointLight(0xff9b38, idx === 0 ? 58 : 38, 72, 1.8);
    pl.position.copy(p);
    harborGroup.add(pl);
    return pl;
  });

  // Tall glowing golden beacon orb high above the pier arch so players spot Harbor from afar
  const beaconOrb = new THREE.Mesh(
    new THREE.SphereGeometry(1.15, 12, 12),
    beaconGlowMat
  );
  beaconOrb.position.set(0, 14.5, 22.0);
  harborGroup.add(beaconOrb);

  // Coastal Defense Cannons (cannon_01_2k.gltf) standing guard on the Harbor Pier
  for (const [cx, cz, ry] of [
    [-3.1, 18.5, -Math.PI * 0.18],
    [3.1, 18.5, Math.PI * 0.18],
  ]) {
    const cClone = cannonGltf.scene.clone(true);
    cClone.traverse((o) => {
      if (o.isMesh) {
        o.material = makeWetWoodMaterial(o.material?.map, o.material?.normalMap, 0x45494e);
        o.material.metalness = 0.65;
        o.material.roughness = 0.26;
      }
    });
    cClone.scale.setScalar(1.85);
    cClone.position.set(cx, pierDeckY + 0.05, cz);
    cClone.rotation.y = ry;
    harborGroup.add(cClone);
  }

  // Stacked Pier Crates & Wine Barrels
  const cratePrototype = crateGltf.scene;
  cratePrototype.traverse((o) => {
    if (o.isMesh) {
      o.material = makeWetWoodMaterial(o.material?.map, o.material?.normalMap, 0x6f5942);
    }
  });
  const barrelPrototype = barrelGltf.scene;
  barrelPrototype.traverse((o) => {
    if (o.isMesh) {
      o.material = makeWetWoodMaterial(o.material?.map, o.material?.normalMap, 0x5c3c28);
    }
  });

  for (const [px, pz, ry] of [
    [-2.4, 7.2, 0.3],
    [-2.2, 8.8, -0.2],
    [2.6, 5.5, 0.8],
  ]) {
    const cr = cratePrototype.clone(true);
    cr.scale.setScalar(2.4);
    cr.position.set(px, pierDeckY, pz);
    cr.rotation.y = ry;
    harborGroup.add(cr);
  }
  for (const [px, pz] of [
    [2.5, 13.0],
    [3.6, 13.8],
    [-2.9, 12.2],
  ]) {
    const br = barrelPrototype.clone(true);
    br.scale.setScalar(1.85);
    br.position.set(px, pierDeckY, pz);
    harborGroup.add(br);
  }

  // ── Subtle Golden-Amber Sea-Level Safe-Zone Mooring Ring (radius 48) ──
  const ringGeo = new THREE.RingGeometry(HARBOR_SAFE_RADIUS - 0.85, HARBOR_SAFE_RADIUS + 0.85, 64);
  ringGeo.rotateX(-Math.PI / 2);
  const ringMat = new THREE.MeshBasicNodeMaterial({
    color: 0xffb347,
    transparent: true,
    opacity: 0.48,
    depthWrite: false,
    side: THREE.DoubleSide,
    blending: THREE.AdditiveBlending,
  });
  const safeZoneRing = new THREE.Mesh(ringGeo, ringMat);
  safeZoneRing.position.set(HARBOR_DOCK_POS.x, 0.65, HARBOR_DOCK_POS.z);
  safeZoneRing.renderOrder = 3;
  worldGroup.add(safeZoneRing);

  // Inner soft mooring marker buoys (8 small amber bobbing floats)
  const buoyGeo = new THREE.SphereGeometry(0.65, 8, 8);
  const buoyMat = new THREE.MeshStandardNodeMaterial({
    color: 0x000000,
    emissive: new THREE.Color(4.0, 2.0, 0.42),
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

  // ── Floating Interactive Supply Crates (25) & Explosive Powder Kegs (25) ──
  const supplyCrates = [];
  const powderBarrels = [];

  const redBandGeo = new THREE.TorusGeometry(0.39, 0.065, 6, 16);
  redBandGeo.rotateX(Math.PI / 2);
  const redBandMat = new THREE.MeshStandardNodeMaterial({
    color: 0xc42010,
    emissive: new THREE.Color(3.6, 0.35, 0.12),
    roughness: 0.28,
    metalness: 0.2,
  });

  function spawnSupplyCrateAt(x, z, fromDrop = false) {
    const mesh = cratePrototype.clone(true);
    mesh.scale.setScalar(fromDrop ? 4.2 : 3.7);
    mesh.position.set(x, 0.4, z);
    // Warm subtle beacon ring so players spot floating repair loot
    const glowDisc = new THREE.Mesh(
      new THREE.RingGeometry(1.5, 2.3, 18).rotateX(-Math.PI / 2),
      new THREE.MeshBasicMaterial({
        color: 0xffd066,
        transparent: true,
        opacity: 0.35,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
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
        color: 0xff451f,
        transparent: true,
        opacity: 0.42,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
        side: THREE.DoubleSide,
      })
    );
    glowHalo.position.y = 0.25;
    mesh.add(glowHalo);
    mesh.scale.setScalar(isTutorial ? 4.6 : 4.1);
    mesh.position.set(x, 0.3, z);
    worldGroup.add(mesh);
    powderBarrels.push({
      mesh,
      x,
      z,
      phase: Math.random() * 6.28,
      isTutorial,
      alive: true,
      respawnTimer: 0,
    });
  }

  // Helper keeping props away from islands & inside playable storm arena
  const isClearOfIslands = (x, z, pad = 18) => {
    for (const isl of islands) {
      if (Math.hypot(x - isl.x, z - isl.z) < isl.collisionRadius + pad) return false;
    }
    if (Math.hypot(x - HARBOR_DOCK_POS.x, z - HARBOR_DOCK_POS.z) < HARBOR_SAFE_RADIUS + 8) return false;
    return true;
  };

  for (let i = 0; i < 25; i++) {
    let x = 0, z = 0;
    for (let tries = 0; tries < 40; tries++) {
      const ang = rand() * Math.PI * 2;
      const d = 80 + rand() * 540;
      x = Math.cos(ang) * d;
      z = Math.sin(ang) * d - 80;
      if (isClearOfIslands(x, z, 22)) break;
    }
    spawnSupplyCrateAt(x, z);
  }

  // Place 3 easy tutorial powder barrels along the opening channel (-Z) port & starboard
  const tutorialKegs = [
    [-22, -48],
    [22, -74],
    [-20, -96],
  ];
  for (const [tx, tz] of tutorialKegs) {
    spawnPowderBarrelAt(tx, tz, true);
  }

  for (let i = 0; i < 22; i++) {
    let x = 0, z = 0;
    for (let tries = 0; tries < 40; tries++) {
      const ang = rand() * Math.PI * 2;
      const d = 85 + rand() * 560;
      x = Math.cos(ang) * d;
      z = Math.sin(ang) * d - 80;
      if (isClearOfIslands(x, z, 22)) break;
    }
    spawnPowderBarrelAt(x, z, false);
  }

  // Simple pleasant Web Audio chime on supply crate collection
  function playPickupChime() {
    const ctx = hooks.audioCtx;
    const comp = hooks.masterCompressor;
    if (!ctx || !comp || ctx.state !== 'running') return;
    const now = ctx.currentTime;
    for (const [freq, off] of [
      [523.25, 0],
      [659.25, 0.08],
      [783.99, 0.16],
    ]) {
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

  /**
   * Circular hull deflection collision solver against all islands + pier wall.
   */
  function resolveIslandCollision(pos, shipRadius, velocity = null) {
    let hit = false;
    for (const isl of islands) {
      const dx = pos.x - isl.x;
      const dz = pos.z - isl.z;
      const dist = Math.hypot(dx, dz);
      const minDist = isl.collisionRadius + shipRadius;
      if (dist < minDist && dist > 0.001) {
        const nx = dx / dist;
        const nz = dz / dist;
        pos.x = isl.x + nx * minDist;
        pos.z = isl.z + nz * minDist;
        if (velocity) {
          const vn = velocity.x * nx + velocity.z * nz;
          if (vn < 0) {
            velocity.x -= nx * vn * 1.25;
            velocity.z -= nz * vn * 1.25;
          }
        }
        hit = true;
      }
    }
    // Soft outer world boundary (1100m storm edge)
    const r = Math.hypot(pos.x, pos.z);
    if (r > 980) {
      const s = 980 / r;
      pos.x *= s;
      pos.z *= s;
      hit = true;
    }
    return hit;
  }

  /**
   * Detonates a floating explosive powder keg with fireball, 4-stage splash,
   * cannon boom, and heavy splash damage to nearby enemies!
   */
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

  /**
   * Checks whether an active player cannonball hits any alive floating powder barrel.
   */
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
    spawnSupplyCrateAt,
    checkBarrelHit,
    getDistanceToHarbor(pos) {
      return Math.hypot(pos.x - HARBOR_DOCK_POS.x, pos.z - HARBOR_DOCK_POS.z);
    },
    update(dt, elapsedTime, shipPos, shipBeam = 8) {
      // Gently pulse the golden Harbor Safe Zone ring and beacon lights
      const pulse = 0.85 + Math.sin(elapsedTime * 2.2) * 0.15;
      ringMat.opacity = 0.28 + pulse * 0.24;
      harborLights[0].intensity = 58 * (0.9 + Math.sin(elapsedTime * 5.2) * 0.1);
      harborLights[1].intensity = 38 * (0.92 + Math.cos(elapsedTime * 4.7) * 0.08);
      beaconGlowMat.emissive.setRGB(5.8 * pulse, 2.4 * pulse, 0.52 * pulse);

      for (const bu of buoys) {
        bu.mesh.position.y = getWaveHeightAt(bu.x, bu.z, elapsedTime) + 0.35;
      }

      const pickupRad = Math.max(10.5, shipBeam * 1.15);

      // Update floating supply crates & player collection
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

      // Update floating explosive powder barrels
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
