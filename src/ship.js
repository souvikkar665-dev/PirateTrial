import * as THREE from 'three/webgpu';
import {
  attribute,
  cos,
  float,
  positionLocal,
  sin,
  smoothstep,
  uniform,
  vec3,
} from 'three/tsl';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { DRACOLoader } from 'three/addons/loaders/DRACOLoader.js';
import { getWaveHeightAt, createShipWakeRibbon } from './ocean.js';
import { loadEnhancedShip } from './shipEnhancer.js';
import { TUTORIAL_SHIP_DEF } from './gameState.js';
import { initInput, isHeld } from './input.js';
import { safeLoadAsset, createFallbackShipGltf } from './safeLoad.js';
import { extractHullShape, updateHullMaskSlot } from './hullMask.js';
import { createBuoyancyState, resetBuoyancyState, stepHullBuoyancy } from './buoyancy.js';
import { loadLanternPrototype, createLanternInstance } from './lanternAsset.js';

const TUTORIAL_TARGET_LENGTH = 35;
const GHOST_NAME_RE = /ghost|trail|ribbon|aura|spirit|vfx|effect|water|wake|flare|flashlight|beam|quad/i;

/**
 * Returns true if a mesh or material on tutorial /ship.glb represents a
 * ghostly ribbon, trail, translucent aura, unlit glow, or mint-green VFX sheet
 * that should be permanently hidden.
 */
function isGhostOrRibbonMesh(obj) {
  const lowerName = (obj.name || '').toLowerCase();
  if (GHOST_NAME_RE.test(lowerName)) return true;

  if (!obj.isMesh || !obj.material) return false;
  const isSail = lowerName.includes('sail');
  const isHull = lowerName.includes('ship') || lowerName.includes('hull') || lowerName.includes('mast') || lowerName.includes('cannon') || lowerName.includes('lantern');
  const mats = Array.isArray(obj.material) ? obj.material : [obj.material];

  for (const mat of mats) {
    if (!mat) continue;
    const mName = (mat.name || '').toLowerCase();
    if (GHOST_NAME_RE.test(mName)) return true;
    if (mat.isMeshBasicMaterial) return true;
    if (mat.blending === THREE.AdditiveBlending) return true;

    const c = mat.color;
    const em = mat.emissive;
    const isMintColor =
      c && c.g > 0.65 && c.b > 0.65 && c.r < Math.min(c.g, c.b) * 0.92;
    const isMintEmissive = em && em.g > 0.65 && em.b > 0.65;
    if (isMintColor || isMintEmissive) return true;

    // Hide ghostly translucent/untextured overlays without touching opaque wood, sails, or lantern bulbs
    if (!isSail && !isHull) {
      if (mat.transparent && (mat.opacity ?? 1) < 0.95) return true;
      const hasEmissiveVal = em && (em.r > 0.08 || em.g > 0.08 || em.b > 0.08);
      if (hasEmissiveVal && !mat.emissiveMap) return true;
    } else if (!isSail && mat.transparent && (mat.opacity ?? 1) < 0.72) {
      return true;
    }
  }
  return false;
}

/**
 * Computes per-vertex yardarm pin attribute ('aSailPin') for tutorial /ship.glb Sails_0.
 */
function addSailPinAttribute(geometry) {
  const pos = geometry.attributes.position;
  const count = pos.count;
  const index = geometry.index;

  const parent = new Int32Array(count);
  for (let i = 0; i < count; i++) parent[i] = i;

  const find = (x) => {
    while (parent[x] !== x) {
      parent[x] = parent[parent[x]];
      x = parent[x];
    }
    return x;
  };
  const union = (a, b) => {
    const ra = find(a);
    const rb = find(b);
    if (ra !== rb) parent[ra] = rb;
  };

  const spatialMap = new Map();
  for (let i = 0; i < count; i++) {
    const key = `${Math.round(pos.getX(i) * 40)}_${Math.round(pos.getY(i) * 40)}_${Math.round(pos.getZ(i) * 40)}`;
    const prev = spatialMap.get(key);
    if (prev !== undefined) union(i, prev);
    else spatialMap.set(key, i);
  }

  if (index) {
    for (let i = 0; i < index.count; i += 3) {
      union(index.getX(i), index.getX(i + 1));
      union(index.getX(i + 1), index.getX(i + 2));
    }
  } else {
    for (let i = 0; i < count; i += 3) {
      union(i, i + 1);
      union(i + 1, i + 2);
    }
  }

  const minX = new Map();
  const maxX = new Map();
  for (let i = 0; i < count; i++) {
    const r = find(i);
    const lx = pos.getX(i);
    if (minX.get(r) === undefined || lx < minX.get(r)) minX.set(r, lx);
    if (maxX.get(r) === undefined || lx > maxX.get(r)) maxX.set(r, lx);
  }

  const pinWeights = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const r = find(i);
    const lo = minX.get(r);
    const hi = maxX.get(r);
    const span = Math.max(hi - lo, 0.25);
    const distFromTop = Math.max(0, Math.min(1, (hi - pos.getX(i)) / span));
    const t = Math.max(0, Math.min(1, (distFromTop - 0.06) / 0.62));
    pinWeights[i] = t * t * (3 - 2 * t);
  }
  geometry.setAttribute('aSailPin', new THREE.BufferAttribute(pinWeights, 1));
}

/**
 * Loads the original /ship.glb vessel for Stage 1 (Opening Storm Tutorial),
 * keeping baked-in static water hidden while retaining its eerie weathered
 * ghost character aesthetic, billowing TSL sails, and swinging amber lanterns.
 */
async function buildTutorialShipVisual() {
  const gltfLoader = new GLTFLoader();
  const dracoLoader = new DRACOLoader();
  dracoLoader.setDecoderPath('https://www.gstatic.com/draco/versioned/decoders/1.5.7/');
  gltfLoader.setDRACOLoader(dracoLoader);

  const [gltf, lanternProto] = await Promise.all([
    safeLoadAsset(gltfLoader.loadAsync('./ship.glb'), null, 30000, './ship.glb'),
    loadLanternPrototype(),
  ]);
  dracoLoader.dispose();
  const rawModel = gltf?.scene ? gltf.scene : createFallbackShipGltf().scene;

  const uWindTime = uniform(0);
  const uWindStrength = uniform(1.0);

  let hullMesh = null;
  rawModel.traverse((obj) => {
    const lowerName = (obj.name || '').toLowerCase();

    // Permanently hide baked water, floating mint-green ghost ribbons, trails, auras & unlit VFX
    if (isGhostOrRibbonMesh(obj)) {
      obj.visible = false;
      obj.castShadow = false;
      obj.receiveShadow = false;
      return;
    }

    if (obj.isMesh && obj.material) {
      obj.castShadow = true;
      obj.receiveShadow = true;

      if (lowerName.includes('ship') && !hullMesh) {
        hullMesh = obj;
      }

      if (lowerName.includes('sail')) {
        addSailPinAttribute(obj.geometry);
        const origMat = Array.isArray(obj.material) ? obj.material[0] : obj.material;
        const sailMat = new THREE.MeshStandardNodeMaterial({
          map: origMat?.map ?? null,
          color: origMat?.color ? origMat.color.clone() : new THREE.Color(0xc2beb5),
          alphaTest: origMat?.alphaTest ?? 0.08,
          side: THREE.DoubleSide,
          roughness: 0.24,
          metalness: 0.05,
          envMapIntensity: 1.9,
        });
        const pin = attribute('aSailPin', 'float');
        const gust = sin(uWindTime.mul(1.75).add(positionLocal.y.mul(0.55))).mul(0.5).add(0.5);
        const ripple = sin(uWindTime.mul(5.8).add(positionLocal.x.mul(1.9)).add(positionLocal.z.mul(1.4))).mul(0.11);
        const snap = cos(uWindTime.mul(9.4).add(positionLocal.z.mul(3.1)).sub(positionLocal.x.mul(1.6))).mul(0.055);
        const forwardBillow = float(-0.32).sub(gust.mul(0.42)).add(ripple).add(snap).mul(uWindStrength).mul(pin);
        const sideFlutter = sin(uWindTime.mul(4.2).add(positionLocal.x.mul(1.5)).add(positionLocal.y.mul(0.9))).mul(0.09).mul(uWindStrength).mul(pin);
        const bellyCurve = smoothstep(float(0.0), float(0.75), pin);
        sailMat.positionNode = positionLocal.add(vec3(float(0.0), forwardBillow.mul(bellyCurve), sideFlutter));
        obj.material = sailMat;
        return;
      }

      const materials = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const mat of materials) {
        if (!mat) continue;
        const mn = (mat.name || '').toLowerCase();
        mat.envMapIntensity = 1.9;
        if (mn.includes('metal') || mn.includes('iron') || mn.includes('cannon')) {
          mat.roughness = 0.16;
          mat.metalness = 0.88;
        } else {
          mat.roughness = 0.19;
          mat.metalness = 0.16;
          if (mat.emissiveMap) mat.emissiveIntensity = 1.95;
        }
        mat.needsUpdate = true;
      }
    }
  });

  rawModel.updateMatrixWorld(true);
  const measureTarget = hullMesh || rawModel;
  const rawBox = new THREE.Box3().setFromObject(measureTarget);
  const rawSize = rawBox.getSize(new THREE.Vector3());
  const scaleFactor = TUTORIAL_TARGET_LENGTH / Math.max(rawSize.x, rawSize.z, 0.001);
  rawModel.scale.setScalar(scaleFactor);
  rawModel.updateMatrixWorld(true);

  const scaledBox = new THREE.Box3().setFromObject(measureTarget);
  const scaledCenter = scaledBox.getCenter(new THREE.Vector3());
  const scaledSize = scaledBox.getSize(new THREE.Vector3());

  const hullTiltGroup = new THREE.Group();
  hullTiltGroup.name = 'PirateShipHullTilt';
  // Bottom 10% keel submerged below y = 0; 90% (full wooden hull, gunports & deck) sits ABOVE water
  const hullHeight = scaledBox.max.y - scaledBox.min.y;
  const draftOffset = hullHeight * 0.10;
  rawModel.userData.seatOffsetY = -scaledBox.min.y - draftOffset;
  rawModel.userData.hullHeight = hullHeight;
  hullTiltGroup.userData.seatOffsetY = rawModel.userData.seatOffsetY;
  hullTiltGroup.userData.hullHeight = hullHeight;
  rawModel.position.set(-scaledCenter.x, rawModel.userData.seatOffsetY, -scaledCenter.z);
  hullTiltGroup.add(rawModel);
  if (rawSize.x > rawSize.z) {
    hullTiltGroup.rotation.y = Math.PI / 2;
  }

  // 3 swinging amber lanterns (intensity 16–20, distance 24) using lantern.glb with safe fallback
  const lanternConfigs = [
    { name: 'BowLantern', mountPos: new THREE.Vector3(0, 6.9 - draftOffset, 12.2), chainLen: 0.72, baseIntensity: 16, phase: 0.4, bulbRadius: 0.24 },
    { name: 'MidDeckLantern', mountPos: new THREE.Vector3(2.65, 9.6 - draftOffset, 0.2), chainLen: 0.68, baseIntensity: 18, phase: 2.1, bulbRadius: 0.26 },
    { name: 'SternCabinLantern', mountPos: new THREE.Vector3(0, 14.1 - draftOffset, -16.1), chainLen: 0.80, baseIntensity: 20, phase: 4.3, bulbRadius: 0.30 },
  ];
  const chainGeo = lanternProto ? null : new THREE.CylinderGeometry(0.035, 0.035, 1, 6);
  const ironMat = lanternProto ? null : new THREE.MeshStandardNodeMaterial({ color: 0x16181c, roughness: 0.22, metalness: 0.85, envMapIntensity: 1.5 });
  const bulbGeo = lanternProto ? null : new THREE.SphereGeometry(1, 14, 14);
  const capGeo = lanternProto ? null : new THREE.ConeGeometry(1.18, 0.95, 6);
  const lanterns = lanternConfigs.map((cfg) => {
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
          height: cfg.bulbRadius * 4.8,
          hangFromTop: true,
          colorHex: 0xff841f,
          hdrColor: [3.6, 1.45, 0.35],
          emissiveIntensity: 0.85,
          envMapIntensity: 1.35,
        })
      : null;

    if (glbLantern) {
      lanternBody.position.y = glbLantern.centerY;
      pendulumPivot.add(glbLantern.group);
      pendulumPivot.add(lanternBody);
      light = new THREE.PointLight(0xff841f, cfg.baseIntensity, 24, 2);
      lanternBody.add(light);
      bulbMat = glbLantern.primaryEmissiveMat;
      emissiveMats = glbLantern.emissiveMats;
    } else {
      const chain = new THREE.Mesh(chainGeo, ironMat);
      chain.scale.y = cfg.chainLen;
      chain.position.y = -cfg.chainLen * 0.5;
      pendulumPivot.add(chain);
      lanternBody.position.y = -cfg.chainLen;
      pendulumPivot.add(lanternBody);
      light = new THREE.PointLight(0xff841f, cfg.baseIntensity, 24, 2);
      lanternBody.add(light);
      bulbMat = new THREE.MeshStandardNodeMaterial({
        color: 0xff841f,
        emissive: new THREE.Color(3.6, 1.45, 0.35),
        roughness: 0.2,
      });
      bulb = new THREE.Mesh(bulbGeo, bulbMat);
      bulb.scale.setScalar(cfg.bulbRadius);
      lanternBody.add(bulb);
      const cap = new THREE.Mesh(capGeo, ironMat);
      cap.scale.setScalar(cfg.bulbRadius);
      cap.position.y = cfg.bulbRadius * 1.05;
      lanternBody.add(cap);
    }

    hullTiltGroup.add(pendulumPivot);
    return {
      ...cfg,
      colorHex: 0xff841f,
      pendulumPivot,
      lanternBody,
      light,
      bulb,
      bulbMat,
      emissiveMats,
      hdrColor: [3.6, 1.45, 0.35],
      swayX: 0,
      swayZ: 0,
      velX: 0,
      velZ: 0,
      worldPos: new THREE.Vector3(),
    };
  });

  hullTiltGroup.updateMatrixWorld(true);
  const hullLocalBox = new THREE.Box3();
  if (hullMesh) {
    hullMesh.geometry.computeBoundingBox();
    const mLocal = new THREE.Matrix4().copy(hullTiltGroup.matrixWorld).invert().multiply(hullMesh.matrixWorld);
    hullLocalBox.copy(hullMesh.geometry.boundingBox).applyMatrix4(mLocal);
  } else {
    hullLocalBox.set(new THREE.Vector3(-5.7, 0, -17.5), new THREE.Vector3(5.7, 27, 17.5));
  }
  const hullShape = extractHullShape(hullTiltGroup, hullLocalBox);

  return {
    hullGroup: hullTiltGroup,
    hullMesh,
    hullLocalBox,
    capsule: hullShape.capsule,
    hullMask: hullShape.hullMask,
    dimensions: {
      length: Math.max(scaledSize.x, scaledSize.z),
      beam: Math.min(scaledSize.x, scaledSize.z),
      height: scaledSize.y,
    },
    muzzleData: null, // Signals cannons.js to use the built-in /ship.glb cannon detector
    lanterns,
    uWindTime,
    uWindStrength,
    dispose() {
      hullTiltGroup.traverse((o) => {
        if (!o.isMesh) return;
        if (o.geometry && !o.userData?.sharedAssetGeo) o.geometry.dispose();
        if (o.userData?.sharedAssetGeo) {
          const mats = Array.isArray(o.material) ? o.material : [o.material];
          for (const m of mats) m?.dispose?.();
        }
      });
    },
  };
}

/**
 * Loads the player ship controller starting in the Tutorial /ship.glb vessel,
 * with seamless live hot-swapping (`swapToShip`) into any of the 6 fleet ships
 * while preserving exact position, heading, camera orbit angle, and zoom.
 */
export async function loadShip(scene, initialOptions = {}) {
  const shipPivot = new THREE.Group();
  shipPivot.name = 'PirateShipPivot';
  scene.add(shipPivot);

  let currentVisual = await buildTutorialShipVisual();
  let currentDef = TUTORIAL_SHIP_DEF;
  shipPivot.add(currentVisual.hullGroup);

  // Initial spawn facing straight north (-Z) toward the glowing Harbor Dock beacon
  let heading = initialOptions.heading ?? Math.PI;
  shipPivot.position.set(initialOptions.x ?? 0, 0, initialOptions.z ?? 0);
  shipPivot.rotation.y = heading;

  // Centralized e.code sailing controls (via src/input.js — zero conflicting listeners!)
  initInput();
  let controlsLocked = false;
  const readMoveKeys = () => ({
    w: isHeld('KeyW', 'ArrowUp'),
    s: isHeld('KeyS', 'ArrowDown'),
    a: isHeld('KeyA', 'ArrowLeft'),
    d: isHeld('KeyD', 'ArrowRight'),
  });

  // Weighty naval physics state
  let speed = 1.6;
  let turnRate = 0;
  const buoyancy = createBuoyancyState(0);
  let currentHeave = 0;
  let currentPitch = 0;
  let currentRoll = 0;
  let recoilRollVel = 0;
  let recoilPitchVel = 0;
  let recoilRoll = 0;
  let recoilPitch = 0;

  const forward = new THREE.Vector3(Math.sin(heading), 0, Math.cos(heading));
  const port = new THREE.Vector3(Math.cos(heading), 0, -Math.sin(heading));
  const starboard = new THREE.Vector3(-port.x, 0, -port.z);
  const velocity = new THREE.Vector3();
  const prevPos = shipPivot.position.clone();
  const deltaPos = new THREE.Vector3();

  // Dynamic 4-point wave-probe hull span & waterline wake metrics synced on swap
  let halfLength = 14.0;
  let halfWidth = 4.2;
  let wakeHalfBeam = 3.9;
  let wakeHalfLen = 10.5;
  let collisionRadius = 7.5;

  const wakeRibbon = createShipWakeRibbon(scene, {
    name: 'PlayerWakeRibbon',
    beam: currentVisual.dimensions.beam,
    halfLength: currentVisual.dimensions.length * 0.5,
  });

  const syncHullMetrics = (vis, def) => {
    const len = vis.dimensions.length || def.length || 35;
    const beam = vis.dimensions.beam || len * 0.35;
    halfLength = Math.max(8.5, len * 0.38);
    halfWidth = Math.max(3.0, beam * 0.44);
    wakeHalfBeam = Math.max(3.2, beam * 0.44);
    wakeHalfLen = Math.max(7.6, len * 0.36);
    collisionRadius = Math.max(6.2, beam * 0.65);
    wakeRibbon.setDimensions(beam, len * 0.5);
  };
  syncHullMetrics(currentVisual, currentDef);

  function applyRecoilImpulse(rollImpulse = 0, pitchImpulse = 0) {
    recoilRollVel += rollImpulse;
    recoilPitchVel += pitchImpulse;
  }

  let collisionResolver = null;
  let onSwapCallback = null;
  let onRockImpactCallback = null;
  let rockImpactCooldown = 0;
  let manualSteerInput = 0; // -1 starboard .. +1 port (from interactive helm wheel drag)
  let rudderAngle = 0;      // smoothed -1..+1 ratio synced to ship's wheel rotation

  const _lanternPosArr = [];
  const _lanternColArr = [];
  const shipController = {
    position: shipPivot.position,
    group: shipPivot,
    get hullGroup() {
      return currentVisual.hullGroup;
    },
    get hullMesh() {
      return currentVisual.hullMesh;
    },
    get hullLocalBox() {
      return currentVisual.hullLocalBox;
    },
    get dimensions() {
      return currentVisual.dimensions;
    },
    get shipDef() {
      return currentDef;
    },
    get collisionRadius() {
      return collisionRadius;
    },
    get capsule() {
      return currentVisual.capsule;
    },
    get hullMask() {
      return currentVisual.hullMask;
    },
    setSpeed(v) {
      speed = v;
    },
    setCollisionResolver(fn) {
      collisionResolver = fn;
    },
    setOnRockImpactCallback(fn) {
      onRockImpactCallback = fn;
    },
    setOnSwapCallback(fn) {
      onSwapCallback = fn;
    },
    setControlsLocked(locked) {
      controlsLocked = locked;
      if (locked) {
        manualSteerInput = 0;
      }
    },
    setManualSteer(steerValue) {
      manualSteerInput = THREE.MathUtils.clamp(steerValue, -1, 1);
    },
    getRudderAngle: () => rudderAngle,
    getHeading: () => heading,
    hasMoveInput: () => {
      const k = readMoveKeys();
      return k.w || k.s || k.a || k.d || Math.abs(manualSteerInput) > 0.05;
    },
    applyRecoilImpulse,
    teleportTo(x, z, newHeading = Math.PI) {
      shipPivot.position.x = x;
      shipPivot.position.z = z;
      heading = newHeading;
      speed = 0;
      turnRate = 0;
      velocity.set(0, 0, 0);
      shipPivot.rotation.y = heading;
      forward.set(Math.sin(heading), 0, Math.cos(heading));
      port.set(Math.cos(heading), 0, -Math.sin(heading));
      starboard.set(-port.x, 0, -port.z);
      prevPos.copy(shipPivot.position);
      deltaPos.set(0, 0, 0);
      resetBuoyancyState(buoyancy, currentHeave);
      wakeRibbon.reset();
    },
    async swapToShip(shipDef) {
      const nextVisual = await loadEnhancedShip(shipDef, { isPlayer: true, sailTheme: 'player' });
      const oldVisual = currentVisual;
      shipPivot.remove(oldVisual.hullGroup);
      oldVisual.dispose();

      currentVisual = nextVisual;
      currentDef = shipDef;
      nextVisual.hullGroup.rotation.x = currentPitch + recoilPitch;
      nextVisual.hullGroup.rotation.z = currentRoll + recoilRoll;
      shipPivot.add(nextVisual.hullGroup);
      syncHullMetrics(nextVisual, shipDef);

      if (onSwapCallback) {
        onSwapCallback(shipController, nextVisual.muzzleData, shipDef);
      }
      return nextVisual;
    },
    getVelocity: () => velocity,
    getTransform: () => ({
      position: shipPivot.position,
      quaternion: shipPivot.quaternion,
      heading,
      forward,
      port,
      starboard,
      velocity,
      speed,
      hullLocalBox: currentVisual.hullLocalBox,
    }),
    getMotionState: () => ({
      position: shipPivot.position,
      forward,
      right: port,
      port,
      starboard,
      velocity,
      speed,
      heading,
      deltaPos,
      wakeHalfBeam,
      wakeHalfLen,
    }),
    getLanternWorldPositions: () => {
      const ls = currentVisual.lanterns;
      _lanternPosArr.length = ls.length;
      for (let i = 0; i < ls.length; i++) _lanternPosArr[i] = ls[i].worldPos;
      return _lanternPosArr;
    },
    getLanternColors: () => {
      const ls = currentVisual.lanterns;
      _lanternColArr.length = ls.length;
      for (let i = 0; i < ls.length; i++) _lanternColArr[i] = ls[i].colorHex ?? 0xff841f;
      return _lanternColArr;
    },
    getSpeed: () => speed,
    update(elapsedTime, delta) {
      prevPos.copy(shipPivot.position);
      if (rockImpactCooldown > 0) rockImpactCooldown = Math.max(0, rockImpactCooldown - delta);

      const maxSpd = currentDef.maxSpeed ?? 13.5;
      const revSpd = currentDef.reverseSpeed ?? 5.5;
      const accelRate = currentDef.accel ?? 7.4;
      const agility = currentDef.agility ?? 0.46;

      const k = readMoveKeys();
      const throttle = controlsLocked ? 0 : (k.w ? 1 : 0) - (k.s ? 1 : 0);
      const keySteer = (k.a ? 1 : 0) - (k.d ? 1 : 0);
      const steer = controlsLocked ? 0 : (keySteer !== 0 ? keySteer : manualSteerInput);
      rudderAngle += (steer - rudderAngle) * (1 - Math.exp(-delta * 6.5));

      const accel = throttle > 0 ? accelRate : throttle < 0 ? accelRate * 0.72 : 0;
      speed += throttle * accel * delta;
      speed *= Math.exp(-delta * (throttle === 0 ? 0.62 : 0.46));
      if (throttle === 0 && Math.abs(speed) < 0.75 && !controlsLocked) {
        speed += (0.75 - speed) * (1 - Math.exp(-delta * 0.35));
      }
      speed = THREE.MathUtils.clamp(speed, -revSpd, maxSpd);

      const steerAuthority = Math.max(0.48, Math.min(1.0, Math.abs(speed) / 4.5 + 0.36));
      const dirSign = speed >= -0.2 ? 1 : -1;
      const targetTurn = steer * agility * steerAuthority * dirSign;
      turnRate += (targetTurn - turnRate) * (1 - Math.exp(-delta * 2.4));
      heading += turnRate * delta;

      forward.set(Math.sin(heading), 0, Math.cos(heading));
      port.set(Math.cos(heading), 0, -Math.sin(heading));
      starboard.set(-port.x, 0, -port.z);

      velocity.set(forward.x * speed, 0, forward.z * speed);
      shipPivot.position.x += velocity.x * delta;
      shipPivot.position.z += velocity.z * delta;

      if (collisionResolver) {
        const hitInfo = collisionResolver(shipPivot.position, collisionRadius, velocity);
        if (hitInfo && (hitInfo === true || hitInfo.hit)) {
          const impactSpeed = typeof hitInfo === 'object' ? (hitInfo.impactSpeed || Math.abs(speed)) : Math.abs(speed);
          if (impactSpeed > 1.8 && rockImpactCooldown <= 0 && onRockImpactCallback) {
            rockImpactCooldown = 0.55;
            onRockImpactCallback(hitInfo.impactPos || shipPivot.position.clone(), impactSpeed);
          }
          // Slide smoothly along cliff walls while losing forward punch on hard impacts
          speed *= impactSpeed > 4.0 ? 0.42 : 0.72;
        }
      }

      // 5-point mass-damped fixed-timestep FFT buoyancy (center, bow, stern, port, starboard)
      const throttlePitch = -THREE.MathUtils.clamp(speed / maxSpd, -0.3, 1.0) * 0.032;
      const turnHeel = turnRate * Math.min(Math.abs(speed) / 6.0 + 0.3, 1.3) * 0.24;
      const prevPitch = currentPitch;
      const prevRoll = currentRoll;
      stepHullBuoyancy(buoyancy, getWaveHeightAt, {
        x: shipPivot.position.x,
        z: shipPivot.position.z,
        fwdX: forward.x,
        fwdZ: forward.z,
        portX: port.x,
        portZ: port.z,
        hullLength: currentVisual.dimensions.length || currentDef.length || 35,
        hullBeam: currentVisual.dimensions.beam || 9,
        hullHeight: currentVisual.dimensions.height || 24,
        dt: delta,
        elapsedTime,
        throttlePitch,
        turnHeel,
      });

      const springK = 26.0;
      const springC = 5.4;
      recoilRollVel += (-springK * recoilRoll - springC * recoilRollVel) * delta;
      recoilPitchVel += (-springK * recoilPitch - springC * recoilPitchVel) * delta;
      recoilRoll = THREE.MathUtils.clamp(recoilRoll + recoilRollVel * delta, -0.22, 0.22);
      recoilPitch = THREE.MathUtils.clamp(recoilPitch + recoilPitchVel * delta, -0.16, 0.16);

      currentHeave = buoyancy.heave;
      currentPitch = buoyancy.pitch;
      currentRoll = buoyancy.roll;

      shipPivot.position.y = currentHeave;
      shipPivot.rotation.y = heading;
      currentVisual.hullGroup.rotation.x = currentPitch + recoilPitch;
      currentVisual.hullGroup.rotation.z = currentRoll + recoilRoll;
      currentVisual.hullGroup.updateMatrixWorld(true);
      updateHullMaskSlot(0, currentVisual.hullGroup, currentVisual.hullMask, true);

      deltaPos.subVectors(shipPivot.position, prevPos);
      velocity.y = delta > 0 ? deltaPos.y / delta : 0;

      wakeRibbon.update(elapsedTime, delta, shipPivot.position, forward, port, speed, maxSpd);

      if (currentVisual.uWindTime) {
        currentVisual.uWindTime.value = elapsedTime;
      }
      if (currentVisual.uWindStrength) {
        const windGust = 0.88 + Math.sin(elapsedTime * 1.1) * 0.16 + Math.sin(elapsedTime * 2.7) * 0.08;
        currentVisual.uWindStrength.value = windGust + Math.max(0, speed) * 0.045;
      }
      if (currentVisual.uShipSpeed) {
        currentVisual.uShipSpeed.value = speed;
      }

      const pitchVel = (currentPitch - prevPitch) / Math.max(delta, 0.001) + recoilPitchVel;
      const rollVel = (currentRoll - prevRoll) / Math.max(delta, 0.001) + recoilRollVel;

      let avgFlicker = 0;
      for (const l of currentVisual.lanterns) {
        const p = l.phase;
        const windX = Math.sin(elapsedTime * 2.8 + p) * 0.24 + Math.sin(elapsedTime * 6.1 + p) * 0.08;
        const windZ = Math.cos(elapsedTime * 2.3 + p) * 0.18 + turnRate * 0.45;
        const targetX = -(currentPitch + recoilPitch) * 0.85 - pitchVel * 0.22 + windX;
        const targetZ = -(currentRoll + recoilRoll) * 0.85 - rollVel * 0.22 + windZ;
        l.velX += ((targetX - l.swayX) * 14.0 - l.velX * 3.4) * delta;
        l.velZ += ((targetZ - l.swayZ) * 14.0 - l.velZ * 3.4) * delta;
        l.swayX = THREE.MathUtils.clamp(l.swayX + l.velX * delta, -0.45, 0.45);
        l.swayZ = THREE.MathUtils.clamp(l.swayZ + l.velZ * delta, -0.45, 0.45);
        l.pendulumPivot.rotation.x = l.swayX;
        l.pendulumPivot.rotation.z = l.swayZ;

        const flicker =
          1.0 +
          Math.sin(elapsedTime * 6.9 + p) * 0.14 +
          Math.sin(elapsedTime * 15.7 + p * 1.9) * 0.08 +
          Math.sin(elapsedTime * 28.3 + p * 0.7) * 0.05;
        avgFlicker += flicker;

        if (l.light) l.light.intensity = l.baseIntensity * flicker;
        if (l.bulb) l.bulb.scale.setScalar(l.bulbRadius * (0.94 + flicker * 0.06));
        const hdr = l.hdrColor || [3.5, 1.4, 0.35];
        if (l.emissiveMats && l.emissiveMats.length > 0) {
          for (let ei = 0; ei < l.emissiveMats.length; ei++) {
            l.emissiveMats[ei].emissive.setRGB(hdr[0] * flicker, hdr[1] * flicker, hdr[2] * flicker);
          }
        } else if (l.bulbMat?.emissive) {
          l.bulbMat.emissive.setRGB(hdr[0] * flicker, hdr[1] * flicker, hdr[2] * flicker);
        }
        l.lanternBody.getWorldPosition(l.worldPos);
      }

      return avgFlicker / Math.max(1, currentVisual.lanterns.length);
    },
  };

  return shipController;
}
