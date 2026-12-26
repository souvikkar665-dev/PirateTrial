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
import { sampleOceanHeight } from './ocean.js';
import { loadEnhancedShip } from './shipEnhancer.js';
import { TUTORIAL_SHIP_DEF } from './gameState.js';

const TUTORIAL_TARGET_LENGTH = 35;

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

  const gltf = await gltfLoader.loadAsync('/ship.glb');
  dracoLoader.dispose();
  const rawModel = gltf.scene;

  const uWindTime = uniform(0);
  const uWindStrength = uniform(1.0);

  let hullMesh = null;
  rawModel.traverse((obj) => {
    const lowerName = (obj.name || '').toLowerCase();
    // Always hide the flat baked-in static water mesh so live Gerstner ocean rules
    if (lowerName.includes('water')) {
      obj.visible = false;
      return;
    }
    if (obj.isMesh && obj.material) {
      const mName = (Array.isArray(obj.material) ? obj.material[0]?.name : obj.material?.name || '').toLowerCase();
      if (mName.includes('water')) {
        obj.visible = false;
        return;
      }

      obj.castShadow = true;
      obj.receiveShadow = true;

      if (lowerName.includes('ghost')) {
        // Keep the ghost/weathered tutorial look subtly glowing on the starter wreck
        obj.material = new THREE.MeshStandardNodeMaterial({
          color: 0x5be8c8,
          emissive: new THREE.Color(0.28, 1.45, 1.15),
          transparent: true,
          opacity: 0.42,
          roughness: 0.35,
          depthWrite: false,
        });
        return;
      }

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
  const draftOffset = 0.55;
  rawModel.position.set(-scaledCenter.x, -scaledBox.min.y - draftOffset, -scaledCenter.z);
  hullTiltGroup.add(rawModel);
  if (rawSize.x > rawSize.z) {
    hullTiltGroup.rotation.y = Math.PI / 2;
  }

  // 3 swinging amber lanterns
  const lanternConfigs = [
    { name: 'BowLantern', mountPos: new THREE.Vector3(0, 6.9 - draftOffset, 12.2), chainLen: 0.72, baseIntensity: 42, phase: 0.4, bulbRadius: 0.27 },
    { name: 'MidDeckLantern', mountPos: new THREE.Vector3(2.65, 9.6 - draftOffset, 0.2), chainLen: 0.68, baseIntensity: 46, phase: 2.1, bulbRadius: 0.29 },
    { name: 'SternCabinLantern', mountPos: new THREE.Vector3(0, 14.1 - draftOffset, -16.1), chainLen: 0.80, baseIntensity: 54, phase: 4.3, bulbRadius: 0.35 },
  ];
  const chainGeo = new THREE.CylinderGeometry(0.035, 0.035, 1, 6);
  const ironMat = new THREE.MeshStandardNodeMaterial({ color: 0x16181c, roughness: 0.18, metalness: 0.9, envMapIntensity: 1.9 });
  const bulbGeo = new THREE.SphereGeometry(1, 14, 14);
  const capGeo = new THREE.ConeGeometry(1.18, 0.95, 6);
  const lanterns = lanternConfigs.map((cfg) => {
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
    const light = new THREE.PointLight(0xff841f, cfg.baseIntensity, 28, 2);
    lanternBody.add(light);
    const bulbMat = new THREE.MeshStandardNodeMaterial({
      color: 0x000000,
      emissive: new THREE.Color(5.2, 2.0, 0.36),
      roughness: 0.2,
    });
    const bulb = new THREE.Mesh(bulbGeo, bulbMat);
    bulb.scale.setScalar(cfg.bulbRadius);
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
      hdrColor: [5.2, 2.0, 0.36],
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

  return {
    hullGroup: hullTiltGroup,
    hullMesh,
    hullLocalBox,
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
        if (o.isMesh && o.geometry) o.geometry.dispose();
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

  // WASD keyboard controls (never interfere with mouse drag / wheel / +/- zoom)
  const keys = { w: false, s: false, a: false, d: false };
  let controlsLocked = false;
  const onKey = (e, down) => {
    const k = e.key.toLowerCase();
    if (k === 'arrowup' || k === 'arrowdown' || k === 'arrowleft' || k === 'arrowright') {
      e.preventDefault();
    }
    if (k === 'w' || k === 'arrowup') keys.w = down;
    if (k === 's' || k === 'arrowdown') keys.s = down;
    if (k === 'a' || k === 'arrowleft') keys.a = down;
    if (k === 'd' || k === 'arrowright') keys.d = down;
  };
  window.addEventListener('keydown', (e) => onKey(e, true));
  window.addEventListener('keyup', (e) => onKey(e, false));
  window.addEventListener('blur', () => {
    keys.w = keys.s = keys.a = keys.d = false;
  });

  // Weighty naval physics state
  let speed = 1.6;
  let turnRate = 0;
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

  // Dynamic buoyancy & ocean wake dimensions updated cleanly on ship swap
  let bowLocalZ = 6.4;
  let sternLocalZ = -11.0;
  let halfBeam = 4.0;
  let wakeHalfBeam = 4.1;
  let wakeHalfLen = 9.2;
  let collisionRadius = 7.5;

  const syncHullMetrics = (vis, def) => {
    const len = vis.dimensions.length || def.length || 35;
    const beam = vis.dimensions.beam || len * 0.35;
    bowLocalZ = len * 0.24;
    sternLocalZ = -len * 0.30;
    halfBeam = Math.max(3.2, beam * 0.36);
    wakeHalfBeam = Math.max(3.4, beam * 0.42);
    wakeHalfLen = Math.max(7.2, len * 0.28);
    collisionRadius = Math.max(6.2, beam * 0.65);
  };
  syncHullMetrics(currentVisual, currentDef);

  function applyRecoilImpulse(rollImpulse = 0, pitchImpulse = 0) {
    recoilRollVel += rollImpulse;
    recoilPitchVel += pitchImpulse;
  }

  let collisionResolver = null;
  let onSwapCallback = null;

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
    setCollisionResolver(fn) {
      collisionResolver = fn;
    },
    setOnSwapCallback(fn) {
      onSwapCallback = fn;
    },
    setControlsLocked(locked) {
      controlsLocked = locked;
      if (locked) keys.w = keys.s = keys.a = keys.d = false;
    },
    hasMoveInput: () => keys.w || keys.s || keys.a || keys.d,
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
    getLanternWorldPositions: () => currentVisual.lanterns.map((l) => l.worldPos),
    update(elapsedTime, delta) {
      prevPos.copy(shipPivot.position);

      const maxSpd = currentDef.maxSpeed ?? 13.5;
      const revSpd = currentDef.reverseSpeed ?? 5.5;
      const accelRate = currentDef.accel ?? 7.4;
      const agility = currentDef.agility ?? 0.46;

      const throttle = controlsLocked ? 0 : (keys.w ? 1 : 0) - (keys.s ? 1 : 0);
      const steer = controlsLocked ? 0 : (keys.a ? 1 : 0) - (keys.d ? 1 : 0);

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
        const hit = collisionResolver(shipPivot.position, collisionRadius, velocity);
        if (hit) {
          speed *= 0.45;
        }
      }

      // Live Gerstner buoyancy
      const hullMidZ = (bowLocalZ + sternLocalZ) * 0.5;
      const hullLenSpan = bowLocalZ - sternLocalZ;
      const px = shipPivot.position.x;
      const pz = shipPivot.position.z;
      const hBow = sampleOceanHeight(px + forward.x * bowLocalZ, pz + forward.z * bowLocalZ, elapsedTime);
      const hStern = sampleOceanHeight(px + forward.x * sternLocalZ, pz + forward.z * sternLocalZ, elapsedTime);
      const hMidX = px + forward.x * hullMidZ;
      const hMidZ = pz + forward.z * hullMidZ;
      const hPort = sampleOceanHeight(hMidX + port.x * halfBeam, hMidZ + port.z * halfBeam, elapsedTime);
      const hStbd = sampleOceanHeight(hMidX + starboard.x * halfBeam, hMidZ + starboard.z * halfBeam, elapsedTime);
      const hCenter = sampleOceanHeight(hMidX, hMidZ, elapsedTime);

      const targetHeave = (hBow + hStern + hPort + hStbd + hCenter * 2) / 6 - 0.12;
      const throttlePitch = -THREE.MathUtils.clamp(speed / maxSpd, -0.3, 1.0) * 0.032;
      const targetPitch = -Math.atan2(hBow - hStern, hullLenSpan) * 0.85 + throttlePitch;
      const turnHeel = turnRate * Math.min(Math.abs(speed) / 6.0 + 0.3, 1.3) * 0.24;
      const targetRoll = Math.atan2(hPort - hStbd, halfBeam * 2) * 0.88 + turnHeel;

      const springK = 26.0;
      const springC = 5.4;
      recoilRollVel += (-springK * recoilRoll - springC * recoilRollVel) * delta;
      recoilPitchVel += (-springK * recoilPitch - springC * recoilPitchVel) * delta;
      recoilRoll = THREE.MathUtils.clamp(recoilRoll + recoilRollVel * delta, -0.22, 0.22);
      recoilPitch = THREE.MathUtils.clamp(recoilPitch + recoilPitchVel * delta, -0.16, 0.16);

      const damp = 1 - Math.exp(-delta * 2.5);
      const prevPitch = currentPitch;
      const prevRoll = currentRoll;
      currentHeave += (targetHeave - currentHeave) * damp;
      currentPitch += (targetPitch - currentPitch) * damp;
      currentRoll += (targetRoll - currentRoll) * damp;

      shipPivot.position.y = currentHeave;
      shipPivot.rotation.y = heading;
      currentVisual.hullGroup.rotation.x = currentPitch + recoilPitch;
      currentVisual.hullGroup.rotation.z = currentRoll + recoilRoll;
      currentVisual.hullGroup.updateMatrixWorld(true);

      deltaPos.subVectors(shipPivot.position, prevPos);
      velocity.y = delta > 0 ? deltaPos.y / delta : 0;

      if (currentVisual.uWindTime) {
        const windGust = 0.88 + Math.sin(elapsedTime * 1.1) * 0.16 + Math.sin(elapsedTime * 2.7) * 0.08;
        currentVisual.uWindTime.value = elapsedTime;
        currentVisual.uWindStrength.value = windGust + Math.max(0, speed) * 0.045;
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
        l.bulb.scale.setScalar(l.bulbRadius * (0.94 + flicker * 0.06));
        const hdr = l.hdrColor || [5.2, 2.0, 0.36];
        l.bulbMat.emissive.setRGB(hdr[0] * flicker, hdr[1] * flicker, hdr[2] * flicker);
        l.lanternBody.getWorldPosition(l.worldPos);
      }

      return avgFlicker / Math.max(1, currentVisual.lanterns.length);
    },
  };

  return shipController;
}
