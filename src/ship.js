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

const TARGET_SHIP_LENGTH = 35;

/**
 * Computes a per-vertex yardarm pin attribute ('aSailPin') for Sails_0 by
 * grouping connected sail islands via quantized local position union-find.
 * In Sails_0 local space, +X is world UP, so the highest local X vertices of
 * each individual sail stay nailed to its yardarm (weight = 0.0) while the
 * sail belly and lower tattered hems billow freely (weight -> 1.0).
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

  // Merge coincident vertices so disconnected UV seams belong to the same sail island
  const spatialMap = new Map();
  for (let i = 0; i < count; i++) {
    const key = `${Math.round(pos.getX(i) * 40)}_${Math.round(pos.getY(i) * 40)}_${Math.round(pos.getZ(i) * 40)}`;
    const prev = spatialMap.get(key);
    if (prev !== undefined) union(i, prev);
    else spatialMap.set(key, i);
  }

  if (index) {
    for (let i = 0; i < index.count; i += 3) {
      const a = index.getX(i);
      const b = index.getX(i + 1);
      const c = index.getX(i + 2);
      union(a, b);
      union(b, c);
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
    const curMin = minX.get(r);
    const curMax = maxX.get(r);
    if (curMin === undefined || lx < curMin) minX.set(r, lx);
    if (curMax === undefined || lx > curMax) maxX.set(r, lx);
  }

  const pinWeights = new Float32Array(count);
  for (let i = 0; i < count; i++) {
    const r = find(i);
    const lo = minX.get(r);
    const hi = maxX.get(r);
    const span = Math.max(hi - lo, 0.25);
    const distFromTop = Math.max(0, Math.min(1, (hi - pos.getX(i)) / span));
    // Smooth yardarm anchor: top 12% locked tight, lower belly swells fully
    const t = Math.max(0, Math.min(1, (distFromTop - 0.06) / 0.62));
    pinWeights[i] = t * t * (3 - 2 * t);
  }

  geometry.setAttribute('aSailPin', new THREE.BufferAttribute(pinWeights, 1));
}

/**
 * Checks whether a GLB node/mesh belongs to cartoon ghost/spirit characters or
 * baked-in static water that must be hidden.
 */
function shouldHideMesh(obj) {
  const name = (obj.name || '').toLowerCase();
  const hideKeywords = [
    'water',
    'ghost',
    'spirit',
    'phantom',
    'wraith',
    'specter',
    'spectre',
    'spook',
    'cartoon',
  ];
  for (const kw of hideKeywords) {
    if (name.includes(kw)) return true;
  }

  if (obj.isMesh && obj.material) {
    const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
    for (const mat of mats) {
      const mName = (mat?.name || '').toLowerCase();
      if (mName.includes('ghost') || mName.includes('spirit') || mName.includes('water')) {
        return true;
      }
      // Hide any unexpected translucent emissive spirit mesh that isn't the ship sails
      if (!name.includes('sail') && mat.transparent && mat.opacity < 0.95) {
        return true;
      }
    }
  }
  return false;
}

/**
 * Loads /ship.glb, removes cartoon ghost & static water meshes, applies
 * rain-drenched PBR materials (roughness 0.15–0.24, envMapIntensity 1.9),
 * attaches TSL vertex-shader billowing sails (yardarms pinned), swinging amber
 * deck lanterns (#ff841f, distance 28), and full playable WASD naval physics.
 */
export async function loadShip(scene) {
  const gltfLoader = new GLTFLoader();
  const dracoLoader = new DRACOLoader();
  dracoLoader.setDecoderPath('https://www.gstatic.com/draco/versioned/decoders/1.5.7/');
  gltfLoader.setDRACOLoader(dracoLoader);

  const gltf = await gltfLoader.loadAsync('/ship.glb');
  const rawModel = gltf.scene;

  const uWindTime = uniform(0);
  const uWindStrength = uniform(1.0);

  let hullMesh = null;
  rawModel.traverse((obj) => {
    if (shouldHideMesh(obj)) {
      obj.visible = false;
      return;
    }

    if (obj.isMesh) {
      const lowerName = (obj.name || '').toLowerCase();
      obj.castShadow = true;
      obj.receiveShadow = true;

      if (lowerName.includes('ship') && !hullMesh) {
        hullMesh = obj;
      }

      // Dedicated TSL vertex-billowing NodeMaterial for sails (yardarms pinned!)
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

        // In Sails_0 local space: +X = world UP, -Y = world +Z (forward wind push!), -Z = world +X (port/stbd)
        const pin = attribute('aSailPin', 'float');
        const gust = sin(uWindTime.mul(1.75).add(positionLocal.y.mul(0.55)))
          .mul(0.5)
          .add(0.5);
        const ripple = sin(uWindTime.mul(5.8).add(positionLocal.x.mul(1.9)).add(positionLocal.z.mul(1.4)))
          .mul(0.11);
        const snap = cos(uWindTime.mul(9.4).add(positionLocal.z.mul(3.1)).sub(positionLocal.x.mul(1.6)))
          .mul(0.055);
        // Push sail belly forward (-local Y -> +world Z) with vertical arch & lively storm snap
        const forwardBillow = float(-0.32)
          .sub(gust.mul(0.42))
          .add(ripple)
          .add(snap)
          .mul(uWindStrength)
          .mul(pin);
        const sideFlutter = sin(uWindTime.mul(4.2).add(positionLocal.x.mul(1.5)).add(positionLocal.y.mul(0.9)))
          .mul(0.09)
          .mul(uWindStrength)
          .mul(pin);

        // Keep horizontal belly curve slightly deeper mid-span
        const bellyCurve = smoothstep(float(0.0), float(0.75), pin);
        sailMat.positionNode = positionLocal.add(
          vec3(float(0.0), forwardBillow.mul(bellyCurve), sideFlutter)
        );
        obj.material = sailMat;
        return;
      }

      // Rain-drenched wet wood, iron, cannon, rope, and deck PBR tuning
      const materials = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const mat of materials) {
        if (!mat) continue;
        const mName = (mat.name || '').toLowerCase();
        mat.envMapIntensity = 1.9;

        if (mName.includes('metal') || mName.includes('iron') || mName.includes('cannon')) {
          mat.roughness = 0.16;
          mat.metalness = 0.88;
        } else {
          // Soaked dark timber, wet rigging, and glistening deck planks
          mat.roughness = 0.19;
          mat.metalness = 0.16;
          if (mat.emissiveMap) {
            mat.emissiveIntensity = 1.95;
          }
        }
        mat.needsUpdate = true;
      }
    }
  });

  // Measure hull bounding box excluding hidden Water & Ghosts meshes
  rawModel.updateMatrixWorld(true);
  const measureTarget = hullMesh || rawModel;
  const rawBox = new THREE.Box3().setFromObject(measureTarget);
  const rawSize = rawBox.getSize(new THREE.Vector3());
  const horizontalLength = Math.max(rawSize.x, rawSize.z);
  const scaleFactor = TARGET_SHIP_LENGTH / Math.max(horizontalLength, 0.001);

  rawModel.scale.setScalar(scaleFactor);
  rawModel.updateMatrixWorld(true);

  const scaledBox = new THREE.Box3().setFromObject(measureTarget);
  const scaledCenter = scaledBox.getCenter(new THREE.Vector3());
  const scaledSize = scaledBox.getSize(new THREE.Vector3());

  const shipPivot = new THREE.Group();
  shipPivot.name = 'PirateShipPivot';

  const hullTiltGroup = new THREE.Group();
  hullTiltGroup.name = 'PirateShipHullTilt';

  const draftOffset = 0.55;
  rawModel.position.set(
    -scaledCenter.x,
    -scaledBox.min.y - draftOffset,
    -scaledCenter.z
  );
  hullTiltGroup.add(rawModel);

  if (rawSize.x > rawSize.z) {
    hullTiltGroup.rotation.y = Math.PI / 2;
  }
  shipPivot.add(hullTiltGroup);

  // 3 swinging physical deck lanterns (#ff841f, distance: 28) on pendulum pivot groups
  const lanternConfigs = [
    {
      name: 'BowLantern',
      mountPos: new THREE.Vector3(0, 6.9 - draftOffset, 12.2),
      chainLen: 0.72,
      baseIntensity: 42,
      phase: 0.4,
      bulbRadius: 0.27,
    },
    {
      name: 'MidDeckLantern',
      mountPos: new THREE.Vector3(2.65, 9.6 - draftOffset, 0.2),
      chainLen: 0.68,
      baseIntensity: 46,
      phase: 2.1,
      bulbRadius: 0.29,
    },
    {
      name: 'SternCabinLantern',
      mountPos: new THREE.Vector3(0, 14.1 - draftOffset, -16.1),
      chainLen: 0.80,
      baseIntensity: 54,
      phase: 4.3,
      bulbRadius: 0.35,
    },
  ];

  const chainGeo = new THREE.CylinderGeometry(0.035, 0.035, 1, 6);
  const ironMat = new THREE.MeshStandardNodeMaterial({
    color: 0x16181c,
    roughness: 0.18,
    metalness: 0.9,
    envMapIntensity: 1.9,
  });
  const bulbGeo = new THREE.SphereGeometry(1, 14, 14);
  const capGeo = new THREE.ConeGeometry(1.18, 0.95, 6);

  const lanterns = lanternConfigs.map((cfg) => {
    // Anchor mounted to the ship timber; child swings physically as a pendulum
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
      emissiveIntensity: 1.0,
      roughness: 0.2,
      metalness: 0.0,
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
      swayX: 0,
      swayZ: 0,
      velX: 0,
      velZ: 0,
      worldPos: new THREE.Vector3(),
    };
  });

  scene.add(shipPivot);
  dracoLoader.dispose();

  // Playable WASD keyboard controls (never block wheel/pointer events)
  const keys = { w: false, s: false, a: false, d: false };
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
  let heading = 0;
  let speed = 1.8; // gentle forward storm drift on load
  let turnRate = 0;
  let currentHeave = 0;
  let currentPitch = 0;
  let currentRoll = 0;
  let recoilRollVel = 0;
  let recoilPitchVel = 0;
  let recoilRoll = 0;
  let recoilPitch = 0;

  const forward = new THREE.Vector3(0, 0, 1);
  const port = new THREE.Vector3(1, 0, 0);      // +X local in Three.js RH when facing +Z
  const starboard = new THREE.Vector3(-1, 0, 0); // -X local in Three.js RH when facing +Z
  const velocity = new THREE.Vector3(0, 0, 0);
  const prevPos = new THREE.Vector3(0, 0, 0);
  const deltaPos = new THREE.Vector3(0, 0, 0);

  const bowLocalZ = 6.4;
  const sternLocalZ = -11.0;
  const hullMidZ = (bowLocalZ + sternLocalZ) * 0.5;
  const hullLenSpan = bowLocalZ - sternLocalZ;
  const halfBeam = 4.0;

  // Measure hull Box3 inside hullTiltGroup space for cannon auto-fitting
  hullTiltGroup.updateMatrixWorld(true);
  const hullLocalBox = new THREE.Box3();
  if (hullMesh) {
    hullMesh.geometry.computeBoundingBox();
    const mLocal = new THREE.Matrix4().copy(hullTiltGroup.matrixWorld).invert().multiply(hullMesh.matrixWorld);
    hullLocalBox.copy(hullMesh.geometry.boundingBox).applyMatrix4(mLocal);
  } else {
    hullLocalBox.set(new THREE.Vector3(-5.7, 0, -17.5), new THREE.Vector3(5.7, 27, 17.5));
  }

  function applyRecoilImpulse(rollImpulse = 0, pitchImpulse = 0) {
    recoilRollVel += rollImpulse;
    recoilPitchVel += pitchImpulse;
  }

  return {
    position: shipPivot.position,
    group: shipPivot,
    hullGroup: hullTiltGroup,
    hullMesh,
    hullLocalBox,
    dimensions: {
      length: Math.max(scaledSize.x, scaledSize.z),
      beam: Math.min(scaledSize.x, scaledSize.z),
      height: scaledSize.y,
    },
    applyRecoilImpulse,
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
      hullLocalBox,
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
    }),
    getLanternWorldPositions: () => lanterns.map((l) => l.worldPos),
    update(elapsedTime, delta) {
      prevPos.copy(shipPivot.position);

      // Throttle & rudder inputs
      const throttle = (keys.w ? 1 : 0) - (keys.s ? 1 : 0);
      const steer = (keys.a ? 1 : 0) - (keys.d ? 1 : 0);

      // Heavy galleon acceleration and water drag
      const accel = throttle > 0 ? 7.4 : throttle < 0 ? 5.2 : 0;
      speed += throttle * accel * delta;
      speed *= Math.exp(-delta * (throttle === 0 ? 0.55 : 0.48));
      // Mild idle forward leeway under storm sails so wake & bow foam always live gently
      if (throttle === 0 && Math.abs(speed) < 0.85) {
        speed += (0.85 - speed) * (1 - Math.exp(-delta * 0.4));
      }
      speed = THREE.MathUtils.clamp(speed, -5.5, 13.5);

      // Rudder authority scales with water flow past the keel
      const steerAuthority = Math.max(0.45, Math.min(1.0, Math.abs(speed) / 4.5 + 0.35));
      const dirSign = speed >= -0.2 ? 1 : -1;
      const targetTurn = steer * 0.46 * steerAuthority * dirSign;
      turnRate += (targetTurn - turnRate) * (1 - Math.exp(-delta * 2.2));
      heading += turnRate * delta;

      forward.set(Math.sin(heading), 0, Math.cos(heading));
      port.set(Math.cos(heading), 0, -Math.sin(heading));
      starboard.set(-port.x, 0, -port.z);

      velocity.set(forward.x * speed, 0, forward.z * speed);
      shipPivot.position.x += velocity.x * delta;
      shipPivot.position.z += velocity.z * delta;

      // Sample live ocean surface height under bow, stern, port (+X), and starboard (-X)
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
      // Subtle bow lift under strong forward throttle
      const throttlePitch = -THREE.MathUtils.clamp(speed / 13.5, -0.3, 1.0) * 0.032;
      const targetPitch = -Math.atan2(hBow - hStern, hullLenSpan) * 0.85 + throttlePitch;
      // Outward heel/bank into turns: left turn (+turnRate) leans right (starboard -X dips => +rotZ)
      const turnHeel = turnRate * Math.min(Math.abs(speed) / 6.0 + 0.3, 1.3) * 0.24;
      const targetRoll = Math.atan2(hPort - hStbd, halfBeam * 2) * 0.88 + turnHeel;

      // Damped spring physics for cannon recoil rocking & hull shudder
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
      hullTiltGroup.rotation.x = currentPitch + recoilPitch;
      hullTiltGroup.rotation.z = currentRoll + recoilRoll;
      hullTiltGroup.updateMatrixWorld(true);

      deltaPos.subVectors(shipPivot.position, prevPos);
      velocity.y = delta > 0 ? deltaPos.y / delta : 0;

      // Update storm sail wind strength (stronger push under forward throttle)
      const windGust = 0.88 + Math.sin(elapsedTime * 1.1) * 0.16 + Math.sin(elapsedTime * 2.7) * 0.08;
      uWindTime.value = elapsedTime;
      uWindStrength.value = windGust + Math.max(0, speed) * 0.045;

      // Physical pendulum sway + amber flicker on the 3 swinging deck lanterns
      const pitchVel = (currentPitch - prevPitch) / Math.max(delta, 0.001) + recoilPitchVel;
      const rollVel = (currentRoll - prevRoll) / Math.max(delta, 0.001) + recoilRollVel;

      let avgFlicker = 0;
      for (const l of lanterns) {
        const p = l.phase;
        // Gravity restoring torque + hull inertia + recoil + gusty storm push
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

        l.light.intensity = l.baseIntensity * flicker;
        l.bulb.scale.setScalar(l.bulbRadius * (0.94 + flicker * 0.06));
        l.bulbMat.emissive.setRGB(5.2 * flicker, 2.0 * flicker, 0.36 * flicker);
        l.lanternBody.getWorldPosition(l.worldPos);
      }

      return avgFlicker / lanterns.length;
    },
  };
}
