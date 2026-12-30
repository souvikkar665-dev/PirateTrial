import * as THREE from 'three/webgpu';
import { attribute, vec4 } from 'three/tsl';
import { getWaveHeightAt } from './ocean.js';
import { spawnOceanSplash } from './splash.js';
import { onAction } from './input.js';

const RELOAD_TIME = 3.2;
const GRAVITY = 14.5;
const SPARK_GRAVITY = 18.0;
const WIND_DRIFT = new THREE.Vector3(-3.4, 1.35, -1.5);

let _smokeTex = null;
let _flashTex = null;
let _whiteNoise = null;
let _brownNoise = null;

// Module-level artillery state initialized by initCannons()
let _state = null;

function getSmokeTexture() {
  if (_smokeTex) return _smokeTex;
  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  // Soft multi-lobe billowing black-powder smoke cloud
  const lobes = [
    [64, 64, 48, 0.65],
    [46, 54, 34, 0.48],
    [82, 58, 36, 0.46],
    [62, 42, 32, 0.40],
    [64, 80, 32, 0.38],
  ];
  for (const [x, y, r, a] of lobes) {
    const g = ctx.createRadialGradient(x, y, 0, x, y, r);
    g.addColorStop(0.0, `rgba(115, 122, 130, ${a})`);
    g.addColorStop(0.45, `rgba(74, 80, 88, ${a * 0.65})`);
    g.addColorStop(1.0, 'rgba(42, 46, 52, 0.0)');
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, size, size);
  }
  _smokeTex = new THREE.CanvasTexture(c);
  _smokeTex.needsUpdate = true;
  return _smokeTex;
}

function getFlashTexture() {
  if (_flashTex) return _flashTex;
  const size = 128;
  const c = document.createElement('canvas');
  c.width = size;
  c.height = size;
  const ctx = c.getContext('2d');
  const g = ctx.createRadialGradient(64, 64, 0, 64, 64, 64);
  g.addColorStop(0.0, 'rgba(255, 244, 210, 1.0)');
  g.addColorStop(0.28, 'rgba(255, 170, 51, 0.92)');
  g.addColorStop(0.65, 'rgba(220, 86, 18, 0.38)');
  g.addColorStop(1.0, 'rgba(140, 35, 5, 0.0)');
  ctx.fillStyle = g;
  ctx.fillRect(0, 0, size, size);
  _flashTex = new THREE.CanvasTexture(c);
  _flashTex.needsUpdate = true;
  return _flashTex;
}

function ensureAudioBuffers(audioCtx) {
  if (!audioCtx || _whiteNoise) return;
  const sr = audioCtx.sampleRate;
  const len = Math.floor(sr * 2.5);
  _whiteNoise = audioCtx.createBuffer(1, len, sr);
  _brownNoise = audioCtx.createBuffer(1, len, sr);
  const w = _whiteNoise.getChannelData(0);
  const b = _brownNoise.getChannelData(0);
  let last = 0;
  for (let i = 0; i < len; i++) {
    const n = Math.random() * 2 - 1;
    w[i] = n;
    last = (last + 0.045 * n) / 1.045;
    b[i] = Math.max(-1, Math.min(1, last * 4.2));
  }
}

/**
 * Multi-layered Web Audio naval cannon boom routed through masterCompressor:
 *  - Supersonic muzzle crack (900Hz–2800Hz)
 *  - Heavy sub-bass punch (38Hz–105Hz brown noise + sine drop)
 *  - Rolling sea echo (110Hz–320Hz staggered low-pass noise tail)
 */
function playCannonBoom(audioCtx, masterCompressor, pan = 0, powerScale = 1.0) {
  if (!audioCtx || !masterCompressor) return;
  if (audioCtx.state !== 'running') {
    audioCtx.resume().catch(() => {});
  }
  ensureAudioBuffers(audioCtx);

  const now = audioCtx.currentTime;
  const bus = audioCtx.createGain();
  bus.gain.setValueAtTime(0.88 * powerScale, now);
  const panner = audioCtx.createStereoPanner();
  panner.pan.setValueAtTime(THREE.MathUtils.clamp(pan, -0.85, 0.85), now);
  bus.connect(panner);
  panner.connect(masterCompressor);

  // 1. Sharp supersonic muzzle crack (900Hz–2800Hz)
  const crackSrc = audioCtx.createBufferSource();
  crackSrc.buffer = _whiteNoise;
  const crackBP = audioCtx.createBiquadFilter();
  crackBP.type = 'bandpass';
  crackBP.frequency.setValueAtTime(2400, now);
  crackBP.frequency.exponentialRampToValueAtTime(920, now + 0.095);
  crackBP.Q.setValueAtTime(0.85, now);
  const crackGain = audioCtx.createGain();
  crackGain.gain.setValueAtTime(0.0001, now);
  crackGain.gain.linearRampToValueAtTime(0.95, now + 0.005);
  crackGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.14);
  crackSrc.connect(crackBP);
  crackBP.connect(crackGain);
  crackGain.connect(bus);
  crackSrc.start(now, Math.random() * 0.4);
  crackSrc.stop(now + 0.18);

  // 2. Heavy sub-bass punch (38Hz–105Hz brown noise + sine chest thud)
  const punchSrc = audioCtx.createBufferSource();
  punchSrc.buffer = _brownNoise;
  const punchLP = audioCtx.createBiquadFilter();
  punchLP.type = 'lowpass';
  punchLP.frequency.setValueAtTime(105, now);
  punchLP.frequency.exponentialRampToValueAtTime(38, now + 0.42);
  const punchGain = audioCtx.createGain();
  punchGain.gain.setValueAtTime(0.0001, now);
  punchGain.gain.linearRampToValueAtTime(1.0, now + 0.012);
  punchGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.52);
  punchSrc.connect(punchLP);
  punchLP.connect(punchGain);
  punchGain.connect(bus);
  punchSrc.start(now, Math.random() * 0.3);
  punchSrc.stop(now + 0.56);

  const subOsc = audioCtx.createOscillator();
  subOsc.type = 'sine';
  subOsc.frequency.setValueAtTime(98, now);
  subOsc.frequency.exponentialRampToValueAtTime(36, now + 0.38);
  const subGain = audioCtx.createGain();
  subGain.gain.setValueAtTime(0.0001, now);
  subGain.gain.linearRampToValueAtTime(0.75, now + 0.01);
  subGain.gain.exponentialRampToValueAtTime(0.0001, now + 0.44);
  subOsc.connect(subGain);
  subGain.connect(bus);
  subOsc.start(now);
  subOsc.stop(now + 0.48);

  // 3. Rolling sea echo (110Hz–320Hz staggered low-pass tail)
  for (const e of [
    { delay: 0.18, dur: 0.85, f0: 320, f1: 115, peak: 0.52 },
    { delay: 0.56, dur: 1.35, f0: 230, f1: 110, peak: 0.32 },
  ]) {
    const start = now + e.delay;
    const src = audioCtx.createBufferSource();
    src.buffer = _brownNoise;
    const lp = audioCtx.createBiquadFilter();
    lp.type = 'lowpass';
    lp.frequency.setValueAtTime(e.f0, start);
    lp.frequency.exponentialRampToValueAtTime(e.f1, start + e.dur);
    const g = audioCtx.createGain();
    g.gain.setValueAtTime(0.0001, start);
    g.gain.linearRampToValueAtTime(e.peak, start + 0.08);
    g.gain.exponentialRampToValueAtTime(0.0001, start + e.dur);
    src.connect(lp);
    lp.connect(g);
    g.connect(bus);
    src.start(start, Math.random() * 0.6);
    src.stop(start + e.dur + 0.08);
  }
}

/**
 * Discovers /ship.glb's real built-in side cannons (first checking named
 * cannon/gun/barrel/artillery sub-meshes via traverse, then detecting welded
 * protruding barrel clusters baked into Ship_0) and returns muzzle-tip coordinates
 * in hullGroup local space for Port (+X) and Starboard (-X).
 */
function discoverBuiltInSideCannons(ship) {
  const hullGroup = ship.hullGroup;
  hullGroup.updateMatrixWorld(true);
  const invHull = new THREE.Matrix4().copy(hullGroup.matrixWorld).invert();

  const portTips = [];
  const starboardTips = [];

  // 1. Check for dedicated named cannon/gun/barrel/artillery meshes first
  const nameRegex = /(cannon|gun|barrel|artillery)/i;
  const namedBox = new THREE.Box3();
  const namedCenter = new THREE.Vector3();
  hullGroup.traverse((obj) => {
    if (!obj.isMesh || !obj.visible) return;
    if (obj === ship.hullMesh) return;
    const mName = obj.name || '';
    const matName = Array.isArray(obj.material)
      ? obj.material.map((m) => m?.name || '').join(' ')
      : obj.material?.name || '';
    if (!nameRegex.test(mName) && !nameRegex.test(matName)) return;

    obj.geometry.computeBoundingBox();
    const mLocal = new THREE.Matrix4().copy(invHull).multiply(obj.matrixWorld);
    namedBox.copy(obj.geometry.boundingBox).applyMatrix4(mLocal);
    namedBox.getCenter(namedCenter);
    if (Math.abs(namedCenter.x) > 2.5 && namedCenter.y > 1.0 && namedCenter.y < 10.0) {
      if (namedCenter.x > 0) {
        portTips.push(new THREE.Vector3(namedBox.max.x + 0.05, namedCenter.y, namedCenter.z));
      } else {
        starboardTips.push(new THREE.Vector3(namedBox.min.x - 0.05, namedCenter.y, namedCenter.z));
      }
    }
  });

  if (portTips.length > 0 && starboardTips.length > 0) {
    portTips.sort((a, b) => a.z - b.z);
    starboardTips.sort((a, b) => a.z - b.z);
    return { portTips, starboardTips };
  }

  // 2. Detect baked-in protruding side cannon barrels inside Ship_0 via union-find
  const hullMesh = ship.hullMesh;
  if (hullMesh && hullMesh.geometry?.attributes?.position) {
    const pos = hullMesh.geometry.attributes.position;
    const idx = hullMesh.geometry.index;
    const count = pos.count;
    const mLocal = new THREE.Matrix4().copy(invHull).multiply(hullMesh.matrixWorld);
    const v = new THREE.Vector3();

    const px = new Float32Array(count);
    const py = new Float32Array(count);
    const pz = new Float32Array(count);
    const parent = new Int32Array(count);
    for (let i = 0; i < count; i++) {
      v.fromBufferAttribute(pos, i).applyMatrix4(mLocal);
      px[i] = v.x;
      py[i] = v.y;
      pz[i] = v.z;
      parent[i] = i;
    }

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

    if (idx) {
      for (let k = 0; k < idx.count; k += 3) {
        union(idx.getX(k), idx.getX(k + 1));
        union(idx.getX(k + 1), idx.getX(k + 2));
      }
    }

    // Weld UV-split vertices sharing the same spatial point
    const weld = new Map();
    for (let i = 0; i < count; i++) {
      const key = `${Math.round(px[i] * 50)}_${Math.round(py[i] * 50)}_${Math.round(pz[i] * 50)}`;
      const prev = weld.get(key);
      if (prev !== undefined) union(i, prev);
      else weld.set(key, i);
    }

    const comps = new Map();
    for (let i = 0; i < count; i++) {
      const r = find(i);
      let c = comps.get(r);
      if (!c) {
        c = { count: 0, minX: 1e9, maxX: -1e9, minY: 1e9, maxY: -1e9, minZ: 1e9, maxZ: -1e9 };
        comps.set(r, c);
      }
      c.count++;
      if (px[i] < c.minX) c.minX = px[i];
      if (px[i] > c.maxX) c.maxX = px[i];
      if (py[i] < c.minY) c.minY = py[i];
      if (py[i] > c.maxY) c.maxY = py[i];
      if (pz[i] < c.minZ) c.minZ = pz[i];
      if (pz[i] > c.maxZ) c.maxZ = pz[i];
    }

    for (const c of comps.values()) {
      const dx = c.maxX - c.minX;
      const dy = c.maxY - c.minY;
      const dz = c.maxZ - c.minZ;
      const midX = (c.minX + c.maxX) * 0.5;
      const midY = (c.minY + c.maxY) * 0.5;
      const midZ = (c.minZ + c.maxZ) * 0.5;
      // Built-in cannon barrels: cylindrical horizontal protrusions (dx ≈ 1.0, dy ≈ 0.5, dz ≈ 0.5–0.8, |midX| > 3.0)
      if (
        c.count >= 120 &&
        c.count <= 260 &&
        dx >= 0.7 &&
        dx <= 1.5 &&
        dy >= 0.3 &&
        dy <= 0.8 &&
        dz >= 0.3 &&
        dz <= 1.1 &&
        Math.abs(midX) > 3.0 &&
        midY > 1.8 &&
        midY < 8.5
      ) {
        if (midX > 0) {
          portTips.push(new THREE.Vector3(c.maxX + 0.04, midY, midZ));
        } else {
          starboardTips.push(new THREE.Vector3(c.minX - 0.04, midY, midZ));
        }
      }
    }
  }

  // Fallback to exact verified gunport stations from /ship.glb if detector yields empty
  if (portTips.length === 0) {
    portTips.push(
      new THREE.Vector3(5.77, 5.02, -7.28),
      new THREE.Vector3(5.75, 4.24, -4.79),
      new THREE.Vector3(4.49, 3.18, 0.28)
    );
  }
  if (starboardTips.length === 0) {
    starboardTips.push(
      new THREE.Vector3(-5.77, 5.02, -7.28),
      new THREE.Vector3(-5.75, 4.24, -4.79),
      new THREE.Vector3(-4.49, 3.18, 0.28)
    );
  }

  portTips.sort((a, b) => a.z - b.z);
  starboardTips.sort((a, b) => a.z - b.z);
  return { portTips, starboardTips };
}

/**
 * Builds a single cast-iron naval cannon barrel mesh mounted to a ship gunport.
 */
function buildCannonMesh(barrelGeo, breechGeo, ringGeo, ironMat) {
  const pivot = new THREE.Group();
  const barrelGroup = new THREE.Group();

  // Barrel lies along local +Z pointing outward from the hull
  const barrel = new THREE.Mesh(barrelGeo, ironMat);
  barrel.rotation.x = Math.PI / 2;
  barrel.position.z = 0.55;
  barrel.castShadow = true;
  barrelGroup.add(barrel);

  const breech = new THREE.Mesh(breechGeo, ironMat);
  breech.position.z = -0.18;
  barrelGroup.add(breech);

  const muzzleRing = new THREE.Mesh(ringGeo, ironMat);
  muzzleRing.rotation.x = Math.PI / 2;
  muzzleRing.position.z = 1.24;
  barrelGroup.add(muzzleRing);

  const muzzleAnchor = new THREE.Object3D();
  muzzleAnchor.position.set(0, 0, 1.38);
  barrelGroup.add(muzzleAnchor);

  pivot.add(barrelGroup);
  return { pivot, barrelGroup, muzzleAnchor };
}

/**
 * Initializes the multi-mode naval artillery system:
 *  - ZERO extra procedural side cannon meshes: binds invisible Object3D muzzle
 *    anchors directly to /ship.glb's real built-in Port (+X) and Starboard (-X) cannons
 *  - Keeps the 2 front-facing Bow Chaser cannon models (+Z) 100% intact
 *  - 3.2s reload per battery, staggered 55–95ms ripple broadsides
 *  - Key bindings: K/Q (Port), L/E (Starboard), Space (Double), J/F (Bow), H (Ammo), C (Action Cam)
 *  - Muzzle flash fireball + 35 sparks + pooled PointLight + billowing smoke + ballistic splash
 *  - Multi-layered Web Audio cannon booms routed through masterCompressor
 */
export function initCannons(scene, ship, camera, controls, audioCtx, masterCompressor) {
  ship.hullGroup.updateMatrixWorld(true);

  // Shared iron cannon geometries/material used ONLY for the 2 front Bow Chasers
  const ironMat = new THREE.MeshStandardNodeMaterial({
    color: 0x1e2228,
    roughness: 0.22,
    metalness: 0.9,
    envMapIntensity: 1.9,
  });
  const barrelGeo = new THREE.CylinderGeometry(0.16, 0.24, 1.45, 10);
  const breechGeo = new THREE.SphereGeometry(0.24, 10, 8);
  const ringGeo = new THREE.TorusGeometry(0.175, 0.045, 6, 12);

  // Bind invisible THREE.Object3D muzzle-tip anchors flush to /ship.glb's real built-in side cannons
  const { portTips, starboardTips } = discoverBuiltInSideCannons(ship);
  const portCannons = [];
  const starboardCannons = [];
  const bowCannons = [];

  for (const tip of portTips) {
    const muzzleAnchor = new THREE.Object3D();
    muzzleAnchor.name = 'BuiltInPortMuzzle';
    muzzleAnchor.position.copy(tip);
    ship.hullGroup.add(muzzleAnchor);
    portCannons.push({
      muzzleAnchor,
      barrelGroup: null,
      side: 'port',
      localDir: new THREE.Vector3(1, 0.18, 0).normalize(),
      recoil: 0,
    });
  }

  for (const tip of starboardTips) {
    const muzzleAnchor = new THREE.Object3D();
    muzzleAnchor.name = 'BuiltInStarboardMuzzle';
    muzzleAnchor.position.copy(tip);
    ship.hullGroup.add(muzzleAnchor);
    starboardCannons.push({
      muzzleAnchor,
      barrelGroup: null,
      side: 'starboard',
      localDir: new THREE.Vector3(-1, 0.18, 0).normalize(),
      recoil: 0,
    });
  }

  // Keep the 2 front-facing Bow Chaser mounts, muzzle anchors & forward firing 100% intact;
  // hide ONLY their renderable cannon barrel/breech/ring meshes visually (zero shadow cost).
  for (const bx of [-0.95, 0.95]) {
    const b = buildCannonMesh(barrelGeo, breechGeo, ringGeo, ironMat);
    if (b?.pivot) {
      b.pivot.traverse((obj) => {
        if (obj.isMesh) {
          obj.visible = false;
          obj.castShadow = false;
        }
      });
    }
    b.pivot.position.set(bx, 5.75, 6.2);
    b.pivot.rotation.y = 0; // barrel +Z aims straight ahead (+Z)
    b.barrelGroup.rotation.x = -0.16;
    ship.hullGroup.add(b.pivot);
    bowCannons.push({ ...b, side: 'bow', localDir: new THREE.Vector3(0, 0.20, 1).normalize(), recoil: 0 });
  }

  // Pooled 3 muzzle flash PointLights (avoids WebGPU shader recompiles from dynamic lights!)
  const makeFlashLight = () => {
    const l = new THREE.PointLight(0xff8c2b, 0, 36, 1.8);
    l.position.set(0, -100, 0);
    scene.add(l);
    return { light: l, age: 10 };
  };
  const flashLights = {
    port: makeFlashLight(),
    starboard: makeFlashLight(),
    bow: makeFlashLight(),
  };

  // Shared projectile geometries & materials
  const shotGeo = new THREE.SphereGeometry(0.24, 10, 10);
  const ironShotMat = new THREE.MeshStandardNodeMaterial({
    color: 0x1a1d22,
    roughness: 0.35,
    metalness: 0.85,
  });
  const heatedShotMat = new THREE.MeshStandardNodeMaterial({
    color: 0x3b1202,
    emissive: new THREE.Color(5.8, 2.2, 0.42),
    emissiveIntensity: 1.0,
    roughness: 0.25,
    metalness: 0.2,
  });

  // Shared fireball sprite material template + spark line material
  const flashTex = getFlashTexture();
  const smokeTex = getSmokeTexture();

  _state = {
    scene,
    ship,
    camera,
    controls,
    audioCtx,
    masterCompressor,
    portCannons,
    starboardCannons,
    bowCannons,
    flashLights,
    shotGeo,
    ironShotMat,
    heatedShotMat,
    flashTex,
    smokeTex,
    ammo: 'iron', // 'iron' | 'heated'
    actionCamEnabled: false, // Off by default so 360° free orbit is never overridden unless C is toggled ON
    cooldowns: { port: 0, starboard: 0, bow: 0 },
    pendingShots: [],
    muzzleFlashes: [],
    sparkBursts: [],
    smokePuffs: [],
    projectiles: [],
    optimized: false,
    flashPool: [],
    smokePoolAdd: [],
    smokePoolNorm: [],
    sparkPoolAdd: [],
    sparkPoolNorm: [],
    sharedSparkMatAdd: null,
    sharedSparkMatNorm: null,
    camOverride: {
      active: false,
      timer: 0,
      duration: 3.1,
      side: 'port',
    },
    projPool: [],
    tmpBallistic: { vx: 0, vy: 0, vz: 0, flightTime: 1.0, range: 0, angle: 0, outOfRange: false },
    tmpPos: new THREE.Vector3(),
    tmpDir: new THREE.Vector3(),
    tmpCamDesired: new THREE.Vector3(),
    tmpTargetDesired: new THREE.Vector3(),
    prevShipWorld: new THREE.Vector3(),
  };

  // Cancel action cam instantly if the user takes manual orbit control
  const cancelActionCam = () => {
    if (_state && _state.camOverride.active) {
      _state.camOverride.active = false;
    }
  };
  controls.addEventListener('start', cancelActionCam);

  // Also bind directly so calling initCannons() standalone drives queued volleys
  _fireQueuedFn = fireSingleCannon;

  // Trigger a single cannon shot's muzzle flash, 35 sparks, smoke, light, projectile & audio
  function fireSingleCannon(cannon) {
    const s = _state;
    cannon.recoil = 1.0;

    s.ship.hullGroup.updateMatrixWorld(true);
    s.tmpPos.copy(cannon.muzzleAnchor.position);
    cannon.muzzleAnchor.getWorldPosition(s.tmpPos);
    const muzzlePos = s.tmpPos.clone();

    // Check live target-lock reference shared with HUD (src/targeting.js -> enemiesProxy.getLockedEnemy)
    const rawLocked = s.getLockedTarget ? s.getLockedTarget() : null;
    const targetAlive = rawLocked && rawLocked.state === 'alive' && rawLocked.pivot;
    let lockTarget = null;
    if (targetAlive) {
      const tPosCheck = rawLocked.pivot.position;
      const distCheck = Math.hypot(tPosCheck.x - muzzlePos.x, tPosCheck.z - muzzlePos.z);
      if (distCheck <= 420) {
        lockTarget = rawLocked;
      } else if (s.clearLockedTarget) {
        s.clearLockedTarget();
      }
    }

    const ammo = s.ammo;
    const baseSpeed = ammo === 'heated' ? 42.0 : 38.0;
    const maxLockedSpeed = ammo === 'heated' ? 62.0 : 58.0;
    const shipVel = s.ship.getVelocity();

    let fireDir;
    let launchVx;
    let launchVy;
    let launchVz;
    let projMaxAge = 5.0;

    // Gate locked ballistic lead/arc strictly to the hull side facing the locked target;
    // opposite-side cannons keep their normal outward broadside direction (Space still fires both sides).
    let useLockedAim = false;
    if (lockTarget) {
      if (cannon.side === 'port' || cannon.side === 'starboard') {
        const motion = s.ship.getMotionState();
        const tPos = lockTarget.pivot.position;
        const sideDot =
          (tPos.x - motion.position.x) * motion.port.x +
          (tPos.z - motion.position.z) * motion.port.z;
        useLockedAim = cannon.side === 'port' ? sideDot > 0 : sideDot < 0;
      } else {
        useLockedAim = true;
      }
    }

    if (useLockedAim) {
      const solved = solveLockedBallisticVelocity(
        muzzlePos.x,
        muzzlePos.y,
        muzzlePos.z,
        lockTarget,
        baseSpeed,
        maxLockedSpeed,
        s.tmpBallistic
      );
      launchVx = solved.vx + (Math.random() - 0.5) * 0.84;
      launchVy = solved.vy + (Math.random() - 0.5) * 0.44;
      launchVz = solved.vz + (Math.random() - 0.5) * 0.84;
      fireDir = s.tmpDir.set(launchVx, launchVy, launchVz).normalize().clone();
      projMaxAge = Math.max(5.5, solved.flightTime + 1.8);
      if (solved.outOfRange && s.onOutOfRange) {
        s.onOutOfRange(Math.round(solved.range), lockTarget);
      }
    } else {
      s.tmpDir.copy(cannon.localDir).transformDirection(s.ship.hullGroup.matrixWorld).normalize();
      fireDir = s.tmpDir.clone();
      launchVx = fireDir.x * baseSpeed + shipVel.x * 0.45;
      launchVy = fireDir.y * baseSpeed + (Math.random() - 0.5) * 1.1;
      launchVz = fireDir.z * baseSpeed + shipVel.z * 0.45;
    }

    // Physical hull recoil impulse
    if (cannon.side === 'port') s.ship.applyRecoilImpulse(0.085, 0.0);
    else if (cannon.side === 'starboard') s.ship.applyRecoilImpulse(-0.085, 0.0);
    else s.ship.applyRecoilImpulse(0.0, -0.09);

    // 1. Volumetric orange-gold muzzle fireball (#ffaa33, bloom-boosted)
    let fireball;
    let fMat;
    if (s.optimized && s.flashPool.length > 0) {
      const slot = s.flashPool.pop();
      fireball = slot.sprite;
      fMat = slot.mat;
      fMat.color.setRGB(3.4, 2.1, 0.65);
      fMat.opacity = 0.96;
      fireball.visible = true;
    } else {
      fMat = new THREE.SpriteMaterial({
        map: s.flashTex,
        color: new THREE.Color(3.4, 2.1, 0.65),
        transparent: true,
        opacity: 0.96,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      });
      fireball = new THREE.Sprite(fMat);
      fireball.renderOrder = 6;
      s.scene.add(fireball);
    }
    fireball.position.copy(muzzlePos).addScaledVector(fireDir, 0.95);
    fireball.scale.set(1.9, 1.9, 1);
    s.muzzleFlashes.push({ sprite: fireball, mat: fMat, age: 0, maxAge: 0.135, pooled: s.optimized });

    // Pooled PointLight burst (intensity 48, distance 36, 95ms decay)
    const pool = s.flashLights[cannon.side];
    pool.light.position.copy(muzzlePos).addScaledVector(fireDir, 1.2);
    pool.light.intensity = 48.0;
    pool.age = 0;

    // 2. 35 glowing black-powder sparks shooting out in a cone (pooled + shared material in OPTIMIZED)
    const spCount = 35;
    let spLines, spGeo, spMat, posAttr, colAttr, alphaAttr, spData;
    if (s.optimized) {
      if (!s.sharedSparkMatAdd) {
        s.sharedSparkMatAdd = new THREE.LineBasicNodeMaterial({
          transparent: true,
          depthWrite: false,
          blending: THREE.AdditiveBlending,
        });
        s.sharedSparkMatAdd.fragmentNode = vec4(attribute('aColor', 'vec3'), attribute('aAlpha', 'float'));
      }
      if (s.sparkPoolAdd.length > 0) {
        const slot = s.sparkPoolAdd.pop();
        spLines = slot.lines; spGeo = slot.geo; spMat = slot.mat;
        posAttr = slot.posAttr; colAttr = slot.colAttr; alphaAttr = slot.alphaAttr;
        spData = slot.data;
        spData.length = 0;
        spLines.visible = true;
      } else {
        const cap = 40;
        spGeo = new THREE.BufferGeometry();
        posAttr = new THREE.BufferAttribute(new Float32Array(cap * 2 * 3), 3);
        colAttr = new THREE.BufferAttribute(new Float32Array(cap * 2 * 3), 3);
        alphaAttr = new THREE.BufferAttribute(new Float32Array(cap * 2), 1);
        posAttr.setUsage(THREE.DynamicDrawUsage);
        colAttr.setUsage(THREE.DynamicDrawUsage);
        alphaAttr.setUsage(THREE.DynamicDrawUsage);
        spGeo.setAttribute('position', posAttr);
        spGeo.setAttribute('aColor', colAttr);
        spGeo.setAttribute('aAlpha', alphaAttr);
        spMat = s.sharedSparkMatAdd;
        spLines = new THREE.LineSegments(spGeo, spMat);
        spLines.frustumCulled = false;
        spLines.renderOrder = 6;
        s.scene.add(spLines);
        spData = [];
      }
    } else {
      spGeo = new THREE.BufferGeometry();
      posAttr = new THREE.BufferAttribute(new Float32Array(spCount * 2 * 3), 3);
      colAttr = new THREE.BufferAttribute(new Float32Array(spCount * 2 * 3), 3);
      alphaAttr = new THREE.BufferAttribute(new Float32Array(spCount * 2), 1);
      posAttr.setUsage(THREE.DynamicDrawUsage);
      alphaAttr.setUsage(THREE.DynamicDrawUsage);
      spGeo.setAttribute('position', posAttr);
      spGeo.setAttribute('aColor', colAttr);
      spGeo.setAttribute('aAlpha', alphaAttr);
      spMat = new THREE.LineBasicNodeMaterial({
        transparent: true,
        depthWrite: false,
        blending: THREE.AdditiveBlending,
      });
      spMat.fragmentNode = vec4(attribute('aColor', 'vec3'), attribute('aAlpha', 'float'));
      spLines = new THREE.LineSegments(spGeo, spMat);
      spLines.frustumCulled = false;
      spLines.renderOrder = 6;
      s.scene.add(spLines);
      spData = [];
    }
    const spCol = colAttr.array;
    const spAlpha = alphaAttr.array;
    for (let i = 0; i < spCount; i++) {
      const spreadX = (Math.random() - 0.5) * 0.65;
      const spreadY = (Math.random() - 0.35) * 0.55;
      const spreadZ = (Math.random() - 0.5) * 0.65;
      const spd = 12 + Math.random() * 20;
      const vx = (fireDir.x + spreadX) * spd;
      const vy = (fireDir.y + spreadY) * spd;
      const vz = (fireDir.z + spreadZ) * spd;
      spData.push({ x: muzzlePos.x, y: muzzlePos.y, z: muzzlePos.z, vx, vy, vz, maxLife: 0.25 + Math.random() * 0.45 });
      const p6 = i * 6;
      spCol[p6] = 3.2; spCol[p6 + 1] = 1.95; spCol[p6 + 2] = 0.55;
      spCol[p6 + 3] = 1.8; spCol[p6 + 4] = 0.55; spCol[p6 + 5] = 0.12;
      spAlpha[i * 2] = 1.0;
      spAlpha[i * 2 + 1] = 0.0;
    }
    colAttr.needsUpdate = true;
    spGeo.setDrawRange(0, spCount * 2);
    s.sparkBursts.push({ lines: spLines, geo: spGeo, mat: spMat, posAttr, colAttr, alphaAttr, data: spData, age: 0, maxAge: 0.72, pooled: s.optimized, blend: 'add' });

    // 3. Billowing dark-grey gunpowder smoke sprites blasting out & drifting back over 3.0s
    for (let i = 0; i < 4; i++) {
      let sm, smMat;
      if (s.optimized && s.smokePoolNorm.length > 0) {
        const slot = s.smokePoolNorm.pop();
        sm = slot.sprite; smMat = slot.mat;
        smMat.map = s.smokeTex;
        smMat.color.setHex(i === 0 ? 0x626a74 : 0x3f464e);
        smMat.opacity = 0.48;
        sm.visible = true;
      } else {
        smMat = new THREE.SpriteMaterial({
          map: s.smokeTex,
          color: i === 0 ? 0x626a74 : 0x3f464e,
          transparent: true,
          opacity: 0.48,
          depthWrite: false,
        });
        sm = new THREE.Sprite(smMat);
        sm.renderOrder = 4;
        s.scene.add(sm);
      }
      sm.position.copy(muzzlePos).addScaledVector(fireDir, 0.9 + i * 0.65);
      const startSize = 1.4 + Math.random() * 1.1;
      sm.scale.set(startSize, startSize, 1);
      const outSpeed = (3.8 + Math.random() * 5.2) * (1.0 - i * 0.14);
      s.smokePuffs.push({
        sprite: sm,
        mat: smMat,
        vx: fireDir.x * outSpeed + (Math.random() - 0.5) * 1.2,
        vy: 0.9 + Math.random() * 1.8,
        vz: fireDir.z * outSpeed + (Math.random() - 0.5) * 1.2,
        age: 0,
        maxAge: 2.6 + Math.random() * 0.6,
        startSize,
        endSize: startSize * (3.6 + Math.random() * 1.2),
        baseOpacity: 0.44 - i * 0.06,
        pooled: s.optimized,
        blend: 'norm',
      });
    }

    // 4. Pooled Ballistic Cannonball Projectile
    const shotMat = ammo === 'heated' ? s.heatedShotMat : s.ironShotMat;
    let ball;
    if (s.projPool.length > 0) {
      ball = s.projPool.pop();
      ball.material = shotMat;
      ball.visible = true;
    } else {
      ball = new THREE.Mesh(s.shotGeo, shotMat);
      s.scene.add(ball);
    }
    ball.position.copy(muzzlePos);
    ball.scale.setScalar(ammo === 'heated' ? 1.15 : 1.0);

    const def = s.ship.shipDef;
    const heatedBonus = ammo === 'heated' && s.getHeatedBonus ? s.getHeatedBonus() : 0;
    const damage =
      ammo === 'heated'
        ? (def?.damageHeated ?? 95) + heatedBonus
        : (def?.damageIron ?? 60);
    s.projectiles.push({
      mesh: ball,
      pos: muzzlePos.clone(),
      vel: new THREE.Vector3(launchVx, launchVy, launchVz),
      ammo,
      damage,
      age: 0,
      maxAge: projMaxAge,
      trailTimer: 0,
    });

    // 5. Panned multi-layered Web Audio boom
    const pan = cannon.side === 'port' ? -0.7 : cannon.side === 'starboard' ? 0.7 : 0.0;
    playCannonBoom(s.audioCtx, s.masterCompressor, pan, cannon.side === 'bow' ? 1.12 : 1.0);
  }

  function queueVolley(batteryName, cannons, staggerMin = 0.055, staggerMax = 0.095) {
    const s = _state;
    if (s.locked) return false;
    if (s.cooldowns[batteryName] > 0) return false;
    const reload = s.ship.shipDef?.reloadTime ?? RELOAD_TIME;
    s.currentReloadTime = reload;
    s.cooldowns[batteryName] = reload;

    // Slight randomization down the deck feels unmistakably authentic
    let accDelay = 0;
    for (let i = 0; i < cannons.length; i++) {
      s.pendingShots.push({ cannon: cannons[i], delay: accDelay });
      accDelay += staggerMin + Math.random() * (staggerMax - staggerMin);
    }

    if (s.onVolleyFired) s.onVolleyFired(batteryName);

    if (s.actionCamEnabled && (batteryName === 'port' || batteryName === 'starboard')) {
      s.camOverride.active = true;
      s.camOverride.timer = 0;
      s.camOverride.side = batteryName;
    }
    return true;
  }

  function firePort() {
    return queueVolley('port', _state.portCannons);
  }

  function fireStarboard() {
    return queueVolley('starboard', _state.starboardCannons);
  }

  function fireDoubleBroadside() {
    const pOk = queueVolley('port', _state.portCannons, 0.04, 0.08);
    const sOk = queueVolley('starboard', _state.starboardCannons, 0.04, 0.08);
    if (pOk || sOk) {
      // Heavy double-broadside hull shudder
      _state.ship.applyRecoilImpulse((Math.random() > 0.5 ? 1 : -1) * 0.22, -0.11);
      if (_state.actionCamEnabled) {
        _state.camOverride.active = true;
        _state.camOverride.timer = 0;
        _state.camOverride.side = 'double';
      }
    }
    return pOk || sOk;
  }

  function fireBow() {
    return queueVolley('bow', _state.bowCannons, 0.06, 0.11);
  }

  // Bind naval artillery via unified global input router (src/input.js — zero focus/conflict bugs)
  const toggleAmmo = () => {
    if (!_state) return 'iron';
    _state.ammo = _state.ammo === 'iron' ? 'heated' : 'iron';
    return _state.ammo;
  };
  const toggleActionCam = () => {
    if (!_state) return false;
    _state.actionCamEnabled = !_state.actionCamEnabled;
    if (!_state.actionCamEnabled) _state.camOverride.active = false;
    return _state.actionCamEnabled;
  };

  onAction('firePort', () => {
    if (_state?.locked) return;
    firePort();
  });
  onAction('fireStarboard', () => {
    if (_state?.locked) return;
    fireStarboard();
  });
  onAction('fireDoubleBroadside', () => {
    if (_state?.locked) return;
    fireDoubleBroadside();
  });
  onAction('fireBow', () => {
    if (_state?.locked) return;
    fireBow();
  });
  onAction('toggleAmmo', () => {
    if (_state?.locked) return;
    toggleAmmo();
  });
  onAction('toggleActionCam', () => {
    if (_state?.locked) return;
    toggleActionCam();
  });

  function rebindShipCannons(nextShip, muzzleData = null) {
    const s = _state;
    s.pendingShots.length = 0;
    s.cooldowns.port = 0;
    s.cooldowns.starboard = 0;
    s.cooldowns.bow = 0;
    s.currentReloadTime = nextShip.shipDef?.reloadTime ?? RELOAD_TIME;

    const pArr = [];
    const sArr = [];
    const bArr = [];

    if (muzzleData) {
      for (const tip of muzzleData.portTips) {
        const a = new THREE.Object3D();
        a.name = 'ShipPortMuzzle';
        a.position.copy(tip);
        nextShip.hullGroup.add(a);
        pArr.push({ muzzleAnchor: a, barrelGroup: null, side: 'port', localDir: new THREE.Vector3(1, 0.17, 0).normalize(), recoil: 0 });
      }
      for (const tip of muzzleData.starboardTips) {
        const a = new THREE.Object3D();
        a.name = 'ShipStarboardMuzzle';
        a.position.copy(tip);
        nextShip.hullGroup.add(a);
        sArr.push({ muzzleAnchor: a, barrelGroup: null, side: 'starboard', localDir: new THREE.Vector3(-1, 0.17, 0).normalize(), recoil: 0 });
      }
      for (const tip of muzzleData.bowTips) {
        const a = new THREE.Object3D();
        a.name = 'ShipBowMuzzle';
        a.position.copy(tip);
        nextShip.hullGroup.add(a);
        bArr.push({ muzzleAnchor: a, barrelGroup: null, side: 'bow', localDir: new THREE.Vector3(0, 0.19, 1).normalize(), recoil: 0 });
      }
    }

    s.portCannons = pArr;
    s.starboardCannons = sArr;
    s.bowCannons = bArr;
  }

  function spawnExternalBurst(worldPos, scale = 1.0, pan = 0, withBoom = true) {
    const s = _state;
    const fMat = new THREE.SpriteMaterial({
      map: s.flashTex,
      color: new THREE.Color(4.2, 2.2, 0.65),
      transparent: true,
      opacity: 0.96,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
    });
    const fb = new THREE.Sprite(fMat);
    fb.position.copy(worldPos);
    fb.scale.set(2.8 * scale, 2.8 * scale, 1);
    fb.renderOrder = 6;
    s.scene.add(fb);
    s.muzzleFlashes.push({ sprite: fb, mat: fMat, age: 0, maxAge: 0.24 * Math.min(1.8, scale) });

    const smokeCount = Math.min(7, Math.max(3, Math.round(4 * scale)));
    for (let i = 0; i < smokeCount; i++) {
      const smMat = new THREE.SpriteMaterial({
        map: s.smokeTex,
        color: i < 2 ? 0x554942 : 0x3b4046,
        transparent: true,
        opacity: 0.52,
        depthWrite: false,
      });
      const sm = new THREE.Sprite(smMat);
      sm.position.copy(worldPos).add(new THREE.Vector3((Math.random() - 0.5) * 3 * scale, Math.random() * 1.5, (Math.random() - 0.5) * 3 * scale));
      const startSize = (1.6 + Math.random() * 1.2) * scale;
      sm.scale.set(startSize, startSize, 1);
      sm.renderOrder = 4;
      s.scene.add(sm);
      s.smokePuffs.push({
        sprite: sm,
        mat: smMat,
        vx: (Math.random() - 0.5) * 4.5,
        vy: 2.2 + Math.random() * 3.0,
        vz: (Math.random() - 0.5) * 4.5,
        age: 0,
        maxAge: 2.4 + Math.random() * 0.7,
        startSize,
        endSize: startSize * 3.0,
        baseOpacity: 0.45,
      });
    }

    if (withBoom) {
      playCannonBoom(s.audioCtx, s.masterCompressor, pan, Math.min(1.35, 0.85 * scale));
    }
  }

  function spawnDebrisBurst(worldPos, kind = 'rock') {
    const s = _state;
    const count = kind === 'wood' ? 28 : 24;
    const spPos = new Float32Array(count * 2 * 3);
    const spCol = new Float32Array(count * 2 * 3);
    const spAlpha = new Float32Array(count * 2);
    const spData = [];

    for (let i = 0; i < count; i++) {
      const ang = Math.random() * Math.PI * 2;
      const spd = 6 + Math.random() * 16;
      const vx = Math.cos(ang) * spd * 0.75;
      const vy = 4 + Math.random() * 12;
      const vz = Math.sin(ang) * spd * 0.75;
      spData.push({ x: worldPos.x, y: worldPos.y, z: worldPos.z, vx, vy, vz, maxLife: 0.45 + Math.random() * 0.55 });

      const p6 = i * 6;
      if (kind === 'tree') {
        // Dark emerald-olive leaves + brown wood splinters
        const isLeaf = i % 3 !== 0;
        spCol[p6] = isLeaf ? 0.24 : 0.42;
        spCol[p6 + 1] = isLeaf ? 0.56 : 0.28;
        spCol[p6 + 2] = isLeaf ? 0.18 : 0.12;
      } else if (kind === 'wood') {
        // Bright impact sparks + splintered oak
        const isSpark = i % 2 === 0;
        spCol[p6] = isSpark ? 2.6 : 0.55;
        spCol[p6 + 1] = isSpark ? 1.5 : 0.34;
        spCol[p6 + 2] = isSpark ? 0.45 : 0.16;
      } else {
        // Stone sparks + grey basalt dust
        const isSpark = i % 3 === 0;
        spCol[p6] = isSpark ? 2.4 : 0.52;
        spCol[p6 + 1] = isSpark ? 1.65 : 0.58;
        spCol[p6 + 2] = isSpark ? 0.65 : 0.62;
      }
      spCol[p6 + 3] = spCol[p6] * 0.55;
      spCol[p6 + 4] = spCol[p6 + 1] * 0.55;
      spCol[p6 + 5] = spCol[p6 + 2] * 0.55;
      spAlpha[i * 2] = 0.95;
      spAlpha[i * 2 + 1] = 0.0;
    }

    const spGeo = new THREE.BufferGeometry();
    const posAttr = new THREE.BufferAttribute(spPos, 3);
    const alphaAttr = new THREE.BufferAttribute(spAlpha, 1);
    posAttr.setUsage(THREE.DynamicDrawUsage);
    alphaAttr.setUsage(THREE.DynamicDrawUsage);
    spGeo.setAttribute('position', posAttr);
    spGeo.setAttribute('aColor', new THREE.BufferAttribute(spCol, 3));
    spGeo.setAttribute('aAlpha', alphaAttr);
    const spMat = new THREE.LineBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: kind === 'tree' ? THREE.NormalBlending : THREE.AdditiveBlending,
    });
    spMat.fragmentNode = vec4(attribute('aColor', 'vec3'), attribute('aAlpha', 'float'));
    const spLines = new THREE.LineSegments(spGeo, spMat);
    spLines.frustumCulled = false;
    spLines.renderOrder = 6;
    s.scene.add(spLines);
    s.sparkBursts.push({ lines: spLines, geo: spGeo, mat: spMat, posAttr, alphaAttr, data: spData, age: 0, maxAge: 1.0 });

    // Accompanying dust / leaf cloud puff
    const puffColor = kind === 'tree' ? 0x2d4a26 : kind === 'wood' ? 0x614c38 : 0x566068;
    for (let i = 0; i < 3; i++) {
      const smMat = new THREE.SpriteMaterial({
        map: s.smokeTex,
        color: puffColor,
        transparent: true,
        opacity: 0.48,
        depthWrite: false,
      });
      const sm = new THREE.Sprite(smMat);
      sm.position.copy(worldPos).add(new THREE.Vector3((Math.random() - 0.5) * 2.2, Math.random() * 1.4, (Math.random() - 0.5) * 2.2));
      const sz = 1.6 + Math.random() * 1.3;
      sm.scale.set(sz, sz, 1);
      sm.renderOrder = 4;
      s.scene.add(sm);
      s.smokePuffs.push({
        sprite: sm,
        mat: smMat,
        vx: (Math.random() - 0.5) * 3.8,
        vy: 1.8 + Math.random() * 2.4,
        vz: (Math.random() - 0.5) * 3.8,
        age: 0,
        maxAge: 1.6 + Math.random() * 0.6,
        startSize: sz,
        endSize: sz * 2.8,
        baseOpacity: 0.45,
      });
    }
  }

  return {
    portCannons,
    starboardCannons,
    bowCannons,
    firePort,
    fireStarboard,
    fireDoubleBroadside,
    fireBow,
    fireSingleCannon,
    rebindShipCannons,
    spawnExternalBurst,
    spawnDebrisBurst,
    toggleAmmo,
    toggleActionCam,
    setLocked: (locked) => {
      _state.locked = locked;
    },
    setOptimized: (flag) => {
      _state.optimized = !!flag;
    },
    setCombatHooks: ({ onProjectileHitCheck, onVolleyFired, getHeatedBonus, getLockedTarget, clearLockedTarget, onOutOfRange } = {}) => {
      _state.onProjectileHitCheck = onProjectileHitCheck || null;
      _state.onVolleyFired = onVolleyFired || null;
      _state.getHeatedBonus = getHeatedBonus || null;
      _state.getLockedTarget = getLockedTarget || null;
      _state.clearLockedTarget = clearLockedTarget || null;
      _state.onOutOfRange = onOutOfRange || null;
    },
    getState: () => ({
      ammo: _state.ammo,
      actionCamEnabled: _state.actionCamEnabled,
      cooldowns: { ..._state.cooldowns },
      reloadTime: _state.currentReloadTime || RELOAD_TIME,
    }),
  };
}

/**
 * Steps cannon cooldowns, staggered volleys, recoil animation, muzzle flashes,
 * spark streaks, billowing black-powder smoke, ballistic cannonball trajectories
 * with 4-stage wave impacts, and optional Cinematic Volley Cam.
 */
export function updateCannons(dt, elapsedTime) {
  const s = _state;
  if (!s) return;

  // Cooldowns
  for (const key of ['port', 'starboard', 'bow']) {
    if (s.cooldowns[key] > 0) s.cooldowns[key] = Math.max(0, s.cooldowns[key] - dt);
  }

  // Process staggered volley queue
  for (let i = s.pendingShots.length - 1; i >= 0; i--) {
    s.pendingShots[i].delay -= dt;
    if (s.pendingShots[i].delay <= 0) {
      const shot = s.pendingShots.splice(i, 1)[0];
      // Fire via same internal helper stored via closure on cannons — trigger inline
      fireQueued(shot.cannon);
    }
  }

  // Smooth barrel recoil kick-back and recovery (only on visible Bow Chaser meshes)
  for (const group of [s.portCannons, s.starboardCannons, s.bowCannons]) {
    for (const c of group) {
      if (c.recoil > 0) {
        c.recoil = Math.max(0, c.recoil - dt * 2.2);
        if (c.barrelGroup) c.barrelGroup.position.z = -c.recoil * 0.58;
      } else if (c.barrelGroup) {
        c.barrelGroup.position.z = 0;
      }
    }
  }

  // Update pooled muzzle flash PointLights (95ms exponential decay)
  for (const key of ['port', 'starboard', 'bow']) {
    const fl = s.flashLights[key];
    if (fl.age < 0.25) {
      fl.age += dt;
      fl.light.intensity = 48.0 * Math.exp(-fl.age / 0.042);
    } else {
      fl.light.intensity = 0;
    }
  }

  // Update volumetric orange-gold muzzle flash sprites
  for (let i = s.muzzleFlashes.length - 1; i >= 0; i--) {
    const f = s.muzzleFlashes[i];
    f.age += dt;
    if (f.age >= f.maxAge) {
      if (f.pooled) {
        f.sprite.visible = false;
        s.flashPool.push(f);
      } else {
        s.scene.remove(f.sprite);
        f.mat.dispose();
      }
      s.muzzleFlashes.splice(i, 1);
      continue;
    }
    const t = f.age / f.maxAge;
    const sz = 1.9 + t * 2.9;
    f.sprite.scale.set(sz, sz, 1);
    f.mat.opacity = Math.pow(1 - t, 1.5);
  }

  // Update 35-spark black-powder line bursts
  for (let i = s.sparkBursts.length - 1; i >= 0; i--) {
    const b = s.sparkBursts[i];
    b.age += dt;
    if (b.age >= b.maxAge) {
      if (b.pooled) {
        b.lines.visible = false;
        if (b.blend === 'norm') s.sparkPoolNorm.push(b);
        else s.sparkPoolAdd.push(b);
      } else {
        s.scene.remove(b.lines);
        b.geo.dispose();
        b.mat.dispose();
      }
      s.sparkBursts.splice(i, 1);
      continue;
    }
    const pArr = b.posAttr.array;
    const aArr = b.alphaAttr.array;
    for (let k = 0; k < b.data.length; k++) {
      const d = b.data[k];
      d.vy -= SPARK_GRAVITY * dt;
      d.vx *= Math.exp(-dt * 2.4);
      d.vz *= Math.exp(-dt * 2.4);
      d.x += d.vx * dt;
      d.y += d.vy * dt;
      d.z += d.vz * dt;
      const p6 = k * 6;
      pArr[p6] = d.x; pArr[p6 + 1] = d.y; pArr[p6 + 2] = d.z;
      pArr[p6 + 3] = d.x - d.vx * 0.032;
      pArr[p6 + 4] = d.y - d.vy * 0.032;
      pArr[p6 + 5] = d.z - d.vz * 0.032;
      const life = Math.max(0, 1 - b.age / d.maxLife);
      aArr[k * 2] = life;
      aArr[k * 2 + 1] = 0;
    }
    b.posAttr.needsUpdate = true;
    b.alphaAttr.needsUpdate = true;
  }

  // Update billowing black-powder smoke puffs (3.0s downwind drift)
  for (let i = s.smokePuffs.length - 1; i >= 0; i--) {
    const sm = s.smokePuffs[i];
    sm.age += dt;
    if (sm.age >= sm.maxAge) {
      if (sm.pooled) {
        sm.sprite.visible = false;
        if (sm.blend === 'add') s.smokePoolAdd.push(sm);
        else s.smokePoolNorm.push(sm);
      } else {
        s.scene.remove(sm.sprite);
        sm.mat.dispose();
      }
      s.smokePuffs.splice(i, 1);
      continue;
    }
    const t = sm.age / sm.maxAge;
    sm.vx = sm.vx * Math.exp(-dt * 1.45) + WIND_DRIFT.x * dt * 0.85;
    sm.vz = sm.vz * Math.exp(-dt * 1.45) + WIND_DRIFT.z * dt * 0.85;
    sm.vy = sm.vy * Math.exp(-dt * 0.9) + WIND_DRIFT.y * dt * 0.3;
    sm.sprite.position.x += sm.vx * dt;
    sm.sprite.position.y += sm.vy * dt;
    sm.sprite.position.z += sm.vz * dt;
    const sz = sm.startSize + (sm.endSize - sm.startSize) * (1 - Math.pow(1 - t, 1.9));
    sm.sprite.scale.set(sz, sz, 1);
    sm.mat.opacity = sm.baseOpacity * Math.pow(1 - t, 1.35);
  }

  // Update ballistic cannonball trajectories & wave impacts
  for (let i = s.projectiles.length - 1; i >= 0; i--) {
    const p = s.projectiles[i];
    p.age += dt;
    p.vel.y -= GRAVITY * dt;
    p.pos.addScaledVector(p.vel, dt);
    p.mesh.position.copy(p.pos);

    // Smoke trail (iron) or fiery spark trail (heated)
    p.trailTimer -= dt;
    if (p.trailTimer <= 0) {
      p.trailTimer = p.ammo === 'heated' ? 0.025 : 0.045;
      const isHeated = p.ammo === 'heated';
      const targetPool = isHeated ? s.smokePoolAdd : s.smokePoolNorm;
      let ts, tMat;
      if (s.optimized && targetPool.length > 0) {
        const slot = targetPool.pop();
        ts = slot.sprite; tMat = slot.mat;
        tMat.map = isHeated ? s.flashTex : s.smokeTex;
        if (isHeated) tMat.color.setRGB(2.6, 1.2, 0.32);
        else tMat.color.setHex(0x677078);
        tMat.opacity = isHeated ? 0.68 : 0.28;
        ts.visible = true;
      } else {
        tMat = new THREE.SpriteMaterial({
          map: isHeated ? s.flashTex : s.smokeTex,
          color: isHeated ? new THREE.Color(2.6, 1.2, 0.32) : 0x677078,
          transparent: true,
          opacity: isHeated ? 0.68 : 0.28,
          depthWrite: false,
          blending: isHeated ? THREE.AdditiveBlending : THREE.NormalBlending,
        });
        ts = new THREE.Sprite(tMat);
        ts.renderOrder = 4;
        s.scene.add(ts);
      }
      ts.position.copy(p.pos);
      const sz = isHeated ? 0.72 : 0.85;
      ts.scale.set(sz, sz, 1);
      s.smokePuffs.push({
        sprite: ts,
        mat: tMat,
        vx: (Math.random() - 0.5) * 0.8,
        vy: 0.4 + Math.random() * 0.5,
        vz: (Math.random() - 0.5) * 0.8,
        age: 0,
        maxAge: isHeated ? 0.42 : 0.95,
        startSize: sz,
        endSize: sz * (isHeated ? 1.8 : 2.6),
        baseOpacity: isHeated ? 0.65 : 0.26,
        pooled: s.optimized,
        blend: isHeated ? 'add' : 'norm',
      });
    }

    if (s.onProjectileHitCheck && s.onProjectileHitCheck(p, elapsedTime)) {
      p.mesh.visible = false;
      s.projPool.push(p.mesh);
      s.projectiles.splice(i, 1);
      continue;
    }

    const waveY = getWaveHeightAt(p.pos.x, p.pos.z, elapsedTime);
    if (p.pos.y <= waveY || p.age > (p.maxAge ?? 5.0)) {
      if (p.pos.y <= waveY) {
        p.pos.y = waveY;
        spawnOceanSplash(s.scene, p.pos, 0.75, p.ammo === 'heated' ? 0xffaa55 : 0xd8ecff);
      }
      p.mesh.visible = false;
      s.projPool.push(p.mesh);
      s.projectiles.splice(i, 1);
    }
  }

  // Optional Cinematic Volley Cam smoothly framing broadsides, then yielding cleanly
  if (s.camOverride.active) {
    s.camOverride.timer += dt;
    const t = s.ship.getTransform();
    const sideSign = s.camOverride.side === 'port' ? 1 : s.camOverride.side === 'starboard' ? -1 : 1;
    const flankX = t.port.x * sideSign;
    const flankZ = t.port.z * sideSign;

    s.tmpCamDesired.set(
      t.position.x + flankX * 30 - t.forward.x * 20,
      Math.max(7.2, t.position.y + 8.0),
      t.position.z + flankZ * 30 - t.forward.z * 20
    );
    s.tmpTargetDesired.set(
      t.position.x + flankX * 6,
      t.position.y + 5.8,
      t.position.z + flankZ * 6
    );

    const alpha = 1 - Math.exp(-dt * 2.6);
    s.camera.position.lerp(s.tmpCamDesired, alpha);
    s.controls.target.lerp(s.tmpTargetDesired, alpha);

    if (s.camOverride.timer >= s.camOverride.duration) {
      s.camOverride.active = false;
    }
  }
}

/**
 * Returns live artillery reload progress and active ammo type for the minimal HUD.
 */
export function getCannonHUDState() {
  if (!_state) {
    return {
      ammo: 'iron',
      reloadFraction: 1,
      portFraction: 1,
      starboardFraction: 1,
      bowFraction: 1,
      maxCooldown: 0,
      actionCamEnabled: false,
      reloadTime: RELOAD_TIME,
    };
  }
  const rt = _state.currentReloadTime || RELOAD_TIME;
  const maxCd = Math.max(_state.cooldowns.port, _state.cooldowns.starboard, _state.cooldowns.bow);
  return {
    ammo: _state.ammo,
    reloadFraction: 1 - maxCd / rt,
    portFraction: Math.max(0, Math.min(1, 1 - _state.cooldowns.port / rt)),
    starboardFraction: Math.max(0, Math.min(1, 1 - _state.cooldowns.starboard / rt)),
    bowFraction: Math.max(0, Math.min(1, 1 - _state.cooldowns.bow / rt)),
    maxCooldown: maxCd,
    actionCamEnabled: _state.actionCamEnabled,
    reloadTime: rt,
  };
}

// Zero-allocation dynamic ballistic lead + parabolic elevation solver for target-locked shots.
// Uses low-angle exact quadratic root over range-scaled speed so close shots stay crisp/flat
// while medium-to-long shots arc high over the waves and lead by real flight time R/(v*cos(θ)).
function solveLockedBallisticVelocity(mx, my, mz, target, baseSpeed, maxSpeed, out) {
  const tPos = target.pivot ? target.pivot.position : target.position;
  const tVelX = target.velocity ? target.velocity.x : (target.forward ? target.forward.x * (target.speed || 0) : 0);
  const tVelZ = target.velocity ? target.velocity.z : (target.forward ? target.forward.z * (target.speed || 0) : 0);
  const aimY = tPos.y + (target.dimensions?.height ? target.dimensions.height * 0.22 : 3.6);

  let flightT = Math.hypot(tPos.x - mx, tPos.z - mz) / Math.max(1.0, baseSpeed);
  let dx = tPos.x - mx;
  let dz = tPos.z - mz;
  let dy = aimY - my;
  let R = Math.max(0.5, Math.hypot(dx, dz));
  let speed = baseSpeed;
  let angle = 0.25;
  let outOfRange = false;

  for (let iter = 0; iter < 4; iter++) {
    const px = tPos.x + tVelX * flightT;
    const pz = tPos.z + tVelZ * flightT;
    dx = px - mx;
    dz = pz - mz;
    R = Math.max(0.5, Math.hypot(dx, dz));
    dy = aimY - my;

    // Conservatively raise speed with range so medium/long shots arc visibly instead of flattening
    const needSpeed = Math.sqrt(GRAVITY * (R + Math.abs(dy)) * 1.15);
    speed = THREE.MathUtils.clamp(needSpeed, baseSpeed, maxSpeed);

    const v2 = speed * speed;
    const disc = v2 * v2 - GRAVITY * (GRAVITY * R * R + 2.0 * dy * v2);
    if (disc >= 0) {
      outOfRange = false;
      const tanTheta = (v2 - Math.sqrt(disc)) / (GRAVITY * R);
      angle = Math.atan(tanTheta);
    } else {
      // Beyond max ballistic range: optimal max-range launch angle ~45° adjusted for vertical delta
      outOfRange = true;
      angle = THREE.MathUtils.clamp(Math.PI * 0.25 + 0.5 * Math.atan2(dy, R), 0.55, 0.92);
    }

    const vHoriz = Math.max(0.5, speed * Math.cos(angle));
    flightT = Math.min(7.5, R / vHoriz);
  }

  const invR = 1.0 / Math.max(0.5, R);
  const vHoriz = speed * Math.cos(angle);
  out.vx = dx * invR * vHoriz;
  out.vy = speed * Math.sin(angle);
  out.vz = dz * invR * vHoriz;
  out.flightTime = flightT;
  out.range = R;
  out.angle = angle;
  out.outOfRange = outOfRange;
  return out;
}

// Helper reusing fire logic cleanly from updateCannons
let _fireQueuedFn = null;
function fireQueued(cannon) {
  if (_fireQueuedFn) _fireQueuedFn(cannon);
}
