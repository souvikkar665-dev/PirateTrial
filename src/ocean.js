import * as THREE from 'three/webgpu';
import {
  abs,
  attribute,
  cameraPosition,
  clamp,
  color,
  cos,
  cross,
  dot,
  exp,
  float,
  floor,
  Fn,
  fract,
  hash,
  If,
  instanceIndex,
  length,
  max,
  min,
  mix,
  mx_noise_float,
  normalize,
  positionLocal,
  positionWorld,
  pow,
  reflect,
  sin,
  smoothstep,
  sqrt,
  texture,
  textureLevel,
  uint,
  uniform,
  uv,
  Var,
  varying,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { createOceanFFT, FFT_CASCADES } from './oceanFFT.js';
import { appendHullDiscardCheck } from './hullMask.js';

/**
 * Compatibility metadata kept exported for external modules.
 * All physical waves are now computed purely by the GPU Stockham FFT solver
 * in `src/oceanFFT.js` (zero Gerstner fallback or secondary ocean!).
 */
export const WAVE_COMPONENTS = [
  { dirX: 0.905, dirZ: 0.425, amp: 1.55, k: 0.055, speed: 1.0, steepness: 0.85 },
  { dirX: 0.465, dirZ: 0.885, amp: 0.95, k: 0.037, speed: 0.85, steepness: 0.65 },
];

export const MAX_WAVE_AMP = 4.65;

// Live reference to active FFT ocean solver so exported sampleOceanHeight / getWaveHeightAt
// query the non-blocking async GPU FFT height readback buffer seamlessly across the whole game.
let _activeOceanFFT = null;

export function sampleOceanHeight(x, z, _t = 0) {
  if (!_activeOceanFFT) return 0;
  return _activeOceanFFT.sampleHeight(x, z);
}

export const getWaveHeightAt = sampleOceanHeight;

const smoothstepJS = (low, high, x) => {
  const t = Math.max(0, Math.min(1, (x - low) / Math.max(0.0001, high - low)));
  return t * t * (3 - 2 * t);
};

// ── Phase 5: Long Bright Churned Curved Wake Ribbons + Bow Wave & GPU Spray ──
const WAKE_NODE_COUNT = 38;
const WAKE_MAX_AGE = 6.2;
const WAKE_EMIT_INTERVAL = 0.11;
const WAKE_SPREAD_RATE = 1.65;
const WAKE_MAX_OPACITY = 0.82;

export function createShipWakeRibbon(scene, options = {}) {
  let halfWidthBase = Math.max(2.6, (options.beam || 8) * 0.56);
  let sternOffset = Math.max(4.0, (options.halfLength || 15) * 0.48);
  const maxAge = options.maxAge ?? WAKE_MAX_AGE;

  const vertCount = WAKE_NODE_COUNT * 3;
  const positions = new Float32Array(vertCount * 3);
  const uvs = new Float32Array(vertCount * 2);
  const alphas = new Float32Array(vertCount);
  const indices = [];

  for (let i = 0; i < WAKE_NODE_COUNT - 1; i++) {
    const r0 = i * 3;
    const r1 = (i + 1) * 3;
    indices.push(r0, r1, r0 + 1, r0 + 1, r1, r1 + 1);
    indices.push(r0 + 1, r1 + 1, r0 + 2, r0 + 2, r1 + 1, r1 + 2);
  }

  const geo = new THREE.BufferGeometry();
  const posAttr = new THREE.BufferAttribute(positions, 3);
  const uvAttr = new THREE.BufferAttribute(uvs, 2);
  const alphaAttr = new THREE.BufferAttribute(alphas, 1);
  posAttr.setUsage(THREE.DynamicDrawUsage);
  uvAttr.setUsage(THREE.DynamicDrawUsage);
  alphaAttr.setUsage(THREE.DynamicDrawUsage);

  geo.setAttribute('position', posAttr);
  geo.setAttribute('uv', uvAttr);
  geo.setAttribute('aWakeAlpha', alphaAttr);
  geo.setIndex(indices);

  const uTime = uniform(0);
  const uLightBoost = uniform(0);
  const uFoamGain = uniform(1.0);
  const aWakeAlpha = attribute('aWakeAlpha', 'float');
  const vWakeAlpha = varying(aWakeAlpha, 'vWakeAlpha');

  const wakeFrag = Fn(() => {
    const wuv = uv();
    const across = wuv.x;
    const arcLen = wuv.y;

    // Outer edge feather + churning dual Kelvin ribbons + turbulent frothy centerline
    const outerFade = smoothstep(float(0.0), float(0.15), across)
      .mul(float(1.0).sub(smoothstep(float(0.85), float(1.0), across)));
    const twinDist = min(abs(across.sub(0.22)), abs(across.sub(0.78)));
    const twinBands = float(1.0).sub(smoothstep(float(0.06), float(0.27), twinDist));
    const centerChurn = float(1.0).sub(smoothstep(float(0.0), float(0.42), abs(across.sub(0.5)))).mul(0.88);
    const ribbonProfile = max(twinBands, centerChurn).mul(outerFade);

    // Lacy wind-streaked cellular turbulence locked in world space along curved turn path
    const p1 = vec2(across.mul(5.8), arcLen.mul(0.22).add(uTime.mul(0.06)));
    const p2 = vec2(across.mul(14.5).add(3.7), arcLen.mul(0.55).sub(uTime.mul(0.10)));
    const p3 = vec2(across.mul(24.0).sub(9.1), arcLen.mul(1.05).add(uTime.mul(0.14)));
    const n1 = mx_noise_float(p1).mul(0.5).add(0.5);
    const n2 = float(1.0).sub(smoothstep(float(0.0), float(0.55), abs(mx_noise_float(p2))));
    const n3 = mx_noise_float(p3).mul(0.5).add(0.5);
    const lace = smoothstep(float(0.18), float(0.68), n1.mul(0.42).add(n2.mul(0.38)).add(n3.mul(0.20)));

    // Bright churned aerated seafoam reacting dramatically to lightning (Target Frames 3 & 4)
    const baseCol = mix(color(0x7c8f9f), color(0xdde8f2), clamp(vWakeAlpha.mul(1.15).add(uLightBoost.mul(0.6)), 0.0, 1.0));
    const litCol = baseCol.mul(float(0.58).add(uLightBoost.mul(1.65)));

    const alpha = clamp(
      ribbonProfile.mul(lace).mul(vWakeAlpha).mul(float(WAKE_MAX_OPACITY)).mul(uFoamGain),
      0.0,
      float(0.88)
    );
    appendHullDiscardCheck();
    return vec4(litCol, alpha);
  });

  const mat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    fog: true,
    polygonOffset: true,
    polygonOffsetFactor: -4,
    polygonOffsetUnits: -4,
  });
  mat.fragmentNode = wakeFrag();

  const mesh = new THREE.Mesh(geo, mat);
  mesh.name = options.name || 'WorldSpaceWakeRibbon';
  mesh.frustumCulled = false;
  mesh.renderOrder = 3;
  mesh.visible = false;
  scene.add(mesh);

  // GPU instanced bow-wave spray & turbulent wake mist particles (pure vertex-animated!)
  const SPRAY_COUNT = options.sprayCount ?? 180;
  const sprayGeo = new THREE.PlaneGeometry(1, 1);
  const uShipPos = uniform(new THREE.Vector3());
  const uShipFwd = uniform(new THREE.Vector3(0, 0, 1));
  const uShipRight = uniform(new THREE.Vector3(1, 0, 0));
  const uSpraySpeed = uniform(0);
  const uSprayHalfW = uniform(halfWidthBase);
  const uSprayBowZ = uniform(sternOffset * 1.15);

  const sIdx = instanceIndex;
  const sRandA = hash(sIdx.add(uint(17)));
  const sRandB = hash(sIdx.add(uint(991)));
  const sRandC = hash(sIdx.add(uint(2411)));
  const sRandD = hash(sIdx.add(uint(5197)));

  const sLifePeriod = mix(float(0.65), float(1.45), sRandC);
  const sAge = fract(uTime.div(sLifePeriod).add(sRandA));
  const sAgeSec = sAge.mul(sLifePeriod);

  // Alternate port/starboard bow spray shoulders bursting outward and trailing back
  const sideSign = sRandB.greaterThan(0.5).select(float(1.0), float(-1.0));
  const isBow = sRandD.greaterThan(0.28);
  const emitForward = isBow.select(
    uSprayBowZ.sub(sRandA.mul(uSprayBowZ.mul(0.55))),
    uSprayBowZ.negate().mul(mix(float(0.65), float(1.25), sRandA))
  );
  const emitSide = isBow.select(
    sideSign.mul(uSprayHalfW.mul(mix(float(0.32), float(0.88), sRandC))),
    sideSign.mul(uSprayHalfW.mul(mix(float(0.15), float(1.10), sRandC)))
  );

  const speedFactor = clamp(uSpraySpeed.div(float(12.0)), float(0.0), float(1.4));
  const outVel = sideSign.mul(mix(float(2.2), float(6.5), sRandB)).mul(speedFactor);
  const upVel = isBow.select(mix(float(3.6), float(8.8), sRandD), mix(float(1.6), float(4.2), sRandD)).mul(speedFactor);
  const aftDrift = mix(float(-2.0), float(-7.5), sRandA).mul(speedFactor);

  const localOffX = emitSide.add(outVel.mul(sAgeSec));
  const localOffY = upVel.mul(sAgeSec).sub(float(5.6).mul(sAgeSec).mul(sAgeSec)).add(0.4);
  const localOffZ = emitForward.add(aftDrift.mul(sAgeSec));

  const sprayCenter = uShipPos
    .add(uShipRight.mul(localOffX))
    .add(uShipFwd.mul(localOffZ))
    .add(vec3(float(0.0), max(localOffY, float(-0.2)), float(0.0)));

  const toCam = normalize(cameraPosition.sub(sprayCenter));
  const camRight = normalize(cross(vec3(0.0, 1.0, 0.0), toCam).add(vec3(0.0001, 0.0, 0.0)));
  const camUp = normalize(cross(toCam, camRight));
  const pSize = mix(float(0.85), float(3.4), sAge).mul(mix(float(0.75), float(1.55), sRandC));

  const sprayMat = new THREE.MeshBasicNodeMaterial({
    transparent: true,
    depthWrite: false,
    side: THREE.DoubleSide,
    fog: true,
  });
  sprayMat.positionNode = sprayCenter
    .add(camRight.mul(positionLocal.x.mul(pSize)))
    .add(camUp.mul(positionLocal.y.mul(pSize)));

  const sUV = uv().sub(0.5);
  const sDist = length(sUV).mul(2.0);
  const sMask = pow(max(float(1.0).sub(sDist), float(0.0001)), float(2.2));
  const sFade = smoothstep(float(0.0), float(0.14), sAge).mul(float(1.0).sub(smoothstep(float(0.42), float(1.0), sAge)));
  const sSpeedGate = smoothstep(float(1.2), float(6.0), uSpraySpeed);
  const sprayLit = mix(color(0x889cab), color(0xe4effa), uLightBoost.mul(0.85)).mul(float(0.62).add(uLightBoost.mul(1.2)));
  const sprayFrag = Fn(() => {
    const a = clamp(sMask.mul(sFade).mul(sSpeedGate).mul(0.32).mul(uFoamGain), float(0.0), float(0.55));
    appendHullDiscardCheck();
    return vec4(sprayLit, a);
  });
  sprayMat.fragmentNode = sprayFrag();

  const sprayMesh = new THREE.InstancedMesh(sprayGeo, sprayMat, SPRAY_COUNT);
  sprayMesh.name = `${options.name || 'Wake'}_Spray`;
  sprayMesh.frustumCulled = false;
  sprayMesh.renderOrder = 4;
  sprayMesh.visible = false;
  scene.add(sprayMesh);

  const nodes = Array.from({ length: WAKE_NODE_COUNT }, () => ({
    x: 0, z: 0, rx: 1, rz: 0,
    baseHalfW: halfWidthBase, spread: 0,
    age: maxAge + 1, strength: 0, arcDist: 0,
  }));

  let initialized = false;
  let emitTimer = 0;
  let totalArc = 0;
  let lastAnchorX = 0;
  let lastAnchorZ = 0;
  let hasActiveWake = false;

  function reset() {
    initialized = false;
    emitTimer = 0;
    totalArc = 0;
    for (let i = 0; i < WAKE_NODE_COUNT; i++) {
      nodes[i].age = maxAge + 1;
      nodes[i].strength = 0;
      nodes[i].spread = 0;
      alphas[i * 3] = 0;
      alphas[i * 3 + 1] = 0;
      alphas[i * 3 + 2] = 0;
    }
    alphaAttr.needsUpdate = true;
    mesh.visible = false;
    sprayMesh.visible = false;
    hasActiveWake = false;
  }

  function setDimensions(beam, halfLength) {
    halfWidthBase = Math.max(2.6, (beam || 8) * 0.56);
    sternOffset = Math.max(4.0, (halfLength || 15) * 0.48);
    uSprayHalfW.value = halfWidthBase;
    uSprayBowZ.value = Math.max(8.0, (halfLength || 15) * 0.88);
  }

  function update(elapsedTime, dt, shipPos, forward, right, currentSpeed, maxSpeed = 14) {
    uTime.value = elapsedTime;
    const stepDt = Math.min(Math.max(dt, 0), 0.1);
    const fwdSpd = Math.max(0, currentSpeed);
    const sx = shipPos.x - forward.x * sternOffset;
    const sz = shipPos.z - forward.z * sternOffset;
    const wakeStrength = smoothstepJS(0.45, Math.max(1.2, maxSpeed * 0.52), fwdSpd);

    // Sync global lightning & foam slider uniforms if available
    if (_activeOceanFFT) {
      uFoamGain.value = _activeOceanFFT.params._globalFoamGain ?? 1.0;
      uLightBoost.value = _activeOceanFFT.params._globalLightning ?? 0.0;
    }

    // Update GPU spray shader uniforms
    uShipPos.value.copy(shipPos);
    uShipFwd.value.copy(forward);
    uShipRight.value.copy(right);
    uSpraySpeed.value = fwdSpd;
    sprayMesh.visible = fwdSpd > 1.25;

    // Fast skip: when stopped with zero lingering wake nodes, avoid 114 FFT height lookups
    if (initialized && wakeStrength <= 0.001 && !hasActiveWake) {
      if (mesh.visible) mesh.visible = false;
      return;
    }

    if (!initialized || Math.hypot(sx - lastAnchorX, sz - lastAnchorZ) > 55) {
      for (let i = 0; i < WAKE_NODE_COUNT; i++) {
        const n = nodes[i];
        n.x = sx; n.z = sz; n.rx = right.x; n.rz = right.z;
        n.baseHalfW = halfWidthBase; n.spread = 0;
        n.age = i === 0 && wakeStrength > 0.001 ? 0 : maxAge + 1;
        n.strength = i === 0 ? wakeStrength : 0;
        n.arcDist = 0;
      }
      lastAnchorX = sx; lastAnchorZ = sz;
      initialized = true; emitTimer = 0;
    } else {
      for (let i = 0; i < WAKE_NODE_COUNT; i++) {
        const n = nodes[i];
        if (n.age <= maxAge) {
          n.age += stepDt;
          n.spread += stepDt * WAKE_SPREAD_RATE;
        }
      }
      const movedDist = Math.hypot(sx - lastAnchorX, sz - lastAnchorZ);
      emitTimer += stepDt;
      const emitSpacing = Math.max(1.3, Math.min(3.5, halfWidthBase * 0.52));
      if (wakeStrength > 0.001 && (movedDist >= emitSpacing || emitTimer >= WAKE_EMIT_INTERVAL)) {
        totalArc += movedDist;
        const recycled = nodes.pop();
        recycled.x = lastAnchorX;
        recycled.z = lastAnchorZ;
        recycled.rx = nodes[0].rx;
        recycled.rz = nodes[0].rz;
        recycled.baseHalfW = nodes[0].baseHalfW;
        recycled.spread = nodes[0].spread;
        const prevAlive = nodes[0].strength > 0.001 && nodes[0].age < maxAge;
        recycled.age = prevAlive ? nodes[0].age : maxAge + 1;
        recycled.strength = prevAlive ? nodes[0].strength : 0;
        recycled.arcDist = Math.max(0, totalArc - movedDist);
        nodes.splice(1, 0, recycled);
        lastAnchorX = sx; lastAnchorZ = sz; emitTimer = 0;
      }
      const head = nodes[0];
      if (wakeStrength > 0.001) {
        head.x = sx; head.z = sz; head.rx = right.x; head.rz = right.z;
        head.baseHalfW = halfWidthBase; head.spread = 0;
        head.age = 0; head.strength = wakeStrength; head.arcDist = totalArc;
      }
    }

    let anyVisible = false;
    for (let i = 0; i < WAKE_NODE_COUNT; i++) {
      const n = nodes[i];
      const life = Math.max(0, 1 - n.age / maxAge);
      const headSoft = i === 0 ? 0.90 : 1.0;
      const tailFade = Math.pow(life, 1.15) * headSoft * n.strength;
      if (tailFade > 0.004) anyVisible = true;

      const halfW = n.baseHalfW + n.spread;
      const lx = n.x - n.rx * halfW, lz = n.z - n.rz * halfW;
      const rxP = n.x + n.rx * halfW, rzP = n.z + n.rz * halfW;

      const ly = sampleOceanHeight(lx, lz, elapsedTime) + 0.09;
      const cy = sampleOceanHeight(n.x, n.z, elapsedTime) + 0.09;
      const ry = sampleOceanHeight(rxP, rzP, elapsedTime) + 0.09;

      const vi = i * 3;
      const v3 = vi * 3;
      positions[v3] = lx; positions[v3 + 1] = ly; positions[v3 + 2] = lz;
      positions[v3 + 3] = n.x; positions[v3 + 4] = cy; positions[v3 + 5] = n.z;
      positions[v3 + 6] = rxP; positions[v3 + 7] = ry; positions[v3 + 8] = rzP;

      const u2 = vi * 2;
      uvs[u2] = 0.0; uvs[u2 + 1] = n.arcDist;
      uvs[u2 + 2] = 0.5; uvs[u2 + 3] = n.arcDist;
      uvs[u2 + 4] = 1.0; uvs[u2 + 5] = n.arcDist;

      alphas[vi] = tailFade;
      alphas[vi + 1] = tailFade;
      alphas[vi + 2] = tailFade;
    }

    hasActiveWake = anyVisible;
    mesh.visible = anyVisible;
    if (anyVisible) {
      posAttr.needsUpdate = true;
      uvAttr.needsUpdate = true;
      alphaAttr.needsUpdate = true;
    }
  }

  function dispose() {
    scene.remove(mesh);
    scene.remove(sprayMesh);
    geo.dispose();
    mat.dispose();
    sprayGeo.dispose();
    sprayMat.dispose();
  }

  return { mesh, sprayMesh, update, reset, setDimensions, dispose };
}

/**
 * Phase 2: Crack-free, seam-free exponential camera-following ocean grid:
 *  - ~0.50 m vertex spacing right around the camera
 *  - Smooth exponential expansion out to ±1,520 m (3,040 m × 3,040 m coverage)
 *  - Zero T-junctions, zero cracks, zero overlapping seams, single draw call
 */
function buildAdaptiveOceanGeometry(segs = 216) {
  const halfSeg = segs / 2;
  const positions = new Float32Array((segs + 1) * (segs + 1) * 3);
  const indices = new Uint32Array(segs * segs * 6);

  const mapCoord = (idx) => {
    const t = (idx - halfSeg) / halfSeg; // -1 .. +1
    const s = Math.sign(t);
    const a = Math.abs(t);
    // Near camera dt = 1/108 => dx ≈ 0.50 m; far edge => 1520 m!
    return s * (54.0 * a + 1466.0 * Math.pow(a, 3.8));
  };

  let p = 0;
  for (let iz = 0; iz <= segs; iz++) {
    const z = mapCoord(iz);
    for (let ix = 0; ix <= segs; ix++) {
      const x = mapCoord(ix);
      positions[p++] = x;
      positions[p++] = 0;
      positions[p++] = z;
    }
  }

  let k = 0;
  const row = segs + 1;
  for (let iz = 0; iz < segs; iz++) {
    for (let ix = 0; ix < segs; ix++) {
      const a = iz * row + ix;
      const b = a + 1;
      const c = a + row;
      const d = c + 1;
      indices[k++] = a;
      indices[k++] = c;
      indices[k++] = b;
      indices[k++] = b;
      indices[k++] = c;
      indices[k++] = d;
    }
  }

  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geo.setIndex(new THREE.BufferAttribute(indices, 1));
  return geo;
}

// GGX microfacet specular helper (single unified lighting path, zero clamping!)
const ggxSpecular = (N, V, L, rough) => {
  const NdotV = max(dot(N, V), float(0.001));
  const NdotL = max(dot(N, L), float(0.0));
  const H = normalize(L.add(V));
  const NdotH = max(dot(N, H), float(0.0));
  const VdotH = max(dot(V, H), float(0.0));

  const a = rough.mul(rough);
  const a2 = a.mul(a);
  const denom = NdotH.mul(NdotH).mul(a2.sub(1.0)).add(1.0);
  const D = a2.div(max(float(Math.PI).mul(denom).mul(denom), float(1e-5)));

  const k = rough.add(1.0).mul(rough.add(1.0)).mul(0.125);
  const G1v = NdotV.div(NdotV.mul(float(1.0).sub(k)).add(k));
  const G1l = NdotL.div(NdotL.mul(float(1.0).sub(k)).add(k));

  const F = float(0.02).add(float(0.98).mul(pow(max(float(1.0).sub(VdotH), float(0.0001)), float(5.0))));
  return D.mul(G1v).mul(G1l).mul(F).div(max(float(4.0).mul(NdotV), float(0.001)));
};

const MAX_HARBOR_LAMPS = 5;
const MAX_ISLANDS = 5;
const MAX_HULLS = 7;

/**
 * Full Night-Storm GPU Stockham FFT Ocean (Phases 1–7):
 *  - 3 non-overlapping cascades (257 m, 41 m, 7 m), 256×256 default (128 low toggle)
 *  - Camera-following crack-free ~0.50 m near-field adaptive mesh
 *  - Single consistent lighting path (MeshBasicNodeMaterial -> HDR linear -> ACES)
 *  - Exact F0 = 0.02 Schlick Fresnel reflecting shared visible `env.sampleStormSky`
 *  - GGX specular paths from moon/cloud-break, lightning, 3 ship lanterns & ALL 5 harbor lamps
 *  - Persistent accumulated Jacobian foam + lacy wind streaks + rock/dock/hull contact foam
 *  - Raindrop surface ripples near camera (< 65 m)
 */
export function createOcean(sunDirection, options = {}) {
  const { env = null, resolution = 256, optimized = false } = options;
  let isOptimized = !!optimized;

  let fft = createOceanFFT({
    resolution,
    windSpeed: 20.0,
    waveHeight: 1.0,
    choppiness: 0.85,
  });
  _activeOceanFFT = fft;

  const uTime = uniform(0);
  const uMeshSnapXZ = uniform(new THREE.Vector2(0, 0));
  const uSunDir = uniform(sunDirection.clone().normalize());
  const uLightningDir = uniform(new THREE.Vector3(-0.35, 0.45, -0.82).normalize());
  const uLightningBoost = uniform(0);
  const uFogColor = uniform(env ? env.baseFogColor.clone() : new THREE.Color(0x222b35));
  const uFogDensity = uniform(env ? env.baseFogDensity : 0.0029);

  // Tunable ocean sliders
  const uBaseRoughness = uniform(0.115);
  const uFoamGain = uniform(1.0);
  const uRainStrength = uniform(1.0);
  const uHazeMult = uniform(1.0);

  fft.params._globalFoamGain = 1.0;
  fft.params._globalLightning = 0.0;

  // Player ship lanterns (3) + dynamic colors
  const uLanternPos = [
    uniform(new THREE.Vector3(0, 6, 12)),
    uniform(new THREE.Vector3(2.6, 8.5, 0.2)),
    uniform(new THREE.Vector3(0, 13, -16)),
  ];
  const uLanternCol = [
    uniform(new THREE.Color(0xff9b38)),
    uniform(new THREE.Color(0xff9b38)),
    uniform(new THREE.Color(0xff9b38)),
  ];
  const uLanternGlow = uniform(1.0);

  // EVERY Harbor Dock lamp (arch beacon + 4 deck lanterns = 5 warm golden lamps!)
  const uHarborLamps = Array.from({ length: MAX_HARBOR_LAMPS }, () =>
    uniform(new THREE.Vector3(0, -1000, 0))
  );
  const uHarborCount = uniform(0);

  // Island shoreline contours (x, z, radius, active) + dock rectangle (x, z, halfW, halfL)
  const uIslands = Array.from({ length: MAX_ISLANDS }, () =>
    uniform(new THREE.Vector4(0, 0, -100, 0))
  );
  const uDockRect = uniform(new THREE.Vector4(0, -184, 3.6, 28.0));

  // Hull ellipses for contact foam around player + up to 6 enemy warships:
  // pos=(x, z, halfBeam, halfLen), dir=(fwdX, fwdZ, rightX, rightZ)
  const uHullPos = Array.from({ length: MAX_HULLS }, () =>
    uniform(new THREE.Vector4(99999, 99999, 1, 1))
  );
  const uHullDir = Array.from({ length: MAX_HULLS }, () =>
    uniform(new THREE.Vector4(0, 1, 1, 0))
  );

  const geometry = buildAdaptiveOceanGeometry(216);

  // Build material factory so switching FFT quality or profile cleanly rebinds shader
  function buildOceanMaterial(activeFFT, optFlag = isOptimized) {
    const [dTex0, dTex1, dTex2] = activeFFT.dispTextures;
    const [sTex0, sTex1, sTex2] = activeFFT.slopeTextures;
    const fTexA = activeFFT.foamTexA;
    const fTexB = activeFFT.foamTexB;
    const uFoamPing = activeFFT.uFoamPing;

    const L0 = float(FFT_CASCADES[0].length);
    const L1 = float(FFT_CASCADES[1].length);
    const L2 = float(FFT_CASCADES[2].length);

    // Snap world coordinate to 0.50 m increments so near-camera vertices never swim
    const worldRestXZ = positionLocal.xz.add(uMeshSnapXZ);
    const distFromCam = length(positionLocal.xz);
    const c1VertFade = float(1.0).sub(smoothstep(float(140.0), float(460.0), distFromCam));
    const c2VertFade = float(1.0).sub(smoothstep(float(35.0), float(125.0), distFromCam));
    const farCalm = float(1.0).sub(smoothstep(float(650.0), float(1420.0), distFromCam));

    const disp0 = texture(dTex0, worldRestXZ.div(L0));
    const disp1 = texture(dTex1, worldRestXZ.div(L1));
    const disp2 = texture(dTex2, worldRestXZ.div(L2));

    const totalDisp = disp0.xyz
      .add(disp1.xyz.mul(c1VertFade))
      .add(disp2.xyz.mul(c2VertFade))
      .mul(farCalm);

    const vRestXZ = varying(worldRestXZ, 'vRestXZ');
    const vWaveHeight = varying(totalDisp.y, 'vWaveHeight');
    const vFold0 = varying(disp0.w, 'vFold0');
    const vFold1 = varying(disp1.w, 'vFold1');

    const fragNode = Fn(() => {
      const restXZ = vRestXZ;
      const camVec = cameraPosition.sub(positionWorld);
      const camDist = length(camVec);
      const V = camVec.div(max(camDist, float(0.001)));

      // Per-pixel mipmapped slope lookup across all 3 non-overlapping FFT cascades
      const s0 = texture(sTex0, restXZ.div(L0));
      const s1 = texture(sTex1, restXZ.div(L1));
      const s2 = texture(sTex2, restXZ.div(L2));

      const fade1 = float(1.0).sub(smoothstep(float(280.0), float(900.0), camDist));
      const fade2 = float(1.0).sub(smoothstep(float(68.0), float(240.0), camDist));

      // Boost mid & fine cascade slopes slightly so golden/silver reflections shatter into crisp liquid ribbons
      let hx = s0.x.add(s1.x.mul(fade1).mul(1.18)).add(s2.x.mul(fade2).mul(1.38));
      let hz = s0.y.add(s1.y.mul(fade1).mul(1.18)).add(s2.y.mul(fade2).mul(1.38));
      const divD = s0.z.add(s1.z.mul(fade1)).add(s2.z.mul(fade2));

      // Raindrop expanding circular surface ripples near the camera (< 65 m)
      // Branchless flat evaluation avoids warp divergence / register pressure on Intel Gen-12LP
      const rainNear = float(1.0).sub(smoothstep(float(14.0), float(65.0), camDist)).mul(uRainStrength);
      const rpUV1 = restXZ.mul(0.85);
      const cell1 = floor(rpUV1);
      const f1 = fract(rpUV1).sub(0.5);
      const rnd1 = hash(uint(cell1.x.mul(73.0).add(cell1.y.mul(179.0)).add(513.0).abs()));
      const t1 = fract(uTime.mul(1.65).add(rnd1));
      const d1 = length(f1);
      const ring1 = sin(d1.sub(t1.mul(0.45)).mul(52.0))
        .mul(smoothstep(float(0.0), float(0.06), d1))
        .mul(float(1.0).sub(smoothstep(t1.mul(0.45).sub(0.05), t1.mul(0.45).add(0.04), d1)))
        .mul(float(1.0).sub(t1));
      const dir1 = f1.div(max(d1, float(0.001)));

      const rpUV2 = restXZ.mul(1.42).add(vec2(17.3, -9.7));
      const cell2 = floor(rpUV2);
      const f2 = fract(rpUV2).sub(0.5);
      const rnd2 = hash(uint(cell2.x.mul(131.0).add(cell2.y.mul(257.0)).add(919.0).abs()));
      const t2 = fract(uTime.mul(2.05).add(rnd2));
      const d2 = length(f2);
      const ring2 = sin(d2.sub(t2.mul(0.45)).mul(58.0))
        .mul(smoothstep(float(0.0), float(0.05), d2))
        .mul(float(1.0).sub(smoothstep(t2.mul(0.45).sub(0.04), t2.mul(0.45).add(0.04), d2)))
        .mul(float(1.0).sub(t2));
      const dir2 = f2.div(max(d2, float(0.001)));

      const rippleSlope = dir1.mul(ring1).add(dir2.mul(ring2)).mul(rainNear).mul(0.22);
      hx = hx.add(rippleSlope.x);
      hz = hz.add(rippleSlope.y);

      // Reconstruct world-space surface normal accounting for horizontal displacement divergence
      const N = normalize(vec3(hx.negate(), max(float(0.35), float(1.0).add(divD)), hz.negate()));
      const NdotV = clamp(dot(N, V), float(0.001), float(1.0));

      // Distance-based roughness ramp (Toksvig/anti-shimmer): 0.10–0.20 near -> smoother far
      const distRoughLift = smoothstep(float(55.0), float(520.0), camDist).mul(0.13);
      const specRough = clamp(uBaseRoughness.add(distRoughLift), float(0.07), float(0.38));

      // Physical Fresnel (F0 = 0.02, water IOR 1.333)
      const F = float(0.02).add(
        float(0.98).mul(pow(max(float(1.0).sub(NdotV), float(0.0001)), float(5.0)))
      );

      // ── Single Consistent Reflection Path: reflect the EXACT SAME visible stormy HDR sky! ──
      const reflDir = reflect(V.negate(), N);
      const clampedRefl = normalize(vec3(reflDir.x, max(reflDir.y, float(0.01)), reflDir.z));
      const skyReflection = env
        ? env.sampleStormSky(clampedRefl)
        : mix(uFogColor, color(0x465260), smoothstep(float(0.0), float(0.4), clampedRefl.y));

      // ── Deep water body (near-black teal-grey) + thin-crest SSS + shallow shore see-through ──
      const deepTealGrey = color(0x030a0d);
      const midTealGrey = color(0x07151b);
      const shallowTint = color(0x112a2c);
      const sssColor = color(0x183d40);

      const depthMix = clamp(vWaveHeight.div(float(3.8)).mul(0.5).add(0.5), float(0.0), float(1.0));
      let waterBody = mix(deepTealGrey, midTealGrey, depthMix);

      // Thin wave-crest subsurface scattering (backlit sea-green/slate translucency)
      const mainLightDir = normalize(mix(uSunDir, uLightningDir, clamp(uLightningBoost, 0.0, 1.0)));
      const backScatter = pow(max(dot(V.negate(), mainLightDir), float(0.0001)), float(2.2));
      const thinCrest = smoothstep(float(0.35), float(2.4), vWaveHeight);
      const sssMask = thinCrest.mul(backScatter.mul(0.85).add(pow(float(1.0).sub(NdotV), float(2.0)).mul(0.42)));
      waterBody = mix(waterBody, sssColor, clamp(sssMask.mul(float(0.55).add(uLightningBoost.mul(0.65))), float(0.0), float(0.75)));

      // Ambient sky bounce into water volume so troughs read dark stormy teal-grey, never pure black
      const skyIrr = mix(uFogColor, color(0x283440), float(0.35)).mul(float(0.14).add(uLightningBoost.mul(0.24)));
      waterBody = waterBody.add(skyIrr.mul(0.32));

      // Shallow shoreline distance & contact foam (islands + harbor wooden pier + ship hulls)
      let minShoreDist = float(999.0);
      for (let i = 0; i < MAX_ISLANDS; i++) {
        const isl = uIslands[i];
        const dIsl = length(positionWorld.xz.sub(isl.xy)).sub(isl.z);
        minShoreDist = min(minShoreDist, isl.w.greaterThan(0.5).select(dIsl, float(999.0)));
      }

      // Dock piling contact distance
      const dDockXZ = abs(positionWorld.xz.sub(uDockRect.xy)).sub(uDockRect.zw);
      const dockSDF = length(max(dDockXZ, vec2(0.0))).add(min(max(dDockXZ.x, dDockXZ.y), float(0.0)));
      minShoreDist = min(minShoreDist, dockSDF);

      // Subtle coastal see-through hint strictly in shallows near island beaches (< 14 m)
      const shallowFactor = float(1.0).sub(smoothstep(float(-2.0), float(14.0), minShoreDist));
      waterBody = mix(waterBody, shallowTint, shallowFactor.mul(0.58));

      // ── Direct GGX Specular Highlights (NO clamping, NO double-counting!) ──
      // 1. Moon / storm-cloud break (crisp silver sparkling glints matching Target Frames 4 & 5!)
      const moonSpec = ggxSpecular(N, V, uSunDir, clamp(specRough.mul(0.92), float(0.08), float(0.32)));
      const moonColor = color(0xd2e2f2).mul(2.85);
      let directLight = moonColor.mul(moonSpec).mul(max(dot(N, uSunDir), float(0.0)).add(0.10));

      // 2. Lightning bolt blazing across rough ocean & wake (Target Frame 3!)
      const boltSpec = ggxSpecular(N, V, uLightningDir, clamp(specRough.mul(0.90), float(0.07), float(0.35)));
      directLight = directLight.add(
        color(0xd8eeff).mul(boltSpec).mul(uLightningBoost.mul(16.0))
      );

      // 3. Player ship swinging lanterns (3 dynamic point lights)
      for (let i = 0; i < 3; i++) {
        const toL = uLanternPos[i].sub(positionWorld);
        const dL = length(toL);
        const lDir = toL.div(max(dL, float(0.01)));
        const att = float(1.0).div(float(1.0).add(dL.mul(dL).mul(0.010)));
        const sp = ggxSpecular(N, V, lDir, specRough);
        directLight = directLight.add(uLanternCol[i].mul(sp).mul(att).mul(uLanternGlow.mul(7.2)));
      }

      // 4. EVERY Harbor Dock lamp (arch beacon + all 4 deck lanterns -> crisp long broken golden path!)
      for (let i = 0; i < MAX_HARBOR_LAMPS; i++) {
        const toH = uHarborLamps[i].sub(positionWorld);
        const dH = length(toH);
        const hDir = toH.div(max(dH, float(0.01)));
        const active = float(i).lessThan(uHarborCount).select(float(1.0), float(0.0));
        const att = float(1.0).div(float(1.0).add(dH.mul(dH).mul(0.0032)));
        const sp = ggxSpecular(N, V, hDir, clamp(specRough.mul(0.96), float(0.085), float(0.34)));
        const lampIntensity = i === 0 ? float(18.0) : float(8.5);
        directLight = directLight.add(color(0xffaa44).mul(sp).mul(att).mul(lampIntensity).mul(active));
      }

      // Combine Fresnel sky reflection + transmitted dark water body + direct GGX lights (ONE physical path)
      let waterCol = mix(waterBody, skyReflection, F).add(directLight);

      // ── Phase 4: Persistent Jacobian Foam + Lacy Wind Streaks + Contact Foam ──
      const foamUV = restXZ.div(L0);
      let accumFoam;
      if (optFlag) {
        // Visually identical fast path: fetch ONLY active ping-pong foam texture (uFoamPing is strictly 0 or 1)
        const fRead = Var(vec4(0.0));
        If(uFoamPing.greaterThan(float(0.5)), () => {
          fRead.assign(textureLevel(fTexB, foamUV, float(0.0)));
        }).Else(() => {
          fRead.assign(textureLevel(fTexA, foamUV, float(0.0)));
        });
        accumFoam = fRead.r;
      } else {
        const foamSample = mix(texture(fTexA, foamUV), texture(fTexB, foamUV), uFoamPing);
        accumFoam = foamSample.r;
      }
      const liveFold = clamp(max(float(0.0), float(0.76).sub(min(vFold0, vFold1))), float(0.0), float(1.0));

      // Wind-stretched lacy breakup noise eliminating any flat white patches
      const windUV = vec2(
        restXZ.x.mul(0.90).add(restXZ.y.mul(0.43)),
        restXZ.x.mul(-0.43).add(restXZ.y.mul(0.90))
      );
      const streakA = mx_noise_float(windUV.mul(vec2(0.11, 0.42)).add(vec2(uTime.mul(-0.14), uTime.mul(0.04)))).mul(0.5).add(0.5);
      const streakB = mx_noise_float(windUV.mul(vec2(0.38, 1.15)).add(vec2(uTime.mul(-0.26), uTime.mul(0.12)))).mul(0.5).add(0.5);
      const laceBreak = smoothstep(float(0.28), float(0.78), streakA.mul(0.55).add(streakB.mul(0.45)));
      const fineBubbles = smoothstep(float(0.32), float(0.84), mx_noise_float(restXZ.mul(1.9)).mul(0.5).add(0.5));

      const crestFoam = max(accumFoam.mul(1.18), liveFold.mul(1.32))
        .mul(laceBreak.mul(0.82).add(fineBubbles.mul(0.45)));

      // Contact foam around rocks, islands & harbor wooden pier
      const shoreFoam = float(1.0).sub(smoothstep(float(-0.5), float(7.5), minShoreDist))
        .mul(smoothstep(float(0.22), float(0.72), streakB.mul(0.6).add(fineBubbles.mul(0.4))))
        .mul(0.85);

      // Contact foam hugging player & active enemy warship hulls
      let hullFoam = float(0.0);
      for (let i = 0; i < MAX_HULLS; i++) {
        const hp = uHullPos[i];
        const hd = uHullDir[i];
        const rel = positionWorld.xz.sub(hp.xy);
        const lx = dot(rel, hd.zw);
        const lz = dot(rel, hd.xy);
        const ellip = length(vec2(lx.div(max(hp.z, float(1.0))), lz.div(max(hp.w, float(1.0)))));
        const band = smoothstep(float(0.72), float(0.95), ellip)
          .mul(float(1.0).sub(smoothstep(float(1.02), float(1.58), ellip)));
        hullFoam = max(hullFoam, band);
      }
      hullFoam = hullFoam.mul(smoothstep(float(0.24), float(0.74), streakA.mul(0.45).add(fineBubbles.mul(0.55)))).mul(0.88);

      const foamDistFade = float(1.0).sub(smoothstep(float(280.0), float(760.0), camDist));
      const totalFoam = clamp(
        max(crestFoam, max(shoreFoam, hullFoam)).mul(uFoamGain).mul(foamDistFade),
        float(0.0),
        float(0.92)
      );

      // Physically lit aerated foam (dark moody grey in night shadow, blazing white in lightning/lamps!)
      const foamAmbient = mix(uFogColor, color(0x6e8090), float(0.55)).mul(0.58);
      const foamBolt = color(0xdceeff).mul(uLightningBoost.mul(2.15));
      const foamSun = color(0x9fb4c8).mul(max(dot(N, uSunDir), float(0.0)).mul(0.45));
      const foamColor = foamAmbient.add(foamBolt).add(foamSun);

      waterCol = mix(waterCol, foamColor, totalFoam);

      // Seamless exponential storm-grey horizon haze blending ocean directly into sky!
      const fogD = camDist.mul(uFogDensity);
      const hazeFactor = float(1.0).sub(exp(fogD.mul(fogD).negate()));
      const finalCol = mix(waterCol, uFogColor, clamp(hazeFactor, float(0.0), float(1.0)));
      appendHullDiscardCheck();
      return vec4(finalCol, float(1.0));
    })();

    const mat = new THREE.MeshBasicNodeMaterial({
      toneMapped: true,
    });
    mat.positionNode = positionLocal.add(totalDisp);
    mat.fragmentNode = fragNode;
    return mat;
  }

  let material = buildOceanMaterial(fft, isOptimized);
  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'FFTNightStormOcean';
  mesh.receiveShadow = false;
  mesh.castShadow = false;
  mesh.frustumCulled = false;

  const snapStep = 0.5;
  const currentParams = {
    windSpeed: 20.0,
    waveHeight: 1.0,
    choppiness: 0.85,
    roughness: 0.115,
    foam: 1.0,
    exposure: 1.08,
    haze: 1.0,
    fftSize: resolution,
  };

  let _warmupPending = true;

  const oceanAPI = {
    mesh,
    get material() {
      return material;
    },
    get fft() {
      return fft;
    },
    getParams: () => ({ ...currentParams }),
    setParams(next = {}) {
      if (next.windSpeed !== undefined) currentParams.windSpeed = next.windSpeed;
      if (next.waveHeight !== undefined) currentParams.waveHeight = next.waveHeight;
      if (next.choppiness !== undefined) currentParams.choppiness = next.choppiness;
      if (next.roughness !== undefined) {
        currentParams.roughness = next.roughness;
        uBaseRoughness.value = next.roughness;
      }
      if (next.foam !== undefined) {
        currentParams.foam = next.foam;
        uFoamGain.value = next.foam;
        fft.params._globalFoamGain = next.foam;
      }
      if (next.haze !== undefined) {
        currentParams.haze = next.haze;
        uHazeMult.value = next.haze;
        if (env?.setHaze) env.setHaze(next.haze);
      }
      fft.setParams({
        windSpeed: currentParams.windSpeed,
        waveHeight: currentParams.waveHeight,
        choppiness: currentParams.choppiness,
      });
    },
    setObstacles(obs) {
      if (!obs) return;
      const list = obs.islands || [];
      for (let i = 0; i < MAX_ISLANDS; i++) {
        if (i < list.length) {
          uIslands[i].value.set(list[i].x, list[i].z, list[i].radius, 1);
        } else {
          uIslands[i].value.set(0, 0, -100, 0);
        }
      }
      if (obs.dockRect) {
        uDockRect.value.set(obs.dockRect.x, obs.dockRect.z, obs.dockRect.halfW, obs.dockRect.halfL);
      }
    },
    setHarborLamps(lamps) {
      if (!lamps) return;
      const count = Math.min(MAX_HARBOR_LAMPS, lamps.length);
      uHarborCount.value = count;
      for (let i = 0; i < MAX_HARBOR_LAMPS; i++) {
        if (i < count) uHarborLamps[i].value.copy(lamps[i]);
        else uHarborLamps[i].value.set(0, -1000, 0);
      }
    },
    async setFFTResolution(newSize, renderer) {
      const target = newSize === 128 ? 128 : 256;
      if (target === fft.resolution) return;
      currentParams.fftSize = target;
      const oldFFT = fft;
      const oldMat = material;
      const nextFFT = createOceanFFT({
        resolution: target,
        windSpeed: currentParams.windSpeed,
        waveHeight: currentParams.waveHeight,
        choppiness: currentParams.choppiness,
      });
      nextFFT.params._globalFoamGain = currentParams.foam;
      nextFFT.params._globalLightning = uLightningBoost.value;
      if (renderer) await nextFFT.warmup(renderer, uTime.value);
      fft = nextFFT;
      _activeOceanFFT = nextFFT;
      material = buildOceanMaterial(nextFFT, isOptimized);
      mesh.material = material;
      oldMat.dispose();
      oldFFT.dispose();
    },
    setOptimized(flag) {
      const next = !!flag;
      if (next === isOptimized) return;
      isOptimized = next;
      const oldMat = material;
      material = buildOceanMaterial(fft, isOptimized);
      mesh.material = material;
      oldMat.dispose();
    },
    async warmup(renderer, elapsedTime = 0) {
      await fft.warmup(renderer, elapsedTime);
      _warmupPending = false;
    },
    update(
      elapsedTime,
      lightningStrength,
      lightningPos,
      fogColor,
      shipMotion,
      lanternPositions,
      lanternFlicker,
      lanternColors = null,
      extra = null
    ) {
      const renderer = extra?.renderer ?? null;
      const delta = extra?.delta ?? 0.016;
      const camPos = extra?.cameraPosition ?? shipMotion?.position ?? null;

      uTime.value = elapsedTime;
      uLightningBoost.value = lightningStrength;
      fft.params._globalLightning = lightningStrength;
      if (lightningPos) uLightningDir.value.copy(lightningPos).normalize();
      if (fogColor) uFogColor.value.copy(fogColor);
      if (env?.fog) uFogDensity.value = env.fog.density;

      // Advance GPU Stockham FFT cascades + foam accumulation + async readback
      if (renderer) {
        if (_warmupPending) {
          _warmupPending = false;
        }
        fft.dispatchAll(renderer, elapsedTime, delta);
      }

      if (camPos) {
        const snapX = Math.floor(camPos.x / snapStep) * snapStep;
        const snapZ = Math.floor(camPos.z / snapStep) * snapStep;
        mesh.position.set(snapX, 0, snapZ);
        uMeshSnapXZ.value.set(snapX, snapZ);
      }

      // Hull contact foam slots: slot 0 = player ship, slots 1..6 = enemy warships
      if (shipMotion) {
        uHullPos[0].value.set(
          shipMotion.position.x,
          shipMotion.position.z,
          shipMotion.wakeHalfBeam ?? 4.2,
          shipMotion.wakeHalfLen ?? 12.0
        );
        uHullDir[0].value.set(
          shipMotion.forward.x,
          shipMotion.forward.z,
          shipMotion.right.x,
          shipMotion.right.z
        );
      }
      const enemyHulls = extra?.enemyHulls || [];
      for (let i = 1; i < MAX_HULLS; i++) {
        const eh = enemyHulls[i - 1];
        if (eh) {
          uHullPos[i].value.set(eh.x, eh.z, eh.halfBeam, eh.halfLen);
          uHullDir[i].value.set(eh.fwdX, eh.fwdZ, eh.rightX, eh.rightZ);
        } else {
          uHullPos[i].value.set(99999, 99999, 1, 1);
        }
      }

      if (lanternPositions && lanternPositions.length >= 3) {
        uLanternPos[0].value.copy(lanternPositions[0]);
        uLanternPos[1].value.copy(lanternPositions[1]);
        uLanternPos[2].value.copy(lanternPositions[2]);
        uLanternGlow.value = lanternFlicker ?? 1.0;
      }
      if (lanternColors && lanternColors.length > 0) {
        for (let i = 0; i < 3; i++) {
          uLanternCol[i].value.setHex(lanternColors[i % lanternColors.length]);
        }
      }
    },
    sampleHeight: sampleOceanHeight,
  };

  return oceanAPI;
}
