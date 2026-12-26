import * as THREE from 'three/webgpu';
import {
  abs,
  cameraPosition,
  clamp,
  color,
  cos,
  cross,
  dot,
  float,
  Fn,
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
  transformNormalToView,
  uniform,
  varying,
  vec2,
  vec3,
} from 'three/tsl';

const OCEAN_SIZE = 1800;
const OCEAN_SEGMENTS = 220;
const GRID_CELL = OCEAN_SIZE / OCEAN_SEGMENTS;

/**
 * 7 non-harmonic domain-warped Gerstner wave directions driving both the
 * WebGPU/TSL vertex displacement and CPU-side ship/prop buoyancy sampling.
 * Irrational ratios eliminate repeating checkerboard swells across open seas.
 */
export const WAVE_COMPONENTS = [
  { dirX: 0.8712, dirZ: 0.4909, amp: 0.68, k: 0.113, speed: 1.31, steepness: 0.82 },
  { dirX: -0.4631, dirZ: 0.8863, amp: 0.44, k: 0.187, speed: 1.69, steepness: 0.54 },
  { dirX: 0.9618, dirZ: -0.2738, amp: 0.27, k: 0.319, speed: 2.13, steepness: 0.34 },
  { dirX: 0.2895, dirZ: -0.9572, amp: 0.19, k: 0.503, speed: 2.67, steepness: 0.23 },
  { dirX: -0.8124, dirZ: -0.5831, amp: 0.13, k: 0.811, speed: 3.19, steepness: 0.15 },
  { dirX: 0.1476, dirZ: 0.9890, amp: 0.08, k: 1.297, speed: 3.89, steepness: 0.09 },
  { dirX: -0.6293, dirZ: 0.7772, amp: 0.05, k: 1.973, speed: 4.61, steepness: 0.05 },
];

export const MAX_WAVE_AMP = WAVE_COMPONENTS.reduce((sum, w) => sum + w.amp, 0);

const invSmoothstep = (low, high, x) => float(1.0).sub(smoothstep(low, high, x));

/**
 * Shared non-harmonic domain warp used identically on CPU and GPU so waves
 * bend organically instead of forming sterile parallel stripes.
 */
function warpXZCPU(x, z, t) {
  const wx = x + Math.sin(z * 0.023 + t * 0.21) * 4.2 + Math.cos(x * 0.017 - t * 0.14) * 2.8;
  const wz = z + Math.cos(x * 0.021 - t * 0.19) * 4.2 + Math.sin(z * 0.019 + t * 0.16) * 2.8;
  return [wx, wz];
}

/**
 * World-space ocean vertical wave height sampled at (x, z, t) using the exact
 * 7 domain-warped Gerstner wave components with fixed-point crest refinement.
 */
export function sampleOceanHeight(x, z, t) {
  const [wx, wz] = warpXZCPU(x, z, t);
  let sx = wx;
  let sz = wz;
  for (let i = 0; i < WAVE_COMPONENTS.length; i++) {
    const w = WAVE_COMPONENTS[i];
    const phase = w.k * (w.dirX * wx + w.dirZ * wz) - w.speed * t;
    const horiz = w.steepness * Math.cos(phase);
    sx -= w.dirX * horiz;
    sz -= w.dirZ * horiz;
  }

  let y = 0;
  for (let i = 0; i < WAVE_COMPONENTS.length; i++) {
    const w = WAVE_COMPONENTS[i];
    const phase = w.k * (w.dirX * sx + w.dirZ * sz) - w.speed * t;
    y += w.amp * Math.sin(phase);
  }
  return y;
}

export const getWaveHeightAt = sampleOceanHeight;

/**
 * Storm ocean (220x220 WebGPU/TSL):
 *  - 7 non-harmonic domain-warped Gerstner waves over deep navy-slate (#030911)
 *  - Translucent sea-green crest SSS (#0a363d) + fine cellular peak/wake foam
 *  - Clamped, capillary-broken lantern reflections (<= 1.35) matching the active
 *    ship's distinct lantern palette (zero overblown blinding white blobs!)
 *  - Seamless horizon melt into FogExp2(0x080d14, 0.0044)
 */
export function createOcean(sunDirection) {
  const uTime = uniform(0);
  const uLightningBoost = uniform(0);
  const uLightningDir = uniform(new THREE.Vector3(-0.35, 0.35, -0.85).normalize());
  const uSunDir = uniform(sunDirection.clone().normalize());
  const uFogColor = uniform(new THREE.Color(0x080d14));
  const uMeshSnapXZ = uniform(new THREE.Vector2(0, 0));

  // Live WASD ship uniforms
  const uShipPosXZ = uniform(new THREE.Vector2(0, 0));
  const uShipForwardXZ = uniform(new THREE.Vector2(0, 1));
  const uShipRightXZ = uniform(new THREE.Vector2(1, 0));
  const uShipSpeed = uniform(0);
  const uHullHalfBeam = uniform(4.1);
  const uHullHalfLen = uniform(9.2);

  // Live swinging ship lantern positions & distinct per-ship colors
  const uLantern0 = uniform(new THREE.Vector3(0, 6, 12));
  const uLantern1 = uniform(new THREE.Vector3(2.6, 8.5, 0.2));
  const uLantern2 = uniform(new THREE.Vector3(0, 13, -16));
  const uLanternCol0 = uniform(new THREE.Color(0xff841f));
  const uLanternCol1 = uniform(new THREE.Color(0xff841f));
  const uLanternCol2 = uniform(new THREE.Color(0xff841f));
  const uLanternGlow = uniform(1.0);

  const geometry = new THREE.PlaneGeometry(OCEAN_SIZE, OCEAN_SIZE, OCEAN_SEGMENTS, OCEAN_SEGMENTS);
  geometry.rotateX(-Math.PI / 2);

  const worldRestXZ = positionLocal.xz.add(uMeshSnapXZ);

  const evaluateGerstner = (xz, t) => {
    // Domain warp breaking up linear periodic swell ridges
    const wx = xz.x
      .add(sin(xz.y.mul(0.023).add(t.mul(0.21))).mul(4.2))
      .add(cos(xz.x.mul(0.017).sub(t.mul(0.14))).mul(2.8));
    const wz = xz.y
      .add(cos(xz.x.mul(0.021).sub(t.mul(0.19))).mul(4.2))
      .add(sin(xz.y.mul(0.019).add(t.mul(0.16))).mul(2.8));
    const warpedXZ = vec2(wx, wz);

    let dx = float(0);
    let dy = float(0);
    let dz = float(0);

    let dXdX = float(1);
    let dYdX = float(0);
    let dZdX = float(0);

    let dXdZ = float(0);
    let dYdZ = float(0);
    let dZdZ = float(1);

    const localDist = length(positionLocal.xz);
    const fade = invSmoothstep(float(220.0), float(780.0), localDist);

    for (const w of WAVE_COMPONENTS) {
      const dirX = float(w.dirX);
      const dirZ = float(w.dirZ);
      const amp = float(w.amp).mul(fade);
      const k = float(w.k);
      const steep = float(w.steepness).mul(fade);
      const phase = k.mul(dirX.mul(warpedXZ.x).add(dirZ.mul(warpedXZ.y))).sub(float(w.speed).mul(t));

      const s = sin(phase);
      const c = cos(phase);

      dx = dx.add(steep.mul(dirX).mul(c));
      dy = dy.add(amp.mul(s));
      dz = dz.add(steep.mul(dirZ).mul(c));

      const khS = k.mul(steep).mul(s);
      const kaC = k.mul(amp).mul(c);

      dXdX = dXdX.sub(khS.mul(dirX).mul(dirX));
      dXdZ = dXdZ.sub(khS.mul(dirX).mul(dirZ));
      dZdX = dZdX.sub(khS.mul(dirZ).mul(dirX));
      dZdZ = dZdZ.sub(khS.mul(dirZ).mul(dirZ));

      dYdX = dYdX.add(kaC.mul(dirX));
      dYdZ = dYdZ.add(kaC.mul(dirZ));
    }

    const tangentX = vec3(dXdX, dYdX, dZdX);
    const tangentZ = vec3(dXdZ, dYdZ, dZdZ);
    const normal = normalize(cross(tangentZ, tangentX));

    return {
      offset: vec3(dx, dy, dz),
      normal,
      height: dy,
      fade,
    };
  };

  const waveData = evaluateGerstner(worldRestXZ, uTime);
  const vWaveNormal = varying(waveData.normal, 'vWaveNormal');
  const vWaveHeight = varying(waveData.height, 'vWaveHeight');
  const vWaveFade = varying(waveData.fade, 'vWaveFade');
  const vWorldRestXZ = varying(worldRestXZ, 'vWorldRestXZ');

  // 3 scrolling procedural normal octaves including crisp capillary ripples to scatter lantern glints
  const rippleHeight = Fn(([p, t]) => {
    const chopUV = p.mul(0.30).add(vec2(t.mul(0.38), t.mul(0.22)));
    const crossUV = p.mul(0.84).add(vec2(t.mul(-0.35), t.mul(0.51)));
    const capillaryUV = p.mul(2.65).add(vec2(t.mul(0.71), t.mul(-0.58)));

    return mx_noise_float(chopUV)
      .mul(0.45)
      .add(mx_noise_float(crossUV).mul(0.30))
      .add(mx_noise_float(capillaryUV).mul(0.25));
  });

  const perturbedWorldNormal = Fn(() => {
    const baseN = normalize(vWaveNormal);
    const camDist = length(positionWorld.sub(cameraPosition));
    const detailFade = invSmoothstep(float(40.0), float(410.0), camDist).mul(
      float(0.20).add(vWaveFade.mul(0.80))
    );

    const eps = float(0.14);
    const hC = rippleHeight(vWorldRestXZ, uTime);
    const hX = rippleHeight(vWorldRestXZ.add(vec2(eps, 0.0)), uTime);
    const hZ = rippleHeight(vWorldRestXZ.add(vec2(0.0, eps)), uTime);

    const gradX = hX.sub(hC).div(eps);
    const gradZ = hZ.sub(hC).div(eps);
    const strength = float(0.32).mul(detailFade);

    return normalize(baseN.add(vec3(gradX.negate().mul(strength), 0.0, gradZ.negate().mul(strength))));
  })();

  // Fine cellular seafoam along breaking peaks, hull contact & bow/stern wakes
  const foamMask = Fn(() => {
    const crestNorm = clamp(vWaveHeight.div(float(MAX_WAVE_AMP * 0.78)).mul(0.5).add(0.5), 0.0, 1.0);
    const slope = float(1.0).sub(clamp(perturbedWorldNormal.y, 0.0, 1.0));

    const f1 = mx_noise_float(vWorldRestXZ.mul(0.31).add(vec2(uTime.mul(0.22), uTime.mul(0.14))));
    const f2 = mx_noise_float(vWorldRestXZ.mul(0.95).add(vec2(uTime.mul(-0.34), uTime.mul(0.27))));
    const f3 = mx_noise_float(vWorldRestXZ.mul(2.55).add(vec2(uTime.mul(0.50), uTime.mul(-0.42))));
    const laceRaw = f1.mul(0.45).add(f2.mul(0.32)).add(f3.mul(0.23)).mul(0.5).add(0.5);
    const webMask = clamp(float(1.0).sub(abs(f2).mul(0.78)).mul(laceRaw.mul(1.28)), 0.0, 1.0);
    const bubbles = smoothstep(float(0.28), float(0.78), webMask);

    const crestFoam = smoothstep(float(0.66), float(0.93), crestNorm.add(laceRaw.sub(0.5).mul(0.28)))
      .mul(bubbles);
    const slopeFoam = smoothstep(float(0.09), float(0.26), slope.add(laceRaw.sub(0.54).mul(0.08)))
      .mul(0.46);

    // Live ship-local hull waterline contact foam & WASD bow/stern wake
    const relXZ = vWorldRestXZ.sub(uShipPosXZ);
    const lx = dot(relXZ, uShipRightXZ);
    const lz = dot(relXZ, uShipForwardXZ);

    const zMid = lz.add(uHullHalfLen.mul(float(0.08)));
    const taper = float(1.0).sub(smoothstep(uHullHalfLen.mul(0.28), uHullHalfLen.mul(0.98), lz).mul(0.64));
    const hullEllip = length(vec2(lx.div(max(uHullHalfBeam.mul(taper), float(1.1))), zMid.div(uHullHalfLen)));
    const contactBand = invSmoothstep(float(0.96), float(1.36), hullEllip)
      .mul(smoothstep(float(0.58), float(0.88), hullEllip));
    const contactFoam = contactBand.mul(float(0.62).add(bubbles.mul(0.68))).mul(1.05);

    const absSpeed = abs(uShipSpeed);
    const wakeGain = clamp(absSpeed.div(float(6.5)), float(0.18), float(1.0));
    const distBehindBow = uHullHalfLen.mul(0.78).sub(lz);
    const bowActive = smoothstep(float(-0.4), float(1.5), distBehindBow)
      .mul(invSmoothstep(float(14.0), float(52.0), distBehindBow));
    const vSpread = uHullHalfBeam.mul(0.48).add(max(distBehindBow, float(0.0)).mul(0.36));
    const armDist = abs(abs(lx).sub(vSpread));
    const bowArms = invSmoothstep(float(0.7), float(2.6), armDist)
      .mul(bowActive)
      .mul(bubbles)
      .mul(wakeGain)
      .mul(0.92);

    const aftDist = uHullHalfLen.negate().sub(lz);
    const aftActive = smoothstep(float(-1.5), float(1.5), aftDist)
      .mul(invSmoothstep(float(10.0), float(48.0), aftDist));
    const aftWidth = uHullHalfBeam.mul(0.83).add(max(aftDist, float(0.0)).mul(0.16));
    const sternCore = invSmoothstep(float(0.3), aftWidth, abs(lx))
      .mul(aftActive)
      .mul(float(0.45).add(bubbles.mul(0.65)))
      .mul(clamp(absSpeed.div(float(4.5)), float(0.15), float(1.0)))
      .mul(0.85);

    const distFade = invSmoothstep(float(110.0), float(480.0), length(positionWorld.sub(cameraPosition)));
    return clamp(max(max(crestFoam, slopeFoam), max(contactFoam, max(bowArms, sternCore))).mul(distFade), 0.0, 1.0);
  })();

  const horizonDist = length(positionWorld.xz.sub(cameraPosition.xz));
  const horizonFade = smoothstep(float(230.0), float(650.0), horizonDist);

  // Deep navy-slate optics (#030911) + subtle translucent sea-green wave crests (#0a363d)
  const viewDir = normalize(cameraPosition.sub(positionWorld));
  const ndotv = clamp(dot(perturbedWorldNormal, viewDir), 0.0, 1.0);
  const schlickFresnel = float(0.035).add(
    float(0.965).mul(pow(max(float(0.0001), float(1.0).sub(ndotv)), float(5.0)))
  );

  const deepNavySlate = color(0x030911);
  const midStormWater = color(0x05141e);
  const seaGreenCrest = color(0x0a363d);
  const foamColor = color(0xd2e2ec);

  const heightNorm = clamp(vWaveHeight.div(float(MAX_WAVE_AMP)).mul(0.5).add(0.5), 0.0, 1.0);
  const backLightDir = normalize(mix(uSunDir, uLightningDir, clamp(uLightningBoost, 0.0, 1.0)));
  const sssView = pow(clamp(dot(viewDir.negate(), backLightDir), 0.0001, 1.0), float(2.5));
  const thinCrest = smoothstep(float(0.46), float(0.96), heightNorm);
  const sssMask = thinCrest
    .mul(sssView.mul(0.75).add(float(1.0).sub(abs(viewDir.y)).mul(0.40)))
    .mul(float(0.46).add(uLightningBoost.mul(0.95)));

  const waterBase = mix(deepNavySlate, midStormWater, heightNorm.mul(0.62).add(schlickFresnel.mul(0.38)));
  const waterWithSSS = mix(waterBase, seaGreenCrest, clamp(sssMask, 0.0, 0.72));
  const waterWithFoam = mix(waterWithSSS, foamColor, foamMask);
  const albedoNode = mix(waterWithFoam, uFogColor, horizonFade);

  // Capillary-broken vertical glint lantern reflections CLAMPED to <= 1.35 (zero blinding blobs!)
  const reflDir = reflect(viewDir.negate(), perturbedWorldNormal);
  const skyCloudRefl = mix(color(0x070d14), color(0x1b2838), smoothstep(float(0.0), float(0.52), reflDir.y));
  const breakSpec = min(pow(max(dot(reflDir, uSunDir), float(0.0001)), float(38.0)).mul(0.28), float(0.45));
  const boltSpec = min(
    pow(max(dot(reflDir, uLightningDir), float(0.0001)), float(24.0)).mul(uLightningBoost).mul(1.2),
    float(1.35)
  );

  // High-frequency sparkle shimmer mask driven by capillary wave ripples
  const shimmerBreak = smoothstep(
    float(0.22),
    float(0.84),
    mx_noise_float(vWorldRestXZ.mul(2.1).add(vec2(uTime.mul(0.9), uTime.mul(-0.7)))).mul(0.5).add(0.5)
  );

  const lanternSpec = (lPos, lCol) => {
    const toL = lPos.sub(positionWorld);
    const d = length(toL);
    const lDir = toL.div(max(d, float(0.001)));
    const att = float(1.0).div(float(1.0).add(d.mul(d).mul(0.011)));
    // Tight vertical-glint exponent broken by capillary normal ripples
    const sharp = pow(max(dot(reflDir, lDir), float(0.0001)), float(72.0));
    const soft = pow(max(dot(reflDir, lDir), float(0.0001)), float(14.0)).mul(0.10);
    const raw = sharp.add(soft).mul(att).mul(1.85).mul(float(0.48).add(shimmerBreak.mul(0.68)));
    return lCol.mul(min(raw, float(0.95)));
  };

  const totalLanternGlintRaw = lanternSpec(uLantern0, uLanternCol0)
    .add(lanternSpec(uLantern1, uLanternCol1))
    .add(lanternSpec(uLantern2, uLanternCol2))
    .mul(uLanternGlow);
  // Strict per-channel clamp <= 1.35 preventing overblown glare washouts on bloom
  const clampedLanternGlint = min(totalLanternGlintRaw, vec3(1.35, 1.35, 1.35));

  const stormSheen = skyCloudRefl
    .add(color(0x5c738f).mul(breakSpec))
    .mul(float(0.32))
    .add(color(0x9bc8f7).mul(boltSpec.add(uLightningBoost.mul(0.24))))
    .mul(schlickFresnel);

  const emissiveNode = min(stormSheen.add(clampedLanternGlint), vec3(1.35, 1.35, 1.35))
    .mul(float(1.0).sub(foamMask.mul(0.75)))
    .mul(float(1.0).sub(horizonFade));

  const wetRoughness = mix(float(0.085), float(0.88), foamMask);
  const roughnessNode = mix(wetRoughness, float(1.0), horizonFade);
  const metalnessNode = mix(mix(float(0.20), float(0.0), foamMask), float(0.0), horizonFade);

  const material = new THREE.MeshStandardNodeMaterial({
    roughness: 0.085,
    metalness: 0.20,
    envMapIntensity: 0.58,
  });

  material.positionNode = positionLocal.add(waveData.offset);
  material.normalNode = transformNormalToView(perturbedWorldNormal);
  material.colorNode = albedoNode;
  material.roughnessNode = roughnessNode;
  material.metalnessNode = metalnessNode;
  material.emissiveNode = emissiveNode;

  const mesh = new THREE.Mesh(geometry, material);
  mesh.name = 'SculptedStormOcean';
  mesh.receiveShadow = true;
  mesh.castShadow = false;
  mesh.frustumCulled = false;

  return {
    mesh,
    material,
    update(
      elapsedTime,
      lightningStrength,
      lightningPos,
      fogColor,
      shipMotion,
      lanternPositions,
      lanternFlicker,
      lanternColors = null
    ) {
      uTime.value = elapsedTime;
      uLightningBoost.value = lightningStrength;
      if (lightningPos) {
        uLightningDir.value.copy(lightningPos).normalize();
      }
      if (fogColor) {
        uFogColor.value.copy(fogColor);
      }
      if (shipMotion) {
        const snapX = Math.floor(shipMotion.position.x / GRID_CELL) * GRID_CELL;
        const snapZ = Math.floor(shipMotion.position.z / GRID_CELL) * GRID_CELL;
        mesh.position.set(snapX, 0, snapZ);
        uMeshSnapXZ.value.set(snapX, snapZ);

        uShipPosXZ.value.set(shipMotion.position.x, shipMotion.position.z);
        uShipForwardXZ.value.set(shipMotion.forward.x, shipMotion.forward.z);
        uShipRightXZ.value.set(shipMotion.right.x, shipMotion.right.z);
        uShipSpeed.value = shipMotion.speed;
        if (shipMotion.wakeHalfBeam !== undefined) uHullHalfBeam.value = shipMotion.wakeHalfBeam;
        if (shipMotion.wakeHalfLen !== undefined) uHullHalfLen.value = shipMotion.wakeHalfLen;
      }
      if (lanternPositions && lanternPositions.length >= 3) {
        uLantern0.value.copy(lanternPositions[0]);
        uLantern1.value.copy(lanternPositions[1]);
        uLantern2.value.copy(lanternPositions[2]);
        uLanternGlow.value = lanternFlicker ?? 1.0;
      }
      if (lanternColors && lanternColors.length > 0) {
        uLanternCol0.value.setHex(lanternColors[0 % lanternColors.length]);
        uLanternCol1.value.setHex(lanternColors[1 % lanternColors.length]);
        uLanternCol2.value.setHex(lanternColors[2 % lanternColors.length]);
      }
    },
    sampleHeight: sampleOceanHeight,
  };
}
