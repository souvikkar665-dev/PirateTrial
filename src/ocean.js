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
 * Cinema-grade multi-scale storm wave hierarchy (CPU + GPU synced):
 *  - 2 Massive Primary Storm Swells (wavelength 89–108 units, height 2.6–3.0 units)
 *  - 3 Medium Cross-Seas (wavelength 29–42 units, height 0.8–1.1 units)
 * Zero cobweb lines — fine wind-chop ripples live cleanly in normalNode!
 */
export const WAVE_COMPONENTS = [
  // 2 Massive Primary Storm Swells (k = 2π/λ)
  { dirX: 0.8829, dirZ: 0.4695, amp: 1.42, k: 0.0582, speed: 1.18, steepness: 1.32 }, // λ = 108m, H ≈ 2.84m
  { dirX: -0.3907, dirZ: 0.9205, amp: 1.30, k: 0.0706, speed: 1.34, steepness: 1.14 }, // λ = 89m,  H ≈ 2.60m
  // 3 Medium Cross-Seas angled organically across primary swells
  { dirX: 0.9511, dirZ: -0.3090, amp: 0.54, k: 0.1496, speed: 1.88, steepness: 0.52 }, // λ = 42m,  H ≈ 1.08m
  { dirX: 0.2588, dirZ: -0.9659, amp: 0.48, k: 0.1795, speed: 2.14, steepness: 0.44 }, // λ = 35m,  H ≈ 0.96m
  { dirX: -0.7880, dirZ: -0.6157, amp: 0.42, k: 0.2167, speed: 2.46, steepness: 0.36 }, // λ = 29m,  H ≈ 0.84m
];

export const MAX_WAVE_AMP = WAVE_COMPONENTS.reduce((sum, w) => sum + w.amp, 0);

const invSmoothstep = (low, high, x) => float(1.0).sub(smoothstep(low, high, x));

function warpXZCPU(x, z, t) {
  const wx = x + Math.sin(z * 0.014 + t * 0.16) * 5.2 + Math.cos(x * 0.011 - t * 0.11) * 3.4;
  const wz = z + Math.cos(x * 0.013 - t * 0.15) * 5.2 + Math.sin(z * 0.012 + t * 0.12) * 3.4;
  return [wx, wz];
}

/**
 * World-space ocean vertical wave height sampled identically to the GPU vertex
 * displacement so ships, splashes, and floating props ride the rolling swells.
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
 * Cinematic Storm Ocean (220x220 WebGPU/TSL):
 *  - ZERO spider-cobweb cellular lines!
 *  - 2 massive primary storm swells + 3 medium cross-seas + 3 capillary ripple octaves
 *  - Deep abyssal navy-teal (#020811) + emerald-teal backlit crest SSS (#093840)
 *  - Soft FBM aerated seafoam confined strictly to steep breaking tips
 *    (crestFactor > 0.82), hull waterline contact, and bow/stern V-wakes
 *  - Clamped capillary-broken lantern reflections (<= 1.35)
 */
export function createOcean(sunDirection) {
  const uTime = uniform(0);
  const uLightningBoost = uniform(0);
  const uLightningDir = uniform(new THREE.Vector3(-0.35, 0.35, -0.85).normalize());
  const uSunDir = uniform(sunDirection.clone().normalize());
  const uFogColor = uniform(new THREE.Color(0x080d14));
  const uMeshSnapXZ = uniform(new THREE.Vector2(0, 0));

  const uShipPosXZ = uniform(new THREE.Vector2(0, 0));
  const uShipForwardXZ = uniform(new THREE.Vector2(0, 1));
  const uShipRightXZ = uniform(new THREE.Vector2(1, 0));
  const uShipSpeed = uniform(0);
  const uHullHalfBeam = uniform(4.1);
  const uHullHalfLen = uniform(9.2);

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
    const wx = xz.x
      .add(sin(xz.y.mul(0.014).add(t.mul(0.16))).mul(5.2))
      .add(cos(xz.x.mul(0.011).sub(t.mul(0.11))).mul(3.4));
    const wz = xz.y
      .add(cos(xz.x.mul(0.013).sub(t.mul(0.15))).mul(5.2))
      .add(sin(xz.y.mul(0.012).add(t.mul(0.12))).mul(3.4));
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
    const fade = invSmoothstep(float(280.0), float(820.0), localDist);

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

    return { offset: vec3(dx, dy, dz), normal, height: dy, fade };
  };

  const waveData = evaluateGerstner(worldRestXZ, uTime);
  const vWaveNormal = varying(waveData.normal, 'vWaveNormal');
  const vWaveHeight = varying(waveData.height, 'vWaveHeight');
  const vWaveFade = varying(waveData.fade, 'vWaveFade');
  const vWorldRestXZ = varying(worldRestXZ, 'vWorldRestXZ');

  // 3 multi-directional scrolling capillary/wind-chop normal octaves (no web lines!)
  const rippleHeight = Fn(([p, t]) => {
    const chopA = p.mul(0.24).add(vec2(t.mul(0.32), t.mul(0.19)));
    const chopB = p.mul(0.68).add(vec2(t.mul(-0.34), t.mul(0.46)));
    const capillary = p.mul(1.95).add(vec2(t.mul(0.64), t.mul(-0.52)));

    return mx_noise_float(chopA).mul(0.48)
      .add(mx_noise_float(chopB).mul(0.30))
      .add(mx_noise_float(capillary).mul(0.22));
  });

  const perturbedWorldNormal = Fn(() => {
    const baseN = normalize(vWaveNormal);
    const camDist = length(positionWorld.sub(cameraPosition));
    const detailFade = invSmoothstep(float(45.0), float(430.0), camDist).mul(
      float(0.22).add(vWaveFade.mul(0.78))
    );

    const eps = float(0.15);
    const hC = rippleHeight(vWorldRestXZ, uTime);
    const hX = rippleHeight(vWorldRestXZ.add(vec2(eps, 0.0)), uTime);
    const hZ = rippleHeight(vWorldRestXZ.add(vec2(0.0, eps)), uTime);

    const gradX = hX.sub(hC).div(eps);
    const gradZ = hZ.sub(hC).div(eps);
    const strength = float(0.34).mul(detailFade);

    return normalize(baseN.add(vec3(gradX.negate().mul(strength), 0.0, gradZ.negate().mul(strength))));
  })();

  // Clean crest-only FBM seafoam (ZERO Voronoi/abs cobweb lines!) + ship bow/V-wake
  const foamMask = Fn(() => {
    const crestFactor = clamp(vWaveHeight.div(float(MAX_WAVE_AMP * 0.72)).mul(0.5).add(0.5), 0.0, 1.0);

    // Smooth organic multi-octave FBM noise (no abs() ridge lines!)
    const f1 = mx_noise_float(vWorldRestXZ.mul(0.18).add(vec2(uTime.mul(0.14), uTime.mul(0.09)))).mul(0.5).add(0.5);
    const f2 = mx_noise_float(vWorldRestXZ.mul(0.52).add(vec2(uTime.mul(-0.22), uTime.mul(0.18)))).mul(0.5).add(0.5);
    const f3 = mx_noise_float(vWorldRestXZ.mul(1.35).add(vec2(uTime.mul(0.34), uTime.mul(-0.28)))).mul(0.5).add(0.5);
    const fbmSoft = f1.mul(0.50).add(f2.mul(0.32)).add(f3.mul(0.18));

    // (a) Strictly upper breaking wave tips ONLY (crestFactor > 0.82)
    const crestMask = smoothstep(float(0.82), float(0.98), crestFactor.add(fbmSoft.sub(0.5).mul(0.14)));
    const crestFoam = crestMask.mul(smoothstep(float(0.36), float(0.78), fbmSoft)).mul(0.92);

    // (c) Submerged hull waterline contact foam & bow/stern V-wake
    const relXZ = vWorldRestXZ.sub(uShipPosXZ);
    const lx = dot(relXZ, uShipRightXZ);
    const lz = dot(relXZ, uShipForwardXZ);

    const zMid = lz.add(uHullHalfLen.mul(float(0.08)));
    const taper = float(1.0).sub(smoothstep(uHullHalfLen.mul(0.28), uHullHalfLen.mul(0.98), lz).mul(0.64));
    const hullEllip = length(vec2(lx.div(max(uHullHalfBeam.mul(taper), float(1.1))), zMid.div(uHullHalfLen)));
    const contactBand = invSmoothstep(float(0.96), float(1.36), hullEllip)
      .mul(smoothstep(float(0.60), float(0.88), hullEllip));
    const contactFoam = contactBand.mul(smoothstep(float(0.28), float(0.72), fbmSoft)).mul(0.96);

    const absSpeed = abs(uShipSpeed);
    const wakeGain = clamp(absSpeed.div(float(6.5)), float(0.18), float(1.0));
    const distBehindBow = uHullHalfLen.mul(0.78).sub(lz);
    const bowActive = smoothstep(float(-0.4), float(1.5), distBehindBow)
      .mul(invSmoothstep(float(14.0), float(56.0), distBehindBow));
    const vSpread = uHullHalfBeam.mul(0.48).add(max(distBehindBow, float(0.0)).mul(0.36));
    const armDist = abs(abs(lx).sub(vSpread));
    const bowArms = invSmoothstep(float(0.65), float(2.5), armDist)
      .mul(bowActive)
      .mul(smoothstep(float(0.32), float(0.78), fbmSoft))
      .mul(wakeGain)
      .mul(0.88);

    const aftDist = uHullHalfLen.negate().sub(lz);
    const aftActive = smoothstep(float(-1.5), float(1.5), aftDist)
      .mul(invSmoothstep(float(10.0), float(50.0), aftDist));
    const aftWidth = uHullHalfBeam.mul(0.83).add(max(aftDist, float(0.0)).mul(0.16));
    const sternCore = invSmoothstep(float(0.3), aftWidth, abs(lx))
      .mul(aftActive)
      .mul(smoothstep(float(0.25), float(0.72), fbmSoft))
      .mul(clamp(absSpeed.div(float(4.5)), float(0.15), float(1.0)))
      .mul(0.82);

    const distFade = invSmoothstep(float(140.0), float(520.0), length(positionWorld.sub(cameraPosition)));
    return clamp(max(crestFoam, max(contactFoam, max(bowArms, sternCore))).mul(distFade), 0.0, 1.0);
  })();

  const horizonDist = length(positionWorld.xz.sub(cameraPosition.xz));
  const horizonFade = smoothstep(float(260.0), float(720.0), horizonDist);

  // Deep abyssal dark navy-teal (#020811) + translucent emerald-teal crest SSS (#093840)
  const viewDir = normalize(cameraPosition.sub(positionWorld));
  const ndotv = clamp(dot(perturbedWorldNormal, viewDir), 0.0, 1.0);
  const schlickFresnel = float(0.035).add(
    float(0.965).mul(pow(max(float(0.0001), float(1.0).sub(ndotv)), float(5.0)))
  );

  const abyssalNavy = color(0x020811);
  const deepStormTeal = color(0x04131c);
  const crestEmerald = color(0x093840);
  const foamColor = color(0xd8e8f2);

  const heightNorm = clamp(vWaveHeight.div(float(MAX_WAVE_AMP)).mul(0.5).add(0.5), 0.0, 1.0);
  const backLightDir = normalize(mix(uSunDir, uLightningDir, clamp(uLightningBoost, 0.0, 1.0)));
  const sssView = pow(clamp(dot(viewDir.negate(), backLightDir), 0.0001, 1.0), float(2.8));
  // Subtle translucent emerald-teal strictly inside the thinnest upper wave crests when backlit
  const thinCrest = smoothstep(float(0.68), float(0.96), heightNorm);
  const sssMask = thinCrest
    .mul(sssView.mul(0.85).add(float(1.0).sub(abs(viewDir.y)).mul(0.28)))
    .mul(float(0.45).add(uLightningBoost.mul(0.95)));

  const waterBase = mix(abyssalNavy, deepStormTeal, heightNorm.mul(0.55).add(schlickFresnel.mul(0.45)));
  const waterWithSSS = mix(waterBase, crestEmerald, clamp(sssMask, 0.0, 0.68));
  const waterWithFoam = mix(waterWithSSS, foamColor, foamMask);
  const albedoNode = mix(waterWithFoam, uFogColor, horizonFade);

  // Glossy Fresnel sky, lightning & clamped capillary-broken ship lantern glints (<= 1.35)
  const reflDir = reflect(viewDir.negate(), perturbedWorldNormal);
  const skyCloudRefl = mix(color(0x060b12), color(0x1b2838), smoothstep(float(0.0), float(0.52), reflDir.y));
  const breakSpec = min(pow(max(dot(reflDir, uSunDir), float(0.0001)), float(42.0)).mul(0.28), float(0.45));
  const boltSpec = min(
    pow(max(dot(reflDir, uLightningDir), float(0.0001)), float(26.0)).mul(uLightningBoost).mul(1.25),
    float(1.35)
  );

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
    const sharp = pow(max(dot(reflDir, lDir), float(0.0001)), float(72.0));
    const soft = pow(max(dot(reflDir, lDir), float(0.0001)), float(14.0)).mul(0.10);
    const raw = sharp.add(soft).mul(att).mul(1.85).mul(float(0.48).add(shimmerBreak.mul(0.68)));
    return lCol.mul(min(raw, float(0.95)));
  };

  const clampedLanternGlint = min(
    lanternSpec(uLantern0, uLanternCol0)
      .add(lanternSpec(uLantern1, uLanternCol1))
      .add(lanternSpec(uLantern2, uLanternCol2))
      .mul(uLanternGlow),
    vec3(1.35, 1.35, 1.35)
  );

  const stormSheen = skyCloudRefl
    .add(color(0x5c738f).mul(breakSpec))
    .mul(float(0.32))
    .add(color(0x9bc8f7).mul(boltSpec.add(uLightningBoost.mul(0.24))))
    .mul(schlickFresnel);

  const emissiveNode = min(stormSheen.add(clampedLanternGlint), vec3(1.35, 1.35, 1.35))
    .mul(float(1.0).sub(foamMask.mul(0.75)))
    .mul(float(1.0).sub(horizonFade));

  const wetRoughness = mix(float(0.075), float(0.88), foamMask);
  const roughnessNode = mix(wetRoughness, float(1.0), horizonFade);
  const metalnessNode = mix(mix(float(0.22), float(0.0), foamMask), float(0.0), horizonFade);

  const material = new THREE.MeshStandardNodeMaterial({
    roughness: 0.075,
    metalness: 0.22,
    envMapIntensity: 0.62,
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
      if (lightningPos) uLightningDir.value.copy(lightningPos).normalize();
      if (fogColor) uFogColor.value.copy(fogColor);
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
