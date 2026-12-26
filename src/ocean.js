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
 * 6-octave directional trochoidal Gerstner wave stack driving both the
 * 220x220 WebGPU/TSL vertex displacement and CPU-side ship buoyancy sampling.
 */
export const WAVE_COMPONENTS = [
  { dirX: 0.85, dirZ: 0.5268, amp: 0.78, k: 0.125, speed: 1.38, steepness: 0.96 },
  { dirX: -0.42, dirZ: 0.9075, amp: 0.48, k: 0.21, speed: 1.78, steepness: 0.58 },
  { dirX: 0.97, dirZ: -0.2431, amp: 0.28, k: 0.36, speed: 2.24, steepness: 0.35 },
  { dirX: 0.34, dirZ: -0.9404, amp: 0.19, k: 0.58, speed: 2.75, steepness: 0.22 },
  { dirX: -0.78, dirZ: -0.6258, amp: 0.12, k: 0.96, speed: 3.35, steepness: 0.14 },
  { dirX: 0.18, dirZ: 0.9837, amp: 0.07, k: 1.52, speed: 4.10, steepness: 0.08 },
];

export const MAX_WAVE_AMP = WAVE_COMPONENTS.reduce((sum, w) => sum + w.amp, 0);

const invSmoothstep = (low, high, x) => float(1.0).sub(smoothstep(low, high, x));

/**
 * World-space ocean vertical wave height sampled at (x, z, t) using a single
 * fixed-point horizontal shift refinement for Gerstner crest accuracy.
 */
export function sampleOceanHeight(x, z, t) {
  let sx = x;
  let sz = z;
  for (let i = 0; i < WAVE_COMPONENTS.length; i++) {
    const w = WAVE_COMPONENTS[i];
    const phase = w.k * (w.dirX * x + w.dirZ * z) - w.speed * t;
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

/**
 * Shared public alias returning the live Gerstner wave height at world (x, z, time)
 * so ocean splashes, lightning impacts, and cannonball impacts spawn flush on the water.
 */
export const getWaveHeightAt = sampleOceanHeight;

/**
 * Phase 3: Unreal-grade 6-wave trochoidal Gerstner storm ocean (220x220):
 *  - Analytical tangent/bitangent normals + 3 scrolling procedural normal
 *    octaves (wind chop, cross-ripples, fine capillary grain)
 *  - Deep abyssal navy-teal (#020810) + emerald-teal SSS crest glow (#0b454d)
 *  - Mirror-glossy Schlick Fresnel reflections (roughness 0.07) catching the
 *    graded /sky.hdr clouds, lightning flashes, and live amber lantern streaks
 *  - Lacy cellular-broken seafoam on wave peaks, hull waterline contact foam,
 *    and live WASD bow/stern wake (zero flat expanding strike ring!)
 *  - Seamless horizon dissolution into FogExp2(0x0d151f, 0.0042)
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

  // Live swinging ship lantern positions for crisp water reflections
  const uLantern0 = uniform(new THREE.Vector3(0, 6, 12));
  const uLantern1 = uniform(new THREE.Vector3(2.6, 8.5, 0.2));
  const uLantern2 = uniform(new THREE.Vector3(0, 13, -16));
  const uLanternGlow = uniform(1.0);

  const geometry = new THREE.PlaneGeometry(OCEAN_SIZE, OCEAN_SIZE, OCEAN_SEGMENTS, OCEAN_SEGMENTS);
  geometry.rotateX(-Math.PI / 2);

  const worldRestXZ = positionLocal.xz.add(uMeshSnapXZ);

  const evaluateGerstner = (xz, t) => {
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
    const fade = invSmoothstep(float(210.0), float(740.0), localDist);

    for (const w of WAVE_COMPONENTS) {
      const dirX = float(w.dirX);
      const dirZ = float(w.dirZ);
      const amp = float(w.amp).mul(fade);
      const k = float(w.k);
      const steep = float(w.steepness).mul(fade);
      const phase = k.mul(dirX.mul(xz.x).add(dirZ.mul(xz.y))).sub(float(w.speed).mul(t));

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

  // 3 scrolling procedural normal octaves: wind chop + cross-ripples + fine capillary grain
  const rippleHeight = Fn(([p, t]) => {
    const chopUV = p.mul(0.28).add(vec2(t.mul(0.36), t.mul(0.21)));
    const crossUV = p.mul(0.76).add(vec2(t.mul(-0.34), t.mul(0.49)));
    const capillaryUV = p.mul(2.15).add(vec2(t.mul(0.62), t.mul(-0.51)));

    return mx_noise_float(chopUV)
      .mul(0.50)
      .add(mx_noise_float(crossUV).mul(0.32))
      .add(mx_noise_float(capillaryUV).mul(0.18));
  });

  const perturbedWorldNormal = Fn(() => {
    const baseN = normalize(vWaveNormal);
    const camDist = length(positionWorld.sub(cameraPosition));
    const detailFade = invSmoothstep(float(40.0), float(410.0), camDist).mul(
      float(0.18).add(vWaveFade.mul(0.82))
    );

    const eps = float(0.16);
    const hC = rippleHeight(vWorldRestXZ, uTime);
    const hX = rippleHeight(vWorldRestXZ.add(vec2(eps, 0.0)), uTime);
    const hZ = rippleHeight(vWorldRestXZ.add(vec2(0.0, eps)), uTime);

    const gradX = hX.sub(hC).div(eps);
    const gradZ = hZ.sub(hC).div(eps);
    const strength = float(0.28).mul(detailFade);

    return normalize(baseN.add(vec3(gradX.negate().mul(strength), 0.0, gradZ.negate().mul(strength))));
  })();

  // Lacy cellular/FBM foam: sharp wave peaks + steep slopes + hull contact + WASD bow/stern wake
  const foamMask = Fn(() => {
    const crestNorm = clamp(vWaveHeight.div(float(MAX_WAVE_AMP * 0.78)).mul(0.5).add(0.5), 0.0, 1.0);
    const slope = float(1.0).sub(clamp(perturbedWorldNormal.y, 0.0, 1.0));

    const f1 = mx_noise_float(vWorldRestXZ.mul(0.28).add(vec2(uTime.mul(0.20), uTime.mul(0.13))));
    const f2 = mx_noise_float(vWorldRestXZ.mul(0.88).add(vec2(uTime.mul(-0.32), uTime.mul(0.26))));
    const f3 = mx_noise_float(vWorldRestXZ.mul(2.25).add(vec2(uTime.mul(0.48), uTime.mul(-0.40))));
    // Cellular-style webbing contrast carved from multi-octave noise
    const laceRaw = f1.mul(0.46).add(f2.mul(0.32)).add(f3.mul(0.22)).mul(0.5).add(0.5);
    const webMask = clamp(float(1.0).sub(abs(f2).mul(0.75)).mul(laceRaw.mul(1.25)), 0.0, 1.0);
    const bubbles = smoothstep(float(0.26), float(0.78), webMask);

    // Wave peak whitecaps & breaking wind-torn crests
    const crestFoam = smoothstep(float(0.65), float(0.92), crestNorm.add(laceRaw.sub(0.5).mul(0.30)))
      .mul(bubbles);
    const slopeFoam = smoothstep(float(0.085), float(0.26), slope.add(laceRaw.sub(0.54).mul(0.09)))
      .mul(0.50);

    // Live ship-local coordinates for hull waterline contact foam & WASD wake
    const relXZ = vWorldRestXZ.sub(uShipPosXZ);
    const lx = dot(relXZ, uShipRightXZ);
    const lz = dot(relXZ, uShipForwardXZ);

    const zMid = lz.add(uHullHalfLen.mul(float(0.24)));
    const taper = float(1.0).sub(smoothstep(uHullHalfLen.mul(0.27), uHullHalfLen.mul(0.96), lz).mul(0.62));
    const hullEllip = length(vec2(lx.div(max(uHullHalfBeam.mul(taper), float(1.1))), zMid.div(uHullHalfLen)));
    const contactBand = invSmoothstep(float(0.95), float(1.48), hullEllip)
      .mul(smoothstep(float(0.45), float(0.84), hullEllip));
    const contactFoam = contactBand.mul(float(0.55).add(bubbles.mul(0.65))).mul(1.05);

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
      .mul(0.95);

    const aftDist = uHullHalfLen.negate().sub(lz);
    const aftActive = smoothstep(float(-1.5), float(1.5), aftDist)
      .mul(invSmoothstep(float(10.0), float(48.0), aftDist));
    const aftWidth = uHullHalfBeam.mul(0.83).add(max(aftDist, float(0.0)).mul(0.16));
    const sternCore = invSmoothstep(float(0.3), aftWidth, abs(lx))
      .mul(aftActive)
      .mul(float(0.45).add(bubbles.mul(0.65)))
      .mul(clamp(absSpeed.div(float(4.5)), float(0.15), float(1.0)))
      .mul(0.88);

    const distFade = invSmoothstep(float(100.0), float(480.0), length(positionWorld.sub(cameraPosition)));
    return clamp(max(max(crestFoam, slopeFoam), max(contactFoam, max(bowArms, sternCore))).mul(distFade), 0.0, 1.0);
  })();

  // Seamless horizon fade into FogExp2(0x0d151f, 0.0042)
  const horizonDist = length(positionWorld.xz.sub(cameraPosition.xz));
  const horizonFade = smoothstep(float(230.0), float(650.0), horizonDist);

  // Abyssal navy-teal optics (#020810) + emerald-teal subsurface crest glow (#0b454d)
  const viewDir = normalize(cameraPosition.sub(positionWorld));
  const ndotv = clamp(dot(perturbedWorldNormal, viewDir), 0.0, 1.0);
  const schlickFresnel = float(0.04).add(
    float(0.96).mul(pow(max(float(0.0001), float(1.0).sub(ndotv)), float(5.0)))
  );

  const abyssalNavy = color(0x010409);
  const deepSlateTeal = color(0x04101a);
  const sssEmeraldTeal = color(0x08343a);
  const foamColor = color(0xd8e6ee);

  const heightNorm = clamp(vWaveHeight.div(float(MAX_WAVE_AMP)).mul(0.5).add(0.5), 0.0, 1.0);
  const backLightDir = normalize(mix(uSunDir, uLightningDir, clamp(uLightningBoost, 0.0, 1.0)));
  const sssView = pow(clamp(dot(viewDir.negate(), backLightDir), 0.0001, 1.0), float(2.6));
  const thinCrest = smoothstep(float(0.45), float(0.95), heightNorm);
  const sssMask = thinCrest
    .mul(sssView.mul(0.78).add(float(1.0).sub(abs(viewDir.y)).mul(0.42)))
    .mul(float(0.48).add(uLightningBoost.mul(1.05)));

  const waterBase = mix(abyssalNavy, deepSlateTeal, heightNorm.mul(0.62).add(schlickFresnel.mul(0.38)));
  const waterWithSSS = mix(waterBase, sssEmeraldTeal, clamp(sssMask, 0.0, 0.78));
  const waterWithFoam = mix(waterWithSSS, foamColor, foamMask);
  const albedoNode = mix(waterWithFoam, uFogColor, horizonFade);

  // Mirror-glossy Fresnel reflections with sky reflection multiplier reduced 65% (x0.35)
  // so troughs stay abyssal dark while warm amber deck lanterns cast rich orange reflections
  const reflDir = reflect(viewDir.negate(), perturbedWorldNormal);
  const skyCloudRefl = mix(color(0x070d14), color(0x1b2838), smoothstep(float(0.0), float(0.52), reflDir.y));
  const breakSpec = pow(max(dot(reflDir, uSunDir), float(0.0001)), float(34.0)).mul(0.32);
  const boltSpec = pow(max(dot(reflDir, uLightningDir), float(0.0001)), float(20.0))
    .mul(uLightningBoost)
    .mul(2.4);

  const lanternSpec = (lPos) => {
    const toL = lPos.sub(positionWorld);
    const d = length(toL);
    const lDir = toL.div(max(d, float(0.001)));
    const att = float(1.0).div(float(1.0).add(d.mul(d).mul(0.0068)));
    const sharp = pow(max(dot(reflDir, lDir), float(0.0001)), float(40.0));
    const halo = pow(max(dot(reflDir, lDir), float(0.0001)), float(7.5)).mul(0.18);
    return sharp.add(halo).mul(att).mul(3.15);
  };
  const amberWaterGlint = color(0xff841f)
    .mul(lanternSpec(uLantern0).add(lanternSpec(uLantern1)).add(lanternSpec(uLantern2)))
    .mul(uLanternGlow);

  const stormSheen = skyCloudRefl
    .add(color(0x5c738f).mul(breakSpec))
    .mul(float(0.35))
    .add(color(0x9bc8f7).mul(boltSpec.add(uLightningBoost.mul(0.32))))
    .mul(schlickFresnel);

  const emissiveNode = stormSheen
    .add(amberWaterGlint)
    .mul(float(1.0).sub(foamMask.mul(0.75)))
    .mul(float(1.0).sub(horizonFade));

  const wetRoughness = mix(float(0.065), float(0.88), foamMask);
  const roughnessNode = mix(wetRoughness, float(1.0), horizonFade);
  const metalnessNode = mix(mix(float(0.24), float(0.0), foamMask), float(0.0), horizonFade);

  const material = new THREE.MeshStandardNodeMaterial({
    roughness: 0.065,
    metalness: 0.24,
    envMapIntensity: 0.65,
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
    update(elapsedTime, lightningStrength, lightningPos, fogColor, shipMotion, lanternPositions, lanternFlicker) {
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
    },
    sampleHeight: sampleOceanHeight,
  };
}
