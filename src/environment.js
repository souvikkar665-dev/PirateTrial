import * as THREE from 'three/webgpu';
import { HDRLoader } from 'three/addons/loaders/HDRLoader.js';
import { safeLoadAsset, createFallbackSkyTexture } from './safeLoad.js';
import {
  abs,
  cameraPosition,
  clamp,
  color,
  dot,
  equirectUV,
  float,
  Fn,
  length,
  max,
  mix,
  mx_noise_float,
  normalize,
  normalWorld,
  positionLocal,
  positionWorld,
  positionWorldDirection,
  pow,
  smoothstep,
  texture,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';

export const BASE_ENV_INTENSITY = 0.28;
export const BASE_BG_EXPOSURE = 0.11;
export const BASE_FOG_COLOR = 0x1e2731; // Brooding grey storm horizon (NOT pure black, NOT milky)
export const BASE_FOG_DENSITY = 0.0033;

// Angled behind/side of the ship for crisp moon/storm-break silver glints & dramatic rim highlights
export const SUN_DIRECTION = new THREE.Vector3(-0.46, 0.34, -0.82).normalize();

const invSmoothstep = (low, high, x) => float(1.0).sub(smoothstep(low, high, x));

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
 * Extremely subtle atmospheric storm-break shafts (opacity 0.014) adding depth
 * without washing out the real photographic /sky.hdr clouds.
 */
function createSunbeams(scene, sunDirection) {
  const uTime = uniform(0);
  const uIntensity = uniform(1.0);

  const beamGroup = new THREE.Group();
  beamGroup.name = 'MinimalStormShafts';

  const alignQuat = new THREE.Quaternion().setFromUnitVectors(
    new THREE.Vector3(0, 1, 0),
    sunDirection
  );

  const makeShaft = ({ topRadius, bottomRadius, height, offset, opacity, streakFreq, phase }) => {
    const geo = new THREE.CylinderGeometry(topRadius, bottomRadius, height, 28, 12, true);

    const shaftShader = Fn(() => {
      const nW = normalize(normalWorld);
      const viewDir = normalize(cameraPosition.sub(positionWorld));
      const ndotv = clamp(abs(dot(nW, viewDir)), 0.0001, 1.0);
      const fresnelFade = pow(ndotv, float(2.8));

      const v = uv().y;
      const bottomFade = smoothstep(float(0.0), float(0.28), v);
      const topFade = invSmoothstep(float(0.68), float(1.0), v);
      const nearCamFade = smoothstep(float(10.0), float(30.0), length(cameraPosition.sub(positionWorld)));

      const ang = uv().x.mul(Math.PI * 2.0);
      const streak = mx_noise_float(
        vec3(ang.mul(streakFreq).add(float(phase)), uTime.mul(0.04), v.mul(0.28))
      )
        .mul(0.5)
        .add(0.5);

      const alpha = fresnelFade
        .mul(bottomFade)
        .mul(topFade)
        .mul(nearCamFade)
        .mul(mix(float(0.55), float(1.0), streak))
        .mul(float(opacity))
        .mul(uIntensity);

      return vec4(color(0x7c95b0), clamp(alpha, 0.0, 1.0));
    });

    const mat = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      blending: THREE.AdditiveBlending,
      side: THREE.FrontSide,
      fog: false,
    });
    mat.fragmentNode = shaftShader();

    const mesh = new THREE.Mesh(geo, mat);
    mesh.quaternion.copy(alignQuat);
    mesh.position.copy(offset).addScaledVector(sunDirection, height * 0.45);
    mesh.renderOrder = 4;
    mesh.frustumCulled = false;
    beamGroup.add(mesh);
  };

  makeShaft({
    topRadius: 3.2,
    bottomRadius: 10.5,
    height: 118,
    offset: new THREE.Vector3(-0.6, -2, -0.5),
    opacity: 0.012,
    streakFreq: 4.2,
    phase: 5.3,
  });

  makeShaft({
    topRadius: 2.2,
    bottomRadius: 7.4,
    height: 112,
    offset: new THREE.Vector3(2.4, -2, 6.0),
    opacity: 0.012,
    streakFreq: 5.9,
    phase: 19.7,
  });

  scene.add(beamGroup);

  return {
    group: beamGroup,
    update(elapsedTime, lightningStrength = 0, shipPos = null) {
      uTime.value = elapsedTime;
      const breathe = 0.92 + Math.sin(elapsedTime * 0.35) * 0.08;
      uIntensity.value = breathe * (1.0 + Math.min(lightningStrength * 0.45, 0.45));
      if (shipPos) {
        beamGroup.position.set(shipPos.x, 0, shipPos.z);
      }
    },
  };
}

/**
 * Distant jagged dark basalt sea stacks looming faintly through storm mist.
 */
function createSeaStacks(scene) {
  const rand = mulberry32(4217);
  const stackGroup = new THREE.Group();
  stackGroup.name = 'DistantSeaStacks';

  const rockMat = new THREE.MeshStandardNodeMaterial({
    color: 0x0b1118,
    roughness: 0.55,
    metalness: 0.08,
    envMapIntensity: 0.65,
  });

  const makeCragGeo = (radius, height, seedOffset) => {
    const geo = new THREE.ConeGeometry(radius, height, 11, 7);
    const pos = geo.attributes.position;
    for (let i = 0; i < pos.count; i++) {
      const vx = pos.getX(i);
      const vy = pos.getY(i);
      const vz = pos.getZ(i);
      const hNorm = (vy + height * 0.5) / height;
      const n1 = Math.sin(vx * 0.17 + seedOffset) * Math.cos(vz * 0.15 - seedOffset * 0.7);
      const n2 = Math.sin(vy * 0.24 + vx * 0.11 + seedOffset * 1.9);
      const crag = 1.0 + (n1 * 0.32 + n2 * 0.18) * (1.0 - hNorm * 0.35);
      const lean = hNorm * hNorm * (Math.sin(seedOffset) * radius * 0.32);
      pos.setXYZ(i, vx * crag + lean, vy, vz * crag);
    }
    geo.computeVertexNormals();
    return geo;
  };

  const placements = [
    { angle: -2.25, dist: 720, h: 98, r: 34 },
    { angle: -1.62, dist: 860, h: 118, r: 40 },
    { angle: -0.92, dist: 780, h: 90, r: 30 },
    { angle: -0.35, dist: 890, h: 108, r: 36 },
    { angle: 0.65, dist: 840, h: 96, r: 32 },
    { angle: 1.48, dist: 810, h: 112, r: 38 },
    { angle: 2.38, dist: 760, h: 88, r: 29 },
    { angle: 2.86, dist: 910, h: 122, r: 42 },
  ];

  placements.forEach((p, idx) => {
    const cluster = new THREE.Group();
    cluster.position.set(Math.cos(p.angle) * p.dist, -4, Math.sin(p.angle) * p.dist);

    const main = new THREE.Mesh(makeCragGeo(p.r, p.h, idx * 7.3 + 1.1), rockMat);
    main.position.y = p.h * 0.5 - 5;
    main.rotation.y = rand() * Math.PI * 2;
    cluster.add(main);

    const subH = p.h * (0.48 + rand() * 0.24);
    const subR = p.r * (0.58 + rand() * 0.22);
    const sub = new THREE.Mesh(makeCragGeo(subR, subH, idx * 13.7 + 4.2), rockMat);
    sub.position.set((rand() - 0.5) * p.r * 1.4, subH * 0.5 - 5, (rand() - 0.5) * p.r * 1.2);
    sub.rotation.z = (rand() - 0.5) * 0.14;
    cluster.add(sub);

    stackGroup.add(cluster);
  });

  scene.add(stackGroup);
  return stackGroup;
}

/**
 * Low-lying sea-spray mist drifting just over the wave crests around the ship.
 */
function createSeaSprayMist(scene) {
  const uTime = uniform(0);
  const uLightning = uniform(0);

  const mistGroup = new THREE.Group();
  mistGroup.name = 'SeaSprayMist';

  const makeMistLayer = (y, size, opacity, speed, phase) => {
    const geo = new THREE.PlaneGeometry(size, size);
    geo.rotateX(-Math.PI / 2);

    const mistShader = Fn(() => {
      const r = length(positionLocal.xz).div(float(size * 0.5));
      const radialFade = invSmoothstep(float(0.18), float(0.95), r);
      const innerClear = smoothstep(float(0.05), float(0.24), r);

      const p = positionWorld.xz
        .mul(0.032)
        .add(vec2(uTime.mul(speed), uTime.mul(speed * 0.62)).add(vec2(phase, -phase * 0.5)));
      const n1 = mx_noise_float(p).mul(0.5).add(0.5);
      const n2 = mx_noise_float(
        p.mul(2.3).sub(vec2(uTime.mul(speed * 1.3), uTime.mul(-speed * 0.8)))
      )
        .mul(0.5)
        .add(0.5);
      const wisp = smoothstep(float(0.32), float(0.84), n1.mul(0.65).add(n2.mul(0.35)));

      const alpha = radialFade.mul(innerClear.mul(0.65).add(0.35)).mul(wisp).mul(float(opacity));
      const mistColor = mix(color(0x162433), color(0x4c6887), clamp(uLightning.mul(0.85), 0.0, 1.0));
      return vec4(mistColor, clamp(alpha, 0.0, 1.0));
    });

    const mat = new THREE.MeshBasicNodeMaterial({
      transparent: true,
      depthWrite: false,
      fog: true,
      side: THREE.DoubleSide,
    });
    mat.fragmentNode = mistShader();

    const mesh = new THREE.Mesh(geo, mat);
    mesh.position.y = y;
    mesh.renderOrder = 3;
    mistGroup.add(mesh);
  };

  makeMistLayer(1.6, 220, 0.11, 0.10, 0.0);
  makeMistLayer(3.4, 260, 0.075, 0.14, 17.4);

  scene.add(mistGroup);

  return {
    group: mistGroup,
    update(elapsedTime, lightningStrength = 0, shipPos = null) {
      uTime.value = elapsedTime;
      uLightning.value = lightningStrength;
      if (shipPos) {
        mistGroup.position.set(shipPos.x, 0, shipPos.z);
      }
    },
  };
}

/**
 * Phase 1: Real photographic storm sky from /sky.hdr via custom TSL
 * scene.backgroundNode with filmic exposure compression (0.22), contrast curve
 * (pow 1.35), cold slate-teal (#1a2634) storm grading, dynamic lightning flash
 * spikes, and seamless horizon blend into FogExp2(0x0d151f, 0.0042).
 *
 * Uses HDRLoader (the non-deprecated replacement for RGBELoader in Three.js r180+).
 */
export async function setupEnvironment(scene) {
  const hdrLoader = new HDRLoader();
  const envTexture = await safeLoadAsset(
    hdrLoader.loadAsync('./sky.hdr'),
    createFallbackSkyTexture(),
    30000,
    './sky.hdr'
  );
  envTexture.mapping = THREE.EquirectangularReflectionMapping;

  scene.environment = envTexture;
  scene.environmentIntensity = BASE_ENV_INTENSITY;
  scene.background = envTexture;

  const uTime = uniform(0);
  const uBgExposure = uniform(BASE_BG_EXPOSURE);
  const uLightningStrength = uniform(0);
  const uLightningDir = uniform(new THREE.Vector3(-0.35, 0.35, -0.85).normalize());
  const uFogColor = uniform(new THREE.Color(BASE_FOG_COLOR));
  const uHaze = uniform(1.0);

  /**
   * Shared stormy HDR sky evaluator used by BOTH `scene.backgroundNode` AND
   * `ocean.js` reflections so the water ALWAYS reflects the exact same visible
   * moving grey storm clouds, single brighter break, lightning glow & hazy horizon.
   */
  const sampleStormSky = (dirNode) => {
    const dir = normalize(dirNode);
    const rawHDR = texture(envTexture, equirectUV(dir)).rgb;

    // 1. Real photographic /sky.hdr base graded into cool night-storm slate grey
    const exposed = rawHDR.mul(uBgExposure);
    const lum = dot(exposed, vec3(0.2126, 0.7152, 0.0722));
    const desat = mix(vec3(lum), exposed, float(0.16));
    const hdrBase = pow(max(desat.mul(vec3(0.84, 0.90, 0.99)), vec3(0.0001)), vec3(1.18));

    // 2. Two animated grey storm-cloud decks rolling downwind over the sky dome
    const domeElev = max(dir.y, float(0.055));
    const cloudUV = dir.xz.div(domeElev.add(float(0.14)));

    const cDriftA = vec2(uTime.mul(0.018), uTime.mul(0.008));
    const cDriftB = vec2(uTime.mul(0.031), uTime.mul(-0.012));

    const layerLow = mx_noise_float(cloudUV.mul(0.62).add(cDriftA)).mul(0.5).add(0.5);
    const layerMid = mx_noise_float(cloudUV.mul(1.38).add(cDriftB).add(vec2(11.3, -4.7))).mul(0.5).add(0.5);
    const layerFine = mx_noise_float(cloudUV.mul(2.95).add(cDriftA.mul(1.7)).add(vec2(-6.1, 14.2))).mul(0.5).add(0.5);

    const cloudDensity = smoothstep(
      float(0.22),
      float(0.86),
      layerLow.mul(0.52).add(layerMid.mul(0.32)).add(layerFine.mul(0.16))
    );
    const cloudShade = mix(color(0x070b10), color(0x1f2732), layerLow.mul(0.55).add(layerMid.mul(0.45)));
    const cloudLit = mix(cloudShade, color(0x3a4654), smoothstep(float(0.58), float(0.95), layerMid.mul(0.65).add(layerFine.mul(0.35))).mul(0.52));
    const zenithFade = smoothstep(float(0.02), float(0.34), dir.y);
    let stormSky = mix(hdrBase.mul(0.46), cloudLit, zenithFade.mul(mix(float(0.58), float(0.90), cloudDensity)));

    // 3. One restrained cool-silver cloud break near SUN_DIRECTION (matches moody Target Frame 5!)
    const breakAlign = max(dot(dir, SUN_DIRECTION), float(0.0));
    const breakDisk = pow(max(breakAlign, float(0.0001)), float(6.5));
    const breakCore = pow(max(breakAlign, float(0.0001)), float(42.0));
    const breakOpening = float(1.0).sub(cloudDensity.mul(0.65));
    stormSky = stormSky
      .add(color(0x526478).mul(breakDisk).mul(breakOpening).mul(0.26))
      .add(color(0xb0c4d8).mul(breakCore).mul(breakOpening).mul(0.58));

    // 4. Local electric cloud illumination during lightning strikes (matches Target Frame 3)
    const boltAlign = max(dot(dir, uLightningDir), float(0.0));
    const boltHalo = pow(max(boltAlign, float(0.0001)), float(3.4));
    const flashBoost = color(0x9bc8ff)
      .mul(uLightningStrength)
      .mul(float(0.24).add(boltHalo.mul(1.35)).mul(float(0.55).add(cloudDensity.mul(0.45))));
    stormSky = stormSky.add(flashBoost);

    // 5. Seamless hazy grey storm horizon blending sea into sky (NOT pure black)
    const horizonSpan = mix(float(0.18), float(0.42), clamp(uHaze.mul(0.5), 0.0, 1.0));
    const horizonBlend = smoothstep(float(-0.04), horizonSpan, dir.y);
    return mix(uFogColor, stormSky, horizonBlend);
  };

  scene.backgroundNode = vec4(sampleStormSky(positionWorldDirection), float(1.0));

  const fog = new THREE.FogExp2(BASE_FOG_COLOR, BASE_FOG_DENSITY);
  scene.fog = fog;

  // Dim moody silver-grey moonlight key from the cloud break
  const sunLight = new THREE.DirectionalLight(0x889eb5, 1.05);
  const sunOffset = SUN_DIRECTION.clone().multiplyScalar(110);
  sunLight.position.copy(sunOffset);
  sunLight.target.position.set(0, 5, 0);
  scene.add(sunLight.target);

  sunLight.castShadow = true;
  sunLight.shadow.mapSize.set(1024, 1024);
  const halfW = 38;
  sunLight.shadow.camera.left = -halfW;
  sunLight.shadow.camera.right = halfW;
  sunLight.shadow.camera.top = 40;
  sunLight.shadow.camera.bottom = -34;
  sunLight.shadow.camera.near = 40;
  sunLight.shadow.camera.far = 190;
  sunLight.shadow.bias = -0.0005;
  sunLight.shadow.normalBias = 0.04;
  sunLight.shadow.radius = 2.5;
  scene.add(sunLight);

  const hemiLight = new THREE.HemisphereLight(0x364454, 0x0a1016, 0.34);
  scene.add(hemiLight);

  const rimLight = new THREE.DirectionalLight(0x556b84, 0.42);
  const rimOffset = new THREE.Vector3(52, 24, 48);
  rimLight.position.copy(rimOffset);
  scene.add(rimLight);

  const sunbeams = createSunbeams(scene, SUN_DIRECTION);
  const seaStacks = createSeaStacks(scene);
  seaStacks.visible = false; // Replaced by sculpted ridged horizon mountain silhouettes in world.js
  const seaSpray = createSeaSprayMist(scene);

  const tmpBoltDir = new THREE.Vector3();

  return {
    envTexture,
    fog,
    sunLight,
    moonLight: sunLight,
    hemiLight,
    rimLight,
    sunDirection: SUN_DIRECTION,
    sunbeams,
    seaStacks,
    seaSpray,
    uBgExposure,
    uFogColor,
    uHaze,
    sampleStormSky,
    baseEnvIntensity: BASE_ENV_INTENSITY,
    baseBgExposure: BASE_BG_EXPOSURE,
    baseFogColor: new THREE.Color(BASE_FOG_COLOR),
    baseFogDensity: BASE_FOG_DENSITY,
    setHaze(mult = 1.0) {
      uHaze.value = mult;
      fog.density = BASE_FOG_DENSITY * Math.max(0.2, mult);
    },
    update(elapsedTime, lightningStrength = 0, shipPos = null, lightningPos = null) {
      // Animate grey storm cloud layers & spike HDR sky exposure during lightning strikes
      uTime.value = elapsedTime;
      uBgExposure.value = BASE_BG_EXPOSURE + lightningStrength * 0.28;
      uLightningStrength.value = lightningStrength;
      uFogColor.value.copy(fog.color);

      if (lightningPos) {
        tmpBoltDir.copy(lightningPos);
        tmpBoltDir.y = Math.max(tmpBoltDir.y, 28);
        tmpBoltDir.normalize();
        uLightningDir.value.copy(tmpBoltDir);
      }

      if (shipPos) {
        sunLight.position.set(
          shipPos.x + sunOffset.x,
          sunOffset.y,
          shipPos.z + sunOffset.z
        );
        sunLight.target.position.set(shipPos.x, 5, shipPos.z);
        sunLight.target.updateMatrixWorld();
        rimLight.position.set(
          shipPos.x + rimOffset.x,
          rimOffset.y,
          shipPos.z + rimOffset.z
        );
        seaStacks.position.set(shipPos.x * 0.65, 0, shipPos.z * 0.65);
      }

      sunbeams.update(elapsedTime, lightningStrength, shipPos);
      seaSpray.update(elapsedTime, lightningStrength, shipPos);
    },
  };
}
