import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { setupEnvironment } from './environment.js';
import { createOcean } from './ocean.js';
import { loadShip } from './ship.js';
import { createStorm } from './storm.js';
import { updateSplashes } from './splash.js';
import { initCannons, updateCannons, getCannonHUDState } from './cannons.js';
import { createPostProcessing } from './postprocessing.js';

const canvas = document.getElementById('scene-canvas');
const loadingOverlay = document.getElementById('loading-overlay');
const errorBanner = document.getElementById('error-banner');
const ammoLabel = document.getElementById('ammo-label');
const reloadFill = document.getElementById('reload-fill');
const camLabel = document.getElementById('cam-label');

function showError(message) {
  errorBanner.textContent = message;
  errorBanner.hidden = false;
  loadingOverlay.classList.add('is-hidden');
}

async function init() {
  const renderer = new THREE.WebGPURenderer({
    canvas,
    antialias: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.35));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.02;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;

  await renderer.init();

  const scene = new THREE.Scene();

  const camera = new THREE.PerspectiveCamera(
    45,
    window.innerWidth / window.innerHeight,
    0.5,
    2400
  );
  // Low-angle cinematic vantage naturally respecting maxPolarAngle = Math.PI * 0.49
  camera.position.set(24, 9.2, 33);

  const controls = new OrbitControls(camera, canvas);
  controls.enabled = true;
  controls.enableRotate = true;
  controls.enableZoom = true;
  controls.zoomSpeed = 1.2;
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.enablePan = false;
  controls.minDistance = 10;
  controls.maxDistance = 160;
  controls.maxPolarAngle = Math.PI * 0.49;
  controls.target.set(0, 6.8, 0.5);
  controls.update();

  // Keyboard zoom (+/-) working simultaneously with WASD sailing and mouse wheel zoom
  const zoomKeys = { in: false, out: false };
  const onZoomKey = (e, down) => {
    const k = e.key;
    if (k === '=' || k === '+' || e.code === 'NumpadAdd') {
      zoomKeys.in = down;
    } else if (k === '-' || k === '_' || e.code === 'NumpadSubtract') {
      zoomKeys.out = down;
    }
  };
  window.addEventListener('keydown', (e) => onZoomKey(e, true));
  window.addEventListener('keyup', (e) => onZoomKey(e, false));
  window.addEventListener('blur', () => {
    zoomKeys.in = false;
    zoomKeys.out = false;
  });

  // Build world modules (real graded /sky.hdr via scene.backgroundNode)
  const env = await setupEnvironment(scene);
  const ocean = createOcean(env.sunDirection);
  scene.add(ocean.mesh);

  const ship = await loadShip(scene);
  const storm = createStorm(scene, env);
  initCannons(scene, ship, camera, controls, storm.audioCtx, storm.masterCompressor);
  const postProcessing = createPostProcessing(renderer, scene, camera);

  // Pure delta-tracking state so 360° orbit & zoom work smoothly at full WASD throttle
  const prevShipPos = ship.position.clone();
  const zoomOffset = new THREE.Vector3();

  // Handle viewport resize cleanly
  const onResize = () => {
    const width = window.innerWidth;
    const height = window.innerHeight;
    camera.aspect = width / height;
    camera.updateProjectionMatrix();
    renderer.setSize(width, height);
  };
  window.addEventListener('resize', onResize);

  let lastTime = performance.now();
  let elapsedTime = 0;
  let firstFrameRendered = false;

  renderer.setAnimationLoop(() => {
    const now = performance.now();
    const delta = Math.min((now - lastTime) * 0.001, 0.05);
    lastTime = now;
    elapsedTime += delta;

    // Step WASD ship physics first, then apply pure delta tracking to camera & controls.target
    const lanternFlicker = ship.update(elapsedTime, delta);
    const shipDelta = ship.position.clone().sub(prevShipPos);
    camera.position.add(shipDelta);
    controls.target.add(shipDelta);
    prevShipPos.copy(ship.position);

    // Smooth keyboard zoom (= / + zoom in, - / _ zoom out) along current orbit offset vector
    if (zoomKeys.in || zoomKeys.out) {
      zoomOffset.subVectors(camera.position, controls.target);
      const dist = zoomOffset.length();
      const zoomDir = (zoomKeys.out ? 1 : 0) - (zoomKeys.in ? 1 : 0);
      const nextDist = THREE.MathUtils.clamp(
        dist * Math.exp(zoomDir * delta * 1.45),
        controls.minDistance,
        controls.maxDistance
      );
      if (dist > 0.001) {
        zoomOffset.multiplyScalar(nextDist / dist);
        camera.position.copy(controls.target).add(zoomOffset);
      }
    }

    // Update artillery (only moves camera if Action Cam C was explicitly toggled ON) & liquid splashes
    updateCannons(delta, elapsedTime);
    updateSplashes(delta, elapsedTime);

    controls.update();

    const motion = ship.getMotionState();
    const lanternPositions = ship.getLanternWorldPositions();

    storm.update(elapsedTime, delta, camera, motion.position, lanternPositions);
    const lightning = storm.getLightningStrength();
    const lightningPos = storm.getLightningPosition();

    env.update(elapsedTime, lightning, motion.position, lightningPos);
    ocean.update(
      elapsedTime,
      lightning,
      lightningPos,
      env.fog.color,
      motion,
      lanternPositions,
      lanternFlicker
    );

    // Update unobtrusive reload bar & active ammo indicator
    if (ammoLabel && reloadFill) {
      const hud = getCannonHUDState();
      const isHeated = hud.ammo === 'heated';
      ammoLabel.textContent = isHeated ? 'HEATED SHOT' : 'IRON SHOT';
      ammoLabel.classList.toggle('is-heated', isHeated);
      reloadFill.style.transform = `scaleX(${Math.max(0, Math.min(1, hud.reloadFraction))})`;
      reloadFill.classList.toggle('is-reloading', hud.maxCooldown > 0.01);
      if (camLabel) {
        camLabel.textContent = hud.actionCamEnabled ? 'ACTION CAM ON' : 'FREE CAM';
        camLabel.classList.toggle('is-off', !hud.actionCamEnabled);
      }
    }

    postProcessing.render();

    if (!firstFrameRendered) {
      firstFrameRendered = true;
      loadingOverlay.classList.add('is-hidden');
    }
  });
}

init().catch((err) => {
  console.error('Failed to initialize Stormy Pirate Ship scene:', err);
  showError(`Failed to initialize scene: ${err?.message || err}`);
});
