import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { setupEnvironment } from './environment.js';
import { createOcean } from './ocean.js';
import { loadShip } from './ship.js';
import { createStorm } from './storm.js';
import { updateSplashes } from './splash.js';
import { initCannons, updateCannons, getCannonHUDState } from './cannons.js';
import { createPostProcessing } from './postprocessing.js';
import { createWorld } from './world.js';
import { createEnemies } from './enemies.js';
import { createDockyard } from './dockyard.js';
import { createGameState, PLAYER_SHIPS, HARBOR_DOCK_POS } from './gameState.js';

const canvas = document.getElementById('scene-canvas');
const loadingOverlay = document.getElementById('loading-overlay');
const loadingLabel = document.getElementById('loading-label');
const errorBanner = document.getElementById('error-banner');

// HUD elements
const ammoLabel = document.getElementById('ammo-label');
const reloadFill = document.getElementById('reload-fill');
const camLabel = document.getElementById('cam-label');
const shipNameLabel = document.getElementById('ship-name-label');
const hpFill = document.getElementById('hp-fill');
const hpText = document.getElementById('hp-text');
const goldCount = document.getElementById('gold-count');
const killsCount = document.getElementById('kills-count');
const zoneBadge = document.getElementById('zone-badge');
const compassCanvas = document.getElementById('storm-compass');
const compassCtx = compassCanvas ? compassCanvas.getContext('2d') : null;
const tutorialCard = document.getElementById('tutorial-card');
const skipTutorialBtn = document.getElementById('skip-tutorial-btn');
const tutStepSail = document.getElementById('tut-step-sail');
const tutStepFire = document.getElementById('tut-step-fire');
const tutStepDock = document.getElementById('tut-step-dock');
const toastBanner = document.getElementById('toast-banner');
const hitMarker = document.getElementById('hit-marker');

function showError(message) {
  errorBanner.textContent = message;
  errorBanner.hidden = false;
  loadingOverlay.classList.add('is-hidden');
}

function setLoadingLabel(text) {
  if (loadingLabel) loadingLabel.textContent = text;
}

/**
 * Renders the circular Storm Compass showing North, the golden Harbor Dock
 * beacon arrow, and red Enemy Warship radar blips (gold outer ring for Boss).
 */
function drawStormCompass(shipPos, camera, enemies) {
  if (!compassCtx) return;
  const ctx = compassCtx;
  const w = compassCanvas.width;
  const h = compassCanvas.height;
  const cx = w * 0.5;
  const cy = h * 0.5;
  const r = w * 0.44;

  ctx.clearRect(0, 0, w, h);

  // Dark compass face
  ctx.beginPath();
  ctx.arc(cx, cy, r, 0, Math.PI * 2);
  ctx.fillStyle = 'rgba(6, 11, 18, 0.85)';
  ctx.fill();
  ctx.lineWidth = 1.5;
  ctx.strokeStyle = 'rgba(154, 184, 210, 0.35)';
  ctx.stroke();

  // Inner radar ring
  ctx.beginPath();
  ctx.arc(cx, cy, r * 0.52, 0, Math.PI * 2);
  ctx.strokeStyle = 'rgba(154, 184, 210, 0.14)';
  ctx.lineWidth = 1;
  ctx.stroke();

  // Rotate relative to camera yaw so "UP" on compass matches screen forward
  const camDir = new THREE.Vector3();
  camera.getWorldDirection(camDir);
  const camYaw = Math.atan2(camDir.x, -camDir.z);

  const toCompassXY = (dx, dz, maxRange = 460) => {
    const dist = Math.hypot(dx, dz);
    const scale = Math.min(1, dist / maxRange) * (r - 6);
    const worldAngle = Math.atan2(dx, -dz);
    const rel = worldAngle - camYaw;
    return [cx + Math.sin(rel) * scale, cy - Math.cos(rel) * scale, rel];
  };

  // North tick ('N')
  const nRel = -camYaw;
  const nx = cx + Math.sin(nRel) * (r - 8);
  const ny = cy - Math.cos(nRel) * (r - 8);
  ctx.fillStyle = '#a8cce8';
  ctx.font = '700 9px Inter, sans-serif';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText('N', nx, ny);

  // Golden Harbor Dock beacon arrow
  const [hx, hy, hRel] = toCompassXY(HARBOR_DOCK_POS.x - shipPos.x, HARBOR_DOCK_POS.z - shipPos.z, 380);
  ctx.beginPath();
  ctx.arc(hx, hy, 3.8, 0, Math.PI * 2);
  ctx.fillStyle = '#ffb84d';
  ctx.fill();
  // Edge arrow when far away
  const hDist = Math.hypot(HARBOR_DOCK_POS.x - shipPos.x, HARBOR_DOCK_POS.z - shipPos.z);
  if (hDist > 55) {
    const ax = cx + Math.sin(hRel) * (r - 3);
    const ay = cy - Math.cos(hRel) * (r - 3);
    ctx.beginPath();
    ctx.arc(ax, ay, 2.3, 0, Math.PI * 2);
    ctx.fillStyle = '#ffe08a';
    ctx.fill();
  }

  // Red Enemy Warship radar blips
  if (enemies) {
    for (const blip of enemies.getRadarBlips()) {
      const [bx, by] = toCompassXY(blip.x - shipPos.x, blip.z - shipPos.z, 520);
      ctx.beginPath();
      ctx.arc(bx, by, blip.isBoss ? 4.2 : 2.8, 0, Math.PI * 2);
      ctx.fillStyle = blip.isBoss ? '#ff3322' : '#ff5a47';
      ctx.fill();
      if (blip.isBoss) {
        ctx.strokeStyle = '#ffcf66';
        ctx.lineWidth = 1.2;
        ctx.stroke();
      }
    }
  }

  // Center player marker
  ctx.beginPath();
  ctx.arc(cx, cy, 2.6, 0, Math.PI * 2);
  ctx.fillStyle = '#e8f4fc';
  ctx.fill();
}

async function init() {
  const renderer = new THREE.WebGPURenderer({
    canvas,
    antialias: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.3));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.04;
  renderer.shadowMap.enabled = true;
  renderer.shadowMap.type = THREE.PCFShadowMap;

  await renderer.init();

  const scene = new THREE.Scene();
  const gameState = createGameState();

  const camera = new THREE.PerspectiveCamera(45, window.innerWidth / window.innerHeight, 0.5, 2400);
  // Spawn behind tutorial vessel looking north down the storm channel toward the glowing Harbor Dock
  camera.position.set(22, 10.5, 34);

  const controls = new OrbitControls(camera, canvas);
  controls.enabled = true;
  controls.enableRotate = true;
  controls.enableZoom = true;
  controls.zoomSpeed = 1.2;
  controls.enableDamping = true;
  controls.dampingFactor = 0.06;
  controls.enablePan = false;
  controls.minDistance = 10;
  controls.maxDistance = 175;
  controls.maxPolarAngle = Math.PI * 0.49;
  controls.target.set(0, 6.8, -8);
  controls.update();

  // Keyboard zoom (+/-) working simultaneously with WASD sailing and mouse wheel zoom
  const zoomKeys = { in: false, out: false };
  const onZoomKey = (e, down) => {
    const k = e.key;
    if (k === '=' || k === '+' || e.code === 'NumpadAdd') zoomKeys.in = down;
    else if (k === '-' || k === '_' || e.code === 'NumpadSubtract') zoomKeys.out = down;
  };
  window.addEventListener('keydown', (e) => onZoomKey(e, true));
  window.addEventListener('keyup', (e) => onZoomKey(e, false));
  window.addEventListener('blur', () => {
    zoomKeys.in = false;
    zoomKeys.out = false;
  });

  // 1. Environment, Ocean, Tutorial Ship (/ship.glb), Storm & Cannons
  setLoadingLabel('Charting the storm…');
  const env = await setupEnvironment(scene);
  const ocean = createOcean(env.sunDirection);
  scene.add(ocean.mesh);

  const ship = await loadShip(scene, { x: 0, z: 0, heading: Math.PI });
  const storm = createStorm(scene, env);
  const cannons = initCannons(scene, ship, camera, controls, storm.audioCtx, storm.masterCompressor);
  const postProcessing = createPostProcessing(renderer, scene, camera);

  // 2. Archipelago Islands, Harbor Pier, Foliage & Interactive Sea Props
  setLoadingLabel('Raising harbor islands & fleet…');
  const world = await createWorld(scene, gameState, {
    audioCtx: storm.audioCtx,
    masterCompressor: storm.masterCompressor,
    onBarrelExplosion: (pos) => cannons.spawnExternalBurst(pos, 1.85, 0, true),
  });
  ship.setCollisionResolver(world.resolveIslandCollision);
  ship.setOnRockImpactCallback((impactPos, impactSpeed) => {
    cannons.spawnDebrisBurst(impactPos, 'wood');
    storm.playRockCrunch(impactSpeed);
    ship.applyRecoilImpulse((Math.random() > 0.5 ? 1 : -1) * Math.min(0.22, impactSpeed * 0.025), -0.06);
    if (gameState.state.mode === 'main' && !gameState.state.inSafeZone && impactSpeed > 3.2) {
      const dmg = Math.max(8, Math.round(impactSpeed * 4.5));
      const dead = gameState.damagePlayer(dmg, elapsedTime);
      gameState.showToast(`Hull scraped rocks! -${dmg} HP`, 'warn', 2.0);
      if (dead) respawnAtHarbor();
    } else if (impactSpeed > 4.0) {
      gameState.showToast('Watch the jagged rocks!', 'warn', 1.8);
    }
  });

  // 3. 4-Tier Enemy Warship Fleet
  setLoadingLabel('Summoning storm raiders…');
  const enemies = await createEnemies(scene, gameState, world, {
    onImpactBurst: (pos, scale) => cannons.spawnExternalBurst(pos, scale, 0, false),
    onExplosion: (pos, scale) => cannons.spawnExternalBurst(pos, scale, 0, true),
    onEnemyFire: (pos, pan) => cannons.spawnExternalBurst(pos, 0.72, pan, true),
  });

  // 4. Dock-Only 6-Ship Shipyard Switcher ([B])
  const dockyard = createDockyard(gameState, ship, {
    setCannonsLocked: (locked) => cannons.setLocked(locked),
  });

  // Keep cannons synced whenever player swaps ships at the Harbor Dock
  ship.setOnSwapCallback((updatedShip, muzzleData) => {
    cannons.rebindShipCannons(updatedShip, muzzleData);
  });

  // Connect player cannonball hits -> powder barrels, enemy ships, rocks & jungle trees
  cannons.setCombatHooks({
    onVolleyFired: () => gameState.recordTutorialVolley(),
    onProjectileHitCheck: (proj, elapsed) => {
      if (world.checkBarrelHit(proj, elapsed, (blastPos, rad, dmg) => enemies.applySplashDamage(blastPos, rad, dmg, elapsed))) {
        return true;
      }
      if (enemies.checkProjectileHit(proj, elapsed, proj.damage || 60)) {
        return true;
      }
      const envHit = world.checkEnvironmentHit(proj);
      if (envHit) {
        cannons.spawnDebrisBurst(envHit.pos, envHit.type);
        return true;
      }
      return false;
    },
  });

  // Smooth camera-preserving Tutorial -> Main Open World transition (Tier 1 Armed Schooner)
  const prevShipPos = ship.position.clone();
  const zoomOffset = new THREE.Vector3();

  gameState.onEnterMainWorld(async (reason) => {
    setLoadingLabel('Rigging Armed Schooner…');
    const schooner = PLAYER_SHIPS[0];
    const relCamOffset = camera.position.clone().sub(controls.target);

    if (reason === 'skip') {
      // Dock cleanly inside the golden Safe Zone facing south toward open storm seas
      ship.teleportTo(HARBOR_DOCK_POS.x, HARBOR_DOCK_POS.z + 18, 0);
      controls.target.set(ship.position.x, ship.position.y + 6.5, ship.position.z);
      camera.position.copy(controls.target).add(relCamOffset);
      prevShipPos.copy(ship.position);
    }

    await ship.swapToShip(schooner);
    gameState.setActiveShip(schooner, true);
    if (tutorialCard) tutorialCard.hidden = true;
  });

  // Skip Tutorial button & Tab shortcut
  if (skipTutorialBtn) {
    skipTutorialBtn.addEventListener('click', () => gameState.enterMainWorld('skip'));
  }
  window.addEventListener('keydown', (e) => {
    if (e.key === 'Tab' && gameState.state.mode === 'tutorial') {
      e.preventDefault();
      gameState.enterMainWorld('skip');
    }
  });

  // Toast & hit marker listeners
  gameState.onHitMarker((isKill) => {
    if (!hitMarker) return;
    hitMarker.hidden = false;
    hitMarker.classList.toggle('is-kill', !!isKill);
  });

  // Safe Harbor respawn if player Hull HP drops to 0
  const respawnAtHarbor = () => {
    const relOffset = camera.position.clone().sub(controls.target);
    ship.teleportTo(HARBOR_DOCK_POS.x, HARBOR_DOCK_POS.z + 18, 0);
    controls.target.set(ship.position.x, ship.position.y + 6.5, ship.position.z);
    camera.position.copy(controls.target).add(relOffset);
    prevShipPos.copy(ship.position);
    gameState.setActiveShip(ship.shipDef, true);
    gameState.showToast('Ship lost! Repaired & respawned safely at Harbor Dock.', 'danger', 4.2);
  };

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

    gameState.update(delta);

    // Step player ship physics & pure camera delta-tracking (free 360° orbit + zoom anytime)
    const lanternFlicker = ship.update(elapsedTime, delta);
    const shipDelta = ship.position.clone().sub(prevShipPos);
    camera.position.add(shipDelta);
    controls.target.add(shipDelta);
    prevShipPos.copy(ship.position);

    if (gameState.state.mode === 'tutorial') {
      gameState.recordTutorialSail(Math.hypot(shipDelta.x, shipDelta.z), delta, ship.hasMoveInput());
    }

    // Smooth keyboard zoom (+/-)
    if (!gameState.state.shipyardOpen && (zoomKeys.in || zoomKeys.out)) {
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

    // Update artillery, splashes, world props, dockyard safe zone & enemy fleet
    updateCannons(delta, elapsedTime);
    updateSplashes(delta, elapsedTime);
    world.update(delta, elapsedTime, ship.position, ship.dimensions.beam);
    dockyard.update(elapsedTime, ship.position);

    // Complete Tutorial automatically when player sails inside golden Harbor Dock ring
    if (gameState.state.mode === 'tutorial' && gameState.state.inSafeZone && !gameState.state.transitioning) {
      gameState.enterMainWorld('complete');
    }

    enemies.update(delta, elapsedTime, camera, ship, respawnAtHarbor);

    controls.update();

    const motion = ship.getMotionState();
    const lanternPositions = ship.getLanternWorldPositions();
    const lanternColors = ship.getLanternColors();

    storm.update(elapsedTime, delta, camera, motion.position, lanternPositions, motion.speed);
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
      lanternFlicker,
      lanternColors
    );

    // ── Sync Minimal Naval HUD ──
    const hud = getCannonHUDState();
    if (ammoLabel && reloadFill) {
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

    if (shipNameLabel) shipNameLabel.textContent = gameState.state.currentShipDef.name;
    if (hpFill && hpText) {
      const hpFrac = Math.max(0, Math.min(1, gameState.state.hp / Math.max(1, gameState.state.maxHp)));
      hpFill.style.width = `${(hpFrac * 100).toFixed(1)}%`;
      hpFill.classList.toggle('is-mid', hpFrac <= 0.55 && hpFrac > 0.25);
      hpFill.classList.toggle('is-low', hpFrac <= 0.25);
      hpText.textContent = `${Math.round(gameState.state.hp)}/${gameState.state.maxHp}`;
    }
    if (goldCount) goldCount.textContent = gameState.state.gold.toLocaleString();
    if (killsCount) killsCount.textContent = String(gameState.state.kills);
    if (zoneBadge) {
      zoneBadge.textContent = gameState.state.inSafeZone ? 'SAFE HARBOR' : 'OPEN SEA';
      zoneBadge.classList.toggle('is-safe', gameState.state.inSafeZone);
    }

    if (tutorialCard && gameState.state.mode === 'tutorial') {
      if (tutStepSail) tutStepSail.classList.toggle('is-done', gameState.state.tutorial.stepSailDone);
      if (tutStepFire) tutStepFire.classList.toggle('is-done', gameState.state.tutorial.stepFireDone);
      if (tutStepDock) tutStepDock.classList.toggle('is-done', gameState.state.tutorial.stepDockDone);
    }

    if (toastBanner) {
      if (gameState.state.toastTimer > 0 && gameState.state.toastText) {
        toastBanner.hidden = false;
        toastBanner.textContent = gameState.state.toastText;
        toastBanner.className = `tone-${gameState.state.toastTone}`;
      } else {
        toastBanner.hidden = true;
      }
    }

    if (hitMarker && gameState.state.hitMarkerTimer <= 0) {
      hitMarker.hidden = true;
    }

    drawStormCompass(ship.position, camera, enemies);

    postProcessing.render();

    if (!firstFrameRendered) {
      firstFrameRendered = true;
      loadingOverlay.classList.add('is-hidden');
    }
  });
}

init().catch((err) => {
  console.error('Failed to initialize Stormy Voyage:', err);
  showError(`Failed to initialize scene: ${err?.message || err}`);
});
