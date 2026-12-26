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
import { createTargeting } from './targeting.js';
import { initInput, isHeld, onAction, blurActiveElement } from './input.js';
import { createGameState, PLAYER_SHIPS, HARBOR_DOCK_POS } from './gameState.js';

const SVG_NS = 'http://www.w3.org/2000/svg';
// Matches upgraded 174px medallion SVG geometry (r=74 outer, r=59.5 inner)
const HP_ARC_CIRCUMFERENCE = 464.96; // 2 * PI * 74
const HP_ARC_SWEEP = 348.72; // 270 deg
const FURY_ARC_CIRCUMFERENCE = 373.85; // 2 * PI * 59.5
const FURY_ARC_SWEEP = 280.39; // 270 deg
const RELOAD_ARC_LENGTH = 126; // M 42 142 A 74 74 0 0 1 42 32
const MAX_COMPASS_BLIPS = 14;

const canvas = document.getElementById('scene-canvas');
const loadingOverlay = document.getElementById('loading-overlay');
const loadingLabel = document.getElementById('loading-label');
const errorBanner = document.getElementById('error-banner');

// Bottom-center 3D-beveled medallion & astrolabe compass
const hpArcRing = document.getElementById('hp-arc-ring');
const furyArcRing = document.getElementById('fury-arc-ring');
const astrolabeDial = document.getElementById('astrolabe-dial');
const harborNeedleGroup = document.getElementById('harbor-needle-group');
const compassEnemyBlips = document.getElementById('compass-enemy-blips');
const medallionHpReadout = document.getElementById('medallion-hp-readout');
const shipNameLabel = document.getElementById('ship-name-label');
const goldCount = document.getElementById('gold-count');
const killsCount = document.getElementById('kills-count');
const zoneBadge = document.getElementById('zone-badge');

// Bottom-right carved mahogany & brass helm + broadside reload arcs + ammo toggle
const portReloadArc = document.getElementById('port-reload-arc');
const starboardReloadArc = document.getElementById('starboard-reload-arc');
const helmWheelHit = document.getElementById('helm-wheel-hit');
const helmWheelSvg = document.getElementById('helm-wheel-svg');
const ammoEmblemBtn = document.getElementById('ammo-emblem-btn');
const ammoSubLabel = document.getElementById('ammo-sub-label');
const camLabel = document.getElementById('cam-label');

// Tutorial, toast & hit marker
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

// Pre-allocate pooled SVG circles for enemy blips (zero per-frame DOM creation / GC)
const enemyBlipPool = [];
if (compassEnemyBlips) {
  for (let i = 0; i < MAX_COMPASS_BLIPS; i++) {
    const circle = document.createElementNS(SVG_NS, 'circle');
    circle.setAttribute('r', '2.8');
    circle.setAttribute('cx', '87');
    circle.setAttribute('cy', '87');
    circle.setAttribute('fill', '#ff473a');
    circle.style.display = 'none';
    compassEnemyBlips.appendChild(circle);
    enemyBlipPool.push(circle);
  }
}

async function init() {
  initInput();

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

  let loadingDismissed = false;
  const dismissLoading = () => {
    if (loadingDismissed) return;
    loadingDismissed = true;
    loadingOverlay.classList.add('is-hidden');
  };

  // Generous 45s safety-net failsafe ONLY if something completely stalls — never hide the loader
  // prematurely over an empty canvas while islands are actively streaming!
  const startupFailsafeTimer = setTimeout(() => {
    console.warn('[startup] 45s failsafe triggered — revealing scene while background assets finish.');
    dismissLoading();
  }, 45000);

  // 1. Storm Sky, Ocean, Starter Ship (/ship.glb), Storm Audio & Cannons
  setLoadingLabel('LOADING STORM SKY...');
  const env = await setupEnvironment(scene);

  setLoadingLabel('SCULPTING OCEAN...');
  const ocean = createOcean(env.sunDirection);
  scene.add(ocean.mesh);

  setLoadingLabel('MOORING STARTER SHIP...');
  const ship = await loadShip(scene, { x: 0, z: 0, heading: Math.PI });
  const storm = createStorm(scene, env);
  const cannons = initCannons(scene, ship, camera, controls, storm.audioCtx, storm.masterCompressor);
  const postProcessing = createPostProcessing(renderer, scene, camera);

  // Interactive click/drag steering on the bottom-right Carved Mahogany & Brass Ship's Helm
  let wheelDragging = false;
  let wheelDragPointerId = null;
  let wheelDragStartX = 0;
  const stopWheelDrag = () => {
    wheelDragging = false;
    wheelDragPointerId = null;
    ship.setManualSteer(0);
  };
  if (helmWheelHit) {
    helmWheelHit.addEventListener('pointerdown', (e) => {
      if (e.target.closest('#ammo-emblem-btn') || gameState.state.shipyardOpen) return;
      wheelDragging = true;
      wheelDragPointerId = e.pointerId;
      wheelDragStartX = e.clientX;
      try {
        helmWheelHit.setPointerCapture(e.pointerId);
      } catch {
        // Ignore if pointer capture is unavailable
      }
    });
    helmWheelHit.addEventListener('pointermove', (e) => {
      if (!wheelDragging || e.pointerId !== wheelDragPointerId) return;
      const dx = e.clientX - wheelDragStartX;
      ship.setManualSteer(THREE.MathUtils.clamp(-dx / 55, -1, 1));
    });
    helmWheelHit.addEventListener('pointerup', stopWheelDrag);
    helmWheelHit.addEventListener('pointercancel', stopWheelDrag);
  }
  window.addEventListener('blur', stopWheelDrag);

  // Clickable central Ammo Emblem toggling Iron Shot vs Heated Ember Shot (synced with H)
  if (ammoEmblemBtn) {
    ammoEmblemBtn.addEventListener('click', (e) => {
      e.stopPropagation();
      blurActiveElement();
      if (gameState.state.shipyardOpen) return;
      cannons.toggleAmmo();
    });
  }

  // 2. Archipelago Islands, Harbor Pier, Foliage & Interactive Sea Props
  setLoadingLabel('RAISING HARBOR ISLANDS...');
  const world = await createWorld(scene, gameState, {
    audioCtx: storm.audioCtx,
    masterCompressor: storm.masterCompressor,
    onProgress: (label) => setLoadingLabel(label),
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

  // 3. Stream 4-Tier Enemy Warship Fleet cleanly without blocking first frame!
  let enemies = null;
  const enemiesProxy = {
    toggleTargetLock: (p) => (enemies ? enemies.toggleTargetLock(p) : null),
    clearTargetLock: () => (enemies ? enemies.clearTargetLock() : false),
    getActiveEnemyBarInfo: (p) => (enemies ? enemies.getActiveEnemyBarInfo(p) : null),
    getReticleEnemies: (p) => (enemies ? enemies.getReticleEnemies(p) : []),
    getRadarBlips: () => (enemies ? enemies.getRadarBlips() : []),
    applySplashDamage: (bp, r, d, t) => (enemies ? enemies.applySplashDamage(bp, r, d, t) : undefined),
    checkProjectileHit: (proj, t, d) => (enemies ? enemies.checkProjectileHit(proj, t, d) : false),
  };

  setLoadingLabel('MOORING FLEET...');
  createEnemies(scene, gameState, world, {
    onImpactBurst: (pos, scale) => cannons.spawnExternalBurst(pos, scale, 0, false),
    onExplosion: (pos, scale) => cannons.spawnExternalBurst(pos, scale, 0, true),
    onEnemyFire: (pos, pan) => cannons.spawnExternalBurst(pos, 0.72, pan, true),
  })
    .then((fleet) => {
      enemies = fleet;
    })
    .catch((err) => {
      console.warn('[startup] Enemy fleet failed to initialize:', err?.message || err);
    });

  // 4. Dock-Only 6-Ship Shipyard Carousel ([B]) — register before targeting so Escape closes modal first
  const dockyard = createDockyard(gameState, ship, {
    setCannonsLocked: (locked) => cannons.setLocked(locked),
  });

  // 5. Dual-Layer AAA Enemy Boss Bar (delayed ghost drain) + 3D-Projected Reticles
  const targeting = createTargeting(enemiesProxy, gameState, () => ship.position);

  // Keep cannons synced whenever player swaps ships at the Harbor Dock
  ship.setOnSwapCallback((updatedShip, muzzleData) => {
    cannons.rebindShipCannons(updatedShip, muzzleData);
  });

  // Connect player cannonball hits -> powder barrels, enemy ships, rocks & jungle trees
  cannons.setCombatHooks({
    onVolleyFired: () => gameState.recordTutorialVolley(),
    onProjectileHitCheck: (proj, elapsed) => {
      if (world.checkBarrelHit(proj, elapsed, (blastPos, rad, dmg) => enemiesProxy.applySplashDamage(blastPos, rad, dmg, elapsed))) {
        return true;
      }
      if (enemiesProxy.checkProjectileHit(proj, elapsed, proj.damage || 60)) {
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
      ship.teleportTo(HARBOR_DOCK_POS.x, HARBOR_DOCK_POS.z + 18, 0);
      controls.target.set(ship.position.x, ship.position.y + 6.5, ship.position.z);
      camera.position.copy(controls.target).add(relCamOffset);
      prevShipPos.copy(ship.position);
    }

    await ship.swapToShip(schooner);
    gameState.setActiveShip(schooner, true);
    if (tutorialCard) tutorialCard.hidden = true;
  });

  // Skip Tutorial button & unified Tab action (via src/input.js)
  if (skipTutorialBtn) {
    skipTutorialBtn.addEventListener('click', () => {
      blurActiveElement();
      gameState.enterMainWorld('skip');
    });
  }
  onAction('skipTutorial', () => {
    if (gameState.state.mode === 'tutorial') {
      gameState.enterMainWorld('skip');
      return true;
    }
    return false;
  });

  // Hit marker listener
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

  // Cache last written HUD text values to eliminate redundant DOM mutations per frame
  const hudCache = {
    hpReadout: '',
    shipName: '',
    gold: '',
    kills: '',
    zone: '',
    ammo: '',
    cam: '',
    toastText: '',
    toastClass: '',
    toastHidden: true,
  };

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

    // Smooth keyboard zoom (+/-) read cleanly from centralized input router
    const zoomInHeld = isHeld('Equal', 'NumpadAdd');
    const zoomOutHeld = isHeld('Minus', 'NumpadSubtract');
    if (!gameState.state.shipyardOpen && (zoomInHeld || zoomOutHeld)) {
      zoomOffset.subVectors(camera.position, controls.target);
      const dist = zoomOffset.length();
      const zoomDir = (zoomOutHeld ? 1 : 0) - (zoomInHeld ? 1 : 0);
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

    if (enemies) enemies.update(delta, elapsedTime, camera, ship, respawnAtHarbor);
    controls.update();

    // Update Top-Center AAA Enemy Boss Bar (with delayed ghost drain) + 3D-Projected Reticles
    targeting.update(delta, camera, ship.position);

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

    // ── Sync 3D-Shaded Bottom Medallion, Astrolabe Compass & Carved Oak Helm ──
    const shipPos = motion.position;
    const shipBearing = Math.atan2(motion.forward.x, -motion.forward.z);

    const hpFrac = Math.max(0, Math.min(1, gameState.state.hp / Math.max(1, gameState.state.maxHp)));
    if (hpArcRing) {
      const hpOffset = HP_ARC_CIRCUMFERENCE - HP_ARC_SWEEP * hpFrac;
      hpArcRing.style.strokeDashoffset = hpOffset.toFixed(2);
      hpArcRing.classList.toggle('is-low', hpFrac < 0.35);
    }

    const furyFrac = Math.max(0, Math.min(1, (gameState.state.stormFury || 0) / 100));
    if (furyArcRing) {
      const furyOffset = FURY_ARC_CIRCUMFERENCE - FURY_ARC_SWEEP * furyFrac;
      furyArcRing.style.strokeDashoffset = furyOffset.toFixed(2);
    }

    if (astrolabeDial) {
      const dialDeg = (-shipBearing * 180) / Math.PI;
      astrolabeDial.setAttribute('transform', `rotate(${dialDeg.toFixed(1)} 87 87)`);
    }

    if (harborNeedleGroup) {
      const hDx = HARBOR_DOCK_POS.x - shipPos.x;
      const hDz = HARBOR_DOCK_POS.z - shipPos.z;
      const harborBearing = Math.atan2(hDx, -hDz);
      const relHarborDeg = ((harborBearing - shipBearing) * 180) / Math.PI;
      harborNeedleGroup.setAttribute('transform', `rotate(${relHarborDeg.toFixed(1)} 87 87)`);
    }

    if (enemyBlipPool.length > 0) {
      const blips = enemiesProxy.getRadarBlips();
      const count = Math.min(enemyBlipPool.length, blips.length);
      for (let i = 0; i < enemyBlipPool.length; i++) {
        const el = enemyBlipPool[i];
        if (i >= count) {
          if (el.style.display !== 'none') el.style.display = 'none';
          continue;
        }
        const b = blips[i];
        const dx = b.x - shipPos.x;
        const dz = b.z - shipPos.z;
        const dist = Math.hypot(dx, dz);
        const rel = Math.atan2(dx, -dz) - shipBearing;
        const rad = Math.min(41, (dist / 520) * 41);
        const cx = 87 + Math.sin(rel) * rad;
        const cy = 87 - Math.cos(rel) * rad;

        el.style.display = '';
        el.setAttribute('cx', cx.toFixed(1));
        el.setAttribute('cy', cy.toFixed(1));
        el.setAttribute('r', b.isBoss ? '4.2' : b.isLocked ? '3.7' : '2.8');
        el.setAttribute('fill', b.isBoss ? '#ff2919' : '#ff5645');
        if (b.isLocked) {
          el.setAttribute('stroke', '#ffe28a');
          el.setAttribute('stroke-width', '1.5');
        } else if (b.isBoss) {
          el.setAttribute('stroke', '#d4af37');
          el.setAttribute('stroke-width', '1.2');
        } else {
          el.removeAttribute('stroke');
        }
      }
    }

    if (medallionHpReadout) {
      const hpStr = `${Math.round(gameState.state.hp)}/${gameState.state.maxHp}`;
      if (hudCache.hpReadout !== hpStr) {
        hudCache.hpReadout = hpStr;
        medallionHpReadout.textContent = hpStr;
      }
    }
    if (shipNameLabel) {
      const nameStr = gameState.state.currentShipDef.name;
      if (hudCache.shipName !== nameStr) {
        hudCache.shipName = nameStr;
        shipNameLabel.textContent = nameStr;
      }
    }
    if (goldCount) {
      const goldStr = gameState.state.gold.toLocaleString();
      if (hudCache.gold !== goldStr) {
        hudCache.gold = goldStr;
        goldCount.textContent = goldStr;
      }
    }
    if (killsCount) {
      const killsStr = String(gameState.state.kills);
      if (hudCache.kills !== killsStr) {
        hudCache.kills = killsStr;
        killsCount.textContent = killsStr;
      }
    }
    if (zoneBadge) {
      const zStr = gameState.state.inSafeZone ? 'SAFE HARBOR' : 'OPEN SEA';
      if (hudCache.zone !== zStr) {
        hudCache.zone = zStr;
        zoneBadge.textContent = zStr;
        zoneBadge.classList.toggle('is-safe', gameState.state.inSafeZone);
      }
    }

    if (helmWheelSvg) {
      const wheelDeg = -ship.getRudderAngle() * 135;
      helmWheelSvg.style.transform = `rotate(${wheelDeg.toFixed(1)}deg)`;
    }

    const hud = getCannonHUDState();
    if (portReloadArc) {
      portReloadArc.style.strokeDashoffset = (RELOAD_ARC_LENGTH * (1 - hud.portFraction)).toFixed(2);
    }
    if (starboardReloadArc) {
      starboardReloadArc.style.strokeDashoffset = (RELOAD_ARC_LENGTH * (1 - hud.starboardFraction)).toFixed(2);
    }
    if (ammoEmblemBtn && ammoSubLabel) {
      const isHeated = hud.ammo === 'heated';
      const ammoStr = isHeated ? 'HEATED EMBER' : 'IRON SHOT';
      if (hudCache.ammo !== ammoStr) {
        hudCache.ammo = ammoStr;
        ammoSubLabel.textContent = ammoStr;
        ammoSubLabel.classList.toggle('is-heated', isHeated);
        ammoEmblemBtn.classList.toggle('is-heated', isHeated);
      }
    }
    if (camLabel) {
      const camStr = hud.actionCamEnabled ? 'ACTION CAM ON' : 'FREE CAM';
      if (hudCache.cam !== camStr) {
        hudCache.cam = camStr;
        camLabel.textContent = camStr;
        camLabel.classList.toggle('is-off', !hud.actionCamEnabled);
      }
    }

    if (tutorialCard && gameState.state.mode === 'tutorial') {
      if (tutStepSail) tutStepSail.classList.toggle('is-done', gameState.state.tutorial.stepSailDone);
      if (tutStepFire) tutStepFire.classList.toggle('is-done', gameState.state.tutorial.stepFireDone);
      if (tutStepDock) tutStepDock.classList.toggle('is-done', gameState.state.tutorial.stepDockDone);
    }

    if (toastBanner) {
      const showToast = gameState.state.toastTimer > 0 && !!gameState.state.toastText;
      if (showToast) {
        if (hudCache.toastHidden) {
          hudCache.toastHidden = false;
          toastBanner.hidden = false;
        }
        if (hudCache.toastText !== gameState.state.toastText) {
          hudCache.toastText = gameState.state.toastText;
          toastBanner.textContent = gameState.state.toastText;
        }
        const tClass = `tone-${gameState.state.toastTone}`;
        if (hudCache.toastClass !== tClass) {
          hudCache.toastClass = tClass;
          toastBanner.className = tClass;
        }
      } else if (!hudCache.toastHidden) {
        hudCache.toastHidden = true;
        toastBanner.hidden = true;
      }
    }

    if (hitMarker && gameState.state.hitMarkerTimer <= 0) {
      hitMarker.hidden = true;
    }

    postProcessing.render();

    if (!firstFrameRendered) {
      firstFrameRendered = true;
      clearTimeout(startupFailsafeTimer);
      dismissLoading();
    }
  });
}

init().catch((err) => {
  console.error('Failed to initialize Stormy Voyage:', err);
  showError(`Failed to initialize scene: ${err?.message || err}`);
});
