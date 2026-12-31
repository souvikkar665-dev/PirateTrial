import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { setupEnvironment } from './environment.js';
import { createOcean } from './ocean.js';
import { loadShip } from './ship.js';
import { createStorm } from './storm.js';
import { updateSplashes, spawnOceanSplash } from './splash.js';
import { initCannons, updateCannons, getCannonHUDState } from './cannons.js';
import { createPostProcessing } from './postprocessing.js';
import { createWorld } from './world.js';
import { createEnemies } from './enemies.js';
import { createDockyard } from './dockyard.js';
import { createTargeting } from './targeting.js';
import { initInput, isHeld, onAction, blurActiveElement } from './input.js';
import { createGameState, PLAYER_SHIPS, HARBOR_DOCK_POS } from './gameState.js';
import { detectGPUAndProfile } from './gpuProfile.js';
import { createCollisionManager } from './collision.js';
import { updateHullMaskSlot } from './hullMask.js';
import { createSpyglass } from './spyglass.js';
import { createSeaChart, applyPlayerHullSilhouette } from './seaChart.js';
import { createScrollMap } from './scrollMap.js';

const HULL_SVG_W = 260;

const canvas = document.getElementById('scene-canvas');
const loadingOverlay = document.getElementById('loading-overlay');
const loadingLabel = document.getElementById('loading-label');
const errorBanner = document.getElementById('error-banner');

// Zone A: Top-leftmost compact toggleable telemetry & Ocean Lab
const telemetryToggle = document.getElementById('telemetry-toggle');
const telemetryBody = document.getElementById('telemetry-body');
const perfFpsInline = document.getElementById('perf-fps-inline');
const oceanLabToggle = document.getElementById('ocean-lab-toggle');
const oceanLabPanel = document.getElementById('ocean-lab-panel');
const guideToggle = document.getElementById('guide-toggle');
const guidePanel = document.getElementById('tutorial-guide-panel');
const guideDismissBtn = document.getElementById('guide-dismiss-btn');
const guideHeading = document.getElementById('guide-heading');
const guideCloseLabel = document.getElementById('guide-close-label');
const guideFlowNote = document.getElementById('guide-flow-note');
const guideObjectives = document.getElementById('guide-objectives');
const tutStepSail = document.getElementById('tut-step-sail');
const tutStepFire = document.getElementById('tut-step-fire');
const tutStepDock = document.getElementById('tut-step-dock');
const goldCount = document.getElementById('gold-count');
const killsCount = document.getElementById('kills-count');

// Zone D: Bottom-left frameless player-only full-rigged ship silhouette HP drain gauge
const playerHullGauge = document.getElementById('player-hull-gauge');
const hullFillRect = document.getElementById('hull-fill-rect');
const hullSeamLine = document.getElementById('hull-seam-line');
const playerHpText = document.getElementById('player-hp-text');
const shipNameLabel = document.getElementById('ship-name-label');

// Zone E & Side-by-Side Action Banks
const helmWheelHit = document.getElementById('helm-wheel-hit');
const helmWheelImg = document.getElementById('helm-wheel-img');
const actionBtnPort = document.getElementById('action-btn-port');
const actionBtnVolley = document.getElementById('action-btn-volley');
const actionBtnBow = document.getElementById('action-btn-bow');
const actionBtnLock = document.getElementById('action-btn-lock');
const actionBtnStbd = document.getElementById('action-btn-stbd');
const actionBtnIron = document.getElementById('action-btn-iron');
const actionBtnHeated = document.getElementById('action-btn-heated');
const actionBtnSpyglass = document.getElementById('action-btn-spyglass');
const cdPort = document.getElementById('cd-port');
const cdStbd = document.getElementById('cd-stbd');
const cdBow = document.getElementById('cd-bow');

// Toasts & hit marker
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

// Guard every external HUD PNG load with clean non-crashing fallbacks
document.querySelectorAll('img[src^="./ui/"]').forEach((img) => {
  img.addEventListener('error', () => {
    console.warn('[hud] Missing UI asset:', img.getAttribute('src'));
    img.dataset.missing = '1';
    img.style.opacity = '0.18';
  }, { once: true });
});

let _bgmAudio = null;
function startBackgroundMusic() {
  if (_bgmAudio) return _bgmAudio;
  const audio = new Audio('./music/pirate-background.mp3');
  audio.loop = true;
  audio.volume = 1.0;
  audio.preload = 'auto';
  _bgmAudio = audio;

  const unlockEvents = ['pointerdown', 'click', 'touchstart', 'keydown'];
  let unlockAttached = false;
  const removeUnlockListeners = () => {
    if (!unlockAttached) return;
    unlockAttached = false;
    for (const ev of unlockEvents) {
      window.removeEventListener(ev, tryStart, true);
    }
  };
  const tryStart = () => {
    if (!audio.paused) {
      removeUnlockListeners();
      return;
    }
    const p = audio.play();
    if (p && typeof p.then === 'function') {
      p.then(() => removeUnlockListeners()).catch(() => {
        if (!unlockAttached) {
          unlockAttached = true;
          for (const ev of unlockEvents) {
            window.addEventListener(ev, tryStart, { capture: true, passive: true });
          }
        }
      });
    } else if (!audio.paused) {
      removeUnlockListeners();
    }
  };

  tryStart();
  return audio;
}

async function init() {
  startBackgroundMusic();
  initInput();
  const gpuProfile = await detectGPUAndProfile();

  const renderer = new THREE.WebGPURenderer({
    canvas,
    antialias: true,
    powerPreference: 'high-performance',
  });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 1.3));
  renderer.setSize(window.innerWidth, window.innerHeight);
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.08;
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

  setLoadingLabel('SCULPTING FFT OCEAN...');
  const ocean = createOcean(env.sunDirection, {
    env,
    resolution: 256,
    optimized: gpuProfile.isOptimized(),
  });
  scene.add(ocean.mesh);
  await ocean.warmup(renderer, 0);

  setLoadingLabel('MOORING STARTER SHIP...');
  const ship = await loadShip(scene, { x: 0, z: 0, heading: Math.PI });
  const storm = createStorm(scene, env);
  const cannons = initCannons(scene, ship, camera, controls, storm.audioCtx, storm.masterCompressor);
  cannons.setOptimized(gpuProfile.isOptimized());
  const postProcessing = createPostProcessing(renderer, scene, camera);
  const spyglass = createSpyglass(camera, controls, postProcessing, gameState);

  // Zone A: Bind top-leftmost toggleable Telemetry & Ocean Lab controls (zero backdrop-filter)
  const perfFpsEl = document.getElementById('perf-fps-readout');
  const perfGpuEl = document.getElementById('perf-gpu-label');
  const perfProfileEl = document.getElementById('perf-profile-badge');
  const syncQualityUI = () => {
    const info = gpuProfile.getGPUInfo();
    const mode = gpuProfile.getMode();
    const active = gpuProfile.getActiveProfile().toUpperCase();
    const autoNote = gpuProfile.getAutoDowngraded() ? ' (AUTO)' : '';
    if (perfGpuEl) {
      perfGpuEl.textContent = info.name;
      perfGpuEl.title = `${info.name} (${info.source})`;
    }
    if (perfProfileEl) {
      perfProfileEl.textContent = `${active}${autoNote}`;
      perfProfileEl.classList.toggle('is-opt', active === 'OPTIMIZED');
    }
    document.querySelectorAll('#telemetry-body .ph-btn').forEach((b) => {
      b.classList.toggle('is-active', b.dataset.mode === mode);
    });
  };
  document.querySelectorAll('#telemetry-body .ph-btn').forEach((btn) => {
    btn.addEventListener('click', (e) => {
      e.stopPropagation();
      blurActiveElement();
      gpuProfile.setMode(btn.dataset.mode);
    });
  });
  if (telemetryToggle && telemetryBody) {
    telemetryToggle.addEventListener('click', (e) => {
      e.stopPropagation();
      blurActiveElement();
      const willOpen = telemetryBody.hidden;
      telemetryBody.hidden = !willOpen;
      telemetryToggle.classList.toggle('is-open', willOpen);
      if (willOpen && oceanLabPanel) {
        oceanLabPanel.hidden = true;
        oceanLabToggle?.classList.remove('is-open');
      }
      if (willOpen && guidePanel && !guidePanel.hidden) {
        guidePanel.hidden = true;
        guideToggle?.classList.remove('is-open');
      }
    });
  }
  const syncGuideModeUI = () => {
    const isTut = gameState.state.mode === 'tutorial';
    if (guideHeading) guideHeading.textContent = isTut ? 'Storm Trial & Helm Guide' : 'Ship Orders & Keybind Ledger';
    if (guideCloseLabel) guideCloseLabel.textContent = isTut ? 'Skip' : 'Close';
    if (guideObjectives) guideObjectives.hidden = !isTut;
    if (guideFlowNote) {
      guideFlowNote.innerHTML = isTut
        ? 'Complete the 3 trial orders below, or press <kbd>TAB</kbd> to skip straight to Open World. Toggle anytime with <em>Guide</em>.'
        : 'Press <em>Guide</em> in the top-left bar to hide or re-open this keybind ledger anytime during battle.';
    }
  };
  if (guideToggle && guidePanel) {
    guideToggle.classList.toggle('is-open', !guidePanel.hidden);
    guideToggle.addEventListener('click', (e) => {
      e.stopPropagation();
      blurActiveElement();
      const willOpen = guidePanel.hidden;
      guidePanel.hidden = !willOpen;
      guideToggle.classList.toggle('is-open', willOpen);
      if (willOpen) {
        if (telemetryBody) { telemetryBody.hidden = true; telemetryToggle?.classList.remove('is-open'); }
        if (oceanLabPanel) { oceanLabPanel.hidden = true; oceanLabToggle?.classList.remove('is-open'); }
      }
    });
  }
  guideDismissBtn?.addEventListener('click', (e) => {
    e.stopPropagation();
    blurActiveElement();
    if (gameState.state.mode === 'tutorial') {
      gameState.enterMainWorld('skip');
    } else if (guidePanel) {
      guidePanel.hidden = true;
      guideToggle?.classList.remove('is-open');
    }
  });
  syncGuideModeUI();
  syncQualityUI();

  gpuProfile.onProfileChange(async () => {
    const opt = gpuProfile.isOptimized();
    ocean.setOptimized(opt);
    cannons.setOptimized(opt);
    syncQualityUI();
    if (opt && renderer.compileAsync) {
      try {
        await renderer.compileAsync(scene, camera);
      } catch {
        // Non-fatal precompile fallback
      }
    }
  });

  if (oceanLabToggle && oceanLabPanel) {
    oceanLabToggle.addEventListener('click', (e) => {
      e.stopPropagation();
      blurActiveElement();
      const willOpen = oceanLabPanel.hidden;
      oceanLabPanel.hidden = !willOpen;
      oceanLabToggle.classList.toggle('is-open', willOpen);
      if (willOpen && telemetryBody) {
        telemetryBody.hidden = true;
        telemetryToggle?.classList.remove('is-open');
      }
      if (willOpen && guidePanel && !guidePanel.hidden) {
        guidePanel.hidden = true;
        guideToggle?.classList.remove('is-open');
      }
    });

    const p = ocean.getParams();
    const specs = [
      { key: 'windSpeed', label: 'Wind m/s', min: 5, max: 35, step: 0.5, val: p.windSpeed, fmt: (v) => v.toFixed(0) },
      { key: 'waveHeight', label: 'Height', min: 0.3, max: 2.2, step: 0.05, val: p.waveHeight, fmt: (v) => v.toFixed(2) },
      { key: 'choppiness', label: 'Chop', min: 0.0, max: 1.4, step: 0.05, val: p.choppiness, fmt: (v) => v.toFixed(2) },
      { key: 'roughness', label: 'Rough', min: 0.05, max: 0.35, step: 0.01, val: p.roughness, fmt: (v) => v.toFixed(2) },
      { key: 'foam', label: 'Foam', min: 0.0, max: 2.0, step: 0.05, val: p.foam, fmt: (v) => v.toFixed(2) },
      { key: 'exposure', label: 'Exposure', min: 0.5, max: 1.8, step: 0.02, val: renderer.toneMappingExposure, fmt: (v) => v.toFixed(2) },
      { key: 'haze', label: 'Haze', min: 0.2, max: 2.5, step: 0.05, val: p.haze, fmt: (v) => v.toFixed(2) },
    ];
    for (const s of specs) {
      const row = document.createElement('div');
      row.className = 'ol-row';
      row.innerHTML = `<span>${s.label}</span><input type="range" tabindex="-1" min="${s.min}" max="${s.max}" step="${s.step}" value="${s.val}"><span class="ol-val">${s.fmt(s.val)}</span>`;
      const input = row.querySelector('input');
      const valEl = row.querySelector('.ol-val');
      input.addEventListener('input', () => {
        const num = parseFloat(input.value);
        valEl.textContent = s.fmt(num);
        if (s.key === 'exposure') postProcessing.setExposure(num);
        else ocean.setParams({ [s.key]: num });
      });
      oceanLabPanel.appendChild(row);
    }

    const qRow = document.createElement('div');
    qRow.className = 'ol-fft-row';
    qRow.innerHTML = `<span>FFT Size</span><div><button class="ol-qbtn is-active" data-n="256" type="button" tabindex="-1">256</button> <button class="ol-qbtn" data-n="128" type="button" tabindex="-1">128</button></div>`;
    qRow.querySelectorAll('.ol-qbtn').forEach((btn) => {
      btn.addEventListener('click', async () => {
        blurActiveElement();
        const sz = parseInt(btn.dataset.n, 10);
        qRow.querySelectorAll('.ol-qbtn').forEach((b) => b.classList.toggle('is-active', b === btn));
        await ocean.setFFTResolution(sz, renderer);
      });
    });
    oceanLabPanel.appendChild(qRow);
  }

  // Interactive click/drag rudder steering on bottom-center dark oak & brass steering wheel PNG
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
      if (gameState.state.shipyardOpen) return;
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

  // Side-by-side action bank click bindings + KeyI (Iron Shot) selector
  const selectAmmo = (targetAmmo) => {
    if (gameState.state.shipyardOpen) return;
    if (getCannonHUDState().ammo !== targetAmmo) {
      cannons.toggleAmmo();
    }
  };
  actionBtnPort?.addEventListener('click', (e) => { e.stopPropagation(); blurActiveElement(); if (!gameState.state.shipyardOpen) cannons.firePort(); });
  actionBtnVolley?.addEventListener('click', (e) => { e.stopPropagation(); blurActiveElement(); if (!gameState.state.shipyardOpen) cannons.fireDoubleBroadside(); });
  actionBtnBow?.addEventListener('click', (e) => { e.stopPropagation(); blurActiveElement(); if (!gameState.state.shipyardOpen) cannons.fireBow(); });
  actionBtnStbd?.addEventListener('click', (e) => { e.stopPropagation(); blurActiveElement(); if (!gameState.state.shipyardOpen) cannons.fireStarboard(); });
  actionBtnIron?.addEventListener('click', (e) => { e.stopPropagation(); blurActiveElement(); selectAmmo('iron'); });
  actionBtnHeated?.addEventListener('click', (e) => { e.stopPropagation(); blurActiveElement(); selectAmmo('heated'); });
  actionBtnSpyglass?.addEventListener('click', (e) => { e.stopPropagation(); blurActiveElement(); spyglass.toggle(); });
  window.addEventListener('keydown', (e) => {
    if (e.code !== 'KeyI' || e.repeat) return;
    const tag = e.target?.tagName;
    if (tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || e.target?.isContentEditable) return;
    selectAmmo('iron');
  });

  // Apply initial player-only ship hull silhouette
  applyPlayerHullSilhouette(gameState.state.currentShipDef.id);

  // 2. Archipelago Islands, Harbor Pier, Foliage & Interactive Sea Props
  setLoadingLabel('RAISING HARBOR ISLANDS...');
  const world = await createWorld(scene, gameState, {
    audioCtx: storm.audioCtx,
    masterCompressor: storm.masterCompressor,
    onProgress: (label) => setLoadingLabel(label),
    onBarrelExplosion: (pos) => cannons.spawnExternalBurst(pos, 1.85, 0, true),
  });
  ship.setCollisionResolver(null);
  ocean.setObstacles(world.getOceanObstacles());
  ocean.setHarborLamps(world.getHarborLampPositions());
  if (ocean.setSkullIslandHooks && world.getSkullIslandOceanHooks) {
    ocean.setSkullIslandHooks(world.getSkullIslandOceanHooks());
  }
  const seaChart = createSeaChart(
    world.landGrid,
    HARBOR_DOCK_POS,
    world.getMapMarkers ? () => world.getMapMarkers() : null
  );
  let scrollMap = null;
  // Register Escape priority for 3D scroll map & expanded sea chart BEFORE targeting clears target lock
  onAction('escape', () => {
    if (scrollMap?.isOpen?.()) {
      scrollMap.close();
      return true;
    }
    if (seaChart.isOpen && seaChart.isOpen()) {
      seaChart.close();
      return true;
    }
    return false;
  });

  // Solid capsule-vs-land + capsule-vs-capsule collision manager with brief camera shake,
  // sound, splash, splinters, and 1.5 s per-pair damage cooldown.
  let shakeIntensity = 0;
  const _shakeOffset = new THREE.Vector3();
  const _impactVec = new THREE.Vector3();
  const _splashVec = new THREE.Vector3();
  const triggerImpactFeedback = (impactPos, impactSpeed, includeShake = false) => {
    _impactVec.set(impactPos.x, impactPos.y, impactPos.z);
    cannons.spawnDebrisBurst(_impactVec, 'wood');
    _splashVec.set(impactPos.x, ocean.sampleHeight(impactPos.x, impactPos.z), impactPos.z);
    spawnOceanSplash(scene, _splashVec, Math.min(1.15, 0.45 + impactSpeed * 0.04), 0xd8ecff);
    storm.playRockCrunch(impactSpeed);
    if (includeShake) {
      shakeIntensity = Math.min(1.15, Math.max(shakeIntensity, impactSpeed * 0.052));
    }
  };

  const collisionManager = createCollisionManager(world.landGrid, {
    onShipLandImpact(shipObj, impactSpeed, dmg, impactPos, nx, nz) {
      const isPlayer = shipObj.id === 'player';
      triggerImpactFeedback(impactPos, impactSpeed, isPlayer);
      if (isPlayer) {
        ship.applyRecoilImpulse((nx * shipObj.forward.z - nz * shipObj.forward.x) * Math.min(0.22, impactSpeed * 0.025), -0.06);
        if (dmg > 0 && !gameState.state.inSafeZone) {
          const dead = gameState.damagePlayer(dmg, elapsedTime, 0.0);
          gameState.showToast(`Hull struck rocks! -${dmg} HP`, 'warn', 2.0);
          if (dead) respawnAtHarbor();
        } else if (impactSpeed > 4.0) {
          gameState.showToast('Watch the jagged rocks!', 'warn', 1.8);
        }
      } else if (dmg > 0 && enemies) {
        _impactVec.set(impactPos.x, impactPos.y, impactPos.z);
        enemies.applyCollisionDamage(shipObj, dmg, _impactVec, elapsedTime);
      }
    },
    onShipShipImpact(a, b, closingSpeed, dmgA, dmgB, impactPos, nx, nz) {
      const involvesPlayer = a.id === 'player' || b.id === 'player';
      triggerImpactFeedback(impactPos, closingSpeed, involvesPlayer);
      if (involvesPlayer) {
        const playerObj = a.id === 'player' ? a : b;
        const otherObj = a.id === 'player' ? b : a;
        const pDmg = a.id === 'player' ? dmgA : dmgB;
        const eDmg = a.id === 'player' ? dmgB : dmgA;
        const sign = a.id === 'player' ? 1 : -1;
        ship.applyRecoilImpulse(sign * (nx * playerObj.forward.z - nz * playerObj.forward.x) * Math.min(0.24, closingSpeed * 0.025), -0.07);
        if (pDmg > 0 && !gameState.state.inSafeZone) {
          const dead = gameState.damagePlayer(pDmg, elapsedTime, 0.0);
          gameState.showToast(`Ship collision! -${pDmg} HP`, 'warn', 2.0);
          if (dead) respawnAtHarbor();
        }
        if (eDmg > 0 && enemies) {
          _impactVec.set(impactPos.x, impactPos.y, impactPos.z);
          enemies.applyCollisionDamage(otherObj, eDmg, _impactVec, elapsedTime);
        }
      } else if (enemies) {
        _impactVec.set(impactPos.x, impactPos.y, impactPos.z);
        if (dmgA > 0) enemies.applyCollisionDamage(a, dmgA, _impactVec, elapsedTime);
        if (dmgB > 0) enemies.applyCollisionDamage(b, dmgB, _impactVec, elapsedTime);
      }
    },
  });

  const playerColAdapter = {
    id: 'player',
    get position() { return ship.position; },
    get forward() { return ship.getMotionState().forward; },
    get velocity() { return ship.getMotionState().velocity; },
    get speed() { return ship.getSpeed(); },
    set speed(v) { ship.setSpeed(v); },
    get maxSpeed() { return ship.shipDef.maxSpeed ?? 13.5; },
    get maxHp() { return gameState.state.maxHp; },
    get mass() { return gameState.state.maxHp; },
    get capsule() { return ship.capsule; },
    get beam() { return ship.dimensions.beam; },
    get length() { return ship.dimensions.length; },
  };

  // Precompile scene & ocean shaders in OPTIMIZED profile to eliminate first-frame/combat stutters
  if (gpuProfile.isOptimized() && renderer.compileAsync) {
    setLoadingLabel('PRECOMPILING SHADERS...');
    try {
      await renderer.compileAsync(scene, camera);
    } catch (err) {
      console.warn('[gpuProfile] compileAsync skipped:', err?.message || err);
    }
  }

  // 3. Stream 4-Tier Enemy Warship Fleet cleanly without blocking first frame!
  let enemies = null;
  const enemiesProxy = {
    toggleTargetLock: (p) => (enemies ? enemies.toggleTargetLock(p) : null),
    clearTargetLock: () => (enemies ? enemies.clearTargetLock() : false),
    getLockedEnemy: () => (enemies ? enemies.getLockedEnemy() : null),
    getActiveEnemyBarInfo: (p) => (enemies ? enemies.getActiveEnemyBarInfo(p) : null),
    getReticleEnemies: (p) => (enemies ? enemies.getReticleEnemies(p) : []),
    getRadarBlips: () => (enemies ? enemies.getRadarBlips() : []),
    getEnemiesList: () => (enemies ? enemies.enemies : null),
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

  actionBtnLock?.addEventListener('click', (e) => {
    e.stopPropagation();
    blurActiveElement();
    if (gameState.state.shipyardOpen) return;
    const t = enemiesProxy.toggleTargetLock(ship.position);
    if (t) {
      const dist = Math.round(Math.hypot(t.pivot.position.x - ship.position.x, t.pivot.position.z - ship.position.z));
      gameState.showToast(`Locked: ${t.def.name} (${dist}m)`, 'gold', 2.2);
    } else {
      gameState.showToast('Target Unlocked', 'info', 1.6);
    }
  });

  // Keep cannons & player hull silhouette synced whenever player swaps ships
  ship.setOnSwapCallback((updatedShip, muzzleData) => {
    cannons.rebindShipCannons(updatedShip, muzzleData);
    applyPlayerHullSilhouette(updatedShip.shipDef?.id || gameState.state.currentShipDef.id);
  });

  // Connect player cannonball hits + live target-lock reference -> powder barrels, enemy ships, rocks & trees
  let lastOutOfRangeToast = -99;
  cannons.setCombatHooks({
    onVolleyFired: () => gameState.recordTutorialVolley(),
    getHeatedBonus: () => gameState.getHeatedShotBonus(),
    getLockedTarget: () => enemiesProxy.getLockedEnemy(),
    clearLockedTarget: () => enemiesProxy.clearTargetLock(),
    onOutOfRange: (rangeM) => {
      if (elapsedTime - lastOutOfRangeToast > 2.0) {
        lastOutOfRangeToast = elapsedTime;
        gameState.showToast(`Target out of range (${rangeM}m) — firing max arc`, 'warn', 1.8);
      }
    },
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
    applyPlayerHullSilhouette(schooner.id);
    if (guidePanel) {
      guidePanel.hidden = true;
      guideToggle?.classList.remove('is-open');
    }
    syncGuideModeUI();
  });

  // Unified Tab action remains functional silently (zero on-screen Tab prompt)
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

  // 3D Pirate Scroll World Map (lazy-loads extracted 1K JPG PBR sets on first open; zero boot hit!)
  scrollMap = createScrollMap({
    scene,
    camera,
    world,
    ocean,
    ship,
    enemiesProxy,
    gameState,
    audioCtx: storm.audioCtx,
    masterCompressor: storm.masterCompressor,
    getAudioState: () => ({ muted: false, volume: 1.0 }),
    setOrbitEnabled: (flag) => { controls.enabled = !!flag; },
    setCannonsLocked: (locked) => cannons.setLocked(locked),
    onTravel: (x, z, heading, toastMsg) => {
      const relOffset = camera.position.clone().sub(controls.target);
      ship.teleportTo(x, z, heading);
      controls.target.set(ship.position.x, ship.position.y + 6.5, ship.position.z);
      camera.position.copy(controls.target).add(relOffset);
      prevShipPos.copy(ship.position);
      if (toastMsg) gameState.showToast(toastMsg, 'gold', 2.8);
    },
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

  // Cache last written HUD text & transform strings to eliminate redundant DOM mutations per frame
  const hudCache = {
    hpText: '',
    hullW: '',
    hullSeamX: '',
    hullSeamOp: '',
    hullLow: null,
    wheelTransform: '',
    shipName: '',
    gold: '',
    kills: '',
    portCd: '',
    stbdCd: '',
    bowCd: '',
    portCool: null,
    stbdCool: null,
    bowCool: null,
    isHeated: null,
    isLocked: null,
    isSpyglass: null,
    toastText: '',
    toastClass: '',
    toastHidden: true,
  };
  const _shipDelta = new THREE.Vector3();

  let lastTime = performance.now();
  let elapsedTime = 0;
  let firstFrameRendered = false;

  renderer.setAnimationLoop(() => {
    const now = performance.now();
    const rawDeltaMs = now - lastTime;
    const delta = Math.min(rawDeltaMs * 0.001, 0.05);
    lastTime = now;
    elapsedTime += delta;

    if (gpuProfile.recordFrame(rawDeltaMs, firstFrameRendered)) {
      const st = gpuProfile.getStats();
      if (perfFpsEl) perfFpsEl.textContent = `${st.fps} FPS · ${st.frameMs.toFixed(1)} ms`;
      if (perfFpsInline) perfFpsInline.textContent = `${st.fps} FPS`;
    }

    gameState.update(delta);

    // Step player ship physics & pure camera delta-tracking (free 360° orbit + zoom anytime)
    const lanternFlicker = ship.update(elapsedTime, delta);
    _shipDelta.subVectors(ship.position, prevShipPos);
    camera.position.add(_shipDelta);
    controls.target.add(_shipDelta);
    prevShipPos.copy(ship.position);

    if (gameState.state.mode === 'tutorial') {
      gameState.recordTutorialSail(Math.hypot(_shipDelta.x, _shipDelta.z), delta, ship.hasMoveInput());
    }

    // Smooth keyboard zoom (+/-) read cleanly from centralized input router (paused while spyglass owns zoom)
    const zoomInHeld = isHeld('Equal', 'NumpadAdd');
    const zoomOutHeld = isHeld('Minus', 'NumpadSubtract');
    if (!gameState.state.shipyardOpen && !spyglass.isActive() && (zoomInHeld || zoomOutHeld)) {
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
    if (gameState.state.shipyardOpen && seaChart.isOpen?.()) seaChart.close();
    if (gameState.state.shipyardOpen && scrollMap?.isOpen?.()) scrollMap.close();

    // Complete Tutorial automatically when player sails inside golden Harbor Dock ring
    if (gameState.state.mode === 'tutorial' && gameState.state.inSafeZone && !gameState.state.transitioning) {
      gameState.enterMainWorld('complete');
    }

    if (enemies) enemies.update(delta, elapsedTime, camera, ship, respawnAtHarbor, { externalCollisions: true });

    // Unified solid capsule-vs-land + capsule-vs-capsule resolution (player + all enemies)
    collisionManager.resolveAllCollisions(playerColAdapter, enemies ? enemies.enemies : [], elapsedTime, delta);

    // Sync camera tracking & hull masks with post-collision positions (zero 1-frame lag)
    _shipDelta.subVectors(ship.position, prevShipPos);
    if (_shipDelta.lengthSq() > 1e-8) {
      camera.position.add(_shipDelta);
      controls.target.add(_shipDelta);
      prevShipPos.copy(ship.position);
    }
    updateHullMaskSlot(0, ship.hullGroup, ship.hullMask, true);
    if (enemies) {
      for (const e of enemies.enemies) {
        if (e.state === 'alive' || (e.state === 'sinking' && e.sinkTimer < 0.35)) {
          e.hullGroup.updateMatrixWorld(true);
          updateHullMaskSlot(e.id + 1, e.hullGroup, e.hullMask, true);
        }
      }
    }

    if (!spyglass.isControllingCamera()) {
      controls.update();
    }
    if (scrollMap) scrollMap.update(delta, elapsedTime);

    // Update Top-Center AAA Enemy Boss Bar (with delayed ghost drain) + 3D-Projected Reticles
    targeting.update(delta, camera, ship.position);

    const motion = ship.getMotionState();
    const lanternPositions = ship.getLanternWorldPositions();
    const lanternColors = ship.getLanternColors();

    storm.update(elapsedTime, delta, camera, motion.position, lanternPositions, motion.speed);
    const lightning = storm.getLightningStrength();
    const lightningPos = storm.getLightningPosition();

    env.update(elapsedTime, lightning, motion.position, lightningPos);
    if (world.setLightning) world.setLightning(lightning);
    ocean.update(
      elapsedTime,
      lightning,
      lightningPos,
      env.fog.color,
      motion,
      lanternPositions,
      lanternFlicker,
      lanternColors,
      {
        renderer,
        delta,
        cameraPosition: camera.position,
        enemyHulls: enemies ? enemies.getHullContacts() : [],
      }
    );

    // ── Sync Zone D (Player Hull Silhouette), Zone C (Throttled Sea Chart), Helm & Action Banks ──
    const shipPos = motion.position;
    const shipBearing = Math.atan2(motion.forward.x, motion.forward.z);
    seaChart.update(delta, shipPos, shipBearing, enemies ? enemies.enemies : [], enemiesProxy.getLockedEnemy());

    const hpFrac = Math.max(0, Math.min(1, gameState.state.hp / Math.max(1, gameState.state.maxHp)));
    if (hullFillRect) {
      const wStr = (HULL_SVG_W * hpFrac).toFixed(1);
      if (hudCache.hullW !== wStr) {
        hudCache.hullW = wStr;
        hullFillRect.setAttribute('width', wStr);
      }
      const opStr = hpFrac < 0.995 && hpFrac > 0.01 ? '0.9' : '0';
      if (hullSeamLine && (hudCache.hullSeamX !== wStr || hudCache.hullSeamOp !== opStr)) {
        hudCache.hullSeamX = wStr;
        hudCache.hullSeamOp = opStr;
        hullSeamLine.setAttribute('x1', wStr);
        hullSeamLine.setAttribute('x2', wStr);
        hullSeamLine.setAttribute('opacity', opStr);
      }
      const isLow = hpFrac < 0.35;
      if (playerHullGauge && hudCache.hullLow !== isLow) {
        hudCache.hullLow = isLow;
        playerHullGauge.classList.toggle('is-low-hp', isLow);
      }
    }
    if (playerHpText) {
      const hpStr = `${Math.round(gameState.state.hp)} / ${gameState.state.maxHp}`;
      if (hudCache.hpText !== hpStr) {
        hudCache.hpText = hpStr;
        playerHpText.textContent = hpStr;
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

    if (helmWheelImg) {
      const wheelStr = `rotate(${(-ship.getRudderAngle() * 135).toFixed(1)}deg)`;
      if (hudCache.wheelTransform !== wheelStr) {
        hudCache.wheelTransform = wheelStr;
        helmWheelImg.style.transform = wheelStr;
      }
    }

    const hud = getCannonHUDState();
    const pRemain = Math.max(0, 1 - hud.portFraction);
    const sRemain = Math.max(0, 1 - hud.starboardFraction);
    const bRemain = Math.max(0, 1 - (hud.bowFraction ?? 1));
    if (cdPort) {
      const pT = `scaleX(${pRemain.toFixed(3)})`;
      if (hudCache.portCd !== pT) { hudCache.portCd = pT; cdPort.style.transform = pT; }
    }
    if (cdStbd) {
      const sT = `scaleX(${sRemain.toFixed(3)})`;
      if (hudCache.stbdCd !== sT) { hudCache.stbdCd = sT; cdStbd.style.transform = sT; }
    }
    if (cdBow) {
      const bT = `scaleX(${bRemain.toFixed(3)})`;
      if (hudCache.bowCd !== bT) { hudCache.bowCd = bT; cdBow.style.transform = bT; }
    }
    const pCool = pRemain > 0.02;
    const sCool = sRemain > 0.02;
    const bCool = bRemain > 0.02;
    if (actionBtnPort && hudCache.portCool !== pCool) { hudCache.portCool = pCool; actionBtnPort.classList.toggle('is-cooling', pCool); }
    if (actionBtnStbd && hudCache.stbdCool !== sCool) { hudCache.stbdCool = sCool; actionBtnStbd.classList.toggle('is-cooling', sCool); }
    if (actionBtnBow && hudCache.bowCool !== bCool) { hudCache.bowCool = bCool; actionBtnBow.classList.toggle('is-cooling', bCool); }

    const isHeated = hud.ammo === 'heated';
    if (hudCache.isHeated !== isHeated) {
      hudCache.isHeated = isHeated;
      actionBtnIron?.classList.toggle('is-active', !isHeated);
      actionBtnHeated?.classList.toggle('is-active', isHeated);
    }
    const isLocked = !!enemiesProxy.getLockedEnemy();
    if (hudCache.isLocked !== isLocked) {
      hudCache.isLocked = isLocked;
      actionBtnLock?.classList.toggle('is-active', isLocked);
    }
    const isSpy = spyglass.isActive();
    if (hudCache.isSpyglass !== isSpy) {
      hudCache.isSpyglass = isSpy;
      actionBtnSpyglass?.classList.toggle('is-active', isSpy);
    }

    if (gameState.state.mode === 'tutorial') {
      tutStepSail?.classList.toggle('is-done', gameState.state.tutorial.stepSailDone);
      tutStepFire?.classList.toggle('is-done', gameState.state.tutorial.stepFireDone);
      tutStepDock?.classList.toggle('is-done', gameState.state.tutorial.stepDockDone);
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

    spyglass.update(delta, elapsedTime, ship, lightning, shakeIntensity, scene);

    if (shakeIntensity > 0.005) {
      _shakeOffset.set(
        (Math.random() - 0.5) * shakeIntensity,
        (Math.random() - 0.5) * shakeIntensity * 0.7,
        (Math.random() - 0.5) * shakeIntensity
      );
      camera.position.add(_shakeOffset);
      controls.target.add(_shakeOffset);
      const swayed = spyglass.applyRenderSway();
      postProcessing.render();
      if (swayed) spyglass.removeRenderSway();
      camera.position.sub(_shakeOffset);
      controls.target.sub(_shakeOffset);
      shakeIntensity *= Math.exp(-delta * 7.5);
    } else {
      shakeIntensity = 0;
      const swayed = spyglass.applyRenderSway();
      postProcessing.render();
      if (swayed) spyglass.removeRenderSway();
    }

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
