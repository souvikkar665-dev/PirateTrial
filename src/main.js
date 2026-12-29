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

  // Compact FPS / Frame-Time + GPU Detection + Auto / High / Optimized Profile widget
  let perfFpsEl = null;
  let perfGpuEl = null;
  let perfProfileEl = null;
  const syncQualityUI = () => {
    const info = gpuProfile.getGPUInfo();
    const mode = gpuProfile.getMode();
    const active = gpuProfile.getActiveProfile().toUpperCase();
    const autoNote = gpuProfile.getAutoDowngraded() ? ' (AUTO)' : '';
    if (perfGpuEl) perfGpuEl.textContent = info.name;
    if (perfProfileEl) {
      perfProfileEl.textContent = `${active}${autoNote}`;
      perfProfileEl.classList.toggle('is-opt', active === 'OPTIMIZED');
    }
    document.querySelectorAll('#perf-hud-wrap .ph-btn').forEach((b) => {
      b.classList.toggle('is-active', b.dataset.mode === mode);
    });
  };
  (function mountPerfAndQualityUI() {
    const style = document.createElement('style');
    style.textContent = `
      #perf-hud-wrap {
        position: fixed; top: 44px; right: 16px; z-index: 44; width: 196px;
        padding: 7px 9px; border-radius: 5px; font-family: 'Inter', system-ui, sans-serif;
        background: rgba(10, 14, 20, 0.84); border: 1px solid rgba(157, 123, 52, 0.72);
        color: #e8d8b8; backdrop-filter: blur(6px); font-size: 10px; line-height: 1.3;
        box-shadow: 0 6px 18px rgba(0,0,0,0.55); pointer-events: auto;
      }
      .ph-top { display: flex; justify-content: space-between; align-items: baseline; gap: 6px; margin-bottom: 3px; }
      #perf-fps-readout { font-weight: 700; color: #ffe599; font-variant-numeric: tabular-nums; font-size: 11px; }
      #perf-profile-badge {
        font-size: 8.5px; font-weight: 800; letter-spacing: 0.06em; padding: 1px 5px;
        border-radius: 3px; background: rgba(68, 128, 86, 0.36); color: #b8f2c8; border: 1px solid rgba(120, 210, 145, 0.45);
      }
      #perf-profile-badge.is-opt {
        background: rgba(164, 124, 42, 0.36); color: #ffe399; border-color: rgba(230, 190, 92, 0.55);
      }
      #perf-gpu-label {
        font-size: 9px; color: #b9c5d4; white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
        margin-bottom: 5px;
      }
      .ph-modes { display: grid; grid-template-columns: repeat(3, 1fr); gap: 3px; }
      .ph-btn {
        background: rgba(26, 22, 16, 0.9); color: #cbb992; border: 1px solid rgba(125, 98, 41, 0.7);
        border-radius: 3px; padding: 2px 0; font-size: 9px; font-weight: 700; cursor: pointer;
      }
      .ph-btn.is-active { background: #8f6b20; color: #fff2c2; border-color: #f0d072; }
    `;
    document.head.appendChild(style);

    const wrap = document.createElement('div');
    wrap.id = 'perf-hud-wrap';
    wrap.innerHTML = `
      <div class="ph-top">
        <span id="perf-fps-readout">-- FPS · -- ms</span>
        <span id="perf-profile-badge">HIGH</span>
      </div>
      <div id="perf-gpu-label" title="">Detecting GPU…</div>
      <div class="ph-modes">
        <button class="ph-btn" data-mode="auto" type="button" tabindex="-1">Auto</button>
        <button class="ph-btn" data-mode="high" type="button" tabindex="-1">High</button>
        <button class="ph-btn" data-mode="optimized" type="button" tabindex="-1">Optimized</button>
      </div>
    `;
    document.body.appendChild(wrap);

    perfFpsEl = wrap.querySelector('#perf-fps-readout');
    perfGpuEl = wrap.querySelector('#perf-gpu-label');
    perfProfileEl = wrap.querySelector('#perf-profile-badge');
    perfGpuEl.title = `${gpuProfile.getGPUInfo().name} (${gpuProfile.getGPUInfo().source})`;

    wrap.querySelectorAll('.ph-btn').forEach((btn) => {
      btn.addEventListener('click', (e) => {
        e.stopPropagation();
        blurActiveElement();
        gpuProfile.setMode(btn.dataset.mode);
      });
    });
    syncQualityUI();
  })();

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

  // Compact collapsible Ocean Lab tuning panel (wind, wave height, choppiness, roughness, foam, exposure, haze, 256/128 FFT)
  (function mountOceanTuningUI() {
    const style = document.createElement('style');
    style.textContent = `
      #ocean-lab-wrap { position: fixed; top: 14px; right: 16px; z-index: 45; font-family: var(--font-serif, 'Cinzel', serif); }
      #ocean-lab-toggle {
        background: rgba(14, 18, 24, 0.86); color: #e8cfa0; border: 1.5px solid #9d7b34;
        padding: 5px 11px; border-radius: 4px; font-size: 10px; font-weight: 700; letter-spacing: 0.08em;
        cursor: pointer; backdrop-filter: blur(6px);
      }
      #ocean-lab-panel {
        margin-top: 6px; width: 224px; padding: 10px 12px; border-radius: 5px;
        background: rgba(10, 14, 20, 0.90); border: 1.5px solid #9d7b34; color: #e8d8b8;
        box-shadow: 0 10px 28px rgba(0,0,0,0.75); backdrop-filter: blur(8px); font-size: 10px;
      }
      #ocean-lab-panel[hidden] { display: none; }
      .ol-row { display: grid; grid-template-columns: 78px 1fr 34px; align-items: center; gap: 6px; margin-bottom: 6px; }
      .ol-row input[type=range] { width: 100%; accent-color: #d4af37; cursor: pointer; }
      .ol-val { text-align: right; color: #f3d78a; font-variant-numeric: tabular-nums; }
      .ol-fft-row { display: flex; align-items: center; justify-content: space-between; margin-top: 6px; padding-top: 6px; border-top: 1px solid rgba(212,175,55,0.28); }
      .ol-qbtn {
        background: rgba(34,26,16,0.9); color: #d8c290; border: 1px solid #7d6229; border-radius: 3px;
        padding: 3px 8px; font-size: 9px; font-weight: 700; cursor: pointer;
      }
      .ol-qbtn.is-active { background: #8f6b20; color: #fff2c2; border-color: #f0d072; }
    `;
    document.head.appendChild(style);

    const wrap = document.createElement('div');
    wrap.id = 'ocean-lab-wrap';
    wrap.innerHTML = `
      <button id="ocean-lab-toggle" type="button" tabindex="-1">OCEAN LAB</button>
      <div id="ocean-lab-panel" hidden></div>
    `;
    document.body.appendChild(wrap);

    const toggle = wrap.querySelector('#ocean-lab-toggle');
    const panel = wrap.querySelector('#ocean-lab-panel');
    toggle.addEventListener('click', (e) => {
      e.stopPropagation();
      blurActiveElement();
      panel.hidden = !panel.hidden;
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
      panel.appendChild(row);
    }

    const qRow = document.createElement('div');
    qRow.className = 'ol-fft-row';
    qRow.innerHTML = `<span>FFT Size</span><div><button class="ol-qbtn is-active" data-n="256" type="button" tabindex="-1">256 High</button> <button class="ol-qbtn" data-n="128" type="button" tabindex="-1">128 Low</button></div>`;
    qRow.querySelectorAll('.ol-qbtn').forEach((btn) => {
      btn.addEventListener('click', async () => {
        blurActiveElement();
        const sz = parseInt(btn.dataset.n, 10);
        qRow.querySelectorAll('.ol-qbtn').forEach((b) => b.classList.toggle('is-active', b === btn));
        await ocean.setFFTResolution(sz, renderer);
      });
    });
    panel.appendChild(qRow);
  })();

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
  ship.setCollisionResolver(null);
  ocean.setObstacles(world.getOceanObstacles());
  ocean.setHarborLamps(world.getHarborLampPositions());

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

  // Cache last written HUD text & SVG attribute strings to eliminate redundant DOM mutations per frame
  const hudCache = {
    hpReadout: '',
    hpDash: '',
    hpLow: null,
    furyDash: '',
    dialTransform: '',
    harborTransform: '',
    portDash: '',
    stbdDash: '',
    wheelTransform: '',
    shipName: '',
    gold: '',
    kills: '',
    zone: '',
    ammo: '',
    cam: '',
    toastText: '',
    toastClass: '',
    toastHidden: true,
    blips: Array.from({ length: MAX_COMPASS_BLIPS }, () => ({ vis: false, cx: '', cy: '', r: '', fill: '', stroke: '' })),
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

    if (gpuProfile.recordFrame(rawDeltaMs, firstFrameRendered) && perfFpsEl) {
      const st = gpuProfile.getStats();
      perfFpsEl.textContent = `${st.fps} FPS · ${st.frameMs.toFixed(1)} ms`;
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
      lanternColors,
      {
        renderer,
        delta,
        cameraPosition: camera.position,
        enemyHulls: enemies ? enemies.getHullContacts() : [],
      }
    );

    // ── Sync 3D-Shaded Bottom Medallion, Astrolabe Compass & Carved Oak Helm ──
    const shipPos = motion.position;
    const shipBearing = Math.atan2(motion.forward.x, -motion.forward.z);

    const hpFrac = Math.max(0, Math.min(1, gameState.state.hp / Math.max(1, gameState.state.maxHp)));
    if (hpArcRing) {
      const hpOffsetStr = (HP_ARC_CIRCUMFERENCE - HP_ARC_SWEEP * hpFrac).toFixed(2);
      if (hudCache.hpDash !== hpOffsetStr) {
        hudCache.hpDash = hpOffsetStr;
        hpArcRing.style.strokeDashoffset = hpOffsetStr;
      }
      const isLow = hpFrac < 0.35;
      if (hudCache.hpLow !== isLow) {
        hudCache.hpLow = isLow;
        hpArcRing.classList.toggle('is-low', isLow);
      }
    }

    const furyFrac = Math.max(0, Math.min(1, (gameState.state.stormFury || 0) / 100));
    if (furyArcRing) {
      const furyOffsetStr = (FURY_ARC_CIRCUMFERENCE - FURY_ARC_SWEEP * furyFrac).toFixed(2);
      if (hudCache.furyDash !== furyOffsetStr) {
        hudCache.furyDash = furyOffsetStr;
        furyArcRing.style.strokeDashoffset = furyOffsetStr;
      }
    }

    if (astrolabeDial) {
      const dialStr = `rotate(${((-shipBearing * 180) / Math.PI).toFixed(1)} 87 87)`;
      if (hudCache.dialTransform !== dialStr) {
        hudCache.dialTransform = dialStr;
        astrolabeDial.setAttribute('transform', dialStr);
      }
    }

    if (harborNeedleGroup) {
      const hDx = HARBOR_DOCK_POS.x - shipPos.x;
      const hDz = HARBOR_DOCK_POS.z - shipPos.z;
      const harborBearing = Math.atan2(hDx, -hDz);
      const hStr = `rotate(${(((harborBearing - shipBearing) * 180) / Math.PI).toFixed(1)} 87 87)`;
      if (hudCache.harborTransform !== hStr) {
        hudCache.harborTransform = hStr;
        harborNeedleGroup.setAttribute('transform', hStr);
      }
    }

    if (enemyBlipPool.length > 0) {
      const blips = enemiesProxy.getRadarBlips();
      const count = Math.min(enemyBlipPool.length, blips.length);
      for (let i = 0; i < enemyBlipPool.length; i++) {
        const el = enemyBlipPool[i];
        const bc = hudCache.blips[i];
        if (i >= count) {
          if (bc.vis) {
            bc.vis = false;
            el.style.display = 'none';
          }
          continue;
        }
        const b = blips[i];
        const dx = b.x - shipPos.x;
        const dz = b.z - shipPos.z;
        const dist = Math.hypot(dx, dz);
        const rel = Math.atan2(dx, -dz) - shipBearing;
        const rad = Math.min(41, (dist / 520) * 41);
        const cxStr = (87 + Math.sin(rel) * rad).toFixed(1);
        const cyStr = (87 - Math.cos(rel) * rad).toFixed(1);
        const rStr = b.isBoss ? '4.2' : b.isLocked ? '3.7' : '2.8';
        const fStr = b.isBoss ? '#ff2919' : '#ff5645';
        const sKey = b.isLocked ? '#ffe28a|1.5' : b.isBoss ? '#d4af37|1.2' : '';

        if (!bc.vis) { bc.vis = true; el.style.display = ''; }
        if (bc.cx !== cxStr) { bc.cx = cxStr; el.setAttribute('cx', cxStr); }
        if (bc.cy !== cyStr) { bc.cy = cyStr; el.setAttribute('cy', cyStr); }
        if (bc.r !== rStr) { bc.r = rStr; el.setAttribute('r', rStr); }
        if (bc.fill !== fStr) { bc.fill = fStr; el.setAttribute('fill', fStr); }
        if (bc.stroke !== sKey) {
          bc.stroke = sKey;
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
      const wheelStr = `rotate(${(-ship.getRudderAngle() * 135).toFixed(1)}deg)`;
      if (hudCache.wheelTransform !== wheelStr) {
        hudCache.wheelTransform = wheelStr;
        helmWheelSvg.style.transform = wheelStr;
      }
    }

    const hud = getCannonHUDState();
    if (portReloadArc) {
      const pStr = (RELOAD_ARC_LENGTH * (1 - hud.portFraction)).toFixed(2);
      if (hudCache.portDash !== pStr) {
        hudCache.portDash = pStr;
        portReloadArc.style.strokeDashoffset = pStr;
      }
    }
    if (starboardReloadArc) {
      const sStr = (RELOAD_ARC_LENGTH * (1 - hud.starboardFraction)).toFixed(2);
      if (hudCache.stbdDash !== sStr) {
        hudCache.stbdDash = sStr;
        starboardReloadArc.style.strokeDashoffset = sStr;
      }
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
