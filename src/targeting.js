import * as THREE from 'three/webgpu';
import { onAction } from './input.js';

const MAX_RETICLES = 8;

/**
 * Dual-layer AAA Unreal Engine / PS5 Naval Target & Boss Health System:
 *  1. Top-Center Engaged Enemy Warship Boss Bar (`#enemy-target-bar`) with
 *     delayed white/gold damage-drain ghost bar (God of War / Ghost of Tsushima feel).
 *  2. 3D-Projected World-Space Enemy Reticle & Mini HP Bars (`#world-reticle-layer`)
 *     including a crisp rotating 3D-beveled brass & crimson diamond lock reticle
 *     centered over the target-locked warship hull.
 *
 * Subscribes cleanly to `src/input.js` (`KeyT` lock/cycle, `KeyX` / `Escape` clear).
 */
export function createTargeting(enemies, gameState, getPlayerPos) {
  // Top-center Boss Bar elements
  const barEl = document.getElementById('enemy-target-bar');
  const tierBadgeEl = document.getElementById('enemy-tier-label');
  const nameEl = document.getElementById('enemy-name-label');
  const lockTagEl = document.getElementById('enemy-lock-tag');
  const distEl = document.getElementById('enemy-dist-label');
  const hpTextEl = document.getElementById('enemy-hp-text');
  const hpFillEl = document.getElementById('enemy-hp-fill');
  const hpGhostEl = document.getElementById('enemy-hp-ghost');

  // 3D-projected floating reticle layer
  const reticleLayer = document.getElementById('world-reticle-layer');

  const lockDiamond = document.createElement('div');
  lockDiamond.className = 'world-lock-diamond';
  lockDiamond.hidden = true;
  lockDiamond.innerHTML = `
    <div class="lock-diamond-outer"></div>
    <div class="lock-diamond-inner"></div>
    <div class="lock-diamond-core"></div>
  `;
  if (reticleLayer) reticleLayer.appendChild(lockDiamond);

  const pool = [];
  if (reticleLayer) {
    for (let i = 0; i < MAX_RETICLES; i++) {
      const root = document.createElement('div');
      root.className = 'world-enemy-marker';
      root.hidden = true;
      root.innerHTML = `
        <div class="wem-meta">
          <span class="wem-tier"></span>
          <span class="wem-dist"></span>
        </div>
        <div class="wem-track">
          <div class="wem-ghost"></div>
          <div class="wem-fill"></div>
        </div>
        <div class="wem-caret"></div>
      `;
      reticleLayer.appendChild(root);
      pool.push({
        root,
        tier: root.querySelector('.wem-tier'),
        dist: root.querySelector('.wem-dist'),
        fill: root.querySelector('.wem-fill'),
        ghost: root.querySelector('.wem-ghost'),
        lastEnemyId: -1,
        ghostFrac: 1,
        lastTier: '',
        lastDist: '',
        lastTransform: '',
        lastFillT: '',
        lastGhostT: '',
      });
    }
  }

  // Subscribe to unified input router (KeyT / KeyX / Escape)
  onAction('cycleTarget', () => {
    if (gameState.state.shipyardOpen) return false;
    const playerPos = getPlayerPos();
    const target = enemies.toggleTargetLock(playerPos);
    if (target) {
      const dist = Math.round(
        Math.hypot(target.pivot.position.x - playerPos.x, target.pivot.position.z - playerPos.z)
      );
      gameState.showToast(`Locked: ${target.def.name} (${dist}m)`, 'gold', 2.2);
    } else {
      gameState.showToast('Target Unlocked', 'info', 1.6);
    }
    return true;
  });

  const handleClear = () => {
    if (gameState.state.shipyardOpen) return false;
    if (enemies.clearTargetLock()) {
      gameState.showToast('Target Cleared', 'info', 1.4);
      return true;
    }
    return false;
  };
  onAction('clearTarget', handleClear);
  onAction('escape', handleClear);

  // Delayed white/gold damage-drain ghost bar state for top-center Boss Bar
  let trackedEnemyId = -1;
  let ghostFrac = 1;
  let ghostHoldTimer = 0;
  let lastActualFrac = 1;

  const cache = {
    visible: false,
    boss: false,
    locked: false,
    tier: '',
    name: '',
    dist: '',
    hpText: '',
    fillT: '',
    ghostT: '',
    lockTransform: '',
  };

  const projTop = new THREE.Vector3();
  const projHull = new THREE.Vector3();

  return {
    update(dt, camera, playerPos) {
      const width = window.innerWidth;
      const height = window.innerHeight;

      // Keep T/X lock synced with range: clear cleanly if target sinks or leaves 420m lock range
      const lockedRef = enemies.getLockedEnemy ? enemies.getLockedEnemy() : null;
      if (lockedRef && lockedRef.pivot) {
        const lDist = Math.hypot(
          lockedRef.pivot.position.x - playerPos.x,
          lockedRef.pivot.position.z - playerPos.z
        );
        if (lDist > 420) {
          enemies.clearTargetLock();
          gameState.showToast('Target out of lock range', 'info', 1.6);
        }
      }

      // ── 1. Top-Center Engaged Enemy Warship Boss Bar ──
      const info = enemies.getActiveEnemyBarInfo(playerPos);
      if (barEl) {
        if (info) {
          if (!cache.visible) {
            cache.visible = true;
            barEl.classList.add('is-visible');
          }
          if (cache.boss !== info.isBoss) {
            cache.boss = info.isBoss;
            barEl.classList.toggle('is-boss', info.isBoss);
          }
          if (cache.locked !== info.isLocked) {
            cache.locked = info.isLocked;
            barEl.classList.toggle('is-locked', info.isLocked);
            if (lockTagEl) lockTagEl.hidden = !info.isLocked;
          }
          if (tierBadgeEl && cache.tier !== info.tierBadge) {
            cache.tier = info.tierBadge;
            tierBadgeEl.textContent = info.tierBadge;
          }
          if (nameEl && cache.name !== info.name) {
            cache.name = info.name;
            nameEl.textContent = info.name;
          }
          const dStr = `${info.distance}m`;
          if (distEl && cache.dist !== dStr) {
            cache.dist = dStr;
            distEl.textContent = dStr;
          }
          const hpStr = `${Math.round(info.hp).toLocaleString()} / ${info.maxHp.toLocaleString()}`;
          if (hpTextEl && cache.hpText !== hpStr) {
            cache.hpText = hpStr;
            hpTextEl.textContent = hpStr;
          }

          const hpFrac = Math.max(0, Math.min(1, info.hp / Math.max(1, info.maxHp)));
          if (trackedEnemyId !== info.id) {
            // Switched target: snap ghost bar immediately to new enemy's HP
            trackedEnemyId = info.id;
            ghostFrac = hpFrac;
            lastActualFrac = hpFrac;
            ghostHoldTimer = 0;
          } else {
            if (hpFrac < lastActualFrac - 0.001) {
              // Chunk hit! Hold ghost bar briefly so player clearly sees damage chunk
              ghostHoldTimer = 0.36;
            }
            lastActualFrac = hpFrac;
            if (ghostHoldTimer > 0) {
              ghostHoldTimer = Math.max(0, ghostHoldTimer - dt);
            } else if (ghostFrac > hpFrac) {
              ghostFrac = Math.max(hpFrac, ghostFrac - dt * 0.42);
            } else {
              ghostFrac = hpFrac;
            }
          }

          const fT = `scaleX(${hpFrac.toFixed(4)})`;
          const gT = `scaleX(${ghostFrac.toFixed(4)})`;
          if (hpFillEl && cache.fillT !== fT) { cache.fillT = fT; hpFillEl.style.transform = fT; }
          if (hpGhostEl && cache.ghostT !== gT) { cache.ghostT = gT; hpGhostEl.style.transform = gT; }
        } else if (cache.visible) {
          cache.visible = false;
          trackedEnemyId = -1;
          barEl.classList.remove('is-visible');
        }
      }

      // ── 2. 3D-Projected Floating Reticles & Mini HP Bars ──
      if (!reticleLayer) return;

      const targets = enemies.getReticleEnemies(playerPos);
      let showedLockDiamond = false;

      for (let i = 0; i < pool.length; i++) {
        const slot = pool[i];
        const t = targets[i];
        if (!t) {
          if (!slot.root.hidden) slot.root.hidden = true;
          continue;
        }

        projTop.set(t.x, t.topY + 4.0, t.z);
        projTop.project(camera);

        // Hide cleanly only when behind camera or wildly off-viewport
        const behind = projTop.z > 1 || projTop.z < -1;
        const offScreen = Math.abs(projTop.x) > 1.12 || Math.abs(projTop.y) > 1.12;
        if (behind || offScreen) {
          if (!slot.root.hidden) slot.root.hidden = true;
          continue;
        }

        const sx = (projTop.x * 0.5 + 0.5) * width;
        const sy = (-projTop.y * 0.5 + 0.5) * height;
        const hpFrac = Math.max(0, Math.min(1, t.hp / Math.max(1, t.maxHp)));

        if (slot.lastEnemyId !== t.id) {
          slot.lastEnemyId = t.id;
          slot.ghostFrac = hpFrac;
        } else if (slot.ghostFrac > hpFrac) {
          slot.ghostFrac = Math.max(hpFrac, slot.ghostFrac - dt * 0.35);
        } else {
          slot.ghostFrac = hpFrac;
        }

        slot.root.hidden = false;
        slot.root.classList.toggle('is-locked', t.isLocked);
        slot.root.classList.toggle('is-boss', t.isBoss);
        const rT = `translate3d(${sx.toFixed(1)}px, ${sy.toFixed(1)}px, 0) translate(-50%, -100%)`;
        if (slot.lastTransform !== rT) { slot.lastTransform = rT; slot.root.style.transform = rT; }

        const tierStr = t.isBoss ? 'BOSS' : `T${t.tier}`;
        if (slot.lastTier !== tierStr) {
          slot.lastTier = tierStr;
          slot.tier.textContent = tierStr;
        }
        const distStr = `${t.distance}m`;
        if (slot.lastDist !== distStr) {
          slot.lastDist = distStr;
          slot.dist.textContent = distStr;
        }
        const fT = `scaleX(${hpFrac.toFixed(4)})`;
        const gT = `scaleX(${slot.ghostFrac.toFixed(4)})`;
        if (slot.lastFillT !== fT) { slot.lastFillT = fT; slot.fill.style.transform = fT; }
        if (slot.lastGhostT !== gT) { slot.lastGhostT = gT; slot.ghost.style.transform = gT; }

        // Project rotating 3D-beveled brass & crimson diamond lock reticle onto hull center
        if (t.isLocked) {
          projHull.set(t.x, t.y + 3.2, t.z);
          projHull.project(camera);
          if (projHull.z <= 1 && projHull.z >= -1 && Math.abs(projHull.x) <= 1.08 && Math.abs(projHull.y) <= 1.08) {
            const hx = (projHull.x * 0.5 + 0.5) * width;
            const hy = (-projHull.y * 0.5 + 0.5) * height;
            lockDiamond.hidden = false;
            lockDiamond.classList.toggle('is-boss', t.isBoss);
            const lT = `translate3d(${hx.toFixed(1)}px, ${hy.toFixed(1)}px, 0) translate(-50%, -50%)`;
            if (cache.lockTransform !== lT) { cache.lockTransform = lT; lockDiamond.style.transform = lT; }
            showedLockDiamond = true;
          }
        }
      }

      if (!showedLockDiamond && !lockDiamond.hidden) {
        lockDiamond.hidden = true;
      }
    },
  };
}
