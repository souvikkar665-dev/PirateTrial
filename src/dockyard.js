import { PLAYER_SHIPS, HARBOR_DOCK_POS, HARBOR_SAFE_RADIUS } from './gameState.js';

/**
 * Harbor Dock Safe-Zone 6-Ship Shipyard Switcher controller.
 * Ships can ONLY be swapped inside the golden Harbor Dock ring (radius 48)
 * when the player has not taken or fired combat damage in the last 5 seconds.
 */
export function createDockyard(gameState, ship, hooks = {}) {
  const modalEl = document.getElementById('shipyard-modal');
  const gridEl = document.getElementById('shipyard-grid');
  const closeBtn = document.getElementById('shipyard-close');
  const promptEl = document.getElementById('dock-prompt');

  let latestElapsed = 0;
  let swapping = false;

  const renderCards = () => {
    if (!gridEl) return;
    const activeId = gameState.state.currentShipDef.id;
    gridEl.innerHTML = '';

    for (const def of PLAYER_SHIPS) {
      const isActive = def.id === activeId;
      const card = document.createElement('button');
      card.type = 'button';
      card.className = `ship-card${isActive ? ' is-active' : ''}`;
      card.innerHTML = `
        <div class="ship-card-head">
          <span class="ship-tier">Tier ${def.tier}</span>
          <span class="ship-role">${def.role}</span>
        </div>
        <div class="ship-name">${def.name}</div>
        <div class="ship-stats">
          <div class="stat-row">
            <span>Speed</span>
            <div class="stat-bar"><div style="width:${def.statSpeed}%"></div></div>
          </div>
          <div class="stat-row">
            <span>Agility</span>
            <div class="stat-bar"><div style="width:${def.statAgility}%"></div></div>
          </div>
          <div class="stat-row">
            <span>Hull HP</span>
            <div class="stat-val">${def.maxHp.toLocaleString()}</div>
          </div>
          <div class="stat-row">
            <span>Cannons/Side</span>
            <div class="stat-val">${def.cannonsPerSide}</div>
          </div>
        </div>
        <div class="ship-cta">${isActive ? 'ACTIVE FLAGSHIP' : 'EQUIP SHIP'}</div>
      `;

      card.addEventListener('click', async () => {
        if (isActive || swapping) return;
        swapping = true;
        card.querySelector('.ship-cta').textContent = 'RIGGING...';
        try {
          await ship.swapToShip(def);
          gameState.setActiveShip(def, true);
          gameState.showToast(`Equipped ${def.name} (${def.cannonsPerSide} cannons/side)`, 'gold', 3.0);
          renderCards();
          closeModal();
        } catch (err) {
          console.error('Failed to swap ship:', err);
          gameState.showToast(`Failed to rig ${def.name}`, 'danger', 3.2);
          renderCards();
        } finally {
          swapping = false;
        }
      });

      gridEl.appendChild(card);
    }
  };

  function openModal() {
    if (!modalEl) return;
    gameState.state.shipyardOpen = true;
    ship.setControlsLocked(true);
    if (hooks.setCannonsLocked) hooks.setCannonsLocked(true);
    renderCards();
    modalEl.hidden = false;
  }

  function closeModal() {
    if (!modalEl) return;
    gameState.state.shipyardOpen = false;
    ship.setControlsLocked(false);
    if (hooks.setCannonsLocked) hooks.setCannonsLocked(false);
    modalEl.hidden = true;
  }

  if (closeBtn) {
    closeBtn.addEventListener('click', closeModal);
  }
  if (modalEl) {
    modalEl.addEventListener('click', (e) => {
      if (e.target === modalEl) closeModal();
    });
  }

  const onKeyDown = (e) => {
    if (e.repeat) return;
    const key = e.key.toLowerCase();

    if (key === 'escape' && gameState.state.shipyardOpen) {
      closeModal();
      return;
    }

    if (key === 'b') {
      if (gameState.state.shipyardOpen) {
        closeModal();
        return;
      }

      if (gameState.state.mode !== 'main') {
        gameState.showToast('Complete or Skip Tutorial to unlock the Harbor Shipyard.', 'warn', 3.0);
        return;
      }

      if (!gameState.state.inSafeZone) {
        gameState.showToast('Sail inside the Harbor Dock Safe Zone to switch ships.', 'warn', 3.2);
        return;
      }

      if (gameState.isInCombat(latestElapsed)) {
        const rem = Math.ceil(gameState.getCombatLockRemaining(latestElapsed));
        gameState.showToast(`Under combat lock! Wait ${rem}s safely in Harbor to switch ships.`, 'danger', 2.8);
        return;
      }

      openModal();
    }
  };
  window.addEventListener('keydown', onKeyDown);

  return {
    openModal,
    closeModal,
    renderCards,
    update(elapsedTime, playerPos) {
      latestElapsed = elapsedTime;
      const dist = Math.hypot(playerPos.x - HARBOR_DOCK_POS.x, playerPos.z - HARBOR_DOCK_POS.z);
      const inZone = dist < HARBOR_SAFE_RADIUS;
      gameState.state.inSafeZone = inZone;

      if (promptEl) {
        if (gameState.state.mode === 'main' && inZone && !gameState.state.shipyardOpen) {
          if (gameState.isInCombat(elapsedTime)) {
            const rem = Math.ceil(gameState.getCombatLockRemaining(elapsedTime));
            promptEl.innerHTML = `<span class="dock-lock">Combat Lock (${rem}s) &mdash; Hold inside Harbor</span>`;
          } else {
            promptEl.innerHTML = `<kbd>B</kbd> Open Harbor Shipyard`;
          }
          promptEl.hidden = false;
        } else {
          promptEl.hidden = true;
        }
      }
    },
  };
}
