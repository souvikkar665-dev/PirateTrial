import { PLAYER_SHIPS, HARBOR_DOCK_POS, HARBOR_SAFE_RADIUS } from './gameState.js';
import { PLAYER_COMBAT_BALANCE } from './config/playerCombatBalance.js';
import { onAction, blurActiveElement } from './input.js';

/**
 * Harbor Dock Safe-Zone 6-Ship Shipyard Carousel controller (bottom 38% viewport).
 * - Ships can ONLY be swapped inside the golden Harbor Dock ring (radius 48)
 *   when the player has not taken or fired combat damage in the last 5 seconds.
 * - Highlighting any ship via click, < / > brass arrows, or Left/Right arrow keys
 *   immediately previews that live 3D warship floating on the harbor waves behind
 *   the sheet. Pressing SET SAIL / Enter / B confirms; Esc / Close reverts.
 */
export function createDockyard(gameState, ship, hooks = {}) {
  const modalEl = document.getElementById('shipyard-modal');
  const gridEl = document.getElementById('shipyard-grid');
  const confirmBtn = document.getElementById('shipyard-confirm-btn');
  const closeBtn = document.getElementById('shipyard-close');
  const prevBtn = document.getElementById('carousel-prev');
  const nextBtn = document.getElementById('carousel-next');
  const promptEl = document.getElementById('dock-prompt');

  let latestElapsed = 0;
  let selectedIndex = 0;
  let equippedDefBeforeOpen = null;
  let previewSeq = 0;
  let swapping = false;

  const updateCardSelectionUI = (scrollCenter = true) => {
    if (!gridEl) return;
    const cards = gridEl.querySelectorAll('.ship-card');
    const equippedId = equippedDefBeforeOpen ? equippedDefBeforeOpen.id : gameState.state.currentShipDef.id;
    cards.forEach((card, idx) => {
      const def = PLAYER_SHIPS[idx];
      const isSelected = idx === selectedIndex;
      const isOrigEquipped = def.id === equippedId;
      card.classList.toggle('is-selected', isSelected);
      card.setAttribute('aria-selected', isSelected ? 'true' : 'false');
      const cta = card.querySelector('.ship-cta');
      if (cta) {
        if (isSelected && swapping) cta.textContent = 'RIGGING…';
        else if (isSelected && isOrigEquipped) cta.textContent = 'EQUIPPED';
        else if (isSelected) cta.textContent = 'PREVIEWING';
        else if (isOrigEquipped) cta.textContent = 'CURRENT SHIP';
        else cta.textContent = 'PREVIEW';
      }
      if (isSelected && scrollCenter) {
        card.scrollIntoView({ behavior: 'smooth', inline: 'center', block: 'nearest' });
      }
    });
  };

  const renderCards = () => {
    if (!gridEl) return;
    gridEl.innerHTML = '';

    PLAYER_SHIPS.forEach((def, idx) => {
      const armorPct = Math.min(100, Math.round((def.maxHp / PLAYER_COMBAT_BALANCE.shipyardArmorBarMaxHp) * 100));
      const cannonPct = Math.round((def.cannonsPerSide / 8) * 100);

      const card = document.createElement('button');
      card.type = 'button';
      card.tabIndex = -1;
      card.role = 'option';
      card.className = `ship-card${idx === selectedIndex ? ' is-selected' : ''}`;
      card.setAttribute('aria-selected', idx === selectedIndex ? 'true' : 'false');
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
            <span>Armor</span>
            <div class="stat-bar"><div style="width:${armorPct}%"></div></div>
          </div>
          <div class="stat-row">
            <span>Broadsides</span>
            <div class="stat-bar"><div style="width:${cannonPct}%"></div></div>
          </div>
          <div class="stat-row">
            <span>Hull / Guns</span>
            <div class="stat-val">${def.maxHp.toLocaleString()} HP &bull; ${def.cannonsPerSide}/side</div>
          </div>
        </div>
        <div class="ship-cta">PREVIEW</div>
      `;

      card.addEventListener('click', () => {
        previewShip(idx);
      });

      gridEl.appendChild(card);
    });

    updateCardSelectionUI(false);
  };

  async function applyShipSwap(def, seqToken) {
    swapping = true;
    updateCardSelectionUI(false);
    try {
      await ship.swapToShip(def);
      if (seqToken !== previewSeq) return false;
      gameState.setActiveShip(def, true);
      return true;
    } catch (err) {
      console.error('Failed to swap ship:', err);
      if (seqToken === previewSeq) {
        gameState.showToast(`Failed to rig ${def.name}`, 'danger', 3.2);
      }
      return false;
    } finally {
      if (seqToken === previewSeq) {
        swapping = false;
        updateCardSelectionUI(false);
      }
    }
  }

  function previewShip(nextIdx) {
    const count = PLAYER_SHIPS.length;
    const wrapped = ((nextIdx % count) + count) % count;
    const def = PLAYER_SHIPS[wrapped];
    const changed = wrapped !== selectedIndex || gameState.state.currentShipDef.id !== def.id;
    selectedIndex = wrapped;
    updateCardSelectionUI(true);

    if (!changed) return;
    const seqToken = ++previewSeq;
    applyShipSwap(def, seqToken);
  }

  function openModal() {
    if (!modalEl) return;
    equippedDefBeforeOpen = gameState.state.currentShipDef;
    const curIdx = PLAYER_SHIPS.findIndex((s) => s.id === equippedDefBeforeOpen.id);
    selectedIndex = curIdx >= 0 ? curIdx : 0;

    gameState.state.shipyardOpen = true;
    ship.setControlsLocked(true);
    if (hooks.setCannonsLocked) hooks.setCannonsLocked(true);
    renderCards();
    modalEl.hidden = false;

    requestAnimationFrame(() => updateCardSelectionUI(true));
  }

  function finishCloseModal() {
    if (!modalEl) return;
    gameState.state.shipyardOpen = false;
    ship.setControlsLocked(false);
    if (hooks.setCannonsLocked) hooks.setCannonsLocked(false);
    modalEl.hidden = true;
  }

  async function confirmShip() {
    const def = PLAYER_SHIPS[selectedIndex] || PLAYER_SHIPS[0];
    if (gameState.state.currentShipDef.id !== def.id) {
      const seqToken = ++previewSeq;
      await applyShipSwap(def, seqToken);
    }
    equippedDefBeforeOpen = def;
    finishCloseModal();
    gameState.showToast(`Set sail aboard ${def.name} (${def.cannonsPerSide} cannons/side)`, 'gold', 3.0);
  }

  async function cancelAndClose() {
    const revertDef = equippedDefBeforeOpen;
    finishCloseModal();
    if (revertDef && gameState.state.currentShipDef.id !== revertDef.id) {
      const seqToken = ++previewSeq;
      await applyShipSwap(revertDef, seqToken);
    }
  }

  if (prevBtn) {
    prevBtn.addEventListener('click', () => { previewShip(selectedIndex - 1); blurActiveElement(); });
  }
  if (nextBtn) {
    nextBtn.addEventListener('click', () => { previewShip(selectedIndex + 1); blurActiveElement(); });
  }
  if (confirmBtn) {
    confirmBtn.addEventListener('click', () => { confirmShip(); blurActiveElement(); });
  }
  if (closeBtn) {
    closeBtn.addEventListener('click', () => { cancelAndClose(); blurActiveElement(); });
  }
  if (modalEl) {
    modalEl.addEventListener('click', (e) => {
      if (e.target === modalEl) cancelAndClose();
    });
  }

  // Subscribe cleanly to unified global input router (src/input.js)
  onAction('navLeft', () => {
    if (!gameState.state.shipyardOpen) return false;
    previewShip(selectedIndex - 1);
    return true;
  });
  onAction('navRight', () => {
    if (!gameState.state.shipyardOpen) return false;
    previewShip(selectedIndex + 1);
    return true;
  });
  onAction('escape', () => {
    if (!gameState.state.shipyardOpen) return false;
    cancelAndClose();
    return true;
  });
  onAction('clearTarget', () => {
    if (!gameState.state.shipyardOpen) return false;
    cancelAndClose();
    return true;
  });
  onAction('confirm', () => {
    if (!gameState.state.shipyardOpen) return false;
    confirmShip();
    return true;
  });
  onAction('toggleShipyard', () => {
    if (gameState.state.shipyardOpen) {
      confirmShip();
      return true;
    }

    if (gameState.state.mode !== 'main') {
      gameState.showToast('Complete or Skip Tutorial to unlock the Harbor Shipyard.', 'warn', 3.0);
      return true;
    }

    if (!gameState.state.inSafeZone) {
      gameState.showToast('Sail inside the Harbor Dock Safe Zone to switch ships.', 'warn', 3.2);
      return true;
    }

    if (gameState.isInCombat(latestElapsed)) {
      const rem = Math.ceil(gameState.getCombatLockRemaining(latestElapsed));
      gameState.showToast(`Under combat lock! Wait ${rem}s safely in Harbor to switch ships.`, 'danger', 2.8);
      return true;
    }

    openModal();
    return true;
  });

  return {
    openModal,
    closeModal: cancelAndClose,
    confirmShip,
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
