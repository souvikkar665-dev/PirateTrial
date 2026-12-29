/**
 * Unified, conflict-free global input manager using physical `e.code` constants
 * (immune to CapsLock, Shift, or browser locale).
 *
 * - Continuous held keys live in `keysHeld` (Set of `e.code` strings).
 * - Single-trigger actions dispatch via `onAction(actionName, event)`.
 * - Clears HTML button focus traps so `Space`, `Tab`, and `Enter` never
 *   re-click a focused HUD button instead of firing broadsides or skipping.
 */

const HELD_CODES = new Set([
  'KeyW',
  'KeyA',
  'KeyS',
  'KeyD',
  'ArrowUp',
  'ArrowLeft',
  'ArrowDown',
  'ArrowRight',
  'Equal',
  'Minus',
  'NumpadAdd',
  'NumpadSubtract',
]);

const PREVENT_DEFAULT_CODES = new Set([
  'Space',
  'Tab',
  'ArrowUp',
  'ArrowDown',
  'ArrowLeft',
  'ArrowRight',
]);

const ACTION_BY_CODE = {
  KeyK: 'firePort',
  KeyQ: 'firePort',
  KeyL: 'fireStarboard',
  KeyE: 'fireStarboard',
  Space: 'fireDoubleBroadside',
  KeyJ: 'fireBow',
  KeyF: 'fireBow',
  KeyH: 'toggleAmmo',
  KeyT: 'cycleTarget',
  KeyX: 'clearTarget',
  Escape: 'escape',
  KeyC: 'toggleActionCam',
  KeyV: 'toggleSpyglass',
  KeyB: 'toggleShipyard',
  Tab: 'skipTutorial',
  Enter: 'confirm',
  ArrowLeft: 'navLeft',
  ArrowRight: 'navRight',
};

const REPEAT_ALLOWED_ACTIONS = new Set(['navLeft', 'navRight']);

export const keysHeld = new Set();

const actionHandlers = new Map();
let initialized = false;

function dispatch(action, event) {
  const list = actionHandlers.get(action);
  if (!list || list.length === 0) return;
  for (let i = 0; i < list.length; i++) {
    const handled = list[i](event, action);
    if (handled === true) break;
  }
}

function blurButtonFocus() {
  const active = document.activeElement;
  if (active && active !== document.body && active.tagName === 'BUTTON') {
    active.blur();
  }
}

function isTypingTarget(el) {
  if (!el) return false;
  const tag = el.tagName;
  return tag === 'INPUT' || tag === 'TEXTAREA' || tag === 'SELECT' || !!el.isContentEditable;
}

function onKeyDown(e) {
  const code = e.code;

  if (isTypingTarget(e.target)) {
    return;
  }

  if (PREVENT_DEFAULT_CODES.has(code)) {
    e.preventDefault();
  }

  // Always drop button focus on gameplay triggers so Space/Tab/Enter stay clean
  if (code === 'Space' || code === 'Tab') {
    blurButtonFocus();
  }

  if (HELD_CODES.has(code)) {
    keysHeld.add(code);
  }

  const action = ACTION_BY_CODE[code];
  if (action) {
    if (e.repeat && !REPEAT_ALLOWED_ACTIONS.has(action)) return;
    dispatch(action, e);
  }
}

function onKeyUp(e) {
  keysHeld.delete(e.code);
}

function onBlur() {
  keysHeld.clear();
}

function onGlobalClick(e) {
  // Prevent any clicked HUD button from trapping Space / Tab / Enter focus
  const btn = e.target?.closest?.('button, [role="button"], [role="option"]');
  if (btn) {
    requestAnimationFrame(() => {
      if (document.activeElement && document.activeElement !== document.body && document.activeElement.tagName === 'BUTTON') {
        document.activeElement.blur();
      }
    });
  }
}

export function initInput() {
  if (initialized) return;
  initialized = true;
  window.addEventListener('keydown', onKeyDown, { passive: false });
  window.addEventListener('keyup', onKeyUp);
  window.addEventListener('blur', onBlur);
  window.addEventListener('click', onGlobalClick, true);
}

/**
 * Subscribe a callback to a named single-trigger action.
 * Returning `true` from a handler stops later listeners for that action
 * (useful when modals capture `Escape` or `KeyB`).
 */
export function onAction(action, handler) {
  initInput();
  if (!actionHandlers.has(action)) actionHandlers.set(action, []);
  const list = actionHandlers.get(action);
  list.push(handler);
  return () => {
    const idx = list.indexOf(handler);
    if (idx !== -1) list.splice(idx, 1);
  };
}

export function isHeld(...codes) {
  for (let i = 0; i < codes.length; i++) {
    if (keysHeld.has(codes[i])) return true;
  }
  return false;
}

export function clearHeldKeys() {
  keysHeld.clear();
}

export function blurActiveElement() {
  if (document.activeElement && typeof document.activeElement.blur === 'function') {
    document.activeElement.blur();
  }
}
