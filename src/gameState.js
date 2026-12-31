/**
 * Central game state, fleet catalog, enemy tier definitions, tutorial progress,
 * Harbor Safe Zone rules, and combat lock tracking.
 */

import {
  PLAYER_COMBAT_BALANCE,
  computeHeatedCrateBonus,
  computePlayerIncomingDamage,
  resolvePlayerCombatProfile,
} from './config/playerCombatBalance.js';

export const HARBOR_DOCK_POS = { x: 0, z: -150 };
export const HARBOR_SAFE_RADIUS = 48;
export const COMBAT_LOCK_SECONDS = 5.0;

function applyPlayerCombatProfile(def) {
  const p = resolvePlayerCombatProfile(def);
  return {
    ...def,
    combatBand: p.band,
    maxHp: p.maxHp,
    armor: p.armor,
    damageIron: p.damageIron,
    damageHeated: p.damageHeated,
    reloadTime: p.reloadTime,
  };
}

export const TUTORIAL_SHIP_DEF = applyPlayerCombatProfile({
  id: 'tutorial_ghost',
  name: 'Cursed Starter Wreck',
  tier: 0,
  modelUrl: './ship.glb',
  length: 35,
  maxHp: 650,
  maxSpeed: 13.5,
  reverseSpeed: 5.5,
  accel: 7.4,
  agility: 0.46,
  cannonsPerSide: 3,
  damageIron: 55,
  damageHeated: 95,
  reloadTime: 3.2,
  draftRatio: 0.04,
  shipDraftOffset: 0.25,
  heaveFactor: 0.78,
  lanternColors: [0xff841f],
  lanternHDRs: [[3.6, 1.45, 0.35]],
  lanternIntensity: 18,
  isTutorial: true,
  role: 'Tutorial Ship',
});

export const PLAYER_SHIPS = [
  {
    id: 'armed_schooner',
    name: 'Armed Schooner',
    tier: 1,
    modelUrl: './models/ships/armed-schooner.glb',
    length: 28,
    maxHp: 800,
    maxSpeed: 21.0,
    reverseSpeed: 7.0,
    accel: 12.2,
    agility: 0.72,
    cannonsPerSide: 3,
    damageIron: 60,
    damageHeated: 100,
    reloadTime: 2.75,
    draftRatio: 0.115,
    shipDraftOffset: 0.22,
    heaveFactor: 0.55,
    lanternColors: [0xff7b29],
    lanternHDRs: [[3.4, 1.35, 0.42]],
    lanternIntensity: 16,
    statSpeed: 98,
    statAgility: 96,
    role: 'Very Fast Scout',
  },
  {
    id: 'heavy_brigantine',
    name: 'Heavy Brigantine',
    tier: 2,
    modelUrl: './models/ships/heavy-brigantine.glb',
    length: 31,
    maxHp: 1100,
    maxSpeed: 18.2,
    reverseSpeed: 6.4,
    accel: 10.2,
    agility: 0.62,
    cannonsPerSide: 4,
    damageIron: 65,
    damageHeated: 108,
    reloadTime: 2.95,
    draftRatio: 0.125,
    shipDraftOffset: 0.24,
    heaveFactor: 0.55,
    lanternColors: [0xffc247],
    lanternHDRs: [[3.5, 2.35, 0.62]],
    lanternIntensity: 17,
    statSpeed: 84,
    statAgility: 80,
    role: 'Fast Balanced Raider',
  },
  {
    id: 'merchant_raider_galleon',
    name: 'Merchant Raider Galleon',
    tier: 3,
    modelUrl: './models/ships/merchant-raider-galleon.glb',
    length: 36,
    maxHp: 1450,
    maxSpeed: 16.0,
    reverseSpeed: 5.8,
    accel: 8.8,
    agility: 0.52,
    cannonsPerSide: 5,
    damageIron: 70,
    damageHeated: 115,
    reloadTime: 3.1,
    draftRatio: 0.125,
    shipDraftOffset: 0.26,
    heaveFactor: 0.78,
    lanternColors: [0xff5522],
    lanternHDRs: [[3.6, 0.95, 0.34]],
    lanternIntensity: 18,
    statSpeed: 70,
    statAgility: 64,
    role: 'Sturdy Hull',
  },
  {
    id: 'royal_war_frigate',
    name: 'Royal War Frigate',
    tier: 4,
    modelUrl: './models/ships/royal-war-frigate.glb',
    length: 41,
    maxHp: 1800,
    maxSpeed: 14.8,
    reverseSpeed: 5.4,
    accel: 7.8,
    agility: 0.45,
    cannonsPerSide: 6,
    damageIron: 75,
    damageHeated: 122,
    reloadTime: 3.25,
    draftRatio: 0.130,
    shipDraftOffset: 0.28,
    heaveFactor: 0.85,
    lanternColors: [0x66b8ff],
    lanternHDRs: [[1.15, 2.35, 3.8]],
    lanternIntensity: 19,
    statSpeed: 60,
    statAgility: 52,
    role: 'Heavy Warship',
  },
  {
    id: 'black_flag_man_o_war',
    name: "Black Flag Man-o'-War",
    tier: 5,
    modelUrl: './models/ships/black-flag-man-o-war.glb',
    length: 47,
    maxHp: 2300,
    maxSpeed: 13.4,
    reverseSpeed: 5.0,
    accel: 6.9,
    agility: 0.39,
    cannonsPerSide: 7,
    damageIron: 80,
    damageHeated: 130,
    reloadTime: 3.4,
    draftRatio: 0.135,
    shipDraftOffset: 0.30,
    heaveFactor: 0.88,
    lanternColors: [0xff3b1f],
    lanternHDRs: [[3.7, 0.68, 0.32]],
    lanternIntensity: 19,
    statSpeed: 50,
    statAgility: 42,
    role: 'Elite Dreadnought',
  },
  {
    id: 'sovereign_dreadnought',
    name: 'Sovereign Dreadnought',
    tier: 6,
    modelUrl: './models/ships/sovereign-dreadnought.glb',
    length: 54,
    maxHp: 3000,
    maxSpeed: 12.0,
    reverseSpeed: 4.6,
    accel: 6.0,
    agility: 0.33,
    cannonsPerSide: 8,
    damageIron: 88,
    damageHeated: 140,
    reloadTime: 3.6,
    draftRatio: 0.135,
    shipDraftOffset: 0.32,
    heaveFactor: 0.90,
    lanternColors: [0xc875ff, 0xffaa33],
    lanternHDRs: [
      [2.65, 1.32, 3.7],
      [3.6, 2.1, 0.55],
    ],
    lanternIntensity: 20,
    statSpeed: 42,
    statAgility: 32,
    role: 'Colossal Flagship',
  },
].map(applyPlayerCombatProfile);

export const ENEMY_TIERS = [
  {
    id: 'crimson_corsair_cutter',
    name: 'Crimson Corsair Cutter',
    tier: 1,
    modelUrl: './models/ships/crimson-corsair-cutter.glb',
    length: 28,
    maxHp: 450,
    maxSpeed: 13.0,
    turnRate: 0.55,
    cannonsPerSide: 2,
    broadsideDamage: 32,
    reloadTime: 4.6,
    engageRange: 105,
    preferredDist: 44,
    goldReward: 120,
    sailTheme: 'crimson',
    lanternColor: 0xff1e1e,
    lanternColors: [0xff1e1e],
    lanternHDR: [3.8, 0.36, 0.34],
    lanternHDRs: [[3.8, 0.36, 0.34]],
    lanternIntensity: 15,
    rotationOffsetY: Math.PI / 2,
    minClipRatio: 0.088,
    draftRatio: 0.080,
    shipDraftOffset: 0.20,
    heaveFactor: 0.55,
  },
  {
    id: 'marauder_gun_brig',
    name: 'Marauder Gun-Brig',
    tier: 2,
    modelUrl: './models/ships/marauder-gun-brig.glb',
    length: 34,
    maxHp: 950,
    maxSpeed: 10.6,
    turnRate: 0.40,
    cannonsPerSide: 4,
    broadsideDamage: 46,
    reloadTime: 5.0,
    engageRange: 125,
    preferredDist: 56,
    goldReward: 260,
    sailTheme: 'crimson',
    lanternColor: 0xff4800,
    lanternColors: [0xff4800],
    lanternHDR: [3.8, 0.92, 0.16],
    lanternHDRs: [[3.8, 0.92, 0.16]],
    lanternIntensity: 16,
    rotationOffsetY: Math.PI,
    minClipRatio: 0.095,
    draftRatio: 0.090,
    shipDraftOffset: 0.24,
    heaveFactor: 0.75,
  },
  {
    id: 'cursed_ghost_galleon',
    name: 'Cursed Ghost Galleon',
    tier: 3,
    modelUrl: './models/ships/cursed-ghost-galleon.glb',
    length: 42,
    maxHp: 1600,
    maxSpeed: 9.2,
    turnRate: 0.32,
    cannonsPerSide: 6,
    broadsideDamage: 62,
    reloadTime: 5.4,
    engageRange: 145,
    preferredDist: 68,
    goldReward: 480,
    sailTheme: 'ghost',
    lanternColor: 0x2dff7a,
    lanternColors: [0x2dff7a],
    lanternHDR: [0.6, 3.6, 1.55],
    lanternHDRs: [[0.6, 3.6, 1.55]],
    lanternIntensity: 18,
    rotationOffsetY: 0,
    minClipRatio: 0.080,
    draftRatio: 0.105,
    shipDraftOffset: 0.28,
    heaveFactor: 0.85,
  },
  {
    id: 'leviathan_boss',
    name: 'Leviathan Pirate Dreadnought',
    tier: 4,
    modelUrl: './models/ships/leviathan-pirate-dreadnought-boss.glb',
    length: 54,
    maxHp: 3500,
    maxSpeed: 8.2,
    turnRate: 0.24,
    cannonsPerSide: 8,
    broadsideDamage: 78,
    reloadTime: 5.8,
    engageRange: 175,
    preferredDist: 82,
    goldReward: 1200,
    sailTheme: 'boss',
    lanternColor: 0x00e664,
    lanternColors: [0x00e664, 0xff1a1a],
    lanternHDR: [0.15, 3.4, 1.35],
    lanternHDRs: [
      [0.15, 3.4, 1.35],
      [3.9, 0.35, 0.32],
    ],
    lanternIntensity: 20,
    rotationOffsetY: 0,
    minClipRatio: 0.080,
    draftRatio: 0.105,
    shipDraftOffset: 0.32,
    heaveFactor: 0.90,
    isBoss: true,
  },
];

export function createGameState() {
  const listeners = {
    onEnterMainWorld: [],
    onToast: [],
    onHitMarker: [],
  };

  const state = {
    mode: 'tutorial', // 'tutorial' | 'main'
    currentShipDef: TUTORIAL_SHIP_DEF,
    hp: TUTORIAL_SHIP_DEF.maxHp,
    maxHp: TUTORIAL_SHIP_DEF.maxHp,
    armor: TUTORIAL_SHIP_DEF.armor ?? 0,
    gold: 0,
    kills: 0,
    stormFury: 0,
    inSafeZone: false,
    lastCombatTime: -999,
    heatedBonus: PLAYER_COMBAT_BALANCE.baseHeatedBonus,
    tutorial: {
      distanceSailed: 0,
      sailTime: 0,
      volleysFired: 0,
      barrelsDestroyed: 0,
      stepSailDone: false,
      stepFireDone: false,
      stepDockDone: false,
    },
    toastText: '',
    toastTone: 'info', // 'info' | 'warn' | 'gold' | 'danger'
    toastTimer: 0,
    hitMarkerTimer: 0,
    shipyardOpen: false,
    transitioning: false,
  };

  const emitToast = (text, tone = 'info', duration = 3.2) => {
    state.toastText = text;
    state.toastTone = tone;
    state.toastTimer = duration;
    for (const fn of listeners.onToast) fn(text, tone, duration);
  };

  return {
    state,
    getShipDefById: (id) => PLAYER_SHIPS.find((s) => s.id === id) || PLAYER_SHIPS[0],
    onEnterMainWorld: (fn) => listeners.onEnterMainWorld.push(fn),
    onToast: (fn) => listeners.onToast.push(fn),
    onHitMarker: (fn) => listeners.onHitMarker.push(fn),
    showToast: emitToast,
    triggerHitMarker(isKill = false) {
      state.hitMarkerTimer = isKill ? 0.36 : 0.20;
      for (const fn of listeners.onHitMarker) fn(isKill);
    },
    markCombat(elapsedTime) {
      state.lastCombatTime = elapsedTime;
    },
    isInCombat(elapsedTime) {
      return elapsedTime - state.lastCombatTime < COMBAT_LOCK_SECONDS;
    },
    getCombatLockRemaining(elapsedTime) {
      return Math.max(0, COMBAT_LOCK_SECONDS - (elapsedTime - state.lastCombatTime));
    },
    canOpenShipyard(elapsedTime) {
      return state.mode === 'main' && state.inSafeZone && !this.isInCombat(elapsedTime);
    },
    setActiveShip(shipDef, restoreFullHp = true) {
      const resolved = applyPlayerCombatProfile(shipDef);
      state.currentShipDef = resolved;
      const ratio = state.maxHp > 0 ? state.hp / state.maxHp : 1;
      state.maxHp = resolved.maxHp;
      state.armor = resolved.armor ?? 0;
      state.hp = restoreFullHp ? resolved.maxHp : Math.max(1, Math.round(resolved.maxHp * ratio));
    },
    damagePlayer(amount, elapsedTime, armorScale = 1.0) {
      if (state.inSafeZone) return false;
      state.lastCombatTime = elapsedTime;
      const finalDmg =
        armorScale > 0
          ? computePlayerIncomingDamage(amount, state.armor, armorScale)
          : Math.max(0, Math.round(amount));
      if (finalDmg <= 0) return false;
      state.hp = Math.max(0, state.hp - finalDmg);
      return state.hp <= 0;
    },
    getHeatedShotBonus() {
      return computeHeatedCrateBonus(state.heatedBonus);
    },
    healPlayer(fraction) {
      const gained = Math.round(state.maxHp * fraction);
      state.hp = Math.min(state.maxHp, state.hp + gained);
      state.heatedBonus = Math.min(30, state.heatedBonus + 4);
      return gained;
    },
    recordHitFury(amount = 8) {
      state.stormFury = Math.min(100, state.stormFury + amount);
    },
    recordKill(enemyDef) {
      state.kills += 1;
      state.gold += enemyDef.goldReward || 100;
      state.stormFury = Math.min(100, state.stormFury + 30);
      this.triggerHitMarker(true);
      emitToast(`Sunk ${enemyDef.name}! +${enemyDef.goldReward} Gold`, 'gold', 3.8);
    },
    recordTutorialSail(distDelta, dt, hasInput) {
      if (state.mode !== 'tutorial' || state.tutorial.stepSailDone) return;
      state.tutorial.distanceSailed += distDelta;
      if (hasInput) state.tutorial.sailTime += dt;
      if (state.tutorial.distanceSailed >= 26 || state.tutorial.sailTime >= 2.2) {
        state.tutorial.stepSailDone = true;
        emitToast('Helm mastered! Fire cannons (K / L / Space) at powder barrels.', 'info', 3.5);
      }
    },
    recordTutorialVolley() {
      if (state.mode !== 'tutorial') return;
      state.tutorial.volleysFired += 1;
      if (!state.tutorial.stepFireDone && state.tutorial.volleysFired >= 2) {
        state.tutorial.stepFireDone = true;
        emitToast('Broadsides ready! Sail inside the golden Harbor Dock lanterns.', 'info', 3.5);
      }
    },
    recordTutorialBarrelHit() {
      if (state.mode !== 'tutorial') return;
      state.tutorial.barrelsDestroyed += 1;
      if (!state.tutorial.stepFireDone) {
        state.tutorial.stepFireDone = true;
        emitToast('Direct hit! Now moor inside the golden Harbor Dock lanterns.', 'gold', 3.6);
      }
    },
    async enterMainWorld(reason = 'complete') {
      if (state.mode === 'main' || state.transitioning) return;
      state.transitioning = true;
      state.mode = 'main';
      state.tutorial.stepSailDone = true;
      state.tutorial.stepFireDone = true;
      state.tutorial.stepDockDone = true;
      for (const fn of listeners.onEnterMainWorld) {
        await fn(reason);
      }
      state.transitioning = false;
      emitToast(
        reason === 'skip'
          ? 'Open World unlocked! Armed Schooner ready at Harbor Dock. Press [B] for Shipyard.'
          : 'Tutorial Complete! Upgraded to Armed Schooner. Press [B] at dock to switch ships.',
        'gold',
        4.6
      );
    },
    update(dt) {
      if (state.toastTimer > 0) {
        state.toastTimer = Math.max(0, state.toastTimer - dt);
        if (state.toastTimer === 0) state.toastText = '';
      }
      if (state.hitMarkerTimer > 0) {
        state.hitMarkerTimer = Math.max(0, state.hitMarkerTimer - dt);
      }
      // Storm Focus / Fury slowly cools down gently when out of combat
      if (state.stormFury > 0) {
        state.stormFury = Math.max(0, state.stormFury - dt * 1.4);
      }
    },
  };
}
