/**
 * Single Source of Truth for Enemy Naval Combat Balance, Hull-Size Hierarchy,
 * Armor Mitigation, Volley Stagger, Projectile Ballistics, and Medium-Range AI.
 *
 * Hierarchy guarantee: small < medium < large < boss across:
 *   maxHp, armor, effectiveHp, perCannonDamage, volleyDamage, volleyDPS,
 *   projectileSpeed, leadFactor, aggroEnter, aggroExit, and leashRadius.
 *
 * Player ships (in src/gameState.js) are NEVER modified or nerfed here.
 */

export const AI_STATES = Object.freeze({
  PATROL: 'PATROL',
  APPROACH: 'APPROACH',
  ENGAGE_BROADSIDE: 'ENGAGE_BROADSIDE',
  RECOVER: 'RECOVER',
});

export const COMBAT_BALANCE = Object.freeze({
  gravity: 14.5,

  // Global damage floor so even heavy-armor bosses always visibly take damage from any shot
  minDamageFloor: 6,
  minDamageRatio: 0.15,

  // Pack-firing stagger & subtle pre-shot lantern telegraph (zero extra meshes/UI)
  packStaggerRadius: 155,
  packStaggerGapSec: 0.85,
  telegraphDurationSec: 0.55,
  telegraphLanternBoost: 0.90, // added multiplier peak (1.0 -> 1.90x existing bulb HDR)

  // Enemy pool cap & projectile lifetime
  maxEnemyProjectiles: 48,
  projectileMaxAgeSec: 5.5,
  barrelSplashArmorFactor: 0.5, // powder keg blasts partially bypass hull armor (explosive shock)

  // Broadside alignment & firing envelope
  broadsideMinSideDot: 0.44,
  targetHullAimHeight: 3.2,
  targetMinFlightSec: 0.22,
  targetMaxFlightSec: 4.0,
  targetMaxVy: 28.0,
  targetMinVy: -8.0,

  // Shared AI timers & steering hysteresis
  patrolSpeedFactor: 0.58,
  approachSpeedFactor: 1.0,
  engageSpeedFactor: 0.90,
  recoverSpeedFactor: -0.38,
  engageReapproachFactor: 1.18, // exit ENGAGE -> APPROACH hysteresis multiplier on preferredMax
  provokedAggroSec: 16.0, // stay aggressively engaged for 16s after player hits enemy
  blockedCheckSec: 1.6,
  blockedMinMoveMeters: 2.2,
  recoverDurationSec: 1.5,
  harborAvoidBuffer: 26,
  harborRetreatOffset: 92,
  shipAvoidRange: 58,
  shipAvoidLanePad: 15,
  landAvoidClearPad: 15,
  landAvoidNearDist: 30,
  landAvoidFarDist: 56,

  // Strict size/tier hierarchy: small < medium < large < boss
  hullClasses: Object.freeze({
    small: Object.freeze({
      key: 'small',
      label: 'Small Raider',
      maxHp: 620,
      armor: 0.14,              // 14% mitigation (effective HP: 721)
      perCannonDamage: 52,      // 2/side => 104 volley
      cannonsPerSide: 2,
      reloadTime: 2.95,         // ~35.3 raw DPS
      projectileSpeed: 36,
      leadFactor: 0.38,
      scatter: 3.2,
      aggroEnter: 195,
      aggroExit: 265,
      leashRadius: 380,
      fireRange: 145,
      preferredMin: 36,
      preferredMax: 58,
      preferredDist: 46,
      approachLeadMaxSec: 1.8,
      maxTurnFactor: 1.05,
    }),
    medium: Object.freeze({
      key: 'medium',
      label: 'Medium Gun-Brig',
      maxHp: 1320,
      armor: 0.24,              // 24% mitigation (effective HP: 1,737)
      perCannonDamage: 55,      // 4/side => 220 volley
      cannonsPerSide: 4,
      reloadTime: 3.35,         // ~65.7 raw DPS
      projectileSpeed: 41,
      leadFactor: 0.56,
      scatter: 2.6,
      aggroEnter: 225,
      aggroExit: 300,
      leashRadius: 420,
      fireRange: 165,
      preferredMin: 48,
      preferredMax: 72,
      preferredDist: 60,
      approachLeadMaxSec: 2.1,
      maxTurnFactor: 1.0,
    }),
    large: Object.freeze({
      key: 'large',
      label: 'Large War Galleon',
      maxHp: 2300,
      armor: 0.35,              // 35% mitigation (effective HP: 3,538)
      perCannonDamage: 59,      // 6/side => 354 volley
      cannonsPerSide: 6,
      reloadTime: 3.75,         // ~94.4 raw DPS
      projectileSpeed: 46,
      leadFactor: 0.72,
      scatter: 2.1,
      aggroEnter: 260,
      aggroExit: 340,
      leashRadius: 480,
      fireRange: 190,
      preferredMin: 60,
      preferredMax: 88,
      preferredDist: 74,
      approachLeadMaxSec: 2.4,
      maxTurnFactor: 1.0,
    }),
    boss: Object.freeze({
      key: 'boss',
      label: 'Boss Dreadnought',
      maxHp: 4800,
      armor: 0.45,              // 45% mitigation (effective HP: 8,727)
      perCannonDamage: 66,      // 8/side => 528 volley
      cannonsPerSide: 8,
      reloadTime: 4.10,         // ~128.8 raw DPS
      projectileSpeed: 52,
      leadFactor: 0.88,
      scatter: 1.65,
      aggroEnter: 300,
      aggroExit: 395,
      leashRadius: 560,
      fireRange: 215,
      preferredMin: 72,
      preferredMax: 104,
      preferredDist: 86,
      approachLeadMaxSec: 2.6,
      maxTurnFactor: 1.0,
    }),
  }),
});

/**
 * Classifies an enemy hull strictly into 'small' | 'medium' | 'large' | 'boss'
 * using existing metadata (`isBoss`, `tier`) validated against XZ hull dimensions.
 */
export function classifyEnemyHull(def, dimensions = null) {
  if (def?.isBoss || def?.tier >= 4) return COMBAT_BALANCE.hullClasses.boss;

  const hullLen = dimensions
    ? Math.max(dimensions.length || 0, dimensions.beam || 0)
    : (def?.length || 28);

  if (def?.tier === 3 || hullLen >= 39) return COMBAT_BALANCE.hullClasses.large;
  if (def?.tier === 2 || hullLen >= 32) return COMBAT_BALANCE.hullClasses.medium;
  return COMBAT_BALANCE.hullClasses.small;
}

/**
 * Applies tier armor mitigation with a guaranteed minimum damage floor so every
 * hit registers visibly. Pass `armorScale = 0` for exact collision % damage or
 * `0.5` for explosive barrel blasts.
 */
export function computeMitigatedDamage(rawDamage, armor, armorScale = 1.0) {
  const safeRaw = Math.max(0, Number(rawDamage) || 0);
  if (safeRaw <= 0) return 0;
  const effArmor = Math.max(0, Math.min(0.85, (armor || 0) * armorScale));
  const floor = Math.max(COMBAT_BALANCE.minDamageFloor, safeRaw * COMBAT_BALANCE.minDamageRatio);
  const mitigated = safeRaw * (1 - effArmor);
  return Math.max(1, Math.round(Math.max(mitigated, Math.min(safeRaw, floor))));
}

/**
 * Resolves enemy broadside volley specs cleanly from central config + actual gun count.
 */
export function resolveEnemyCombatStats(def, dimensions = null) {
  const cls = classifyEnemyHull(def, dimensions);
  const cannons = Math.max(1, cls.cannonsPerSide || def?.cannonsPerSide || 2);
  const volleyDamage = cls.perCannonDamage * cannons;
  return {
    ...cls,
    cannonsPerSide: cannons,
    volleyDamage,
    rawDps: volleyDamage / cls.reloadTime,
    effectiveHp: Math.round(cls.maxHp / (1 - cls.armor)),
  };
}
