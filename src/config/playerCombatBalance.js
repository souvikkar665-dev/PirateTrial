/**
 * Single Source of Truth for PLAYER ship combat durability, armor mitigation,
 * volley damage, reload cadence, and Supply Crate heated-shot upgrade scaling.
 *
 * Parity target (same-level duels without touching or nerfing any enemy ship):
 *   - tutorial : Starter Wreck (tier 0)
 *   - low      : Armed Schooner (tier 1) vs Small Cutter
 *   - medium   : Heavy Brigantine (tier 2) / Merchant Raider Galleon (tier 3) vs Medium Gun-Brig
 *   - high     : Royal War Frigate (tier 4) / Black Flag Man-o'-War (tier 5) vs Large Ghost Galleon
 *   - boss     : Sovereign Dreadnought (tier 6) vs Boss Leviathan Dreadnought
 *
 * Zero enemy files, enemy stats, or enemy AI settings are referenced or modified here.
 */

export const PLAYER_COMBAT_BALANCE = Object.freeze({
  // Minimum incoming damage floor so even flagship armor always registers visible hits
  minDamageFloor: 6,
  minDamageRatio: 0.15,

  // Supply Crate upgrade scaling above starting heatedBonus (12 -> 30 max)
  baseHeatedBonus: 12,
  heatedUpgradePerPoint: 0.5, // +0 base, +2/ball per crate pickup, +9/ball max
  maxHeatedUpgradePerBall: 9,

  // Shipyard stat bar max HP denominator (matches Tier 6 flagship maxHp)
  shipyardArmorBarMaxHp: 4600,

  // Per-ship player combat profiles keyed by ship id
  ships: Object.freeze({
    tutorial_ghost: Object.freeze({
      band: 'tutorial',
      maxHp: 750,
      armor: 0.12,        // EHP: 852
      damageIron: 58,     // 3/side => 174 volley
      damageHeated: 98,   // 3/side => 294 volley
      reloadTime: 3.05,
    }),
    armed_schooner: Object.freeze({
      band: 'low',
      maxHp: 900,
      armor: 0.16,        // EHP: 1,071 (vs Small Cutter 721 EHP, survives 1v2 staggers!)
      damageIron: 66,     // 3/side => 198 volley
      damageHeated: 106,  // 3/side => 318 volley
      reloadTime: 2.60,   // 76.2 iron / 122.3 heated raw DPS
    }),
    heavy_brigantine: Object.freeze({
      band: 'medium',
      maxHp: 1350,
      armor: 0.24,        // EHP: 1,776 (~1:1 parity vs Medium Gun-Brig 1,737 EHP)
      damageIron: 72,     // 4/side => 288 volley
      damageHeated: 114,  // 4/side => 456 volley
      reloadTime: 2.80,   // 102.9 iron / 162.9 heated raw DPS
    }),
    merchant_raider_galleon: Object.freeze({
      band: 'medium',
      maxHp: 1800,
      armor: 0.30,        // EHP: 2,571 (bridges medium -> high)
      damageIron: 78,     // 5/side => 390 volley
      damageHeated: 122,  // 5/side => 610 volley
      reloadTime: 2.95,   // 132.2 iron / 206.8 heated raw DPS
    }),
    royal_war_frigate: Object.freeze({
      band: 'high',
      maxHp: 2350,
      armor: 0.35,        // EHP: 3,615 (~1:1 parity vs Large Ghost Galleon 3,538 EHP)
      damageIron: 84,     // 6/side => 504 volley
      damageHeated: 132,  // 6/side => 792 volley
      reloadTime: 3.10,   // 162.6 iron / 255.5 heated raw DPS
    }),
    black_flag_man_o_war: Object.freeze({
      band: 'high',
      maxHp: 3150,
      armor: 0.40,        // EHP: 5,250 (bridges high -> boss flagship)
      damageIron: 92,     // 7/side => 644 volley
      damageHeated: 142,  // 7/side => 994 volley
      reloadTime: 3.25,   // 198.2 iron / 305.8 heated raw DPS
    }),
    sovereign_dreadnought: Object.freeze({
      band: 'boss',
      maxHp: 4600,
      armor: 0.45,        // EHP: 8,364 (~1:1 flagship parity vs Boss Leviathan 8,727 EHP)
      damageIron: 102,    // 8/side => 816 volley
      damageHeated: 156,  // 8/side => 1,248 volley
      reloadTime: 3.45,   // 236.5 iron / 361.7 heated raw DPS
    }),
  }),
});

/**
 * Resolves the tuned combat block for a player ship definition without mutating
 * unrelated physics, visual, or model fields.
 */
export function resolvePlayerCombatProfile(shipDef) {
  const byId = shipDef?.id ? PLAYER_COMBAT_BALANCE.ships[shipDef.id] : null;
  if (byId) return byId;
  return {
    band: 'low',
    maxHp: shipDef?.maxHp ?? 900,
    armor: shipDef?.armor ?? 0.16,
    damageIron: shipDef?.damageIron ?? 66,
    damageHeated: shipDef?.damageHeated ?? 106,
    reloadTime: shipDef?.reloadTime ?? 2.60,
  };
}

/**
 * Applies player armor mitigation with a clean minimum damage floor so every
 * incoming hit registers. Pass `armorScale = 0` for exact % collision rules.
 */
export function computePlayerIncomingDamage(rawAmount, armor, armorScale = 1.0) {
  const safeRaw = Math.max(0, Number(rawAmount) || 0);
  if (safeRaw <= 0) return 0;
  const effArmor = Math.max(0, Math.min(0.85, (armor || 0) * armorScale));
  const floor = Math.max(
    PLAYER_COMBAT_BALANCE.minDamageFloor,
    safeRaw * PLAYER_COMBAT_BALANCE.minDamageRatio
  );
  const mitigated = safeRaw * (1 - effArmor);
  return Math.max(1, Math.round(Math.max(mitigated, Math.min(safeRaw, floor))));
}

/**
 * Converts Supply Crate heatedBonus progress (12..30) into extra damage per heated shot.
 */
export function computeHeatedCrateBonus(heatedBonus = PLAYER_COMBAT_BALANCE.baseHeatedBonus) {
  const delta = Math.max(0, (Number(heatedBonus) || 0) - PLAYER_COMBAT_BALANCE.baseHeatedBonus);
  return Math.min(
    PLAYER_COMBAT_BALANCE.maxHeatedUpgradePerBall,
    Math.round(delta * PLAYER_COMBAT_BALANCE.heatedUpgradePerPoint)
  );
}
