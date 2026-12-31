import * as THREE from 'three/webgpu';
import { getWaveHeightAt, createShipWakeRibbon } from './ocean.js';
import { spawnOceanSplash } from './splash.js';
import { loadEnhancedShip } from './shipEnhancer.js';
import { ENEMY_TIERS, HARBOR_DOCK_POS, HARBOR_SAFE_RADIUS } from './gameState.js';
import { runWithConcurrency } from './safeLoad.js';
import { updateHullMaskSlot } from './hullMask.js';
import { createBuoyancyState, resetBuoyancyState, stepHullBuoyancy } from './buoyancy.js';
import {
  AI_STATES,
  COMBAT_BALANCE,
  computeMitigatedDamage,
  resolveEnemyCombatStats,
} from './config/combatBalance.js';

const GRAVITY = COMBAT_BALANCE.gravity;

/**
 * Enemy Fleet Roster across all 4 escalating tiers:
 *  - 2x Tier 1 Crimson Corsair Cutter (patrols near islands in pairs)
 *  - 2x Tier 2 Marauder Gun-Brig (circles player for broadsides)
 *  - 1x Tier 3 Cursed Ghost Galleon (heavy eerie green-lit galleon)
 *  - 1x Tier 4 Boss Leviathan Pirate Dreadnought (colossal outer-storm boss)
 */
const SPAWN_MANIFEST = [
  { tierIdx: 0, x: 165, z: -200, patrolRadius: 75, patrolAngle: 0.4 },
  { tierIdx: 0, x: 195, z: -155, patrolRadius: 75, patrolAngle: 1.8 },
  { tierIdx: 1, x: -245, z: -165, patrolRadius: 95, patrolAngle: 2.3 },
  { tierIdx: 1, x: 265, z: 195, patrolRadius: 95, patrolAngle: 0.9 },
  { tierIdx: 2, x: -315, z: 235, patrolRadius: 110, patrolAngle: 4.1 },
  { tierIdx: 3, x: 105, z: 385, patrolRadius: 130, patrolAngle: 5.0 },
];

/**
 * Spawns and manages all 4 tiers of patrolling enemy warships, their live
 * Gerstner buoyancy, AI broadside combat, world-space HP bars, fiery sinking
 * cinematics, gold/crate drops, and respawns.
 */
export async function createEnemies(scene, gameState, world, hooks = {}) {
  const hpOverlay = document.getElementById('enemy-hp-overlay');
  const group = new THREE.Group();
  group.name = 'EnemyWarshipFleet';
  scene.add(group);

  const shotGeo = new THREE.SphereGeometry(0.28, 8, 8);
  const enemyShotMat = new THREE.MeshStandardNodeMaterial({
    color: 0x3b1202,
    emissive: new THREE.Color(4.5, 1.4, 0.32),
    roughness: 0.25,
  });

  const enemies = [];
  const enemyProjectiles = [];
  const enemyProjPool = [];
  const tmpPos = new THREE.Vector3();
  const tmpProj = new THREE.Vector3();
  const tmpFireDir = new THREE.Vector3();
  const tmpLocalSide = new THREE.Vector3();
  const _aiSdf = { dist: 999, nx: 0, nz: 1 };
  let lockedEnemy = null;
  let lastDamagedEnemy = null;
  let lastDamagedTime = -999;
  let latestElapsed = 0;

  function acquireProjMesh() {
    if (enemyProjPool.length > 0) {
      const m = enemyProjPool.pop();
      m.visible = true;
      return m;
    }
    const m = new THREE.Mesh(shotGeo, enemyShotMat);
    scene.add(m);
    return m;
  }

  function releaseProjMesh(m) {
    m.visible = false;
    enemyProjPool.push(m);
  }

  // Load all 6 enemy warships with bounded concurrency=2 so HTTP/1.1 pool stays healthy
  const visuals = await runWithConcurrency(
    SPAWN_MANIFEST.map((spec) => () => {
      const def = ENEMY_TIERS[spec.tierIdx];
      return loadEnhancedShip(def, {
        isPlayer: false,
        sailTheme: def.sailTheme,
        lanternColor: def.lanternColor,
        lanternHDR: def.lanternHDR,
      });
    }),
    2
  );
  const fallbackCount = visuals.filter((v) => v?.usedFallback).length;
  console.log(
    `[enemies] Loaded ${visuals.length}/${SPAWN_MANIFEST.length} enemy warships` +
    (fallbackCount > 0 ? ` (${fallbackCount} fallback hull${fallbackCount === 1 ? '' : 's'})` : ' (all native GLBs isolated).')
  );

  for (let i = 0; i < SPAWN_MANIFEST.length; i++) {
    const spec = SPAWN_MANIFEST[i];
    const def = ENEMY_TIERS[spec.tierIdx];
    const visual = visuals[i];

    const pivot = new THREE.Group();
    pivot.name = `Enemy_${def.id}_${i}`;
    pivot.position.set(spec.x, 0, spec.z);
    pivot.add(visual.hullGroup);

    // Mount invisible muzzle anchors flush to enemy hull perimeter
    const portAnchors = visual.muzzleData.portTips.map((tip) => {
      const a = new THREE.Object3D();
      a.position.copy(tip);
      visual.hullGroup.add(a);
      return a;
    });
    const starboardAnchors = visual.muzzleData.starboardTips.map((tip) => {
      const a = new THREE.Object3D();
      a.position.copy(tip);
      visual.hullGroup.add(a);
      return a;
    });

    // Top-center sumi-e Enemy Warship Bar replaces scattered floating HP boxes
    const hpEl = null;
    const fillEl = null;

    const wakeRibbon = createShipWakeRibbon(scene, {
      name: `EnemyWake_${def.id}_${i}`,
      beam: visual.dimensions.beam,
      halfLength: visual.dimensions.length * 0.5,
    });

    group.add(pivot);

    const combat = resolveEnemyCombatStats(def, visual.dimensions);

    enemies.push({
      id: i,
      def,
      spec,
      combat,
      pivot,
      position: pivot.position,
      hullGroup: visual.hullGroup,
      wakeRibbon,
      lanterns: visual.lanterns,
      uWindTime: visual.uWindTime,
      uShipSpeed: visual.uShipSpeed,
      portAnchors,
      starboardAnchors,
      dimensions: visual.dimensions,
      capsule: visual.capsule,
      hullMask: visual.hullMask,
      mass: combat.maxHp,
      maxSpeed: def.maxSpeed,
      beam: visual.dimensions.beam,
      length: visual.dimensions.length,
      velocity: new THREE.Vector3(),
      aiState: AI_STATES.PATROL,
      orbitDir: i % 2 === 0 ? 1 : -1,
      provokedUntil: -999,
      avoidSide: 1,
      avoidTimer: 0,
      recoverTimer: 0,
      recoverDir: 1,
      stuckTimer: 0,
      stuckAnchorX: spec.x,
      stuckAnchorZ: spec.z,
      hitRadius: Math.max(8.5, visual.dimensions.length * 0.42),
      collisionRadius: Math.max(6.8, visual.dimensions.beam * 0.65),
      hp: combat.maxHp,
      maxHp: combat.maxHp,
      armor: combat.armor,
      heading: Math.atan2(-spec.x, -spec.z),
      speed: def.maxSpeed * COMBAT_BALANCE.patrolSpeedFactor,
      patrolCenterX: spec.x,
      patrolCenterZ: spec.z,
      patrolAngle: spec.patrolAngle,
      reloadTimer: 1.2 + i * 0.45 + Math.random() * 0.9,
      telegraphTimer: 0,
      telegraphPort: true,
      state: 'alive', // 'alive' | 'sinking' | 'respawning'
      sinkTimer: 0,
      sinkSide: Math.random() > 0.5 ? 1 : -1,
      respawnTimer: 0,
      smokeTimer: 0,
      curHeave: 0,
      curPitch: 0,
      curRoll: 0,
      buoyancy: createBuoyancyState(0),
      hpEl,
      fillEl,
      barHeight: Math.max(15, visual.dimensions.height * 0.72),
      forward: new THREE.Vector3(0, 0, 1),
      port: new THREE.Vector3(1, 0, 0),
    });
  }

  function damageEnemy(enemy, rawAmount, hitPos, elapsedTime, armorScale = 1.0) {
    if (enemy.state !== 'alive') return;
    const finalDmg =
      armorScale > 0
        ? computeMitigatedDamage(rawAmount, enemy.armor, armorScale)
        : Math.max(1, Math.round(rawAmount));
    if (finalDmg <= 0) return;

    enemy.hp = Math.max(0, enemy.hp - finalDmg);
    enemy.provokedUntil = elapsedTime + COMBAT_BALANCE.provokedAggroSec;
    lastDamagedEnemy = enemy;
    lastDamagedTime = elapsedTime;
    gameState.markCombat(elapsedTime);
    if (typeof gameState.recordHitFury === 'function') {
      gameState.recordHitFury(8);
    }
    gameState.triggerHitMarker(enemy.hp <= 0);

    if (hooks.onImpactBurst) {
      hooks.onImpactBurst(hitPos || enemy.pivot.position, 0.72);
    }

    if (enemy.hp <= 0) {
      if (lockedEnemy === enemy) lockedEnemy = null;
      if (lastDamagedEnemy === enemy) lastDamagedEnemy = null;
      enemy.state = 'sinking';
      enemy.aiState = AI_STATES.PATROL;
      enemy.telegraphTimer = 0;
      enemy.sinkTimer = 0;
      gameState.recordKill(enemy.def);
      world.spawnSupplyCrateAt(enemy.pivot.position.x, enemy.pivot.position.z, true);
      if (hooks.onExplosion) {
        hooks.onExplosion(enemy.pivot.position.clone().add(new THREE.Vector3(0, 4.5, 0)), enemy.def.isBoss ? 2.4 : 1.5);
      }
      spawnOceanSplash(
        scene,
        new THREE.Vector3(enemy.pivot.position.x, getWaveHeightAt(enemy.pivot.position.x, enemy.pivot.position.z, elapsedTime), enemy.pivot.position.z),
        enemy.def.isBoss ? 2.2 : 1.45,
        enemy.def.lanternColor
      );
    }
  }

  function checkProjectileHit(projectile, elapsedTime, damage) {
    for (const e of enemies) {
      if (e.state !== 'alive') continue;
      const dx = projectile.pos.x - e.pivot.position.x;
      const dz = projectile.pos.z - e.pivot.position.z;
      const dy = projectile.pos.y - (e.pivot.position.y + e.dimensions.height * 0.22);
      if (dx * dx + dz * dz < e.hitRadius * e.hitRadius && Math.abs(dy) < e.dimensions.height * 0.65) {
        damageEnemy(e, damage, projectile.pos.clone(), elapsedTime, 1.0);
        return true;
      }
    }
    return false;
  }

  function applySplashDamage(centerPos, radius, maxDamage, elapsedTime) {
    for (const e of enemies) {
      if (e.state !== 'alive') continue;
      const d = Math.hypot(e.pivot.position.x - centerPos.x, e.pivot.position.z - centerPos.z);
      if (d <= radius) {
        const falloff = 1.0 - (d / radius) * 0.55;
        damageEnemy(
          e,
          Math.round(maxDamage * falloff),
          e.pivot.position.clone().add(new THREE.Vector3(0, 4, 0)),
          elapsedTime,
          COMBAT_BALANCE.barrelSplashArmorFactor
        );
      }
    }
  }

  function staggerNearbyPack(shooter) {
    const radSq = COMBAT_BALANCE.packStaggerRadius * COMBAT_BALANCE.packStaggerRadius;
    let slot = 1;
    for (const other of enemies) {
      if (other === shooter || other.state !== 'alive') continue;
      const dx = other.pivot.position.x - shooter.pivot.position.x;
      const dz = other.pivot.position.z - shooter.pivot.position.z;
      if (dx * dx + dz * dz > radSq) continue;
      const minGap = COMBAT_BALANCE.packStaggerGapSec * slot;
      if (other.telegraphTimer <= 0 && other.reloadTimer < minGap) {
        other.reloadTimer = minGap + Math.random() * 0.25;
        slot++;
      }
    }
  }

  function fireEnemyVolley(enemy, anchors, isPort, playerPos, playerVel) {
    enemy.hullGroup.updateMatrixWorld(true);
    tmpLocalSide.set(isPort ? 1 : -1, 0, 0).normalize();
    tmpFireDir.copy(tmpLocalSide).transformDirection(enemy.hullGroup.matrixWorld).normalize();

    const c = enemy.combat;
    const perShotDmg = Math.max(
      COMBAT_BALANCE.minDamageFloor,
      Math.round(c.volleyDamage / Math.max(1, anchors.length))
    );
    const pvx = playerVel ? playerVel.x : 0;
    const pvz = playerVel ? playerVel.z : 0;
    const aimY = playerPos.y + COMBAT_BALANCE.targetHullAimHeight;

    for (const a of anchors) {
      if (enemyProjectiles.length >= COMBAT_BALANCE.maxEnemyProjectiles) break;
      a.getWorldPosition(tmpPos);

      // Lead prediction + exact ballistic arc so enemy broadsides hit reliably at medium range
      const d0 = Math.hypot(playerPos.x - tmpPos.x, playerPos.z - tmpPos.z);
      let flightT = THREE.MathUtils.clamp(
        d0 / c.projectileSpeed,
        COMBAT_BALANCE.targetMinFlightSec,
        COMBAT_BALANCE.targetMaxFlightSec
      );
      const leadX = playerPos.x + pvx * flightT * c.leadFactor;
      const leadZ = playerPos.z + pvz * flightT * c.leadFactor;
      const dLead = Math.hypot(leadX - tmpPos.x, leadZ - tmpPos.z);
      flightT = THREE.MathUtils.clamp(
        dLead / c.projectileSpeed,
        COMBAT_BALANCE.targetMinFlightSec,
        COMBAT_BALANCE.targetMaxFlightSec
      );

      let vx = (leadX - tmpPos.x) / flightT;
      let vz = (leadZ - tmpPos.z) / flightT;
      const hLen = Math.hypot(vx, vz) || 1;
      // Ensure shots always leave the facing broadside cleanly rather than clipping own hull
      const sideDot = (vx * tmpFireDir.x + vz * tmpFireDir.z) / hLen;
      if (sideDot < 0.25) {
        vx = tmpFireDir.x * c.projectileSpeed;
        vz = tmpFireDir.z * c.projectileSpeed;
      }

      const vy = THREE.MathUtils.clamp(
        (aimY - tmpPos.y + 0.5 * GRAVITY * flightT * flightT) / flightT,
        COMBAT_BALANCE.targetMinVy,
        COMBAT_BALANCE.targetMaxVy
      );

      const ball = acquireProjMesh();
      ball.position.copy(tmpPos);
      enemyProjectiles.push({
        mesh: ball,
        pos: tmpPos.clone(),
        vel: new THREE.Vector3(
          vx + (Math.random() - 0.5) * c.scatter,
          vy + (Math.random() - 0.5) * (c.scatter * 0.42),
          vz + (Math.random() - 0.5) * c.scatter
        ),
        damage: perShotDmg,
        age: 0,
      });
    }

    if (hooks.onEnemyFire) {
      hooks.onEnemyFire(tmpPos.clone(), isPort ? -0.6 : 0.6);
    }
  }

  function toggleTargetLock(playerPos) {
    const aliveInRange = enemies
      .filter((e) => e.state === 'alive')
      .map((e) => ({
        enemy: e,
        dist: Math.hypot(e.pivot.position.x - playerPos.x, e.pivot.position.z - playerPos.z),
      }))
      .filter((entry) => entry.dist < 420)
      .sort((a, b) => a.dist - b.dist);

    if (!aliveInRange.length) {
      lockedEnemy = null;
      return null;
    }

    if (!lockedEnemy || lockedEnemy.state !== 'alive') {
      lockedEnemy = aliveInRange[0].enemy;
      return lockedEnemy;
    }

    const curIdx = aliveInRange.findIndex((entry) => entry.enemy === lockedEnemy);
    if (curIdx === aliveInRange.length - 1) {
      lockedEnemy = null;
      return null;
    }
    lockedEnemy = aliveInRange[curIdx + 1].enemy;
    return lockedEnemy;
  }

  function clearTargetLock() {
    if (!lockedEnemy) return false;
    lockedEnemy = null;
    return true;
  }

  function getTierBadge(def) {
    if (def.isBoss || def.tier === 4) return 'TIER IV LEVIATHAN BOSS';
    if (def.tier === 3) return 'TIER III CURSED GALLEON';
    if (def.tier === 2) return 'TIER II GUN-BRIG';
    return 'TIER I RAIDER';
  }

  const _radarBlipsPool = [];
  const _radarBlipsOut = [];
  const _hullContactsPool = [];
  const _hullContactsOut = [];
  return {
    enemies,
    checkProjectileHit,
    applySplashDamage,
    applyCollisionDamage(enemy, dmg, impactPos, elapsedTime) {
      if (!enemy || dmg <= 0) return;
      damageEnemy(enemy, dmg, impactPos, elapsedTime, 0.0);
    },
    toggleTargetLock,
    clearTargetLock,
    getLockedEnemy: () => (lockedEnemy && lockedEnemy.state === 'alive' ? lockedEnemy : null),
    getActiveEnemyBarInfo(playerPos) {
      // Priority 1: manually locked enemy (T)
      let candidate = lockedEnemy && lockedEnemy.state === 'alive' ? lockedEnemy : null;

      // Priority 2: enemy damaged by player within last 12s
      if (
        !candidate &&
        lastDamagedEnemy &&
        lastDamagedEnemy.state === 'alive' &&
        latestElapsed - lastDamagedTime < 12.0
      ) {
        candidate = lastDamagedEnemy;
      }

      // Priority 3: closest alive enemy within active combat range (< 220 units)
      if (!candidate) {
        let bestDist = 220;
        for (const e of enemies) {
          if (e.state !== 'alive') continue;
          const d = Math.hypot(e.pivot.position.x - playerPos.x, e.pivot.position.z - playerPos.z);
          if (d < bestDist) {
            bestDist = d;
            candidate = e;
          }
        }
      }

      if (!candidate) return null;
      return {
        id: candidate.id,
        name: candidate.def.name,
        tier: candidate.def.tier,
        tierBadge: getTierBadge(candidate.def),
        isBoss: !!candidate.def.isBoss,
        isLocked: candidate === lockedEnemy,
        hp: candidate.hp,
        maxHp: candidate.maxHp,
        distance: Math.round(
          Math.hypot(candidate.pivot.position.x - playerPos.x, candidate.pivot.position.z - playerPos.z)
        ),
      };
    },
    getReticleEnemies(playerPos) {
      const out = [];
      for (const e of enemies) {
        if (e.state !== 'alive') continue;
        const dist = Math.hypot(e.pivot.position.x - playerPos.x, e.pivot.position.z - playerPos.z);
        const isLocked = e === lockedEnemy;
        const isDamaged = e.hp < e.maxHp;
        if (isLocked || isDamaged || dist < 260) {
          out.push({
            id: e.id,
            name: e.def.name,
            tier: e.def.tier,
            isBoss: !!e.def.isBoss,
            isLocked,
            hp: e.hp,
            maxHp: e.maxHp,
            distance: Math.round(dist),
            x: e.pivot.position.x,
            y: e.pivot.position.y + e.dimensions.height * 0.25,
            z: e.pivot.position.z,
            topY: e.pivot.position.y + e.barHeight,
          });
        }
      }
      // Draw locked target last so it always renders cleanly above overlapping markers
      out.sort((a, b) => (a.isLocked ? 1 : 0) - (b.isLocked ? 1 : 0));
      return out;
    },
    getRadarBlips: () => {
      _radarBlipsOut.length = 0;
      for (let i = 0; i < enemies.length; i++) {
        const e = enemies[i];
        if (e.state !== 'alive') continue;
        let obj = _radarBlipsPool[_radarBlipsOut.length];
        if (!obj) {
          obj = { x: 0, z: 0, isBoss: false, isLocked: false };
          _radarBlipsPool[_radarBlipsOut.length] = obj;
        }
        obj.x = e.pivot.position.x;
        obj.z = e.pivot.position.z;
        obj.isBoss = !!e.def.isBoss;
        obj.isLocked = e === lockedEnemy;
        _radarBlipsOut.push(obj);
      }
      return _radarBlipsOut;
    },
    getHullContacts: () => {
      _hullContactsOut.length = 0;
      for (let i = 0; i < enemies.length; i++) {
        const e = enemies[i];
        if (e.state !== 'alive' && e.state !== 'sinking') continue;
        let obj = _hullContactsPool[_hullContactsOut.length];
        if (!obj) {
          obj = { x: 0, z: 0, halfBeam: 0, halfLen: 0, fwdX: 0, fwdZ: 1, rightX: 1, rightZ: 0 };
          _hullContactsPool[_hullContactsOut.length] = obj;
        }
        obj.x = e.pivot.position.x;
        obj.z = e.pivot.position.z;
        obj.halfBeam = Math.max(3.2, e.dimensions.beam * 0.46);
        obj.halfLen = Math.max(8.5, e.dimensions.length * 0.46);
        obj.fwdX = e.forward.x;
        obj.fwdZ = e.forward.z;
        obj.rightX = e.port.x;
        obj.rightZ = e.port.z;
        _hullContactsOut.push(obj);
      }
      return _hullContactsOut;
    },
    update(dt, elapsedTime, camera, playerShip, onPlayerDefeated, options = null) {
      latestElapsed = elapsedTime;
      const playerPos = playerShip.position;
      const playerVel = playerShip.getVelocity ? playerShip.getVelocity() : null;
      const inMainMode = gameState.state.mode === 'main';
      const externalCollisions = !!options?.externalCollisions;
      const queryLandSDF = world.queryLandSDF || null;

      for (const e of enemies) {
        if (e.state === 'respawning') {
          if (e.hpEl) e.hpEl.hidden = true;
          updateHullMaskSlot(e.id + 1, null, null, false);
          e.respawnTimer -= dt;
          if (e.respawnTimer <= 0) {
            e.state = 'alive';
            e.hp = e.maxHp;
            e.aiState = AI_STATES.PATROL;
            e.provokedUntil = -999;
            e.telegraphTimer = 0;
            e.reloadTimer = 1.4 + e.id * 0.4;
            e.pivot.position.set(e.spec.x, 0, e.spec.z);
            e.hullGroup.rotation.set(0, 0, 0);
            e.pivot.visible = true;
            resetBuoyancyState(e.buoyancy, 0);
            e.wakeRibbon.reset();
            e.recoverTimer = 0;
            e.stuckTimer = 0;
            e.stuckAnchorX = e.spec.x;
            e.stuckAnchorZ = e.spec.z;
          }
          continue;
        }

        if (e.state === 'sinking') {
          if (e.hpEl) e.hpEl.hidden = true;
          e.wakeRibbon.update(elapsedTime, dt, e.pivot.position, e.forward, e.port, 0, e.def.maxSpeed);
          e.sinkTimer += dt;
          const t = Math.min(1, e.sinkTimer / 5.5);
          const wy = getWaveHeightAt(e.pivot.position.x, e.pivot.position.z, elapsedTime);
          e.pivot.position.y = wy - t * e.dimensions.height * 0.72;
          e.hullGroup.rotation.z = e.sinkSide * t * 0.75;
          e.hullGroup.rotation.x = -t * 0.25;
          e.hullGroup.updateMatrixWorld(true);
          // Let seawater naturally flood inside hull once ship starts going under
          updateHullMaskSlot(e.id + 1, e.hullGroup, e.hullMask, e.sinkTimer < 0.35);
          e.smokeTimer -= dt;
          if (e.smokeTimer <= 0) {
            e.smokeTimer = 0.55;
            if (hooks.onImpactBurst) {
              hooks.onImpactBurst(
                new THREE.Vector3(
                  e.pivot.position.x + (Math.random() - 0.5) * 6,
                  Math.max(wy + 1.0, e.pivot.position.y + 4.5),
                  e.pivot.position.z + (Math.random() - 0.5) * 8
                ),
                0.65
              );
            }
          }
          if (t >= 1) {
            e.state = 'respawning';
            e.respawnTimer = e.def.isBoss ? 55 : 32;
            e.pivot.visible = false;
            updateHullMaskSlot(e.id + 1, null, null, false);
          }
          continue;
        }

        // ── Alive 4-State Medium-Range Engagement AI: PATROL / APPROACH / ENGAGE_BROADSIDE / RECOVER ──
        const c = e.combat;
        const dxP = playerPos.x - e.pivot.position.x;
        const dzP = playerPos.z - e.pivot.position.z;
        const distP = Math.hypot(dxP, dzP);
        const distFromSpawn = Math.hypot(e.pivot.position.x - e.patrolCenterX, e.pivot.position.z - e.patrolCenterZ);
        const playerSafe = gameState.state.inSafeZone;
        const provoked = elapsedTime < e.provokedUntil;
        const canAggro = inMainMode && !playerSafe && distFromSpawn <= c.leashRadius;

        // Hysteresis state transitions (prevents flickering on range edges)
        if (e.aiState !== AI_STATES.RECOVER) {
          if (!canAggro) {
            e.aiState = AI_STATES.PATROL;
          } else if (e.aiState === AI_STATES.PATROL) {
            if (distP <= c.aggroEnter || provoked) {
              e.aiState = distP <= c.preferredMax ? AI_STATES.ENGAGE_BROADSIDE : AI_STATES.APPROACH;
            }
          } else if (e.aiState === AI_STATES.APPROACH) {
            if (distP > c.aggroExit && !provoked) {
              e.aiState = AI_STATES.PATROL;
            } else if (distP <= c.preferredMax) {
              e.aiState = AI_STATES.ENGAGE_BROADSIDE;
            }
          } else if (e.aiState === AI_STATES.ENGAGE_BROADSIDE) {
            if (distP > c.aggroExit && !provoked) {
              e.aiState = AI_STATES.PATROL;
            } else if (distP > c.preferredMax * COMBAT_BALANCE.engageReapproachFactor) {
              e.aiState = AI_STATES.APPROACH;
            }
          }
        }

        // Blocked / stuck timer -> RECOVER (reverse & steer out into open channel)
        if (e.aiState === AI_STATES.RECOVER) {
          e.recoverTimer -= dt;
          if (e.recoverTimer <= 0) {
            e.aiState = canAggro && (distP <= c.aggroExit || provoked)
              ? (distP <= c.preferredMax ? AI_STATES.ENGAGE_BROADSIDE : AI_STATES.APPROACH)
              : AI_STATES.PATROL;
            e.stuckTimer = 0;
            e.stuckAnchorX = e.pivot.position.x;
            e.stuckAnchorZ = e.pivot.position.z;
          }
        } else {
          e.stuckTimer += dt;
          if (e.stuckTimer >= COMBAT_BALANCE.blockedCheckSec) {
            const moved = Math.hypot(e.pivot.position.x - e.stuckAnchorX, e.pivot.position.z - e.stuckAnchorZ);
            e.stuckAnchorX = e.pivot.position.x;
            e.stuckAnchorZ = e.pivot.position.z;
            e.stuckTimer = 0;
            if (moved < COMBAT_BALANCE.blockedMinMoveMeters) {
              e.aiState = AI_STATES.RECOVER;
              e.recoverTimer = COMBAT_BALANCE.recoverDurationSec;
              e.recoverDir = Math.random() > 0.5 ? 1 : -1;
            }
          }
        }

        const shouldEngage = inMainMode && !playerSafe && (e.aiState === AI_STATES.APPROACH || e.aiState === AI_STATES.ENGAGE_BROADSIDE);
        let targetX = e.patrolCenterX + Math.cos(e.patrolAngle) * e.spec.patrolRadius;
        let targetZ = e.patrolCenterZ + Math.sin(e.patrolAngle) * e.spec.patrolRadius;
        let desiredSpeed = e.def.maxSpeed * COMBAT_BALANCE.patrolSpeedFactor;

        if (e.aiState === AI_STATES.APPROACH) {
          // Actively intercept moving player toward broadside distance
          const interceptT = Math.min(c.approachLeadMaxSec, distP / Math.max(6, e.def.maxSpeed * 1.4));
          const leadPx = playerPos.x + (playerVel ? playerVel.x : 0) * interceptT * 0.55;
          const leadPz = playerPos.z + (playerVel ? playerVel.z : 0) * interceptT * 0.55;
          targetX = leadPx;
          targetZ = leadPz;
          desiredSpeed = e.def.maxSpeed * COMBAT_BALANCE.approachSpeedFactor;
        } else if (e.aiState === AI_STATES.ENGAGE_BROADSIDE) {
          // Orbit player smoothly at preferred broadside ring, holding min/max distance
          const angFromPlayer = Math.atan2(e.pivot.position.z - playerPos.z, e.pivot.position.x - playerPos.x);
          const orbitAng = angFromPlayer + e.orbitDir * 0.62;
          let ringDist = c.preferredDist;
          if (distP < c.preferredMin) ringDist = c.preferredMax * 0.96;
          targetX = playerPos.x + Math.cos(orbitAng) * ringDist;
          targetZ = playerPos.z + Math.sin(orbitAng) * ringDist;
          desiredSpeed = e.def.maxSpeed * COMBAT_BALANCE.engageSpeedFactor;
        } else if (e.aiState === AI_STATES.PATROL) {
          e.patrolAngle += dt * 0.14;
        }

        // Keep enemies completely outside Harbor Safe Zone (radius + buffer)
        const hx = e.pivot.position.x - HARBOR_DOCK_POS.x;
        const hz = e.pivot.position.z - HARBOR_DOCK_POS.z;
        const hDist = Math.hypot(hx, hz);
        if (hDist < HARBOR_SAFE_RADIUS + COMBAT_BALANCE.harborAvoidBuffer && hDist > 0.01) {
          targetX = HARBOR_DOCK_POS.x + (hx / hDist) * (HARBOR_SAFE_RADIUS + COMBAT_BALANCE.harborRetreatOffset);
          targetZ = HARBOR_DOCK_POS.z + (hz / hDist) * (HARBOR_SAFE_RADIUS + COMBAT_BALANCE.harborRetreatOffset);
        }

        let desiredHeading = Math.atan2(targetX - e.pivot.position.x, targetZ - e.pivot.position.z);

        // Steering during RECOVER vs. live obstacle avoidance in PATROL/APPROACH/ENGAGE_BROADSIDE
        if (e.aiState === AI_STATES.RECOVER) {
          if (queryLandSDF) {
            queryLandSDF(e.pivot.position.x, e.pivot.position.z, _aiSdf);
            desiredHeading = Math.atan2(_aiSdf.nx, _aiSdf.nz);
          } else {
            desiredHeading = e.heading + e.recoverDir * 1.1;
          }
          desiredSpeed = e.def.maxSpeed * COMBAT_BALANCE.recoverSpeedFactor;
        } else {
          if (e.avoidTimer > 0) e.avoidTimer -= dt;
          if (queryLandSDF) {
            const clearMargin = (e.capsule?.radius || e.collisionRadius) + COMBAT_BALANCE.landAvoidClearPad;
            const dNear = queryLandSDF(
              e.pivot.position.x + e.forward.x * COMBAT_BALANCE.landAvoidNearDist,
              e.pivot.position.z + e.forward.z * COMBAT_BALANCE.landAvoidNearDist
            );
            const dFar = queryLandSDF(
              e.pivot.position.x + e.forward.x * COMBAT_BALANCE.landAvoidFarDist,
              e.pivot.position.z + e.forward.z * COMBAT_BALANCE.landAvoidFarDist
            );
            if (dNear < clearMargin || dFar < clearMargin * 1.15) {
              if (e.avoidTimer <= 0) {
                const lAng = e.heading + 0.62;
                const rAng = e.heading - 0.62;
                const dLeft = queryLandSDF(e.pivot.position.x + Math.sin(lAng) * 40, e.pivot.position.z + Math.cos(lAng) * 40);
                const dRight = queryLandSDF(e.pivot.position.x + Math.sin(rAng) * 40, e.pivot.position.z + Math.cos(rAng) * 40);
                e.avoidSide = dLeft >= dRight ? 1 : -1;
                e.avoidTimer = 0.7;
              }
              const urgency = THREE.MathUtils.clamp(1.0 - Math.min(dNear, dFar) / (clearMargin * 1.2), 0.35, 1.0);
              desiredHeading = e.heading + e.avoidSide * (0.75 + urgency * 0.65);
              if (dNear < clearMargin * 0.55) desiredSpeed *= 0.68;
            }
          }

          // Ship-to-ship flank avoidance (prevents pack bunching & clipping)
          for (const other of enemies) {
            if (other === e || other.state !== 'alive') continue;
            const ox = other.pivot.position.x - e.pivot.position.x;
            const oz = other.pivot.position.z - e.pivot.position.z;
            const fwdDot = ox * e.forward.x + oz * e.forward.z;
            if (fwdDot > 4 && fwdDot < COMBAT_BALANCE.shipAvoidRange) {
              const sideDot = ox * e.port.x + oz * e.port.z;
              const lane = (e.capsule?.radius || 6) + (other.capsule?.radius || 6) + COMBAT_BALANCE.shipAvoidLanePad;
              if (Math.abs(sideDot) < lane) {
                desiredHeading = e.heading + (sideDot >= 0 ? -0.9 : 0.9);
                break;
              }
            }
          }
          if (distP < 52 && distP > 8) {
            const fwdDot = dxP * e.forward.x + dzP * e.forward.z;
            if (fwdDot > 4) {
              const sideDot = dxP * e.port.x + dzP * e.port.z;
              const lane = (e.capsule?.radius || 6) + (playerShip.capsule?.radius || 6) + 10;
              if (Math.abs(sideDot) < lane) {
                desiredHeading = e.heading + (sideDot >= 0 ? -0.92 : 0.92);
              }
            }
          }
        }

        let diff = desiredHeading - e.heading;
        while (diff > Math.PI) diff -= Math.PI * 2;
        while (diff < -Math.PI) diff += Math.PI * 2;
        const maxTurn = e.def.turnRate * (e.aiState === AI_STATES.RECOVER ? 1.4 : c.maxTurnFactor) * dt;
        e.heading += THREE.MathUtils.clamp(diff, -maxTurn, maxTurn);
        e.speed += (desiredSpeed - e.speed) * (1 - Math.exp(-dt * 1.4));

        e.forward.set(Math.sin(e.heading), 0, Math.cos(e.heading));
        e.port.set(Math.cos(e.heading), 0, -Math.sin(e.heading));
        e.velocity.set(e.forward.x * e.speed, 0, e.forward.z * e.speed);
        e.pivot.position.x += e.velocity.x * dt;
        e.pivot.position.z += e.velocity.z * dt;

        if (!externalCollisions) {
          world.resolveIslandCollision(e.pivot.position, e.collisionRadius, null);
        }

        // 5-point mass-damped fixed-timestep FFT buoyancy (center, bow, stern, port, starboard)
        const px = e.pivot.position.x;
        const pz = e.pivot.position.z;
        stepHullBuoyancy(e.buoyancy, getWaveHeightAt, {
          x: px,
          z: pz,
          fwdX: e.forward.x,
          fwdZ: e.forward.z,
          portX: e.port.x,
          portZ: e.port.z,
          hullLength: e.dimensions.length,
          hullBeam: e.dimensions.beam,
          hullHeight: e.dimensions.height,
          dt,
          elapsedTime,
        });

        e.curHeave = e.buoyancy.heave;
        e.curPitch = e.buoyancy.pitch;
        e.curRoll = e.buoyancy.roll;

        e.pivot.position.y = e.curHeave;
        e.pivot.rotation.y = e.heading;
        e.hullGroup.rotation.x = e.curPitch;
        e.hullGroup.rotation.z = e.curRoll;
        e.hullGroup.updateMatrixWorld(true);
        updateHullMaskSlot(e.id + 1, e.hullGroup, e.hullMask, true);

        e.wakeRibbon.update(elapsedTime, dt, e.pivot.position, e.forward, e.port, e.speed, e.def.maxSpeed);

        // Drive live wind-billowing sails on enemy warships
        if (e.uWindTime) e.uWindTime.value = elapsedTime;
        if (e.uShipSpeed) e.uShipSpeed.value = e.speed;

        // Subtle pre-shot lantern telegraphing (zero extra meshes/lights) + staggered pack broadsides
        const telegraphBoost =
          e.telegraphTimer > 0
            ? (1.0 - e.telegraphTimer / COMBAT_BALANCE.telegraphDurationSec) * COMBAT_BALANCE.telegraphLanternBoost
            : 0;
        const flick = 0.92 + Math.sin(elapsedTime * 7.5 + e.id * 1.9) * 0.12 + telegraphBoost;
        for (const l of e.lanterns) {
          if (l.emissiveMats && l.emissiveMats.length > 0) {
            for (let ei = 0; ei < l.emissiveMats.length; ei++) {
              l.emissiveMats[ei].emissive.setRGB(l.hdrColor[0] * flick, l.hdrColor[1] * flick, l.hdrColor[2] * flick);
            }
          } else if (l.bulbMat?.emissive) {
            l.bulbMat.emissive.setRGB(l.hdrColor[0] * flick, l.hdrColor[1] * flick, l.hdrColor[2] * flick);
          }
        }

        if (e.telegraphTimer > 0) {
          e.telegraphTimer -= dt;
          if (!shouldEngage) {
            e.telegraphTimer = 0;
          } else if (e.telegraphTimer <= 0) {
            e.telegraphTimer = 0;
            const firePort = e.telegraphPort;
            fireEnemyVolley(e, firePort ? e.portAnchors : e.starboardAnchors, firePort, playerPos, playerVel);
            e.reloadTimer = c.reloadTime * (0.92 + Math.random() * 0.16);
          }
        } else if (shouldEngage) {
          e.reloadTimer -= dt;
          if (e.reloadTimer <= 0 && distP <= c.fireRange) {
            const toPX = dxP / Math.max(0.001, distP);
            const toPZ = dzP / Math.max(0.001, distP);
            const sideDot = toPX * e.port.x + toPZ * e.port.z;
            if (Math.abs(sideDot) >= COMBAT_BALANCE.broadsideMinSideDot) {
              e.telegraphPort = sideDot > 0;
              e.telegraphTimer = COMBAT_BALANCE.telegraphDurationSec;
              staggerNearbyPack(e);
            }
          }
        }

        // Update floating world-space HTML HP bar
        if (e.hpEl) {
          const showBar = (e.hp < e.maxHp || distP < 185) && inMainMode;
          if (!showBar) {
            e.hpEl.hidden = true;
          } else {
            tmpProj.set(px, e.pivot.position.y + e.barHeight, pz);
            tmpProj.project(camera);
            if (tmpProj.z > 1 || tmpProj.z < -1) {
              e.hpEl.hidden = true;
            } else {
              const sx = (tmpProj.x * 0.5 + 0.5) * window.innerWidth;
              const sy = (-tmpProj.y * 0.5 + 0.5) * window.innerHeight;
              e.hpEl.hidden = false;
              e.hpEl.style.transform = `translate(-50%, -100%) translate(${sx.toFixed(1)}px, ${sy.toFixed(1)}px)`;
              e.fillEl.style.width = `${Math.max(0, (e.hp / e.maxHp) * 100).toFixed(1)}%`;
            }
          }
        }
      }

      // Step enemy cannonballs & player hit detection
      for (let i = enemyProjectiles.length - 1; i >= 0; i--) {
        const p = enemyProjectiles[i];
        p.age += dt;
        p.vel.y -= GRAVITY * dt;
        p.pos.addScaledVector(p.vel, dt);
        p.mesh.position.copy(p.pos);

        // Hit player hull?
        const dx = p.pos.x - playerPos.x;
        const dz = p.pos.z - playerPos.z;
        const pRad = Math.max(7.2, playerShip.dimensions.length * 0.34);
        if (inMainMode && !gameState.state.inSafeZone && dx * dx + dz * dz < pRad * pRad && Math.abs(p.pos.y - (playerPos.y + 4)) < 8.5) {
          releaseProjMesh(p.mesh);
          enemyProjectiles.splice(i, 1);
          const dead = gameState.damagePlayer(p.damage, elapsedTime);
          playerShip.applyRecoilImpulse((Math.random() > 0.5 ? 1 : -1) * 0.14, -0.06);
          if (hooks.onImpactBurst) hooks.onImpactBurst(p.pos.clone(), 0.55);
          if (dead && onPlayerDefeated) onPlayerDefeated();
          continue;
        }

        const waveY = getWaveHeightAt(p.pos.x, p.pos.z, elapsedTime);
        if (p.pos.y <= waveY || p.age > COMBAT_BALANCE.projectileMaxAgeSec) {
          if (p.pos.y <= waveY) {
            p.pos.y = waveY;
            spawnOceanSplash(scene, p.pos, 0.65, 0xffaa66);
          }
          releaseProjMesh(p.mesh);
          enemyProjectiles.splice(i, 1);
        }
      }
    },
  };
}
