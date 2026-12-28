/**
 * Lightweight 2D Land/Rock/Dock Signed Distance Field (SDF) + Capsule Collision Engine.
 * - Built ONCE at loading from real island heightfields, cliff/boulder footprints, and pier rect.
 * - O(1) bilinear SDF distance & smooth outward normal lookup (zero per-frame allocations).
 * - Exact 2D segment-vs-segment capsule collision (player-enemy, enemy-enemy) with mass weighting.
 * - Per-pair 1.5 s damage cooldown, 20% top-speed threshold, 3%..15% max HP damage scaling.
 */

const GRID_RES = 256;
const WORLD_HALF = 920; // covers [-920, +920] m -> 7.19 m/cell
const WORLD_SPAN = WORLD_HALF * 2;
const CELL_SIZE = WORLD_SPAN / GRID_RES;
const PAIR_COOLDOWN_SEC = 1.5;

/**
 * Exact closest-points distance between two 2D line segments A1-B1 and A2-B2.
 * Writes result into `out` ({ dist, nx, nz, cx, cz }) where (nx, nz) points from 2 -> 1.
 */
function closestSegmentPair2D(a1x, a1z, b1x, b1z, a2x, a2z, b2x, b2z, out) {
  const d1x = b1x - a1x, d1z = b1z - a1z;
  const d2x = b2x - a2x, d2z = b2z - a2z;
  const rx = a1x - a2x, rz = a1z - a2z;

  const a = d1x * d1x + d1z * d1z;
  const e = d2x * d2x + d2z * d2z;
  const f = d2x * rx + d2z * rz;

  let s = 0, t = 0;
  const EPS = 1e-6;
  if (a <= EPS && e <= EPS) {
    s = 0; t = 0;
  } else if (a <= EPS) {
    s = 0;
    t = Math.max(0, Math.min(1, f / e));
  } else {
    const c = d1x * rx + d1z * rz;
    if (e <= EPS) {
      t = 0;
      s = Math.max(0, Math.min(1, -c / a));
    } else {
      const b = d1x * d2x + d1z * d2z;
      const denom = a * e - b * b;
      s = denom > EPS ? Math.max(0, Math.min(1, (b * f - c * e) / denom)) : 0;
      t = (b * s + f) / e;
      if (t < 0) {
        t = 0;
        s = Math.max(0, Math.min(1, -c / a));
      } else if (t > 1) {
        t = 1;
        s = Math.max(0, Math.min(1, (b - c) / a));
      }
    }
  }

  const p1x = a1x + d1x * s, p1z = a1z + d1z * s;
  const p2x = a2x + d2x * t, p2z = a2z + d2z * t;
  const dx = p1x - p2x, dz = p1z - p2z;
  const dist = Math.hypot(dx, dz);

  if (dist > 1e-5) {
    out.nx = dx / dist;
    out.nz = dz / dist;
  } else {
    const len1 = Math.hypot(d1x, d1z) || 1;
    out.nx = -d1z / len1;
    out.nz = d1x / len1;
  }
  out.dist = dist;
  out.cx = (p1x + p2x) * 0.5;
  out.cz = (p1z + p2z) * 0.5;
}

/**
 * Exact collision damage scaling strictly per spec:
 *  - Below 20% of top speed -> 0
 *  - 20% to 100%+ of top speed -> 3% to 15% of target maxHp
 */
export function computeImpactDamage(impactSpeed, refTopSpeed, maxHp) {
  const top = Math.max(1.0, refTopSpeed || 13.5);
  const threshold = top * 0.20;
  if (impactSpeed < threshold) return 0;
  const t = Math.min(1.0, (impactSpeed - threshold) / (top * 0.80));
  const pct = 0.03 + t * 0.12;
  return Math.max(1, Math.round(maxHp * pct));
}

function computeDistancePass(solid, targetVal, outDist) {
  const INF = 1e6;
  for (let i = 0; i < GRID_RES * GRID_RES; i++) {
    outDist[i] = solid[i] === targetVal ? 0 : INF;
  }
  const cOrth = CELL_SIZE;
  const cDiag = CELL_SIZE * 1.41421356;

  for (let z = 0; z < GRID_RES; z++) {
    const row = z * GRID_RES;
    for (let x = 0; x < GRID_RES; x++) {
      const idx = row + x;
      let d = outDist[idx];
      if (x > 0) d = Math.min(d, outDist[idx - 1] + cOrth);
      if (z > 0) {
        d = Math.min(d, outDist[idx - GRID_RES] + cOrth);
        if (x > 0) d = Math.min(d, outDist[idx - GRID_RES - 1] + cDiag);
        if (x < GRID_RES - 1) d = Math.min(d, outDist[idx - GRID_RES + 1] + cDiag);
      }
      outDist[idx] = d;
    }
  }

  for (let z = GRID_RES - 1; z >= 0; z--) {
    const row = z * GRID_RES;
    for (let x = GRID_RES - 1; x >= 0; x--) {
      const idx = row + x;
      let d = outDist[idx];
      if (x < GRID_RES - 1) d = Math.min(d, outDist[idx + 1] + cOrth);
      if (z < GRID_RES - 1) {
        d = Math.min(d, outDist[idx + GRID_RES] + cOrth);
        if (x < GRID_RES - 1) d = Math.min(d, outDist[idx + GRID_RES + 1] + cDiag);
        if (x > 0) d = Math.min(d, outDist[idx + GRID_RES - 1] + cDiag);
      }
      outDist[idx] = d;
    }
  }
}

/**
 * Builds the unified 2D land/rock/dock SDF grid ONCE from real world shapes.
 */
export function buildLandCollisionGrid({
  islands = [],
  horizonMountains = [],
  getGroundHeight,
  rockShapes = [],
  dockRect = null,
}) {
  const solid = new Uint8Array(GRID_RES * GRID_RES);
  const worldToIdx = (w) => Math.floor((w + WORLD_HALF) / CELL_SIZE);

  const stampDisc = (cx, cz, rad) => {
    const x0 = Math.max(0, worldToIdx(cx - rad));
    const x1 = Math.min(GRID_RES - 1, worldToIdx(cx + rad));
    const z0 = Math.max(0, worldToIdx(cz - rad));
    const z1 = Math.min(GRID_RES - 1, worldToIdx(cz + rad));
    const rSq = rad * rad;
    for (let z = z0; z <= z1; z++) {
      const wz = -WORLD_HALF + (z + 0.5) * CELL_SIZE;
      const dz = wz - cz;
      const row = z * GRID_RES;
      for (let x = x0; x <= x1; x++) {
        const wx = -WORLD_HALF + (x + 0.5) * CELL_SIZE;
        const dx = wx - cx;
        if (dx * dx + dz * dz <= rSq) solid[row + x] = 1;
      }
    }
  };

  const stampRotEllipse = (cx, cz, halfX, halfZ, rotY) => {
    const maxR = Math.max(halfX, halfZ);
    const x0 = Math.max(0, worldToIdx(cx - maxR));
    const x1 = Math.min(GRID_RES - 1, worldToIdx(cx + maxR));
    const z0 = Math.max(0, worldToIdx(cz - maxR));
    const z1 = Math.min(GRID_RES - 1, worldToIdx(cz + maxR));
    const cosR = Math.cos(rotY);
    const sinR = Math.sin(rotY);
    const invX = 1.0 / Math.max(0.5, halfX);
    const invZ = 1.0 / Math.max(0.5, halfZ);

    for (let z = z0; z <= z1; z++) {
      const wz = -WORLD_HALF + (z + 0.5) * CELL_SIZE;
      const dz = wz - cz;
      const row = z * GRID_RES;
      for (let x = x0; x <= x1; x++) {
        const wx = -WORLD_HALF + (x + 0.5) * CELL_SIZE;
        const dx = wx - cx;
        const lx = (dx * cosR - dz * sinR) * invX;
        const lz = (dx * sinR + dz * cosR) * invZ;
        if (lx * lx + lz * lz <= 1.0) solid[row + x] = 1;
      }
    }
  };

  // 1. Real island & horizon mountain heights (exact shoreline y > -0.35)
  const allTerrain = [...islands, ...horizonMountains];
  for (const isl of allTerrain) {
    const bound = isl.radius * 1.25;
    const x0 = Math.max(0, worldToIdx(isl.x - bound));
    const x1 = Math.min(GRID_RES - 1, worldToIdx(isl.x + bound));
    const z0 = Math.max(0, worldToIdx(isl.z - bound));
    const z1 = Math.min(GRID_RES - 1, worldToIdx(isl.z + bound));
    for (let z = z0; z <= z1; z++) {
      const wz = -WORLD_HALF + (z + 0.5) * CELL_SIZE;
      const row = z * GRID_RES;
      for (let x = x0; x <= x1; x++) {
        const wx = -WORLD_HALF + (x + 0.5) * CELL_SIZE;
        if (getGroundHeight(isl, wx, wz) > -0.35) solid[row + x] = 1;
      }
    }
  }

  // 2. Real photogrammetry cliff & boulder rotated footprints
  for (const rk of rockShapes) {
    if (rk.rx && rk.rz) stampRotEllipse(rk.x, rk.z, rk.rx, rk.rz, rk.ry || 0);
    else stampDisc(rk.x, rk.z, rk.r || 4);
  }

  // 3. Harbor wooden pier solid footprint (keeps southern safe-zone harbor ring easily reachable!)
  if (dockRect) {
    const x0 = Math.max(0, worldToIdx(dockRect.x - dockRect.halfW));
    const x1 = Math.min(GRID_RES - 1, worldToIdx(dockRect.x + dockRect.halfW));
    const z0 = Math.max(0, worldToIdx(dockRect.z - dockRect.halfL));
    const z1 = Math.min(GRID_RES - 1, worldToIdx(dockRect.z + dockRect.halfL));
    for (let z = z0; z <= z1; z++) {
      const row = z * GRID_RES;
      for (let x = x0; x <= x1; x++) solid[row + x] = 1;
    }
  }

  const distToSolid = new Float32Array(GRID_RES * GRID_RES);
  const distToWater = new Float32Array(GRID_RES * GRID_RES);
  computeDistancePass(solid, 1, distToSolid);
  computeDistancePass(solid, 0, distToWater);

  const sdf = new Float32Array(GRID_RES * GRID_RES);
  for (let i = 0; i < GRID_RES * GRID_RES; i++) {
    sdf[i] = solid[i] === 1 ? -distToWater[i] : distToSolid[i];
  }

  function sampleRaw(wx, wz) {
    const fx = (wx + WORLD_HALF) / CELL_SIZE - 0.5;
    const fz = (wz + WORLD_HALF) / CELL_SIZE - 0.5;
    const ix = Math.max(0, Math.min(GRID_RES - 2, Math.floor(fx)));
    const iz = Math.max(0, Math.min(GRID_RES - 2, Math.floor(fz)));
    const tx = Math.max(0, Math.min(1, fx - ix));
    const tz = Math.max(0, Math.min(1, fz - iz));
    const i00 = iz * GRID_RES + ix;
    const d00 = sdf[i00];
    const d10 = sdf[i00 + 1];
    const d01 = sdf[i00 + GRID_RES];
    const d11 = sdf[i00 + GRID_RES + 1];
    return (d00 + (d10 - d00) * tx) * (1 - tz) + (d01 + (d11 - d01) * tx) * tz;
  }

  function queryLandSDF(wx, wz, out) {
    const eps = CELL_SIZE * 0.65;
    const d = sampleRaw(wx, wz);
    const gx = sampleRaw(wx + eps, wz) - sampleRaw(wx - eps, wz);
    const gz = sampleRaw(wx, wz + eps) - sampleRaw(wx, wz - eps);
    const gLen = Math.hypot(gx, gz);
    if (out) {
      out.dist = d;
      if (gLen > 1e-4) {
        out.nx = gx / gLen;
        out.nz = gz / gLen;
      } else {
        const toC = Math.hypot(-wx, -wz) || 1;
        out.nx = -wx / toC;
        out.nz = -wz / toC;
      }
      return out;
    }
    return d;
  }

  return {
    sdf,
    gridRes: GRID_RES,
    cellSize: CELL_SIZE,
    worldHalf: WORLD_HALF,
    queryLandSDF,
  };
}

/**
 * Resolves solid capsule-vs-land and capsule-vs-capsule collisions across player
 * and all alive/recently-sinking enemy warships, with anti-tunneling sub-steps,
 * glancing slides, 1.5 s per-pair damage cooldown, and feedback hooks.
 */
export function createCollisionManager(landGrid, hooks = {}) {
  const pairCooldowns = new Map();
  const _sdfOut = { dist: 0, nx: 0, nz: 1 };
  const _segOut = { dist: 0, nx: 1, nz: 0, cx: 0, cz: 0 };

  function canTriggerPairDamage(pairKey, elapsedTime) {
    const last = pairCooldowns.get(pairKey);
    if (last !== undefined && elapsedTime - last < PAIR_COOLDOWN_SEC) return false;
    pairCooldowns.set(pairKey, elapsedTime);
    return true;
  }

  function getShipCapsuleWorld(shipObj) {
    const cap = shipObj.capsule;
    const fwd = shipObj.forward;
    const pos = shipObj.position;
    const r = cap ? cap.radius : Math.max(3.5, (shipObj.beam || 8) * 0.45);
    const hs = cap ? cap.halfSegment : Math.max(4.0, (shipObj.length || 30) * 0.35 - r);
    const offZ = cap ? cap.centerOffsetZ : 0;
    const cx = pos.x + fwd.x * offZ;
    const cz = pos.z + fwd.z * offZ;
    return {
      ax: cx - fwd.x * hs,
      az: cz - fwd.z * hs,
      bx: cx + fwd.x * hs,
      bz: cz + fwd.z * hs,
      cx,
      cz,
      r,
    };
  }

  function resolveShipVsLand(shipObj) {
    if (!landGrid) return null;
    const pos = shipObj.position;
    const vel = shipObj.velocity;
    let bestPen = 0;
    let bestNx = 0, bestNz = 0;
    let hitX = pos.x, hitZ = pos.z;

    for (let iter = 0; iter < 3; iter++) {
      const cap = getShipCapsuleWorld(shipObj);
      const pts = [
        [cap.ax, cap.az],
        [cap.cx, cap.cz],
        [cap.bx, cap.bz],
      ];
      let iterPen = 0;
      let moveX = 0, moveZ = 0;

      for (const [px, pz] of pts) {
        landGrid.queryLandSDF(px, pz, _sdfOut);
        const pen = cap.r + 0.35 - _sdfOut.dist;
        if (pen > 0 && pen > iterPen) {
          iterPen = pen;
          moveX = _sdfOut.nx * pen;
          moveZ = _sdfOut.nz * pen;
          if (pen > bestPen) {
            bestPen = pen;
            bestNx = _sdfOut.nx;
            bestNz = _sdfOut.nz;
            hitX = px - _sdfOut.nx * Math.max(0, _sdfOut.dist);
            hitZ = pz - _sdfOut.nz * Math.max(0, _sdfOut.dist);
          }
        }
      }

      if (iterPen > 0) {
        pos.x += moveX;
        pos.z += moveZ;
      } else {
        break;
      }
    }

    // World boundary clamp inside ocean edge (890 m)
    const r = Math.hypot(pos.x, pos.z);
    if (r > 890) {
      const nx = -pos.x / r;
      const nz = -pos.z / r;
      pos.x = -nx * 890;
      pos.z = -nz * 890;
      if (bestPen === 0) {
        bestPen = r - 890;
        bestNx = nx;
        bestNz = nz;
        hitX = pos.x;
        hitZ = pos.z;
      }
    }

    if (bestPen <= 0) return null;

    let impactSpeed = 0;
    if (vel) {
      const vn = vel.x * bestNx + vel.z * bestNz;
      if (vn < 0) {
        impactSpeed = -vn;
        // Stop motion into obstacle, preserve 92% tangential speed for glancing slides!
        vel.x = (vel.x - bestNx * vn) * 0.92;
        vel.z = (vel.z - bestNz * vn) * 0.92;
      }
    }
    return {
      hit: true,
      impactSpeed,
      nx: bestNx,
      nz: bestNz,
      impactPos: { x: hitX, y: Math.max(1.8, pos.y + 2.2), z: hitZ },
    };
  }

  function resolveAllCollisions(player, enemies, elapsedTime, dt) {
    const activeShips = [player];
    for (const e of enemies) {
      if (e.state === 'alive' || (e.state === 'sinking' && e.sinkTimer < 2.2)) {
        activeShips.push(e);
      }
    }

    let maxStepDist = 0;
    for (const s of activeShips) {
      maxStepDist = Math.max(maxStepDist, Math.abs(s.speed || 0) * dt);
    }
    const subSteps = Math.max(1, Math.min(4, Math.ceil(maxStepDist / 1.8)));

    // Pre-step movement rewind fraction is handled externally; resolve full positions iteratively
    // plus catch fast head-on sweeps cleanly across subSteps.
    for (let st = 0; st < subSteps; st++) {
      // 1. Ship-vs-Land for every ship
      for (const s of activeShips) {
        s.velocity.x = s.forward.x * s.speed;
        s.velocity.z = s.forward.z * s.speed;

        const landHit = resolveShipVsLand(s);
        if (landHit) {
          const newFwdSpeed = s.velocity.x * s.forward.x + s.velocity.z * s.forward.z;
          const speedDrop = landHit.impactSpeed > s.maxSpeed * 0.2 ? 0.55 : 0.85;
          if (Math.abs(newFwdSpeed) < Math.abs(s.speed)) {
            s.speed = newFwdSpeed * speedDrop + s.speed * 0.12 * (1 - speedDrop);
          }

          if (landHit.impactSpeed > 1.0) {
            const pairKey = `${s.id}:land`;
            if (canTriggerPairDamage(pairKey, elapsedTime)) {
              const dmg = computeImpactDamage(landHit.impactSpeed, s.maxSpeed, s.maxHp);
              if (hooks.onShipLandImpact) {
                hooks.onShipLandImpact(s, landHit.impactSpeed, dmg, landHit.impactPos, landHit.nx, landHit.nz);
              }
            }
          }
        }
      }

      // 2. Capsule-vs-Capsule ship pairs (player-enemy & enemy-enemy)
      for (let i = 0; i < activeShips.length; i++) {
        const a = activeShips[i];
        for (let j = i + 1; j < activeShips.length; j++) {
          const b = activeShips[j];
          const ca = getShipCapsuleWorld(a);
          const cb = getShipCapsuleWorld(b);

          const maxR = ca.r + cb.r + ca.halfSegment + cb.halfSegment + 6;
          const cdx = ca.cx - cb.cx, cdz = ca.cz - cb.cz;
          if (cdx * cdx + cdz * cdz > maxR * maxR) continue;

          closestSegmentPair2D(ca.ax, ca.az, ca.bx, ca.bz, cb.ax, cb.az, cb.bx, cb.bz, _segOut);
          const minDist = ca.r + cb.r;
          const pen = minDist - _segOut.dist;
          if (pen <= 0) continue;

          const nx = _segOut.nx;
          const nz = _segOut.nz;

          const massA = Math.max(100, a.mass || a.maxHp || 800);
          const massB = Math.max(100, b.mass || b.maxHp || 800);
          const invSum = 1.0 / (massA + massB);
          const shareA = massB * invSum;
          const shareB = massA * invSum;

          // Smooth overlap separation
          a.position.x += nx * pen * shareA;
          a.position.z += nz * pen * shareA;
          b.position.x -= nx * pen * shareB;
          b.position.z -= nz * pen * shareB;

          const vAx = a.forward.x * a.speed, vAz = a.forward.z * a.speed;
          const vBx = b.forward.x * b.speed, vBz = b.forward.z * b.speed;
          const relVn = (vAx - vBx) * nx + (vAz - vBz) * nz;

          if (relVn < 0) {
            const closingSpeed = -relVn;
            const impulse = closingSpeed * 1.12;
            const newVAx = (vAx + nx * impulse * shareA) * 0.94;
            const newVAz = (vAz + nz * impulse * shareA) * 0.94;
            const newVBx = (vBx - nx * impulse * shareB) * 0.94;
            const newVBz = (vBz - nz * impulse * shareB) * 0.94;

            a.speed = newVAx * a.forward.x + newVAz * a.forward.z;
            b.speed = newVBx * b.forward.x + newVBz * b.forward.z;

            if (closingSpeed > 1.0) {
              const idA = String(a.id);
              const idB = String(b.id);
              const pairKey = idA < idB ? `${idA}:${idB}` : `${idB}:${idA}`;
              if (canTriggerPairDamage(pairKey, elapsedTime)) {
                const refTop = Math.max(a.maxSpeed || 13.5, b.maxSpeed || 13.5);
                const dmgA = computeImpactDamage(closingSpeed, refTop, a.maxHp);
                const dmgB = computeImpactDamage(closingSpeed, refTop, b.maxHp);
                const impactPos = {
                  x: _segOut.cx,
                  y: Math.max(2.0, (a.position.y + b.position.y) * 0.5 + 2.5),
                  z: _segOut.cz,
                };
                if (hooks.onShipShipImpact) {
                  hooks.onShipShipImpact(a, b, closingSpeed, dmgA, dmgB, impactPos, nx, nz);
                }
              }
            }
          }
        }
      }
    }
  }

  return {
    landGrid,
    resolveAllCollisions,
    queryLandSDF: landGrid ? landGrid.queryLandSDF : () => 999,
    getShipCapsuleWorld,
  };
}
