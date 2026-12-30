/**
 * Top-Right Integrated Circular Sea Chart (throttled 10 Hz 2D Canvas)
 * + Class-specific broadside player hull silhouette vector definitions.
 *
 * Performance:
 *  - World island/coastline silhouettes are baked ONCE into an offscreen canvas from `world.landGrid.sdf`.
 *  - Live chart redraws strictly at 10 Hz (every 100 ms), with zero per-frame allocations.
 *  - Rim cardinal ticks & heading pointer sit strictly on the outer bronze bezel (never crossing interior).
 */

const CHART_SIZE = 156;
const CHART_HALF = CHART_SIZE * 0.5;
const CHART_RANGE_M = 460; // World meters from chart center to inner rim edge
const REDRAW_INTERVAL_SEC = 0.10; // 10 Hz strict throttle

function drawMiniShip(ctx, x, y, headingRad, size, fill, stroke) {
  ctx.save();
  ctx.translate(x, y);
  // Game forward vector is (sin(h), 0, cos(h)); canvas +X is East (+world X), +Y is South (+world Z)
  ctx.rotate(Math.atan2(Math.cos(headingRad), Math.sin(headingRad)) + Math.PI * 0.5);
  ctx.beginPath();
  ctx.moveTo(0, -size * 1.15);          // sharp bow
  ctx.lineTo(size * 0.62, size * 0.15);  // starboard waist
  ctx.lineTo(size * 0.44, size * 0.92);  // starboard stern
  ctx.lineTo(-size * 0.44, size * 0.92); // port stern
  ctx.lineTo(-size * 0.62, size * 0.15); // port waist
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.lineWidth = 1.0;
  ctx.strokeStyle = stroke;
  ctx.stroke();
  ctx.restore();
}

function bakeWorldMapCanvas(landGrid) {
  if (!landGrid || !landGrid.sdf || !landGrid.gridRes) return null;
  const { sdf, gridRes } = landGrid;
  const off = document.createElement('canvas');
  off.width = gridRes;
  off.height = gridRes;
  const octx = off.getContext('2d');
  if (!octx) return null;

  const img = octx.createImageData(gridRes, gridRes);
  const data = img.data;

  for (let i = 0; i < gridRes * gridRes; i++) {
    const d = sdf[i];
    const p = i * 4;
    if (d <= -14) {
      // Deep interior island ridge (dark inked sepia-charcoal)
      data[p] = 46;
      data[p + 1] = 36;
      data[p + 2] = 24;
      data[p + 3] = 235;
    } else if (d <= -3.5) {
      // Island body (aged sepia-olive cartography fill)
      data[p] = 68;
      data[p + 1] = 55;
      data[p + 2] = 37;
      data[p + 3] = 225;
    } else if (d <= 1.2) {
      // Crisp inked coastline edge
      data[p] = 24;
      data[p + 1] = 17;
      data[p + 2] = 11;
      data[p + 3] = 250;
    } else if (d <= 14) {
      // Faint cartographic shallow contour hatching wash
      data[p] = 132;
      data[p + 1] = 108;
      data[p + 2] = 74;
      data[p + 3] = 58;
    } else {
      // Open sea -> transparent so aged parchment grain shows cleanly underneath
      data[p + 3] = 0;
    }
  }
  octx.putImageData(img, 0, 0);
  return off;
}

export function createSeaChart(landGrid, harborPos) {
  const canvas = document.getElementById('sea-chart-canvas');
  const rimPointer = document.getElementById('chart-rim-pointer');
  const coordReadout = document.getElementById('chart-coord-label');
  if (!canvas) {
    return { update() {}, dispose() {} };
  }

  const ctx = canvas.getContext('2d');
  const bakedMap = bakeWorldMapCanvas(landGrid);
  const worldHalf = landGrid?.worldHalf || 920;
  const worldSpan = worldHalf * 2;
  const pxPerMeter = CHART_HALF / CHART_RANGE_M;

  let accum = REDRAW_INTERVAL_SEC; // draw immediately on first frame
  let lastRimTransform = '';
  let lastCoordText = '';

  function redraw(playerPos, playerHeading, enemyList, lockedEnemy) {
    if (!ctx) return;
    ctx.clearRect(0, 0, CHART_SIZE, CHART_SIZE);

    ctx.save();
    // Clip strictly inside circular chart interior
    ctx.beginPath();
    ctx.arc(CHART_HALF, CHART_HALF, CHART_HALF - 1.5, 0, Math.PI * 2);
    ctx.clip();

    // Subtle faded rhumb-grid lines for authentic nautical parchment feel
    ctx.strokeStyle = 'rgba(34, 24, 15, 0.22)';
    ctx.lineWidth = 0.7;
    const gridStep = 180;
    const offX = ((-playerPos.x % gridStep) * pxPerMeter);
    const offZ = ((-playerPos.z % gridStep) * pxPerMeter);
    ctx.beginPath();
    for (let gx = offX - gridStep * pxPerMeter; gx <= CHART_SIZE + gridStep * pxPerMeter; gx += gridStep * pxPerMeter) {
      ctx.moveTo(gx, 0);
      ctx.lineTo(gx, CHART_SIZE);
    }
    for (let gz = offZ - gridStep * pxPerMeter; gz <= CHART_SIZE + gridStep * pxPerMeter; gz += gridStep * pxPerMeter) {
      ctx.moveTo(0, gz);
      ctx.lineTo(CHART_SIZE, gz);
    }
    ctx.stroke();

    // 1. Pre-baked island/landmass silhouettes centered on player ship (North-up)
    if (bakedMap) {
      const drawW = worldSpan * pxPerMeter;
      const drawX = CHART_HALF + (-worldHalf - playerPos.x) * pxPerMeter;
      const drawY = CHART_HALF + (-worldHalf - playerPos.z) * pxPerMeter;
      ctx.drawImage(bakedMap, drawX, drawY, drawW, drawW);
    }

    // 2. Harbor Safe Zone anchor ring (subtle brass dashed circle)
    if (harborPos) {
      const hx = CHART_HALF + (harborPos.x - playerPos.x) * pxPerMeter;
      const hz = CHART_HALF + (harborPos.z - playerPos.z) * pxPerMeter;
      ctx.beginPath();
      ctx.arc(hx, hz, Math.max(4, 48 * pxPerMeter), 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(214, 174, 78, 0.16)';
      ctx.fill();
      ctx.strokeStyle = 'rgba(214, 174, 78, 0.65)';
      ctx.lineWidth = 1.0;
      ctx.setLineDash([2.5, 2.5]);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // 3. Red enemy ship miniatures with headings
    if (enemyList && enemyList.length > 0) {
      for (let i = 0; i < enemyList.length; i++) {
        const e = enemyList[i];
        if (!e || e.state !== 'alive' || !e.pivot) continue;
        const dx = e.pivot.position.x - playerPos.x;
        const dz = e.pivot.position.z - playerPos.z;
        const dist = Math.hypot(dx, dz);
        let ex = CHART_HALF + dx * pxPerMeter;
        let ez = CHART_HALF + dz * pxPerMeter;
        const maxR = CHART_HALF - 9;
        if (dist * pxPerMeter > maxR) {
          const s = maxR / (dist * pxPerMeter);
          ex = CHART_HALF + dx * pxPerMeter * s;
          ez = CHART_HALF + dz * pxPerMeter * s;
        }
        const isBoss = !!e.def?.isBoss;
        const isLocked = lockedEnemy && e.id === lockedEnemy.id;
        const shipSz = isBoss ? 6.2 : isLocked ? 5.2 : 4.4;
        const stroke = isLocked ? '#ffe494' : isBoss ? '#e5b84b' : '#290707';
        drawMiniShip(ctx, ex, ez, e.heading || 0, shipSz, isBoss ? '#d11c1c' : '#b82520', stroke);
      }
    }

    // 4. Blue player ship miniature at chart center with heading
    drawMiniShip(ctx, CHART_HALF, CHART_HALF, playerHeading, 5.6, '#2d7cd6', '#0c1f3a');

    // Subtle soft inked vignette edge inside glass
    const vig = ctx.createRadialGradient(CHART_HALF, CHART_HALF, CHART_HALF * 0.62, CHART_HALF, CHART_HALF, CHART_HALF);
    vig.addColorStop(0, 'rgba(0,0,0,0)');
    vig.addColorStop(1, 'rgba(18,12,7,0.48)');
    ctx.fillStyle = vig;
    ctx.fillRect(0, 0, CHART_SIZE, CHART_SIZE);

    ctx.restore();

    // Update tiny outer-rim-only heading pointer (never crosses interior!)
    if (rimPointer) {
      // Forward vector (sin(h), cos(h)) -> North (-Z) is 0 deg, East (+X) is +90 deg
      const bearingDeg = ((Math.atan2(Math.sin(playerHeading), -Math.cos(playerHeading)) * 180) / Math.PI);
      const t = `rotate(${bearingDeg.toFixed(1)}deg)`;
      if (lastRimTransform !== t) {
        lastRimTransform = t;
        rimPointer.style.transform = t;
      }
    }

    if (coordReadout) {
      const ew = `${Math.abs(Math.round(playerPos.x))}${playerPos.x >= 0 ? 'E' : 'W'}`;
      const ns = `${Math.abs(Math.round(playerPos.z))}${playerPos.z <= 0 ? 'N' : 'S'}`;
      const ct = `${ns} · ${ew}`;
      if (lastCoordText !== ct) {
        lastCoordText = ct;
        coordReadout.textContent = ct;
      }
    }
  }

  return {
    update(dt, playerPos, playerHeading, enemyList, lockedEnemy) {
      accum += dt;
      if (accum < REDRAW_INTERVAL_SEC) return;
      accum = 0;
      redraw(playerPos, playerHeading, enemyList, lockedEnemy);
    },
    forceRedraw(playerPos, playerHeading, enemyList, lockedEnemy) {
      accum = 0;
      redraw(playerPos, playerHeading, enemyList, lockedEnemy);
    },
  };
}

/**
 * Class-specific detailed broadside hull silhouettes for the frameless bottom-left
 * player-only HP drain gauge (viewBox 0 0 236 74).
 */
export const PLAYER_HULL_SILHOUETTES = {
  tutorial_ghost: {
    path: 'M 10 34 L 28 32 L 38 42 L 72 44 L 116 40 L 146 30 L 178 26 L 204 20 L 216 26 L 214 52 L 194 64 L 54 64 L 28 56 Z',
    ports: [66, 92, 118, 144, 170],
    portY: 50,
    ribLines: 'M 38 46 L 198 34 M 50 56 L 198 54 M 150 32 L 150 62',
  },
  armed_schooner: {
    path: 'M 6 24 L 46 34 L 64 40 L 146 40 L 182 32 L 204 28 L 212 38 L 204 56 L 178 64 L 54 64 L 30 52 L 24 38 Z',
    ports: [84, 116, 148],
    portY: 48,
    ribLines: 'M 56 44 L 194 42 M 60 55 L 194 54',
  },
  heavy_brigantine: {
    path: 'M 6 26 L 42 35 L 56 38 L 146 38 L 178 28 L 212 24 L 218 36 L 210 58 L 184 65 L 52 65 L 28 54 L 22 39 Z',
    ports: [72, 100, 128, 156],
    portY: 47,
    ribLines: 'M 48 43 L 206 40 M 54 55 L 204 54 M 168 30 L 168 62',
  },
  merchant_raider_galleon: {
    path: 'M 8 28 L 42 32 L 54 36 L 132 36 L 158 22 L 196 14 L 218 18 L 220 42 L 210 60 L 184 66 L 52 66 L 28 56 L 22 40 Z',
    ports: [68, 92, 116, 140, 164],
    portY: 48,
    ribLines: 'M 46 42 L 210 35 M 52 55 L 206 54 M 156 24 L 156 64 M 186 18 L 186 62',
  },
  royal_war_frigate: {
    path: 'M 6 26 L 44 31 L 56 34 L 144 34 L 168 20 L 212 16 L 224 26 L 218 58 L 190 66 L 46 66 L 24 54 L 20 38 Z',
    ports: [62, 84, 106, 128, 150, 172],
    portY: 46,
    ribLines: 'M 44 40 L 216 34 M 48 53 L 212 52 M 162 24 L 162 64',
  },
  black_flag_man_o_war: {
    path: 'M 6 24 L 40 28 L 52 24 L 138 28 L 164 14 L 214 10 L 226 24 L 220 59 L 194 67 L 44 67 L 22 55 L 18 36 Z',
    ports: [56, 78, 100, 122, 144, 166, 188],
    portY: 44,
    ribLines: 'M 40 36 L 218 29 M 44 49 L 216 47 M 48 59 L 208 58 M 160 16 L 160 65',
  },
  sovereign_dreadnought: {
    path: 'M 4 30 L 32 22 L 46 20 L 72 24 L 140 24 L 168 10 L 216 8 L 230 18 L 224 58 L 198 68 L 42 68 L 20 58 L 10 44 Z',
    ports: [54, 74, 94, 114, 134, 154, 174, 194],
    portY: 42,
    ribLines: 'M 36 33 L 222 25 M 38 45 L 220 43 M 42 57 L 212 56 M 164 12 L 164 66 M 192 10 L 192 64',
  },
};

export function applyPlayerHullSilhouette(shipId) {
  const spec = PLAYER_HULL_SILHOUETTES[shipId] || PLAYER_HULL_SILHOUETTES.armed_schooner;
  const clipPath = document.getElementById('hull-clip-path');
  const charPath = document.getElementById('hull-char-path');
  const outlinePath = document.getElementById('hull-outline-path');
  const ribPath = document.getElementById('hull-rib-path');
  const portsGroup = document.getElementById('hull-ports-group');

  if (clipPath) clipPath.setAttribute('d', spec.path);
  if (charPath) charPath.setAttribute('d', spec.path);
  if (outlinePath) outlinePath.setAttribute('d', spec.path);
  if (ribPath) ribPath.setAttribute('d', spec.ribLines);
  if (portsGroup) {
    let html = '';
    for (let i = 0; i < spec.ports.length; i++) {
      html += `<rect x="${spec.ports[i]}" y="${spec.portY}" width="6" height="5.5" rx="0.8" fill="#0d0706" stroke="#d4c096" stroke-width="0.9"/>`;
    }
    portsGroup.innerHTML = html;
  }
}
