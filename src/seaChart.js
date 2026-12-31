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
      // Elevated island interior ridge (rich dark sepia-umber cartography)
      data[p] = 36;
      data[p + 1] = 28;
      data[p + 2] = 18;
      data[p + 3] = 248;
    } else if (d <= -3.5) {
      // Island body (warm weathered olive-sepia contrasting clearly against sea-blue glaze)
      data[p] = 74;
      data[p + 1] = 60;
      data[p + 2] = 39;
      data[p + 3] = 240;
    } else if (d <= 0.8) {
      // Crisp dark-inked shoreline contour
      data[p] = 18;
      data[p + 1] = 13;
      data[p + 2] = 9;
      data[p + 3] = 252;
    } else if (d <= 7.5) {
      // Delicate parchment-tan shallow shoal contour ring
      data[p] = 166;
      data[p + 1] = 186;
      data[p + 2] = 182;
      data[p + 3] = 92;
    } else if (d <= 18) {
      // Outer bathymetric contour wash
      data[p] = 68;
      data[p + 1] = 128;
      data[p + 2] = 148;
      data[p + 3] = 56;
    } else {
      // Open sea -> transparent so glazed sea-blue parchment shows clearly underneath
      data[p + 3] = 0;
    }
  }
  octx.putImageData(img, 0, 0);
  return off;
}

function populateChartBezel() {
  const ticksG = document.getElementById('chart-degree-ticks');
  const rivetsG = document.getElementById('chart-bezel-rivets');
  if (ticksG && !ticksG.hasChildNodes()) {
    let tHtml = '';
    for (let deg = 0; deg < 360; deg += 5) {
      const rad = (deg * Math.PI) / 180;
      const isCard = deg % 90 === 0;
      const isMajor = deg % 30 === 0;
      const isMed = deg % 15 === 0;
      const rOut = 88.2;
      const rIn = isCard ? 80.8 : isMajor ? 81.8 : isMed ? 83.2 : 85.0;
      const x1 = (100 + Math.sin(rad) * rIn).toFixed(2);
      const y1 = (100 - Math.cos(rad) * rIn).toFixed(2);
      const x2 = (100 + Math.sin(rad) * rOut).toFixed(2);
      const y2 = (100 - Math.cos(rad) * rOut).toFixed(2);
      const sw = isCard ? 1.5 : isMajor ? 1.15 : isMed ? 0.85 : 0.55;
      const op = isCard ? 0.96 : isMajor ? 0.82 : isMed ? 0.62 : 0.36;
      tHtml += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#f2d68f" stroke-width="${sw}" opacity="${op}"/>`;
    }
    ticksG.innerHTML = tHtml;
  }
  if (rivetsG && !rivetsG.hasChildNodes()) {
    let rHtml = '';
    for (let i = 0; i < 8; i++) {
      const ang = ((i * 45 + 22.5) * Math.PI) / 180;
      const cx = (100 + Math.sin(ang) * 92.6).toFixed(2);
      const cy = (100 - Math.cos(ang) * 92.6).toFixed(2);
      rHtml += `<circle cx="${cx}" cy="${cy}" r="1.75" fill="#edd086" stroke="#241606" stroke-width="0.6"/>`;
    }
    rivetsG.innerHTML = rHtml;
  }
}

export function createSeaChart(landGrid, harborPos, getMarkers = null) {
  const wrapEl = document.getElementById('sea-chart-wrap');
  const canvas = document.getElementById('sea-chart-canvas');
  const rimPointer = document.getElementById('chart-rim-pointer');
  const coordReadout = document.getElementById('chart-coord-label');
  const modalEl = document.getElementById('sea-chart-modal');
  const expandedCanvas = document.getElementById('sea-chart-expanded-canvas');
  const modalCoord = document.getElementById('chart-modal-coord');
  const modalCloseBtn = document.getElementById('chart-modal-close');
  if (!canvas) {
    return { update() {}, isOpen: () => false, close() {}, toggle() {}, dispose() {} };
  }

  const ctx = canvas.getContext('2d');
  const eCtx = expandedCanvas ? expandedCanvas.getContext('2d') : null;
  const EXP_SIZE = expandedCanvas ? expandedCanvas.width : 600;
  const EXP_HALF = EXP_SIZE * 0.5;
  populateChartBezel();
  const bakedMap = bakeWorldMapCanvas(landGrid);
  const worldHalf = landGrid?.worldHalf || 920;
  const worldSpan = worldHalf * 2;
  const pxPerMeter = CHART_HALF / CHART_RANGE_M;
  const expPxPerMeter = (EXP_HALF - 18) / worldHalf;

  const ISLAND_LABELS = {
    HarborCoveIsland: 'Skull Island',
    NorthEastBasaltIsle: 'NE Basalt Isle',
    NorthWestTempestAtoll: 'NW Tempest Atoll',
    SouthEastCragIsle: 'SE Crag Isle',
    SouthWestStormReach: 'SW Storm Reach',
  };

  let isOpen = false;
  let accum = REDRAW_INTERVAL_SEC; // draw immediately on first frame
  let lastRimTransform = '';
  let lastCoordText = '';
  let lastPos = null;
  let lastHeading = 0;
  let lastEnemies = null;
  let lastLocked = null;

  function redrawExpanded(playerPos, playerHeading, enemyList, lockedEnemy) {
    if (!eCtx) return;
    eCtx.clearRect(0, 0, EXP_SIZE, EXP_SIZE);

    const toEX = (wx) => EXP_HALF + wx * expPxPerMeter;
    const toEY = (wz) => EXP_HALF + wz * expPxPerMeter;

    // Cartographic grid & rhumb diagonals
    eCtx.strokeStyle = 'rgba(208, 224, 228, 0.14)';
    eCtx.lineWidth = 0.8;
    eCtx.beginPath();
    for (let w = -750; w <= 750; w += 250) {
      const gx = toEX(w);
      const gy = toEY(w);
      eCtx.moveTo(gx, 0); eCtx.lineTo(gx, EXP_SIZE);
      eCtx.moveTo(0, gy); eCtx.lineTo(EXP_SIZE, gy);
    }
    eCtx.stroke();

    eCtx.strokeStyle = 'rgba(214, 228, 232, 0.08)';
    eCtx.beginPath();
    eCtx.moveTo(0, 0); eCtx.lineTo(EXP_SIZE, EXP_SIZE);
    eCtx.moveTo(EXP_SIZE, 0); eCtx.lineTo(0, EXP_SIZE);
    eCtx.stroke();

    // Baked world islands & horizon ridges
    if (bakedMap) {
      const drawW = worldSpan * expPxPerMeter;
      eCtx.drawImage(bakedMap, toEX(-worldHalf), toEY(-worldHalf), drawW, drawW);
    }

    const markers = getMarkers ? getMarkers() : null;

    // Floating exploration / pickup markers (yellow/gold crates & red powder barrels)
    if (markers) {
      if (markers.crates) {
        eCtx.fillStyle = '#f5c83b';
        eCtx.strokeStyle = 'rgba(22, 14, 4, 0.9)';
        eCtx.lineWidth = 0.9;
        for (let i = 0; i < markers.crates.length; i++) {
          const c = markers.crates[i];
          if (!c || c.collected) continue;
          const cx = toEX(c.x);
          const cy = toEY(c.z);
          eCtx.fillRect(cx - 2.8, cy - 2.8, 5.6, 5.6);
          eCtx.strokeRect(cx - 2.8, cy - 2.8, 5.6, 5.6);
        }
      }
      if (markers.barrels) {
        eCtx.fillStyle = '#e63422';
        eCtx.strokeStyle = 'rgba(32, 6, 4, 0.9)';
        eCtx.lineWidth = 0.9;
        for (let i = 0; i < markers.barrels.length; i++) {
          const b = markers.barrels[i];
          if (!b || !b.alive) continue;
          const bx = toEX(b.x);
          const by = toEY(b.z);
          eCtx.beginPath();
          eCtx.arc(bx, by, 3.2, 0, Math.PI * 2);
          eCtx.fill();
          eCtx.stroke();
        }
      }
    }

    // Harbor Dock soul-tempering sanctuary marker (soft layered gold aura — NO hard ring line)
    const hPos = markers?.harbor || harborPos;
    if (hPos) {
      const hx = toEX(hPos.x);
      const hy = toEY(hPos.z);
      const zoneR = Math.max(10, 48 * expPxPerMeter);
      eCtx.save();
      eCtx.fillStyle = 'rgba(232, 178, 72, 0.12)';
      eCtx.beginPath();
      eCtx.arc(hx, hy, zoneR * 1.15, 0, Math.PI * 2);
      eCtx.fill();
      eCtx.fillStyle = 'rgba(248, 204, 96, 0.22)';
      eCtx.beginPath();
      eCtx.arc(hx, hy, zoneR * 0.65, 0, Math.PI * 2);
      eCtx.fill();
      eCtx.fillStyle = '#f5d782';
      eCtx.beginPath();
      eCtx.moveTo(hx, hy - 5.5);
      eCtx.lineTo(hx + 4.5, hy);
      eCtx.lineTo(hx, hy + 5.5);
      eCtx.lineTo(hx - 4.5, hy);
      eCtx.closePath();
      eCtx.fill();
      eCtx.font = '700 11px Cinzel, Georgia, serif';
      eCtx.textAlign = 'center';
      eCtx.strokeStyle = 'rgba(8, 10, 14, 0.9)';
      eCtx.lineWidth = 3;
      eCtx.strokeText('Harbor Dock', hx, hy + 24);
      eCtx.fillText('Harbor Dock', hx, hy + 24);
      eCtx.restore();
    }

    // Named island labels (including Skull Island)
    if (markers?.islands) {
      eCtx.save();
      eCtx.font = '700 11px Cinzel, Georgia, serif';
      eCtx.textAlign = 'center';
      eCtx.textBaseline = 'middle';
      for (let i = 0; i < markers.islands.length; i++) {
        const isl = markers.islands[i];
        const label = ISLAND_LABELS[isl.name] || isl.name;
        const ix = toEX(isl.x);
        const iy = toEY(isl.z) - (isl.isSkullHero ? 26 : 0);
        eCtx.strokeStyle = 'rgba(8, 10, 14, 0.92)';
        eCtx.lineWidth = 3.2;
        eCtx.strokeText(label, ix, iy);
        eCtx.fillStyle = isl.isSkullHero ? '#f6d591' : '#e6d6b0';
        eCtx.fillText(label, ix, iy);
      }
      eCtx.restore();
    }

    // Alive enemy / AI ships + active threat/boss/lock markers
    if (enemyList && enemyList.length > 0) {
      eCtx.save();
      eCtx.font = '700 10px Cinzel, Georgia, serif';
      eCtx.textAlign = 'center';
      for (let i = 0; i < enemyList.length; i++) {
        const e = enemyList[i];
        if (!e || e.state !== 'alive' || !e.pivot) continue;
        const ex = toEX(e.pivot.position.x);
        const ey = toEY(e.pivot.position.z);
        const isBoss = !!e.def?.isBoss;
        const isLocked = lockedEnemy && e.id === lockedEnemy.id;
        const fill = isBoss ? '#ff3824' : '#d93228';
        const stroke = isLocked ? '#fff0aa' : isBoss ? '#f0c558' : '#260505';
        drawMiniShip(eCtx, ex, ey, e.heading || 0, isBoss ? 9.0 : 7.0, fill, stroke);
        const tag = isBoss ? 'BOSS' : `T${e.def?.tier ?? 1}`;
        eCtx.strokeStyle = 'rgba(8, 10, 14, 0.9)';
        eCtx.lineWidth = 2.8;
        eCtx.strokeText(tag, ex, ey - (isBoss ? 14 : 11));
        eCtx.fillStyle = isLocked ? '#fff0aa' : isBoss ? '#f5cf74' : '#f2c4ba';
        eCtx.fillText(tag, ex, ey - (isBoss ? 14 : 11));
      }
      eCtx.restore();
    }

    // Player ship course vector & miniature marker
    const px = toEX(playerPos.x);
    const py = toEY(playerPos.z);
    eCtx.save();
    eCtx.strokeStyle = 'rgba(96, 188, 255, 0.65)';
    eCtx.lineWidth = 1.4;
    eCtx.setLineDash([4, 4]);
    eCtx.beginPath();
    eCtx.moveTo(px, py);
    eCtx.lineTo(px + Math.sin(playerHeading) * 44, py + Math.cos(playerHeading) * 44);
    eCtx.stroke();
    eCtx.setLineDash([]);
    eCtx.restore();
    drawMiniShip(eCtx, px, py, playerHeading, 8.8, '#46abff', '#071d36');

    if (modalCoord) {
      const ew = `${Math.abs(Math.round(playerPos.x))}${playerPos.x >= 0 ? 'E' : 'W'}`;
      const ns = `${Math.abs(Math.round(playerPos.z))}${playerPos.z <= 0 ? 'N' : 'S'}`;
      modalCoord.textContent = `${ns} · ${ew}`;
    }
  }

  function setOpen(next) {
    isOpen = !!next;
    if (modalEl) modalEl.hidden = !isOpen;
    if (wrapEl) wrapEl.setAttribute('aria-expanded', isOpen ? 'true' : 'false');
    if (isOpen && lastPos) {
      redrawExpanded(lastPos, lastHeading, lastEnemies, lastLocked);
    }
  }

  const onToggleClick = (e) => {
    e.stopPropagation();
    setOpen(!isOpen);
    wrapEl?.blur?.();
  };
  const onToggleKey = (e) => {
    if (e.code === 'Enter' || e.code === 'Space') {
      e.preventDefault();
      e.stopPropagation();
      setOpen(!isOpen);
      wrapEl?.blur?.();
    }
  };
  const onCloseClick = (e) => {
    e.stopPropagation();
    setOpen(false);
    modalCloseBtn?.blur?.();
  };
  const onBackdropClick = (e) => {
    if (e.target === modalEl) setOpen(false);
  };

  wrapEl?.addEventListener('click', onToggleClick);
  wrapEl?.addEventListener('keydown', onToggleKey);
  modalCloseBtn?.addEventListener('click', onCloseClick);
  modalEl?.addEventListener('click', onBackdropClick);

  function redraw(playerPos, playerHeading, enemyList, lockedEnemy) {
    if (!ctx) return;
    ctx.clearRect(0, 0, CHART_SIZE, CHART_SIZE);

    ctx.save();
    // Clip strictly inside circular chart interior
    ctx.beginPath();
    ctx.arc(CHART_HALF, CHART_HALF, CHART_HALF - 1.5, 0, Math.PI * 2);
    ctx.clip();

    // Faint nautical parchment rhumb lines & subtle abyssal compass-rose watermark
    ctx.strokeStyle = 'rgba(208, 224, 228, 0.16)';
    ctx.lineWidth = 0.65;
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

    // Faint sea-blue rhumb diagonals through chart center (cartography texture, NOT watch hands)
    ctx.strokeStyle = 'rgba(214, 228, 232, 0.08)';
    ctx.lineWidth = 0.6;
    ctx.beginPath();
    ctx.moveTo(0, 0); ctx.lineTo(CHART_SIZE, CHART_SIZE);
    ctx.moveTo(CHART_SIZE, 0); ctx.lineTo(0, CHART_SIZE);
    ctx.stroke();

    // 1. Pre-baked island/landmass silhouettes centered on player ship (North-up)
    if (bakedMap) {
      const drawW = worldSpan * pxPerMeter;
      const drawX = CHART_HALF + (-worldHalf - playerPos.x) * pxPerMeter;
      const drawY = CHART_HALF + (-worldHalf - playerPos.z) * pxPerMeter;
      ctx.drawImage(bakedMap, drawX, drawY, drawW, drawW);
    }

    // 2. Harbor Safe Zone soul-tempering golden aura (soft layered fill — NO hard ring line)
    const markers = getMarkers ? getMarkers() : null;
    const hPos = markers?.harbor || harborPos;
    if (hPos) {
      const hx = CHART_HALF + (hPos.x - playerPos.x) * pxPerMeter;
      const hz = CHART_HALF + (hPos.z - playerPos.z) * pxPerMeter;
      const zoneR = Math.max(5, 48 * pxPerMeter);
      ctx.beginPath();
      ctx.arc(hx, hz, zoneR * 1.15, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(232, 178, 72, 0.13)';
      ctx.fill();
      ctx.beginPath();
      ctx.arc(hx, hz, zoneR * 0.62, 0, Math.PI * 2);
      ctx.fillStyle = 'rgba(248, 204, 96, 0.24)';
      ctx.fill();
      ctx.fillStyle = '#f5d782';
      ctx.beginPath();
      ctx.moveTo(hx, hz - 3.6);
      ctx.lineTo(hx + 3.0, hz);
      ctx.lineTo(hx, hz + 3.6);
      ctx.lineTo(hx - 3.0, hz);
      ctx.closePath();
      ctx.fill();
    }

    // 2b. Floating loot markers synced to minimap (yellow/gold crates, red powder kegs)
    if (markers) {
      if (markers.crates) {
        ctx.fillStyle = '#f5c83b';
        for (let i = 0; i < markers.crates.length; i++) {
          const c = markers.crates[i];
          if (!c || c.collected) continue;
          const cx = CHART_HALF + (c.x - playerPos.x) * pxPerMeter;
          const cz = CHART_HALF + (c.z - playerPos.z) * pxPerMeter;
          if (Math.hypot(cx - CHART_HALF, cz - CHART_HALF) > CHART_HALF - 4) continue;
          ctx.fillRect(cx - 1.8, cz - 1.8, 3.6, 3.6);
        }
      }
      if (markers.barrels) {
        ctx.fillStyle = '#e63422';
        for (let i = 0; i < markers.barrels.length; i++) {
          const b = markers.barrels[i];
          if (!b || !b.alive) continue;
          const bx = CHART_HALF + (b.x - playerPos.x) * pxPerMeter;
          const bz = CHART_HALF + (b.z - playerPos.z) * pxPerMeter;
          if (Math.hypot(bx - CHART_HALF, bz - CHART_HALF) > CHART_HALF - 4) continue;
          ctx.beginPath();
          ctx.arc(bx, bz, 2.0, 0, Math.PI * 2);
          ctx.fill();
        }
      }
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
        const stroke = isLocked ? '#ffe9a4' : isBoss ? '#f0c558' : '#260505';
        drawMiniShip(ctx, ex, ez, e.heading || 0, shipSz, isBoss ? '#ff2a24' : '#e03128', stroke);
      }
    }

    // 4. High-contrast blue player ship miniature at chart center with heading
    drawMiniShip(ctx, CHART_HALF, CHART_HALF, playerHeading, 5.8, '#46abff', '#071d36');

    // Subtle sea-soaked vignette edge inside bronze collar
    const vig = ctx.createRadialGradient(CHART_HALF, CHART_HALF, CHART_HALF * 0.58, CHART_HALF, CHART_HALF, CHART_HALF);
    vig.addColorStop(0, 'rgba(0,0,0,0)');
    vig.addColorStop(1, 'rgba(5,16,24,0.56)');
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

    if (isOpen) {
      redrawExpanded(playerPos, playerHeading, enemyList, lockedEnemy);
    }
  }

  return {
    isOpen: () => isOpen,
    open: () => setOpen(true),
    close: () => setOpen(false),
    toggle: () => setOpen(!isOpen),
    update(dt, playerPos, playerHeading, enemyList, lockedEnemy) {
      lastPos = playerPos;
      lastHeading = playerHeading;
      lastEnemies = enemyList;
      lastLocked = lockedEnemy;
      accum += dt;
      if (accum < REDRAW_INTERVAL_SEC) return;
      accum = 0;
      redraw(playerPos, playerHeading, enemyList, lockedEnemy);
    },
    forceRedraw(playerPos, playerHeading, enemyList, lockedEnemy) {
      lastPos = playerPos;
      lastHeading = playerHeading;
      lastEnemies = enemyList;
      lastLocked = lockedEnemy;
      accum = 0;
      redraw(playerPos, playerHeading, enemyList, lockedEnemy);
    },
    dispose() {
      wrapEl?.removeEventListener('click', onToggleClick);
      wrapEl?.removeEventListener('keydown', onToggleKey);
      modalCloseBtn?.removeEventListener('click', onCloseClick);
      modalEl?.removeEventListener('click', onBackdropClick);
    },
  };
}

/**
 * Deterministic class-specific FULL-RIGGED ship silhouettes (hull, bowsprit, masts,
 * yards, billowing sails/cloth & pennants) for the frameless bottom-left player-only
 * HP drain gauge (viewBox 0 0 260 128). Zero random/procedural shapes.
 */
export const PLAYER_HULL_SILHOUETTES = {
  tutorial_ghost: {
    // Broken crooked masts, drooping bowsprit & tattered shredded sails (Cursed Starter Wreck)
    path: [
      'M 18 76 L 56 88 L 78 90 L 146 86 L 176 74 L 210 66 L 222 72 L 220 100 L 200 116 L 66 116 L 44 106 Z', // Hull
      'M 76 80 L 66 44 Q 82 50 92 42 L 88 58 L 96 64 L 84 74 L 90 82 Z',                                      // Tattered fore sail
      'M 118 82 L 128 24 Q 148 34 162 28 L 154 44 L 164 52 L 152 64 L 158 76 L 138 72 L 124 84 Z',          // Broken main tattered sail
      'M 168 74 L 180 42 Q 192 46 200 40 L 196 58 L 186 70 Z',                                               // Shredded mizzen sail
    ].join(' '),
    masts: 'M 78 88 L 62 32 M 126 86 L 132 16 M 176 76 L 184 30 M 54 88 L 12 72 M 58 46 L 94 40 M 114 38 L 164 28 M 112 58 L 162 50 M 168 50 L 202 42',
    rig: 'M 14 73 L 62 34 L 132 18 L 184 32 L 218 68 M 74 88 L 66 46 M 122 86 L 130 34 M 174 76 L 182 44',
    ribLines: 'M 52 94 L 214 82 M 58 106 L 212 104 M 162 78 L 162 114',
    ports: [78, 102, 126, 150, 174],
    portY: 98,
  },
  armed_schooner: {
    // Sleek low-freeboard hull, long raked bowsprit, 2 tall fore-and-aft gaff sails + jib
    path: [
      'M 10 66 L 54 82 L 76 86 L 160 86 L 194 78 L 220 74 L 226 84 L 216 106 L 190 116 L 64 116 L 44 102 L 38 86 Z', // Hull
      'M 14 68 L 78 18 L 80 68 Q 52 72 14 68 Z',                                                                       // Long flying jib
      'M 88 22 L 122 34 Q 134 56 124 82 L 88 82 Z',                                                                    // Fore gaff sail
      'M 134 14 L 178 28 Q 192 52 178 78 L 134 80 Z',                                                                  // Main gaff sail
      'M 134 12 L 162 18 L 134 26 Z',                                                                                  // Main pennant
    ].join(' '),
    masts: 'M 88 86 L 86 14 M 134 86 L 132 8 M 52 82 L 8 64 M 88 22 L 124 34 M 134 14 L 178 28 M 88 78 L 124 78 M 134 76 L 182 74',
    rig: 'M 10 65 L 86 16 L 132 10 L 218 76 M 86 16 L 60 84 M 132 10 L 114 86',
    ribLines: 'M 64 94 L 216 90 M 68 106 L 210 105',
    ports: [94, 128, 162],
    portY: 96,
  },
  heavy_brigantine: {
    // Sturdy hull, square-rigged foremast + gaff/topsail mainmast, 4 gunports
    path: [
      'M 10 64 L 52 82 L 70 86 L 156 86 L 190 76 L 222 70 L 228 84 L 218 108 L 192 117 L 60 117 L 40 102 L 36 86 Z', // Hull
      'M 14 66 L 84 18 L 80 72 Q 48 72 14 66 Z',                                                                       // Jib
      'M 72 24 Q 98 20 118 24 Q 124 38 116 50 Q 94 46 72 50 Z',                                                        // Fore topsail
      'M 68 54 Q 96 50 120 54 Q 126 68 118 82 Q 92 78 68 82 Z',                                                        // Fore course
      'M 136 16 L 178 30 Q 194 54 180 80 L 136 80 Z',                                                                  // Main gaff sail
      'M 136 14 L 166 18 L 136 22 Z',                                                                                  // Pennant
    ].join(' '),
    masts: 'M 94 86 L 94 12 M 136 86 L 136 8 M 50 82 L 8 62 M 68 24 L 120 24 M 66 54 L 122 54 M 136 16 L 180 30 M 136 76 L 186 74',
    rig: 'M 10 63 L 94 14 L 136 10 L 220 72 M 94 16 L 76 86 M 136 12 L 120 86',
    ribLines: 'M 56 93 L 218 86 M 62 106 L 212 105 M 176 78 L 176 114',
    ports: [84, 112, 140, 168],
    portY: 96,
  },
  merchant_raider_galleon: {
    // High stern castle, rounded beakhead, 3 masts (fore/main square, mizzen lateen), 5 gunports
    path: [
      'M 10 68 L 48 80 L 66 84 L 144 84 L 172 68 L 208 58 L 228 62 L 230 92 L 218 110 L 192 118 L 58 118 L 36 104 L 32 86 Z', // Hull
      'M 20 78 L 44 74 L 42 90 L 22 90 Z',                                                                                      // Spritsail
      'M 64 30 Q 86 26 104 30 Q 110 42 102 52 Q 82 48 64 52 Z',                                                                 // Fore topsail
      'M 60 56 Q 86 52 106 56 Q 112 70 104 82 Q 82 78 60 82 Z',                                                                 // Fore course
      'M 118 16 Q 144 12 164 16 Q 170 30 162 42 Q 140 38 118 42 Z',                                                             // Main topsail
      'M 114 46 Q 144 42 166 46 Q 174 64 164 80 Q 138 76 114 80 Z',                                                             // Main course
      'M 176 32 L 214 54 Q 204 66 176 68 Z',                                                                                    // Mizzen lateen
      'M 141 12 L 168 15 L 141 18 Z',                                                                                           // Pennant
    ].join(' '),
    masts: 'M 84 84 L 84 18 M 141 84 L 141 8 M 186 68 L 186 24 M 46 80 L 8 64 M 62 30 L 106 30 M 58 56 L 108 56 M 116 16 L 166 16 M 112 46 L 168 46 M 170 28 L 218 56',
    rig: 'M 10 65 L 84 20 L 141 10 L 186 26 L 226 60 M 84 22 L 66 84 M 141 12 L 124 84',
    ribLines: 'M 50 92 L 224 76 M 56 106 L 216 105 M 168 72 L 168 116 M 196 62 L 196 114',
    ports: [72, 98, 124, 150, 176],
    portY: 96,
  },
  royal_war_frigate: {
    // Sleek long warship frigate, raised quarterdeck, 3 tall square-rigged masts + jib, 6 gunports
    path: [
      'M 8 64 L 50 78 L 68 82 L 154 82 L 180 66 L 220 60 L 234 72 L 226 106 L 198 118 L 56 118 L 34 104 L 30 84 Z', // Hull
      'M 12 66 L 78 16 L 70 68 Q 42 70 12 66 Z',                                                                     // Flying jib
      'M 64 20 Q 84 17 100 20 Q 106 30 98 38 Q 80 35 64 38 Z',                                                       // Fore t'gallant
      'M 58 42 Q 84 38 104 42 Q 110 56 102 68 Q 80 64 58 68 Z',                                                      // Fore topsail
      'M 116 14 Q 140 10 158 14 Q 164 25 156 34 Q 136 31 116 34 Z',                                                  // Main t'gallant
      'M 112 38 Q 140 34 162 38 Q 170 52 160 66 Q 136 62 112 66 Z',                                                  // Main topsail
      'M 112 68 Q 140 65 162 68 L 158 80 L 112 80 Z',                                                                // Main course
      'M 178 24 Q 198 20 212 24 Q 218 38 210 50 Q 192 46 178 50 Z',                                                  // Mizzen topsail
      'M 178 52 L 220 58 Q 212 68 178 68 Z',                                                                         // Mizzen spanker
      'M 138 10 L 168 13 L 138 16 Z',                                                                                // War pennant
    ].join(' '),
    masts: 'M 82 82 L 82 12 M 138 82 L 138 6 M 194 68 L 194 16 M 48 78 L 6 60 M 62 20 L 102 20 M 56 42 L 106 42 M 114 14 L 160 14 M 110 38 L 164 38 M 176 24 L 214 24',
    rig: 'M 8 61 L 82 14 L 138 8 L 194 18 L 230 66 M 82 16 L 64 82 M 138 10 L 122 82 M 194 20 L 178 68',
    ribLines: 'M 48 90 L 228 74 M 54 104 L 220 103 M 172 70 L 172 116',
    ports: [68, 92, 116, 140, 164, 188],
    portY: 94,
  },
  black_flag_man_o_war: {
    // Heavy twin-deck warship, tall stern lantern gallery, 3 towering masts + swallow-tail pennant, 7 gunports
    path: [
      'M 8 64 L 46 76 L 62 74 L 148 76 L 176 58 L 224 52 L 238 68 L 232 108 L 204 119 L 52 119 L 30 104 L 26 84 Z', // Heavy hull
      'M 12 66 L 78 14 L 68 68 Q 40 70 12 66 Z',                                                                     // Double jib
      'M 60 18 Q 82 14 98 18 Q 104 28 96 36 Q 78 33 60 36 Z',                                                        // Fore royal/t'gallant
      'M 54 40 Q 82 36 102 40 Q 108 54 100 66 Q 78 62 54 66 Z',                                                      // Fore topsail
      'M 112 12 Q 138 8 158 12 Q 164 23 156 32 Q 134 29 112 32 Z',                                                   // Main t'gallant
      'M 108 36 Q 138 32 162 36 Q 170 50 160 62 Q 134 58 108 62 Z',                                                  // Main topsail
      'M 108 64 Q 138 61 162 64 L 158 76 L 108 76 Z',                                                                // Main course
      'M 176 20 Q 198 16 214 20 Q 220 34 212 46 Q 192 42 176 46 Z',                                                  // Mizzen topsail
      'M 178 48 L 226 52 Q 218 62 178 64 Z',                                                                         // Spanker
      'M 136 8 L 176 11 L 164 14 L 176 17 L 136 15 Z',                                                               // Swallow-tail flag
    ].join(' '),
    masts: 'M 79 76 L 79 10 M 136 76 L 136 4 M 196 58 L 196 14 M 44 76 L 6 58 M 58 18 L 100 18 M 52 40 L 104 40 M 110 12 L 160 12 M 106 36 L 164 36 M 174 20 L 216 20',
    rig: 'M 8 59 L 79 12 L 136 6 L 196 16 L 234 58 M 79 14 L 62 76 M 136 8 L 118 76 M 196 18 L 180 60',
    ribLines: 'M 42 86 L 232 66 M 48 98 L 228 92 M 54 110 L 220 108 M 170 62 L 170 116',
    ports: [60, 82, 104, 126, 148, 170, 192],
    portY: 92,
  },
  sovereign_dreadnought: {
    // Colossal flagship three-decker, ornate elevated triple gallery, 3 full-canvas masts + spritsail, 8 gunports
    path: [
      'M 6 66 L 38 72 L 54 70 L 146 72 L 176 52 L 226 44 L 244 58 L 238 106 L 208 120 L 48 120 L 26 106 L 18 84 Z', // Colossal hull
      'M 10 66 L 76 12 L 64 68 Q 38 70 10 66 Z',                                                                     // Outer flying jib
      'M 22 76 L 44 72 L 42 86 L 22 86 Z',                                                                           // Spritsail
      'M 58 16 Q 82 12 100 16 Q 106 27 98 35 Q 78 32 58 35 Z',                                                       // Fore t'gallant
      'M 52 38 Q 82 34 104 38 Q 112 52 102 64 Q 76 60 52 64 Z',                                                      // Fore topsail
      'M 110 10 Q 138 6 160 10 Q 168 22 158 31 Q 134 27 110 31 Z',                                                   // Main royal
      'M 106 34 Q 140 30 164 34 Q 174 48 162 60 Q 134 56 106 60 Z',                                                  // Main topsail
      'M 106 62 Q 140 59 164 62 L 160 74 L 106 74 Z',                                                                // Main course
      'M 176 16 Q 200 12 218 16 Q 226 30 216 42 Q 194 38 176 42 Z',                                                  // Mizzen topsail
      'M 178 44 L 230 46 Q 220 58 178 60 Z',                                                                         // Royal spanker
      'M 136 6 L 178 9 L 166 13 L 178 16 L 136 14 Z',                                                                // Royal standard
    ].join(' '),
    masts: 'M 78 72 L 78 8 M 136 72 L 136 2 M 198 52 L 198 10 M 40 72 L 4 56 M 56 16 L 102 16 M 50 38 L 106 38 M 108 10 L 162 10 M 104 34 L 166 34 M 174 16 L 220 16',
    rig: 'M 6 58 L 78 10 L 136 4 L 198 12 L 240 52 M 78 12 L 58 72 M 136 6 L 116 72 M 198 14 L 180 54',
    ribLines: 'M 38 82 L 238 60 M 42 94 L 234 84 M 46 108 L 224 106 M 172 56 L 172 118 M 202 48 L 202 116',
    ports: [56, 76, 96, 116, 136, 156, 176, 196],
    portY: 90,
  },
};

export function applyPlayerHullSilhouette(shipId) {
  const spec = PLAYER_HULL_SILHOUETTES[shipId];
  if (!spec) {
    console.error(`[seaChart] Missing deterministic full-rigged silhouette for player shipId: "${shipId}"`);
    return false;
  }
  const clipPath = document.getElementById('hull-clip-path');
  const charPath = document.getElementById('hull-char-path');
  const outlinePath = document.getElementById('hull-outline-path');
  const mastPath = document.getElementById('hull-mast-path');
  const rigPath = document.getElementById('hull-rig-path');
  const ribPath = document.getElementById('hull-rib-path');
  const portsGroup = document.getElementById('hull-ports-group');

  if (clipPath) clipPath.setAttribute('d', spec.path);
  if (charPath) charPath.setAttribute('d', spec.path);
  if (outlinePath) outlinePath.setAttribute('d', spec.path);
  if (mastPath) mastPath.setAttribute('d', spec.masts);
  if (rigPath) rigPath.setAttribute('d', spec.rig);
  if (ribPath) ribPath.setAttribute('d', spec.ribLines);
  if (portsGroup) {
    let html = '';
    for (let i = 0; i < spec.ports.length; i++) {
      html += `<rect x="${spec.ports[i]}" y="${spec.portY}" width="5.5" height="5" rx="0.6" fill="#0d0706" stroke="#dec99c" stroke-width="0.85"/>`;
    }
    portsGroup.innerHTML = html;
  }
  return true;
}
