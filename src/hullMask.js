import * as THREE from 'three/webgpu';
import {
  abs,
  Discard,
  dot,
  float,
  If,
  max,
  mix,
  positionWorld,
  uniform,
  vec4,
} from 'three/tsl';

export const MAX_HULL_MASKS = 7; // slot 0 = player, slots 1..6 = enemy warships

// Shared GPU uniform slots (ocean, wake, spray, and splash shaders read the EXACT same pack)
const uHullInvRow0 = Array.from({ length: MAX_HULL_MASKS }, () => uniform(new THREE.Vector4(1, 0, 0, 0)));
const uHullInvRow1 = Array.from({ length: MAX_HULL_MASKS }, () => uniform(new THREE.Vector4(0, 1, 0, 0)));
const uHullInvRow2 = Array.from({ length: MAX_HULL_MASKS }, () => uniform(new THREE.Vector4(0, 0, 1, 0)));
const uHullProf0 = Array.from({ length: MAX_HULL_MASKS }, () => uniform(new THREE.Vector4(0, 0, 0, 0)));
const uHullProf1 = Array.from({ length: MAX_HULL_MASKS }, () => uniform(new THREE.Vector4(0, 0, 0, 0)));
const uHullLow0 = Array.from({ length: MAX_HULL_MASKS }, () => uniform(new THREE.Vector4(0, 0, 0, 0)));
const uHullLow1 = Array.from({ length: MAX_HULL_MASKS }, () => uniform(new THREE.Vector4(0, 0, 0, 0)));
// (zMin, zMax, yBottom, yTop) in hull-aligned local space (+Z = forward, +X = port)
const uHullMeta = Array.from({ length: MAX_HULL_MASKS }, () => uniform(new THREE.Vector4(1, -1, 0, 0)));
// (worldX, worldZ, maxHorizRadiusSq, activeFlag) for O(1) early fragment skip
const uHullBound = Array.from({ length: MAX_HULL_MASKS }, () => uniform(new THREE.Vector4(99999, 99999, 0, 0)));

const _invMat = new THREE.Matrix4();
const _worldCenter = new THREE.Vector3();

// Mirror array for super-cheap CPU checks (keeping Stage-1 droplets & Stage-3 mist out of hulls)
const _cpuSlots = Array.from({ length: MAX_HULL_MASKS }, () => ({
  active: false,
  wx: 99999,
  wz: 99999,
  rSq: 0,
  e: new Float32Array(12),
  stations: new Float32Array(8),
  lowerStations: new Float32Array(8),
  zMin: 1,
  zMax: -1,
  yBottom: 0,
  yTop: 0,
}));

/**
 * Computes BOTH:
 *  1. An invisible hull-fitted 2D collision capsule (`capsule`) ignoring sails, masts & thin bowsprits.
 *  2. An 8-station tapered inner hull outline (`hullMask`) strictly inset inside the outer planking
 *     so zero holes ever appear in the sea around any ship.
 *
 * Automatically handles ships whose primary axis in `hullGroup` local space is either X or Z
 * (e.g. tutorial `/ship.glb` when `hullTiltGroup.rotation.y = Math.PI/2`), without touching
 * ship hierarchy, height, draft, pitch, or roll.
 */
export function extractHullShape(hullGroup, fallbackBox = null) {
  hullGroup.updateMatrixWorld(true);
  const invHull = new THREE.Matrix4().copy(hullGroup.matrixWorld).invert();
  const box = fallbackBox ? fallbackBox.clone() : new THREE.Box3().setFromObject(hullGroup);
  const fullSize = box.getSize(new THREE.Vector3());
  const fullH = Math.max(fullSize.y, 1.0);
  const swapXZ = fullSize.x > fullSize.z;

  // Sample vertices strictly inside the solid hull band (ignore masts, sails & rigging above 30% height)
  const hullYLow = box.min.y + fullH * 0.03;
  const hullYHigh = box.min.y + fullH * 0.28;
  // Two vertical bands for a true 3D V-tapered inner hull cavity (NEVER wider than outer hull or below keel!)
  const bilgeYLow = box.min.y + fullH * 0.03;
  const bilgeYHigh = box.min.y + fullH * 0.10;
  const wlYLow = bilgeYHigh;
  const wlYHigh = Math.min(hullYHigh, Math.max(2.0, box.min.y + fullH * 0.20));

  const lenLoAll = swapXZ ? box.min.x : box.min.z;
  const lenSpanAll = Math.max(swapXZ ? fullSize.x : fullSize.z, 1.0);
  const widthSpanAll = Math.max(swapXZ ? fullSize.z : fullSize.x, 1.0);

  const lBins = 28;
  const hullBinMaxAbsW = new Float32Array(lBins);
  const hullBinCnt = new Int32Array(lBins);
  const bilgeBinSamples = Array.from({ length: lBins }, () => []);
  const wlBinSamples = Array.from({ length: lBins }, () => []);

  const v = new THREE.Vector3();
  const mLocal = new THREE.Matrix4();

  hullGroup.traverse((obj) => {
    if (!obj.isMesh || !obj.visible || !obj.geometry?.attributes?.position) return;
    let p = obj.parent;
    while (p && p !== hullGroup) {
      if (/lantern/i.test(p.name || '')) return;
      p = p.parent;
    }
    if (/lantern|sail/i.test(obj.name || '')) return;

    const pos = obj.geometry.attributes.position;
    const hideY = obj.userData?.slabHideLocalY;
    const hasHide = hideY !== null && hideY !== undefined;
    mLocal.copy(invHull).multiply(obj.matrixWorld);
    const step = pos.count > 24000 ? Math.max(1, Math.floor(pos.count / 16000)) : 1;

    for (let i = 0; i < pos.count; i += step) {
      if (hasHide && pos.getY(i) < hideY) continue;
      v.fromBufferAttribute(pos, i).applyMatrix4(mLocal);
      if (v.y < hullYLow || v.y > hullYHigh) continue;
      const along = swapXZ ? v.x : v.z;
      const across = swapXZ ? v.z : v.x;
      const bi = Math.floor(((along - lenLoAll) / lenSpanAll) * lBins);
      if (bi < 0 || bi >= lBins) continue;
      const ax = Math.abs(across);
      if (ax > hullBinMaxAbsW[bi]) hullBinMaxAbsW[bi] = ax;
      hullBinCnt[bi]++;

      if (v.y >= bilgeYLow && v.y <= bilgeYHigh) {
        bilgeBinSamples[bi].push(ax);
      } else if (v.y >= wlYLow && v.y <= wlYHigh) {
        wlBinSamples[bi].push(ax);
      }
    }
  });

  // Maximum solid beam across hull bins (rejects thin bowsprits & rudders)
  let maxBeamHalf = 0;
  for (let b = 0; b < lBins; b++) {
    if (hullBinCnt[b] >= 6 && hullBinMaxAbsW[b] > maxBeamHalf) {
      maxBeamHalf = hullBinMaxAbsW[b];
    }
  }
  if (maxBeamHalf < 1.2) {
    maxBeamHalf = Math.max(2.2, widthSpanAll * 0.44);
  }

  let firstSolid = -1;
  let lastSolid = -1;
  for (let b = 0; b < lBins; b++) {
    if (hullBinCnt[b] >= 6 && hullBinMaxAbsW[b] >= maxBeamHalf * 0.22) {
      if (firstSolid === -1) firstSolid = b;
      lastSolid = b;
    }
  }

  const hullLenMin = firstSolid !== -1 ? lenLoAll + (firstSolid / lBins) * lenSpanAll : lenLoAll * 0.85;
  const hullLenMax = lastSolid !== -1 ? lenLoAll + ((lastSolid + 1) / lBins) * lenSpanAll : (lenLoAll + lenSpanAll) * 0.82;
  const hullLength = Math.max(8.0, hullLenMax - hullLenMin);
  const hullCenterL = (hullLenMin + hullLenMax) * 0.5;

  // Estimate robust midship half-beam (85th percentile across central 50% bins)
  const midWidths = [];
  const bStart = firstSolid !== -1 ? Math.floor(firstSolid + (lastSolid - firstSolid) * 0.25) : 7;
  const bEnd = lastSolid !== -1 ? Math.ceil(firstSolid + (lastSolid - firstSolid) * 0.75) : 20;
  for (let b = bStart; b <= bEnd; b++) {
    const arr = wlBinSamples[b];
    if (arr.length > 0) {
      arr.sort((a, c) => a - c);
      midWidths.push(arr[Math.floor(arr.length * 0.85)]);
    } else if (hullBinMaxAbsW[b] > 0) {
      midWidths.push(hullBinMaxAbsW[b] * 0.90);
    }
  }
  midWidths.sort((a, b) => a - b);
  const solidHalfBeam = Math.max(
    2.4,
    midWidths.length ? midWidths[Math.floor(midWidths.length * 0.5)] : maxBeamHalf * 0.88
  );

  // Invisible capsule fitted snugly to wooden hull (ignoring sails/masts)
  const capRadius = THREE.MathUtils.clamp(solidHalfBeam * 0.92, 2.2, 11.5);
  const capHalfSegment = Math.max(0.5, hullLength * 0.5 - capRadius);

  // Tapered 8-station 3D inner hull cavity strictly INSIDE outer hull planking
  // (upperStations = 0.78x gun-deck width, lowerStations = 0.56x bilge/keel width, inset 0.88x length)
  const maskZPad = hullLength * 0.06;
  const maskLMin = hullLenMin + maskZPad;
  const maskLMax = hullLenMax - maskZPad;
  const maskSpan = Math.max(4.0, maskLMax - maskLMin);

  const endNegW = hullBinMaxAbsW[Math.max(0, firstSolid === -1 ? 1 : firstSolid + 1)] || 0;
  const endPosW = hullBinMaxAbsW[Math.min(lBins - 1, lastSolid === -1 ? lBins - 2 : lastSolid - 1)] || 0;
  const bowAtMax = endPosW <= endNegW;

  const bowEnvelope = [0.36, 0.72, 0.92, 0.98, 0.96, 0.80, 0.50, 0.08];
  const stations = new Float32Array(8);
  const lowerStations = new Float32Array(8);
  for (let s = 0; s < 8; s++) {
    const zSample = maskLMin + (s / 7) * maskSpan;
    const biFloat = ((zSample - lenLoAll) / lenSpanAll) * lBins;
    const b0 = Math.max(0, Math.min(lBins - 1, Math.floor(biFloat)));
    const b1 = Math.max(0, Math.min(lBins - 1, b0 + 1));

    const vals = [];
    const lowVals = [];
    for (const bx of [b0, b1]) {
      for (const wAbs of wlBinSamples[bx]) vals.push(wAbs);
      for (const wAbs of bilgeBinSamples[bx]) lowVals.push(wAbs);
    }

    const envIdx = bowAtMax ? s : 7 - s;
    const isTip = envIdx === 7;
    const ceiling = solidHalfBeam * bowEnvelope[envIdx] * 1.02;
    const floorMin = isTip ? 0.0 : solidHalfBeam * bowEnvelope[envIdx] * 0.40;

    let halfW;
    if (vals.length >= 6) {
      vals.sort((a, c) => a - c);
      halfW = vals[Math.floor(vals.length * 0.65)];
    } else {
      halfW = solidHalfBeam * bowEnvelope[envIdx];
    }
    stations[s] = THREE.MathUtils.clamp(Math.min(halfW, ceiling), floorMin, solidHalfBeam) * 0.78;

    let lowHalfW;
    if (lowVals.length >= 6) {
      lowVals.sort((a, c) => a - c);
      lowHalfW = lowVals[Math.floor(lowVals.length * 0.55)];
    } else {
      lowHalfW = stations[s] * 0.62;
    }
    lowerStations[s] = Math.min(stations[s] * 0.78, lowHalfW * 0.68);
  }
  const sternIdx = bowAtMax ? 0 : 7;
  const bowIdx = bowAtMax ? 7 : 0;
  stations[sternIdx] = Math.min(stations[sternIdx], solidHalfBeam * 0.42);
  stations[bowIdx] = Math.min(stations[bowIdx], solidHalfBeam * 0.16);
  lowerStations[sternIdx] = Math.min(lowerStations[sternIdx], stations[sternIdx] * 0.55);
  lowerStations[bowIdx] = 0.0;

  // Strictly INSIDE hull vertical bounds — NEVER below the keel (box.min.y)!
  const yBottom = box.min.y + Math.max(0.25, fullH * 0.025);
  const yTop = Math.max(yBottom + 1.5, Math.min(hullYHigh, box.min.y + fullH * 0.21));
  const maxR = Math.hypot(Math.max(Math.abs(maskLMin), Math.abs(maskLMax)), solidHalfBeam) + 2.0;

  return {
    capsule: {
      radius: capRadius,
      halfSegment: capHalfSegment,
      centerOffsetZ: swapXZ ? 0 : hullCenterL,
      hullLength,
      hullBeam: solidHalfBeam * 2,
    },
    hullMask: {
      stations,
      lowerStations,
      swapXZ,
      zMin: maskLMin,
      zMax: maskLMax,
      yBottom,
      yTop,
      maxRadSq: maxR * maxR,
    },
  };
}

/**
 * Updates one GPU hull mask slot (0 = player, 1..6 = enemies) from the ship's live
 * world matrix (position + yaw + pitch + roll + heave). Zero allocations per frame!
 */
export function updateHullMaskSlot(slotIdx, hullGroup, hullMask, active = true) {
  if (slotIdx < 0 || slotIdx >= MAX_HULL_MASKS) return;
  const cpu = _cpuSlots[slotIdx];

  if (!active || !hullGroup || !hullMask) {
    cpu.active = false;
    uHullBound[slotIdx].value.set(99999, 99999, 0, 0);
    uHullMeta[slotIdx].value.set(1, -1, 0, 0);
    return;
  }

  hullGroup.updateMatrixWorld(false);
  _invMat.copy(hullGroup.matrixWorld).invert();
  const me = _invMat.elements; // column-major 4x4

  // Rows 0 (local X), 1 (local Y), 2 (local Z) — swap X and Z rows if ship hull runs along local X
  let r00, r01, r02, r03, r20, r21, r22, r23;
  if (hullMask.swapXZ) {
    r00 = me[2]; r01 = me[6]; r02 = me[10]; r03 = me[14];
    r20 = me[0]; r21 = me[4]; r22 = me[8];  r23 = me[12];
  } else {
    r00 = me[0]; r01 = me[4]; r02 = me[8];  r03 = me[12];
    r20 = me[2]; r21 = me[6]; r22 = me[10]; r23 = me[14];
  }
  const r10 = me[1], r11 = me[5], r12 = me[9], r13 = me[13];

  uHullInvRow0[slotIdx].value.set(r00, r01, r02, r03);
  uHullInvRow1[slotIdx].value.set(r10, r11, r12, r13);
  uHullInvRow2[slotIdx].value.set(r20, r21, r22, r23);

  const st = hullMask.stations;
  const lst = hullMask.lowerStations || st;
  uHullProf0[slotIdx].value.set(st[0], st[1], st[2], st[3]);
  uHullProf1[slotIdx].value.set(st[4], st[5], st[6], st[7]);
  uHullLow0[slotIdx].value.set(lst[0], lst[1], lst[2], lst[3]);
  uHullLow1[slotIdx].value.set(lst[4], lst[5], lst[6], lst[7]);
  uHullMeta[slotIdx].value.set(hullMask.zMin, hullMask.zMax, hullMask.yBottom, hullMask.yTop);

  _worldCenter.setFromMatrixPosition(hullGroup.matrixWorld);
  uHullBound[slotIdx].value.set(_worldCenter.x, _worldCenter.z, hullMask.maxRadSq, 1.0);

  cpu.active = true;
  cpu.wx = _worldCenter.x;
  cpu.wz = _worldCenter.z;
  cpu.rSq = hullMask.maxRadSq;
  cpu.e[0] = r00; cpu.e[1] = r01; cpu.e[2] = r02; cpu.e[3] = r03;
  cpu.e[4] = r10; cpu.e[5] = r11; cpu.e[6] = r12; cpu.e[7] = r13;
  cpu.e[8] = r20; cpu.e[9] = r21; cpu.e[10] = r22; cpu.e[11] = r23;
  cpu.stations.set(st);
  cpu.lowerStations.set(lst);
  cpu.zMin = hullMask.zMin;
  cpu.zMax = hullMask.zMax;
  cpu.yBottom = hullMask.yBottom;
  cpu.yTop = hullMask.yTop;
}

/**
 * Appends a WGSL-safe end-of-fragment tapered hull cutout `Discard()` check.
 * MUST be placed AFTER all texture/derivative lookups in a TSL `Fn` so zero
 * non-uniform control flow warnings ever trigger on WebGPU drivers.
 */
export function appendHullDiscardCheck(worldPosNode = positionWorld) {
  const wp4 = vec4(worldPosNode, float(1.0));
  for (let i = 0; i < MAX_HULL_MASKS; i++) {
    const b = uHullBound[i];
    const relX = worldPosNode.x.sub(b.x);
    const relZ = worldPosNode.z.sub(b.y);
    const d2 = relX.mul(relX).add(relZ.mul(relZ));

    If(b.w.greaterThan(float(0.5)).and(d2.lessThan(b.z)), () => {
      const m = uHullMeta[i];
      const lx = dot(uHullInvRow0[i], wp4);
      const ly = dot(uHullInvRow1[i], wp4);
      const lz = dot(uHullInvRow2[i], wp4);
      const zSpan = max(m.y.sub(m.x), float(0.01));
      const t = lz.sub(m.x).div(zSpan);

      If(
        t.greaterThan(float(0.0))
          .and(t.lessThan(float(1.0)))
          .and(ly.greaterThan(m.z))
          .and(ly.lessThan(m.w)),
        () => {
          const p0 = uHullProf0[i];
          const p1 = uHullProf1[i];
          const l0 = uHullLow0[i];
          const l1 = uHullLow1[i];
          const s = t.mul(float(7.0));
          const wUp = s.lessThan(float(1.0)).select(mix(p0.x, p0.y, s),
            s.lessThan(float(2.0)).select(mix(p0.y, p0.z, s.sub(1.0)),
            s.lessThan(float(3.0)).select(mix(p0.z, p0.w, s.sub(2.0)),
            s.lessThan(float(4.0)).select(mix(p0.w, p1.x, s.sub(3.0)),
            s.lessThan(float(5.0)).select(mix(p1.x, p1.y, s.sub(4.0)),
            s.lessThan(float(6.0)).select(mix(p1.y, p1.z, s.sub(5.0)),
              mix(p1.z, p1.w, s.sub(6.0))))))));
          const wLo = s.lessThan(float(1.0)).select(mix(l0.x, l0.y, s),
            s.lessThan(float(2.0)).select(mix(l0.y, l0.z, s.sub(1.0)),
            s.lessThan(float(3.0)).select(mix(l0.z, l0.w, s.sub(2.0)),
            s.lessThan(float(4.0)).select(mix(l0.w, l1.x, s.sub(3.0)),
            s.lessThan(float(5.0)).select(mix(l1.x, l1.y, s.sub(4.0)),
            s.lessThan(float(6.0)).select(mix(l1.y, l1.z, s.sub(5.0)),
              mix(l1.z, l1.w, s.sub(6.0))))))));
          const ySpan = max(m.w.sub(m.z), float(0.01));
          const vT = ly.sub(m.z).div(ySpan);
          const w = mix(wLo, wUp, vT);
          If(abs(lx).lessThan(w), () => {
            Discard();
          });
        }
      );
    });
  }
}

/**
 * Super-cheap CPU point-in-hull check (keeps Stage-1 splash droplets & mist outside hulls).
 */
export function isPointInsideAnyHull(wx, wy, wz) {
  for (let i = 0; i < MAX_HULL_MASKS; i++) {
    const c = _cpuSlots[i];
    if (!c.active) continue;
    const dx = wx - c.wx;
    const dz = wz - c.wz;
    if (dx * dx + dz * dz >= c.rSq) continue;
    const e = c.e;
    const lx = e[0] * wx + e[1] * wy + e[2] * wz + e[3];
    const ly = e[4] * wx + e[5] * wy + e[6] * wz + e[7];
    const lz = e[8] * wx + e[9] * wy + e[10] * wz + e[11];
    if (ly <= c.yBottom || ly >= c.yTop) continue;
    const t = (lz - c.zMin) / Math.max(0.01, c.zMax - c.zMin);
    if (t <= 0 || t >= 1) continue;
    const s = t * 7.0;
    const idx = Math.min(6, Math.floor(s));
    const f = s - idx;
    const wUp = c.stations[idx] + (c.stations[idx + 1] - c.stations[idx]) * f;
    const wLo = c.lowerStations[idx] + (c.lowerStations[idx + 1] - c.lowerStations[idx]) * f;
    const vT = (ly - c.yBottom) / Math.max(0.01, c.yTop - c.yBottom);
    const w = wLo + (wUp - wLo) * vT;
    if (Math.abs(lx) < w) return true;
  }
  return false;
}
