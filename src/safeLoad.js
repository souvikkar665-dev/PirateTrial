import * as THREE from 'three/webgpu';

/**
 * Wraps a loader promise with a hard timeout and error trap so a single 404,
 * HTML fallback ("Unexpected token '<'"), or slow network stall can NEVER hang
 * startup. Call inside `runWithConcurrency` so each asset's timeout starts ONLY
 * when its download actually begins (not while sitting in the browser queue!).
 */
export function safeLoadAsset(promise, fallbackValue = null, timeoutMs = 30000, label = '') {
  let timer = null;
  let settled = false;

  const timeoutPromise = new Promise((resolve) => {
    timer = setTimeout(() => {
      if (settled) return;
      settled = true;
      console.warn(`[safeLoad] Timeout (${timeoutMs}ms) loading ${label || 'asset'} — using fallback.`);
      resolve(fallbackValue);
    }, timeoutMs);
  });

  const guarded = Promise.resolve(promise)
    .then((result) => {
      if (settled) return fallbackValue;
      settled = true;
      if (timer) clearTimeout(timer);
      return result ?? fallbackValue;
    })
    .catch((err) => {
      if (settled) return fallbackValue;
      settled = true;
      if (timer) clearTimeout(timer);
      const reason = err?.message || err;
      console.warn(`[safeLoad] Failed loading ${label || 'asset'} (${reason}) — using fallback.`);
      return fallbackValue;
    });

  return Promise.race([guarded, timeoutPromise]);
}

/**
 * Executes an array of async factory thunks `() => Promise` with a bounded
 * concurrency limit so browsers never choke their 6-connection HTTP/1.1 pool
 * or trigger false simultaneous timeouts across large 2K model/texture batches.
 */
export async function runWithConcurrency(taskFns, concurrency = 4, onItemDone = null) {
  const results = new Array(taskFns.length);
  let nextIdx = 0;
  let doneCount = 0;

  const worker = async () => {
    while (nextIdx < taskFns.length) {
      const i = nextIdx++;
      results[i] = await taskFns[i]();
      doneCount++;
      if (onItemDone) onItemDone(doneCount, taskFns.length, i);
    }
  };

  const poolSize = Math.max(1, Math.min(concurrency, taskFns.length));
  await Promise.all(Array.from({ length: poolSize }, () => worker()));
  return results;
}

/**
 * Tiny 2x2 solid-color DataTexture fallback for JPG terrain/bark/leaf maps.
 */
export function createSolidDataTexture(r, g, b, isSRGB = false) {
  const data = new Uint8Array([
    r, g, b, 255,
    r, g, b, 255,
    r, g, b, 255,
    r, g, b, 255,
  ]);
  const tex = new THREE.DataTexture(data, 2, 2, THREE.RGBAFormat);
  tex.colorSpace = isSRGB ? THREE.SRGBColorSpace : THREE.NoColorSpace;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Procedural overcast dark storm equirectangular DataTexture used only if
 * ./sky.hdr fails or times out over slow networks.
 */
export function createFallbackSkyTexture() {
  const w = 64;
  const h = 32;
  const data = new Uint8Array(w * h * 4);
  for (let y = 0; y < h; y++) {
    const v = y / (h - 1);
    const horizon = Math.pow(1 - Math.abs(v - 0.45) * 2, 2);
    const r = Math.round(14 + horizon * 24 + (1 - v) * 8);
    const g = Math.round(22 + horizon * 30 + (1 - v) * 10);
    const b = Math.round(34 + horizon * 42 + (1 - v) * 12);
    for (let x = 0; x < w; x++) {
      const idx = (y * w + x) * 4;
      const band = Math.sin((x / w) * Math.PI * 6 + y * 0.4) * 5;
      data[idx] = Math.max(0, Math.min(255, r + band));
      data[idx + 1] = Math.max(0, Math.min(255, g + band));
      data[idx + 2] = Math.max(0, Math.min(255, b + band));
      data[idx + 3] = 255;
    }
  }
  const tex = new THREE.DataTexture(data, w, h, THREE.RGBAFormat);
  tex.mapping = THREE.EquirectangularReflectionMapping;
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.minFilter = THREE.LinearFilter;
  tex.magFilter = THREE.LinearFilter;
  tex.needsUpdate = true;
  return tex;
}

/**
 * Returns null so callers skip spawning missing secondary island rocks/foliage/props
 * instead of ever generating grey sphere/dodecahedron placeholder blobs.
 */
export function createProceduralFallbackGltf() {
  return null;
}

/**
 * Procedural wooden sloop { scene } fallback used only if both the target ship
 * .glb AND ./ship.glb fail to load.
 */
export function createFallbackShipGltf() {
  const root = new THREE.Group();
  root.name = 'FallbackShip';

  const woodMat = new THREE.MeshStandardMaterial({ color: 0x3b2a1c, roughness: 0.42 });
  const sailMat = new THREE.MeshStandardMaterial({ color: 0x6f757c, roughness: 0.6, side: THREE.DoubleSide });

  const hull = new THREE.Mesh(new THREE.BoxGeometry(0.32, 0.18, 1.0), woodMat);
  hull.name = 'FallbackShipHull';
  hull.position.y = 0.10;
  root.add(hull);

  const mast = new THREE.Mesh(new THREE.CylinderGeometry(0.018, 0.024, 0.68, 6), woodMat);
  mast.position.set(0, 0.48, 0.04);
  root.add(mast);

  const sail = new THREE.Mesh(new THREE.PlaneGeometry(0.42, 0.34), sailMat);
  sail.name = 'FallbackShipSail';
  sail.position.set(0, 0.52, 0.07);
  root.add(sail);

  return { scene: root };
}
