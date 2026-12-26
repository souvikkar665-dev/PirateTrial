import * as THREE from 'three/webgpu';

/**
 * Wraps any loader promise with a hard timeout and error trap so a single 404,
 * HTML fallback ("Unexpected token '<'"), or slow CDN stall can NEVER hang
 * Promise.all or freeze the loading screen.
 */
export function safeLoadAsset(promise, fallbackValue = null, timeoutMs = 12000, label = '') {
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
    const v = y / (h - 1); // 0 bottom .. 1 top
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
 * Lightweight procedural { scene } fallback mimicking GLTFLoader output when a
 * secondary rock, foliage, pier, or harbor prop fails to load.
 */
export function createProceduralFallbackGltf(kind = 'prop') {
  const group = new THREE.Group();
  group.name = `Fallback_${kind}`;

  if (kind === 'cliff' || kind === 'boulder' || kind === 'rock_moss') {
    const geo = new THREE.DodecahedronGeometry(kind === 'cliff' ? 2.4 : 1.4, 1);
    const mat = new THREE.MeshStandardMaterial({ color: 0x3b444d, roughness: 0.35 });
    const m = new THREE.Mesh(geo, mat);
    m.position.y = kind === 'cliff' ? 1.8 : 0.9;
    group.add(m);
  } else if (kind === 'pier') {
    const deck = new THREE.Mesh(
      new THREE.BoxGeometry(2.6, 0.25, 11.5),
      new THREE.MeshStandardMaterial({ color: 0x4f3e2e, roughness: 0.5 })
    );
    deck.position.set(0, 2.55, 2.0);
    group.add(deck);
  } else if (kind === 'crate' || kind === 'barrel' || kind === 'bucket') {
    const geo =
      kind === 'crate'
        ? new THREE.BoxGeometry(0.85, 0.85, 0.85)
        : new THREE.CylinderGeometry(0.38, 0.34, 0.9, 8);
    const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: 0x6b5038, roughness: 0.45 }));
    m.position.y = 0.45;
    group.add(m);
  } else if (kind === 'cannon') {
    const m = new THREE.Mesh(
      new THREE.CylinderGeometry(0.18, 0.24, 1.4, 8).rotateX(Math.PI / 2),
      new THREE.MeshStandardMaterial({ color: 0x262b30, roughness: 0.3, metalness: 0.8 })
    );
    m.position.y = 0.45;
    group.add(m);
  } else if (kind === 'lantern') {
    const glass = new THREE.Mesh(
      new THREE.CylinderGeometry(0.14, 0.14, 0.28, 6),
      new THREE.MeshStandardMaterial({ color: 0xffaa44, emissive: 0xff8822 })
    );
    glass.name = 'lantern_glass';
    glass.position.y = 0.2;
    group.add(glass);
  } else if (kind === 'fern' || kind === 'grass_clump' || kind === 'moss') {
    const geo = new THREE.ConeGeometry(kind === 'moss' ? 0.65 : 0.42, kind === 'moss' ? 0.18 : 0.72, 5);
    const m = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: 0x2c4a26, roughness: 0.45 }));
    m.position.y = kind === 'moss' ? 0.08 : 0.32;
    group.add(m);
  } else {
    const m = new THREE.Mesh(
      new THREE.CylinderGeometry(0.12, 0.18, 1.8, 6).rotateZ(Math.PI / 2),
      new THREE.MeshStandardMaterial({ color: 0x4b3b2c, roughness: 0.55 })
    );
    m.position.y = 0.15;
    group.add(m);
  }

  return { scene: group };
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
