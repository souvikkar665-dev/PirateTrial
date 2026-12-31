import * as THREE from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { safeLoadAsset } from './safeLoad.js';

export const LANTERN_GLB_URL = './models/lantern/lantern.glb';

let _lanternProtoPromise = null;
let _cachedMetrics = null;

/**
 * Loads ./models/lantern/lantern.glb ONCE into a shared read-only prototype.
 * Never caches failed loads; callers always clone scene & materials per instance.
 */
export function loadLanternPrototype() {
  if (_lanternProtoPromise) return _lanternProtoPromise;

  const loader = new GLTFLoader();
  _lanternProtoPromise = safeLoadAsset(
    loader.loadAsync(LANTERN_GLB_URL),
    null,
    90000,
    LANTERN_GLB_URL
  ).then((gltf) => {
    if (!gltf?.scene) {
      _lanternProtoPromise = null;
      return null;
    }

    gltf.scene.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(gltf.scene);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    _cachedMetrics = {
      box,
      height: Math.max(0.001, size.y),
      centerX: center.x,
      centerY: center.y,
      centerZ: center.z,
      minY: box.min.y,
      maxY: box.max.y,
    };

    // Flag textures sRGB once on read-only prototype (never mutate per-instance material scalars here)
    gltf.scene.traverse((obj) => {
      if (!obj.isMesh || !obj.material) return;
      const mats = Array.isArray(obj.material) ? obj.material : [obj.material];
      for (const mat of mats) {
        if (mat?.map && mat.map.colorSpace !== THREE.SRGBColorSpace) {
          mat.map.colorSpace = THREE.SRGBColorSpace;
          mat.map.needsUpdate = true;
        }
        if (mat?.emissiveMap && mat.emissiveMap.colorSpace !== THREE.SRGBColorSpace) {
          mat.emissiveMap.colorSpace = THREE.SRGBColorSpace;
          mat.emissiveMap.needsUpdate = true;
        }
      }
    });

    return gltf;
  });

  return _lanternProtoPromise;
}

/**
 * Creates an isolated per-entity lantern instance from the cached lantern.glb prototype.
 * Preserves weathered metal PBR maps (baseColor, normal, ORM, AO) AND masks HDR emissive
 * strictly onto the glass panes via emissiveMap so every ship/team/beacon color stays intact.
 */
export function createLanternInstance(proto, options = {}) {
  if (!proto?.scene) return null;

  const {
    height = 1.25,
    hangFromTop = true,
    colorHex = 0xff841f,
    hdrColor = [3.2, 1.45, 0.38],
    emissiveIntensity = 0.85,
    envMapIntensity = 1.35,
  } = options;

  if (!_cachedMetrics) {
    proto.scene.updateMatrixWorld(true);
    const box = new THREE.Box3().setFromObject(proto.scene);
    const size = box.getSize(new THREE.Vector3());
    const center = box.getCenter(new THREE.Vector3());
    _cachedMetrics = {
      box,
      height: Math.max(0.001, size.y),
      centerX: center.x,
      centerY: center.y,
      centerZ: center.z,
      minY: box.min.y,
      maxY: box.max.y,
    };
  }

  const m = _cachedMetrics;
  const scale = height / m.height;

  const wrapper = new THREE.Group();
  wrapper.name = 'LanternGLBInstance';

  const cloned = proto.scene.clone(true);
  const emissiveMats = [];
  let primaryEmissiveMat = null;

  cloned.traverse((obj) => {
    if (!obj.isMesh) return;
    obj.castShadow = false;
    obj.receiveShadow = false;
    // Protect shared cached BufferGeometry from disposal during player ship swaps
    obj.userData.sharedAssetGeo = true;

    const srcMats = Array.isArray(obj.material) ? obj.material : [obj.material];
    const clonedMats = srcMats.map((origMat) => {
      if (!origMat) {
        return new THREE.MeshStandardMaterial({
          color: colorHex,
          emissive: new THREE.Color(hdrColor[0], hdrColor[1], hdrColor[2]),
          emissiveIntensity,
          roughness: 0.35,
          metalness: 0.25,
        });
      }
      const mat = origMat.clone();
      mat.color?.setHex(0xffffff);
      mat.envMapIntensity = envMapIntensity;
      if (mat.emissive) {
        mat.emissive.setRGB(hdrColor[0], hdrColor[1], hdrColor[2]);
        mat.emissiveIntensity = emissiveIntensity;
        emissiveMats.push(mat);
        if (!primaryEmissiveMat) primaryEmissiveMat = mat;
      }
      mat.needsUpdate = true;
      return mat;
    });

    obj.material = Array.isArray(obj.material) ? clonedMats : clonedMats[0];
  });

  cloned.scale.setScalar(scale);
  // Align either top bail loop (y=0, hanging down on ships) or base plate (y=0, standing on pier)
  const anchorY = hangFromTop ? -m.maxY * scale : -m.minY * scale;
  cloned.position.set(-m.centerX * scale, anchorY, -m.centerZ * scale);
  wrapper.add(cloned);

  // Approximate vertical center of glass chamber (~28% above base of lantern.glb)
  const glassCenterLocalY = (m.minY + m.height * 0.28) * scale + anchorY;

  return {
    group: wrapper,
    emissiveMats,
    primaryEmissiveMat,
    centerY: glassCenterLocalY,
    height,
    scale,
  };
}
