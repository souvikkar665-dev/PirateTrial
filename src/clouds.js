import * as THREE from 'three/webgpu';

/**
 * Procedural sky dome disabled in Phase 1.
 * The showcase now renders the real photographic /sky.hdr directly via
 * a custom storm-graded TSL scene.backgroundNode in src/environment.js
 * with zero synthetic/cartoon noise clouds.
 */
export function createClouds() {
  return {
    mesh: new THREE.Group(),
    update() {},
  };
}
