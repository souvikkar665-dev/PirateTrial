import { RenderPipeline } from 'three/webgpu';
import { pass, uniform } from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';

/**
 * Filmic WebGPU RenderPipeline (Intel Iris Xe friendly):
 *  - Scene rendered into HDR linear buffer with ACESFilmicToneMapping applied
 *    by WebGPURenderer's output transform (controlled via renderer.toneMappingExposure)
 *  - Subtle bloom (threshold 1.05, strength 0.28, radius 0.42) so lightning bolts,
 *    harbor lamps, and bright silver/gold water glints glow softly without washing
 *    out the stormy night atmosphere.
 */
export function createPostProcessing(renderer, scene, camera) {
  const renderPipeline = new RenderPipeline(renderer);
  const scenePass = pass(scene, camera);
  const scenePassColor = scenePass.getTextureNode('output');

  const bloomPass = bloom(scenePassColor, 0.28, 0.42, 1.05);
  const uBloomStrength = uniform(1.0);
  renderPipeline.outputNode = scenePassColor.add(bloomPass.mul(uBloomStrength));

  return {
    renderPipeline,
    bloomPass,
    setExposure(exp) {
      renderer.toneMappingExposure = exp;
    },
    setBloomStrength(s) {
      uBloomStrength.value = s;
    },
    render() {
      renderPipeline.render();
    },
  };
}
