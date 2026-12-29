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
  const baseOutputNode = scenePassColor.add(bloomPass.mul(uBloomStrength));
  renderPipeline.outputNode = baseOutputNode;
  let activeOutputNode = baseOutputNode;

  return {
    renderPipeline,
    sceneColorNode: scenePassColor,
    bloomPass,
    bloomStrengthUniform: uBloomStrength,
    baseOutputNode,
    setSpyglassNode(nodeOrNull) {
      const next = nodeOrNull || baseOutputNode;
      if (next === activeOutputNode) return;
      activeOutputNode = next;
      renderPipeline.outputNode = next;
      renderPipeline.needsUpdate = true;
    },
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
