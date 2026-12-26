import { RenderPipeline } from 'three/webgpu';
import { pass } from 'three/tsl';
import { bloom } from 'three/addons/tsl/display/BloomNode.js';

/**
 * Lightweight filmic WebGPU RenderPipeline (Intel Iris Xe friendly):
 * scene pass + tuned specular bloom (threshold 0.88, strength 0.42) giving
 * rich sheen to wet wood, wave glints, lightning bolts, and swinging lanterns.
 */
export function createPostProcessing(renderer, scene, camera) {
  const renderPipeline = new RenderPipeline(renderer);
  const scenePass = pass(scene, camera);
  const scenePassColor = scenePass.getTextureNode('output');

  const bloomPass = bloom(scenePassColor, 0.36, 0.45, 0.96);
  renderPipeline.outputNode = scenePassColor.add(bloomPass);

  return {
    renderPipeline,
    bloomPass,
    render() {
      renderPipeline.render();
    },
  };
}
