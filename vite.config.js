import { defineConfig } from 'vite';

export default defineConfig({
  server: {
    port: 5173,
    open: false,
  },
  optimizeDeps: {
    include: [
      'three/webgpu',
      'three/tsl',
      'three/addons/controls/OrbitControls.js',
      'three/addons/loaders/HDRLoader.js',
      'three/addons/loaders/GLTFLoader.js',
      'three/addons/loaders/DRACOLoader.js',
      'three/addons/tsl/display/BloomNode.js',
    ],
  },
  build: {
    target: 'esnext',
  },
});
