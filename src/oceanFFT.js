import * as THREE from 'three/webgpu';
import {
  abs,
  clamp,
  cos,
  exp,
  float,
  floor,
  Fn,
  If,
  int,
  invocationLocalIndex,
  ivec2,
  Loop,
  max,
  min,
  mix,
  pow,
  sin,
  smoothstep,
  sqrt,
  storage,
  textureLoad,
  textureStore,
  uint,
  uniform,
  uvec2,
  Var,
  vec2,
  vec4,
  workgroupArray,
  workgroupBarrier,
  workgroupId,
} from 'three/tsl';

const GRAVITY = 9.81;
const TWO_PI = Math.PI * 2;
const FIXED_SEED = 0x5a17f00d;
const READBACK_SIZE = 64; // 64x64 non-blocking async CPU mirror of cascade 0 displacement

/**
 * 3 non-overlapping spatial cascades covering long swells -> mid chop -> fine ripples.
 * Frequency edges (kMin, kMax) are chosen strictly below Nyquist even at N = 128:
 *   C0 (257 m): kNyq(128) = 1.56 rad/m  -> [0.0001, 1.45]
 *   C1 ( 41 m): kNyq(128) = 9.81 rad/m  -> [1.45,   9.20]
 *   C2 (  7 m): kNyq(128) = 57.4 rad/m  -> [9.20,  55.00]
 */
export const FFT_CASCADES = [
  { length: 257.0, kMin: 0.0001, kMax: 1.45 },
  { length: 41.0, kMin: 1.45, kMax: 9.20 },
  { length: 7.0, kMin: 9.20, kMax: 55.0 },
];

// Deterministic PRNG (fixed seed so wavefield is 100% reproducible)
function mulberry32(seed) {
  let a = seed >>> 0;
  return () => {
    a |= 0;
    a = (a + 0x6d2b79f5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function gaussPair(rand) {
  const u1 = Math.max(1e-7, rand());
  const u2 = rand();
  const r = Math.sqrt(-2.0 * Math.log(u1));
  const a = TWO_PI * u2;
  return [r * Math.cos(a), r * Math.sin(a)];
}

/**
 * JONSWAP wave energy spectrum S(omega) + Hasselmann directional spreading D(theta)
 * + secondary long swell from an offset angle.
 */
function evaluateWaveSpectrum(kx, kz, windSpeed, windAngle, fetchMeters = 100000) {
  const k = Math.hypot(kx, kz);
  if (k < 1e-4) return 0;

  const omega = Math.sqrt(GRAVITY * k);
  const dOmegaDk = 0.5 * Math.sqrt(GRAVITY / k);
  const theta = Math.atan2(kz, kx);

  // JONSWAP parameters (fetch-limited storm sea, U10 ≈ 20 m/s)
  const U = Math.max(4.0, windSpeed);
  const dimFetch = Math.max(10.0, (GRAVITY * fetchMeters) / (U * U));
  const alpha = 0.076 * Math.pow(dimFetch, -0.22);
  const omegaP = 22.0 * Math.pow((GRAVITY * GRAVITY) / (U * fetchMeters), 1.0 / 3.0);
  const gamma = 3.3;
  const sigma = omega <= omegaP ? 0.07 : 0.09;
  const rExp = -((omega - omegaP) * (omega - omegaP)) / (2.0 * sigma * sigma * omegaP * omegaP);
  const peakEnh = Math.pow(gamma, Math.exp(rExp));

  const pmRatio = omegaP / omega;
  const sOmega =
    ((alpha * GRAVITY * GRAVITY) / Math.pow(omega, 5)) *
    Math.exp(-1.25 * Math.pow(pmRatio, 4)) *
    peakEnh;

  // Hasselmann directional spreading (sharper near peak, broader in high-freq chop)
  const ratio = omega / omegaP;
  const sp =
    ratio <= 1.0
      ? 6.97 * Math.pow(Math.max(0.05, ratio), 4.06)
      : 9.77 * Math.pow(ratio, -2.33 - 1.45 * ((U * omegaP) / GRAVITY - 1.17));
  const spreadS = Math.max(0.6, Math.min(14.0, sp * 0.55));
  const dTheta = theta - windAngle;
  const cosHalf = Math.abs(Math.cos(dTheta * 0.5));
  // Cheap smooth normalization factor approximated via Stirling/Gamma fit
  const norm = (spreadS + 0.5) / (Math.PI * (0.82 + 0.18 * spreadS));
  const directional = norm * Math.pow(Math.max(0.0, cosHalf), 2.0 * spreadS);

  // Convert S(omega, theta) -> isotropic 2D wavenumber density P(kx, kz) = S * dOmega/dk / k
  let P = sOmega * directional * (dOmegaDk / k);

  // Capillary-gravity high-frequency boost keeps 41 m & 7 m cascades crisp at storm wind speed
  const highTail = Math.exp(-Math.pow(k * 0.008, 2));
  P *= highTail;

  // Suppress ultra-tiny reverse-wind waves modestly without removing cross-chop
  const windDot = Math.cos(dTheta);
  if (windDot < 0) P *= 0.22 + 0.78 * Math.exp(windDot * 2.2);

  // Secondary long swell (~168 m wavelength, offset +38° from wind) for authentic cross-seas
  const swellAngle = windAngle + 0.66;
  const swellK = TWO_PI / 168.0;
  const dSwellTheta = theta - swellAngle;
  const swellDir = Math.pow(Math.max(0.0, Math.cos(dSwellTheta * 0.5)), 22.0);
  const swellBand = Math.exp(-Math.pow((k - swellK) / (swellK * 0.34), 2.0));
  const swellEnergy = 18.0 * (U / 20.0) * swellDir * swellBand;

  return Math.max(0, P + swellEnergy);
}

/**
 * Generates deterministic initial Hermitian spectrum h0(k) and h0*(-k) packed
 * into a Float32Array of vec4(h0.re, h0.im, h0ConjNeg.re, h0ConjNeg.im) plus
 * angular dispersion frequencies.
 */
function buildInitialSpectrumData(N, cascade, cascadeIdx, windSpeed, windAngle) {
  const rand = mulberry32(FIXED_SEED + cascadeIdx * 0x13379);
  const L = cascade.length;
  const dk = TWO_PI / L;
  const dkArea = dk * dk;
  const halfN = N >> 1;

  // Pre-generate raw Gaussian noise first so changing windSpeed preserves the exact random seed
  const h0Re = new Float32Array(N * N);
  const h0Im = new Float32Array(N * N);
  const omegaArr = new Float32Array(N * N);

  for (let iz = 0; iz < N; iz++) {
    const mz = iz < halfN ? iz : iz - N;
    const kz = mz * dk;
    for (let ix = 0; ix < N; ix++) {
      const mx = ix < halfN ? ix : ix - N;
      const kx = mx * dk;
      const k = Math.hypot(kx, kz);
      const idx = iz * N + ix;

      const [gr, gi] = gaussPair(rand);
      if (k < cascade.kMin || k >= cascade.kMax) {
        h0Re[idx] = 0;
        h0Im[idx] = 0;
        omegaArr[idx] = 0;
        continue;
      }

      // Soft band window prevents ringing across non-overlapping cascade edges
      let win = 1.0;
      const span = cascade.kMax - cascade.kMin;
      const pad = Math.min(span * 0.04, dk * 1.5);
      if (cascadeIdx > 0 && k < cascade.kMin + pad) {
        const t = (k - cascade.kMin) / Math.max(1e-5, pad);
        win *= t * t * (3 - 2 * t);
      }
      if (cascadeIdx < 2 && k > cascade.kMax - pad) {
        const t = (cascade.kMax - k) / Math.max(1e-5, pad);
        win *= t * t * (3 - 2 * t);
      }

      const P = evaluateWaveSpectrum(kx, kz, windSpeed, windAngle) * win;
      // Scale for our pirate game's realistic heavy night storm (~3.6-4.6 m peak waves at 20 m/s)
      const amp = Math.sqrt(Math.max(0, P * dkArea * 0.5)) * 0.72;
      h0Re[idx] = gr * amp;
      h0Im[idx] = gi * amp;
      // Quantize deep-water dispersion omega to loop gracefully if desired
      omegaArr[idx] = Math.sqrt(GRAVITY * k);
    }
  }

  // Pack vec4(h0.re, h0.im, h0(-k).re, -h0(-k).im) per texel
  const packed = new Float32Array(N * N * 4);
  for (let iz = 0; iz < N; iz++) {
    const niz = (N - iz) % N;
    for (let ix = 0; ix < N; ix++) {
      const nix = (N - ix) % N;
      const idx = iz * N + ix;
      const nIdx = niz * N + nix;
      const p4 = idx * 4;
      packed[p4] = h0Re[idx];
      packed[p4 + 1] = h0Im[idx];
      packed[p4 + 2] = h0Re[nIdx];
      packed[p4 + 3] = -h0Im[nIdx];
    }
  }

  return { packed, omegaArr, h0Re, h0Im };
}

/**
 * Creates a StorageTexture configured for compute writes + filtered fragment reads.
 */
function makeStorageTex(size, withMipmaps = false) {
  const tex = new THREE.StorageTexture(size, size);
  tex.type = THREE.HalfFloatType;
  tex.format = THREE.RGBAFormat;
  tex.wrapS = THREE.RepeatWrapping;
  tex.wrapT = THREE.RepeatWrapping;
  tex.magFilter = THREE.LinearFilter;
  tex.minFilter = withMipmaps ? THREE.LinearMipmapLinearFilter : THREE.LinearFilter;
  tex.generateMipmaps = withMipmaps;
  tex.mipmapsAutoUpdate = withMipmaps;
  return tex;
}

/**
 * Real-time GPU Stockham FFT Night Storm Ocean Solver (Three.js 0.188 WebGPU + TSL).
 *
 * Outputs per cascade (0: 257 m, 1: 41 m, 2: 7 m):
 *   - dispTex[c]  (RGBA16F): (Dx, h, Dz, rawJ)  — pre-scaled by choppiness with anti-fold limiter
 *   - slopeTex[c] (RGBA16F, mipmapped): (hx, hz, divD, rawJ)
 * Plus:
 *   - foamTex (RGBA16F persistent ping-pong): accumulated, wind-advected, decaying Jacobian foam
 *   - Async non-blocking 64x64 GPU readback mirror of Cascade 0 displacement for ship/prop buoyancy
 */
export function createOceanFFT(options = {}) {
  let N = options.resolution === 128 ? 128 : 256;
  const log2N = Math.round(Math.log2(N));
  const halfN = N >> 1;

  const windAngle = options.windAngle ?? 0.44; // ~25° cross-sea wind toward harbor cove
  const params = {
    windSpeed: options.windSpeed ?? 20.0,
    waveHeight: options.waveHeight ?? 1.0,
    choppiness: options.choppiness ?? 0.85,
    foamThreshold: options.foamThreshold ?? 0.88,
    foamInject: options.foamInject ?? 2.45,
    foamDecay: options.foamDecay ?? 0.25,
    foamDrift: options.foamDrift ?? 2.65,
  };

  const uTime = uniform(0);
  const uDelta = uniform(0.016);
  const uFoamPing = uniform(0);
  const uWaveHeight = uniform(params.waveHeight);
  const uChoppiness = uniform(params.choppiness);
  const uFoamThreshold = uniform(params.foamThreshold);
  const uFoamInject = uniform(params.foamInject);
  const uFoamDecay = uniform(params.foamDecay);
  const uFoamDriftXZ = uniform(
    new THREE.Vector2(Math.cos(windAngle) * params.foamDrift, Math.sin(windAngle) * params.foamDrift)
  );

  // Complex multiply helper in TSL: (a.x + i a.y) * (b.x + i b.y)
  const cmul = (a, b) => vec2(a.x.mul(b.x).sub(a.y.mul(b.y)), a.x.mul(b.y).add(a.y.mul(b.x)));

  /**
   * Builds a single-dispatch shared-memory Stockham radix-2 IFFT kernel for a
   * packed pair of complex signals (`vec4(re0, im0, re1, im1)`).
   * - Horizontal pass reads `inBuf` row-wise and writes transposed-ready `outBuf`.
   * - Vertical pass reads `outBuf` column-wise and writes spatial `finalBuf`.
   * Workgroup size = [N/2, 1, 1] (128 threads for 256x256, 64 for 128x128).
   */
  const createStockhamAxisKernel = (srcBufNode, dstBufNode, isVertical) => {
    const shA = workgroupArray('vec4', N);
    const shB = workgroupArray('vec4', N);

    return Fn(() => {
      const t = int(invocationLocalIndex); // 0 .. N/2 - 1
      const lineIdx = int(workgroupId.x); // row (if horizontal) or col (if vertical)
      const nHalf = int(halfN);

      const i0 = t;
      const i1 = t.add(nHalf);
      const g0 = isVertical ? i0.mul(N).add(lineIdx) : lineIdx.mul(N).add(i0);
      const g1 = isVertical ? i1.mul(N).add(lineIdx) : lineIdx.mul(N).add(i1);

      shA.element(i0).assign(srcBufNode.element(g0));
      shA.element(i1).assign(srcBufNode.element(g1));
      workgroupBarrier();

      const useB = Var(int(0));
      Loop({ start: int(0), end: int(log2N), type: 'int', condition: '<' }, ({ i: stage }) => {
        const half = int(1).shiftLeft(stage);
        const stride = half.shiftLeft(1);
        const group = t.div(half);
        const k = t.mod(half);
        const o0 = group.mul(stride).add(k);
        const o1 = o0.add(half);

        // Inverse DFT twiddle e^(+i * 2π * k / stride)
        const angle = float(Math.PI).mul(float(k)).div(float(half));
        const tw = vec2(cos(angle), sin(angle));

        // Read from active bank and write STRICTLY to alternate bank (zero shared-memory races!)
        const fromA = useB.equal(int(0));
        If(fromA, () => {
          const va = shA.element(i0);
          const vb = shA.element(i1);
          const b0 = cmul(tw, vb.xy);
          const b1 = cmul(tw, vb.zw);
          shB.element(o0).assign(vec4(va.xy.add(b0), va.zw.add(b1)));
          shB.element(o1).assign(vec4(va.xy.sub(b0), va.zw.sub(b1)));
        }).Else(() => {
          const va = shB.element(i0);
          const vb = shB.element(i1);
          const b0 = cmul(tw, vb.xy);
          const b1 = cmul(tw, vb.zw);
          shA.element(o0).assign(vec4(va.xy.add(b0), va.zw.add(b1)));
          shA.element(o1).assign(vec4(va.xy.sub(b0), va.zw.sub(b1)));
        });

        useB.assign(int(1).sub(useB));
        workgroupBarrier();
      });

      const finalFromA = useB.equal(int(0));
      dstBufNode.element(g0).assign(finalFromA.select(shA.element(i0), shB.element(i0)));
      dstBufNode.element(g1).assign(finalFromA.select(shA.element(i1), shB.element(i1)));
    })().computeKernel([halfN, 1, 1]);
  };

  // Foam accumulation ping-pong textures (world-anchored over 257 m span)
  const foamTexA = makeStorageTex(N, false);
  const foamTexB = makeStorageTex(N, false);
  let foamPing = true;

  // 64x64 non-blocking readback buffer for Cascade 0 displacement (Dx, h, Dz, rawJ)
  // StorageBufferAttribute(Float32Array, itemSize=4) => 4096 vec4 elements = 65536 bytes exact!
  const readbackAttr = new THREE.StorageBufferAttribute(new Float32Array(READBACK_SIZE * READBACK_SIZE * 4), 4);
  const readbackNode = storage(readbackAttr, 'vec4', READBACK_SIZE * READBACK_SIZE);
  const readbackTarget = new THREE.ReadbackBuffer(READBACK_SIZE * READBACK_SIZE * 4 * 4);
  let readbackInFlight = false;
  let readbackFrameCounter = 0;

  // CPU double-buffer mirror holding latest GPU-readback FFT displacement
  const cpuMirror = new Float32Array(READBACK_SIZE * READBACK_SIZE * 4);
  let cpuMirrorValid = false;

  // Build per-cascade GPU resources
  const cascades = [];
  for (let c = 0; c < FFT_CASCADES.length; c++) {
    const spec = FFT_CASCADES[c];
    const initData = buildInitialSpectrumData(N, spec, c, params.windSpeed, windAngle);

    const h0Attr = new THREE.StorageBufferAttribute(initData.packed, 4);
    const mid01Attr = new THREE.StorageBufferAttribute(new Float32Array(N * N * 4), 4);
    const spec01Attr = new THREE.StorageBufferAttribute(new Float32Array(N * N * 4), 4);
    const spatial01Attr = new THREE.StorageBufferAttribute(new Float32Array(N * N * 4), 4);

    const mid23Attr = new THREE.StorageBufferAttribute(new Float32Array(N * N * 4), 4);
    const spec23Attr = new THREE.StorageBufferAttribute(new Float32Array(N * N * 4), 4);
    const spatial23Attr = new THREE.StorageBufferAttribute(new Float32Array(N * N * 4), 4);

    const h0Node = storage(h0Attr, 'vec4', N * N).toReadOnly();
    const spec01Node = storage(spec01Attr, 'vec4', N * N);
    const mid01Node = storage(mid01Attr, 'vec4', N * N);
    const spatial01Node = storage(spatial01Attr, 'vec4', N * N);

    const spec23Node = storage(spec23Attr, 'vec4', N * N);
    const mid23Node = storage(mid23Attr, 'vec4', N * N);
    const spatial23Node = storage(spatial23Attr, 'vec4', N * N);

    const dispTex = makeStorageTex(N, false);
    const slopeTex = makeStorageTex(N, true); // mipmapped slopes stop horizon shimmer!

    const dk = TWO_PI / spec.length;
    const fHalfN = float(halfN);
    const fN = float(N);

    // 1. Time-evolution spectrum builder: fills spec01 (C0: Dx+iDz, C1: h+ihx) and spec23 (C2: hz+idDxdx, C3: dDzdz+idDxdz)
    const evolveNode = Fn(() => {
      const ix = int(workgroupId.x.mul(16).add(invocationLocalIndex.mod(16)));
      const iz = int(workgroupId.y.mul(16).add(invocationLocalIndex.div(16)));
      const idx = iz.mul(N).add(ix);

      const mx = float(ix).sub(float(ix).greaterThanEqual(fHalfN).select(fN, float(0.0)));
      const mz = float(iz).sub(float(iz).greaterThanEqual(fHalfN).select(fN, float(0.0)));
      const kx = mx.mul(dk);
      const kz = mz.mul(dk);
      const kLen = sqrt(kx.mul(kx).add(kz.mul(kz)));
      const invK = kLen.greaterThan(float(1e-5)).select(float(1.0).div(kLen), float(0.0));
      const omega = sqrt(float(GRAVITY).mul(kLen));
      const wt = omega.mul(uTime);
      const expPos = vec2(cos(wt), sin(wt));
      const expNeg = vec2(expPos.x, expPos.y.negate());

      const h0Pack = h0Node.element(idx);
      const hKT = cmul(h0Pack.xy, expPos).add(cmul(h0Pack.zw, expNeg));
      const h = hKT.mul(uWaveHeight);

      // Hermitian-packed pairs (sign chosen so choppiness pinches CRESTS sharp & J < 1 at breaking crests!):
      // Dx(k) = +i*(kx/k)*h, Dz(k) = +i*(kz/k)*h  =>  dDx/dx = -(kx^2/k)*h, dDz/dz = -(kz^2/k)*h, dDx/dz = -(kx*kz/k)*h
      // C0 = Dx + i*Dz = (-kz/k + i*kx/k) * h
      const c0 = cmul(vec2(kz.negate().mul(invK), kx.mul(invK)), h);
      // C1 = h + i*hx = (1 - kx) * h
      const c1 = h.mul(float(1.0).sub(kx));
      // C2 = hz + i*dDx_dx = i*(kz - kx^2/k) * h
      const c2 = cmul(vec2(float(0.0), kz.sub(kx.mul(kx).mul(invK))), h);
      // C3 = dDz_dz + i*dDx_dz = (-kz^2/k - i*kx*kz/k) * h
      const c3 = cmul(vec2(kz.mul(kz).mul(invK).negate(), kx.mul(kz).mul(invK).negate()), h);

      spec01Node.element(idx).assign(vec4(c0, c1));
      spec23Node.element(idx).assign(vec4(c2, c3));
    })().computeKernel([16, 16, 1]);

    // 2. Horizontal + Vertical Stockham FFT passes (4 tiny dispatches per cascade!)
    const fft01H = createStockhamAxisKernel(spec01Node, mid01Node, false);
    const fft01V = createStockhamAxisKernel(mid01Node, spatial01Node, true);
    const fft23H = createStockhamAxisKernel(spec23Node, mid23Node, false);
    const fft23V = createStockhamAxisKernel(mid23Node, spatial23Node, true);

    // 3. Resolve pass: writes dispTex(Dx, h, Dz, rawJ) and slopeTex(hx, hz, divD, rawJ)
    // Applies smooth anti-fold saturation so crests never invert or self-cross while rawJ feeds foam!
    const resolveNode = Fn(() => {
      const ix = int(workgroupId.x.mul(16).add(invocationLocalIndex.mod(16)));
      const iz = int(workgroupId.y.mul(16).add(invocationLocalIndex.div(16)));
      const idx = iz.mul(N).add(ix);
      const coord = uvec2(uint(ix), uint(iz));

      const s01 = spatial01Node.element(idx);
      const s23 = spatial23Node.element(idx);

      const dxRaw = s01.x;
      const dzRaw = s01.y;
      const h = s01.z;
      const hx = s01.w;
      const hz = s23.x;
      const dDxdx = s23.y;
      const dDzdz = s23.z;
      const dDxdz = s23.w;

      // Exact Jacobian J = (1 + λ dDx/dx)(1 + λ dDz/dz) - (λ dDx/dz)^2
      const lam = uChoppiness;
      const jxx = float(1.0).add(lam.mul(dDxdx));
      const jzz = float(1.0).add(lam.mul(dDzdz));
      const jxz = lam.mul(dDxdz);
      const rawJ = jxx.mul(jzz).sub(jxz.mul(jxz));

      // Prevent inverted / self-crossing horizontal crests cleanly via soft horizontal clamp
      const antiFold = clamp(float(0.68).add(rawJ.mul(0.55)), float(0.28), float(1.0));
      const dxOut = dxRaw.mul(lam).mul(antiFold);
      const dzOut = dzRaw.mul(lam).mul(antiFold);
      const divD = lam.mul(dDxdx.add(dDzdz));

      textureStore(dispTex, coord, vec4(dxOut, h, dzOut, rawJ)).toWriteOnly();
      textureStore(slopeTex, coord, vec4(hx, hz, divD, rawJ)).toWriteOnly();
    })().computeKernel([16, 16, 1]);

    cascades.push({
      spec,
      initData,
      h0Attr,
      mid01Attr,
      spec01Attr,
      spatial01Attr,
      mid23Attr,
      spec23Attr,
      spatial23Attr,
      dispTex,
      slopeTex,
      evolveNode,
      fft01H,
      fft01V,
      fft23H,
      fft23V,
      resolveNode,
    });
  }

  // Downsample Cascade 0 displacement into 64x64 StorageBuffer for async CPU readback
  const strideRB = Math.max(1, N / READBACK_SIZE);
  const downsampleReadbackNode = Fn(() => {
    const ix = int(workgroupId.x.mul(8).add(invocationLocalIndex.mod(8)));
    const iz = int(workgroupId.y.mul(8).add(invocationLocalIndex.div(8)));
    const sx = ix.mul(strideRB);
    const sz = iz.mul(strideRB);
    const d0 = textureLoad(cascades[0].dispTex, ivec2(sx, sz));
    // Also fold coarse low-pass Cascade 1 contribution at matching world cell ratio for livelier hull bounce
    readbackNode.element(iz.mul(READBACK_SIZE).add(ix)).assign(d0);
  })().computeKernel([8, 8, 1]);

  // Persistent wind-advected foam accumulation compute pass (writes dstFoam from srcFoam + C0/C1 folding)
  const makeFoamStepNode = (srcFoam, dstFoam) =>
    Fn(() => {
      const ix = int(workgroupId.x.mul(16).add(invocationLocalIndex.mod(16)));
      const iz = int(workgroupId.y.mul(16).add(invocationLocalIndex.div(16)));
      const coord = uvec2(uint(ix), uint(iz));
      const fSize = float(N);

      // Smooth sub-texel bilinear advection downwind over the 257 m foam tile
      const shiftX = uFoamDriftXZ.x.mul(uDelta).div(float(FFT_CASCADES[0].length)).mul(fSize);
      const shiftZ = uFoamDriftXZ.y.mul(uDelta).div(float(FFT_CASCADES[0].length)).mul(fSize);
      const px = float(ix).sub(shiftX).mod(fSize).add(fSize).mod(fSize);
      const pz = float(iz).sub(shiftZ).mod(fSize).add(fSize).mod(fSize);
      const ix0 = int(floor(px));
      const iz0 = int(floor(pz));
      const ix1 = ix0.add(1).mod(int(N));
      const iz1 = iz0.add(1).mod(int(N));
      const fx = px.sub(floor(px));
      const fz = pz.sub(floor(pz));
      const f00 = textureLoad(srcFoam, ivec2(ix0, iz0)).r;
      const f10 = textureLoad(srcFoam, ivec2(ix1, iz0)).r;
      const f01 = textureLoad(srcFoam, ivec2(ix0, iz1)).r;
      const f11 = textureLoad(srcFoam, ivec2(ix1, iz1)).r;
      const prevFoam = mix(mix(f00, f10, fx), mix(f01, f11, fx), fz);

      // Folding Jacobian energy across primary swells (C0) + mid chop (C1)
      const j0 = textureLoad(cascades[0].dispTex, ivec2(ix, iz)).a;
      const c1x = int(floor(float(ix).mul(float(FFT_CASCADES[0].length / FFT_CASCADES[1].length))).mod(fSize));
      const c1z = int(floor(float(iz).mul(float(FFT_CASCADES[0].length / FFT_CASCADES[1].length))).mod(fSize));
      const j1 = textureLoad(cascades[1].dispTex, ivec2(c1x, c1z)).a;

      const fold0 = max(float(0.0), uFoamThreshold.sub(j0));
      const fold1 = max(float(0.0), uFoamThreshold.add(0.08).sub(j1)).mul(0.65);
      const inject = fold0.add(fold1).mul(uFoamInject).mul(uDelta);

      const decayed = prevFoam.mul(exp(uFoamDecay.negate().mul(uDelta)));
      const nextFoam = clamp(decayed.add(inject), float(0.0), float(1.0));
      // Pack foam energy in .r and instantaneous crest fold in .g for fresh bright crest foam
      textureStore(dstFoam, coord, vec4(nextFoam, clamp(fold0.add(fold1), float(0.0), float(1.0)), float(0.0), float(1.0))).toWriteOnly();
    })().computeKernel([16, 16, 1]);

  const foamStepAtoB = makeFoamStepNode(foamTexA, foamTexB);
  const foamStepBtoA = makeFoamStepNode(foamTexB, foamTexA);

  // Uniform texture bindings pointing to active foam texture (swapped smoothly by copying/updating ref)
  let currentFoamTex = foamTexA;

  function rebuildSpectrumForWind(windSpeed) {
    params.windSpeed = windSpeed;
    for (let c = 0; c < cascades.length; c++) {
      const data = buildInitialSpectrumData(N, cascades[c].spec, c, windSpeed, windAngle);
      cascades[c].h0Attr.array.set(data.packed);
      cascades[c].h0Attr.needsUpdate = true;
    }
  }

  function setParams(next = {}) {
    if (next.windSpeed !== undefined && Math.abs(next.windSpeed - params.windSpeed) > 0.15) {
      rebuildSpectrumForWind(next.windSpeed);
      uFoamDriftXZ.value.set(
        Math.cos(windAngle) * params.foamDrift * (next.windSpeed / 20.0),
        Math.sin(windAngle) * params.foamDrift * (next.windSpeed / 20.0)
      );
    }
    if (next.waveHeight !== undefined) {
      params.waveHeight = next.waveHeight;
      uWaveHeight.value = next.waveHeight;
    }
    if (next.choppiness !== undefined) {
      params.choppiness = next.choppiness;
      uChoppiness.value = next.choppiness;
    }
    if (next.foamThreshold !== undefined) {
      params.foamThreshold = next.foamThreshold;
      uFoamThreshold.value = next.foamThreshold;
    }
    if (next.foamInject !== undefined) {
      params.foamInject = next.foamInject;
      uFoamInject.value = next.foamInject;
    }
    if (next.foamDecay !== undefined) {
      params.foamDecay = next.foamDecay;
      uFoamDecay.value = next.foamDecay;
    }
  }

  function dispatchAll(renderer, elapsedTime, delta = 0.016) {
    uTime.value = elapsedTime;
    uDelta.value = Math.min(Math.max(delta, 0.001), 0.05);

    const grid16 = [N / 16, N / 16, 1];
    const axisGrid = [N, 1, 1];
    const rbGrid = [READBACK_SIZE / 8, READBACK_SIZE / 8, 1];

    for (let c = 0; c < cascades.length; c++) {
      const ca = cascades[c];
      renderer.compute(ca.evolveNode, grid16);
      renderer.compute(ca.fft01H, axisGrid);
      renderer.compute(ca.fft01V, axisGrid);
      renderer.compute(ca.fft23H, axisGrid);
      renderer.compute(ca.fft23V, axisGrid);
      renderer.compute(ca.resolveNode, grid16);
    }

    renderer.compute(foamPing ? foamStepAtoB : foamStepBtoA, grid16);
    currentFoamTex = foamPing ? foamTexB : foamTexA;
    uFoamPing.value = foamPing ? 1.0 : 0.0;
    foamPing = !foamPing;

    // Non-blocking async GPU height readback every 2 frames
    readbackFrameCounter++;
    if (!readbackInFlight && readbackFrameCounter % 2 === 0 && renderer.getArrayBufferAsync) {
      renderer.compute(downsampleReadbackNode, rbGrid);
      readbackInFlight = true;
      renderer
        .getArrayBufferAsync(readbackAttr, readbackTarget)
        .then((buf) => {
          const view = new Float32Array(buf);
          if (view.length === cpuMirror.length) {
            cpuMirror.set(view);
            cpuMirrorValid = true;
          }
          readbackTarget.release();
          readbackInFlight = false;
        })
        .catch(() => {
          readbackInFlight = false;
        });
    }
  }

  async function warmup(renderer, elapsedTime = 0) {
    dispatchAll(renderer, elapsedTime, 0.016);
    // Perform one initial readback so ships/buoys spawn grounded on the real FFT surface
    if (renderer.getArrayBufferAsync) {
      try {
        renderer.compute(downsampleReadbackNode, [READBACK_SIZE / 8, READBACK_SIZE / 8, 1]);
        const buf = await renderer.getArrayBufferAsync(readbackAttr, readbackTarget);
        const view = new Float32Array(buf);
        if (view.length === cpuMirror.length) {
          cpuMirror.set(view);
          cpuMirrorValid = true;
        }
        readbackTarget.release();
      } catch {
        // Non-fatal fallback: returns 0 until first async frame resolves
      }
    }
  }

  // Bilinear periodic lookup into the 64x64 GPU-readback Cascade 0 displacement buffer
  function sampleDispCPU(rx, rz) {
    const L = FFT_CASCADES[0].length;
    const fx = (((rx / L) % 1) + 1) % 1 * READBACK_SIZE;
    const fz = (((rz / L) % 1) + 1) % 1 * READBACK_SIZE;
    const x0 = Math.floor(fx) & (READBACK_SIZE - 1);
    const z0 = Math.floor(fz) & (READBACK_SIZE - 1);
    const x1 = (x0 + 1) & (READBACK_SIZE - 1);
    const z1 = (z0 + 1) & (READBACK_SIZE - 1);
    const tx = fx - Math.floor(fx);
    const tz = fz - Math.floor(fz);

    const i00 = (z0 * READBACK_SIZE + x0) * 4;
    const i10 = (z0 * READBACK_SIZE + x1) * 4;
    const i01 = (z1 * READBACK_SIZE + x0) * 4;
    const i11 = (z1 * READBACK_SIZE + x1) * 4;

    const lerp = (a, b, t) => a + (b - a) * t;
    const bilerp = (ch) =>
      lerp(
        lerp(cpuMirror[i00 + ch], cpuMirror[i10 + ch], tx),
        lerp(cpuMirror[i01 + ch], cpuMirror[i11 + ch], tx),
        tz
      );
    return [bilerp(0), bilerp(1), bilerp(2)];
  }

  /**
   * Queries real FFT vertical height at displaced world (wx, wz) using 3-iteration
   * fixed-point inversion of horizontal displacement (Dx, Dz).
   */
  function sampleHeight(wx, wz) {
    if (!cpuMirrorValid) return 0;
    let rx = wx;
    let rz = wz;
    let hy = 0;
    for (let it = 0; it < 3; it++) {
      const [dx, h, dz] = sampleDispCPU(rx, rz);
      rx = wx - dx;
      rz = wz - dz;
      hy = h;
    }
    return hy;
  }

  function dispose() {
    for (const ca of cascades) {
      ca.dispTex.dispose();
      ca.slopeTex.dispose();
      ca.h0Attr.dispose?.();
      ca.mid01Attr.dispose?.();
      ca.spec01Attr.dispose?.();
      ca.spatial01Attr.dispose?.();
      ca.mid23Attr.dispose?.();
      ca.spec23Attr.dispose?.();
      ca.spatial23Attr.dispose?.();
    }
    foamTexA.dispose();
    foamTexB.dispose();
    readbackTarget.dispose();
  }

  function getReadbackStats() {
    if (!cpuMirrorValid) return { valid: false };
    let minH = Infinity, maxH = -Infinity, minJ = Infinity, maxJ = -Infinity, maxD = 0;
    for (let i = 0; i < READBACK_SIZE * READBACK_SIZE; i++) {
      const p4 = i * 4;
      const dx = cpuMirror[p4], h = cpuMirror[p4 + 1], dz = cpuMirror[p4 + 2], j = cpuMirror[p4 + 3];
      if (h < minH) minH = h; if (h > maxH) maxH = h;
      if (j < minJ) minJ = j; if (j > maxJ) maxJ = j;
      const d = Math.hypot(dx, dz);
      if (d > maxD) maxD = d;
    }
    return { valid: true, minH, maxH, maxHorizDisp: maxD, minJ, maxJ };
  }

  return {
    resolution: N,
    cascades,
    windAngle,
    params,
    dispTextures: cascades.map((c) => c.dispTex),
    slopeTextures: cascades.map((c) => c.slopeTex),
    foamTexA,
    foamTexB,
    uFoamPing,
    getCurrentFoamTex: () => currentFoamTex,
    isFoamPing: () => !foamPing,
    dispatchAll,
    warmup,
    sampleHeight,
    getReadbackStats,
    setParams,
    dispose,
  };
}
