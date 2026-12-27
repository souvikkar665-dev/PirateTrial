/**
 * GPU adapter detection, Auto / High / Optimized profile manager,
 * persistent user selection (`localStorage`), and live FPS / frame-time tracker.
 *
 * Rules:
 *  - Request a `high-performance` WebGPU adapter and read `adapter.info`,
 *    falling back to WebGL `WEBGL_debug_renderer_info` when WebGPU strings are blank.
 *  - NVIDIA discrete GPU -> HIGH profile (never auto-downgraded).
 *  - Intel integrated GPU -> OPTIMIZED profile.
 *  - Other / unknown GPU -> start HIGH; in Auto mode only, switch to OPTIMIZED
 *    if FPS stays below 22 for 5 consecutive seconds after loading warmup.
 *  - User choices (`auto` | `high` | `optimized`) persist across sessions.
 */

const STORAGE_KEY = 'stormy_voyage_quality_mode';
const AUTO_DOWNGRADE_WARMUP_SEC = 3.5;
const AUTO_DOWNGRADE_HOLD_SEC = 5.0;
const AUTO_DOWNGRADE_FPS_THRESHOLD = 22.0;

function readSavedMode() {
  try {
    const v = window.localStorage.getItem(STORAGE_KEY);
    if (v === 'auto' || v === 'high' || v === 'optimized') return v;
  } catch {
    // Ignore storage errors in sandboxed contexts
  }
  return 'auto';
}

function saveMode(mode) {
  try {
    window.localStorage.setItem(STORAGE_KEY, mode);
  } catch {
    // Ignore storage errors
  }
}

function probeWebGLRenderer() {
  let gl = null;
  try {
    const c = document.createElement('canvas');
    gl = c.getContext('webgl2') || c.getContext('webgl');
    if (!gl) return { vendor: '', renderer: '' };
    const ext = gl.getExtension('WEBGL_debug_renderer_info');
    if (!ext) {
      return {
        vendor: String(gl.getParameter(gl.VENDOR) || ''),
        renderer: String(gl.getParameter(gl.RENDERER) || ''),
      };
    }
    return {
      vendor: String(gl.getParameter(ext.UNMASKED_VENDOR_WEBGL) || ''),
      renderer: String(gl.getParameter(ext.UNMASKED_RENDERER_WEBGL) || ''),
    };
  } catch {
    return { vendor: '', renderer: '' };
  } finally {
    try {
      gl?.getExtension('WEBGL_lose_context')?.loseContext();
    } catch {
      // Ignore context release error
    }
  }
}

function cleanGpuLabel(adapterInfo, webglInfo) {
  const wgDesc = (adapterInfo?.description || '').trim();
  if (wgDesc) return wgDesc;

  // Prefer human-readable ANGLE/WebGL GPU model when WebGPU description is blank
  const rawGl = (webglInfo?.renderer || '').trim();
  const angleMatch = rawGl.match(/^ANGLE\s*\([^,]+,\s*(.+?)\s*(?:\(0x[0-9a-fA-F]+\)|Direct3D|OpenGL|Vulkan|Metal)/i);
  if (angleMatch?.[1]) return angleMatch[1].trim();
  if (rawGl) return rawGl.trim();

  const parts = [adapterInfo?.vendor, adapterInfo?.architecture, adapterInfo?.device]
    .map((s) => (s || '').trim())
    .filter(Boolean);
  return parts.length ? parts.join(' ') : 'Unknown GPU';
}

function classifyGPU(combinedText) {
  const t = combinedText.toLowerCase();

  // 1. NVIDIA discrete GPUs -> always HIGH, never auto-downgrade
  if (/nvidia|geforce|quadro|rtx|gtx|tesla/.test(t)) {
    return { classification: 'nvidia', autoProfile: 'high', allowAutoDowngrade: false };
  }

  // 2. Intel integrated GPUs (excluding discrete Intel Arc GPUs) -> OPTIMIZED
  const isIntel = /\bintel\b/.test(t);
  const isIntelArc = /\barc\b|a770|a750|a580|a380|dg2|battlemage|b580|b570/.test(t);
  const isIntelIntegrated =
    isIntel &&
    !isIntelArc &&
    (/iris|uhd|hd graphics|gen-?1[1-3]|gen-?9|xe|alder|raptor|tiger|meteor|lunar|arrow/.test(t) ||
      !/discrete/.test(t));

  if (isIntelIntegrated) {
    return { classification: 'intel-igpu', autoProfile: 'optimized', allowAutoDowngrade: false };
  }

  // 3. Other / unknown GPUs -> start HIGH; Auto mode may switch to OPTIMIZED if sustained low FPS
  return { classification: 'other', autoProfile: 'high', allowAutoDowngrade: true };
}

export async function detectGPUAndProfile() {
  let adapterInfo = null;
  let source = 'unknown';

  try {
    if (navigator.gpu?.requestAdapter) {
      const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
      if (adapter) {
        const info = adapter.info || (await adapter.requestAdapterInfo?.().catch(() => null));
        if (info) {
          adapterInfo = {
            vendor: String(info.vendor || ''),
            architecture: String(info.architecture || ''),
            device: String(info.device || ''),
            description: String(info.description || ''),
          };
          source = 'webgpu';
        }
      }
    }
  } catch {
    // Fall through cleanly to WebGL renderer backup
  }

  const webglInfo = probeWebGLRenderer();
  if ((!adapterInfo || (!adapterInfo.vendor && !adapterInfo.description)) && webglInfo.renderer) {
    source = 'webgl-fallback';
  }

  const combined = [
    adapterInfo?.vendor || '',
    adapterInfo?.architecture || '',
    adapterInfo?.device || '',
    adapterInfo?.description || '',
    webglInfo.vendor,
    webglInfo.renderer,
  ].join(' ');

  const { classification, autoProfile, allowAutoDowngrade } = classifyGPU(combined);
  const gpuInfo = {
    name: cleanGpuLabel(adapterInfo, webglInfo),
    vendor: adapterInfo?.vendor || webglInfo.vendor || 'unknown',
    architecture: adapterInfo?.architecture || '',
    classification,
    source,
    rawWebGPU: adapterInfo,
    rawWebGL: webglInfo.renderer,
  };

  let mode = readSavedMode(); // 'auto' | 'high' | 'optimized'
  let activeProfile = mode === 'auto' ? autoProfile : mode;
  let autoDowngraded = false;
  const listeners = new Set();

  // Rolling FPS / frame-time telemetry
  let smoothFrameMs = 16.7;
  let sampleTime = 0;
  let sampleFrames = 0;
  let displayFps = 0;
  let displayFrameMs = 0;
  let postLoadTime = 0;
  let lowFpsStreak = 0;

  const notify = () => {
    for (const fn of listeners) {
      fn(activeProfile, mode, autoDowngraded);
    }
  };

  return {
    getMode: () => mode,
    getActiveProfile: () => activeProfile,
    isOptimized: () => activeProfile === 'optimized',
    getGPUInfo: () => gpuInfo,
    getAutoDowngraded: () => autoDowngraded,
    getStats: () => ({
      fps: displayFps,
      frameMs: displayFrameMs,
      smoothFrameMs,
    }),
    onProfileChange(fn) {
      listeners.add(fn);
      return () => listeners.delete(fn);
    },
    setMode(nextMode) {
      if (nextMode !== 'auto' && nextMode !== 'high' && nextMode !== 'optimized') return;
      mode = nextMode;
      saveMode(nextMode);
      autoDowngraded = false;
      lowFpsStreak = 0;
      const targetProfile = mode === 'auto' ? autoProfile : mode;
      if (targetProfile !== activeProfile) {
        activeProfile = targetProfile;
      }
      notify();
    },
    recordFrame(rawDeltaMs, afterLoadReady = true) {
      if (rawDeltaMs <= 0 || rawDeltaMs > 2000) return false;
      smoothFrameMs += (rawDeltaMs - smoothFrameMs) * 0.12;
      sampleTime += rawDeltaMs;
      sampleFrames += 1;

      if (afterLoadReady) {
        postLoadTime += rawDeltaMs * 0.001;
        // Never auto-downgrade NVIDIA or explicit user HIGH choice!
        if (
          mode === 'auto' &&
          allowAutoDowngrade &&
          activeProfile === 'high' &&
          postLoadTime > AUTO_DOWNGRADE_WARMUP_SEC
        ) {
          const instFps = 1000 / Math.max(1, smoothFrameMs);
          if (instFps < AUTO_DOWNGRADE_FPS_THRESHOLD) {
            lowFpsStreak += rawDeltaMs * 0.001;
            if (lowFpsStreak >= AUTO_DOWNGRADE_HOLD_SEC) {
              activeProfile = 'optimized';
              autoDowngraded = true;
              notify();
            }
          } else {
            lowFpsStreak = 0;
          }
        }
      }

      if (sampleTime >= 400) {
        displayFrameMs = sampleTime / sampleFrames;
        displayFps = Math.round(1000 / Math.max(1, displayFrameMs));
        sampleTime = 0;
        sampleFrames = 0;
        return true; // signal HUD text refresh
      }
      return false;
    },
  };
}
