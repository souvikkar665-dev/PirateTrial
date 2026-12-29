import * as THREE from 'three/webgpu';
import {
  abs,
  atan,
  clamp,
  color,
  cos,
  float,
  length,
  max,
  mix,
  mx_noise_float,
  pow,
  sin,
  smoothstep,
  uniform,
  uv,
  vec2,
  vec3,
  vec4,
} from 'three/tsl';
import { onAction } from './input.js';

const MIN_MAG = 2.0;
const MAX_MAG = 10.0;
const DEFAULT_MAG = 3.0;
const WHEEL_STEP = 0.56;
const OPEN_SPEED = 2.85;
const CLOSE_SPEED = 3.2;
const SCOUT_FAR = 4200;
const SCOUT_FOG_MULT = 0.46; // Keep far islands & distant enemy ships readable while zoomed
const MIN_PITCH = -0.82;     // ~-47° down toward nearby ocean swells
const MAX_PITCH = 0.62;      // ~+35° up toward storm clouds (no gimbal flip)
const DRAG_SENS = 0.0060;

const CARDINALS = ['N', 'NE', 'E', 'SE', 'S', 'SW', 'W', 'NW'];

function easeInOutCubic(t) {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

function clampVal(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function computeOpticalFov(baseFovDeg, mag) {
  const halfRad = (baseFovDeg * Math.PI) / 360;
  return (2 * Math.atan(Math.tan(halfRad) / Math.max(1.0, mag)) * 180) / Math.PI;
}

/**
 * Pure-TSL wide-aperture (~86% viewport height clear glass) 3D-coupled spyglass shader:
 *  - Thinner brushed aged-brass bezel collar + recessed bore flutes + dark mahogany flanks
 *  - Bright, crystal-clear central 78% zone (reduced vignette & gentle rim-only CA/blur)
 *  - Multi-plane depth parallax driven by free-look yaw/pitch velocity, ship roll/pitch & shake
 *  - Completely detached from `renderPipeline.outputNode` when spyglass is OFF (zero overhead)
 */
function buildSpyglassOutputNode(postProcessing, uniforms) {
  const sceneCol = postProcessing.sceneColorNode;
  const bloomNode = postProcessing.bloomPass;
  const bloomGain = postProcessing.bloomStrengthUniform;

  const {
    uOpen,
    uZoomNorm,
    uAspect,
    uParallax,
    uGlintAngle,
    uLightning,
    uTime,
  } = uniforms;

  const baseUV = uv();
  const aspectVec = vec2(uAspect, float(1.0));
  const p = baseUV.sub(0.5).mul(aspectVec).mul(2.0);

  // Wide, eye-comfortable iris aperture (~0.90 half-height = wide ocean scouting field)
  const apertureRadius = mix(float(2.08), float(0.90), uOpen);
  const invAperture = float(1.0).div(max(apertureRadius, float(0.1)));

  // Distinct depth-parallax planes creating real 3D telescope barrel depth
  const pOuter = p.add(uParallax.mul(0.044)).mul(invAperture);
  const pBrass = p.add(uParallax.mul(0.025)).mul(invAperture);
  const pInner = p.add(uParallax.mul(0.011)).mul(invAperture);
  const pGlass = p.sub(uParallax.mul(0.016)).mul(invAperture);

  const rOuter = length(pOuter);
  const rBrass = length(pBrass);
  const rInner = length(pInner);
  const rGlass = length(pGlass);
  const angBrass = atan(pBrass.y, pBrass.x);
  const angOuter = atan(pOuter.y, pOuter.x);

  // ── Wide Curved Optical Glass (central 78% crystal sharp & bright) ──
  const rNorm = clamp(rInner, float(0.0), float(1.2));
  const r2 = rNorm.mul(rNorm);
  const r4 = r2.mul(r2);

  // Soft barrel distortion (stronger only near far rim)
  const k1 = float(0.046).add(uZoomNorm.mul(0.016)).mul(uOpen);
  const k2 = float(0.018).mul(uOpen);
  const distortScale = float(1.0).add(r2.mul(k1)).add(r4.mul(k2));
  const distOffset = pInner.mul(distortScale.mul(apertureRadius)).div(aspectVec).mul(0.5);
  const distUV = clamp(distOffset.add(0.5), vec2(0.002), vec2(0.998));

  // Delicate rim-only chromatic aberration (starts at rNorm > 0.58 so center is effortless to read)
  const caWeight = pow(smoothstep(float(0.58), float(1.00), rNorm), float(1.8))
    .mul(float(0.0052).add(uZoomNorm.mul(0.0018)))
    .mul(uOpen);
  const dirFromCenter = pInner.div(max(rInner, float(0.001)));
  const caShift = dirFromCenter.div(aspectVec).mul(caWeight);
  const uvR = clamp(distUV.add(caShift), vec2(0.002), vec2(0.998));
  const uvB = clamp(distUV.sub(caShift), vec2(0.002), vec2(0.998));

  const sCenter = sceneCol.sample(distUV).rgb;
  const sRed = sceneCol.sample(uvR).r;
  const sBlue = sceneCol.sample(uvB).b;
  let glassRGB = vec3(sRed, sCenter.g, sBlue);

  // Gentle edge micro-blur strictly outside central 78%
  const blurWeight = smoothstep(float(0.78), float(1.03), rNorm).mul(0.32).mul(uOpen);
  const blurStep = blurWeight.mul(0.0040);
  const bOffA = vec2(blurStep, blurStep.mul(0.35));
  const bOffB = vec2(blurStep.negate(), blurStep.mul(0.35).negate());
  const bOffC = vec2(blurStep.mul(-0.35), blurStep);
  const bOffD = vec2(blurStep.mul(0.35), blurStep.negate());
  const blurAvg = sceneCol.sample(clamp(distUV.add(bOffA), vec2(0.002), vec2(0.998))).rgb
    .add(sceneCol.sample(clamp(distUV.add(bOffB), vec2(0.002), vec2(0.998))).rgb)
    .add(sceneCol.sample(clamp(distUV.add(bOffC), vec2(0.002), vec2(0.998))).rgb)
    .add(sceneCol.sample(clamp(distUV.add(bOffD), vec2(0.002), vec2(0.998))).rgb)
    .mul(0.25);
  glassRGB = mix(glassRGB, blurAvg, blurWeight);

  // Keep storm bloom strictly inside open optical glass
  const insideGlassMask = float(1.0).sub(smoothstep(float(0.96), float(1.01), rInner));
  const bloomContrib = bloomNode.rgb.mul(bloomGain).mul(insideGlassMask);
  glassRGB = glassRGB.add(bloomContrib);

  // Clean bright optical clarity grade (gentle warm antique tint, slight night-scouting lift)
  const lifted = pow(max(glassRGB, vec3(0.0)), vec3(0.96));
  const gradedRGB = lifted.mul(vec3(1.075, 1.045, 0.99)).add(vec3(0.008, 0.008, 0.007));
  glassRGB = mix(glassRGB, gradedRGB, uOpen.mul(0.85));

  // Faint sea-worn rim glint / micro-scratches / salt sheen near perimeter only
  const glintDir = vec2(cos(uGlintAngle), sin(uGlintAngle));
  const glassDir = pGlass.div(max(rGlass, float(0.001)));
  const glassSpecDot = max(float(0.0), clamp(glassDir.x.mul(glintDir.x).add(glassDir.y.mul(glintDir.y)), float(-1.0), float(1.0)));
  const dustNoise = mx_noise_float(pGlass.mul(22.0).add(vec2(1.7, -3.1))).mul(0.5).add(0.5);
  const dustSpecks = smoothstep(float(0.88), float(0.98), dustNoise);
  const scratchWave = abs(sin(rGlass.mul(38.0).add(mx_noise_float(pGlass.mul(4.5)).mul(2.2))));
  const scratches = float(1.0).sub(smoothstep(float(0.0), float(0.018), scratchWave))
    .mul(smoothstep(float(0.62), float(0.94), rGlass))
    .mul(0.22);
  const saltSmear = mx_noise_float(pGlass.mul(6.5).add(vec2(uTime.mul(0.01), -4.2))).mul(0.5).add(0.5);
  const rimHaze = smoothstep(float(0.76), float(1.02), rGlass).mul(saltSmear.mul(0.35).add(0.14));

  const sheenColor = mix(color(0xffd699), color(0xd8ecff), clamp(uLightning.mul(0.85), float(0.0), float(1.0)));
  const glassGlint = sheenColor.mul(
    pow(glassSpecDot, float(4.5))
      .mul(smoothstep(float(0.45), float(0.98), rGlass))
      .mul(float(0.042).add(uLightning.mul(0.14)))
      .add(dustSpecks.mul(smoothstep(float(0.52), float(0.96), rGlass)).mul(float(0.03).add(uLightning.mul(0.07))))
      .add(scratches.mul(float(0.03).add(uLightning.mul(0.09))))
      .add(rimHaze.mul(float(0.025).add(uLightning.mul(0.06))))
  );
  glassRGB = glassRGB.add(glassGlint.mul(uOpen));

  // Soft outer rim vignette only (far wider, brighter view with zero eye strain)
  const innerVig = float(1.0).sub(smoothstep(float(0.72), float(1.03), rInner).mul(0.28).mul(uOpen));
  glassRGB = glassRGB.mul(innerVig);

  // ── Slim Recessed Machined Bore (0.968..1.000) ──
  const boreT = clamp((rInner.sub(0.968)).div(float(0.034)), float(0.0), float(1.0));
  const flute = sin(boreT.mul(float(18.85))).mul(0.5).add(0.5);
  const innerShadeLight = max(float(0.0), glassDir.x.mul(glintDir.x.negate()).add(glassDir.y.mul(glintDir.y.negate())));
  const boreCol = mix(color(0x0c0905), color(0x52391a), flute.mul(0.45).add(innerShadeLight.mul(0.52)))
    .mul(float(0.52).add(uLightning.mul(0.60)));

  // ── Sleek Thinner Brushed Aged-Brass Bezel Collar (0.996..1.096) ──
  const brassT = clamp((rBrass.sub(0.996)).div(float(0.100)), float(0.0), float(1.0));
  const bevelCurve = sin(brassT.mul(float(Math.PI)));
  const brassBrush = mx_noise_float(vec2(angBrass.mul(48.0), rBrass.mul(16.0))).mul(0.5).add(0.5);
  const brassFine = sin(angBrass.mul(140.0)).mul(0.5).add(0.5);
  const brassDir = pBrass.div(max(rBrass, float(0.001)));
  const brassSpec = pow(
    max(float(0.0), brassDir.x.mul(glintDir.x).add(brassDir.y.mul(glintDir.y))),
    float(6.0)
  );
  const brassBackRim = pow(
    max(float(0.0), brassDir.x.mul(glintDir.x.negate()).add(brassDir.y.mul(glintDir.y.negate()))),
    float(3.0)
  );

  // 8 embossed brass bezel rivets cleanly scaled to sleeker collar
  const rivetWave = cos(angBrass.mul(8.0)).mul(0.5).add(0.5);
  const rivetRadial = float(1.0).sub(smoothstep(float(0.0), float(0.24), abs(brassT.sub(0.54))));
  const rivetHalo = smoothstep(float(0.915), float(0.960), rivetWave).mul(float(1.0).sub(smoothstep(float(0.0), float(0.28), abs(brassT.sub(0.54)))));
  const rivetMask = smoothstep(float(0.955), float(0.990), rivetWave).mul(rivetRadial);

  const innerLip = float(1.0).sub(smoothstep(float(0.0), float(0.11), brassT));
  const outerGroove = smoothstep(float(0.84), float(1.0), brassT);

  let brassCol = mix(color(0x2a1c0b), color(0xd2a445), bevelCurve.mul(0.78).add(brassBrush.mul(0.16)).add(brassFine.mul(0.06)));
  brassCol = brassCol.add(sheenColor.mul(brassSpec.mul(0.48).add(brassBackRim.mul(0.15)).add(innerLip.mul(0.36))));
  brassCol = brassCol.mul(float(1.0).sub(rivetHalo.mul(0.35)));
  brassCol = mix(brassCol, color(0xf6dd8b), rivetMask.mul(0.82));
  brassCol = brassCol.mul(float(1.0).sub(outerGroove.mul(0.72)));
  brassCol = brassCol.mul(float(0.62).add(uLightning.mul(0.68)));

  // ── Turned Oiled Dark Mahogany Flanks (beyond 1.092) ──
  const woodGrainA = mx_noise_float(vec2(angOuter.mul(14.0), rOuter.mul(22.0))).mul(0.5).add(0.5);
  const woodGrainB = mx_noise_float(vec2(angOuter.mul(36.0).add(3.1), rOuter.mul(5.5))).mul(0.5).add(0.5);
  const woodRing = sin(rOuter.mul(42.0).add(woodGrainA.mul(3.4))).mul(0.5).add(0.5);
  const woodPattern = woodGrainA.mul(0.45).add(woodGrainB.mul(0.32)).add(woodRing.mul(0.23));

  const outerDir = pOuter.div(max(rOuter, float(0.001)));
  const woodSpec = pow(
    max(float(0.0), outerDir.x.mul(glintDir.x).add(outerDir.y.mul(glintDir.y))),
    float(5.0)
  );
  const woodDepthDrop = float(1.0).sub(smoothstep(float(1.10), float(2.05), rOuter).mul(0.62));
  let woodCol = mix(color(0x160b06), color(0x4b2916), woodPattern);
  woodCol = woodCol.add(color(0x8e5630).mul(woodSpec.mul(0.24).mul(smoothstep(float(1.08), float(1.40), rOuter))));
  woodCol = woodCol.mul(woodDepthDrop).mul(float(0.46).add(uLightning.mul(0.56)));

  const boreBlend = smoothstep(float(0.964), float(0.976), rInner);
  const brassBlend = smoothstep(float(0.996), float(1.003), rBrass);
  const woodBlend = smoothstep(float(1.090), float(1.099), rOuter);

  let frameCol = mix(glassRGB, boreCol, boreBlend);
  frameCol = mix(frameCol, brassCol, brassBlend);
  frameCol = mix(frameCol, woodCol, woodBlend);

  const housingBlend = smoothstep(float(0.02), float(0.32), uOpen);
  const finalCol = mix(glassRGB, frameCol, housingBlend);

  return vec4(finalCol, float(1.0));
}

/**
 * Diegetic wide-aperture SVG reticle & 360° wrapping compass strip + magnification arc.
 * Completely hidden (`display: none`) when spyglass is OFF; zero per-frame DOM allocations.
 */
function mountSpyglassHUD() {
  const style = document.createElement('style');
  style.id = 'spyglass-hud-style';
  style.textContent = `
    #spyglass-hud {
      position: fixed; inset: 0; z-index: 38; pointer-events: none;
      display: none; align-items: center; justify-content: center;
      overflow: hidden; user-select: none;
    }
    #spyglass-hud-svg {
      width: 100%; height: 100%; max-width: 100vw; max-height: 100vh;
      filter: drop-shadow(0 0 2px rgba(0, 0, 0, 0.85));
      will-change: transform, opacity;
    }
    #spyglass-hint {
      position: fixed; top: 20px; left: 24px;
      z-index: 39; pointer-events: none; display: none;
      font-family: var(--font-serif, 'Cinzel', serif);
      font-size: 10.5px; letter-spacing: 0.15em; text-transform: uppercase;
      color: rgba(236, 206, 134, 0.82);
      text-shadow: 0 2px 8px rgba(0, 0, 0, 0.94);
      white-space: nowrap;
    }
  `;
  document.head.appendChild(style);

  const root = document.createElement('div');
  root.id = 'spyglass-hud';
  root.setAttribute('aria-hidden', 'true');

  // Outer brass degree ring scaled to wider aperture (r=382 inside viewBox 800x800)
  let ringTicks = '';
  for (let deg = 0; deg < 360; deg += 5) {
    const rad = (deg * Math.PI) / 180;
    const major = deg % 30 === 0;
    const med = deg % 15 === 0;
    const rOut = 382;
    const rIn = major ? 366 : med ? 372 : 376;
    const x1 = (400 + Math.sin(rad) * rIn).toFixed(1);
    const y1 = (400 - Math.cos(rad) * rIn).toFixed(1);
    const x2 = (400 + Math.sin(rad) * rOut).toFixed(1);
    const y2 = (400 - Math.cos(rad) * rOut).toFixed(1);
    ringTicks += `<line x1="${x1}" y1="${y1}" x2="${x2}" y2="${y2}" stroke="#dfc06b" stroke-width="${major ? 1.4 : 0.85}" opacity="${major ? 0.82 : 0.42}"/>`;
  }

  let stadiaH = '';
  let stadiaV = '';
  for (const offset of [56, 102, 148, 194, 240]) {
    const hLen = offset === 148 ? 9 : 5;
    stadiaH += `<line x1="${400 - offset}" y1="${400 - hLen}" x2="${400 - offset}" y2="${400 + hLen}" stroke="#e2be68" stroke-width="1.0" opacity="0.62"/>`;
    stadiaH += `<line x1="${400 + offset}" y1="${400 - hLen}" x2="${400 + offset}" y2="${400 + hLen}" stroke="#e2be68" stroke-width="1.0" opacity="0.62"/>`;
    stadiaV += `<line x1="${400 - hLen}" y1="${400 - offset}" x2="${400 + hLen}" y2="${400 - offset}" stroke="#e2be68" stroke-width="1.0" opacity="0.62"/>`;
    stadiaV += `<line x1="${400 - hLen}" y1="${400 + offset}" x2="${400 + hLen}" y2="${400 + offset}" stroke="#e2be68" stroke-width="1.0" opacity="0.62"/>`;
  }

  // Full seamless 360° wrapping compass strip (repeated -45°..405° at 4.0 px/deg around center x=400)
  let compassTicks = '';
  const pxPerDeg = 4.0;
  for (let d = -45; d <= 405; d += 5) {
    const x = (400 + d * pxPerDeg).toFixed(1);
    const wrapped = ((d % 360) + 360) % 360;
    const isCard = wrapped % 45 === 0;
    const isMajor = wrapped % 15 === 0;
    compassTicks += `<line x1="${x}" y1="${isMajor ? 162 : 167}" x2="${x}" y2="173" stroke="#ebd07d" stroke-width="${isCard ? 1.5 : isMajor ? 1.15 : 0.8}" opacity="${isMajor ? 0.92 : 0.50}"/>`;
    if (isCard) {
      const label = CARDINALS[(wrapped / 45) % 8];
      compassTicks += `<text x="${x}" y="158" text-anchor="middle" fill="#f7e09b" font-family="Cinzel, serif" font-size="10.5" font-weight="700" letter-spacing="1">${label}</text>`;
    }
  }

  root.innerHTML = `
    <svg id="spyglass-hud-svg" viewBox="0 0 800 800" preserveAspectRatio="xMidYMid meet">
      <defs>
        <linearGradient id="sg-gold" x1="0" y1="0" x2="1" y2="1">
          <stop offset="0%" stop-color="#f7df96"/>
          <stop offset="50%" stop-color="#caa040"/>
          <stop offset="100%" stop-color="#7c5b1e"/>
        </linearGradient>
        <clipPath id="sg-compass-clip">
          <rect x="240" y="144" width="320" height="36" rx="4"/>
        </clipPath>
      </defs>

      <!-- Outer rotating brass degree ring -->
      <g id="sg-degree-ring" opacity="0.82">
        <circle cx="400" cy="400" r="382" fill="none" stroke="url(#sg-gold)" stroke-width="1.05" opacity="0.52"/>
        <circle cx="400" cy="400" r="364" fill="none" stroke="#a68034" stroke-width="0.65" opacity="0.28" stroke-dasharray="6 9"/>
        ${ringTicks}
      </g>

      <!-- Wide optical hairline crosshairs with open aiming center -->
      <g id="sg-crosshair" opacity="0.86">
        <line x1="120" y1="400" x2="366" y2="400" stroke="#e5c570" stroke-width="0.9" opacity="0.62"/>
        <line x1="434" y1="400" x2="680" y2="400" stroke="#e5c570" stroke-width="0.9" opacity="0.62"/>
        <line x1="400" y1="198" x2="400" y2="366" stroke="#e5c570" stroke-width="0.9" opacity="0.62"/>
        <line x1="400" y1="434" x2="400" y2="660" stroke="#e5c570" stroke-width="0.9" opacity="0.62"/>
        <circle cx="400" cy="400" r="24" fill="none" stroke="#ebd07a" stroke-width="0.85" opacity="0.48"/>
        <circle cx="400" cy="400" r="2.0" fill="#f7df96" opacity="0.74"/>
        ${stadiaH}
        ${stadiaV}
      </g>

      <!-- Top yaw-coupled 360° wrapping bearing strip (cleared cleanly below combat enemy bar) -->
      <g id="sg-bearing-group">
        <polygon points="400,177 395,185 405,185" fill="#f5d982" opacity="0.95"/>
        <g clip-path="url(#sg-compass-clip)">
          <g id="sg-compass-strip">${compassTicks}</g>
        </g>
        <text id="sg-bearing-text" x="400" y="142" text-anchor="middle" fill="#f7df94" font-family="Cinzel, serif" font-size="13.5" font-weight="700" letter-spacing="2.2">000° N</text>
      </g>

      <!-- Lower-right engraved magnification arc & numeric readout (2.0×–10.0×) -->
      <g id="sg-mag-group">
        <path d="M 596 680 A 326 326 0 0 0 706 548" fill="none" stroke="#6f5220" stroke-width="4" stroke-linecap="round" opacity="0.62"/>
        <path id="sg-mag-arc" d="M 596 680 A 326 326 0 0 0 706 548" fill="none" stroke="url(#sg-gold)" stroke-width="4" stroke-linecap="round" stroke-dasharray="180" stroke-dashoffset="157"/>
        <text id="sg-mag-text" x="676" y="644" text-anchor="middle" fill="#f8e29b" font-family="Cinzel, serif" font-size="22" font-weight="700" letter-spacing="1.2">3.0×</text>
        <text x="676" y="661" text-anchor="middle" fill="#d0ab58" font-family="Cinzel, serif" font-size="9.5" letter-spacing="2.4" opacity="0.82">OPTICS</text>
      </g>
    </svg>
    <div id="spyglass-hint">[V] Close · Drag 360° Look · Scroll Zoom</div>
  `;

  document.body.appendChild(root);

  return {
    root,
    svg: root.querySelector('#spyglass-hud-svg'),
    hint: root.querySelector('#spyglass-hint'),
    degreeRing: root.querySelector('#sg-degree-ring'),
    compassStrip: root.querySelector('#sg-compass-strip'),
    bearingText: root.querySelector('#sg-bearing-text'),
    magArc: root.querySelector('#sg-mag-arc'),
    magText: root.querySelector('#sg-mag-text'),
  };
}

/**
 * Player-ship-only elevated crow's-nest 360° horizon scouting spyglass.
 *  - Decouples from chase/orbit camera when ON: elevated above masts/sails looking outward across the horizon
 *  - Full unclamped 360° horizontal yaw + clamped vertical pitch via pointer drag (works in active combat)
 *  - Smooth mouse-wheel optical magnification 2.0× – 10.0× + extended far-plane & attenuated fog
 *  - Exact chase-camera distance, anchor, yaw/pitch, FOV, far-plane & fog restored cleanly when OFF
 */
export function createSpyglass(camera, controls, postProcessing, gameState) {
  const baseFov = camera.fov || 45;
  const baseFar = camera.far || 2400;
  const baseRotateSpeed = controls.rotateSpeed ?? 1.0;

  let active = false;
  let openProgress = 0;
  let targetMag = DEFAULT_MAG;
  let currentMag = DEFAULT_MAG;
  let lastFov = baseFov;
  let lastFar = baseFar;

  // Crow's-nest 360° free-look angles (radians): 0 = North (-Z), +PI/2 = East (+X), PI = South (+Z)
  let scoutYaw = 0;
  let scoutPitch = -0.045;
  let prevScoutYaw = 0;
  let prevScoutPitch = -0.045;

  // Saved chase-camera snapshot relative to player ship so sailing while scouting restores cleanly
  let savedCamRel = new THREE.Vector3(22, 10.5, 34);
  let savedTargetRel = new THREE.Vector3(0, 6.8, -8);
  let savedFov = baseFov;
  let savedFar = baseFar;
  let savedFogDensity = null;
  let sceneRef = null;

  // Drag free-look state
  let dragging = false;
  let dragPointerId = null;
  let dragLastX = 0;
  let dragLastY = 0;

  // Damped 3D parallax & gentle hand/wave breathing
  let parallaxX = 0;
  let parallaxY = 0;
  let parallaxVelX = 0;
  let parallaxVelY = 0;
  let swayOffsetX = 0;
  let swayOffsetY = 0;
  let swayRoll = 0;
  let lensAttached = false;
  let shipRef = null;

  const uniforms = {
    uOpen: uniform(0),
    uZoomNorm: uniform((DEFAULT_MAG - MIN_MAG) / (MAX_MAG - MIN_MAG)),
    uAspect: uniform(window.innerWidth / Math.max(1, window.innerHeight)),
    uParallax: uniform(new THREE.Vector2(0, 0)),
    uGlintAngle: uniform(0.8),
    uLightning: uniform(0),
    uTime: uniform(0),
  };

  let spyglassNode = null;
  const hud = mountSpyglassHUD();

  // Pooled math temporaries (zero per-frame allocations)
  const _shipPos = new THREE.Vector3();
  const _chasePos = new THREE.Vector3();
  const _chaseTarget = new THREE.Vector3();
  const _scoutPos = new THREE.Vector3();
  const _chaseMat = new THREE.Matrix4();
  const _chaseQuat = new THREE.Quaternion();
  const _scoutEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  const _scoutQuat = new THREE.Quaternion();
  const _worldUp = new THREE.Vector3(0, 1, 0);
  const _savedQuat = new THREE.Quaternion();
  const _swayEuler = new THREE.Euler(0, 0, 0, 'YXZ');
  const _swayQuat = new THREE.Quaternion();

  const hudCache = {
    shown: false,
    opacity: '',
    svgTransform: '',
    ringTransform: '',
    stripTransform: '',
    bearing: '',
    magText: '',
    magDash: '',
  };

  function captureChaseSnapshot() {
    if (shipRef) {
      _shipPos.copy(shipRef.position);
    } else {
      _shipPos.set(0, 0, 0);
    }
    savedCamRel.copy(camera.position).sub(_shipPos);
    savedTargetRel.copy(controls.target).sub(_shipPos);
    savedFov = camera.fov || baseFov;
    savedFar = camera.far || baseFar;
    if (sceneRef?.fog && typeof sceneRef.fog.density === 'number') {
      savedFogDensity = sceneRef.fog.density;
    }

    // Align initial scouting direction outward along the ship's forward bow heading
    const fwd = shipRef?.getMotionState?.()?.forward;
    if (fwd && (Math.abs(fwd.x) > 0.001 || Math.abs(fwd.z) > 0.001)) {
      scoutYaw = Math.atan2(fwd.x, -fwd.z);
    } else {
      camera.getWorldDirection(_scoutPos);
      scoutYaw = Math.atan2(_scoutPos.x, -_scoutPos.z);
    }
    scoutPitch = -0.045;
    prevScoutYaw = scoutYaw;
    prevScoutPitch = scoutPitch;
  }

  function restoreChaseState() {
    if (shipRef) {
      _shipPos.copy(shipRef.position);
    } else {
      _shipPos.set(0, 0, 0);
    }
    camera.position.copy(_shipPos).add(savedCamRel);
    controls.target.copy(_shipPos).add(savedTargetRel);
    _chaseMat.lookAt(camera.position, controls.target, _worldUp);
    camera.quaternion.setFromRotationMatrix(_chaseMat);

    camera.fov = savedFov;
    camera.far = savedFar;
    camera.updateProjectionMatrix();
    lastFov = savedFov;
    lastFar = savedFar;

    if (sceneRef?.fog && savedFogDensity !== null) {
      sceneRef.fog.density = savedFogDensity;
      savedFogDensity = null;
    }

    controls.enabled = true;
    controls.enableZoom = true;
    controls.rotateSpeed = baseRotateSpeed;
  }

  function setActive(next) {
    const flag = !!next;
    if (flag === active) return;
    active = flag;

    if (active) {
      if (openProgress <= 0.001) {
        captureChaseSnapshot();
      }
      controls.enabled = false;
      controls.enableZoom = false;
      if (!spyglassNode) {
        spyglassNode = buildSpyglassOutputNode(postProcessing, uniforms);
      }
      if (!lensAttached) {
        postProcessing.setSpyglassNode(spyglassNode);
        lensAttached = true;
      }
    } else {
      dragging = false;
      dragPointerId = null;
    }
  }

  function toggleSpyglass() {
    if (gameState?.state?.shipyardOpen) {
      if (active) setActive(false);
      return true;
    }
    setActive(!active);
    return true;
  }

  onAction('toggleSpyglass', toggleSpyglass);

  // Full 360° unclamped horizontal yaw + clamped pitch drag look (decoupled from OrbitControls)
  function onPointerDown(e) {
    if (!active || gameState?.state?.shipyardOpen) return;
    if (e.button !== 0 && e.button !== 2) return;
    if (e.target?.closest?.('button, input, #perf-hud-wrap, #ocean-lab-wrap, #helm-wheel-hit, #shipyard-modal')) return;
    dragging = true;
    dragPointerId = e.pointerId;
    dragLastX = e.clientX;
    dragLastY = e.clientY;
    e.stopPropagation();
  }
  function onPointerMove(e) {
    if (!active || !dragging || e.pointerId !== dragPointerId) return;
    const dx = e.clientX - dragLastX;
    const dy = e.clientY - dragLastY;
    dragLastX = e.clientX;
    dragLastY = e.clientY;
    const magScale = clampVal(1.0 / Math.sqrt(Math.max(1.0, currentMag) * 0.65), 0.24, 1.0);
    scoutYaw += dx * DRAG_SENS * magScale; // Unclamped full 360° wrap
    scoutPitch = clampVal(scoutPitch - dy * DRAG_SENS * magScale, MIN_PITCH, MAX_PITCH);
    e.stopPropagation();
  }
  function onPointerUp(e) {
    if (e.pointerId === dragPointerId || !active) {
      dragging = false;
      dragPointerId = null;
    }
  }
  function onWheel(e) {
    if (!active || gameState?.state?.shipyardOpen) return;
    e.preventDefault();
    e.stopPropagation();
    const mag = Math.abs(e.deltaY);
    if (mag < 0.01) return;
    const normDelta = Math.sign(-e.deltaY) * Math.min(2.2, Math.max(0.45, mag / 100));
    targetMag = clampVal(targetMag + normDelta * WHEEL_STEP, MIN_MAG, MAX_MAG);
  }
  function onResize() {
    uniforms.uAspect.value = window.innerWidth / Math.max(1, window.innerHeight);
  }

  window.addEventListener('pointerdown', onPointerDown, true);
  window.addEventListener('pointermove', onPointerMove, true);
  window.addEventListener('pointerup', onPointerUp, true);
  window.addEventListener('pointercancel', onPointerUp, true);
  window.addEventListener('blur', () => { dragging = false; dragPointerId = null; });
  window.addEventListener('wheel', onWheel, { passive: false, capture: true });
  window.addEventListener('resize', onResize);

  function setHUDVisible(visible) {
    if (hudCache.shown === visible) return;
    hudCache.shown = visible;
    hud.root.style.display = visible ? 'flex' : 'none';
    hud.hint.style.display = visible ? 'block' : 'none';
  }

  return {
    isActive: () => active,
    isControllingCamera: () => active || openProgress > 0.0001,
    getMagnification: () => currentMag,
    getTargetMagnification: () => targetMag,
    getYawDeg: () => {
      let d = ((scoutYaw * 180) / Math.PI) % 360;
      return d < 0 ? d + 360 : d;
    },
    getPitchDeg: () => (scoutPitch * 180) / Math.PI,
    getOpenProgress: () => openProgress,
    toggle: toggleSpyglass,
    setActive,
    update(dt, elapsedTime, ship = null, lightningStrength = 0, shakeIntensity = 0, scene = null) {
      if (ship) shipRef = ship;
      if (scene) sceneRef = scene;

      if (active && gameState?.state?.shipyardOpen) {
        setActive(false);
      }

      const stepDt = Math.min(Math.max(dt, 0), 0.05);
      if (active) {
        openProgress = Math.min(1, openProgress + stepDt * OPEN_SPEED);
      } else if (openProgress > 0) {
        openProgress = Math.max(0, openProgress - stepDt * CLOSE_SPEED);
      }

      const easeOpen = easeInOutCubic(openProgress);

      // Completely detach TSL node & restore chase camera, FOV, far plane & fog when closed
      if (openProgress <= 0.0001 && !active) {
        if (lensAttached) {
          postProcessing.setSpyglassNode(null);
          lensAttached = false;
          restoreChaseState();
        }
        swayOffsetX = 0;
        swayOffsetY = 0;
        swayRoll = 0;
        setHUDVisible(false);
        return;
      }

      // Smooth damped optical magnification (2.0× -> 10.0×)
      currentMag += (targetMag - currentMag) * (1 - Math.exp(-stepDt * 9.5));
      const zoomNorm = (currentMag - MIN_MAG) / (MAX_MAG - MIN_MAG);

      const opticalFov = computeOpticalFov(savedFov, currentMag);
      const nextFov = savedFov + (opticalFov - savedFov) * easeOpen;
      const nextFar = savedFar + (SCOUT_FAR - savedFar) * easeOpen;
      if (Math.abs(nextFov - lastFov) > 0.01 || Math.abs(nextFar - lastFar) > 1.0) {
        camera.fov = nextFov;
        camera.far = nextFar;
        camera.updateProjectionMatrix();
        lastFov = nextFov;
        lastFar = nextFar;
      }

      // Attenuate fog density smoothly while scouting far islands/ships
      if (sceneRef?.fog && savedFogDensity !== null) {
        sceneRef.fog.density = savedFogDensity * (1 - (1 - SCOUT_FOG_MULT) * easeOpen);
      }

      // Compute elevated crow's-nest scouting vantage clear above topmast & all sails in ALL 360° directions
      if (shipRef) _shipPos.copy(shipRef.position);
      else _shipPos.set(0, 0, 0);
      const hullH = shipRef?.dimensions?.height || 26;
      const hullL = shipRef?.dimensions?.length || 35;
      const lookHorizX = Math.sin(scoutYaw);
      const lookHorizZ = -Math.cos(scoutYaw);
      // Elevating cleanly above topgallants + slight outward lead guarantees own ship never blocks lens at any yaw
      _scoutPos.set(
        _shipPos.x + lookHorizX * (hullL * 0.16),
        _shipPos.y + hullH * 0.94 + 11.5,
        _shipPos.z + lookHorizZ * (hullL * 0.16)
      );

      _chasePos.copy(_shipPos).add(savedCamRel);
      _chaseTarget.copy(_shipPos).add(savedTargetRel);
      _chaseMat.lookAt(_chasePos, _chaseTarget, _worldUp);
      _chaseQuat.setFromRotationMatrix(_chaseMat);

      _scoutEuler.set(scoutPitch, -scoutYaw, 0, 'YXZ');
      _scoutQuat.setFromEuler(_scoutEuler);

      camera.position.lerpVectors(_chasePos, _scoutPos, easeOpen);
      camera.quaternion.slerpQuaternions(_chaseQuat, _scoutQuat, easeOpen);

      // Compute yaw/pitch deltas for spring-damped barrel parallax
      const dYaw = scoutYaw - prevScoutYaw;
      const dPitch = scoutPitch - prevScoutPitch;
      prevScoutYaw = scoutYaw;
      prevScoutPitch = scoutPitch;

      const shipHullGroup = shipRef?.hullGroup || null;
      const shipPitch = shipHullGroup ? shipHullGroup.rotation.x : 0;
      const shipRoll = shipHullGroup ? shipHullGroup.rotation.z : 0;
      const swayScale = (0.30 + zoomNorm * 0.65) * easeOpen;
      const breathX = Math.sin(elapsedTime * 1.15) * 0.0055 + Math.sin(elapsedTime * 2.35) * 0.002;
      const breathY = Math.cos(elapsedTime * 0.92) * 0.0042 + Math.sin(elapsedTime * 1.95) * 0.0018;
      swayOffsetX = (breathX + shipRoll * 0.016) * swayScale;
      swayOffsetY = (breathY + shipPitch * 0.018) * swayScale;
      swayRoll = (shipRoll * 0.11 + Math.sin(elapsedTime * 0.78) * 0.0045) * swayScale;

      const targetPX = clampVal(-dYaw * 2.8 + swayOffsetX * 3.2 + shipRoll * 0.35, -0.9, 0.9);
      const targetPY = clampVal(dPitch * 2.8 + swayOffsetY * 3.2 - shipPitch * 0.30 + shakeIntensity * 0.14 * Math.sin(elapsedTime * 47.0), -0.9, 0.9);
      parallaxVelX += ((targetPX - parallaxX) * 52.0 - parallaxVelX * 11.5) * stepDt;
      parallaxVelY += ((targetPY - parallaxY) * 52.0 - parallaxVelY * 11.5) * stepDt;
      parallaxX = clampVal(parallaxX + parallaxVelX * stepDt, -1.0, 1.0);
      parallaxY = clampVal(parallaxY + parallaxVelY * stepDt, -1.0, 1.0);

      uniforms.uOpen.value = easeOpen;
      uniforms.uZoomNorm.value = zoomNorm;
      uniforms.uParallax.value.set(parallaxX, parallaxY);
      uniforms.uGlintAngle.value = 0.75 + scoutYaw * 0.65 + scoutPitch * 0.45 + shipRoll * 0.45;
      uniforms.uLightning.value = Math.min(1.0, lightningStrength);
      uniforms.uTime.value = elapsedTime;

      // Sync wide-aperture diegetic SVG reticle & 360° wrapping compass
      setHUDVisible(true);
      const opStr = clampVal(easeOpen * 1.15 - 0.10, 0, 1).toFixed(3);
      if (hudCache.opacity !== opStr) {
        hudCache.opacity = opStr;
        hud.svg.style.opacity = opStr;
        hud.hint.style.opacity = (clampVal(easeOpen * 1.2 - 0.2, 0, 1) * 0.88).toFixed(3);
      }

      const pxPx = (-parallaxX * 9).toFixed(1);
      const pyPx = (parallaxY * 9).toFixed(1);
      const rotDeg = ((-swayRoll * 180) / Math.PI).toFixed(2);
      const scaleHud = (1.12 - easeOpen * 0.12).toFixed(3);
      const svgT = `translate3d(${pxPx}px, ${pyPx}px, 0) scale(${scaleHud}) rotate(${rotDeg}deg)`;
      if (hudCache.svgTransform !== svgT) {
        hudCache.svgTransform = svgT;
        hud.svg.style.transform = svgT;
      }

      let deg = ((scoutYaw * 180) / Math.PI) % 360;
      if (deg < 0) deg += 360;
      const card = CARDINALS[Math.round(deg / 45) % 8];
      const bStr = `${String(Math.round(deg) % 360).padStart(3, '0')}° ${card}`;
      if (hudCache.bearing !== bStr) {
        hudCache.bearing = bStr;
        hud.bearingText.textContent = bStr;
      }
      // Seamless 360° wrap across 0°/360° boundary
      const stripShift = (-deg * 4.0).toFixed(1);
      const stripT = `translate(${stripShift}, 0)`;
      if (hudCache.stripTransform !== stripT) {
        hudCache.stripTransform = stripT;
        hud.compassStrip.setAttribute('transform', stripT);
      }
      const ringT = `rotate(${((-deg * 0.5)).toFixed(1)} 400 400)`;
      if (hudCache.ringTransform !== ringT) {
        hudCache.ringTransform = ringT;
        hud.degreeRing.setAttribute('transform', ringT);
      }

      const magStr = `${currentMag.toFixed(1)}×`;
      if (hudCache.magText !== magStr) {
        hudCache.magText = magStr;
        hud.magText.textContent = magStr;
      }
      const dashStr = (180 * (1 - zoomNorm)).toFixed(1);
      if (hudCache.magDash !== dashStr) {
        hudCache.magDash = dashStr;
        hud.magArc.setAttribute('stroke-dashoffset', dashStr);
      }
    },
    applyRenderSway() {
      if (openProgress <= 0.0001) return false;
      _savedQuat.copy(camera.quaternion);
      const fovScale = camera.fov / Math.max(1, savedFov);
      _swayEuler.set(
        swayOffsetY * 0.90 * fovScale,
        -swayOffsetX * 0.90 * fovScale,
        swayRoll * 0.25,
        'YXZ'
      );
      _swayQuat.setFromEuler(_swayEuler);
      camera.quaternion.multiply(_swayQuat);
      return true;
    },
    removeRenderSway() {
      camera.quaternion.copy(_savedQuat);
    },
    dispose() {
      window.removeEventListener('pointerdown', onPointerDown, true);
      window.removeEventListener('pointermove', onPointerMove, true);
      window.removeEventListener('pointerup', onPointerUp, true);
      window.removeEventListener('pointercancel', onPointerUp, true);
      window.removeEventListener('wheel', onWheel, true);
      window.removeEventListener('resize', onResize);
      if (lensAttached) {
        postProcessing.setSpyglassNode(null);
        lensAttached = false;
        restoreChaseState();
      }
      hud.root.remove();
    },
  };
}
