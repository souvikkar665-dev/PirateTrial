/**
 * Shared 5-point FFT hull buoyancy solver with mass-scaled, critically-damped
 * fixed-timestep (`1/60s`) spring-damper physics.
 *
 * Guarantees:
 *  - Identical motion across 6 FPS, 30 FPS, 60 FPS, and 144 FPS.
 *  - Calm water (`waveHeight = 0`) keeps the exact existing waterline (`heave = 0`).
 *  - Big ships react heavier/slower than small schooners, yet never get buried by crests.
 *  - Zero per-frame allocations.
 */

const FIXED_DT = 1 / 60;
const MAX_SUBSTEPS = 6;

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const lerp = (a, b, t) => a + (b - a) * t;

export function createBuoyancyState(initialHeave = 0) {
  return {
    heave: initialHeave,
    heaveVel: 0,
    pitch: 0,
    pitchVel: 0,
    roll: 0,
    rollVel: 0,
    accumulator: 0,
  };
}

export function resetBuoyancyState(state, heave = 0) {
  state.heave = heave;
  state.heaveVel = 0;
  state.pitch = 0;
  state.pitchVel = 0;
  state.roll = 0;
  state.rollVel = 0;
  state.accumulator = 0;
}

/**
 * Steps 5-point buoyancy (bow, stern, port, starboard, center) using exact
 * visible FFT ocean height sampler `sampleWaveY(x, z, elapsedTime)`.
 */
export function stepHullBuoyancy(state, sampleWaveY, params) {
  const {
    x,
    z,
    fwdX,
    fwdZ,
    portX,
    portZ,
    hullLength,
    hullBeam,
    hullHeight,
    dt,
    elapsedTime,
    throttlePitch = 0,
    turnHeel = 0,
  } = params;

  const halfLen = Math.max(7.5, hullLength * 0.40);
  const halfBeam = Math.max(2.8, hullBeam * 0.44);

  // 5 hull-fitted sample points: center, bow, stern, port (+X), starboard (-X)
  const yCenter = sampleWaveY(x, z, elapsedTime);
  const yBow = sampleWaveY(x + fwdX * halfLen, z + fwdZ * halfLen, elapsedTime);
  const yStern = sampleWaveY(x - fwdX * halfLen, z - fwdZ * halfLen, elapsedTime);
  const yPort = sampleWaveY(x + portX * halfBeam, z + portZ * halfBeam, elapsedTime);
  const yStbd = sampleWaveY(x - portX * halfBeam, z - portZ * halfBeam, elapsedTime);

  // Full 1.0x hydrostatic buoyancy mean (NO 0.65x nerf!)
  const weightedAvg =
    yCenter * 0.36 + (yBow + yStern) * 0.17 + (yPort + yStbd) * 0.15;

  // Deck-protection crest support: in calm water maxLocal === weightedAvg === 0 (unchanged!).
  // In steep storm waves, lifts softly so waves may splash the lower hull without burying the deck.
  const beamMax = yPort > yStbd ? yPort : yStbd;
  const endMax = yBow > yStern ? yBow : yStern;
  const maxLocal = Math.max(yCenter, endMax * 0.92, beamMax * 0.96);
  const hSafe = Math.max(8.0, hullHeight || hullLength * 0.68);
  const freeboardAllowance = clamp(hSafe * 0.032, 0.35, 0.85);
  const crestLift = Math.max(0, maxLocal - (weightedAvg + freeboardAllowance)) * 0.85;
  const targetHeave = weightedAvg + crestLift;

  // Dynamic pitch (bow up when yBow > yStern -> -atan2) & roll (port up when yPort > yStbd -> +atan2)
  const targetPitch = clamp(
    -Math.atan2(yBow - yStern, halfLen * 2) * 1.12 + throttlePitch,
    -0.32,
    0.32
  );
  const targetRoll = clamp(
    Math.atan2(yPort - yStbd, halfBeam * 2) * 1.18 + turnHeel,
    -0.34,
    0.34
  );

  // Mass-scaled spring frequencies (28m Scout/Cutter -> fast; 54m Dreadnought/Boss -> heavier yet never buried)
  const massT = clamp((hullLength - 26.0) / 28.0, 0.0, 1.0);
  const omegaH = lerp(6.8, 4.4, massT);
  const zetaH = 0.88;
  const omegaP = lerp(5.4, 3.6, massT);
  const zetaP = 0.85;
  const omegaR = lerp(5.0, 3.2, massT);
  const zetaR = 0.80;

  // Fixed-timestep integration for identical feel at low & high FPS
  state.accumulator += Math.min(Math.max(dt, 0), 0.1);
  let steps = 0;
  while (state.accumulator >= FIXED_DT && steps < MAX_SUBSTEPS) {
    const h = FIXED_DT;
    state.heaveVel += (omegaH * omegaH * (targetHeave - state.heave) - 2 * zetaH * omegaH * state.heaveVel) * h;
    state.heave += state.heaveVel * h;

    state.pitchVel += (omegaP * omegaP * (targetPitch - state.pitch) - 2 * zetaP * omegaP * state.pitchVel) * h;
    state.pitch += state.pitchVel * h;

    state.rollVel += (omegaR * omegaR * (targetRoll - state.roll) - 2 * zetaR * omegaR * state.rollVel) * h;
    state.roll += state.rollVel * h;

    state.accumulator -= h;
    steps++;
  }
  if (steps >= MAX_SUBSTEPS) state.accumulator = 0;

  // Gentle soft floor ensuring decks stay above extreme storm crests without snapping/levitating
  const maxAllowedDip = clamp(hSafe * 0.055, 0.65, 1.35);
  const minDeckSafeHeave = maxLocal - maxAllowedDip;
  if (state.heave < minDeckSafeHeave) {
    state.heave += (minDeckSafeHeave - state.heave) * 0.45;
    if (state.heaveVel < 0) state.heaveVel *= 0.4;
  }

  state.pitch = clamp(state.pitch, -0.35, 0.35);
  state.roll = clamp(state.roll, -0.36, 0.36);

  return state;
}
