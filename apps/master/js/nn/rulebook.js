/**
 * The mastering rulebook.
 *
 * This is the analytical engine that decides what to do with a mix. It plays
 * two roles:
 *
 *   1. It is the fallback path, used directly when no neural backend is
 *      available.
 *   2. It is the *teacher*. tools/train-profiler.mjs distils it into a small
 *      MLP, which is what actually runs on the NPU. The network therefore
 *      reproduces these decisions as one fused, smooth mapping instead of a
 *      pile of piecewise branches.
 *
 * Being explicit about this matters: the shipped model is not trained on
 * commercial masters, it is trained to imitate the rules below.
 */

import { BAND_CENTERS, EQ_BANDS, PARAM_DIM } from '../dsp/features.js';

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const lerp = (a, b, t) => a + (b - a) * t;

/**
 * Smooth 0..1 ramp between two edges, with zero slope at both ends.
 * `edge1` may be below `edge0` for a descending ramp.
 *
 * Every decision below is built from these rather than from thresholds and
 * `if` branches, deliberately: a mix sitting 3.99 dB off target should not be
 * treated differently from one sitting 4.01 dB off. Smooth rules also mean
 * the distilled model can reproduce them closely instead of being forced to
 * average across a step.
 */
function smoothstep(edge0, edge1, x) {
  if (edge0 === edge1) return x < edge0 ? 0 : 1;
  const t = clamp((x - edge0) / (edge1 - edge0), 0, 1);
  return t * t * (3 - 2 * t);
}

/** Delivery targets. Loudness in LUFS, ceiling in dBTP. */
export const TARGETS = {
  streaming:   { label: 'Streaming (Spotify/Tidal)', lufs: -14, ceiling: -1.0 },
  apple:       { label: 'Apple Music',               lufs: -16, ceiling: -1.0 },
  youtube:     { label: 'YouTube',                   lufs: -14, ceiling: -1.0 },
  broadcast:   { label: 'Broadcast (EBU R128)',      lufs: -23, ceiling: -1.0 },
  club:        { label: 'Club / DJ',                 lufs: -9,  ceiling: -0.3 },
  cd:          { label: 'CD master',                 lufs: -10, ceiling: -0.3 },
  reference:   { label: 'Reference (no limiting)',   lufs: -18, ceiling: -3.0 },
};

/** Bounds used to normalise the parameter vector into [-1, 1] for the net. */
export const PARAM_RANGES = [
  ...EQ_BANDS.map(() => ({ min: -6, max: 6 })),          // 8 EQ gains, dB
  { min: -22, max: -2 }, { min: -22, max: -2 }, { min: -22, max: -2 }, // mb thresholds
  { min: 1, max: 4 }, { min: 1, max: 4 }, { min: 1, max: 4 },          // mb ratios
  { min: -16, max: -2 },                                  // glue threshold
  { min: 1, max: 3 },                                     // glue ratio
  { min: 0.6, max: 1.4 },                                 // stereo width
  { min: 0, max: 0.9 },                                   // saturation drive
];

/** Sample a 16-band deviation curve at an arbitrary frequency (log-interp). */
function deviationAt(deviation, freq) {
  if (freq <= BAND_CENTERS[0]) return deviation[0];
  if (freq >= BAND_CENTERS[15]) return deviation[15];
  for (let b = 0; b < 15; b++) {
    const f0 = BAND_CENTERS[b];
    const f1 = BAND_CENTERS[b + 1];
    if (freq >= f0 && freq <= f1) {
      const t = Math.log2(freq / f0) / Math.log2(f1 / f0);
      return lerp(deviation[b], deviation[b + 1], t);
    }
  }
  return 0;
}

/**
 * Decide mastering parameters for an analysed program.
 *
 * @param {object} raw analysis output (see features.analyseProgram().raw)
 * @param {object} target one of TARGETS
 * @returns {object} structured parameters
 */
export function masteringRulebook(raw, target = TARGETS.streaming) {
  const crest = raw.crest;
  const dynamics = raw.dynamics;          // loudness range, LU
  const transients = raw.transients;      // onsets/sec
  const correlation = raw.correlation;
  const sideRatio = raw.sideRatio;        // dB, side vs mid
  const loudness = raw.loudness;          // LUFS
  const deviation = raw.deviation;

  // --- Corrective EQ -------------------------------------------------------
  // Partially correct toward the target curve. Full correction sounds
  // sterile and fights the engineer's intent, so we take roughly half, and
  // back off further on material that is already close.
  const eq = EQ_BANDS.map((band) => {
    const dev = deviationAt(deviation, band.freq);
    // Strength rises with the size of the error: small errors are probably
    // deliberate, large ones are probably a problem worth fixing. The ramp is
    // continuous, so there is no level at which treatment suddenly changes.
    const magnitude = Math.abs(dev);
    const strength = 0.25 + 0.37 * ((magnitude * magnitude) / (magnitude * magnitude + 6.25));
    let gain = -dev * strength;
    // The sub band is treated more conservatively: big boosts down there eat
    // headroom and translate badly on small speakers.
    if (band.freq < 50) gain = clamp(gain, -5, 1.5);
    if (band.freq > 12000) gain = clamp(gain, -4, 3.5);
    return clamp(gain, -6, 6);
  });
  // Smooth adjacent bands so the curve stays gentle rather than jagged.
  const smoothed = eq.map((g, i) => {
    const prev = i > 0 ? eq[i - 1] : g;
    const next = i < eq.length - 1 ? eq[i + 1] : g;
    return clamp(g * 0.6 + prev * 0.2 + next * 0.2, -6, 6);
  });

  // --- How much gain do we need to reach the target? ----------------------
  // This drives how hard the dynamics stages have to work.
  const gainNeeded = clamp(target.lufs - loudness, -12, 18);
  const pushing = clamp(gainNeeded / 12, 0, 1.5);

  // --- Multiband compression ---------------------------------------------
  // High crest and wide loudness range mean there is dynamic material to
  // control; dense, already-squashed material gets left alone.
  const crestExcess = clamp(crest - 10, -4, 12);
  const dynamicLoad = clamp(dynamics / 14, 0, 1.4);
  const workload = clamp(0.35 * (crestExcess / 12) + 0.4 * dynamicLoad + 0.5 * pushing, 0, 1.3);

  // Low band: firmest, bass is where uncontrolled dynamics cost the most
  // loudness. High band: lightest, to preserve air and transient detail.
  const bandBias = [1.15, 1.0, 0.75];
  const mb = bandBias.map((bias, i) => {
    const threshold = clamp(-4 - 13 * workload * bias, -22, -2);
    let ratio = 1.3 + 1.7 * workload * bias;
    // Dense transient material (fast drums) wants a lower ratio in the top
    // band or it starts to sound flat.
    if (i === 2) ratio -= 0.4 * smoothstep(3.5, 7, transients);
    return { threshold, ratio: clamp(ratio, 1, 4) };
  });

  // --- Glue compression ---------------------------------------------------
  const glue = {
    threshold: clamp(-3 - 8 * clamp(0.5 * dynamicLoad + 0.6 * pushing, 0, 1.2), -16, -2),
    ratio: clamp(1.2 + 1.1 * clamp(0.6 * dynamicLoad + 0.4 * pushing, 0, 1.3), 1, 3),
  };

  // --- Stereo width -------------------------------------------------------
  // Near-mono material can take widening. Material that is already very wide,
  // or that has out-of-phase content, gets pulled in to protect mono playback.
  // All three influences blend rather than switching over.
  const headroomToWiden = smoothstep(0.72, 0.99, correlation) * smoothstep(-8, -24, sideRatio);
  const phaseRisk = 1 - smoothstep(0, 0.45, correlation);
  const sideRivalsMid = smoothstep(-8, 0, sideRatio);
  const width = clamp(
    (1 + 0.26 * headroomToWiden) * (1 - 0.22 * phaseRisk) * (1 - 0.12 * sideRivalsMid),
    0.6, 1.4,
  );

  // --- Saturation ---------------------------------------------------------
  // A little soft clipping rounds transient peaks so the limiter has less to
  // do. Scales with how much we are pushing and how peaky the source is.
  const drive = clamp(0.1 + 0.45 * pushing + 0.03 * crestExcess, 0, 0.9);

  return { eq: smoothed, mb, glue, width, drive, gainNeeded, workload };
}

/** Flatten structured params into the raw vector layout the net emits. */
export function paramsToVector(params) {
  const v = new Float64Array(PARAM_DIM);
  for (let i = 0; i < 8; i++) v[i] = params.eq[i];
  v[8] = params.mb[0].threshold;
  v[9] = params.mb[1].threshold;
  v[10] = params.mb[2].threshold;
  v[11] = params.mb[0].ratio;
  v[12] = params.mb[1].ratio;
  v[13] = params.mb[2].ratio;
  v[14] = params.glue.threshold;
  v[15] = params.glue.ratio;
  v[16] = params.width;
  v[17] = params.drive;
  return v;
}

/** Inverse of paramsToVector. */
export function vectorToParams(v) {
  return {
    eq: Array.from({ length: 8 }, (_, i) => v[i]),
    mb: [
      { threshold: v[8], ratio: v[11] },
      { threshold: v[9], ratio: v[12] },
      { threshold: v[10], ratio: v[13] },
    ],
    glue: { threshold: v[14], ratio: v[15] },
    width: v[16],
    drive: v[17],
  };
}

/** Scale a parameter vector into [-1, 1] (the network's output space). */
export function normaliseParams(v) {
  const out = new Float64Array(PARAM_DIM);
  for (let i = 0; i < PARAM_DIM; i++) {
    const { min, max } = PARAM_RANGES[i];
    out[i] = clamp(((v[i] - min) / (max - min)) * 2 - 1, -1, 1);
  }
  return out;
}

/** Map the network's [-1, 1] output back to real parameter units. */
export function denormaliseParams(v) {
  const out = new Float64Array(PARAM_DIM);
  for (let i = 0; i < PARAM_DIM; i++) {
    const { min, max } = PARAM_RANGES[i];
    out[i] = min + ((clamp(v[i], -1, 1) + 1) / 2) * (max - min);
  }
  return out;
}
