/**
 * Offline look-ahead true-peak limiter.
 *
 * This replaces the earlier AudioWorklet implementation. Everything in this
 * app renders offline, so there was never a need for a real-time node, and
 * running the limiter over plain arrays buys three things: it works
 * identically on every engine (AudioWorklet support in embedded WebViews is
 * the shakiest part of Web Audio), it is unit-testable outside a browser,
 * and the gain envelope can be built in a way that is provably bounded.
 *
 * The envelope is constructed so that it can never exceed what the detector
 * asked for, while still being smooth:
 *
 *   1. `required[i]`  gain that keeps the true peak at sample i under the
 *                     ceiling, stereo-linked across channels.
 *   2. `held[i]`      required, with an upward (release) rate limit. Only
 *                     ever lower than `required`, so the bound survives.
 *   3. `minimum[i]`   running minimum of `held` over [i, i+L-1].
 *   4. `envelope[i]`  moving average of `minimum` over [i, i+L-1], applied
 *                     to sample i+L-1.
 *
 * Step 4 is why this is both smooth and safe. Term `minimum[i+k]` covers
 * [i+k, i+k+L-1], which contains i+L-1 for every k in [0, L-1]. So every
 * term is at most `required[i+L-1]`, and therefore so is their average. The
 * delay of exactly L-1 is what makes that true; any larger delay and the
 * k = 0 term stops covering the sample being processed.
 *
 * A plain one-pole attack cannot make this claim: it approaches its target
 * asymptotically and always sits slightly above it, which is exactly how a
 * limiter leaks a fraction of a dB. Taking a hard minimum instead would be
 * safe but would step the gain abruptly, which is audible on sustained
 * material.
 */

const OVERSAMPLE = 4;
const TAPS = 12;

/** Kaiser-windowed sinc polyphase interpolator, unity gain per phase. */
function designPolyphase() {
  const total = OVERSAMPLE * TAPS;
  const kernel = new Float64Array(total);
  const center = (total - 1) / 2;
  const beta = 7.0;
  const i0 = (x) => {
    let sum = 1;
    let term = 1;
    for (let k = 1; k < 25; k++) {
      term *= (x / (2 * k)) * (x / (2 * k));
      sum += term;
      if (term < 1e-12 * sum) break;
    }
    return sum;
  };
  const denom = i0(beta);
  for (let i = 0; i < total; i++) {
    const t = (i - center) / OVERSAMPLE;
    const sinc = t === 0 ? 1 : Math.sin(Math.PI * t) / (Math.PI * t);
    const r = (2 * i) / (total - 1) - 1;
    kernel[i] = sinc * (i0(beta * Math.sqrt(Math.max(0, 1 - r * r))) / denom);
  }
  for (let p = 0; p < OVERSAMPLE; p++) {
    let sum = 0;
    for (let k = p; k < total; k += OVERSAMPLE) sum += kernel[k];
    if (sum !== 0) for (let k = p; k < total; k += OVERSAMPLE) kernel[k] /= sum;
  }
  return kernel;
}

const KERNEL = designPolyphase();

/**
 * Largest magnitude at, or between, sample `i` and its neighbours.
 * Mirrors the detector used by the measurement code so the limiter and the
 * meter agree about what a peak is.
 */
function truePeakAt(channel, i, scale) {
  let peak = Math.abs(channel[i]);
  const n = channel.length;
  for (let p = 0; p < OVERSAMPLE; p++) {
    let acc = 0;
    for (let k = 0; k < TAPS; k++) {
      const idx = i - k + (TAPS >> 1);
      if (idx >= 0 && idx < n) acc += channel[idx] * KERNEL[k * OVERSAMPLE + p];
    }
    const m = acc < 0 ? -acc : acc;
    if (m > peak) peak = m;
  }
  return peak * scale;
}

/**
 * Running minimum over the forward window [i, i+window-1]. O(n).
 *
 * Implemented as the textbook trailing-window minimum over the reversed
 * array, which is the same thing read backwards, because getting the deque
 * ordering right is easier to see — and to check — in that direction.
 */
export function runningMinimum(values, window, out) {
  const n = values.length;
  const result = out || new Float32Array(n);
  // The deque never holds more than `window` entries, so size it to the
  // window and wrap. Sizing it to the signal would cost another 4 bytes a
  // sample, which on a four-minute track is tens of megabytes for nothing.
  const capacity = window + 1;
  const deque = new Int32Array(capacity);
  let head = 0;
  let tail = 0;
  for (let k = 0; k < n; k++) {
    const v = values[n - 1 - k];
    while (tail > head && values[n - 1 - deque[(tail - 1 + capacity) % capacity]] >= v) tail--;
    deque[tail % capacity] = k;
    tail++;
    if (deque[head % capacity] <= k - window) head++;
    result[n - 1 - k] = values[n - 1 - deque[head % capacity]];
  }
  return result;
}

/**
 * Moving average over the forward window [i, i+window-1].
 *
 * Maintained as a running sum rather than a prefix-sum array, and written
 * back over the input: the result at i needs values[i .. i+window-1], and by
 * the time it is written index i is not needed again. That keeps a long
 * render from allocating two more arrays the length of the track.
 */
export function movingAverage(values, window) {
  const n = values.length;
  if (n === 0) return values;
  let sum = 0;
  const count = Math.min(n, window);
  for (let i = 0; i < count; i++) sum += values[i];
  let width = count;
  for (let i = 0; i < n; i++) {
    const average = sum / width;
    // Drop values[i] and pull in values[i+window] before overwriting.
    sum -= values[i];
    width--;
    const incoming = i + window;
    if (incoming < n) {
      sum += values[incoming];
      width++;
    }
    values[i] = average;
    if (width <= 0) { width = 1; sum = 0; }
  }
  return values;
}

/**
 * Limit a set of channels in place-safe fashion (input is not modified).
 *
 * @param {Array<Float32Array|Float64Array>} channels
 * @param {number} sampleRate
 * @param {object} options
 * @param {number} [options.ceilingDb=-1]    true-peak ceiling in dBTP
 * @param {number} [options.lookaheadMs=5]
 * @param {number} [options.releaseMs=90]
 * @param {number} [options.makeupDb=0]      gain applied before limiting
 * @returns {{channels:Array<Float32Array>, gainReductionDb:number,
 *            reductionEnvelope:Float32Array, latencySamples:number}}
 */
export function limit(channels, sampleRate, options = {}) {
  const ceilingDb = options.ceilingDb ?? -1;
  const lookaheadMs = options.lookaheadMs ?? 5;
  const releaseMs = options.releaseMs ?? 90;
  const makeupDb = options.makeupDb ?? 0;

  const ceiling = Math.pow(10, ceilingDb / 20);
  // The interpolator reconstructs inter-sample peaks to roughly 0.06 dB, so
  // aim a hair below the requested ceiling rather than exactly at it.
  const guard = ceiling * 0.994;
  const makeup = Math.pow(10, makeupDb / 20);
  const look = Math.max(8, Math.round((lookaheadMs / 1000) * sampleRate));
  const n = channels[0].length;

  // Everything below works in Float32 and avoids copying the audio. A
  // four-minute stereo track is ~11.5M samples per channel; at Float64 the
  // scratch arrays alone would run to hundreds of megabytes, which is enough
  // to have the system kill the app on a phone. Gains live in [0, 1], where
  // Float32 resolves to well under a thousandth of a dB.

  // 1. Required gain per sample, linked across channels, makeup applied
  //    inline so the detector sees the signal the ceiling applies to.
  const required = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    let g = 1;
    for (let c = 0; c < channels.length; c++) {
      const peak = truePeakAt(channels[c], i, makeup);
      if (peak > guard) {
        const need = guard / peak;
        if (need < g) g = need;
      }
    }
    required[i] = g;
  }

  // 2. Rate-limit the recovery so the gain does not snap back between peaks.
  //    Done in place: `required` becomes `held`.
  const releaseCoeff = Math.exp(-1 / ((releaseMs / 1000) * sampleRate));
  let current = 1;
  for (let i = 0; i < n; i++) {
    const want = required[i];
    if (want < current) current = want;                       // instant down
    else current = want + (current - want) * releaseCoeff;    // eased up
    required[i] = current;
  }

  // 3 & 4. Look-ahead minimum, then smoothed in place, applied with a
  //        matching delay.
  const minimum = runningMinimum(required, look);
  // For the first `delay` samples there is no earlier envelope value to use.
  // minimum[0] spans [0, look-1], so it is at or below the required gain for
  // every one of them, which makes it the correct conservative choice. It has
  // to be read before the smoothing pass, which overwrites `minimum` in place.
  const minimumHead = minimum[0];
  const envelope = movingAverage(minimum, look);
  const delay = look - 1;
  const headGain = Math.min(minimumHead, envelope[0]);

  const out = [];
  let worstReduction = 1;
  const frames = Math.max(1, Math.ceil(n / Math.max(1, Math.round(sampleRate / 20))));
  const reductionEnvelope = new Float32Array(frames);
  reductionEnvelope.fill(1);
  const framesPerBucket = Math.max(1, Math.round(sampleRate / 20));

  for (let c = 0; c < channels.length; c++) {
    const src = channels[c];
    const dst = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      // envelope[i - delay] is the value built to be safe for sample i.
      const g = i >= delay ? envelope[i - delay] : headGain;
      let y = src[i] * makeup * g;
      // Safety net only: with the envelope bounded by the detector this
      // should never fire, but a hard bound costs nothing.
      if (y > ceiling) y = ceiling;
      else if (y < -ceiling) y = -ceiling;
      dst[i] = y;
      if (c === 0) {
        if (g < worstReduction) worstReduction = g;
        const bucket = Math.min(frames - 1, Math.floor(i / framesPerBucket));
        if (g < reductionEnvelope[bucket]) reductionEnvelope[bucket] = g;
      }
    }
    out.push(dst);
  }

  return {
    channels: out,
    gainReductionDb: 20 * Math.log10(Math.max(1e-6, worstReduction)),
    reductionEnvelope: Float32Array.from(reductionEnvelope, (g) => 20 * Math.log10(Math.max(1e-6, g))),
    // The envelope is applied with the look-ahead delay already accounted
    // for, so the output stays aligned with the input.
    latencySamples: 0,
  };
}
