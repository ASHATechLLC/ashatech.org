/**
 * Look-ahead true-peak limiter (AudioWorklet).
 *
 * Self-contained by design: worklet global scope has no DOM and we do not
 * want it depending on the module graph, so the small amount of DSP it needs
 * is duplicated here rather than imported.
 *
 * Signal flow per sample:
 *   1. estimate the inter-sample (true) peak with a 4x polyphase interpolator
 *   2. derive the gain needed to keep that peak under the ceiling
 *   3. take the sliding minimum of that gain across the look-ahead window,
 *      so the gain is already down by the time the peak arrives
 *   4. smooth with a fast attack / program-dependent release
 *   5. apply to the delayed audio, stereo-linked so the image does not shift
 */

const OVERSAMPLE = 4;
const TAPS = 12;

/** Kaiser-windowed sinc polyphase interpolator, unity gain per phase. */
function designPolyphase() {
  const total = OVERSAMPLE * TAPS;
  const kernel = new Float32Array(total);
  const center = (total - 1) / 2;
  const beta = 7.0;
  const i0 = (x) => {
    let sum = 1, term = 1;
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

class TruePeakLimiter extends AudioWorkletProcessor {
  static get parameterDescriptors() {
    return [
      { name: 'ceiling', defaultValue: -1.0, minValue: -24, maxValue: 0, automationRate: 'k-rate' },
      { name: 'release', defaultValue: 90, minValue: 10, maxValue: 1000, automationRate: 'k-rate' },
      { name: 'gain', defaultValue: 0, minValue: -24, maxValue: 36, automationRate: 'k-rate' },
    ];
  }

  constructor(options) {
    super();
    const opts = options?.processorOptions || {};
    this.lookaheadSamples = Math.max(8, Math.round((opts.lookaheadMs ?? 5) * sampleRate / 1000));
    this.channelCount = opts.channelCount ?? 2;

    // Audio delay line, one ring buffer per channel.
    this.delay = [];
    for (let c = 0; c < this.channelCount; c++) {
      this.delay.push(new Float32Array(this.lookaheadSamples));
    }
    // History for the interpolator (needs TAPS samples of context).
    this.history = [];
    for (let c = 0; c < this.channelCount; c++) this.history.push(new Float32Array(TAPS));
    this.writeIndex = 0;

    // Sliding-minimum state: a monotonic deque over the look-ahead window.
    //
    // The window is one sample longer than the audio delay, so that it spans
    // the sample currently being output *and* every sample still to come
    // inside the look-ahead. Without that extra sample the envelope would be
    // allowed to sit above the requirement for the very sample it is applied
    // to, which is exactly where a true-peak overshoot comes from.
    this.gainWindow = this.lookaheadSamples + 1;
    this.reqGain = new Float32Array(this.gainWindow);
    this.dequeIdx = new Int32Array(this.gainWindow + 1);
    this.dequeHead = 0;
    this.dequeTail = 0;
    this.sampleCounter = 0;

    this.currentGain = 1;
    this.smoothGain = 1;
    this.maxReduction = 0;
    this.peakOut = 0;
    this.reportCounter = 0;
    this.primed = false;
  }

  /** Peak magnitude at and between sample `value` and its predecessors. */
  estimateTruePeak(channel, value) {
    const hist = this.history[channel];
    // Shift history and append.
    for (let i = 0; i < TAPS - 1; i++) hist[i] = hist[i + 1];
    hist[TAPS - 1] = value;
    let peak = Math.abs(value);
    for (let p = 0; p < OVERSAMPLE; p++) {
      let acc = 0;
      for (let k = 0; k < TAPS; k++) acc += hist[TAPS - 1 - k] * KERNEL[k * OVERSAMPLE + p];
      const m = acc < 0 ? -acc : acc;
      if (m > peak) peak = m;
    }
    return peak;
  }

  process(inputs, outputs, parameters) {
    const input = inputs[0];
    const output = outputs[0];
    if (!output || output.length === 0) return true;
    if (!input || input.length === 0) {
      for (let c = 0; c < output.length; c++) output[c].fill(0);
      return true;
    }

    const ceilingDb = parameters.ceiling[0];
    const releaseMs = parameters.release[0];
    const makeupDb = parameters.gain[0];
    const ceiling = Math.pow(10, ceilingDb / 20);
    const makeup = Math.pow(10, makeupDb / 20);
    // One-pole release coefficient.
    const releaseCoeff = Math.exp(-1 / ((releaseMs / 1000) * sampleRate));
    // Attack must complete inside the look-ahead window or peaks slip past.
    const attackCoeff = Math.exp(-1 / (this.lookaheadSamples * 0.4));

    const channels = Math.min(input.length, output.length, this.channelCount);
    const frames = output[0].length;
    const window = this.gainWindow;
    const delayLength = this.lookaheadSamples;
    // The interpolator reconstructs inter-sample peaks to within about
    // 0.06 dB, so aim a hair below the requested ceiling rather than exactly
    // at it. Cheaper than being 0.06 dB over on a delivery spec.
    const guard = ceiling * 0.994;

    for (let i = 0; i < frames; i++) {
      // --- Detect: required gain for this incoming sample, stereo-linked ---
      let required = 1;
      for (let c = 0; c < channels; c++) {
        const x = (input[c] ? input[c][i] : 0) * makeup;
        const peak = this.estimateTruePeak(c, x);
        if (peak > guard) {
          const g = guard / peak;
          if (g < required) required = g;
        }
      }

      // --- Sliding minimum over the look-ahead window ---------------------
      const slot = this.sampleCounter % window;
      this.reqGain[slot] = required;
      // Drop deque entries that this sample dominates.
      while (this.dequeTail > this.dequeHead
        && this.reqGain[this.dequeIdx[this.dequeTail - 1] % window] >= required) {
        this.dequeTail--;
      }
      this.dequeIdx[this.dequeTail++] = this.sampleCounter;
      if (this.dequeTail > this.dequeIdx.length - 1) {
        // Compact the deque rather than letting it run off the end.
        const live = this.dequeTail - this.dequeHead;
        for (let k = 0; k < live; k++) this.dequeIdx[k] = this.dequeIdx[this.dequeHead + k];
        this.dequeHead = 0;
        this.dequeTail = live;
      }
      // Expire entries that have left the window.
      while (this.dequeIdx[this.dequeHead] <= this.sampleCounter - window) this.dequeHead++;
      const target = this.reqGain[this.dequeIdx[this.dequeHead] % window];

      // --- Smooth ---------------------------------------------------------
      // A one-pole filter approaches its target asymptotically, so on its own
      // it would always sit slightly above the required gain and let a
      // fraction of a dB through. Taking the minimum of the smoothed value
      // and the window minimum keeps the release musical while making the
      // envelope provably never exceed what the detector asked for.
      if (target < this.smoothGain) {
        this.smoothGain = target + (this.smoothGain - target) * attackCoeff;
      } else {
        this.smoothGain = target + (this.smoothGain - target) * releaseCoeff;
      }
      this.currentGain = Math.min(this.smoothGain, target);

      // --- Apply to the delayed audio -------------------------------------
      const readIndex = this.writeIndex;
      for (let c = 0; c < channels; c++) {
        const ring = this.delay[c];
        const delayed = this.primed ? ring[readIndex] : 0;
        ring[readIndex] = (input[c] ? input[c][i] : 0) * makeup;
        let y = delayed * this.currentGain;
        // Safety net only: with the envelope bounded above by the detector
        // this should never fire, but a hard bound costs nothing.
        if (y > ceiling) y = ceiling;
        else if (y < -ceiling) y = -ceiling;
        output[c][i] = y;
        const a = y < 0 ? -y : y;
        if (a > this.peakOut) this.peakOut = a;
      }
      for (let c = channels; c < output.length; c++) output[c][i] = 0;

      const reduction = 1 - this.currentGain;
      if (reduction > this.maxReduction) this.maxReduction = reduction;

      this.writeIndex++;
      if (this.writeIndex >= delayLength) {
        this.writeIndex = 0;
        this.primed = true;
      }
      this.sampleCounter++;
    }

    // Report metering roughly 20 times a second.
    this.reportCounter += frames;
    if (this.reportCounter >= sampleRate / 20) {
      this.port.postMessage({
        maxReductionDb: 20 * Math.log10(Math.max(1e-6, 1 - this.maxReduction)),
        peakDb: 20 * Math.log10(Math.max(1e-6, this.peakOut)),
      });
      this.reportCounter = 0;
      this.maxReduction = 0;
      this.peakOut = 0;
    }
    return true;
  }
}

registerProcessor('true-peak-limiter', TruePeakLimiter);
