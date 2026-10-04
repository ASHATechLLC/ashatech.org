# Asha Master

Stem mastering that runs entirely in the browser. You drop in your stems, it
analyses the mix, decides on a mastering chain with a small neural network,
renders the result and hands you a WAV. Nothing is uploaded — there is no
server, and the app works offline once loaded.

Live at `/apps/master/`.

## What it does

1. **Decodes** your stems (WAV, AIFF, FLAC, MP3, M4A, OGG) to a common
   working sample rate, with per-stem level, pan and mute.
2. **Sums** them to a premaster.
3. **Measures** the premaster: gated integrated loudness, short-term
   loudness, loudness range, true peak, crest factor, spectral balance
   against a target curve, inter-channel correlation, transient density.
4. **Decides** the mastering settings with a neural profiler — once for the
   whole programme and once per half-second section, so the chain follows the
   arrangement.
5. **Renders** through EQ → 3-band compression → glue compression → stereo
   width → saturation → true-peak limiter, iterating until the integrated
   loudness lands on target.
6. **Exports** 16/24-bit PCM or 32-bit float WAV.

## Measurement

Loudness follows **ITU-R BS.1770-4** and **EBU R128**:

- K-weighting coefficients derived from the analogue prototype for any
  sample rate (verified against the published 48 kHz table to 1e-11).
- 400 ms blocks at 75% overlap, two-stage gating: absolute at −70 LKFS, then
  relative at −10 LU below the gated mean.
- Short-term loudness over 3 s windows; loudness range per EBU Tech 3342
  (−20 LU gate, 95th minus 10th percentile).
- True peak by 4× oversampling with a Kaiser-windowed polyphase
  interpolator, accurate to better than 0.1 dB on the standard test cases.

The EBU Tech 3341 compliance cases are in the test suite and pass within the
±0.1 LU tolerance.

## The chain

| Stage | Detail |
| --- | --- |
| Input trim | Normalises the bus to −18 LUFS internally, so thresholds mean the same thing whatever level your stems were exported at |
| Corrective EQ | 8 bands (low shelf, 6 peaking, high shelf) |
| 3-band compressor | Linkwitz-Riley crossovers at 180 Hz and 2.2 kHz, which recombine flat |
| Glue compressor | Slow, low ratio, across the whole bus |
| Stereo width | Mid/side, widening correlated material and protecting mono compatibility |
| Saturation | Soft clip with unity slope below the knee — a peak rounder, not a distortion stage |
| Limiter | Look-ahead true-peak limiter, applied offline over the rendered buffer |

Two details worth knowing if you are reading the code:

- **`BiquadFilterNode` takes lowpass/highpass `Q` in decibels**, unlike
  `peaking`. A Butterworth section needs `Q = -3.01`, not `0.7071`. Passing
  the plain quality factor gives a resonant crossover and puts an audible
  bump into every master. See `BUTTERWORTH_Q_DB` in `js/dsp/response.js`.
- **The limiter's gain envelope is bounded by its detector.** A one-pole
  attack approaches its target asymptotically, so smoothing alone always
  lets a fraction of a dB through. Instead the envelope is a look-ahead
  running minimum followed by a moving average, applied with a delay of
  exactly one sample less than the look-ahead window — an arrangement where
  every term of the average provably covers the sample it is applied to, so
  the gain can never exceed what the detector asked for while still moving
  smoothly. The test suite pushes square waves and near-Nyquist sines
  through at +12 dB and checks the ceiling holds.
- **The limiter is not an AudioWorklet.** It runs over the rendered buffer in
  plain JavaScript. Everything renders offline anyway, so a real-time node
  bought nothing, and AudioWorklet is the least portable corner of Web Audio
  inside embedded WebViews. Moving it out also made it directly unit-testable
  without a browser.

Chain latency (compressor pre-delay plus limiter look-ahead) is measured at
run time by sending a quiet impulse through a neutral copy of the chain, and
compensated, so the A/B comparison lines up sample for sample.

## The model

`model/profiler.json` is a 4,530-parameter MLP: 26 → 48 → 48 → 18, dense
layers with tanh activations. Inputs are the normalised analysis features;
outputs are the 8 EQ gains, 3 compressor thresholds and ratios, glue
threshold and ratio, stereo width and saturation drive.

**It is distilled from a rulebook, not trained on commercial masters.**
`js/nn/rulebook.js` contains an explicit, readable set of mastering rules;
`tools/train-profiler.mjs` samples the input space, labels each example with
what the rulebook decides, and fits the network to that. So the model is a
single smooth function that reproduces rules you can read and argue with,
and you can switch it off entirely ("bypass the model" in Advanced) to run
the rules directly.

The rulebook is written without threshold branches — every decision ramps
smoothly — because a mix sitting 3.99 dB off target should not be treated
differently from one sitting 4.01 dB off, and because smooth rules are
reproducible by a small network. On held-out data the model matches the
rulebook to roughly 0.05 dB of EQ gain on average.

To retrain after changing the rules or the features:

```sh
node tools/train-profiler.mjs            # ~4 min, deterministic
node tools/test/run.mjs                  # checks the model still matches
```

Architecture is deliberately limited to `gemm` + `tanh` so the whole network
maps onto WebNN operators that every backend implements.

## On-device acceleration

The model runs through **WebNN**, which exposes the machine's neural
accelerator to the browser: the NPU on recent Intel, AMD and Snapdragon
laptops, or the Neural Engine on Apple silicon. `js/nn/npu.js` asks for
`npu` first, then `gpu`, then WebNN's own `cpu` device, then falls back to
plain JavaScript. The badge in the header says which one is live, and
Diagnostics explains why anything was passed over.

Three things are worth being straight about:

- **WebNN is still rolling out.** It is behind a flag in some browsers and
  absent in others, and the API has changed shape more than once
  (`dimensions` vs `shape`, `context.compute()` vs `createTensor()` +
  `dispatch()`). Both calling conventions are supported and everything is
  capability-probed. When WebNN is missing you get identical results from
  the JavaScript path.
- **Every accelerated backend is verified before it is trusted.** On
  selection the runner computes a probe batch and compares it against the
  JavaScript reference; a backend that disagrees is rejected and the reason
  is reported. A silently wrong accelerator is worse than no accelerator.
- **A 4,530-parameter network is not where your CPU time goes.** For a
  four-minute track the model runs about 500 rows, which is milliseconds
  either way. The NPU path matters because it is the right place for this
  work and because the architecture scales to a larger model dropped in
  later — not because it makes today's inference meaningfully faster. The
  genuinely expensive parts are the FFT analysis (which runs in a Worker)
  and the offline renders.

## Layout

```
apps/master/
  index.html              interface
  app.css
  model/profiler.json     trained weights
  js/
    main.js               controller
    dsp/
      fft.js              radix-2 FFT, Welch spectra
      loudness.js         BS.1770-4 loudness, true peak
      limiter.js          look-ahead true-peak limiter
      features.js         feature extraction, target curve, band layout
      response.js         analytic filter response (matches Web Audio exactly)
    nn/
      rulebook.js         the mastering rules — the teacher and the fallback
      mlp.js              weight format, reference inference
      npu.js              WebNN backend, device selection, verification
      profiler.js         orchestration, automation smoothing
    audio/
      decode.js           stem loading
      chain.js            the mastering graph
      render.js           offline rendering, loudness convergence
      analyse.js          worker wrapper
      analysis-worker.js
      wav.js              WAV encoding with dither
    ui/
      charts.js           spectrum, EQ curve, loudness timeline
      player.js           loudness-matched A/B playback
```

## Native apps

`mobile/` wraps this app as native iOS, macOS and Android builds, with a Core
ML plugin so the profiler runs on Apple's Neural Engine — WebKit has no WebNN,
so a web page has no route to it on Apple hardware. See
[mobile/README.md](../../mobile/README.md).

## Development

No build step: it is ES modules served as files. Any static server works.

```sh
node tools/serve.mjs          # http://localhost:8123/apps/master/
node tools/test/run.mjs       # unit tests (pure DSP, model, WAV)
node tools/e2e/run.mjs        # pipeline + limiter stress, headless Chromium
node tools/e2e/ui.mjs         # drives the real interface
node tools/e2e/npu.mjs        # WebNN path against a mock accelerator
node tools/train-profiler.mjs # retrain the model
```

The end-to-end tests need `playwright` installed and a Chromium binary; set
`CHROMIUM_PATH` if it is not at the default location.

## Limitations

- Decoding depends on the browser's media stack. WAV and MP3 work
  everywhere; FLAC, M4A and OGG support varies.
- Everything is held in memory. A long session with many long stems will use
  a lot of it — roughly 10 MB per stereo minute per stem at 48 kHz.
- The 3-band split uses parallel band filters, so the bands are not
  perfectly phase-coherent with one another. This is what most multiband
  compressors do, and the crossovers sum flat in magnitude.
- The automation pass follows the arrangement at half-second resolution with
  rate limiting. It is not a dynamic EQ and will not chase individual notes.
- It is a careful starting point, not a mastering engineer. It cannot hear
  that the vocal is too quiet, and it will not fix a mix problem.
