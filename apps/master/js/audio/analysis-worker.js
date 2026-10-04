/**
 * Analysis worker.
 *
 * The FFT pass over a full track is seconds of arithmetic, so it runs off the
 * main thread to keep the interface responsive. Only a summary comes back:
 * the per-frame spectra are tens of megabytes and are not needed outside.
 */

import { analyseProgram, analyseSections } from '../dsp/features.js';

self.onmessage = async (event) => {
  const { id, channels, sampleRate, targetLufs, sectionSec } = event.data;
  try {
    const started = performance.now();
    const analysis = analyseProgram(channels, sampleRate, { targetLufs });
    const sections = analyseSections(analysis, channels, sampleRate, sectionSec ?? 0.5);
    const elapsed = performance.now() - started;

    // Strip the heavy intermediates before posting.
    const payload = {
      id,
      ok: true,
      elapsedMs: elapsed,
      raw: {
        bands: analysis.raw.bands,
        deviation: analysis.raw.deviation,
        centroid: analysis.raw.centroid,
        flatness: analysis.raw.flatness,
        crest: analysis.raw.crest,
        correlation: analysis.raw.correlation,
        sideRatio: analysis.raw.sideRatio,
        loudness: analysis.raw.loudness,
        dynamics: analysis.raw.dynamics,
        transients: analysis.raw.transients,
        targetLufs: analysis.raw.targetLufs,
      },
      curve: analysis.curve,
      features: analysis.features,
      loudness: {
        integrated: analysis.loudness.integrated,
        momentaryMax: analysis.loudness.momentaryMax,
        shortTermMax: analysis.loudness.shortTermMax,
        lra: analysis.loudness.lra,
        shortTerm: Float32Array.from(analysis.loudness.shortTerm),
        momentary: Float32Array.from(analysis.loudness.momentary),
      },
      spectrum: {
        power: analysis.spectrum.power,
        fftSize: analysis.spectrum.fftSize,
        sampleRate: analysis.spectrum.sampleRate,
      },
      sections: sections.map((s) => ({
        startTime: s.startTime,
        endTime: s.endTime,
        features: s.features,
        raw: {
          deviation: s.raw.deviation,
          crest: s.raw.crest,
          loudness: s.raw.loudness,
          transients: s.raw.transients,
          correlation: s.raw.correlation,
          sideRatio: s.raw.sideRatio,
          dynamics: s.raw.dynamics,
          centroid: s.raw.centroid,
          flatness: s.raw.flatness,
          targetLufs: s.raw.targetLufs,
        },
      })),
    };
    self.postMessage(payload);
  } catch (error) {
    self.postMessage({ id, ok: false, error: String(error?.stack || error) });
  }
};
