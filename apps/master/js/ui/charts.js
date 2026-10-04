/**
 * Canvas drawing for the analysis displays.
 *
 * All charts are drawn at device pixel ratio and share one palette so the
 * before/after colours mean the same thing everywhere.
 */

export const PALETTE = {
  grid: 'rgba(255,255,255,0.07)',
  gridStrong: 'rgba(255,255,255,0.14)',
  axis: 'rgba(255,255,255,0.45)',
  before: '#6b7a99',
  after: '#4fd1c5',
  target: 'rgba(255,255,255,0.35)',
  accent: '#f0a65a',
  warn: '#e8705f',
};

/** Prepare a canvas for crisp drawing; returns the 2D context and CSS size. */
export function setupCanvas(canvas) {
  const dpr = Math.min(3, window.devicePixelRatio || 1);
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(1, Math.round(rect.width || canvas.clientWidth || 600));
  const height = Math.max(1, Math.round(rect.height || canvas.clientHeight || 200));
  canvas.width = Math.round(width * dpr);
  canvas.height = Math.round(height * dpr);
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, width, height);
  return { ctx, width, height };
}

const FREQ_TICKS = [20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000];
const formatHz = (hz) => (hz >= 1000 ? `${hz / 1000}k` : `${hz}`);

function frequencyToX(hz, lo, hi, left, usableWidth) {
  return left + ((Math.log2(hz) - Math.log2(lo)) / (Math.log2(hi) - Math.log2(lo))) * usableWidth;
}

/**
 * Spectrum comparison: premaster, master, and the target curve.
 * @param {HTMLCanvasElement} canvas
 * @param {object} data {frequencies, before, after, target} dB arrays
 */
export function drawSpectrum(canvas, data) {
  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { left: 38, right: 10, top: 10, bottom: 22 };
  const w = width - pad.left - pad.right;
  const h = height - pad.top - pad.bottom;
  const { frequencies, before, after, target } = data;
  if (!frequencies?.length) return;

  // Normalise every curve to its own mean so shapes are comparable even
  // though the master is much louder than the premaster.
  const centre = (arr) => {
    if (!arr) return null;
    let sum = 0;
    let count = 0;
    for (const v of arr) if (Number.isFinite(v)) { sum += v; count++; }
    const mean = count ? sum / count : 0;
    return Array.from(arr, (v) => (Number.isFinite(v) ? v - mean : NaN));
  };
  const curves = [
    { values: centre(before), colour: PALETTE.before, label: 'premaster', dash: [] },
    { values: centre(target), colour: PALETTE.target, label: 'target', dash: [4, 4] },
    { values: centre(after), colour: PALETTE.after, label: 'master', dash: [] },
  ].filter((c) => c.values);

  const range = 36; // dB shown above/below the mean
  const lo = frequencies[0];
  const hi = frequencies[frequencies.length - 1];
  const yOf = (db) => pad.top + h * (0.5 - Math.max(-range, Math.min(range, db)) / (range * 2));

  ctx.font = '10px ui-monospace, monospace';
  ctx.lineWidth = 1;
  for (const hz of FREQ_TICKS) {
    if (hz < lo || hz > hi) continue;
    const x = frequencyToX(hz, lo, hi, pad.left, w);
    ctx.strokeStyle = PALETTE.grid;
    ctx.beginPath();
    ctx.moveTo(x, pad.top);
    ctx.lineTo(x, pad.top + h);
    ctx.stroke();
    ctx.fillStyle = PALETTE.axis;
    ctx.textAlign = 'center';
    ctx.fillText(formatHz(hz), x, height - 7);
  }
  for (let db = -range; db <= range; db += 12) {
    const y = yOf(db);
    ctx.strokeStyle = db === 0 ? PALETTE.gridStrong : PALETTE.grid;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + w, y);
    ctx.stroke();
    ctx.fillStyle = PALETTE.axis;
    ctx.textAlign = 'right';
    ctx.fillText(`${db > 0 ? '+' : ''}${db}`, pad.left - 6, y + 3);
  }

  for (const curve of curves) {
    ctx.strokeStyle = curve.colour;
    ctx.lineWidth = curve.label === 'master' ? 2 : 1.4;
    ctx.setLineDash(curve.dash);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < frequencies.length; i++) {
      const v = curve.values[i];
      if (!Number.isFinite(v)) continue;
      const x = frequencyToX(frequencies[i], lo, hi, pad.left, w);
      const y = yOf(v);
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    }
    ctx.stroke();
    ctx.setLineDash([]);
  }
}

/** The composite EQ response the profiler asked for. */
export function drawEqCurve(canvas, data) {
  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { left: 32, right: 10, top: 10, bottom: 22 };
  const w = width - pad.left - pad.right;
  const h = height - pad.top - pad.bottom;
  const { frequencies, response, bands, gains } = data;
  if (!frequencies?.length) return;
  const lo = frequencies[0];
  const hi = frequencies[frequencies.length - 1];
  const range = 8;
  const yOf = (db) => pad.top + h * (0.5 - Math.max(-range, Math.min(range, db)) / (range * 2));

  ctx.font = '10px ui-monospace, monospace';
  for (const hz of FREQ_TICKS) {
    if (hz < lo || hz > hi) continue;
    const x = frequencyToX(hz, lo, hi, pad.left, w);
    ctx.strokeStyle = PALETTE.grid;
    ctx.beginPath();
    ctx.moveTo(x, pad.top);
    ctx.lineTo(x, pad.top + h);
    ctx.stroke();
    ctx.fillStyle = PALETTE.axis;
    ctx.textAlign = 'center';
    ctx.fillText(formatHz(hz), x, height - 7);
  }
  for (let db = -range; db <= range; db += 4) {
    const y = yOf(db);
    ctx.strokeStyle = db === 0 ? PALETTE.gridStrong : PALETTE.grid;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + w, y);
    ctx.stroke();
    ctx.fillStyle = PALETTE.axis;
    ctx.textAlign = 'right';
    ctx.fillText(`${db > 0 ? '+' : ''}${db}`, pad.left - 5, y + 3);
  }

  // Filled curve so the direction of each move reads at a glance.
  ctx.beginPath();
  ctx.moveTo(frequencyToX(frequencies[0], lo, hi, pad.left, w), yOf(0));
  for (let i = 0; i < frequencies.length; i++) {
    ctx.lineTo(frequencyToX(frequencies[i], lo, hi, pad.left, w), yOf(response[i]));
  }
  ctx.lineTo(frequencyToX(frequencies[frequencies.length - 1], lo, hi, pad.left, w), yOf(0));
  ctx.closePath();
  ctx.fillStyle = 'rgba(79,209,197,0.14)';
  ctx.fill();

  ctx.strokeStyle = PALETTE.after;
  ctx.lineWidth = 2;
  ctx.beginPath();
  for (let i = 0; i < frequencies.length; i++) {
    const x = frequencyToX(frequencies[i], lo, hi, pad.left, w);
    const y = yOf(response[i]);
    if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
  }
  ctx.stroke();

  // Band markers.
  if (bands && gains) {
    for (let i = 0; i < bands.length; i++) {
      if (bands[i].freq < lo || bands[i].freq > hi) continue;
      const x = frequencyToX(bands[i].freq, lo, hi, pad.left, w);
      const y = yOf(gains[i]);
      ctx.fillStyle = Math.abs(gains[i]) < 0.2 ? PALETTE.axis : PALETTE.accent;
      ctx.beginPath();
      ctx.arc(x, y, 2.5, 0, Math.PI * 2);
      ctx.fill();
    }
  }
}

/** Short-term loudness over time, before and after, against the target. */
export function drawLoudness(canvas, data) {
  const { ctx, width, height } = setupCanvas(canvas);
  const pad = { left: 38, right: 10, top: 10, bottom: 22 };
  const w = width - pad.left - pad.right;
  const h = height - pad.top - pad.bottom;
  const { before, after, targetLufs, duration } = data;
  const series = [before, after].filter((s) => s && s.length);
  if (series.length === 0) return;

  let min = targetLufs - 14;
  let max = targetLufs + 8;
  for (const s of series) {
    for (const v of s) {
      if (!Number.isFinite(v)) continue;
      if (v < min) min = v;
      if (v > max) max = v;
    }
  }
  min = Math.max(-60, Math.floor(min / 3) * 3);
  max = Math.min(0, Math.ceil(max / 3) * 3);
  const yOf = (db) => pad.top + h * (1 - (db - min) / (max - min));

  ctx.font = '10px ui-monospace, monospace';
  for (let db = Math.ceil(min / 6) * 6; db <= max; db += 6) {
    const y = yOf(db);
    ctx.strokeStyle = PALETTE.grid;
    ctx.beginPath();
    ctx.moveTo(pad.left, y);
    ctx.lineTo(pad.left + w, y);
    ctx.stroke();
    ctx.fillStyle = PALETTE.axis;
    ctx.textAlign = 'right';
    ctx.fillText(String(db), pad.left - 5, y + 3);
  }
  // Time grid, roughly every 30 seconds or a sensible division.
  if (duration > 0) {
    const stepSec = duration > 240 ? 60 : duration > 90 ? 30 : duration > 30 ? 10 : 5;
    for (let t = 0; t <= duration; t += stepSec) {
      const x = pad.left + (t / duration) * w;
      ctx.strokeStyle = PALETTE.grid;
      ctx.beginPath();
      ctx.moveTo(x, pad.top);
      ctx.lineTo(x, pad.top + h);
      ctx.stroke();
      ctx.fillStyle = PALETTE.axis;
      ctx.textAlign = 'center';
      const mm = Math.floor(t / 60);
      const ss = String(Math.round(t % 60)).padStart(2, '0');
      ctx.fillText(`${mm}:${ss}`, x, height - 7);
    }
  }

  // Target line.
  if (Number.isFinite(targetLufs)) {
    ctx.strokeStyle = PALETTE.target;
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(pad.left, yOf(targetLufs));
    ctx.lineTo(pad.left + w, yOf(targetLufs));
    ctx.stroke();
    ctx.setLineDash([]);
  }

  const plot = (values, colour, lineWidth) => {
    if (!values?.length) return;
    ctx.strokeStyle = colour;
    ctx.lineWidth = lineWidth;
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < values.length; i++) {
      const v = values[i];
      if (!Number.isFinite(v) || v < -70) { started = false; continue; }
      const x = pad.left + (i / Math.max(1, values.length - 1)) * w;
      const y = yOf(v);
      if (!started) { ctx.moveTo(x, y); started = true; } else ctx.lineTo(x, y);
    }
    ctx.stroke();
  };
  plot(before, PALETTE.before, 1.4);
  plot(after, PALETTE.after, 2);
}

/** Peak envelope of a channel, for the stem thumbnails. */
export function drawWaveform(canvas, channel, colour = '#4fd1c5') {
  const { ctx, width, height } = setupCanvas(canvas);
  if (!channel || channel.length === 0) return;
  const mid = height / 2;
  const step = Math.max(1, Math.floor(channel.length / width));
  ctx.fillStyle = colour;
  for (let x = 0; x < width; x++) {
    const start = Math.floor((x / width) * channel.length);
    const end = Math.min(channel.length, start + step);
    let peak = 0;
    for (let i = start; i < end; i++) {
      const a = Math.abs(channel[i]);
      if (a > peak) peak = a;
    }
    const halfHeight = Math.max(0.5, peak * mid);
    ctx.fillRect(x, mid - halfHeight, 1, halfHeight * 2);
  }
}

/** Gain-reduction history strip for the limiter. */
export function drawReduction(canvas, values, maxDb = 12) {
  const { ctx, width, height } = setupCanvas(canvas);
  if (!values?.length) return;
  ctx.fillStyle = 'rgba(232,112,95,0.25)';
  ctx.strokeStyle = PALETTE.warn;
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.moveTo(0, 0);
  for (let i = 0; i < values.length; i++) {
    const x = (i / Math.max(1, values.length - 1)) * width;
    const y = Math.min(height, (Math.abs(values[i]) / maxDb) * height);
    ctx.lineTo(x, y);
  }
  ctx.lineTo(width, 0);
  ctx.closePath();
  ctx.fill();
}
