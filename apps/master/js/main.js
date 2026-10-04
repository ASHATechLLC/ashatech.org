/**
 * Asha Master — application controller.
 *
 * Owns the session state (stems, target, options), drives the pipeline
 * (sum -> analyse -> profile -> render) and renders the results.
 */

import { decodeStem, looksLikeAudio, bufferToChannels } from './audio/decode.js';
import { analyse } from './audio/analyse.js';
import { renderPremaster, renderMaster, channelsOf } from './audio/render.js';
import { encodeWav, masterFilename } from './audio/wav.js';
import { profile, getProfiler, resetProfiler } from './nn/profiler.js';
import { TARGETS } from './nn/rulebook.js';
import { EQ_BANDS, CROSSOVERS, referenceCurve, BAND_CENTERS } from './dsp/features.js';
import { compositeResponse, logFrequencies, octaveSmooth } from './dsp/response.js';
import { measureLoudness, measureTruePeak, measureSamplePeak, gainToDb } from './dsp/loudness.js';
import { welchPower } from './dsp/fft.js';
import { drawSpectrum, drawEqCurve, drawLoudness, drawWaveform } from './ui/charts.js';
import { AbPlayer } from './ui/player.js';

const $ = (id) => document.getElementById(id);
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const fmt = (v, digits = 1) => (Number.isFinite(v) ? v.toFixed(digits) : '—');
const fmtTime = (seconds) => {
  if (!Number.isFinite(seconds)) return '0:00';
  const m = Math.floor(seconds / 60);
  const s = Math.floor(seconds % 60);
  return `${m}:${String(s).padStart(2, '0')}`;
};

/**
 * Rough ceiling on how much audio we will hold before warning.
 *
 * Everything lives in memory: the stems, the premaster, the master, and the
 * limiter's scratch. An installed app on a phone gets a far smaller budget
 * than a desktop browser and is killed outright when it overruns, so it is
 * better to say so up front than to die halfway through a render.
 */
const MEMORY_BUDGET_MB = (() => {
  const mobile = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent || '');
  return mobile ? 700 : 2400;
})();

const state = {
  stems: [],
  targetKey: 'streaming',
  target: { ...TARGETS.streaming },
  sampleRate: 48000,
  bitDepth: 24,
  lookaheadMs: 5,
  limiterRelease: 90,
  useAutomation: true,
  preferNpu: true,
  forceRulebook: false,
  busy: false,
  result: null,
  nextId: 1,
};

const player = new AbPlayer();

/* ------------------------------------------------------------------ backend */

async function refreshBackendBadge() {
  const badge = $('backend-badge');
  const label = $('backend-label');
  badge.className = 'badge';
  if (state.forceRulebook) {
    label.textContent = 'rulebook (model off)';
    badge.classList.add('is-cpu');
    badge.title = 'The neural model is bypassed; decisions come straight from the rulebook.';
    return;
  }
  label.textContent = 'detecting compute…';
  try {
    const p = await getProfiler({ forceJs: !state.preferNpu });
    label.textContent = p.describe;
    const device = p.backend?.device;
    if (device === 'npu' || device === 'coreml') badge.classList.add('is-npu');
    else if (device === 'gpu') badge.classList.add('is-gpu');
    else badge.classList.add('is-cpu');
    const notes = p.backend?.notes?.length ? `\n${p.backend.notes.join('\n')}` : '';
    badge.title = `${p.describe}${p.parameters ? ` · ${p.parameters} parameters` : ''}`
      + `${notes}`;
  } catch (err) {
    label.textContent = 'compute: JavaScript';
    badge.classList.add('is-cpu');
    badge.title = String(err);
  }
}

/* -------------------------------------------------------------------- stems */

async function addFiles(files) {
  const audio = Array.from(files).filter(looksLikeAudio);
  const rejected = Array.from(files).length - audio.length;
  if (rejected > 0) {
    showError(`${rejected} file${rejected === 1 ? '' : 's'} skipped — not a recognised audio format.`);
  } else {
    clearError();
  }
  for (const file of audio) {
    try {
      const { buffer, nativeSampleRate } = await decodeStem(file, state.sampleRate);
      const channels = bufferToChannels(buffer);
      const peak = measureSamplePeak(channels).max;
      state.stems.push({
        id: state.nextId++,
        name: file.name.replace(/\.[^.]+$/, ''),
        fileName: file.name,
        buffer,
        channels: buffer.numberOfChannels,
        nativeSampleRate,
        peakDb: peak,
        gainDb: 0,
        pan: 0,
        mute: false,
      });
    } catch (err) {
      showError(`Could not decode ${file.name}: ${err.message}`);
    }
  }
  renderStems();
  invalidateResult();
}

/** Re-decode everything at a new working sample rate. */
async function changeSampleRate(rate) {
  if (rate === state.sampleRate) return;
  state.sampleRate = rate;
  if (state.stems.length === 0) return;
  setBusy(true, 'Re-decoding stems at the new sample rate…');
  // The original files are gone once decoded, so resample the buffers we have.
  for (const stem of state.stems) {
    try {
      stem.buffer = await resampleBuffer(stem.buffer, rate);
    } catch (err) {
      showError(`Could not resample ${stem.name}: ${err.message}`);
    }
  }
  setBusy(false);
  renderStems();
  invalidateResult();
}

async function resampleBuffer(buffer, rate) {
  if (buffer.sampleRate === rate) return buffer;
  const length = Math.ceil((buffer.length * rate) / buffer.sampleRate);
  const ctx = new OfflineAudioContext({
    numberOfChannels: buffer.numberOfChannels, length, sampleRate: rate,
  });
  const source = ctx.createBufferSource();
  source.buffer = buffer;
  source.connect(ctx.destination);
  source.start(0);
  return ctx.startRendering();
}

/**
 * Estimate peak memory for a run, in megabytes.
 *
 * Audio is Float32 per channel: stems as decoded, plus the premaster, plus
 * the rendered master, plus roughly two track-length scratch arrays inside
 * the limiter.
 */
function estimateMemoryMb() {
  const bytesPerSecond = state.sampleRate * 2 * 4;
  let stems = 0;
  let longest = 0;
  for (const stem of state.stems) {
    stems += stem.buffer.duration * bytesPerSecond;
    if (!stem.mute) longest = Math.max(longest, stem.buffer.duration);
  }
  // premaster + master + limiter scratch (two Float32 arrays, one channel wide)
  const working = longest * bytesPerSecond * 2 + longest * state.sampleRate * 4 * 2;
  return (stems + working) / 1048576;
}

function renderStems() {
  const wrap = $('stem-list-wrap');
  const tbody = $('stem-list').querySelector('tbody');
  tbody.textContent = '';
  wrap.hidden = state.stems.length === 0;
  $('clear-stems').hidden = state.stems.length === 0;
  $('run').disabled = state.stems.length === 0 || state.busy;

  for (const stem of state.stems) {
    const tr = document.createElement('tr');

    const nameCell = document.createElement('td');
    const nameWrap = document.createElement('div');
    nameWrap.className = 'stem-name';
    const canvas = document.createElement('canvas');
    canvas.width = 144;
    canvas.height = 52;
    nameWrap.appendChild(canvas);
    const text = document.createElement('div');
    const title = document.createElement('span');
    title.textContent = stem.name;
    title.title = stem.fileName;
    const meta = document.createElement('div');
    meta.className = 'stem-meta';
    meta.textContent = `${stem.channels === 1 ? 'mono' : 'stereo'}`
      + `${stem.nativeSampleRate ? ` · ${(stem.nativeSampleRate / 1000).toFixed(1)}k source` : ''}`;
    text.append(title, meta);
    nameWrap.appendChild(text);
    nameCell.appendChild(nameWrap);
    tr.appendChild(nameCell);
    // Thumbnails are drawn after layout so the canvas has a measured width.
    requestAnimationFrame(() => drawWaveform(canvas, stem.buffer.getChannelData(0), '#3c5a66'));

    const lengthCell = document.createElement('td');
    lengthCell.className = 'num';
    lengthCell.dataset.label = 'Length';
    lengthCell.textContent = fmtTime(stem.buffer.duration);
    tr.appendChild(lengthCell);

    tr.appendChild(sliderCell(stem, 'gainDb', -24, 12, 0.5, (v) => `${v > 0 ? '+' : ''}${v.toFixed(1)} dB`));
    tr.appendChild(sliderCell(stem, 'pan', -1, 1, 0.05, (v) => (
      Math.abs(v) < 0.02 ? 'C' : `${v < 0 ? 'L' : 'R'}${Math.round(Math.abs(v) * 100)}`
    ), 'ctrl-narrow'));

    const peakCell = document.createElement('td');
    peakCell.className = 'num';
    peakCell.dataset.label = 'Peak';
    peakCell.textContent = `${fmt(stem.peakDb)} dB`;
    tr.appendChild(peakCell);

    const actions = document.createElement('td');
    const actionWrap = document.createElement('div');
    actionWrap.className = 'row-actions';
    const mute = document.createElement('button');
    mute.type = 'button';
    mute.className = `chip${stem.mute ? ' is-on' : ''}`;
    mute.textContent = 'mute';
    mute.setAttribute('aria-pressed', String(stem.mute));
    mute.addEventListener('click', () => {
      stem.mute = !stem.mute;
      renderStems();
      invalidateResult();
    });
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.className = 'remove';
    remove.innerHTML = '&times;';
    remove.title = `Remove ${stem.name}`;
    remove.setAttribute('aria-label', `Remove ${stem.name}`);
    remove.addEventListener('click', () => {
      state.stems = state.stems.filter((s) => s.id !== stem.id);
      renderStems();
      invalidateResult();
    });
    actionWrap.append(mute, remove);
    actions.appendChild(actionWrap);
    tr.appendChild(actions);

    tbody.appendChild(tr);
  }

  const nameField = $('project-name');
  if (nameField && !nameField.value) nameField.placeholder = suggestProjectName() || 'master';
  const audible = state.stems.filter((s) => !s.mute);
  const longest = audible.reduce((m, s) => Math.max(m, s.buffer.duration), 0);
  const memoryMb = estimateMemoryMb();
  $('stem-summary').textContent = state.stems.length
    ? `${audible.length} of ${state.stems.length} stem${state.stems.length === 1 ? '' : 's'} audible`
      + ` · programme length ${fmtTime(longest)} · working at ${(state.sampleRate / 1000).toFixed(1)} kHz`
      + ` · about ${memoryMb < 1024 ? `${Math.round(memoryMb)} MB` : `${(memoryMb / 1024).toFixed(1)} GB`} of memory`
    : '';

  let note = $('memory-note');
  if (memoryMb > MEMORY_BUDGET_MB * 0.75 && state.stems.length) {
    if (!note) {
      note = document.createElement('p');
      note.id = 'memory-note';
      note.className = 'memory-note';
      $('stem-summary').after(note);
    }
    const over = memoryMb > MEMORY_BUDGET_MB;
    note.textContent = over
      ? `This session needs more memory than this device is likely to give the app`
        + ` (about ${Math.round(memoryMb)} MB against a safe budget near ${MEMORY_BUDGET_MB} MB).`
        + ` Master in sections, drop a lower sample rate, or remove a stem — otherwise`
        + ` the render may be cut short.`
      : `This session is close to the memory this device will comfortably give the app.`
        + ` If the render stops unexpectedly, try a lower sample rate or fewer stems.`;
  } else if (note) {
    note.remove();
  }
}

function sliderCell(stem, key, min, max, step, format, className = 'ctrl') {
  const td = document.createElement('td');
  td.className = className;
  // Shown as a prefix on narrow screens, where the table collapses to rows
  // and the column headings are gone.
  td.dataset.label = key === 'gainDb' ? 'Level' : 'Pan';
  const row = document.createElement('div');
  row.className = 'slider-row';
  const input = document.createElement('input');
  input.type = 'range';
  input.min = String(min);
  input.max = String(max);
  input.step = String(step);
  input.value = String(stem[key]);
  input.setAttribute('aria-label', `${stem.name} ${key === 'gainDb' ? 'level' : 'pan'}`);
  const out = document.createElement('output');
  out.textContent = format(stem[key]);
  input.addEventListener('input', () => {
    stem[key] = Number(input.value);
    out.textContent = format(stem[key]);
  });
  input.addEventListener('change', invalidateResult);
  row.append(input, out);
  td.appendChild(row);
  return td;
}

/* ------------------------------------------------------------------ targets */

function renderTargets() {
  const grid = $('target-grid');
  grid.textContent = '';
  for (const [key, target] of Object.entries(TARGETS)) {
    const button = document.createElement('button');
    button.type = 'button';
    button.className = 'target-card';
    button.setAttribute('role', 'radio');
    button.setAttribute('aria-checked', String(key === state.targetKey));
    const name = document.createElement('strong');
    name.textContent = target.label;
    const spec = document.createElement('em');
    spec.textContent = `${target.lufs} LUFS · ${target.ceiling.toFixed(1)} dBTP`;
    button.append(name, spec);
    button.addEventListener('click', () => selectTarget(key));
    grid.appendChild(button);
  }
}

function selectTarget(key) {
  state.targetKey = key;
  state.target = { ...TARGETS[key] };
  $('custom-lufs').value = String(state.target.lufs);
  $('custom-ceiling').value = String(state.target.ceiling);
  renderTargets();
  invalidateResult();
}

/* ---------------------------------------------------------------- pipeline */

function setBusy(busy, label = '') {
  state.busy = busy;
  $('run').disabled = busy || state.stems.length === 0;
  $('progress').hidden = !busy;
  if (label) $('progress-label').textContent = label;
  if (!busy) $('progress-fill').style.width = '0%';
}

function setProgress(fraction, label) {
  $('progress-fill').style.width = `${clamp(fraction * 100, 0, 100)}%`;
  if (label) $('progress-label').textContent = label;
}

function showError(message) {
  const el = $('error');
  el.textContent = message;
  el.hidden = false;
}
function clearError() {
  $('error').hidden = true;
}

function invalidateResult() {
  if (!state.result) return;
  state.result = null;
  player.stop();
  $('results').hidden = true;
}

async function run() {
  if (state.busy) return;
  clearError();
  const audible = state.stems.filter((s) => !s.mute);
  if (audible.length === 0) {
    showError('Every stem is muted — nothing to master.');
    return;
  }

  setBusy(true, 'Summing stems…');
  // Yield so the progress bar paints before the heavy work starts.
  await new Promise((r) => requestAnimationFrame(() => r()));

  try {
    const target = {
      lufs: Number($('custom-lufs').value),
      ceiling: Number($('custom-ceiling').value),
    };
    if (!Number.isFinite(target.lufs) || !Number.isFinite(target.ceiling)) {
      throw new Error('Loudness target and ceiling must be numbers.');
    }
    state.target = target;

    setProgress(0.08, 'Summing stems to a premaster…');
    const premaster = await renderPremaster(state.stems, state.sampleRate);
    const preChannels = channelsOf(premaster);

    setProgress(0.2, 'Analysing — loudness, spectrum, dynamics…');
    const analysis = await analyse(preChannels, state.sampleRate, { targetLufs: target.lufs });

    setProgress(0.45, 'Profiling the mix…');
    const decision = await profile(analysis, analysis.sections, target, {
      forceRulebook: state.forceRulebook,
      forceJs: !state.preferNpu,
    });

    setProgress(0.55, 'Rendering the master…');
    const master = await renderMaster({
      stems: state.stems,
      params: decision.global,
      automation: state.useAutomation ? decision.automation : [],
      target,
      sampleRate: state.sampleRate,
      premasterLufs: analysis.loudness.integrated,
      options: {
        lookaheadMs: state.lookaheadMs,
        release: state.limiterRelease,
        useAutomation: state.useAutomation,
      },
      onProgress: ({ pass, maxPasses }) => {
        setProgress(0.55 + (0.4 * pass) / maxPasses,
          `Rendering — pass ${pass} of up to ${maxPasses}, converging on ${target.lufs} LUFS…`);
      },
    });

    setProgress(0.97, 'Measuring the result…');
    const postChannels = channelsOf(master.buffer);
    const postLoudness = master.loudness;

    state.result = {
      premaster, master, analysis, decision, target,
      preChannels, postChannels, postLoudness,
      preLoudness: analysis.loudness,
      prePeak: measureTruePeak(preChannels, state.sampleRate),
    };
    renderResults();
    setProgress(1, 'Done.');
  } catch (err) {
    console.error(err);
    showError(err?.message ? `Mastering failed: ${err.message}` : String(err));
  } finally {
    setBusy(false);
  }
}

/* ----------------------------------------------------------------- results */

function metric(label, value, { delta, tone } = {}) {
  const div = document.createElement('div');
  div.className = `metric${tone ? ` is-${tone}` : ''}`;
  const dl = document.createElement('dl');
  const dt = document.createElement('dt');
  dt.textContent = label;
  const dd = document.createElement('dd');
  dd.textContent = value;
  if (delta) {
    const span = document.createElement('span');
    span.className = 'delta';
    span.textContent = delta;
    dd.appendChild(span);
  }
  dl.append(dt, dd);
  div.appendChild(dl);
  return div;
}

function renderResults() {
  const r = state.result;
  if (!r) return;
  $('results').hidden = false;

  const plr = r.master.truePeak.max - r.postLoudness.integrated;
  const prePlr = r.prePeak.max - r.preLoudness.integrated;
  const onTarget = Math.abs(r.postLoudness.integrated - r.target.lufs) <= 0.3;
  const underCeiling = r.master.truePeak.max <= r.target.ceiling + 0.02;

  const metrics = $('metrics');
  metrics.textContent = '';
  metrics.append(
    metric('Integrated loudness', `${fmt(r.postLoudness.integrated, 2)} LUFS`, {
      delta: `was ${fmt(r.preLoudness.integrated, 1)} · target ${fmt(r.target.lufs, 1)}`,
      tone: onTarget ? 'good' : 'warn',
    }),
    metric('True peak', `${fmt(r.master.truePeak.max, 2)} dBTP`, {
      delta: `was ${fmt(r.prePeak.max, 1)} · ceiling ${fmt(r.target.ceiling, 1)}`,
      tone: underCeiling ? 'good' : 'warn',
    }),
    metric('Peak to loudness', `${fmt(plr, 1)} dB`, {
      delta: `was ${fmt(prePlr, 1)} dB`,
    }),
    metric('Loudness range', `${fmt(r.postLoudness.lra, 1)} LU`, {
      delta: `was ${fmt(r.preLoudness.lra, 1)} LU`,
    }),
    metric('Limiter', `${fmt(Math.abs(r.master.gainReductionDb), 1)} dB`, {
      delta: 'peak gain reduction',
    }),
    metric('Chain gain', `${r.master.makeupDb >= 0 ? '+' : ''}${fmt(r.master.makeupDb, 1)} dB`, {
      delta: `input trim ${fmt(r.master.inputTrimDb, 1)} dB`,
    }),
  );

  player.setVersions({
    before: r.premaster,
    after: r.master.buffer,
    beforeLufs: r.preLoudness.integrated,
    afterLufs: r.postLoudness.integrated,
  });
  updatePlayerUi();

  drawCharts();
  renderDecisions();
  renderDiagnostics();
}

function monoFrom(channels) {
  const out = new Float64Array(channels[0].length);
  const k = 1 / channels.length;
  for (let c = 0; c < channels.length; c++) {
    const ch = channels[c];
    for (let i = 0; i < out.length; i++) out[i] += ch[i] * k;
  }
  return out;
}

let chartCache = null;

function drawCharts() {
  const r = state.result;
  if (!r) return;
  const freqs = logFrequencies(240);

  if (!chartCache || chartCache.result !== r) {
    const fftSize = 4096;
    const pre = welchPower(monoFrom(r.preChannels), fftSize);
    const post = welchPower(monoFrom(r.postChannels), fftSize);
    const beforeDb = octaveSmooth(pre.power, fftSize, state.sampleRate, freqs, 6);
    const afterDb = octaveSmooth(post.power, fftSize, state.sampleRate, freqs, 6);
    // The reference curve is defined per analysis band; interpolate it onto
    // the chart's frequency axis.
    const curve = r.analysis.curve || referenceCurve();
    const targetDb = Array.from(freqs, (f) => {
      if (f <= BAND_CENTERS[0]) return curve[0];
      if (f >= BAND_CENTERS[15]) return curve[15];
      for (let b = 0; b < 15; b++) {
        if (f >= BAND_CENTERS[b] && f <= BAND_CENTERS[b + 1]) {
          const t = Math.log2(f / BAND_CENTERS[b]) / Math.log2(BAND_CENTERS[b + 1] / BAND_CENTERS[b]);
          return curve[b] + (curve[b + 1] - curve[b]) * t;
        }
      }
      return 0;
    });
    const response = compositeResponse(EQ_BANDS, r.decision.global.eq, freqs, state.sampleRate);
    chartCache = { result: r, freqs, beforeDb, afterDb, targetDb, response };
  }

  const c = chartCache;
  drawSpectrum($('chart-spectrum'), {
    frequencies: c.freqs, before: c.beforeDb, after: c.afterDb, target: c.targetDb,
  });
  drawEqCurve($('chart-eq'), {
    frequencies: c.freqs, response: c.response,
    bands: EQ_BANDS, gains: r.decision.global.eq,
  });
  drawLoudness($('chart-loudness'), {
    before: r.preLoudness.shortTerm,
    after: r.postLoudness.shortTerm,
    targetLufs: r.target.lufs,
    duration: r.master.buffer.duration,
  });
}

function barRow(label, value, { min, max, unit = 'dB', digits = 1 }) {
  const row = document.createElement('div');
  row.className = 'bar-row';
  const name = document.createElement('span');
  name.className = 'bar-label';
  name.textContent = label;
  const track = document.createElement('span');
  track.className = 'bar-track';
  const signed = min < 0 && max > 0;
  if (signed) {
    const zero = document.createElement('span');
    zero.className = 'bar-zero';
    zero.style.left = `${((0 - min) / (max - min)) * 100}%`;
    track.appendChild(zero);
  }
  const fill = document.createElement('span');
  fill.className = `bar-fill${value < 0 && signed ? ' is-cut' : ''}`;
  if (signed) {
    const zeroPct = ((0 - min) / (max - min)) * 100;
    const valuePct = ((clamp(value, min, max) - min) / (max - min)) * 100;
    fill.style.left = `${Math.min(zeroPct, valuePct)}%`;
    fill.style.width = `${Math.max(0.6, Math.abs(valuePct - zeroPct))}%`;
  } else {
    fill.style.left = '0%';
    fill.style.width = `${clamp(((value - min) / (max - min)) * 100, 0.6, 100)}%`;
  }
  track.appendChild(fill);
  const out = document.createElement('span');
  out.className = 'bar-value';
  out.textContent = `${value > 0 && min < 0 ? '+' : ''}${value.toFixed(digits)}${unit ? ` ${unit}` : ''}`;
  row.append(name, track, out);
  return row;
}

function group(title, why) {
  const div = document.createElement('div');
  div.className = 'decision-group';
  const h = document.createElement('h3');
  h.textContent = title;
  div.appendChild(h);
  if (why) {
    const p = document.createElement('p');
    p.className = 'why';
    p.textContent = why;
    div.appendChild(p);
  }
  const bars = document.createElement('div');
  bars.className = 'bars';
  div.appendChild(bars);
  return { div, bars };
}

function renderDecisions() {
  const r = state.result;
  const host = $('decisions');
  host.textContent = '';
  const params = r.decision.global;
  const raw = r.analysis.raw;

  // --- EQ ---
  const dev = raw.deviation;
  let worstBand = 0;
  for (let b = 0; b < 16; b++) if (Math.abs(dev[b]) > Math.abs(dev[worstBand])) worstBand = b;
  const direction = dev[worstBand] > 0 ? 'above' : 'below';
  const eqGroup = group(
    'Corrective EQ',
    `Measured against the target curve, the biggest imbalance is `
    + `${fmt(Math.abs(dev[worstBand]))} dB ${direction} target around `
    + `${Math.round(BAND_CENTERS[worstBand])} Hz. The EQ corrects part of the way `
    + `rather than flattening the mix, which would remove the character you put there.`,
  );
  EQ_BANDS.forEach((band, i) => {
    eqGroup.bars.appendChild(barRow(
      `${band.label} · ${band.freq < 1000 ? `${band.freq}Hz` : `${band.freq / 1000}kHz`}`,
      params.eq[i], { min: -6, max: 6 },
    ));
  });
  host.appendChild(eqGroup.div);

  // --- Multiband ---
  const mbGroup = group(
    'Three-band compression',
    `Crest factor ${fmt(raw.crest)} dB and a loudness range of ${fmt(raw.dynamics)} LU `
    + `set how hard this works. Bands split at ${CROSSOVERS[0]} Hz and `
    + `${CROSSOVERS[1]} Hz with Linkwitz-Riley crossovers, which recombine flat. `
    + `The low band is held firmest — uncontrolled bass is what costs the most loudness.`,
  );
  ['low', 'mid', 'high'].forEach((name, i) => {
    mbGroup.bars.appendChild(barRow(`${name} threshold`, params.mb[i].threshold, { min: -24, max: 0 }));
    mbGroup.bars.appendChild(barRow(`${name} ratio`, params.mb[i].ratio, { min: 1, max: 4, unit: ':1', digits: 2 }));
  });
  host.appendChild(mbGroup.div);

  // --- Glue + width + drive ---
  const widthWhy = params.width > 1.02
    ? `Channels are ${(raw.correlation * 100).toFixed(0)}% correlated with side energy `
      + `${fmt(raw.sideRatio)} dB below mid, so there is room to widen the image.`
    : params.width < 0.98
      ? `Correlation of ${fmt(raw.correlation, 2)} means some content is out of phase; `
        + `the image is pulled in to protect mono playback.`
      : 'Stereo width is left alone — the image is already sitting well.';
  const busGroup = group('Bus processing', `${widthWhy} Saturation is set to round transient `
    + `peaks before the limiter sees them, not to add obvious colour.`);
  busGroup.bars.appendChild(barRow('glue threshold', params.glue.threshold, { min: -18, max: 0 }));
  busGroup.bars.appendChild(barRow('glue ratio', params.glue.ratio, { min: 1, max: 3, unit: ':1', digits: 2 }));
  busGroup.bars.appendChild(barRow('stereo width', params.width, { min: 0.6, max: 1.4, unit: '×', digits: 2 }));
  busGroup.bars.appendChild(barRow('saturation', params.drive, { min: 0, max: 0.9, unit: '', digits: 2 }));
  host.appendChild(busGroup.div);

  // --- Loudness ---
  const gr = Math.abs(r.master.gainReductionDb);
  const loudGroup = group('Loudness and peaks',
    `Reaching ${fmt(r.target.lufs)} LUFS took ${fmt(r.master.makeupDb)} dB into the limiter, `
    + `which held back ${fmt(gr)} dB at its busiest. True peak finished at `
    + `${fmt(r.master.truePeak.max, 2)} dBTP against a ${fmt(r.target.ceiling)} dBTP ceiling`
    + `${r.master.converged ? '' : ', though the loudness target was not reached within the pass limit'}.`);
  host.appendChild(loudGroup.div);

  if (gr > 6) {
    const warn = document.createElement('p');
    warn.className = 'why';
    warn.textContent = `The limiter is working hard (${fmt(gr)} dB). That is usually a sign the `
      + `target is louder than this mix wants to go; a quieter target will sound more open.`;
    host.appendChild(warn);
  }
}

function renderDiagnostics() {
  const r = state.result;
  const host = $('diagnostics');
  host.textContent = '';
  const table = document.createElement('table');
  table.className = 'kv';
  const rows = [
    ['compute backend', `${r.decision.describe} (${r.decision.backend?.device}/${r.decision.backend?.style})`],
    ['model', r.decision.model
      ? `${r.decision.model.parameters} parameters · trained ${r.decision.model.meta?.trainedAt ?? '—'}`
        + ` · val loss ${r.decision.model.meta?.valLoss ?? '—'}`
      : 'rulebook (no model)'],
    ['inference', `${fmt(r.decision.inferenceMs, 1)} ms for ${r.decision.rows} rows`],
    ['analysis', `${fmt(r.analysis.elapsedMs, 0)} ms`
      + `${r.analysis.inline ? ' (main thread)' : ' (worker)'}`],
    ['sections', `${r.analysis.sections.length} × 0.5 s`
      + `${state.useAutomation ? ' (automation on)' : ' (automation off)'}`],
    ['render passes', r.master.passes
      .map((p) => `#${p.pass} ${fmt(p.makeupDb)} dB → ${fmt(p.lufs, 2)} LUFS`).join(', ')],
    ['chain latency', `${r.master.latencySamples} samples`
      + ` (${fmt((r.master.latencySamples / state.sampleRate) * 1000, 2)} ms, compensated)`],
    ['sample peak', `${fmt(r.master.samplePeak, 2)} dBFS`],
    ['working rate', `${state.sampleRate} Hz`],
    ['premaster', `${fmt(r.preLoudness.integrated, 2)} LUFS · ${fmt(r.prePeak.max, 2)} dBTP`
      + ` · LRA ${fmt(r.preLoudness.lra, 1)} LU`],
    ['measured features', `crest ${fmt(r.analysis.raw.crest)} dB · correlation `
      + `${fmt(r.analysis.raw.correlation, 3)} · centroid ${Math.round(r.analysis.raw.centroid)} Hz`
      + ` · ${fmt(r.analysis.raw.transients)} onsets/s`],
  ];
  if (r.decision.backend?.notes?.length) {
    rows.push(['backend notes', r.decision.backend.notes.join(' · ')]);
  }
  if (Number.isFinite(r.decision.backend?.verification)) {
    rows.push(['accelerator check', `max deviation from reference `
      + `${r.decision.backend.verification.toExponential(2)}`]);
  }
  for (const [key, value] of rows) {
    const tr = document.createElement('tr');
    const k = document.createElement('td');
    k.textContent = key;
    const v = document.createElement('td');
    v.textContent = value;
    tr.append(k, v);
    table.appendChild(tr);
  }
  host.appendChild(table);
}

/* ------------------------------------------------------------------ player */

function updatePlayerUi() {
  const playing = player.playing;
  $('play').querySelector('.icon-play').hidden = playing;
  $('play').querySelector('.icon-pause').hidden = !playing;
  $('play').setAttribute('aria-label', playing ? 'Pause' : 'Play');
  for (const btn of document.querySelectorAll('.ab-btn')) {
    const active = btn.dataset.version === player.which;
    btn.classList.toggle('is-active', active);
    btn.setAttribute('aria-checked', String(active));
  }
  updatePlayerTime();
}

function updatePlayerTime() {
  const duration = player.duration;
  const position = player.position;
  $('time').textContent = `${fmtTime(position)} / ${fmtTime(duration)}`;
  const seek = $('seek');
  if (document.activeElement !== seek) {
    seek.value = String(duration > 0 ? Math.round((position / duration) * 1000) : 0);
  }
}

/* -------------------------------------------------------------------- wire */

/**
 * Guess a name for the export: the shared part of the stem names if the
 * session was exported with a consistent prefix, otherwise nothing, and the
 * user can always type their own.
 */
function suggestProjectName() {
  const names = state.stems.map((s) => s.name
    .replace(/^\d+[-_. ]+/, '')               // leading track numbers
    .replace(/[-_ ]?(stem|stems|mix|bounce)$/i, '')
    .trim());
  if (names.length === 0) return '';
  if (names.length === 1) return names[0];
  let prefix = names[0];
  for (const name of names.slice(1)) {
    let i = 0;
    while (i < prefix.length && i < name.length
      && prefix[i].toLowerCase() === name[i].toLowerCase()) i++;
    prefix = prefix.slice(0, i);
  }
  prefix = prefix.replace(/[-_ ]+$/, '').trim();
  return prefix.length >= 3 ? prefix : '';
}

function download() {
  const r = state.result;
  if (!r) return;
  const blob = encodeWav(r.master.buffer, { bitDepth: state.bitDepth });
  const name = $('project-name').value.trim() || suggestProjectName() || 'master';
  const url = URL.createObjectURL(blob);
  const a = document.createElement('a');
  a.href = url;
  a.download = masterFilename(name, state.targetKey, state.bitDepth, state.sampleRate);
  document.body.appendChild(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 10000);
}

function wire() {
  const dropzone = $('dropzone');
  const fileInput = $('file-input');

  dropzone.addEventListener('click', () => fileInput.click());
  dropzone.addEventListener('keydown', (event) => {
    if (event.key === 'Enter' || event.key === ' ') {
      event.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener('change', () => {
    if (fileInput.files?.length) addFiles(fileInput.files);
    fileInput.value = '';
  });

  let dragDepth = 0;
  const over = (event) => {
    event.preventDefault();
    dragDepth++;
    dropzone.classList.add('is-over');
  };
  const leave = (event) => {
    event.preventDefault();
    dragDepth = Math.max(0, dragDepth - 1);
    if (dragDepth === 0) dropzone.classList.remove('is-over');
  };
  dropzone.addEventListener('dragenter', over);
  dropzone.addEventListener('dragover', (e) => { e.preventDefault(); });
  dropzone.addEventListener('dragleave', leave);
  dropzone.addEventListener('drop', (event) => {
    event.preventDefault();
    dragDepth = 0;
    dropzone.classList.remove('is-over');
    if (event.dataTransfer?.files?.length) addFiles(event.dataTransfer.files);
  });
  // Dropping outside the zone should not navigate away from the app.
  window.addEventListener('dragover', (e) => e.preventDefault());
  window.addEventListener('drop', (e) => e.preventDefault());

  $('clear-stems').addEventListener('click', () => {
    state.stems = [];
    renderStems();
    invalidateResult();
  });

  $('run').addEventListener('click', run);
  $('download').addEventListener('click', download);

  $('custom-lufs').addEventListener('change', invalidateResult);
  $('custom-ceiling').addEventListener('change', invalidateResult);
  $('bit-depth').addEventListener('change', () => { state.bitDepth = Number($('bit-depth').value); });
  $('lookahead').addEventListener('change', () => {
    state.lookaheadMs = clamp(Number($('lookahead').value) || 5, 1, 20);
    invalidateResult();
  });
  $('limiter-release').addEventListener('change', () => {
    state.limiterRelease = clamp(Number($('limiter-release').value) || 90, 10, 500);
    invalidateResult();
  });
  $('sample-rate').addEventListener('change', () => {
    changeSampleRate(Number($('sample-rate').value));
  });
  $('use-automation').addEventListener('change', () => {
    state.useAutomation = $('use-automation').checked;
    invalidateResult();
  });
  $('prefer-npu').addEventListener('change', async () => {
    state.preferNpu = $('prefer-npu').checked;
    await resetProfiler();
    await refreshBackendBadge();
    invalidateResult();
  });
  $('force-rulebook').addEventListener('change', async () => {
    state.forceRulebook = $('force-rulebook').checked;
    await refreshBackendBadge();
    invalidateResult();
  });

  $('play').addEventListener('click', () => player.toggle());
  for (const btn of document.querySelectorAll('.ab-btn')) {
    btn.setAttribute('role', 'radio');
    btn.addEventListener('click', () => player.select(btn.dataset.version));
  }
  $('level-match').addEventListener('change', () => player.setLevelMatch($('level-match').checked));
  $('seek').addEventListener('input', () => {
    const duration = player.duration;
    $('time').textContent = `${fmtTime((Number($('seek').value) / 1000) * duration)} / ${fmtTime(duration)}`;
  });
  $('seek').addEventListener('change', () => {
    player.seek((Number($('seek').value) / 1000) * player.duration);
  });
  player.addEventListener('change', updatePlayerUi);
  player.addEventListener('position', updatePlayerTime);

  // Space toggles playback once there is something to hear.
  document.addEventListener('keydown', (event) => {
    if (event.code !== 'Space' || !state.result) return;
    const tag = document.activeElement?.tagName;
    if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA' || tag === 'BUTTON') return;
    event.preventDefault();
    player.toggle();
  });

  let resizeTimer = null;
  window.addEventListener('resize', () => {
    clearTimeout(resizeTimer);
    resizeTimer = setTimeout(() => { if (state.result) drawCharts(); }, 120);
  });
}

selectTarget('streaming');
renderTargets();
renderStems();
wire();
refreshBackendBadge();

// Exposed for the end-to-end tests, which drive the real UI.
window.__ashaMaster = { state, player, addFiles, run, drawCharts };
