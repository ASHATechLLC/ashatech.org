/**
 * End-to-end verification of the mastering pipeline in a real browser
 * engine: synthetic stems in, measured master out.
 *
 *   node tools/e2e/run.mjs [--target streaming] [--seconds 12]
 */
import { chromium } from 'playwright';
import { createStaticServer } from '../serve.mjs';

const argv = process.argv.slice(2);
const arg = (name, fallback) => {
  const i = argv.indexOf(`--${name}`);
  return i >= 0 && argv[i + 1] ? argv[i + 1] : fallback;
};

const PORT = 8231;
const server = createStaticServer();
await new Promise((resolve) => server.listen(PORT, resolve));

const browser = await chromium.launch({
  executablePath: process.env.CHROMIUM_PATH || '/opt/pw-browsers/chromium-1194/chrome-linux/chrome',
  args: ['--no-sandbox', '--enable-features=WebMachineLearningNeuralNetwork', '--autoplay-policy=no-user-gesture-required'],
});
const page = await browser.newPage();
const errors = [];
page.on('response', (res) => {
  if (res.status() >= 400) errors.push(`HTTP ${res.status()} ${res.url()}`);
});
page.on('console', (msg) => {
  if (msg.type() === 'error' && !/status of 40/.test(msg.text())) errors.push(msg.text());
  if (process.env.VERBOSE) console.log(`  [console.${msg.type()}] ${msg.text()}`);
});
page.on('pageerror', (err) => errors.push(String(err)));

await page.goto(`http://localhost:${PORT}/tools/e2e/harness.html`);
await page.waitForFunction('window.harnessReady === true', { timeout: 30000 });

const targets = arg('target', 'streaming,club,broadcast').split(',');
let failures = 0;
const check = (name, ok, detail) => {
  console.log(`  ${ok ? 'PASS' : 'FAIL'}  ${name}${detail ? ` — ${detail}` : ''}`);
  if (!ok) failures++;
};

for (const target of targets) {
  console.log(`\n=== target: ${target} ===`);
  const r = await page.evaluate(
    ([t, s]) => window.runPipeline({ target: t, seconds: Number(s) }),
    [target, arg('seconds', '12')],
  );

  console.log(`  backend: ${r.describe} (${r.backend.device}/${r.backend.style}), ${r.modelParams} params`);
  if (r.backend.notes?.length) console.log(`  notes: ${r.backend.notes.join(' | ')}`);
  console.log(`  analysis: ${r.timings.analysisWorker}, ${r.timings.analyseMs.toFixed(0)}ms`
    + ` | inference ${r.timings.inferenceMs.toFixed(1)}ms for ${r.automationRows + 1} rows`
    + ` | render ${r.timings.renderMs.toFixed(0)}ms`);
  console.log(`  premaster: ${r.premaster.lufs.toFixed(2)} LUFS, ${r.premaster.truePeak.toFixed(2)} dBTP, LRA ${r.premaster.lra.toFixed(1)}`);
  console.log(`  master:    ${r.master.lufs.toFixed(2)} LUFS, ${r.master.truePeak.toFixed(2)} dBTP, LRA ${r.master.lra.toFixed(1)},`
    + ` trim ${r.master.inputTrimDb.toFixed(2)} dB, makeup ${r.master.makeupDb.toFixed(2)} dB, GR ${r.master.gainReductionDb.toFixed(2)} dB`);
  console.log(`  PLR: premaster ${r.premaster.plr.toFixed(1)} dB -> master ${r.master.plr.toFixed(1)} dB`);
  console.log(`  passes: ${r.master.passes.map((p) => `#${p.pass} g=${p.makeupDb.toFixed(2)} -> ${p.lufs.toFixed(2)}`).join(', ')}`);
  console.log(`  chain latency: ${r.latencySamples} samples; sections ${r.sections}; wav ${(r.wavBytes / 1048576).toFixed(2)} MB`);
  console.log(`  band delta dB: ${r.bandDelta.map((b) => `${b.hz}:${b.db}`).join(' ')}`);

  check('loudness on target (±0.5 LU)', Math.abs(r.master.lufs - r.target.lufs) <= 0.5,
    `${r.master.lufs.toFixed(2)} vs ${r.target.lufs}`);
  check('true peak under ceiling', r.master.truePeak <= r.target.ceiling + 0.05,
    `${r.master.truePeak.toFixed(2)} <= ${r.target.ceiling}`);
  check('no clipping of samples', r.master.samplePeak <= 0,
    `${r.master.samplePeak.toFixed(2)} dBFS`);
  check('no non-finite samples', r.nonFinite === 0, `${r.nonFinite} bad samples`);
  check('converged', r.master.converged === true);
  check('automation produced', r.automationRows > 1, `${r.automationRows} rows`);
  check('duration preserved (±0.6 s)',
    Math.abs(r.master.durationSec - r.premasterDuration) < 0.6,
    `${r.master.durationSec.toFixed(2)}s vs ${r.premasterDuration.toFixed(2)}s`);
  const worstBand = r.bandDelta.reduce((m, b) =>
    Math.abs(b.db - r.master.makeupDb) > Math.abs(m.db - r.master.makeupDb) ? b : m);
  check('retains dynamic range (PLR >= 6 dB)', r.master.plr >= 6, `${r.master.plr.toFixed(1)} dB`);
  check('no extreme band deviation (<18 dB from overall gain)',
    Math.abs(worstBand.db - r.master.makeupDb) < 18,
    `worst ${worstBand.hz}Hz ${worstBand.db} dB vs makeup ${r.master.makeupDb.toFixed(1)}`);
}

// --- Limiter stress ------------------------------------------------------
for (const rate of [44100, 48000, 96000]) {
  console.log(`\n=== limiter stress @ ${rate / 1000} kHz ===`);
  const stress = await page.evaluate(
    (sampleRate) => window.limiterStress({ ceiling: -0.3, gain: 12, sampleRate, seconds: 2 }),
    rate,
  );
  for (const r of stress.results) {
    console.log(`  ${r.name.padEnd(22)} in ${r.inputTruePeak.toFixed(2)} dBTP`
      + ` -> out ${r.truePeak.toFixed(3)} dBTP (sample ${r.samplePeak.toFixed(2)})`
      + ` ${r.overBy > 0 ? `OVER by ${r.overBy.toFixed(3)}` : `${(-r.overBy).toFixed(3)} under`}`);
    check(`ceiling held: ${r.name}`, r.truePeak <= stress.ceiling + 0.02,
      `${r.truePeak.toFixed(3)} vs ${stress.ceiling}`);
    check(`finite output: ${r.name}`, r.nonFinite === 0, `${r.nonFinite} bad samples`);
  }
}

if (errors.length) {
  console.log(`\nConsole/page errors:\n${errors.map((e) => `  ${e}`).join('\n')}`);
  failures += errors.length;
}

await browser.close();
server.close();
console.log(failures === 0 ? '\nAll pipeline checks passed.' : `\n${failures} check(s) failed.`);
process.exit(failures === 0 ? 0 : 1);
