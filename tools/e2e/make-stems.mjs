/**
 * Writes a set of synthetic WAV stems for the end-to-end tests.
 *   node tools/e2e/make-stems.mjs <outDir> [seconds]
 */
import { writeFileSync, mkdirSync } from 'node:fs';
import { join } from 'node:path';

const SR = 48000;

function writeWav(path, left, right, sampleRate = SR) {
  const frames = left.length;
  const size = frames * 4;
  const buf = Buffer.alloc(44 + size);
  buf.write('RIFF', 0);
  buf.writeUInt32LE(36 + size, 4);
  buf.write('WAVE', 8);
  buf.write('fmt ', 12);
  buf.writeUInt32LE(16, 16);
  buf.writeUInt16LE(1, 20);
  buf.writeUInt16LE(2, 22);
  buf.writeUInt32LE(sampleRate, 24);
  buf.writeUInt32LE(sampleRate * 4, 28);
  buf.writeUInt16LE(4, 32);
  buf.writeUInt16LE(16, 34);
  buf.write('data', 36);
  buf.writeUInt32LE(size, 40);
  let o = 44;
  const q = (v) => Math.max(-32768, Math.min(32767, Math.round(Math.max(-1, Math.min(1, v)) * 32767)));
  for (let i = 0; i < frames; i++) {
    buf.writeInt16LE(q(left[i]), o); o += 2;
    buf.writeInt16LE(q(right[i]), o); o += 2;
  }
  writeFileSync(path, buf);
  return path;
}

export function makeStems(outDir, seconds = 12) {
  mkdirSync(outDir, { recursive: true });
  const n = SR * seconds;
  let seed = 987654321;
  const rnd = () => { seed = (seed * 1664525 + 1013904223) >>> 0; return (seed / 4294967296) * 2 - 1; };
  const alloc = () => [new Float32Array(n), new Float32Array(n)];
  const files = [];

  // Drums: kick, snare, hats. High crest factor.
  {
    const [L, R] = alloc();
    for (let i = 0; i < n; i++) {
      const t = i / SR;
      const beat = (t * 2) % 1;
      const kick = Math.sin(2 * Math.PI * 52 * t) * Math.exp(-beat * 15) * 0.85;
      const sn = ((t * 2) + 0.5) % 1;
      const snare = (rnd() * 0.5 + Math.sin(2 * Math.PI * 190 * t) * 0.3) * Math.exp(-sn * 26) * 0.45;
      const hat = rnd() * Math.exp(-((t * 4) % 1) * 85) * 0.2;
      L[i] = kick + snare + hat * 0.85;
      R[i] = kick + snare * 0.94 + hat;
    }
    files.push(writeWav(join(outDir, '01-drums.wav'), L, R));
  }
  // Bass: sustained, bass-heavy so the EQ has something to correct.
  {
    const [L, R] = alloc();
    const notes = [41.2, 55, 49, 36.7];
    for (let i = 0; i < n; i++) {
      const t = i / SR;
      const f = notes[Math.floor(t / 2) % notes.length];
      const env = Math.exp(-((t * 2) % 1) * 1.1);
      const v = (Math.sin(2 * Math.PI * f * t) * 0.8 + Math.sin(2 * Math.PI * f * 2 * t) * 0.22) * env * 0.6;
      L[i] = v; R[i] = v;
    }
    files.push(writeWav(join(outDir, '02-bass.wav'), L, R));
  }
  // Keys: wide pad, slowly swelling.
  {
    const [L, R] = alloc();
    const chord = [220, 277.2, 329.6, 440];
    for (let i = 0; i < n; i++) {
      const t = i / SR;
      let v = 0;
      for (let k = 0; k < chord.length; k++) v += Math.sin(2 * Math.PI * chord[k] * t + k * 1.3) / chord.length;
      const env = 0.55 + 0.45 * Math.sin(2 * Math.PI * 0.22 * t);
      L[i] = v * env * 0.3;
      R[i] = (v * env * 0.3) * 0.92 + rnd() * 0.012;
    }
    files.push(writeWav(join(outDir, '03-keys.wav'), L, R));
  }
  // Vocal: phrased, so there are quiet sections for the automation to find.
  {
    const [L, R] = alloc();
    for (let i = 0; i < n; i++) {
      const t = i / SR;
      const f = 180 + 35 * Math.sin(2 * Math.PI * 0.65 * t);
      let v = 0;
      for (let h = 1; h <= 9; h++) v += Math.sin(2 * Math.PI * f * h * t) / (h * 1.6);
      v += rnd() * 0.04;
      const phrase = (t % 4) < 2.6 ? 1 : 0.015;
      L[i] = v * 0.3 * phrase;
      R[i] = v * 0.3 * phrase;
    }
    files.push(writeWav(join(outDir, '04-vox.wav'), L, R));
  }
  return files;
}

if (import.meta.url === `file://${process.argv[1]}`) {
  const dir = process.argv[2] || './test-stems';
  const files = makeStems(dir, Number(process.argv[3]) || 12);
  console.log(files.join('\n'));
}
