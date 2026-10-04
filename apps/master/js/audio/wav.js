/**
 * WAV encoding for the rendered master.
 *
 * Supports 16- and 24-bit PCM and 32-bit float. 16-bit gets TPDF dither,
 * because truncating a 32-bit float master to 16 bits without it adds
 * correlated quantisation distortion on fades and quiet passages.
 */

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);

/**
 * @param {AudioBuffer|{sampleRate:number, length:number, numberOfChannels:number, getChannelData:Function}} buffer
 * @param {object} options {bitDepth: 16|24|32, dither: boolean}
 * @returns {Blob}
 */
export function encodeWav(buffer, options = {}) {
  const bitDepth = options.bitDepth ?? 24;
  const dither = options.dither ?? bitDepth === 16;
  const channels = buffer.numberOfChannels;
  const frames = buffer.length;
  const sampleRate = buffer.sampleRate;
  const isFloat = bitDepth === 32;
  const bytesPerSample = bitDepth / 8;
  const blockAlign = channels * bytesPerSample;
  const dataSize = frames * blockAlign;

  const header = 44;
  const out = new ArrayBuffer(header + dataSize);
  const view = new DataView(out);

  const writeString = (offset, text) => {
    for (let i = 0; i < text.length; i++) view.setUint8(offset + i, text.charCodeAt(i));
  };

  writeString(0, 'RIFF');
  view.setUint32(4, 36 + dataSize, true);
  writeString(8, 'WAVE');
  writeString(12, 'fmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, isFloat ? 3 : 1, true); // 3 = IEEE float, 1 = PCM
  view.setUint16(22, channels, true);
  view.setUint32(24, sampleRate, true);
  view.setUint32(28, sampleRate * blockAlign, true);
  view.setUint16(32, blockAlign, true);
  view.setUint16(34, bitDepth, true);
  writeString(36, 'data');
  view.setUint32(40, dataSize, true);

  const data = [];
  for (let c = 0; c < channels; c++) data.push(buffer.getChannelData(c));

  let offset = header;
  // TPDF dither: two independent uniform sources summed, one LSB peak-to-peak.
  const lsb = isFloat ? 0 : 1 / (Math.pow(2, bitDepth - 1) - 1);
  for (let i = 0; i < frames; i++) {
    for (let c = 0; c < channels; c++) {
      let sample = data[c][i];
      if (isFloat) {
        view.setFloat32(offset, sample, true);
        offset += 4;
        continue;
      }
      if (dither) sample += (Math.random() + Math.random() - 1) * lsb * 0.5;
      sample = clamp(sample, -1, 1);
      if (bitDepth === 16) {
        view.setInt16(offset, Math.round(sample * 32767), true);
        offset += 2;
      } else {
        const v = Math.round(sample * 8388607);
        view.setUint8(offset, v & 0xff);
        view.setUint8(offset + 1, (v >> 8) & 0xff);
        view.setUint8(offset + 2, (v >> 16) & 0xff);
        offset += 3;
      }
    }
  }
  return new Blob([out], { type: 'audio/wav' });
}

/** Suggest a filename for the exported master. */
export function masterFilename(projectName, target, bitDepth, sampleRate) {
  const safe = (projectName || 'master').replace(/[^\w\-. ]+/g, '').trim().replace(/\s+/g, '-');
  const rate = Math.round(sampleRate / 1000);
  return `${safe || 'master'}-${target}-${rate}k-${bitDepth}bit.wav`;
}
