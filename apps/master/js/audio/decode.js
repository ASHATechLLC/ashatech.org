/**
 * Stem loading. Everything is decoded into one working sample rate so the
 * stems line up sample-for-sample regardless of what they were exported at.
 */

export const SUPPORTED_EXTENSIONS = ['wav', 'wave', 'aif', 'aiff', 'flac', 'mp3', 'm4a', 'aac', 'ogg', 'oga', 'opus', 'webm'];

/** Browsers decode what their media stack supports; wav/mp3 are universal. */
export function looksLikeAudio(file) {
  if (file.type && file.type.startsWith('audio/')) return true;
  const ext = file.name.split('.').pop()?.toLowerCase();
  return SUPPORTED_EXTENSIONS.includes(ext);
}

/** Read the native sample rate from a RIFF/WAVE header, if we can. */
export function sniffWavSampleRate(arrayBuffer) {
  try {
    const view = new DataView(arrayBuffer);
    if (view.byteLength < 28) return null;
    if (String.fromCharCode(view.getUint8(0), view.getUint8(1), view.getUint8(2), view.getUint8(3)) !== 'RIFF') return null;
    if (String.fromCharCode(view.getUint8(8), view.getUint8(9), view.getUint8(10), view.getUint8(11)) !== 'WAVE') return null;
    let offset = 12;
    while (offset + 8 <= view.byteLength) {
      const id = String.fromCharCode(
        view.getUint8(offset), view.getUint8(offset + 1),
        view.getUint8(offset + 2), view.getUint8(offset + 3),
      );
      const size = view.getUint32(offset + 4, true);
      if (id === 'fmt ') return view.getUint32(offset + 12, true);
      offset += 8 + size + (size % 2);
    }
  } catch {
    // Not a WAV, or truncated: fall back to the working rate.
  }
  return null;
}

/**
 * Decode one file into an AudioBuffer at `sampleRate`.
 * @returns {Promise<{buffer:AudioBuffer, nativeSampleRate:number|null}>}
 */
export async function decodeStem(file, sampleRate) {
  const bytes = await file.arrayBuffer();
  const nativeSampleRate = sniffWavSampleRate(bytes);
  // A 1-frame context is enough: decodeAudioData resamples to its rate.
  const ctx = new OfflineAudioContext(2, 1, sampleRate);
  // decodeAudioData detaches the buffer in some engines, so hand over a copy
  // if we still need the original.
  const buffer = await ctx.decodeAudioData(bytes);
  return { buffer, nativeSampleRate };
}

/** Pull an AudioBuffer apart into plain arrays for the analysis worker. */
export function bufferToChannels(buffer) {
  const channels = [];
  for (let c = 0; c < buffer.numberOfChannels; c++) {
    channels.push(buffer.getChannelData(c).slice());
  }
  return channels;
}

/** Mono sources are duplicated so the whole chain can assume stereo. */
export function asStereo(channels) {
  if (channels.length >= 2) return [channels[0], channels[1]];
  return [channels[0], channels[0]];
}
