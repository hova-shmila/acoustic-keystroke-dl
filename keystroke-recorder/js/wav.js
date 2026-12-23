// WAV (PCM) encoding and decoding, mono.

const SCALE = { 16: 32767, 24: 8388607 };

// Round samples to the grid of the given bit depth (what a save + load gives).
export function quantize(samples, bitDepth) {
  const s = SCALE[bitDepth];
  const out = new Float32Array(samples.length);
  for (let i = 0; i < samples.length; i++) {
    const v = Math.max(-1, Math.min(1, samples[i]));
    out[i] = Math.round(v * s) / s;
  }
  return out;
}

export function encodeWav(samples, sampleRate, bitDepth) {
  if (!SCALE[bitDepth]) throw new Error(`Unsupported bit depth ${bitDepth}`);
  const bytesPer = bitDepth / 8;
  const dataLen = samples.length * bytesPer;
  const buf = new ArrayBuffer(44 + dataLen);
  const v = new DataView(buf);
  const str = (o, s) => { for (let i = 0; i < s.length; i++) v.setUint8(o + i, s.charCodeAt(i)); };
  str(0, 'RIFF'); v.setUint32(4, 36 + dataLen, true); str(8, 'WAVE');
  str(12, 'fmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sampleRate, true); v.setUint32(28, sampleRate * bytesPer, true);
  v.setUint16(32, bytesPer, true); v.setUint16(34, bitDepth, true);
  str(36, 'data'); v.setUint32(40, dataLen, true);
  const scale = SCALE[bitDepth];
  let o = 44;
  for (let i = 0; i < samples.length; i++) {
    const x = Math.round(Math.max(-1, Math.min(1, samples[i])) * scale);
    if (bitDepth === 16) { v.setInt16(o, x, true); o += 2; } else {
      const u = x < 0 ? x + 0x1000000 : x;
      v.setUint8(o, u & 0xff); v.setUint8(o + 1, (u >> 8) & 0xff); v.setUint8(o + 2, (u >> 16) & 0xff);
      o += 3;
    }
  }
  return new Uint8Array(buf);
}

export function decodeWav(bytes) {
  const u8 = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
  const v = new DataView(u8.buffer, u8.byteOffset, u8.byteLength);
  const tag = (o) => String.fromCharCode(u8[o], u8[o + 1], u8[o + 2], u8[o + 3]);
  if (u8.length < 12 || tag(0) !== 'RIFF' || tag(8) !== 'WAVE') throw new Error('Not a WAV file');
  let o = 12, fmt = null, data = null;
  while (o + 8 <= u8.length) {
    const id = tag(o), len = v.getUint32(o + 4, true);
    if (id === 'fmt ') {
      fmt = { format: v.getUint16(o + 8, true), channels: v.getUint16(o + 10, true),
        sampleRate: v.getUint32(o + 12, true), bitDepth: v.getUint16(o + 22, true) };
    } else if (id === 'data') {
      data = { offset: o + 8, length: Math.min(len, u8.length - o - 8) };
    }
    o += 8 + len + (len & 1);
  }
  if (!fmt || !data) throw new Error('WAV file has no fmt or data chunk');
  if (fmt.format !== 1 || !SCALE[fmt.bitDepth]) throw new Error('Only 16- or 24-bit PCM WAV is supported');
  const bytesPer = fmt.bitDepth / 8, frame = bytesPer * fmt.channels;
  const n = Math.floor(data.length / frame);
  const out = new Float32Array(n);
  const scale = SCALE[fmt.bitDepth];
  for (let i = 0; i < n; i++) {
    const p = data.offset + i * frame; // channel 0
    let x;
    if (fmt.bitDepth === 16) x = v.getInt16(p, true);
    else { x = u8[p] | (u8[p + 1] << 8) | (u8[p + 2] << 16); if (x & 0x800000) x -= 0x1000000; }
    out[i] = x / scale;
  }
  return { sampleRate: fmt.sampleRate, bitDepth: fmt.bitDepth, channels: fmt.channels, samples: out };
}
