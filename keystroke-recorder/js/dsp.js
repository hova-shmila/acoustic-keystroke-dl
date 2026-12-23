// Small signal helpers.

export function median(values) {
  if (!values.length) return NaN;
  const s = [...values].sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

export function percentileAbs(samples, start, end, p) {
  const n = Math.max(0, end - start);
  if (!n) return 0;
  const a = new Float32Array(n);
  for (let i = 0; i < n; i++) a[i] = Math.abs(samples[start + i]);
  a.sort();
  return a[Math.min(n - 1, Math.floor(p * (n - 1)))];
}

export function rms(samples, start, end) {
  let s = 0;
  for (let i = start; i < end; i++) s += samples[i] * samples[i];
  return end > start ? Math.sqrt(s / (end - start)) : 0;
}

export function toDb(x) { return 20 * Math.log10(Math.max(x, 1e-10)); }

export function maxAbs(samples) {
  let m = 0;
  for (let i = 0; i < samples.length; i++) { const a = Math.abs(samples[i]); if (a > m) m = a; }
  return m;
}

/**
 * Band-limited resampling of output samples [start, start+count) at toRate,
 * from input x at fromRate (windowed sinc, Blackman window, 16 zero
 * crossings each side). Output positions outside the input give 0.
 */
export function resampleRange(x, fromRate, toRate, start, count) {
  const out = new Float32Array(count);
  if (fromRate === toRate) {
    for (let j = 0; j < count; j++) { const i = start + j; out[j] = i >= 0 && i < x.length ? x[i] : 0; }
    return out;
  }
  const ratio = fromRate / toRate;
  const fc = Math.min(1, toRate / fromRate) * 0.95; // cutoff, fraction of input Nyquist
  const half = 16 / fc;                              // kernel half-width in input samples
  const last = x.length - 1;
  for (let j = 0; j < count; j++) {
    const t = (start + j) * ratio;
    const k0 = Math.max(0, Math.ceil(t - half));
    const k1 = Math.min(last, Math.floor(t + half));
    let acc = 0;
    for (let k = k0; k <= k1; k++) {
      const d = t - k;
      const a = Math.PI * fc * d;
      const sinc = d === 0 ? 1 : Math.sin(a) / a;
      const r = d / half;
      const w = 0.42 + 0.5 * Math.cos(Math.PI * r) + 0.08 * Math.cos(2 * Math.PI * r);
      acc += x[k] * sinc * w;
    }
    out[j] = acc * fc;
  }
  return out;
}
