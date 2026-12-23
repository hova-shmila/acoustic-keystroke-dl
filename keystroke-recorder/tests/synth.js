// Synthetic takes: background noise plus a keystroke burst after each logged
// press (fixed latency + small jitter) and a weaker release sound later.


export function rng(seed = 1) {
  let s = seed >>> 0;
  return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296; };
}

export function burst(samples, sr, atMs, amp, freq = 3000, decayMs = 4) {
  const i0 = Math.round((atMs * sr) / 1000);
  const len = Math.round((decayMs * 8 * sr) / 1000);
  for (let i = 0; i < len && i0 + i < samples.length; i++) {
    if (i0 + i < 0) continue;
    const t = i / sr;
    samples[i0 + i] += amp * Math.exp(-t / (decayMs / 1000)) * Math.sin(2 * Math.PI * freq * t);
  }
  // The loudest sample of this burst is in its first cycle.
  let best = i0, bv = -1;
  for (let i = i0; i < i0 + Math.round(sr / freq) + 2 && i < samples.length; i++) if (Math.abs(samples[i]) > bv) { bv = Math.abs(samples[i]); best = i; }
  return best;
}

/**
 * A take at the typer's own pace: START at preSilenceMs, then presses
 * `paceMs` apart (+- jitter), recording ends postSilenceMs after the last one.
 * @returns {{samples, sr, settings, presses:{code,pressMs,releaseMs}[], truePeaks:number[], latencyMs, wallMs}}
 */
export function makeTake({
  settings = { presses: 5, preSilenceMs: 3000, postSilenceMs: 1000 },
  sr = 48000, code = 'KeyA', latencyMs = 25, noise = 0.001, amp = 0.3, seed = 7,
  paceMs = 900, jitterMs = 150, firstPressMs = null, releaseAfterMs = 90, releaseAmp = 0.12, count = null,
} = {}) {
  const r = rng(seed);
  const k = count ?? settings.presses;
  const times = [];
  let t = firstPressMs ?? settings.preSilenceMs + 400;
  for (let i = 0; i < k; i++) { times.push(t); t += paceMs + (r() * 2 - 1) * jitterMs; }
  const lenMs = times[times.length - 1] + settings.postSilenceMs;
  const n = Math.round((lenMs * sr) / 1000);
  const samples = new Float32Array(n);
  for (let i = 0; i < n; i++) samples[i] = (r() * 2 - 1) * noise;
  const presses = [], truePeaks = [];
  for (const pressMs of times) {
    const soundMs = pressMs + latencyMs + (r() * 2 - 1) * 2;
    truePeaks.push(burst(samples, sr, soundMs, amp));
    if (releaseAmp) burst(samples, sr, soundMs + releaseAfterMs, releaseAmp, 2000, 3);
    presses.push({ code, pressMs, releaseMs: pressMs + releaseAfterMs });
  }
  return { samples, sr, settings, presses, truePeaks, latencyMs, wallMs: (n * 1000) / sr };
}
