// Cutting a take into single-keystroke clips (Requirements: "Cutting into clips").
//
// 1. For every logged press, find the first clear rise in sound near it; the
//    median press-to-sound delay is the take's delay.
// 2. For each logged press, shift by that delay and take the loudest point
//    within +-40 ms.
// 3. Resample to 22,000 Hz, 16-bit, keep 5,000 samples before and 4,000 after.
// 4. Exactly one clip per logged press, never one from sound alone.
// 5. Unclear peak, no sound or distortion -> clip status "review" (the take
//    is still kept: the typer never repeats a key for these).
// 6. No normalisation, denoising or trimming.

import { QUALITY, CLIP } from './protocol.js';
import { median, percentileAbs, rms, toDb, resampleRange } from './dsp.js';
import { encodeWav } from './wav.js';
import { clipFileName } from './names.js';

const msToIdx = (ms, sr) => Math.round((ms * sr) / 1000);
const idxToMs = (i, sr) => (i * 1000) / sr;

export function backgroundStats(samples, sr, firstPressMs, q = QUALITY) {
  let a = msToIdx(q.backgroundSkipMs, sr);
  let b = Math.min(samples.length, msToIdx(firstPressMs - q.backgroundGuardMs, sr));
  if (b - a < sr * 0.1) { a = 0; b = Math.min(samples.length, Math.max(b, Math.round(sr * 0.1))); }
  const r = rms(samples, a, b);
  return { rms: r, db: toDb(r), ref: percentileAbs(samples, a, b, 0.999), startIdx: a, endIdx: b };
}

/**
 * @param {Float32Array} samples raw take (mono)
 * @param {number} sr sample rate
 * @param {number[]} pressMs logged press times (ms from start of the recording)
 */
export function analyzeTake(samples, sr, pressMs, q = QUALITY) {
  const failures = [], warnings = [];
  if (!pressMs.length) return { failures: ['No presses logged.'], warnings, presses: [], delayMs: NaN, background: null };

  const bg = backgroundStats(samples, sr, pressMs[0], q);
  // Background for each press: the quieter of the countdown and the moment
  // just before that press, so one noise burst (a voice, a door) does not
  // hide every press of the take.
  const refs = pressMs.map((p) => {
    const s = Math.max(0, msToIdx(p - q.localBackgroundFromMs, sr));
    const e = Math.max(0, msToIdx(p - q.localBackgroundToMs, sr));
    const local = e - s >= sr * 0.1 ? percentileAbs(samples, s, e, 0.999) : Infinity;
    return Math.max(Math.min(bg.ref, local), 1e-6);
  });
  const soundLevels = refs.map((r) => r * 10 ** (q.noSoundDb / 20));

  // Step 1: delay from each logged press to the first clear rise.
  const onsets = pressMs.map((p, k) => {
    const s = Math.max(0, msToIdx(p - q.onsetBeforeMs, sr));
    const e = Math.min(samples.length, msToIdx(p + q.onsetAfterMs, sr));
    let winMax = 0;
    for (let i = s; i < e; i++) winMax = Math.max(winMax, Math.abs(samples[i]));
    if (winMax < soundLevels[k]) return null;
    const thr = refs[k] + q.onsetFraction * (winMax - refs[k]);
    for (let i = s; i < e; i++) if (Math.abs(samples[i]) >= thr) return idxToMs(i, sr);
    return null;
  });
  const delays = onsets.map((o, i) => (o === null ? null : o - pressMs[i])).filter((d) => d !== null);
  // No sound near any press: cut at the logged times; every clip gets "review".
  if (!delays.length) warnings.push('no press sound found in the take');
  const delayMs = delays.length ? median(delays) : 0;

  // Step 2: loudest point within +-40 ms of each corrected press.
  const half = msToIdx(q.peakSearchMs, sr);
  const sep = msToIdx(q.unclearSeparationMs, sr);
  const edge = Math.max(1, msToIdx(1, sr));
  const presses = pressMs.map((p, k) => {
    const c = msToIdx(p + delayMs, sr);
    const s = Math.max(0, c - half), e = Math.min(samples.length - 1, c + half);
    let m = s, mv = -1;
    for (let i = s; i <= e; i++) { const a = Math.abs(samples[i]); if (a > mv) { mv = a; m = i; } }
    let second = 0;
    for (let i = s; i <= e; i++) if (Math.abs(i - m) > sep) second = Math.max(second, Math.abs(samples[i]));
    const reasons = [];
    if (mv < soundLevels[k]) reasons.push('no sound');
    if (m - s < edge || e - m < edge) reasons.push('peak at search edge');
    if (second >= q.unclearRatio * mv) reasons.push('two similar peaks');
    const peakDb = toDb(mv) - toDb(refs[k]);
    return {
      pressNumber: k + 1, pressMs: p, onsetMs: onsets[k], peakIndex: m, peakMs: idxToMs(m, sr),
      peakDb, status: reasons.length ? 'review' : 'ok', reasons,
    };
  });

  presses.forEach((p) => {
    if (p.reasons.includes('no sound')) { if (delays.length) warnings.push(`no sound for press ${p.pressNumber}`); }
    else if (p.peakDb < q.weakPressDb) warnings.push(`weak press ${p.pressNumber} (${p.peakDb.toFixed(1)} dB)`);
  });
  return { failures, warnings, presses, delayMs, background: bg, onsets };
}

// Step 3: 9,000-sample clips at 22 kHz around each peak.
export function cutClips(samples, sr, presses) {
  return presses.map((p) => {
    const center = Math.round((p.peakIndex * CLIP.sampleRate) / sr);
    const start = center - CLIP.before;
    const out = resampleRange(samples, sr, CLIP.sampleRate, start, CLIP.length);
    const firstIn = 0, lastIn = Math.floor(((samples.length - 1) * CLIP.sampleRate) / sr);
    const padded = start < firstIn || start + CLIP.length - 1 > lastIn;
    // Distortion: a sample at the clip level in the part of the take the clip covers.
    const a = Math.max(0, Math.floor((start * sr) / CLIP.sampleRate));
    const b = Math.min(samples.length, Math.ceil(((start + CLIP.length) * sr) / CLIP.sampleRate));
    let distorted = false;
    for (let i = a; i < b; i++) if (Math.abs(samples[i]) >= QUALITY.clipLevel) { distorted = true; break; }
    return { pressNumber: p.pressNumber, samples: out, padded, distorted };
  });
}

// Analysis + clips + WAV bytes. Used for new takes and for recreating clips
// from a saved recording, so both give identical files.
export function cutTake(samples, sr, pressMs, label, q = QUALITY) {
  const analysis = analyzeTake(samples, sr, pressMs, q);
  if (analysis.failures.length) return { analysis, clips: [] };
  const clips = cutClips(samples, sr, analysis.presses).map((c, i) => {
    const p = analysis.presses[i];
    if (c.padded) { p.status = 'review'; p.reasons.push('clip runs past the recording'); }
    if (c.distorted) { p.status = 'review'; p.reasons.push('distortion'); }
    return {
      number: c.pressNumber,
      name: clipFileName(label, c.pressNumber),
      status: p.status,
      bytes: encodeWav(c.samples, CLIP.sampleRate, CLIP.bitDepth),
    };
  });
  return { analysis, clips };
}
