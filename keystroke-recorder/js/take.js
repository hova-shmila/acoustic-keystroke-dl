// Quality checks for a finished (or stopped) take, and the records to save.

import { QUALITY, RAW_FORMAT } from './protocol.js';
import { quantize, encodeWav } from './wav.js';
import { maxAbs } from './dsp.js';
import { cutTake, backgroundStats } from './cutting.js';

const ms2 = (x) => (x === null || x === undefined || !Number.isFinite(x) ? '' : x.toFixed(2));

/**
 * @param {object} t
 * @param {Float32Array} t.samples recorded audio
 * @param {{code:string, pressMs:number, releaseMs:number|null}[]} t.presses key log
 * @param {string|null} t.keyFailure reason the key log failed the take
 * @param {number} t.droppedFrames frames the audio thread reported missing
 * @param {number|null} t.wallMs elapsed wall-clock time of the recording (drop-out check)
 * @param {boolean} [t.audioClock] key times were read on the audio clock
 * @param {number|null} t.usualBgDb typer's usual background level
 */
export function evaluateTake(t, q = QUALITY) {
  const { label, code, settings, sampleRate: sr } = t;
  const n = settings.presses;
  const startMs = settings.preSilenceMs; // START is shown here
  const samples = quantize(t.samples, RAW_FORMAT.bitDepth); // exactly what the WAV holds
  const failures = [], warnings = [];

  if (t.keyFailure) failures.push(t.keyFailure);
  else if (t.presses.length !== n) failures.push(`Press count was ${t.presses.length}, expected ${n}.`);
  else if (t.presses.some((p) => p.code !== code)) failures.push('Wrong key pressed.');

  // The typer never repeats a key for a quality problem: everything below is
  // a warning (takes.csv) and doubtful clips get status "review"
  // (presses.csv). Only the cases above fail: the take did not finish.
  warnings.push(...(t.keyWarnings ?? []));
  if (!failures.length) {
    // The recording stops postSilenceMs (counted in samples) after the last press.
    const lenMs = (samples.length * 1000) / sr;
    const lastPress = t.presses[t.presses.length - 1].pressMs;
    if (t.droppedFrames > 0) warnings.push(`audio dropped (${t.droppedFrames} samples missing)`);
    if (lenMs < lastPress + settings.postSilenceMs - q.lengthToleranceMs) {
      warnings.push(`recording ended ${((lastPress + settings.postSilenceMs - lenMs) / 1000).toFixed(2)} s early`);
    }
    if (t.wallMs !== null && t.wallMs !== undefined && Math.abs(lenMs - t.wallMs) > q.lengthToleranceMs) {
      // Key times read on the audio clock stay matched to the sound even if
      // that clock ran slower or faster than the computer's clock; the clip
      // checks still mark a press whose sound is not where expected.
      const diff = (Math.abs(lenMs - t.wallMs) / 1000).toFixed(2);
      warnings.push(t.audioClock ? `audio clock and computer clock differ by ${diff} s`
        : `audio length differs from elapsed time by ${diff} s (key times may not match the sound)`);
    }
  }
  const peak = maxAbs(samples);
  if (peak >= q.clipLevel) warnings.push(`distortion: the sound reached ${(peak * 100).toFixed(1)}% of maximum level`);

  let cut = null;
  if (!failures.length) {
    cut = cutTake(samples, sr, t.presses.map((p) => p.pressMs), label, q);
    failures.push(...cut.analysis.failures);
    warnings.push(...cut.analysis.warnings);
  }

  for (let i = 1; i < t.presses.length; i++) {
    const gap = t.presses[i].pressMs - t.presses[i - 1].pressMs;
    if (gap < q.minGapMs) warnings.push(`presses ${i} and ${i + 1} only ${Math.round(gap)} ms apart (clips overlap)`);
  }
  for (const [i, p] of t.presses.entries()) {
    if (p.releaseMs !== null && p.releaseMs !== undefined && p.releaseMs - p.pressMs > q.longHoldMs) {
      warnings.push(`long hold on press ${i + 1} (${Math.round(p.releaseMs - p.pressMs)} ms)`);
    }
  }

  const bg = cut?.analysis.background
    ?? backgroundStats(samples, sr, t.presses[0]?.pressMs ?? settings.preSilenceMs, q);
  if (t.usualBgDb !== null && t.usualBgDb !== undefined && bg.db - t.usualBgDb > q.backgroundWarnDb) {
    warnings.push(`background ${(bg.db - t.usualBgDb).toFixed(1)} dB louder than usual`);
  }

  const status = failures.length ? 'failed' : 'accepted';
  const clips = status === 'accepted' ? cut.clips : [];
  const pressRows = t.presses.map((p, i) => {
    const a = status === 'accepted' ? cut.analysis.presses[i] : null;
    return {
      press_number: i + 1,
      gap_ms: ms2(p.pressMs - (i ? t.presses[i - 1].pressMs : startMs)), // press 1: time since START
      press_ms: ms2(p.pressMs),
      release_ms: ms2(p.releaseMs),
      peak_ms: a ? ms2(a.peakMs) : '',
      clip_filename: a ? clips[i].name : '',
      clip_status: a ? clips[i].status : (p.code !== code ? `wrong key ${p.code}` : ''),
    };
  });

  return {
    label, code, takeNumber: t.takeNumber, startTime: t.startTime, status,
    failReason: failures.join(' '), warnings, backgroundDb: bg.db,
    sampleRate: sr, rawBytes: encodeWav(samples, sr, RAW_FORMAT.bitDepth),
    pressRows, clips, delayMs: cut?.analysis.delayMs ?? null,
    reviewClips: clips.filter((c) => c.status !== 'ok').length,
  };
}
