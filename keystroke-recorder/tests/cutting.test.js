import { test, assert } from './harness.js';
import { analyzeTake, cutTake } from '../js/cutting.js';
import { resampleRange } from '../js/dsp.js';
import { decodeWav, encodeWav, quantize } from '../js/wav.js';
import { CLIP } from '../js/protocol.js';
import { makeTake, burst } from './synth.js';

const argmaxAbs = (x) => { let m = 0; for (let i = 1; i < x.length; i++) if (Math.abs(x[i]) > Math.abs(x[m])) m = i; return m; };

test('wav: 24-bit and 16-bit round trip; quantize matches what is decoded', () => {
  const x = new Float32Array(1000).map((_, i) => Math.sin(i / 7) * 0.8);
  for (const bits of [16, 24]) {
    const d = decodeWav(encodeWav(x, 48000, bits));
    assert.equal(d.sampleRate, 48000);
    assert.equal(d.bitDepth, bits);
    assert.equal(d.samples.length, 1000);
    const q = quantize(x, bits);
    for (let i = 0; i < x.length; i++) if (q[i] !== d.samples[i]) throw new Error(`sample ${i} differs at ${bits} bit`);
  }
  const bytes = encodeWav(x, 48000, 24);
  assert.equal(bytes.length, 44 + 3000);
});

test('resampling 48 kHz -> 22 kHz keeps a 1 kHz tone', () => {
  const sr = 48000, n = 48000;
  const x = new Float32Array(n).map((_, i) => 0.5 * Math.sin((2 * Math.PI * 1000 * i) / sr));
  const y = resampleRange(x, sr, 22000, 1000, 5000);
  let maxErr = 0;
  for (let j = 0; j < y.length; j++) {
    const ideal = 0.5 * Math.sin((2 * Math.PI * 1000 * (1000 + j)) / 22000);
    maxErr = Math.max(maxErr, Math.abs(y[j] - ideal));
  }
  assert.ok(maxErr < 2e-3, `max error ${maxErr}`);
});

test('resampling removes content above the new Nyquist frequency (no aliasing)', () => {
  const sr = 48000;
  const x = new Float32Array(48000).map((_, i) => 0.5 * Math.sin((2 * Math.PI * 15000 * i) / sr));
  const y = resampleRange(x, sr, 22000, 1000, 5000);
  let peak = 0;
  for (const v of y) peak = Math.max(peak, Math.abs(v));
  assert.ok(peak < 0.01, `15 kHz leaked with amplitude ${peak}`);
});

test('cutting: median delay is found and every clip is centred on its press peak', () => {
  const t = makeTake({ latencyMs: 25 });
  const samples = quantize(t.samples, 24);
  const { analysis, clips } = cutTake(samples, t.sr, t.presses.map((p) => p.pressMs), 'a');
  assert.deepEqual(analysis.failures, []);
  assert.near(analysis.delayMs, 25, 3, 'median delay');
  assert.equal(clips.length, t.presses.length, 'one clip per logged press');
  analysis.presses.forEach((p, i) => {
    assert.near(p.peakIndex, t.truePeaks[i], 3, `peak of press ${i + 1}`);
    assert.equal(p.status, 'ok');
  });
  clips.forEach((c, i) => {
    assert.equal(c.name, `a_${i + 1}.wav`);
    const d = decodeWav(c.bytes);
    assert.equal(d.sampleRate, 22000);
    assert.equal(d.bitDepth, 16);
    assert.equal(d.samples.length, 9000, 'clip length');
    assert.near(argmaxAbs(d.samples), CLIP.before, 3, 'clip peak at sample 5000');
  });
});

test('cutting: no two clips come from the same press', () => {
  const t = makeTake({ settings: { presses: 15, preSilenceMs: 3000, postSilenceMs: 1000 }, paceMs: 500, jitterMs: 50 });
  const { analysis, clips } = cutTake(t.samples, t.sr, t.presses.map((p) => p.pressMs), 'space');
  assert.equal(clips.length, 15);
  const peaks = analysis.presses.map((p) => p.peakIndex);
  assert.equal(new Set(peaks).size, 15);
  for (let i = 1; i < peaks.length; i++) assert.ok(peaks[i] - peaks[i - 1] > t.sr * 0.4, 'peaks at least 0.4 s apart');
  analysis.presses.forEach((p, i) => assert.near(p.peakIndex, t.truePeaks[i], 3, `press ${i + 1}`));
});

test('cutting: the louder release sound outside +-40 ms is not picked', () => {
  const t = makeTake({ releaseAfterMs: 70, releaseAmp: 0.6, amp: 0.3 });
  const { analysis } = cutTake(t.samples, t.sr, t.presses.map((p) => p.pressMs), 'a');
  analysis.presses.forEach((p, i) => assert.near(p.peakIndex, t.truePeaks[i], 3, `press ${i + 1}`));
});

test('cutting: a press-to-sound delay that changes between takes is followed', () => {
  for (const latency of [-30, 0, 60]) {
    const t = makeTake({ latencyMs: latency, seed: 11 });
    const analysis = analyzeTake(t.samples, t.sr, t.presses.map((p) => p.pressMs));
    assert.deepEqual(analysis.failures, []);
    assert.near(analysis.delayMs, latency, 3, `latency ${latency}`);
    analysis.presses.forEach((p, i) => assert.near(p.peakIndex, t.truePeaks[i], 3, `latency ${latency}, press ${i + 1}`));
  }
});

test('cutting: an unclear peak marks the clip for review instead of guessing', () => {
  const t = makeTake({ releaseAmp: 0 });
  burst(t.samples, t.sr, t.presses[2].pressMs + 25 + 20, 0.3); // second, equally loud burst 20 ms later
  const { analysis, clips } = cutTake(t.samples, t.sr, t.presses.map((p) => p.pressMs), 'a');
  assert.equal(clips.length, t.presses.length);
  assert.equal(analysis.presses[2].status, 'review');
  assert.equal(clips[2].status, 'review');
  assert.equal(analysis.presses[0].status, 'ok');
});

test('cutting: no sound at all warns and marks every clip for review; a weak press only warns', () => {
  const silent = makeTake({ amp: 0, releaseAmp: 0 });
  const a = analyzeTake(silent.samples, silent.sr, silent.presses.map((p) => p.pressMs));
  assert.deepEqual(a.failures, []);
  assert.ok(a.warnings.some((x) => /no press sound found/.test(x)), JSON.stringify(a.warnings));
  assert.ok(a.presses.every((p) => p.status === 'review'));
  assert.equal(cutTake(silent.samples, silent.sr, silent.presses.map((p) => p.pressMs), 'a').clips.length, 5);

  // Press 4 is quiet: about 6 dB above the background noise (0.001).
  const w = makeTake({ releaseAmp: 0, amp: 0 });
  w.presses.forEach((p, i) => burst(w.samples, w.sr, p.pressMs + 25, i === 3 ? 0.002 : 0.3));
  const b = analyzeTake(w.samples, w.sr, w.presses.map((p) => p.pressMs));
  assert.deepEqual(b.failures, []);
  assert.ok(b.warnings.some((x) => /weak press 4/.test(x)), JSON.stringify(b.warnings));
  assert.ok(!b.warnings.some((x) => /weak press 1/.test(x)));
});

test('cutting: a loud noise during the countdown does not hide the presses (noisy room)', () => {
  const t = makeTake({ releaseAmp: 0, amp: 0.05 });
  burst(t.samples, t.sr, 1200, 0.4, 500, 60); // a bang in the countdown, 18 dB louder than the presses
  const a = analyzeTake(t.samples, t.sr, t.presses.map((p) => p.pressMs));
  assert.deepEqual(a.failures, []);
  a.presses.forEach((p, i) => assert.near(p.peakIndex, t.truePeaks[i], 3, `press ${i + 1}`));
});

test('cutting: presses louder than steady room noise are found; a press lost in the noise is marked for review', () => {
  const noisy = makeTake({ releaseAmp: 0, noise: 0.02, amp: 0.2 });
  const n = analyzeTake(noisy.samples, noisy.sr, noisy.presses.map((p) => p.pressMs));
  assert.deepEqual(n.failures, []);
  assert.ok(n.presses.every((p) => p.status === 'ok'));
  const one = makeTake({ releaseAmp: 0, noise: 0.02, amp: 0 });
  one.presses.forEach((p, i) => { if (i !== 2) burst(one.samples, one.sr, p.pressMs + 25, 0.3); });
  const o = analyzeTake(one.samples, one.sr, one.presses.map((p) => p.pressMs));
  assert.deepEqual(o.failures, []);
  assert.equal(o.presses[2].status, 'review');
  assert.ok(o.warnings.some((x) => /no sound for press 3/.test(x)), JSON.stringify(o.warnings));
});

test('cutting: a clip that runs past the end of the recording is padded and marked for review', () => {
  const t = makeTake({ releaseAmp: 0 });
  const end = (t.samples.length / t.sr) * 1000;
  const presses = t.presses.map((p) => p.pressMs);
  burst(t.samples, t.sr, end - 60, 0.3);
  presses[4] = end - 85; // logged press 4 is 60 ms before the end, its sound 25 ms later
  const { clips } = cutTake(t.samples, t.sr, presses, 'a');
  assert.equal(decodeWav(clips[4].bytes).samples.length, 9000);
  assert.equal(clips[4].status, 'review');
});

test('cutting: never normalises: clip level follows the recording level', () => {
  const loud = makeTake({ amp: 0.4, releaseAmp: 0 });
  const quiet = makeTake({ amp: 0.1, releaseAmp: 0 });
  const peak = (t) => {
    const { clips } = cutTake(t.samples, t.sr, t.presses.map((p) => p.pressMs), 'a');
    const d = decodeWav(clips[0].bytes).samples;
    return Math.abs(d[argmaxAbs(d)]);
  };
  assert.near(peak(loud) / peak(quiet), 4, 0.4);
});
