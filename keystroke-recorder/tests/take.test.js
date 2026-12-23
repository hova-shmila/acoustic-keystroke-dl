import { test, assert } from './harness.js';
import { TakeKeyLog } from '../js/keylog.js';
import { evaluateTake } from '../js/take.js';
import { DEFAULT_SETTINGS, QUALITY, validateSettings, maxTakeMs, estimatedTakeMs } from '../js/protocol.js';
import { makeTake } from './synth.js';

const S5 = { presses: 5, preSilenceMs: 3000, postSilenceMs: 1000 };
const newLog = (s = S5, code = 'KeyA') => new TakeKeyLog({
  targetCode: code, planned: s.presses, startMs: s.preSilenceMs,
  earlyToleranceMs: QUALITY.earlyToleranceMs, idleTimeoutMs: QUALITY.idleTimeoutMs,
});
const press = (log, ms, code = 'KeyA', holdMs = 80) => {
  const r = log.handle({ type: 'keydown', code, audioMs: ms });
  log.handle({ type: 'keyup', code, audioMs: ms + holdMs });
  return r;
};
// Presses at an uneven own pace after START.
const ownPace = (n, start = 3000) => Array.from({ length: n }, (_, i) => start + 350 + i * 700 + (i % 3) * 120);

test('protocol: 3 s countdown, own pace, settings limits', () => {
  assert.equal(DEFAULT_SETTINGS.presses, 15);
  assert.equal(DEFAULT_SETTINGS.preSilenceMs, 3000);
  assert.equal(DEFAULT_SETTINGS.postSilenceMs, 1000);
  assert.equal(estimatedTakeMs(DEFAULT_SETTINGS), 19000);
  assert.ok(maxTakeMs(DEFAULT_SETTINGS) > DEFAULT_SETTINGS.preSilenceMs + 15 * QUALITY.idleTimeoutMs);
  assert.ok(validateSettings(DEFAULT_SETTINGS).ok);
  assert.ok(!validateSettings({ ...DEFAULT_SETTINGS, presses: 4 }).ok);
  assert.ok(!validateSettings({ ...DEFAULT_SETTINGS, presses: 51 }).ok);
  assert.ok(!validateSettings({ ...DEFAULT_SETTINGS, preSilenceMs: 1900 }).ok);
  assert.ok(!validateSettings({ ...DEFAULT_SETTINGS, postSilenceMs: 900 }).ok);
});

test('key log: presses at the typer\'s own pace are counted and complete the take', () => {
  const log = newLog();
  const times = ownPace(5);
  times.forEach((t, i) => { assert.equal(press(log, t), null); assert.equal(log.count, i + 1); });
  assert.ok(log.complete);
  assert.equal(log.lastPressMs, times[4]);
  assert.equal(log.presses[0].releaseMs - log.presses[0].pressMs, 80);
});

test('key log: fast and slow presses are both fine', () => {
  const fast = newLog();
  [3100, 3400, 3700, 4000, 4300].forEach((t) => assert.equal(press(fast, t), null));
  assert.ok(fast.complete);
  const slow = newLog();
  [5000, 12000, 19000, 26000, 33000].forEach((t) => { assert.equal(slow.check(t - 1), null); assert.equal(press(slow, t), null); });
  assert.ok(slow.complete);
});

test('key log: a wrong key fails at once', () => {
  const log = newLog();
  press(log, 3300);
  assert.match(press(log, 3900, 'KeyS'), /Wrong key/);
  assert.ok(!log.complete);
});

test('key log: an extra press fails; too few presses fail after the pause limit', () => {
  const s = { ...DEFAULT_SETTINGS };
  const times = ownPace(15);
  const more = newLog(s);
  times.forEach((t) => press(more, t));
  assert.ok(more.complete);
  assert.equal(more.check(times[14] + 60000), null, 'no pause failure once complete');
  assert.match(press(more, times[14] + 300), /Too many presses/);

  const fewer = newLog(s);
  times.slice(0, 14).forEach((t) => press(fewer, t));
  assert.equal(fewer.check(times[13] + QUALITY.idleTimeoutMs - 1), null);
  assert.match(fewer.check(times[13] + QUALITY.idleTimeoutMs + 1), /No press for 10 s \(14 of 15 pressed\)/);
});

test('key log: no press at all after START fails after the pause limit', () => {
  const log = newLog();
  assert.equal(log.check(3000 + QUALITY.idleTimeoutMs), null);
  assert.match(log.check(3000 + QUALITY.idleTimeoutMs + 1), /No press for 10 s \(0 of 5 pressed\)/);
});

test('key log: pressing during the countdown fails; just before START is accepted', () => {
  const early = newLog();
  assert.match(press(early, 3000 - 501), /before START/);
  const ok = newLog();
  assert.equal(press(ok, 3000 - 400), null);
  assert.equal(ok.count, 1);
});

test('key log: auto-repeat is ignored', () => {
  const log = newLog();
  log.handle({ type: 'keydown', code: 'KeyA', audioMs: 3200 });
  log.handle({ type: 'keydown', code: 'KeyA', audioMs: 3500, repeat: true });
  log.handle({ type: 'keydown', code: 'KeyA', audioMs: 3530, repeat: true });
  log.handle({ type: 'keyup', code: 'KeyA', audioMs: 3600 });
  assert.equal(log.count, 1);
  assert.equal(log.presses[0].releaseMs, 3600);
  assert.equal(log.longHolds(180).length, 1);
});

test('key log: Caps Lock key-down and key-up each count as one press, release left empty', () => {
  const log = newLog(S5, 'CapsLock');
  ownPace(5).forEach((t, i) => assert.equal(log.handle({ type: i % 2 ? 'keyup' : 'keydown', code: 'CapsLock', audioMs: t }), null));
  assert.ok(log.complete);
  assert.ok(log.presses.every((p) => p.releaseMs === null));
});

test('key log: a key held before the take started does not count when released', () => {
  const log = newLog();
  log.handle({ type: 'keyup', code: 'KeyA', audioMs: 100 });
  assert.equal(log.count, 0);
  assert.equal(log.failure, null);
});

const evalArgs = (t, extra = {}) => ({
  label: 'a', code: 'KeyA', takeNumber: 1, startTime: 'x', settings: t.settings, sampleRate: t.sr,
  samples: t.samples, presses: t.presses, keyFailure: null, droppedFrames: 0, wallMs: t.wallMs, usualBgDb: null, ...extra,
});

test('take: a good own-pace take is accepted with one 9000-sample clip per press', () => {
  const t = makeTake({ settings: S5 });
  const r = evaluateTake(evalArgs(t));
  assert.equal(r.status, 'accepted', r.failReason);
  assert.equal(r.clips.length, 5);
  assert.equal(r.pressRows.length, 5);
  assert.equal(r.pressRows[0].clip_filename, 'a_1.wav');
  assert.equal(r.pressRows[0].gap_ms, '400.00', 'press 1: time since START');
  assert.equal(r.pressRows[1].gap_ms, (t.presses[1].pressMs - t.presses[0].pressMs).toFixed(2));
  assert.ok(r.rawBytes.length === 44 + 3 * t.samples.length);
  assert.deepEqual(r.warnings, []);
});

test('take: 14 or 16 presses, or one wrong key, are rejected every time', () => {
  const t = makeTake({ settings: S5 });
  assert.equal(evaluateTake(evalArgs(t, { presses: t.presses.slice(0, 4) })).status, 'failed');
  const extra = [...t.presses, { ...t.presses[4], pressMs: t.presses[4].pressMs + 400 }];
  assert.equal(evaluateTake(evalArgs(t, { presses: extra })).status, 'failed');
  const wrong = t.presses.map((p, i) => (i === 2 ? { ...p, code: 'KeyS' } : p));
  const w = evaluateTake(evalArgs(t, { presses: wrong }));
  assert.equal(w.status, 'failed');
  assert.equal(w.clips.length, 0);
  assert.equal(w.pressRows[2].clip_status, 'wrong key KeyS');
});

test('take: distortion, dropped audio, a recording that ended early and interrupted audio fail', () => {
  const t = makeTake({ settings: S5 });
  const loud = t.samples.slice(); loud[100000] = 0.995;
  assert.match(evaluateTake(evalArgs(t, { samples: loud })).failReason, /Distortion/);
  assert.match(evaluateTake(evalArgs(t, { droppedFrames: 128 })).failReason, /Audio dropped/);
  const short = t.samples.slice(0, t.samples.length - 9600);
  assert.match(evaluateTake(evalArgs(t, { samples: short, wallMs: (short.length * 1000) / t.sr })).failReason, /too early/);
  assert.match(evaluateTake(evalArgs(t, { wallMs: t.wallMs + 400 })).failReason, /interrupted/);
  assert.equal(evaluateTake(evalArgs(t, { wallMs: t.wallMs + 40 })).status, 'accepted');
});

test('take: long hold, loud background and presses closer than one clip are warnings, not failures', () => {
  const t = makeTake({ settings: S5 });
  const presses = t.presses.map((p, i) => (i === 1 ? { ...p, releaseMs: p.pressMs + 250 } : p));
  const r = evaluateTake(evalArgs(t, { presses, usualBgDb: -90 }));
  assert.equal(r.status, 'accepted', r.failReason);
  assert.ok(r.warnings.some((w) => /long hold on press 2/.test(w)), r.warnings.join());
  assert.ok(r.warnings.some((w) => /background/.test(w)), r.warnings.join());

  const fast = makeTake({ settings: S5, paceMs: 300, jitterMs: 0, releaseAmp: 0 });
  const f = evaluateTake(evalArgs(fast));
  assert.equal(f.status, 'accepted', f.failReason);
  assert.ok(f.warnings.some((w) => /presses 1 and 2 only 300 ms apart/.test(w)), f.warnings.join());
  assert.equal(f.clips.length, 5);
});
