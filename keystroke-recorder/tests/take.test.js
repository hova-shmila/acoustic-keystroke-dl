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

test('protocol: 2 s countdown, own pace, 0.5 s after the last press, settings limits', () => {
  assert.equal(DEFAULT_SETTINGS.presses, 15);
  assert.equal(DEFAULT_SETTINGS.preSilenceMs, 2000);
  assert.equal(DEFAULT_SETTINGS.postSilenceMs, 500);
  assert.equal(estimatedTakeMs(DEFAULT_SETTINGS), 17500);
  assert.ok(maxTakeMs(DEFAULT_SETTINGS) > DEFAULT_SETTINGS.preSilenceMs + 15 * QUALITY.idleTimeoutMs);
  assert.ok(validateSettings(DEFAULT_SETTINGS).ok);
  assert.ok(!validateSettings({ ...DEFAULT_SETTINGS, presses: 4 }).ok);
  assert.ok(!validateSettings({ ...DEFAULT_SETTINGS, presses: 51 }).ok);
  assert.ok(!validateSettings({ ...DEFAULT_SETTINGS, preSilenceMs: 1900 }).ok);
  assert.ok(!validateSettings({ ...DEFAULT_SETTINGS, postSilenceMs: 400 }).ok);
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

test('key log: a wrong key is ignored and noted; the take goes on', () => {
  const log = newLog();
  press(log, 3300);
  assert.equal(press(log, 3900, 'KeyS'), null);
  assert.equal(log.count, 1);
  assert.equal(log.failure, null);
  ownPace(4, 4000).forEach((t) => press(log, t));
  assert.ok(log.complete);
  assert.deepEqual(log.ignored.map((x) => x.reason), ['wrong key']);
  assert.match(log.ignoredWarnings()[0], /wrong key ignored \(KeyS at 3\.90 s\)/);
  // The release of the wrong key does not end a counted press.
  assert.equal(log.presses[0].releaseMs, 3380);
});

test('key log: an extra press is ignored; a long pause shows a reminder and never fails', () => {
  const s = { ...DEFAULT_SETTINGS };
  const times = ownPace(15);
  const more = newLog(s);
  times.forEach((t) => press(more, t));
  assert.ok(more.complete);
  assert.equal(press(more, times[14] + 300), null);
  assert.ok(more.complete);
  assert.equal(more.count, 15);
  assert.deepEqual(more.ignored.map((x) => x.reason), ['extra press']);

  const fewer = newLog(s);
  times.slice(0, 14).forEach((t) => press(fewer, t));
  assert.equal(fewer.check(times[13] + QUALITY.idleTimeoutMs - 1), null);
  assert.ok(!fewer.idle);
  assert.equal(fewer.check(times[13] + QUALITY.idleTimeoutMs + 1), null);
  assert.ok(fewer.idle, 'reminder after the pause limit');
  assert.equal(fewer.failure, null);
  press(fewer, times[13] + 30000);
  fewer.check(times[13] + 30001);
  assert.ok(fewer.complete);
  assert.ok(!fewer.idle);
});

test('key log: no press at all after START only shows a reminder', () => {
  const log = newLog();
  assert.equal(log.check(3000 + QUALITY.idleTimeoutMs + 1), null);
  assert.ok(log.idle);
  assert.equal(log.failure, null);
});

test('key log: a press during the countdown is ignored; just before START counts', () => {
  const early = newLog();
  assert.equal(press(early, 3000 - 501), null);
  assert.equal(early.count, 0);
  assert.deepEqual(early.ignored.map((x) => x.reason), ['before START']);
  const ok = newLog();
  assert.equal(press(ok, 3000 - 400), null);
  assert.equal(ok.count, 1);
});

test('key log: only fail() ends a take (window lost focus, microphone lost)', () => {
  const log = newLog();
  press(log, 3300);
  assert.match(log.fail('The window lost focus.'), /focus/);
  assert.ok(!log.complete);
  assert.match(log.handle({ type: 'keydown', code: 'KeyA', audioMs: 3900 }), /focus/);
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

test('take: a press log that does not match the plan is not saved (the key log never makes one)', () => {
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

test('take: distortion, dropped audio, an early end and a clock difference only warn; the take is kept', () => {
  const t = makeTake({ settings: S5 });
  const warned = (extra, re) => {
    const r = evaluateTake(evalArgs(t, extra));
    assert.equal(r.status, 'accepted', r.failReason);
    assert.equal(r.clips.length, 5);
    assert.ok(r.warnings.some((w) => re.test(w)), r.warnings.join());
    return r;
  };
  const loud = t.samples.slice();
  const p3 = t.truePeaks[2]; // sample index of press 3's peak
  loud[p3 + 200] = 0.995;
  const d = warned({ samples: loud }, /distortion/);
  assert.equal(d.clips[2].status, 'review', 'the distorted clip is marked for review');
  assert.equal(d.clips[0].status, 'ok');
  warned({ droppedFrames: 128 }, /audio dropped/);
  const short = t.samples.slice(0, t.samples.length - 9600);
  warned({ samples: short, wallMs: (short.length * 1000) / t.sr }, /ended 0\.20 s early/);
  warned({ wallMs: t.wallMs + 400, audioClock: true }, /audio clock and computer clock differ by 0\.40 s/);
  warned({ wallMs: t.wallMs + 400 }, /key times may not match/);
  assert.deepEqual(evaluateTake(evalArgs(t, { wallMs: t.wallMs + 40 })).warnings, []);
});

test('take: ignored presses from the key log are kept as warnings', () => {
  const t = makeTake({ settings: S5 });
  const r = evaluateTake(evalArgs(t, { keyWarnings: ['wrong key ignored (KeyS at 3.90 s)'] }));
  assert.equal(r.status, 'accepted');
  assert.deepEqual(r.warnings, ['wrong key ignored (KeyS at 3.90 s)']);
});

test('take: only a take that did not finish fails (window lost focus)', () => {
  const t = makeTake({ settings: S5 });
  const r = evaluateTake(evalArgs(t, { keyFailure: 'The window lost focus.' }));
  assert.equal(r.status, 'failed');
  assert.equal(r.clips.length, 0);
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
