import { test, assert } from './harness.js';
import { FakeDir, FakeDrive } from './fakefs.js';
import { keyAction, planNext, countDone, TyperData, folderWriteTest, listTyperFolders } from '../js/dataset.js';
import { evaluateTake } from '../js/take.js';
import { sha256Hex } from '../js/fsx.js';
import { encodeWav } from '../js/wav.js';
import { KEYS } from '../js/keys.js';
import { makeTake } from './synth.js';

const S5 = { presses: 5, preSilenceMs: 3000, postSilenceMs: 1000 };
const N = S5.presses;
const KEY3 = KEYS.slice(0, 3); // a, b, c

async function goodTake(label, code, takeNumber, seed = 7) {
  const t = makeTake({ settings: S5, code, seed });
  const r = evaluateTake({ label, code, takeNumber, startTime: '2026-12-23T10:00:00Z', settings: S5, sampleRate: t.sr,
    samples: t.samples, presses: t.presses, keyFailure: null, droppedFrames: 0, wallMs: t.wallMs, usualBgDb: null });
  if (r.status !== 'accepted') throw new Error(r.failReason);
  r.checksum = await sha256Hex(r.rawBytes);
  return r;
}

async function failedTake(label, code, takeNumber) {
  const t = makeTake({ settings: S5, code, count: 2 });
  const r = evaluateTake({ label, code, takeNumber, startTime: 'x', settings: S5, sampleRate: t.sr,
    samples: t.samples.slice(0, t.sr * 4), presses: t.presses, keyFailure: 'Wrong key pressed (KeyS).', droppedFrames: 0, wallMs: null, usualBgDb: null });
  r.checksum = await sha256Hex(r.rawBytes);
  return r;
}

async function addClips(root, typer, label, numbers) {
  const d = await (await root.getDirectoryHandle(typer, { create: true })).getDirectoryHandle(label, { create: true });
  for (const n of numbers) {
    const w = await (await d.getFileHandle(`${label}_${n}.wav`, { create: true })).createWritable();
    await w.write(encodeWav(new Float32Array(9000), 22000, 16)); await w.close();
  }
}

test('resume (pure): done only with all clips; recut needs raw and press log; marked keys are recorded again', () => {
  const all = new Set([1, 2, 3, 4, 5]);
  assert.equal(keyAction({ clipNumbers: all, presses: 5, marked: false, hasRaw: true, hasPressLog: true }), 'done');
  assert.equal(keyAction({ clipNumbers: all, presses: 5, marked: false, hasRaw: false, hasPressLog: false }), 'done');
  assert.equal(keyAction({ clipNumbers: new Set([1, 2, 3, 5]), presses: 5, marked: false, hasRaw: true, hasPressLog: true }), 'recut');
  assert.equal(keyAction({ clipNumbers: new Set([1, 2, 3, 5]), presses: 5, marked: false, hasRaw: true, hasPressLog: false }), 'record');
  assert.equal(keyAction({ clipNumbers: new Set(), presses: 5, marked: false, hasRaw: false, hasPressLog: false }), 'record');
  assert.equal(keyAction({ clipNumbers: all, presses: 5, marked: true, hasRaw: true, hasPressLog: true }), 'record');
  assert.equal(keyAction({ clipNumbers: new Set([2, 3, 4, 5, 6]), presses: 5, marked: false, hasRaw: false, hasPressLog: false }), 'record');
});

test('resume (pure): the next key is the first not done, in list order; null when all done', () => {
  const st = (a) => KEYS.map((k, i) => ({ label: k.label, action: a(i) }));
  assert.deepEqual(planNext(st(() => 'record')), { label: 'a', action: 'record' });
  assert.deepEqual(planNext(st((i) => (i < 17 ? 'done' : 'record'))), { label: KEYS[17].label, action: 'record' });
  assert.deepEqual(planNext(st((i) => (i === 5 ? 'recut' : 'done'))), { label: 'f', action: 'recut' });
  assert.equal(planNext(st(() => 'done')), null);
  assert.equal(countDone(st((i) => (i < 17 ? 'done' : 'record'))), 17);
});

test('resume: empty folder starts at the first key; an empty key folder is not done', async () => {
  const root = new FakeDir();
  const data = await new TyperData(root, 'Dana').load();
  assert.deepEqual(planNext(await data.scan(KEY3, N)), { label: 'a', action: 'record' });
  await addClips(root, 'Dana', 'a', []);
  assert.deepEqual(planNext(await data.scan(KEY3, N)), { label: 'a', action: 'record' });
});

test('resume: decided by clips in the key folders (other files are ignored)', async () => {
  const root = new FakeDir();
  await addClips(root, 'Dana', 'a', [1, 2, 3, 4, 5]);
  await addClips(root, 'Dana', 'b', [1, 2, 3, 4]);
  await addClips(root, 'Dana', 'b', []);
  const bDir = root.path('Dana/b');
  await (await bDir.getFileHandle('._b_5.wav', { create: true })).createWritable().then(async (w) => { await w.write(new Uint8Array(1)); await w.close(); });
  const data = await new TyperData(root, 'Dana').load();
  const s = await data.scan(KEY3, N);
  assert.equal(s[0].action, 'done');
  assert.equal(s[1].clipCount, 4);
  assert.deepEqual(planNext(s), { label: 'b', action: 'record' });
  assert.equal(countDone(s), 1);
});

test('save: an accepted take writes the raw file, exactly N clips, and both CSV files', async () => {
  const root = new FakeDir();
  const data = await new TyperData(root, 'Dana').load();
  await data.commitTake(await goodTake('a', 'KeyA', 1));
  assert.deepEqual(root.list('Dana/a'), ['a_1.wav', 'a_2.wav', 'a_3.wav', 'a_4.wav', 'a_5.wav']);
  assert.deepEqual(root.list('Dana'), ['a']); // clips only
  assert.deepEqual(root.list('_raw/Dana/recordings'), ['a.wav']);
  assert.deepEqual(root.list('_raw/Dana'), ['presses.csv', 'recordings', 'takes.csv']);
  const takes = root.text('_raw/Dana/takes.csv').trim().split('\r\n');
  assert.equal(takes.length, 2);
  assert.match(takes[0], /^filename,label,code,take_number,start_time,status,fail_reason,warnings,background_dbfs,checksum_sha256$/);
  assert.match(takes[1], /^recordings\/a\.wav,a,KeyA,1,2026-12-23T10:00:00Z,accepted,/);
  const presses = root.text('_raw/Dana/presses.csv').trim().split('\r\n');
  assert.equal(presses.length, 1 + N);
  assert.match(presses[0], /^take_filename,press_number,gap_ms,press_ms,release_ms,peak_ms,clip_filename,clip_status$/);
  assert.match(presses[1], /^recordings\/a\.wav,1,400\.00,3400\.00,3490\.00,[\d.]+,a_1\.wav,ok$/);
  const reloaded = await new TyperData(root, 'Dana').load();
  assert.deepEqual(planNext(await reloaded.scan(KEY3, N)), { label: 'b', action: 'record' });
});

test('save: a failed take goes to rejected/ and the same key is next again', async () => {
  const root = new FakeDir();
  const data = await new TyperData(root, 'Dana').load();
  await data.commitTake(await failedTake('a', 'KeyA', 1));
  assert.deepEqual(root.list('_raw/Dana/rejected'), ['a_take01.wav']);
  assert.equal(root.path('Dana'), null);
  assert.equal(data.nextTakeNumber('a'), 2);
  assert.deepEqual(planNext(await data.scan(KEY3, N)), { label: 'a', action: 'record' });
  await data.commitTake(await goodTake('a', 'KeyA', 2));
  const re = await new TyperData(root, 'Dana').load();
  assert.deepEqual(re.takes.map((t) => [t.filename, t.status, t.take_number]),
    [['rejected/a_take01.wav', 'failed', '1'], ['recordings/a.wav', 'accepted', '2']]);
});

test('save: repeating a save (after a crash) changes nothing', async () => {
  const root = new FakeDir();
  const data = await new TyperData(root, 'Dana').load();
  const take = await goodTake('a', 'KeyA', 1);
  await data.commitTake(take);
  const before = root.text('_raw/Dana/takes.csv') + root.text('_raw/Dana/presses.csv');
  await data.commitTake(take);
  const fresh = await new TyperData(root, 'Dana').load();
  await fresh.commitTake(take);
  assert.equal(root.text('_raw/Dana/takes.csv') + root.text('_raw/Dana/presses.csv'), before);
  assert.deepEqual(root.list('_raw/Dana/recordings'), ['a.wav']);
  assert.equal(root.path('_raw/Dana/rejected'), null);
});

test('resume: missing clips are recreated from the full recording, byte for byte', async () => {
  const root = new FakeDir();
  const data = await new TyperData(root, 'Dana').load();
  const take = await goodTake('a', 'KeyA', 1);
  await data.commitTake(take);
  const orig = await sha256Hex(root.path('Dana/a/a_3.wav').data);
  await root.path('Dana/a').removeEntry('a_3.wav');
  await root.path('Dana/a').removeEntry('a_5.wav');
  const re = await new TyperData(root, 'Dana').load();
  assert.deepEqual(planNext(await re.scan(KEY3, N)), { label: 'a', action: 'recut' });
  assert.equal(await re.recut('a'), N);
  assert.equal(await sha256Hex(root.path('Dana/a/a_3.wav').data), orig);
  assert.deepEqual(planNext(await re.scan(KEY3, N)), { label: 'b', action: 'record' });
});

test('resume: clips missing and no full recording -> record the key again', async () => {
  const root = new FakeDir();
  const data = await new TyperData(root, 'Dana').load();
  await data.commitTake(await goodTake('a', 'KeyA', 1));
  await root.path('Dana/a').removeEntry('a_1.wav');
  await root.path('_raw/Dana/recordings').removeEntry('a.wav');
  const re = await new TyperData(root, 'Dana').load();
  assert.deepEqual(planNext(await re.scan(KEY3, N)), { label: 'a', action: 'record' });
});

test('re-record: the key is recorded again; the old full recording moves to rejected/ and nothing is lost', async () => {
  const root = new FakeDir();
  const data = await new TyperData(root, 'Dana').load();
  const first = await goodTake('a', 'KeyA', 1, 7);
  await data.commitTake(first);
  await data.commitTake(await goodTake('b', 'KeyB', 1, 8));
  assert.ok(await data.markForRedo('a'));
  const s = await data.scan(KEY3, N);
  assert.deepEqual(planNext(s), { label: 'a', action: 'record' });
  assert.equal(s[1].action, 'done');
  assert.deepEqual(root.list('Dana/a').length, N, 'clips kept until the new take is accepted');

  const second = await goodTake('a', 'KeyA', data.nextTakeNumber('a'), 9);
  assert.equal(second.takeNumber, 2);
  await data.commitTake(second);
  assert.deepEqual(root.list('_raw/Dana/rejected'), ['a_take01.wav']);
  assert.equal(await sha256Hex(root.path('_raw/Dana/rejected/a_take01.wav').data), first.checksum);
  assert.equal(await sha256Hex(root.path('_raw/Dana/recordings/a.wav').data), second.checksum);
  assert.deepEqual(root.list('Dana/a').length, N, 'clips replaced under the same numbers');
  const re = await new TyperData(root, 'Dana').load();
  const rows = re.takes.filter((t) => t.label === 'a').map((t) => [t.filename, t.status, t.take_number]);
  assert.deepEqual(rows, [['rejected/a_take01.wav', 'replaced', '1'], ['recordings/a.wav', 'accepted', '2']]);
  assert.equal(re.pressRowsFor('rejected/a_take01.wav').length, N);
  assert.equal(re.pressRowsFor('recordings/a.wav').length, N);
  assert.deepEqual(planNext(await re.scan(KEY3, N)), { label: 'c', action: 'record' });
});

test('re-record: a raw recording with no log is never overwritten', async () => {
  const root = new FakeDir();
  const rec = await (await (await (await root.getDirectoryHandle('_raw', { create: true })).getDirectoryHandle('Dana', { create: true })).getDirectoryHandle('recordings', { create: true }));
  const w = await (await rec.getFileHandle('a.wav', { create: true })).createWritable();
  await w.write(new Uint8Array([1, 2, 3])); await w.close();
  const data = await new TyperData(root, 'Dana').load();
  await data.commitTake(await goodTake('a', 'KeyA', 1));
  assert.deepEqual(root.list('_raw/Dana/rejected'), ['a_take00.wav']);
  assert.deepEqual([...root.path('_raw/Dana/rejected/a_take00.wav').data], [1, 2, 3]);
});

test('drive unplugged during saving: the save fails, and succeeds when repeated after reconnecting', async () => {
  const drive = new FakeDrive();
  const root = new FakeDir(drive);
  const data = await new TyperData(root, 'Dana').load();
  await data.commitTake(await goodTake('a', 'KeyA', 1));
  const take = await goodTake('b', 'KeyB', 1, 8);
  drive.connected = false;
  await assert.rejects(() => data.commitTake(take));
  drive.connected = true;
  const fresh = await new TyperData(root, 'Dana').load(); // as after reconnecting
  await fresh.commitTake(take);
  const s = await fresh.scan(KEY3, N);
  assert.equal(countDone(s), 2);
  assert.equal(fresh.takes.length, 2);
});

test('folder: the write test leaves nothing behind; typer folders exclude _raw', async () => {
  const root = new FakeDir();
  await folderWriteTest(root);
  assert.deepEqual(root.list(), []);
  const data = await new TyperData(root, 'Dana').load();
  await data.commitTake(await goodTake('a', 'KeyA', 1));
  await new TyperData(root, 'דנה').load().then(async (d) => d.commitTake(await goodTake('a', 'KeyA', 1)));
  assert.deepEqual((await listTyperFolders(root)).sort(), ['Dana', 'דנה']);
});

test('usual background level comes from earlier accepted takes', async () => {
  const root = new FakeDir();
  const data = await new TyperData(root, 'Dana').load();
  assert.equal(data.usualBackgroundDb(), null);
  await data.commitTake(await goodTake('a', 'KeyA', 1));
  assert.ok(Number.isFinite(data.usualBackgroundDb()));
});
