// One typer's files in the chosen folder: resume, saving takes, re-recording.
//
// ChosenFolder/<typer>/<key>/<key>_<n>.wav           clips only
// ChosenFolder/_raw/<typer>/recordings/<key>.wav     accepted full takes
// ChosenFolder/_raw/<typer>/rejected/<key>_takeNN.wav failed or replaced takes
// ChosenFolder/_raw/<typer>/{dataset.json,takes.csv,presses.csv}

import {
  RAW_DIR, RECORDINGS_DIR, REJECTED_DIR, DATASET_JSON, TAKES_CSV, PRESSES_CSV,
  rawFileName, rejectedFileName, recordingPath, rejectedPath, parseClipNumber, isTyperFolderName,
} from './names.js';
import { TAKES_COLUMNS, PRESSES_COLUMNS, toCsv, parseCsv } from './csv.js';
import {
  getDir, tryGetDir, tryGetFile, listEntries, readBytes, readTextIfExists,
  writeVerified, writeText, moveVerified, sha256Hex,
} from './fsx.js';
import { decodeWav } from './wav.js';
import { cutTake } from './cutting.js';
import { median } from './dsp.js';

export const ACCEPTED_STATUSES = new Set(['accepted', 'marked_for_redo']);

// ---- Pure resume logic ---------------------------------------------------

/**
 * What to do with one key.
 * done:   its folder holds clips 1..n and it is not marked for re-recording
 * recut:  clips missing, but the full recording and its press log exist
 * record: anything else
 */
export function keyAction({ clipNumbers, presses, marked, hasRaw, hasPressLog }) {
  if (marked) return 'record';
  let all = true;
  for (let i = 1; i <= presses; i++) if (!clipNumbers.has(i)) { all = false; break; }
  if (all) return 'done';
  if (hasRaw && hasPressLog) return 'recut';
  return 'record';
}

// First key in list order that is not done, or null when all are done.
export function planNext(keyStates) {
  for (const k of keyStates) if (k.action !== 'done') return { label: k.label, action: k.action };
  return null;
}

export function countDone(keyStates) { return keyStates.filter((k) => k.action === 'done').length; }

// ---- Folder level --------------------------------------------------------

export async function listTyperFolders(root) {
  return (await listEntries(root)).filter((e) => e.kind === 'directory' && isTyperFolderName(e.name)).map((e) => e.name);
}

// dataset.json of every typer in the folder, with whether it has accepted takes.
export async function readFolderTypers(root) {
  const rawRoot = await tryGetDir(root, [RAW_DIR]);
  const out = [];
  for (const e of await listEntries(rawRoot)) {
    if (e.kind !== 'directory') continue;
    let meta = null;
    try { meta = JSON.parse(await readTextIfExists(e.handle, DATASET_JSON) ?? 'null'); } catch { meta = null; }
    const takes = parseCsv(await readTextIfExists(e.handle, TAKES_CSV) ?? '');
    out.push({ typer: e.name, meta, hasAccepted: takes.some((t) => t.status !== 'failed') });
  }
  return out;
}

// N3: save and delete a small test file.
export async function folderWriteTest(root) {
  const name = '.keystroke-recorder-write-test';
  await writeVerified(root, name, new TextEncoder().encode(`test ${Date.now()}`), { overwrite: true });
  await root.removeEntry(name);
}

// ---- One typer -----------------------------------------------------------

export class TyperData {
  constructor(root, typer) {
    this.root = root;
    this.typer = typer;
    this.takes = [];
    this.presses = [];
    this.meta = null;
  }

  async rawDir(create = true) { return create ? getDir(this.root, [RAW_DIR, this.typer]) : tryGetDir(this.root, [RAW_DIR, this.typer]); }

  async load() {
    const d = await this.rawDir(false);
    this.takes = parseCsv(await readTextIfExists(d, TAKES_CSV) ?? '');
    this.presses = parseCsv(await readTextIfExists(d, PRESSES_CSV) ?? '');
    const m = await readTextIfExists(d, DATASET_JSON);
    this.meta = m ? JSON.parse(m) : null;
    return this;
  }

  async writeMeta(meta) {
    await getDir(this.root, [this.typer]);
    await writeText(await this.rawDir(), DATASET_JSON, JSON.stringify(meta, null, 2) + '\n');
    this.meta = meta;
  }

  async writeCsvs() {
    const d = await this.rawDir();
    await writeText(d, TAKES_CSV, toCsv(TAKES_COLUMNS, this.takes));
    await writeText(d, PRESSES_CSV, toCsv(PRESSES_COLUMNS, this.presses));
  }

  nextTakeNumber(label) {
    let m = 0;
    for (const t of this.takes) if (t.label === label) m = Math.max(m, Number(t.take_number) || 0);
    return m + 1;
  }

  // Median background of this typer's earlier accepted takes, or null.
  usualBackgroundDb() {
    const v = this.takes.filter((t) => t.status !== 'failed' && t.background_dbfs !== '')
      .map((t) => Number(t.background_dbfs)).filter(Number.isFinite);
    return v.length ? median(v) : null;
  }

  currentTakeRow(label) {
    return this.takes.find((t) => t.label === label && t.filename === recordingPath(label) && ACCEPTED_STATUSES.has(t.status)) ?? null;
  }

  pressRowsFor(filename) {
    return this.presses.filter((p) => p.take_filename === filename)
      .sort((a, b) => Number(a.press_number) - Number(b.press_number));
  }

  // Reads the typer's folders and decides each key's action.
  async scan(keys, presses) {
    const typerDir = await tryGetDir(this.root, [this.typer]);
    const keyDirs = new Map((await listEntries(typerDir)).filter((e) => e.kind === 'directory').map((e) => [e.name, e.handle]));
    const recDir = await tryGetDir(this.root, [RAW_DIR, this.typer, RECORDINGS_DIR]);
    const rawNames = new Set((await listEntries(recDir)).filter((e) => e.kind === 'file').map((e) => e.name));
    const states = [];
    for (const k of keys) {
      const clipNumbers = new Set();
      for (const e of await listEntries(keyDirs.get(k.label))) {
        if (e.kind !== 'file') continue;
        const n = parseClipNumber(e.name, k.label);
        if (n !== null && n <= presses) clipNumbers.add(n);
      }
      const row = this.currentTakeRow(k.label);
      const log = this.pressRowsFor(recordingPath(k.label));
      const hasPressLog = log.length === presses && log.every((p) => p.press_ms !== '' && Number.isFinite(Number(p.press_ms)));
      const s = { label: k.label, clipNumbers, presses, marked: row?.status === 'marked_for_redo', hasRaw: rawNames.has(rawFileName(k.label)), hasPressLog };
      states.push({ ...s, clipCount: clipNumbers.size, action: keyAction(s) });
    }
    return states;
  }

  async #freeRejectedName(rej, label, takeNumber, checksum) {
    for (let suffix = 0; ; suffix++) {
      const name = rejectedFileName(label, takeNumber, suffix);
      const h = await tryGetFile(rej, name);
      if (!h) return { name, exists: false };
      if (checksum && await sha256Hex(await readBytes(h)) === checksum) return { name, exists: true };
    }
  }

  // N4: move the current full recording of a key to rejected/ before a new one is saved.
  async #retireRecording(label, rec, checksum) {
    const rej = await getDir(await this.rawDir(), [REJECTED_DIR]);
    const row = this.takes.find((t) => t.label === label && t.filename === recordingPath(label));
    const takeNo = row ? row.take_number : 0;
    const { name } = await this.#freeRejectedName(rej, label, takeNo, checksum);
    await moveVerified(rec, rawFileName(label), rej, name);
    this.#renameTake(label, recordingPath(label), rejectedPath(name));
    await this.writeCsvs();
  }

  #renameTake(label, from, to) {
    for (const t of this.takes) if (t.label === label && t.filename === from) { t.filename = to; t.status = 'replaced'; }
    for (const p of this.presses) if (p.take_filename === from) p.take_filename = to;
  }

  /**
   * Save a finished take to the folder (idempotent: safe to repeat after an
   * interruption). take: {label, code, takeNumber, status ('accepted'|'failed'),
   * failReason, warnings[], backgroundDb, startTime, rawBytes, checksum,
   * pressRows[] (without take_filename), clips[{name, bytes, status}]}
   */
  async commitTake(take) {
    const raw = await this.rawDir();
    const checksum = take.checksum ?? await sha256Hex(take.rawBytes);
    let filename;
    if (take.status === 'accepted') {
      const rec = await getDir(raw, [RECORDINGS_DIR]);
      const existing = await tryGetFile(rec, rawFileName(take.label));
      let present = false;
      if (existing) {
        const oldSum = await sha256Hex(await readBytes(existing));
        if (oldSum === checksum) present = true;
        else await this.#retireRecording(take.label, rec, oldSum);
      }
      if (!present) await writeVerified(rec, rawFileName(take.label), take.rawBytes, { checksum });
      filename = recordingPath(take.label);
      // A row from an older take that still names recordings/<key>.wav was
      // moved to rejected/ by an interrupted save: point it there.
      for (const t of this.takes) {
        if (t.label === take.label && t.filename === filename && Number(t.take_number) !== take.takeNumber) {
          const moved = rejectedPath(rejectedFileName(take.label, t.take_number));
          this.#renameTake(take.label, filename, moved);
        }
      }
      const clipDir = await getDir(this.root, [this.typer, take.label]);
      for (const c of take.clips) await writeVerified(clipDir, c.name, c.bytes, { overwrite: true });
    } else {
      const rej = await getDir(raw, [REJECTED_DIR]);
      const { name, exists } = await this.#freeRejectedName(rej, take.label, take.takeNumber, checksum);
      if (!exists) await writeVerified(rej, name, take.rawBytes, { checksum });
      filename = rejectedPath(name);
    }

    const row = {
      filename, label: take.label, code: take.code, take_number: take.takeNumber,
      start_time: take.startTime, status: take.status, fail_reason: take.failReason ?? '',
      warnings: (take.warnings ?? []).join('; '),
      background_dbfs: Number.isFinite(take.backgroundDb) ? take.backgroundDb.toFixed(1) : '',
      checksum_sha256: checksum,
    };
    this.takes = this.takes.filter((t) => !(t.label === take.label && Number(t.take_number) === take.takeNumber));
    this.takes.push(row);
    this.presses = this.presses.filter((p) => p.take_filename !== filename);
    this.presses.push(...take.pressRows.map((p) => ({ ...p, take_filename: filename })));
    await this.writeCsvs();
    return row;
  }

  // R16: the key will be recorded again; its current files stay until then.
  async markForRedo(label) {
    const row = this.currentTakeRow(label);
    if (!row) return false;
    row.status = 'marked_for_redo';
    await this.writeCsvs();
    return true;
  }

  async unmarkRedo(label) {
    const row = this.currentTakeRow(label);
    if (!row || row.status !== 'marked_for_redo') return false;
    row.status = 'accepted';
    await this.writeCsvs();
    return true;
  }

  // Recreate missing clips from the full recording and its press log.
  async recut(label) {
    const filename = recordingPath(label);
    const rec = await tryGetDir(this.root, [RAW_DIR, this.typer, RECORDINGS_DIR]);
    const h = await tryGetFile(rec, rawFileName(label));
    if (!h) throw new Error(`No full recording for ${label}`);
    const { samples, sampleRate } = decodeWav(await readBytes(h));
    const rows = this.pressRowsFor(filename);
    const { analysis, clips } = cutTake(samples, sampleRate, rows.map((r) => Number(r.press_ms)), label);
    if (analysis.failures.length) throw new Error(analysis.failures.join(' '));
    const clipDir = await getDir(this.root, [this.typer, label]);
    for (const c of clips) await writeVerified(clipDir, c.name, c.bytes, { overwrite: true });
    rows.forEach((r, i) => {
      r.peak_ms = analysis.presses[i].peakMs.toFixed(2);
      r.clip_filename = clips[i].name;
      r.clip_status = clips[i].status;
    });
    await this.writeCsvs();
    return clips.length;
  }

  async readTakeAudio(filename) {
    const [sub, name] = filename.split('/');
    const d = await tryGetDir(this.root, [RAW_DIR, this.typer, sub]);
    const h = await tryGetFile(d, name);
    return h ? readBytes(h) : null;
  }
}
