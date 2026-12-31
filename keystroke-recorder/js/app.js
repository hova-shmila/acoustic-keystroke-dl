// Keystroke recorder: screens and recording flow.

import { KEYS, KEYBOARD_ROWS, keyByLabel } from './keys.js';
import {
  APP_VERSION, DEFAULT_SETTINGS, QUALITY, CLIP, RAW_FORMAT, BREAK_AFTER_MS,
  validateSettings, maxTakeMs, estimatedTakeMs, bytesPerTyper,
} from './protocol.js';
import { sanitizeTyperName, findTyperFolder, recordingPath } from './names.js';
import { TakeKeyLog } from './keylog.js';
import { evaluateTake } from './take.js';
import { sha256Hex } from './fsx.js';
import {
  TyperData, listTyperFolders, readFolderTypers, folderWriteTest, planNext, countDone,
} from './dataset.js';
import { Recorder, listMicrophones } from './recorder.js';
import { kvGet, kvSet, pendingPut, pendingDelete, pendingAll, requestPersistentStorage } from './store.js';

const $ = (id) => document.getElementById(id);
const SCREENS = ['unsupported', 'loading', 'folder', 'name', 'setup', 'record', 'stopped', 'break', 'reconnect', 'review', 'finished'];

const S = {
  root: null,
  remembered: null,
  typer: null,
  data: null,
  settings: { ...DEFAULT_SETTINGS },
  settingsLocked: false,
  folderInfo: null,
  folderTypers: [],
  recorder: new Recorder(),
  mic: null,
  refMicLabel: null,
  keyStates: [],
  msSinceBreak: 0,
  running: false,
  stopRequested: false,
  recutFailed: new Set(),
  take: null,
  guardKeys: false,
  reviewReturn: 'stopped',
};

// ---------------------------------------------------------------- helpers

function show(name) {
  for (const s of SCREENS) $(`screen-${s}`).hidden = s !== name;
  $('topReview').hidden = !S.data || ['record', 'review', 'reconnect'].includes(name);
  S.guardKeys = name === 'record';
}

function setText(id, text) { $(id).textContent = text; }
function showError(id, msg) { const e = $(id); e.textContent = msg || ''; e.hidden = !msg; }
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const mb = (bytes) => `${Math.round(bytes / 1e6)} MB`;
const fmtS = (ms) => `${(ms / 1000).toFixed(ms % 1000 ? 1 : 0)} s`;

function updateTopbar() {
  const f = $('topFolder'), t = $('topTyper'), p = $('topProgress');
  f.hidden = !S.root; f.textContent = S.root ? `Folder: ${S.root.name}` : '';
  t.hidden = !S.typer; t.textContent = S.typer ? `Typer: ${S.typer}` : '';
  p.hidden = !S.keyStates.length; p.textContent = `${countDone(S.keyStates)} of ${KEYS.length} keys done`;
}

function errText(e) { return e?.message ? `${e.name ? `${e.name}: ` : ''}${e.message}` : String(e); }

async function hasPermission(handle, request = false) {
  const opts = { mode: 'readwrite' };
  if (await handle.queryPermission(opts) === 'granted') return true;
  return request && await handle.requestPermission(opts) === 'granted';
}

// Every key is blocked from its normal browser action while the record screen
// is shown (R8). The take's own listener logs them (N6: only during a take).
function keyGuard(e) {
  if (!S.guardKeys) return;
  e.preventDefault();
  e.stopPropagation();
  S.take?.onKey(e);
}
window.addEventListener('keydown', keyGuard, true);
window.addEventListener('keyup', keyGuard, true);
window.addEventListener('keypress', (e) => { if (S.guardKeys) e.preventDefault(); }, true);

window.addEventListener('beforeunload', (e) => {
  if (S.take) { e.preventDefault(); e.returnValue = ''; }
});

// ---------------------------------------------------------------- start

async function init() {
  const missing = [];
  if (!window.isSecureContext) missing.push('the page must be opened over https:// (or from localhost)');
  if (!('showDirectoryPicker' in window)) missing.push('folder access (File System Access API)');
  if (!('AudioWorkletNode' in window)) missing.push('AudioWorklet');
  if (!navigator.mediaDevices?.getUserMedia) missing.push('microphone access');
  if (!('indexedDB' in window)) missing.push('IndexedDB');
  if (missing.length) {
    setText('unsupportedDetail', `Missing: ${missing.join('; ')}.`);
    show('unsupported');
    return;
  }
  try { S.remembered = await kvGet('root'); } catch { S.remembered = null; }
  showFolderScreen();
}

function showFolderScreen() {
  $('rememberedBox').hidden = !S.remembered;
  $('chooseBox').hidden = !!S.remembered;
  if (S.remembered) setText('rememberedName', S.remembered.name);
  showError('folderError', '');
  show('folder');
}

async function pickFolder() {
  return window.showDirectoryPicker({ id: 'keystroke-recorder', mode: 'readwrite' });
}

async function useFolder(handle) {
  showError('folderError', '');
  try {
    if (!await hasPermission(handle, true)) {
      showError('folderError', 'Permission to edit files in this folder was not given. Click again and choose "Edit files" or "Allow".');
      return;
    }
    await folderWriteTest(handle); // N3
  } catch (e) {
    showError('folderError', `Could not write to this folder (${errText(e)}). Is the drive connected and writable?`);
    return;
  }
  S.root = handle;
  S.remembered = handle;
  try { await kvSet('root', handle); } catch { /* not fatal */ }
  updateTopbar();
  await showNameScreen();
}

$('chooseFolder').onclick = $('chooseOther').onclick = async () => {
  try { await useFolder(await pickFolder()); } catch (e) { if (e.name !== 'AbortError') showError('folderError', errText(e)); }
};
$('useRemembered').onclick = () => useFolder(S.remembered);
$('changeFolder').onclick = () => { S.typer = null; S.data = null; S.keyStates = []; updateTopbar(); $('chooseBox').hidden = false; $('rememberedBox').hidden = true; show('folder'); };

// ---------------------------------------------------------------- name

async function showNameScreen() {
  S.typer = null; S.data = null; S.keyStates = [];
  updateTopbar();
  S.folderTypers = await readFolderTypers(S.root);
  const locked = S.folderTypers.find((t) => t.hasAccepted && t.meta?.protocol);
  const s = locked?.meta.protocol ?? S.folderTypers.find((t) => t.meta?.protocol)?.meta.protocol ?? DEFAULT_SETTINGS;
  setText('spaceInfo', `Each typer needs about ${mb(bytesPerTyper(s, undefined, KEYS.length))} on the drive (${KEYS.length} keys × about ${fmtS(estimatedTakeMs(s))} of 24-bit audio, plus clips; more if typing slowly). `
    + 'A web page cannot see how much free space the drive has, so please check it in Finder.');
  const names = await listTyperFolders(S.root);
  const list = $('typerList');
  list.replaceChildren(...names.map((n) => {
    const li = document.createElement('li');
    const b = document.createElement('button');
    b.className = 'small'; b.textContent = n; b.type = 'button';
    b.onclick = () => { $('typerName').value = n; submitName(); };
    li.append(b);
    return li;
  }));
  $('typerListBox').hidden = !names.length;
  $('nameFound').hidden = true;
  $('nameForm').hidden = false;
  showError('nameError', '');
  show('name');
  $('typerName').focus();
}

async function submitName() {
  showError('nameError', '');
  const r = sanitizeTyperName($('typerName').value);
  if (!r.ok) { showError('nameError', r.error); return; }
  const folders = await listTyperFolders(S.root);
  const rawTypers = S.folderTypers.map((t) => t.typer);
  const found = findTyperFolder(folders, r.name) ?? findTyperFolder(rawTypers, r.name);
  const name = found ?? r.name;
  const data = await new TyperData(S.root, name).load();
  S.typer = name; S.data = data;
  if (found) {
    const n = data.meta?.protocol?.presses ?? DEFAULT_SETTINGS.presses;
    S.keyStates = await data.scan(KEYS, n);
    setText('nameFoundText', `"${name}" already exists in this folder: ${countDone(S.keyStates)} of ${KEYS.length} keys done. `
      + 'Continue as this typer, or enter a different name?');
  } else {
    S.keyStates = [];
    setText('nameFoundText', r.name !== $('typerName').value.trim()
      ? `New typer. The folder will be named "${r.name}" (characters that are not allowed in folder names were replaced).`
      : `New typer "${r.name}".`);
  }
  updateTopbar();
  $('nameForm').hidden = true;
  $('typerListBox').hidden = true;
  $('nameFound').hidden = false;
}

$('nameForm').onsubmit = (e) => { e.preventDefault(); submitName().catch((x) => showError('nameError', errText(x))); };
$('nameDifferent').onclick = () => { $('typerName').value = ''; showNameScreen(); };
$('nameContinue').onclick = () => showSetup().catch((e) => showError('nameError', errText(e)));

// ---------------------------------------------------------------- setup

const settingInputs = { presses: 'setPresses', preSilenceMs: 'setPre', postSilenceMs: 'setPost' };

function readSettingInputs() {
  return {
    presses: Number($('setPresses').value),
    preSilenceMs: Math.round(Number($('setPre').value) * 1000),
    postSilenceMs: Math.round(Number($('setPost').value) * 1000),
  };
}

function writeSettingInputs(s, locked) {
  $('setPresses').value = s.presses;
  $('setPre').value = s.preSilenceMs / 1000;
  $('setPost').value = s.postSilenceMs / 1000;
  for (const id of Object.values(settingInputs)) $(id).disabled = locked;
}

function updateSettingsSummary() {
  const v = validateSettings(readSettingInputs());
  if (!v.ok) { setText('settingsSummary', v.errors.join('; ')); return; }
  const s = v.settings;
  setText('settingsSummary', `Each take: a ${fmtS(s.preSilenceMs)} countdown, then ${s.presses} presses at the typer's own pace, `
    + `then ${fmtS(s.postSilenceMs)} of silence after the last press. ${s.presses} clips per key, ${s.presses * KEYS.length} per typer, `
    + `about ${Math.round((estimatedTakeMs(s) * KEYS.length) / 60000)} minutes of recording at one press per second.`);
}
for (const id of Object.values(settingInputs)) $(id).addEventListener('input', updateSettingsSummary);

async function showSetup() {
  S.folderTypers = await readFolderTypers(S.root);
  const others = S.folderTypers.filter((t) => t.typer !== S.typer && t.meta);
  const own = S.data.meta;
  // Folder info: asked once per folder, reused for every typer.
  const info = own ?? others[0]?.meta ?? null;
  $('macModel').value = info?.macbookModel ?? '';
  $('room').value = info?.room ?? '';
  $('position').value = info?.laptopPosition ?? '';
  const infoFixed = !!info;
  for (const id of ['macModel', 'room', 'position']) $(id).disabled = infoFixed;
  setText('folderInfoNote', infoFixed ? '(set when this folder was first used)' : '(asked once for this folder)');

  // Protocol settings lock once the folder has an accepted take.
  const lockedBy = own && S.folderTypers.find((t) => t.typer === S.typer)?.hasAccepted ? own
    : S.folderTypers.find((t) => t.hasAccepted && t.meta?.protocol)?.meta;
  const s = lockedBy?.protocol ?? own?.protocol ?? others[0]?.meta?.protocol ?? DEFAULT_SETTINGS;
  S.settingsLocked = !!lockedBy || !!own;
  writeSettingInputs(s, S.settingsLocked);
  setText('settingsNote', S.settingsLocked ? '(locked: this dataset already has recordings)' : '');
  updateSettingsSummary();

  S.refMicLabel = own?.microphone?.label ?? others.find((t) => t.meta?.microphone?.label)?.meta.microphone.label ?? null;
  showError('setupError', '');
  await refreshMicState();
  show('setup');
}

async function refreshMicState() {
  $('startRecording').disabled = !S.mic;
  if (S.mic) return;
  try {
    const p = await navigator.permissions.query({ name: 'microphone' });
    if (p.state === 'denied') {
      setText('micStatus', 'The microphone is blocked for this page. Click the icon at the left of the address bar, set Microphone to Allow, then reload the page.');
    } else setText('micStatus', '');
  } catch { /* permissions API not available */ }
}

async function openMic(deviceId) {
  const list = $('micWarnings');
  list.replaceChildren();
  try {
    S.mic = await S.recorder.open(deviceId);
  } catch (e) {
    S.mic = null;
    setText('micStatus', e.name === 'NotAllowedError'
      ? 'Microphone permission was not given. Click the icon at the left of the address bar, set Microphone to Allow, then try again.'
      : `Could not open the microphone (${errText(e)}).`);
    $('startRecording').disabled = true;
    return;
  }
  const devices = await listMicrophones();
  const sel = $('micSelect');
  sel.replaceChildren(...devices.map((d) => {
    const o = document.createElement('option');
    o.value = d.deviceId; o.textContent = d.label || 'Microphone';
    o.selected = d.deviceId === S.mic.deviceId;
    return o;
  }));
  sel.hidden = devices.length === 0;
  $('micAllow').hidden = true;
  setText('micStatus', `Using "${S.mic.label}" at ${S.mic.sampleRate} Hz.`);
  const warn = [...S.mic.warnings.map((w) => `${w}: the browser did not switch it off. Recordings may be processed.`)];
  if (S.mic.sampleRate !== RAW_FORMAT.preferredSampleRate) warn.push(`The browser records at ${S.mic.sampleRate} Hz instead of 48000 Hz. This rate will be kept and stored.`);
  if (S.refMicLabel && S.refMicLabel !== S.mic.label) warn.push(`This folder was recorded with "${S.refMicLabel}". Please use the same microphone for every typer.`);
  if (S.data?.meta?.audioFormat?.rawSampleRate && S.data.meta.audioFormat.rawSampleRate !== S.mic.sampleRate) {
    warn.push(`Earlier takes of this typer were recorded at ${S.data.meta.audioFormat.rawSampleRate} Hz.`);
  }
  list.replaceChildren(...warn.map((w) => { const li = document.createElement('li'); li.textContent = w; return li; }));
  S.recorder.track.onended = () => { S.mic = null; S.take?.fail('The microphone was disconnected.'); };
  $('startRecording').disabled = false;
}

$('micAllow').onclick = () => openMic();
$('micSelect').onchange = (e) => openMic(e.target.value);

function browserInfo() {
  const ua = navigator.userAgentData;
  const brands = ua?.brands?.filter((b) => !/Not.?A.?Brand/i.test(b.brand)).map((b) => `${b.brand} ${b.version}`).join(', ');
  return { userAgent: navigator.userAgent, brands: brands || null, platform: ua?.platform ?? navigator.platform };
}

$('startRecording').onclick = async () => {
  showError('setupError', '');
  const v = validateSettings(readSettingInputs());
  if (!v.ok) { showError('setupError', v.errors.join('; ')); return; }
  const macbookModel = $('macModel').value.trim(), room = $('room').value.trim(), laptopPosition = $('position').value.trim();
  if (!macbookModel || !room || !laptopPosition) { showError('setupError', 'Please fill in the MacBook model, room and laptop position.'); return; }
  if (!S.mic || !S.recorder.live) { showError('setupError', 'Please allow the microphone first.'); return; }
  try {
    if (!await hasPermission(S.root)) { showReconnect('Folder permission is missing.'); return; }
    if (!S.data.meta) {
      await S.data.writeMeta({
        app: 'keystroke-recorder', appVersion: APP_VERSION,
        datasetName: S.root.name, typerName: S.typer, createdAt: new Date().toISOString(),
        macbookModel, room, laptopPosition,
        browser: browserInfo(),
        microphone: { label: S.mic.label, deviceId: S.mic.deviceId, groupId: S.mic.groupId, settings: S.mic.settings },
        audioFormat: {
          rawSampleRate: S.mic.sampleRate, rawBitDepth: RAW_FORMAT.bitDepth, channels: 1,
          clipSampleRate: CLIP.sampleRate, clipBitDepth: CLIP.bitDepth, clipSamplesBefore: CLIP.before, clipSamplesAfter: CLIP.after,
        },
        protocol: v.settings,
        keys: KEYS.map((k) => ({ label: k.label, code: k.code })),
        qualityLimits: QUALITY,
      });
    }
  } catch (e) { showReconnect(errText(e)); return; }
  S.settings = S.data.meta.protocol;
  await requestPersistentStorage();
  S.msSinceBreak = 0;
  runLoop();
};

// ---------------------------------------------------------------- saving

// N1 / N2: keep in browser storage, write and verify, then delete the copy.
async function flushPending() {
  let all = [];
  try { all = await pendingAll(); } catch { return true; }
  for (const p of all) {
    if (p.folder !== S.root.name) continue;
    try {
      const data = p.typer === S.typer ? S.data : await new TyperData(S.root, p.typer).load();
      await data.commitTake(p.take);
      await pendingDelete(p.id);
    } catch (e) {
      showReconnect(errText(e));
      return false;
    }
  }
  return true;
}

async function saveTake(take) {
  take.checksum = await sha256Hex(take.rawBytes);
  const id = `${S.root.name}|${S.typer}|${take.label}|${take.takeNumber}|${Date.now()}`;
  let kept = false;
  try { await pendingPut({ id, folder: S.root.name, typer: S.typer, take }); kept = true; } catch { /* storage full: write directly */ }
  try {
    await S.data.commitTake(take);
    if (kept) await pendingDelete(id);
    return true;
  } catch (e) {
    showReconnect(kept ? errText(e) : `${errText(e)} (The take could not be kept in the browser either and must be recorded again.)`);
    return false;
  }
}

function showReconnect(detail) {
  S.running = false;
  setText('reconnectDetail', detail || '');
  showError('reconnectError', '');
  show('reconnect');
}

async function afterReconnect(handle) {
  if (!await hasPermission(handle, true)) { showError('reconnectError', 'Permission was not given.'); return; }
  try { await folderWriteTest(handle); } catch (e) { showError('reconnectError', `The folder is still not writable (${errText(e)}).`); return; }
  if (S.root && handle !== S.root && !(await handle.isSameEntry?.(S.root).catch(() => false))) {
    const names = await listTyperFolders(handle);
    if (!findTyperFolder(names, S.typer) && !confirm(`"${handle.name}" has no folder for ${S.typer}. Use it anyway?`)) return;
  }
  S.root = handle;
  try { await kvSet('root', handle); } catch { /* ignore */ }
  S.data = await new TyperData(handle, S.typer).load();
  updateTopbar();
  if (!await flushPending()) return;
  if (S.mic && S.recorder.live) runLoop();
  else showSetup();
}

$('reconnect').onclick = () => afterReconnect(S.root).catch((e) => showError('reconnectError', errText(e)));
$('reconnectChoose').onclick = async () => {
  try { await afterReconnect(await pickFolder()); } catch (e) { if (e.name !== 'AbortError') showError('reconnectError', errText(e)); }
};

// ---------------------------------------------------------------- main loop

async function runLoop() {
  if (S.running) return;
  S.running = true;
  S.stopRequested = false;
  try {
    while (!S.stopRequested) {
      if (!await hasPermission(S.root)) { showReconnect('Permission to write to the folder was lost.'); return; }
      if (!await flushPending()) return;
      let states;
      try { states = await S.data.scan(KEYS, S.settings.presses); } catch (e) { showReconnect(errText(e)); return; }
      S.keyStates = states;
      updateTopbar();
      const plan = planNext(states.map((k) => (k.action === 'recut' && S.recutFailed.has(k.label) ? { ...k, action: 'record' } : k)));
      if (!plan) { showFinished(); return; }
      const key = keyByLabel(plan.label);

      if (plan.action === 'recut') {
        showRecordScreen(key);
        setPhase('', `Recreating the clips of "${key.label}" from its full recording…`);
        try { await S.data.recut(key.label); } catch (e) {
          if (/NotFound|NotAllowed|InvalidState|NoModification/.test(e.name)) { showReconnect(errText(e)); return; }
          S.recutFailed.add(key.label);
        }
        continue;
      }
      if (S.msSinceBreak >= BREAK_AFTER_MS) { show('break'); return; }

      const take = await performTake(key);
      if (take === 'stopped') { showStopped(); return; }
      if (take === 'mic-lost') {
        S.mic = null;
        $('micAllow').hidden = false;
        $('micSelect').hidden = true;
        await showSetup();
        setText('micStatus', 'The microphone stopped. Please allow it again.');
        return;
      }
      setPhase('', 'Saving…');
      if (!await saveTake(take)) return;
      // The typer only sees that the key is done; warnings and clips to
      // review are in takes.csv / presses.csv and on the review screen.
      if (take.status === 'accepted') {
        message(`"${key.label}" done.`, 'ok');
        await sleep(900);
      } else {
        message(`${take.failReason} Let's do "${key.label}" once more.`, 'fail');
        await sleep(2500);
      }
    }
    showStopped();
  } catch (e) {
    console.error(e);
    showReconnect(errText(e));
  } finally {
    S.running = false;
    S.take = null;
  }
}

// ---------------------------------------------------------------- record screen

function renderKeyboard() {
  const box = $('keyboard');
  const done = new Set(S.keyStates.filter((k) => k.action === 'done').map((k) => k.label));
  const cell = (label, text, w) => {
    const d = document.createElement('div');
    const rec = label && keyByLabel(label) ? label : null; // keys outside KEYS are drawn but not recorded
    d.className = `kb-key${rec ? '' : ' inactive'}${rec && done.has(rec) ? ' done' : ''}`;
    if (rec) d.dataset.label = rec;
    d.textContent = text;
    d.style.flexGrow = String(w);
    return d;
  };
  box.replaceChildren(...KEYBOARD_ROWS.map((row) => {
    const r = document.createElement('div');
    r.className = 'kb-row';
    for (const [label, text, w] of row) {
      if (label === 'updown') {
        const c = document.createElement('div');
        c.className = 'kb-updown';
        c.style.flexGrow = String(w);
        c.append(cell('up', '↑', 1), cell('down', '↓', 1));
        r.append(c);
      } else r.append(cell(label, text, w));
    }
    return r;
  }));
}

function showRecordScreen(key) {
  renderKeyboard();
  for (const el of $('keyboard').querySelectorAll('.current')) el.classList.remove('current');
  $('keyboard').querySelector(`[data-label="${key.label}"]`)?.classList.add('current');
  setText('keyName', key.label);
  setText('recProgress', `Keys finished: ${countDone(S.keyStates)} of ${KEYS.length}`);
  setRing(null, '');
  message('');
  show('record');
  document.activeElement?.blur?.();
}

// Called every animation frame: only touch the DOM when something changes.
function setPhase(text, msg, cls = '') {
  const p = $('phase');
  if (p.textContent !== text) p.textContent = text;
  if (p.className !== `phase ${cls}`) p.className = `phase ${cls}`;
  if (msg !== undefined) message(msg);
}

function message(text, cls = '') {
  const m = $('recMessage');
  if (m.textContent !== text) m.textContent = text;
  if (m.className !== `rec-message ${cls}`) m.className = `rec-message ${cls}`;
}

const RING_LEN = 2 * Math.PI * 52;
function setRing(fraction, text) {
  const fg = $('ringFg');
  const vis = fraction === null ? 'hidden' : 'visible';
  if ($('ring').style.visibility !== vis) $('ring').style.visibility = vis;
  fg.style.strokeDasharray = `${RING_LEN}`;
  fg.style.strokeDashoffset = `${(RING_LEN * (1 - Math.max(0, Math.min(1, fraction ?? 0)))).toFixed(1)}`;
  if ($('ringText').textContent !== text) setText('ringText', text);
}

function windowActive() { return !document.hidden && document.hasFocus(); }

async function waitForFocus() {
  if (windowActive()) return;
  $('focusOverlay').hidden = false;
  await new Promise((resolve) => {
    const check = () => { if (windowActive()) { cleanup(); resolve(); } };
    const cleanup = () => { window.removeEventListener('focus', check); document.removeEventListener('visibilitychange', check); clearInterval(t); };
    window.addEventListener('focus', check);
    document.addEventListener('visibilitychange', check);
    const t = setInterval(check, 250);
  });
  $('focusOverlay').hidden = true;
}

/**
 * One take: count down 3-2-1 (already recording, silent), START, the typer
 * presses the key at their own pace while the app counts, STOP after the
 * last press, a little more silence, then the checks.
 * Returns the evaluated take, 'stopped' or 'mic-lost'.
 */
async function performTake(key) {
  const s = S.settings;
  const n = s.presses;
  const startMs = s.preSilenceMs; // START is shown here
  const sr = S.recorder.sampleRate;
  showRecordScreen(key);
  setPhase(String(Math.ceil(startMs / 1000)), 'Get ready', 'count');
  setRing(1, '');

  await waitForFocus();
  if (S.stopRequested) return 'stopped';
  if (!S.recorder.live) return 'mic-lost';

  const startTime = new Date().toISOString();
  const takeNumber = S.data.nextTakeNumber(key.label);
  const rec = S.recorder.record(Math.round((maxTakeMs(s) * sr) / 1000));
  const log = new TakeKeyLog({
    targetCode: key.code, planned: n, startMs,
    earlyToleranceMs: QUALITY.earlyToleranceMs, idleTimeoutMs: QUALITY.idleTimeoutMs,
  });
  let started = false, ended = false, stopAsked = false;
  const early = [];
  let raf = 0;

  const end = () => { if (!ended) { ended = true; rec.stop(); } };
  const fail = (reason) => {
    if (ended) return;
    if (!log.failure) log.failure = reason;
    end();
  };
  const handleKey = (e) => {
    const r = log.handle({ type: e.type, code: e.code, repeat: e.repeat, audioMs: rec.audioMsAt(e.timeStamp) });
    if (r) fail(r);
  };
  const onBlur = () => fail('The window lost focus.');
  const onHidden = () => { if (document.hidden) fail('The page was hidden.'); };
  window.addEventListener('blur', onBlur);
  document.addEventListener('visibilitychange', onHidden);

  S.take = {
    onKey(e) {
      if (ended || (e.type !== 'keydown' && e.type !== 'keyup')) return;
      if (!started) early.push({ type: e.type, code: e.code, repeat: e.repeat, timeStamp: e.timeStamp });
      else handleKey(e);
    },
    fail,
    stop: () => { S.stopRequested = true; end(); },
  };

  rec.started.then(() => {
    started = true;
    for (const e of early) if (!ended) handleKey(e);
  });

  const draw = () => {
    if (ended) return;
    const t = rec.audioMsAt(performance.now());
    if (t !== null) {
      const r = log.check(t);
      if (r) { fail(r); return; }
      const count = log.count;
      if (t < startMs && count === 0) {
        // Count down 3, 2, 1; the ring runs out at START.
        setPhase(String(Math.max(1, Math.ceil((startMs - t) / 1000))), 'Get ready', 'count');
        setRing((startMs - t) / startMs, '');
      } else if (!log.complete) {
        // Hints only; nothing here fails the take.
        const p = log.presses;
        const tooFast = count >= 2 && p[count - 1].pressMs - p[count - 2].pressMs < QUALITY.minGapMs
          && t - p[count - 1].pressMs < 1500;
        const hint = log.idle ? `Keep going: press "${key.label}" (${count} of ${n} done)`
          : tooFast ? `A little slower, please: about one press per second`
            : `Press "${key.label}" ${n} times, at your own pace`;
        setPhase('START', hint, 'start');
        setRing(count / n, `${count} / ${n}`);
      } else {
        setPhase('STOP', 'Keep still…', 'stop');
        setRing(1, `${n} / ${n}`);
        // Stop once the audio holds the silence after the last press: counted
        // in samples, so the recording is never shorter than required.
        if (!stopAsked) { stopAsked = true; rec.stopAfterMs(log.lastPressMs + s.postSilenceMs); }
      }
    }
    raf = requestAnimationFrame(draw);
  };
  raf = requestAnimationFrame(draw);

  const result = await rec.done;
  ended = true;
  cancelAnimationFrame(raf);
  window.removeEventListener('blur', onBlur);
  document.removeEventListener('visibilitychange', onHidden);
  S.take = { onKey() {}, fail() {}, stop: () => { S.stopRequested = true; } };

  if (S.stopRequested) return 'stopped'; // unfinished take is discarded
  if (!log.failure && !log.complete) log.failure = 'The recording stopped before all presses were made.';
  S.msSinceBreak += (result.samples.length * 1000) / sr;
  setPhase(log.failure ? '' : 'STOP', 'Checking…', 'stop');
  setRing(null, '');
  await sleep(20);
  return evaluateTake({
    label: key.label, code: key.code, takeNumber, startTime, settings: s, sampleRate: sr,
    samples: result.samples, presses: log.presses, keyFailure: log.failure, keyWarnings: log.ignoredWarnings(),
    droppedFrames: result.missing, wallMs: result.wallMs, audioClock: result.audioClock,
    usualBgDb: S.data.usualBackgroundDb(),
  });
}

$('stopNow').onclick = () => {
  S.stopRequested = true;
  if (S.take) S.take.stop();
};

// ---------------------------------------------------------------- other screens

function showStopped() {
  S.running = false;
  setText('stoppedProgress', `${countDone(S.keyStates)} of ${KEYS.length} keys done.`);
  updateTopbar();
  show('stopped');
}

$('continueRec').onclick = () => { if (S.mic && S.recorder.live) runLoop(); else showSetup(); };
$('stoppedReview').onclick = () => showReview('stopped');
$('switchTyper').onclick = () => showNameScreen();
$('breakContinue').onclick = () => { S.msSinceBreak = 0; runLoop(); };
$('breakStop').onclick = () => { S.msSinceBreak = 0; showStopped(); };
$('topReview').onclick = () => showReview(S.keyStates.length && !planNext(S.keyStates) ? 'finished' : 'stopped');

function showFinished() {
  S.running = false;
  const t = S.data.takes;
  const accepted = t.filter((r) => r.status === 'accepted');
  const current = new Set(KEYS.map((k) => recordingPath(k.label)));
  const clipRows = S.data.presses.filter((p) => current.has(p.take_filename));
  const items = [
    `Typer: ${S.typer}`,
    `${accepted.length} accepted takes, ${t.filter((r) => r.status === 'failed').length} failed, ${t.filter((r) => r.status === 'replaced').length} replaced`,
    `${S.settings.presses * KEYS.length} clips (${S.settings.presses} per key)`,
    `${clipRows.filter((p) => p.clip_status === 'review').length} clips marked for review`,
    `${accepted.filter((r) => r.warnings).length} takes with warnings`,
    `Saved in "${S.root.name}/${S.typer}" (clips) and "${S.root.name}/_raw/${S.typer}" (full recordings and logs)`,
  ];
  $('summary').replaceChildren(...items.map((x) => { const li = document.createElement('li'); li.textContent = x; return li; }));
  updateTopbar();
  show('finished');
}
$('finishedReview').onclick = () => showReview('finished');
$('finishedSwitch').onclick = () => showNameScreen();

// ---------------------------------------------------------------- review

let playerUrl = null;
async function play(bytesPromise) {
  const bytes = await bytesPromise;
  if (!bytes) { alert('File not found.'); return; }
  if (playerUrl) URL.revokeObjectURL(playerUrl);
  playerUrl = URL.createObjectURL(new Blob([bytes], { type: 'audio/wav' }));
  const p = $('player');
  p.src = playerUrl;
  p.play();
}

async function readClip(label, name) {
  try {
    const d = await S.root.getDirectoryHandle(S.typer).then((h) => h.getDirectoryHandle(label));
    const f = await (await d.getFileHandle(name)).getFile();
    return new Uint8Array(await f.arrayBuffer());
  } catch { return null; }
}

async function showReview(returnTo) {
  S.reviewReturn = returnTo;
  try { await S.data.load(); } catch (e) { showReconnect(errText(e)); return; }
  const order = new Map(KEYS.map((k, i) => [k.label, i]));
  const rows = [...S.data.takes].sort((a, b) => (order.get(a.label) - order.get(b.label)) || (Number(a.take_number) - Number(b.take_number)));
  const tbody = $('reviewTable').tBodies[0];
  tbody.replaceChildren(...rows.map((r) => {
    const tr = document.createElement('tr');
    const td = (text, cls) => { const c = document.createElement('td'); c.textContent = text; if (cls) c.className = cls; tr.append(c); return c; };
    const btn = (text, fn, cls = 'small') => { const b = document.createElement('button'); b.textContent = text; b.className = cls; b.onclick = fn; return b; };
    td(r.label);
    td(r.take_number);
    td(r.status.replace(/_/g, ' '), `status-${r.status}`);
    td([r.fail_reason, r.warnings].filter(Boolean).join(' · '));
    const pressRows = S.data.pressRowsFor(r.filename);
    const reviewN = pressRows.filter((p) => p.clip_status === 'review').length;
    const clipCell = td(reviewN ? String(reviewN) : '');
    const actions = td('');
    actions.append(btn('Play take', () => play(S.data.readTakeAudio(r.filename))));
    if (r.status === 'accepted' || r.status === 'marked_for_redo') {
      const clips = document.createElement('div');
      clips.className = 'clip-buttons';
      clips.hidden = true;
      for (const p of pressRows) {
        if (!p.clip_filename) continue;
        const b = btn(p.press_number, () => play(readClip(r.label, p.clip_filename)), p.clip_status === 'review' ? 'review' : '');
        b.title = `${p.clip_filename} (${p.clip_status})`;
        clips.append(b);
      }
      actions.append(btn('Clips', () => { clips.hidden = !clips.hidden; }));
      if (r.status === 'accepted') {
        actions.append(btn('Re-record', async () => {
          try { await S.data.markForRedo(r.label); } catch (e) { showReconnect(errText(e)); return; }
          showReview(returnTo);
        }));
      } else {
        actions.append(btn('Cancel re-record', async () => {
          try { await S.data.unmarkRedo(r.label); } catch (e) { showReconnect(errText(e)); return; }
          showReview(returnTo);
        }));
      }
      clipCell.append(clips);
    }
    return tr;
  }));
  if (!rows.length) {
    const tr = document.createElement('tr');
    const c = document.createElement('td'); c.colSpan = 6; c.textContent = 'No takes yet.'; tr.append(c);
    tbody.append(tr);
  }
  show('review');
}

$('reviewBack').onclick = async () => {
  $('player').pause();
  try { S.keyStates = await S.data.scan(KEYS, S.settings?.presses ?? S.data.meta?.protocol?.presses ?? DEFAULT_SETTINGS.presses); } catch { /* shown later */ }
  updateTopbar();
  if (S.keyStates.length && !planNext(S.keyStates)) showFinished(); else showStopped();
};

init().catch((e) => { console.error(e); setText('unsupportedDetail', errText(e)); show('unsupported'); });
