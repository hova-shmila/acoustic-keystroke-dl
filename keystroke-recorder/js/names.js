// Typer names, folder names and file names. All names must work on macOS,
// Windows and exFAT drives.

export const RAW_DIR = '_raw';
export const RECORDINGS_DIR = 'recordings';
export const REJECTED_DIR = 'rejected';
export const DATASET_JSON = 'dataset.json';
export const TAKES_CSV = 'takes.csv';
export const PRESSES_CSV = 'presses.csv';
export const MAX_NAME_LENGTH = 64;

const WINDOWS_RESERVED = /^(con|prn|aux|nul|com[1-9]|lpt[1-9])$/i;

// Letters of any script (English), combining marks,
// digits, space, dash, underscore, dot. Everything else becomes "_".
const NOT_ALLOWED = /[^\p{L}\p{M}\p{Nd} ._-]/gu;

export function sanitizeTyperName(input) {
  let s = String(input ?? '').normalize('NFC');
  s = s.replace(/\s+/gu, ' ').trim();
  s = s.replace(NOT_ALLOWED, '_');
  s = s.replace(/^\.+/, (m) => '_'.repeat(m.length)); // no hidden folders
  s = s.replace(/[. ]+$/, '');                        // Windows strips these
  if (s.length > MAX_NAME_LENGTH) s = s.slice(0, MAX_NAME_LENGTH).replace(/[. ]+$/, '');
  if (!/[\p{L}\p{Nd}]/u.test(s)) {
    return { ok: false, name: '', error: 'Please enter a name with at least one letter or digit.' };
  }
  if (s.toLowerCase() === RAW_DIR) {
    return { ok: false, name: '', error: 'The name "_raw" is reserved. Please choose another name.' };
  }
  if (WINDOWS_RESERVED.test(s)) s = `${s}_`;
  return { ok: true, name: s, error: '' };
}

// macOS and exFAT folder names are case-insensitive: "Dana" and "dana" are
// the same folder, so they are the same typer.
export function sameTyperName(a, b) {
  const norm = (x) => String(x).normalize('NFC').toLocaleLowerCase('en');
  return norm(a) === norm(b);
}

export function findTyperFolder(existingNames, name) {
  return existingNames.find((n) => sameTyperName(n, name)) ?? null;
}

// Folders in the chosen folder that hold typers.
export function isTyperFolderName(name) {
  return name !== RAW_DIR && !name.startsWith('.') && !name.startsWith('_');
}

export function clipFileName(label, number) { return `${label}_${number}.wav`; }

export function parseClipNumber(fileName, label) {
  const prefix = `${label}_`;
  if (!fileName.startsWith(prefix) || !fileName.endsWith('.wav')) return null;
  const mid = fileName.slice(prefix.length, -4);
  if (!/^[1-9]\d*$/.test(mid)) return null;
  return Number(mid);
}

export function rawFileName(label) { return `${label}.wav`; }

export function rejectedFileName(label, takeNumber, suffix = 0) {
  const t = String(takeNumber).padStart(2, '0');
  return suffix ? `${label}_take${t}_${suffix}.wav` : `${label}_take${t}.wav`;
}

// Paths as written in takes.csv / presses.csv (relative to _raw/<typer>/).
export function recordingPath(label) { return `${RECORDINGS_DIR}/${rawFileName(label)}`; }
export function rejectedPath(fileName) { return `${REJECTED_DIR}/${fileName}`; }

// N10: every name the app creates must be portable.
export function isPortableFileName(name) {
  return name.length > 0 && name.length <= 255 && !/[<>:"/\\|?*\u0000-\u001F]/.test(name)
    && !/[. ]$/.test(name) && !WINDOWS_RESERVED.test(name.replace(/\.[^.]*$/, ''));
}
