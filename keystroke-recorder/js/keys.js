// The keys that are recorded, in recording order: the 36 alphanumeric keys (alnum36 in the
// project's configs/labels.yaml), decided Dec 31 2026 to keep a session short.
// The other 27 keys of the R-ASCA Clean set are kept in OTHER_KEYS but are not recorded.
// label: folder and file name; code: KeyboardEvent.code (physical key).

const letters = 'abcdefghijklmnopqrstuvwxyz'.split('').map((c) => ({
  label: c, code: `Key${c.toUpperCase()}`, text: c.toUpperCase(),
}));
const digits = '0123456789'.split('').map((d) => ({ label: d, code: `Digit${d}`, text: d }));

const rest = [
  // Punctuation (9)
  { label: 'apos', code: 'Quote', text: "'" },
  { label: 'backslash', code: 'Backslash', text: '\\' },
  { label: 'bracketclose', code: 'BracketRight', text: ']' },
  { label: 'bracketopen', code: 'BracketLeft', text: '[' },
  { label: 'comma', code: 'Comma', text: ',' },
  { label: 'dot', code: 'Period', text: '.' },
  { label: 'equal', code: 'Equal', text: '=' },
  { label: 'semicolon', code: 'Semicolon', text: ';' },
  { label: 'slash', code: 'Slash', text: '/' },
  // Dash (1)
  { label: 'dash', code: 'Minus', text: '-' },
  // Editing and control (6)
  { label: 'caps', code: 'CapsLock', text: 'caps lock' },
  { label: 'delete', code: 'Backspace', text: 'delete' },
  { label: 'enter', code: 'Enter', text: 'return' },
  { label: 'esc', code: 'Escape', text: 'esc' },
  { label: 'space', code: 'Space', text: 'space' },
  { label: 'tab', code: 'Tab', text: 'tab' },
  // Modifiers (7)
  { label: 'ctrl', code: 'ControlLeft', text: 'control' },
  { label: 'lalt', code: 'AltLeft', text: 'left option' },
  { label: 'ralt', code: 'AltRight', text: 'right option' },
  { label: 'lcmd', code: 'MetaLeft', text: 'left command' },
  { label: 'rcmd', code: 'MetaRight', text: 'right command' },
  { label: 'lshift', code: 'ShiftLeft', text: 'left shift' },
  { label: 'rshift', code: 'ShiftRight', text: 'right shift' },
  // Arrows (4)
  { label: 'up', code: 'ArrowUp', text: '↑ up' },
  { label: 'down', code: 'ArrowDown', text: '↓ down' },
  { label: 'left', code: 'ArrowLeft', text: '← left' },
  { label: 'right', code: 'ArrowRight', text: '→ right' },
];

export const KEYS = Object.freeze([...letters, ...digits].map(Object.freeze));
export const OTHER_KEYS = Object.freeze(rest.map(Object.freeze)); // not recorded
export const KEY_LABELS = Object.freeze(KEYS.map((k) => k.label));

const byCode = new Map(KEYS.map((k) => [k.code, k]));
const byLabel = new Map(KEYS.map((k) => [k.label, k]));

export function keyByCode(code) { return byCode.get(code) || null; }
export function keyByLabel(label) { return byLabel.get(label) || null; }

// MacBook keyboard picture (US layout). Each cell: [label or null, text, width].
// Cells with null label are drawn but never recorded.
export const KEYBOARD_ROWS = [
  [['esc', 'esc', 1.5], [null, 'F1', 1], [null, 'F2', 1], [null, 'F3', 1], [null, 'F4', 1],
    [null, 'F5', 1], [null, 'F6', 1], [null, 'F7', 1], [null, 'F8', 1], [null, 'F9', 1],
    [null, 'F10', 1], [null, 'F11', 1], [null, 'F12', 1], [null, '', 1]],
  [[null, '`', 1], ['1', '1', 1], ['2', '2', 1], ['3', '3', 1], ['4', '4', 1], ['5', '5', 1],
    ['6', '6', 1], ['7', '7', 1], ['8', '8', 1], ['9', '9', 1], ['0', '0', 1], ['dash', '-', 1],
    ['equal', '=', 1], ['delete', 'delete', 1.5]],
  [['tab', 'tab', 1.5], ['q', 'Q', 1], ['w', 'W', 1], ['e', 'E', 1], ['r', 'R', 1], ['t', 'T', 1],
    ['y', 'Y', 1], ['u', 'U', 1], ['i', 'I', 1], ['o', 'O', 1], ['p', 'P', 1],
    ['bracketopen', '[', 1], ['bracketclose', ']', 1], ['backslash', '\\', 1]],
  [['caps', 'caps', 1.8], ['a', 'A', 1], ['s', 'S', 1], ['d', 'D', 1], ['f', 'F', 1], ['g', 'G', 1],
    ['h', 'H', 1], ['j', 'J', 1], ['k', 'K', 1], ['l', 'L', 1], ['semicolon', ';', 1],
    ['apos', "'", 1], ['enter', 'return', 1.7]],
  [['lshift', 'shift', 2.3], ['z', 'Z', 1], ['x', 'X', 1], ['c', 'C', 1], ['v', 'V', 1],
    ['b', 'B', 1], ['n', 'N', 1], ['m', 'M', 1], ['comma', ',', 1], ['dot', '.', 1],
    ['slash', '/', 1], ['rshift', 'shift', 2.2]],
  [[null, 'fn', 1], ['ctrl', 'control', 1], ['lalt', 'option', 1], ['lcmd', 'command', 1.3],
    ['space', '', 5.2], ['rcmd', 'command', 1.3], ['ralt', 'option', 1],
    ['left', '←', 1], ['updown', null, 1], ['right', '→', 1]],
];
