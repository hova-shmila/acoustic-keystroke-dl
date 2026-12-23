import { test, assert } from './harness.js';
import {
  sanitizeTyperName, sameTyperName, findTyperFolder, clipFileName, parseClipNumber,
  rawFileName, rejectedFileName, isPortableFileName, isTyperFolderName,
} from '../js/names.js';
import { KEYS, KEY_LABELS, keyByCode } from '../js/keys.js';

const SPEC_LABELS = [
  ...'abcdefghijklmnopqrstuvwxyz'.split(''), ...'0123456789'.split(''),
  'apos', 'backslash', 'bracketclose', 'bracketopen', 'comma', 'dot', 'equal', 'semicolon', 'slash',
  'dash', 'caps', 'delete', 'enter', 'esc', 'space', 'tab',
  'ctrl', 'lalt', 'ralt', 'lcmd', 'rcmd', 'lshift', 'rshift', 'up', 'down', 'left', 'right',
];

test('keys: exactly the 63 labels of the requirements, in order', () => {
  assert.equal(KEYS.length, 63);
  assert.deepEqual([...KEY_LABELS], SPEC_LABELS);
});

test('keys: physical codes are unique, left and right modifiers differ', () => {
  assert.equal(new Set(KEYS.map((k) => k.code)).size, 63);
  assert.equal(keyByCode('ShiftLeft').label, 'lshift');
  assert.equal(keyByCode('ShiftRight').label, 'rshift');
  assert.equal(keyByCode('MetaLeft').label, 'lcmd');
  assert.equal(keyByCode('MetaRight').label, 'rcmd');
  assert.equal(keyByCode('AltLeft').label, 'lalt');
  assert.equal(keyByCode('AltRight').label, 'ralt');
  assert.equal(keyByCode('Backspace').label, 'delete');
  assert.equal(keyByCode('Minus').label, 'dash');
});

test('clip file names: <key>_<n>.wav, 1-based', () => {
  assert.equal(clipFileName('a', 1), 'a_1.wav');
  assert.equal(clipFileName('space', 15), 'space_15.wav');
  assert.equal(rawFileName('lshift'), 'lshift.wav');
  assert.equal(rejectedFileName('a', 1), 'a_take01.wav');
  assert.equal(rejectedFileName('a', 12), 'a_take12.wav');
  assert.equal(rejectedFileName('a', 3, 2), 'a_take03_2.wav');
});

test('clip numbers are parsed only from exact clip names of that key', () => {
  assert.equal(parseClipNumber('a_1.wav', 'a'), 1);
  assert.equal(parseClipNumber('a_15.wav', 'a'), 15);
  assert.equal(parseClipNumber('a_01.wav', 'a'), null);
  assert.equal(parseClipNumber('a_0.wav', 'a'), null);
  assert.equal(parseClipNumber('a_take01.wav', 'a'), null);
  assert.equal(parseClipNumber('a_1.wav.tmp', 'a'), null);
  assert.equal(parseClipNumber('ab_1.wav', 'a'), null);
  assert.equal(parseClipNumber('._a_1.wav', 'a'), null); // macOS metadata files on exFAT
  assert.equal(parseClipNumber('lshift_3.wav', 'lshift'), 3);
});

test('all 945 clip names and 63 raw names are unique and portable (macOS, Windows, exFAT)', () => {
  const names = new Set();
  for (const k of KEYS) {
    assert.ok(isPortableFileName(k.label), k.label);
    assert.ok(isPortableFileName(rawFileName(k.label)));
    for (let i = 1; i <= 15; i++) {
      const n = clipFileName(k.label, i);
      assert.ok(isPortableFileName(n), n);
      assert.equal(parseClipNumber(n, k.label), i);
      names.add(n.toLowerCase());
    }
  }
  assert.equal(names.size, 945);
});

test('typer names: English', () => {
  assert.equal(sanitizeTyperName('Dana-2_b').name, 'Dana-2_b');
});

test('typer names: characters not allowed in folder names are replaced', () => {
  assert.equal(sanitizeTyperName('a/b:c').name, 'a_b_c');
  assert.equal(sanitizeTyperName('x<>|?*"y').name, 'x______y');
  assert.equal(sanitizeTyperName('dana.').name, 'dana');
  assert.equal(sanitizeTyperName('.hidden').name, '_hidden');
  assert.equal(sanitizeTyperName('CON').name, 'CON_');
  assert.ok(isPortableFileName(sanitizeTyperName('a/b:c?').name));
  assert.equal(sanitizeTyperName('x'.repeat(100)).name.length, 64);
});

test('typer names: _raw and empty names are refused', () => {
  assert.equal(sanitizeTyperName('_raw').ok, false);
  assert.equal(sanitizeTyperName('_RAW').ok, false);
  assert.equal(sanitizeTyperName(' _raw ').ok, false);
  assert.equal(sanitizeTyperName('').ok, false);
  assert.equal(sanitizeTyperName('   ').ok, false);
  assert.equal(sanitizeTyperName('///').ok, false);
  assert.equal(isTyperFolderName('_raw'), false);
  assert.equal(isTyperFolderName('.Trashes'), false);
  assert.equal(isTyperFolderName('Dana'), true);
});

test('typer names: same folder regardless of case (never mix two typers)', () => {
  assert.ok(sameTyperName('Dana', 'dana'));
  assert.ok(!sameTyperName('Dana', 'Dan'));

});
