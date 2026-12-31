import { test, assert } from './harness.js';
import {
  sanitizeTyperName, sameTyperName, findTyperFolder, clipFileName, parseClipNumber,
  rawFileName, rejectedFileName, isPortableFileName, isTyperFolderName,
} from '../js/names.js';
import { KEYS, KEY_LABELS, OTHER_KEYS, keyByCode } from '../js/keys.js';

const SPEC_LABELS = [...'abcdefghijklmnopqrstuvwxyz'.split(''), ...'0123456789'.split('')];
const OTHER_LABELS = [
  'apos', 'backslash', 'bracketclose', 'bracketopen', 'comma', 'dot', 'equal', 'semicolon', 'slash',
  'dash', 'caps', 'delete', 'enter', 'esc', 'space', 'tab',
  'ctrl', 'lalt', 'ralt', 'lcmd', 'rcmd', 'lshift', 'rshift', 'up', 'down', 'left', 'right',
];

test('keys: exactly the 36 alphanumeric labels, letters then digits', () => {
  assert.equal(KEYS.length, 36);
  assert.deepEqual([...KEY_LABELS], SPEC_LABELS);
});

test('keys: the other 27 R-ASCA keys are listed but not recorded', () => {
  assert.deepEqual(OTHER_KEYS.map((k) => k.label), OTHER_LABELS);
  for (const k of OTHER_KEYS) assert.equal(keyByCode(k.code), null, k.label);
});

test('keys: physical codes are unique', () => {
  assert.equal(new Set(KEYS.map((k) => k.code)).size, 36);
  assert.equal(new Set([...KEYS, ...OTHER_KEYS].map((k) => k.code)).size, 63);
  assert.equal(keyByCode('KeyA').label, 'a');
  assert.equal(keyByCode('Digit0').label, '0');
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

test('all 360 clip names and 36 raw names are unique and portable (macOS, Windows, exFAT)', () => {
  const names = new Set();
  for (const k of KEYS) {
    assert.ok(isPortableFileName(k.label), k.label);
    assert.ok(isPortableFileName(rawFileName(k.label)));
    for (let i = 1; i <= 10; i++) {
      const n = clipFileName(k.label, i);
      assert.ok(isPortableFileName(n), n);
      assert.equal(parseClipNumber(n, k.label), i);
      names.add(n.toLowerCase());
    }
  }
  assert.equal(names.size, 360);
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
