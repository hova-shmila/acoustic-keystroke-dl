// Recording protocol, user settings and quality limits.

export const APP_VERSION = '1.2.0';

// A take: count down (recorded, silent), START, the typer presses the key
// `presses` times at their own pace, STOP, a little more silence.
export const DEFAULT_SETTINGS = Object.freeze({
  presses: 10,
  preSilenceMs: 2000,   // the 2-1 countdown before START
  postSilenceMs: 500,   // recording continues this long after the last press (a clip needs ~0.3 s)
});

export const SETTING_LIMITS = Object.freeze({
  presses: { min: 5, max: 50, step: 1 },
  preSilenceMs: { min: 2000, max: 10000, step: 100 },
  postSilenceMs: { min: 500, max: 10000, step: 100 },
});

// Only for the drive space estimate: a typical own-pace press.
export const ESTIMATED_PRESS_MS = 1000;

// Starting values; tune them in the pilot.
export const QUALITY = Object.freeze({
  earlyToleranceMs: 500,    // a press more than 0.5 s before START is ignored (warning)
  idleTimeoutMs: 10000,     // reminder on screen after 10 s without a press
  minGapMs: 409,            // warning: presses closer than one clip (9,000 samples at 22 kHz)
  lengthToleranceMs: 100,   // audio length vs wall clock
  clipLevel: 0.99,          // any |sample| >= 99% of full scale: warning, clip marked review
  longHoldMs: 180,          // warning
  backgroundWarnDb: 6,      // warning: background louder than usual
  // Press levels are compared with the background's loud end (99.9th
  // percentile of |sample|), measured in the countdown and just before each
  // press (350 to 100 ms before it); the quieter of the two is used.
  weakPressDb: 10,          // warning: peak less than 10 dB above background
  noSoundDb: 2,             // clip marked review ("no sound"): peak less than 2 dB above background
  localBackgroundFromMs: 350,
  localBackgroundToMs: 100,
  onsetBeforeMs: 100,       // search for the first rise from press-100 ms ...
  onsetAfterMs: 250,        // ... to press+250 ms
  onsetFraction: 0.3,       // "clear rise": 30% of the way from background to window peak
  peakSearchMs: 40,         // loudest point within 40 ms either side
  unclearRatio: 0.9,        // a second peak at >= 90% of the max ...
  unclearSeparationMs: 10,  // ... and >= 10 ms away makes the clip "review"
  backgroundSkipMs: 50,     // background measured from 50 ms ...
  backgroundGuardMs: 300,   // ... to 300 ms before the first press
});

export const CLIP = Object.freeze({
  sampleRate: 22000,
  bitDepth: 16,
  before: 5000,
  after: 4000,
  get length() { return this.before + this.after; },
});

export const RAW_FORMAT = Object.freeze({ preferredSampleRate: 48000, bitDepth: 24, channels: 1 });

export const BREAK_AFTER_MS = 15 * 60 * 1000;

export function validateSettings(input) {
  const errors = [];
  const out = {};
  for (const [name, lim] of Object.entries(SETTING_LIMITS)) {
    const v = Number(input?.[name] ?? DEFAULT_SETTINGS[name]);
    if (!Number.isFinite(v)) { errors.push(`${name} must be a number`); continue; }
    if (name === 'presses' && !Number.isInteger(v)) errors.push('presses must be a whole number');
    if (v < lim.min || v > lim.max) errors.push(`${name} must be between ${lim.min} and ${lim.max}`);
    out[name] = v;
  }
  return { ok: errors.length === 0, errors, settings: out };
}

// Longest possible take: the recording is stopped earlier, after the last press.
export function maxTakeMs(s, q = QUALITY) {
  return s.preSilenceMs + s.presses * q.idleTimeoutMs + s.postSilenceMs + 1000;
}

// Typical take length at an own pace of about one press per second.
export function estimatedTakeMs(s) {
  return s.preSilenceMs + s.presses * ESTIMATED_PRESS_MS + s.postSilenceMs;
}

// Raw audio bytes for one typer (one take per key), plus clips (estimate).
export function bytesPerTyper(s, sampleRate = RAW_FORMAT.preferredSampleRate, keys = 36) {
  const raw = Math.round((estimatedTakeMs(s) / 1000) * sampleRate) * 3 + 44;
  const clip = CLIP.length * 2 + 44;
  return keys * (raw + s.presses * clip);
}

export function sameSettings(a, b) {
  return Object.keys(SETTING_LIMITS).every((k) => Number(a?.[k]) === Number(b?.[k]));
}
