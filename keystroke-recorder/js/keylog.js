// Key log for one take. Pure logic: the caller feeds key events whose times
// are already converted to ms in the audio time base (ms from the first
// recorded sample).
//
// The typer presses at their own pace after START. The log counts the
// presses of the prompted key. Nothing the typer does fails the take: a wrong
// key, an extra press or a press well before START is ignored (no clip) and
// noted as a warning, and a long pause only shows a reminder (`idle`). Only the
// caller fails a take (window lost focus, microphone lost).

export class TakeKeyLog {
  /**
   * @param {object} o
   * @param {string} o.targetCode KeyboardEvent.code of the prompted key
   * @param {number} o.planned number of presses
   * @param {number} o.startMs when START is shown (audio ms)
   * @param {number} o.earlyToleranceMs a press earlier than START minus this is ignored
   * @param {number} o.idleTimeoutMs after this long without a press, `idle` is true (reminder)
   */
  constructor({ targetCode, planned, startMs, earlyToleranceMs, idleTimeoutMs }) {
    this.targetCode = targetCode;
    this.planned = planned;
    this.startMs = startMs;
    this.earlyToleranceMs = earlyToleranceMs;
    this.idleTimeoutMs = idleTimeoutMs;
    this.presses = []; // {code, pressMs, releaseMs|null}: the counted presses
    this.ignored = []; // {code, pressMs, reason}: presses that give no clip
    this.failure = null;
    this.idle = false;
  }

  get count() { return this.presses.length; }
  get complete() { return !this.failure && this.presses.length === this.planned; }
  get lastPressMs() { return this.presses.length ? this.presses[this.presses.length - 1].pressMs : null; }

  /**
   * @param {{type:'keydown'|'keyup', code:string, repeat?:boolean, audioMs:number}} ev
   * @returns {string|null} a fail reason (only after fail()), or null
   */
  handle(ev) {
    if (this.failure) return this.failure;
    if (ev.repeat) return null; // R9: auto-repeat while held

    // Caps Lock in Chrome on macOS: key-down when it turns on, key-up when it
    // turns off, no release. Either event is one press (R10).
    if (ev.code === 'CapsLock') {
      if (ev.type === 'keydown' || ev.type === 'keyup') return this.#press(ev.code, ev.audioMs, true);
      return null;
    }
    if (ev.type === 'keydown') return this.#press(ev.code, ev.audioMs, false);
    if (ev.type === 'keyup') {
      for (let i = this.presses.length - 1; i >= 0; i--) {
        const p = this.presses[i];
        if (p.releaseMs === null && !p.noRelease && p.code === ev.code) {
          p.releaseMs = ev.audioMs;
          break;
        }
      }
    }
    return null;
  }

  // Called regularly with the current audio time: sets `idle` after a long
  // pause (the page shows a reminder). Never fails the take.
  check(nowAudioMs) {
    if (this.failure) return this.failure;
    const since = this.lastPressMs ?? this.startMs;
    this.idle = this.presses.length < this.planned && nowAudioMs > since + this.idleTimeoutMs;
    return null;
  }

  #press(code, audioMs, noRelease) {
    let reason = null;
    if (code !== this.targetCode) reason = 'wrong key';
    else if (this.presses.length >= this.planned) reason = 'extra press';
    else if (audioMs < this.startMs - this.earlyToleranceMs) reason = 'before START';
    if (reason) { this.ignored.push({ code, pressMs: audioMs, reason }); return null; }
    this.presses.push({ code, pressMs: audioMs, releaseMs: null, noRelease });
    return null;
  }

  // Ends the take with a reason (used by the caller only).
  fail(reason) {
    if (!this.failure) this.failure = reason;
    return this.failure;
  }

  // Warnings for the ignored presses.
  ignoredWarnings() {
    return this.ignored.map((x) => `${x.reason} ignored (${x.code} at ${(x.pressMs / 1000).toFixed(2)} s)`);
  }

  // Warning: key held longer than the limit.
  longHolds(limitMs) {
    return this.presses
      .map((p, i) => ({ n: i + 1, hold: p.releaseMs === null ? null : p.releaseMs - p.pressMs }))
      .filter((x) => x.hold !== null && x.hold > limitMs);
  }
}
