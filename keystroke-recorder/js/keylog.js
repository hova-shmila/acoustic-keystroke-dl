// Key log for one take. Pure logic: the caller feeds key events whose times
// are already converted to ms in the audio time base (ms from the first
// recorded sample).
//
// The typer presses at their own pace after START. The log counts the
// presses and fails the take at once on a wrong key, an extra press, a press
// well before START, or a long pause.

export class TakeKeyLog {
  /**
   * @param {object} o
   * @param {string} o.targetCode KeyboardEvent.code of the prompted key
   * @param {number} o.planned number of presses
   * @param {number} o.startMs when START is shown (audio ms)
   * @param {number} o.earlyToleranceMs a first press earlier than START minus this fails
   * @param {number} o.idleTimeoutMs fail when no press comes for this long
   */
  constructor({ targetCode, planned, startMs, earlyToleranceMs, idleTimeoutMs }) {
    this.targetCode = targetCode;
    this.planned = planned;
    this.startMs = startMs;
    this.earlyToleranceMs = earlyToleranceMs;
    this.idleTimeoutMs = idleTimeoutMs;
    this.presses = []; // {code, pressMs, releaseMs|null}
    this.failure = null;
  }

  get count() { return this.presses.length; }
  get complete() { return !this.failure && this.presses.length === this.planned; }
  get lastPressMs() { return this.presses.length ? this.presses[this.presses.length - 1].pressMs : null; }

  /**
   * @param {{type:'keydown'|'keyup', code:string, repeat?:boolean, audioMs:number}} ev
   * @returns {string|null} a fail reason, or null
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
        if (p.code === ev.code && p.releaseMs === null && !p.noRelease) {
          p.releaseMs = ev.audioMs;
          break;
        }
      }
    }
    return null;
  }

  // Called regularly with the current audio time: fails on a long pause.
  check(nowAudioMs) {
    if (this.failure) return this.failure;
    if (this.presses.length >= this.planned) return null;
    const since = this.lastPressMs ?? this.startMs;
    if (nowAudioMs > since + this.idleTimeoutMs) {
      const s = Math.round(this.idleTimeoutMs / 1000);
      return this.#fail(`No press for ${s} s (${this.presses.length} of ${this.planned} pressed).`);
    }
    return null;
  }

  #press(code, audioMs, noRelease) {
    const press = { code, pressMs: audioMs, releaseMs: null, noRelease };
    this.presses.push(press);
    const n = this.presses.length;
    if (code !== this.targetCode) return this.#fail(`Wrong key pressed (${code}).`);
    if (n > this.planned) return this.#fail(`Too many presses (more than ${this.planned}).`);
    if (audioMs < this.startMs - this.earlyToleranceMs) return this.#fail('Pressed before START.');
    return null;
  }

  #fail(reason) {
    this.failure = reason;
    return reason;
  }

  // Warning: key held longer than the limit.
  longHolds(limitMs) {
    return this.presses
      .map((p, i) => ({ n: i + 1, hold: p.releaseMs === null ? null : p.releaseMs - p.pressMs }))
      .filter((x) => x.hold !== null && x.hold > limitMs);
  }
}
