// Microphone capture with an AudioWorklet (raw samples, no MediaRecorder).

import { RAW_FORMAT } from './protocol.js';

// The worklet is loaded from a Blob, so the page needs no extra request
// after it has loaded (works offline).
const WORKLET_SOURCE = `
class CaptureProcessor extends AudioWorkletProcessor {
  constructor() {
    super();
    this.active = false;
    this.port.onmessage = (e) => {
      const m = e.data;
      if (m.cmd === 'start') {
        this.active = true; this.target = m.frames; this.got = 0; this.started = false;
        this.buf = new Float32Array(4096); this.fill = 0; this.missing = 0; this.lastFrame = null;
      } else if (m.cmd === 'limit') {
        // Stop after this many frames of audio (counted on the audio clock).
        if (this.active) this.target = Math.max(this.got, Math.min(this.target, m.frames));
      } else if (m.cmd === 'stop') {
        if (this.active) { this.flush(); this.active = false; this.port.postMessage({ type: 'stopped', frames: this.got, missing: this.missing }); }
      }
    };
  }
  flush() {
    if (this.fill) { const d = this.buf.slice(0, this.fill); this.port.postMessage({ type: 'chunk', data: d }, [d.buffer]); this.fill = 0; }
  }
  process(inputs) {
    if (!this.active) return true;
    const ch = inputs[0] && inputs[0][0];
    const len = ch ? ch.length : 128;
    if (!this.started) { this.started = true; this.port.postMessage({ type: 'started', frame: currentFrame, time: currentTime }); }
    if (this.lastFrame !== null && currentFrame !== this.lastFrame + len) this.missing += Math.max(0, currentFrame - this.lastFrame - len);
    this.lastFrame = currentFrame;
    if (!ch) this.missing += len;
    const take = Math.min(len, this.target - this.got);
    for (let i = 0; i < take; i++) {
      this.buf[this.fill++] = ch ? ch[i] : 0;
      if (this.fill === this.buf.length) this.flush();
    }
    this.got += take;
    if (this.got >= this.target) { this.flush(); this.active = false; this.port.postMessage({ type: 'done', frames: this.got, missing: this.missing }); }
    return true;
  }
}
registerProcessor('keystroke-capture', CaptureProcessor);
`;

export const AUDIO_CONSTRAINTS = { echoCancellation: false, noiseSuppression: false, autoGainControl: false };

export async function listMicrophones() {
  const all = await navigator.mediaDevices.enumerateDevices();
  return all.filter((d) => d.kind === 'audioinput');
}

export class Recorder {
  constructor() { this.ctx = null; this.stream = null; this.node = null; this.track = null; }

  /** Opens the microphone. Returns the device label, settings and warnings (R3). */
  async open(deviceId) {
    await this.close();
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        ...(deviceId ? { deviceId: { exact: deviceId } } : {}),
        ...AUDIO_CONSTRAINTS,
        channelCount: { ideal: 1 },
        sampleRate: { ideal: RAW_FORMAT.preferredSampleRate },
      },
    });
    this.track = this.stream.getAudioTracks()[0];
    try { this.ctx = new AudioContext({ sampleRate: RAW_FORMAT.preferredSampleRate, latencyHint: 'interactive' }); } catch { this.ctx = new AudioContext(); }
    const url = URL.createObjectURL(new Blob([WORKLET_SOURCE], { type: 'text/javascript' }));
    try { await this.ctx.audioWorklet.addModule(url); } finally { URL.revokeObjectURL(url); }
    const src = this.ctx.createMediaStreamSource(this.stream);
    this.node = new AudioWorkletNode(this.ctx, 'keystroke-capture', { numberOfInputs: 1, numberOfOutputs: 1, channelCount: 1, channelCountMode: 'explicit', channelInterpretation: 'speakers' });
    // The node must be connected to the output to be processed; gain 0 = silent.
    const mute = this.ctx.createGain();
    mute.gain.value = 0;
    src.connect(this.node).connect(mute).connect(this.ctx.destination);
    await this.ctx.resume();
    const settings = this.track.getSettings();
    const warnings = [];
    for (const k of Object.keys(AUDIO_CONSTRAINTS)) {
      if (settings[k] === true) warnings.push(`${k} is still on`);
    }
    return { label: this.track.label, deviceId: settings.deviceId, groupId: settings.groupId, settings, sampleRate: this.ctx.sampleRate, warnings };
  }

  get sampleRate() { return this.ctx?.sampleRate ?? 0; }
  get live() { return !!this.track && this.track.readyState === 'live' && this.ctx?.state === 'running'; }

  /**
   * Records up to `maxFrames` samples, until stop() is called. Returns a controller:
   *  started: Promise<{frame, perfAtStart}> (perf time of the first sample)
   *  done: Promise<{samples, missing, wallMs, complete, audioClock}> (audioClock:
   *        key times were read on the audio clock)
   *  stop(): ends the recording now (keeps what was recorded)
   *  stopAfterMs(ms): ends the recording once it holds `ms` of audio
   *  audioMsAt(perf): converts a performance.now()/event.timeStamp to ms of audio
   */
  record(maxFrames) {
    const port = this.node.port;
    const ctx = this.ctx;
    const sr = ctx.sampleRate;
    const chunks = [];
    let perfStart = null, perfStartMsg = null, startFrame = null;
    let useAudioClock = null; // chosen at the first audioMsAt call
    let resolveStarted, resolveDone;
    const started = new Promise((r) => { resolveStarted = r; });
    const done = new Promise((r) => { resolveDone = r; });

    const finish = (m, complete) => {
      const perfDone = performance.now();
      port.onmessage = null;
      const total = chunks.reduce((a, c) => a + c.length, 0);
      const samples = new Float32Array(total);
      let o = 0;
      for (const c of chunks) { samples.set(c, o); o += c.length; }
      // Wall time between the "started" and the final message: both reach
      // this thread with about the same delay, so it matches the audio length
      // unless the audio was interrupted.
      resolveDone({
        samples, missing: m.missing, complete, wallMs: perfStartMsg === null ? null : perfDone - perfStartMsg,
        audioClock: useAudioClock === true,
      });
    };

    port.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'started') {
        perfStartMsg = performance.now();
        // ctx.currentTime has moved on since the first sample was rendered:
        // step back by that amount. A constant input delay remains; the
        // median press-to-sound delay removes it when cutting.
        perfStart = perfStartMsg - Math.max(0, ctx.currentTime - m.frame / sr) * 1000;
        startFrame = m.frame;
        resolveStarted({ frame: m.frame, perfAtStart: perfStart });
      } else if (m.type === 'chunk') {
        chunks.push(m.data);
      } else if (m.type === 'done') {
        finish(m, true);
      } else if (m.type === 'stopped') {
        finish(m, false);
      }
    };
    port.postMessage({ cmd: 'start', frames: maxFrames });
    // Times are read on the audio clock: getOutputTimestamp() pairs a moment
    // of the audio clock with performance.now(), and is read at each call, so
    // an audio clock that runs slower than the system clock (seen in Chrome on
    // Windows) does not move the key times away from the sound. Without it,
    // the time since the first sample on the system clock is used. Both carry
    // a constant delay that the median press-to-sound delay removes.
    const audioClockMs = (perf) => {
      const ts = typeof ctx.getOutputTimestamp === 'function' ? ctx.getOutputTimestamp() : null;
      if (!ts || !(ts.performanceTime > 0) || !Number.isFinite(ts.contextTime)) return null;
      return (ts.contextTime + (perf - ts.performanceTime) / 1000 - startFrame / sr) * 1000;
    };
    return {
      started,
      done,
      stop: () => port.postMessage({ cmd: 'stop' }),
      stopAfterMs: (ms) => port.postMessage({ cmd: 'limit', frames: Math.ceil((ms * sr) / 1000) }),
      audioMsAt: (perf) => {
        if (perfStart === null) return null;
        // One clock for the whole take, chosen at the first call.
        if (useAudioClock === null) useAudioClock = audioClockMs(perf) !== null;
        return (useAudioClock ? audioClockMs(perf) : null) ?? perf - perfStart;
      },
    };
  }

  async close() {
    try { this.stream?.getTracks().forEach((t) => t.stop()); } catch { /* ignore */ }
    try { await this.ctx?.close(); } catch { /* ignore */ }
    this.ctx = null; this.stream = null; this.node = null; this.track = null;
  }
}
