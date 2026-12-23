// In-memory stand-in for File System Access directory handles: the subset the
// app uses. Names are case-insensitive, like macOS and exFAT. Setting
// `drive.connected = false` makes every call fail like an unplugged drive.

const err = (name, msg) => Object.assign(new Error(msg), { name });

export class FakeDrive { constructor() { this.connected = true; this.writes = 0; } }

class FakeFile {
  constructor(drive, name) { this.drive = drive; this.kind = 'file'; this.name = name; this.data = new Uint8Array(0); }
  #check() { if (!this.drive.connected) throw err('NotFoundError', 'drive disconnected'); }
  async getFile() { this.#check(); return new Blob([this.data]); }
  async createWritable() {
    this.#check();
    const parts = [];
    return {
      write: async (d) => { this.#check(); parts.push(typeof d === 'string' ? new TextEncoder().encode(d) : new Uint8Array(d.buffer ? d.buffer.slice(d.byteOffset, d.byteOffset + d.byteLength) : d)); },
      close: async () => {
        this.#check();
        const len = parts.reduce((a, p) => a + p.length, 0);
        const all = new Uint8Array(len);
        let o = 0;
        for (const p of parts) { all.set(p, o); o += p.length; }
        this.data = all; // swapped in on close, like Chrome
        this.drive.writes++;
      },
      abort: async () => {},
    };
  }
}

export class FakeDir {
  constructor(drive = new FakeDrive(), name = 'ChosenFolder') {
    this.drive = drive; this.kind = 'directory'; this.name = name; this.children = new Map();
  }
  #check() { if (!this.drive.connected) throw err('NotFoundError', 'drive disconnected'); }
  #get(name) { return this.children.get(name.toLowerCase()); }
  async getDirectoryHandle(name, { create = false } = {}) {
    this.#check();
    const c = this.#get(name);
    if (c) { if (c.kind !== 'directory') throw err('TypeMismatchError', 'not a directory'); return c; }
    if (!create) throw err('NotFoundError', `${name} not found`);
    const d = new FakeDir(this.drive, name);
    this.children.set(name.toLowerCase(), d);
    return d;
  }
  async getFileHandle(name, { create = false } = {}) {
    this.#check();
    const c = this.#get(name);
    if (c) { if (c.kind !== 'file') throw err('TypeMismatchError', 'not a file'); return c; }
    if (!create) throw err('NotFoundError', `${name} not found`);
    const f = new FakeFile(this.drive, name);
    this.children.set(name.toLowerCase(), f);
    return f;
  }
  async removeEntry(name) {
    this.#check();
    if (!this.#get(name)) throw err('NotFoundError', `${name} not found`);
    this.children.delete(name.toLowerCase());
  }
  async *values() { this.#check(); for (const c of [...this.children.values()]) yield c; }
  async queryPermission() { return 'granted'; }
  async requestPermission() { return 'granted'; }

  // Test helpers (not part of the browser API).
  path(p) {
    let d = this;
    for (const part of p.split('/')) { d = d?.children.get(part.toLowerCase()); }
    return d ?? null;
  }
  list(p = '') {
    const d = p ? this.path(p) : this;
    return d && d.kind === 'directory' ? [...d.children.values()].map((c) => c.name).sort() : [];
  }
  text(p) { const f = this.path(p); return f ? new TextDecoder().decode(f.data) : null; }
}
