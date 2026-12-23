// Helpers over File System Access directory handles. Only the subset of the
// API that the tests' in-memory fake also implements is used here.

export async function sha256Hex(bytes) {
  const d = await crypto.subtle.digest('SHA-256', bytes);
  return [...new Uint8Array(d)].map((b) => b.toString(16).padStart(2, '0')).join('');
}

const notFound = (e) => e && (e.name === 'NotFoundError' || e.name === 'TypeMismatchError');

export async function getDir(root, parts, create = true) {
  let d = root;
  for (const p of parts) d = await d.getDirectoryHandle(p, { create });
  return d;
}

export async function tryGetDir(root, parts) {
  try { return await getDir(root, parts, false); } catch (e) { if (notFound(e)) return null; throw e; }
}

export async function tryGetFile(dir, name) {
  if (!dir) return null;
  try { return await dir.getFileHandle(name); } catch (e) { if (notFound(e)) return null; throw e; }
}

export async function listEntries(dir) {
  const out = [];
  if (!dir) return out;
  for await (const h of dir.values()) out.push({ name: h.name, kind: h.kind, handle: h });
  return out;
}

export async function readBytes(fileHandle) {
  const f = await fileHandle.getFile();
  return new Uint8Array(await f.arrayBuffer());
}

export async function readTextIfExists(dir, name) {
  const h = await tryGetFile(dir, name);
  if (!h) return null;
  return new TextDecoder().decode(await readBytes(h));
}

async function writeRaw(dir, name, data) {
  const h = await dir.getFileHandle(name, { create: true });
  const w = await h.createWritable(); // written to a temporary file, swapped in on close
  try { await w.write(data); await w.close(); } catch (e) { try { await w.abort(); } catch { /* ignore */ } throw e; }
  return h;
}

export class FileExistsError extends Error {
  constructor(name) { super(`File already exists: ${name}`); this.name = 'FileExistsError'; }
}

export class ChecksumError extends Error {
  constructor(name) { super(`Checksum mismatch after writing ${name}`); this.name = 'ChecksumError'; }
}

/**
 * Write bytes, read them back and compare checksums. Refuses to replace an
 * existing file unless overwrite is set. Returns the checksum.
 */
export async function writeVerified(dir, name, bytes, { overwrite = false, checksum = null } = {}) {
  const sum = checksum ?? await sha256Hex(bytes);
  if (!overwrite && await tryGetFile(dir, name)) throw new FileExistsError(name);
  const h = await writeRaw(dir, name, bytes);
  const back = await sha256Hex(await readBytes(h));
  if (back !== sum) throw new ChecksumError(name);
  return sum;
}

export async function writeText(dir, name, text) {
  await writeRaw(dir, name, new TextEncoder().encode(text));
}

// Copy, verify, then delete the source. Never replaces an existing target.
export async function moveVerified(fromDir, fromName, toDir, toName) {
  const src = await fromDir.getFileHandle(fromName);
  const bytes = await readBytes(src);
  const sum = await sha256Hex(bytes);
  const existing = await tryGetFile(toDir, toName);
  if (existing) {
    if (await sha256Hex(await readBytes(existing)) !== sum) throw new FileExistsError(toName);
  } else {
    await writeVerified(toDir, toName, bytes, { checksum: sum });
  }
  await fromDir.removeEntry(fromName);
  return sum;
}
