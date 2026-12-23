// A tiny test runner for the browser (no installs).

const tests = [];
export function test(name, fn) { tests.push({ name, fn }); }

class AssertionError extends Error {}
const fmt = (v) => { try { return JSON.stringify(v); } catch { return String(v); } };

export const assert = {
  ok(v, msg) { if (!v) throw new AssertionError(msg || `expected truthy, got ${fmt(v)}`); },
  equal(a, b, msg) { if (a !== b) throw new AssertionError(`${msg ? `${msg}: ` : ''}expected ${fmt(b)}, got ${fmt(a)}`); },
  deepEqual(a, b, msg) { if (fmt(a) !== fmt(b)) throw new AssertionError(`${msg ? `${msg}: ` : ''}expected ${fmt(b)}, got ${fmt(a)}`); },
  near(a, b, tol, msg) { if (!(Math.abs(a - b) <= tol)) throw new AssertionError(`${msg ? `${msg}: ` : ''}expected ${b} ± ${tol}, got ${a}`); },
  match(s, re, msg) { if (!re.test(String(s))) throw new AssertionError(`${msg ? `${msg}: ` : ''}${fmt(s)} does not match ${re}`); },
  async rejects(fn, msg) {
    try { await fn(); } catch { return; }
    throw new AssertionError(msg || 'expected a rejection');
  },
};

export async function run() {
  const out = document.getElementById('results');
  let pass = 0, fail = 0;
  const lines = [];
  for (const t of tests) {
    const t0 = performance.now();
    try {
      await t.fn();
      pass++;
      lines.push(`PASS  ${t.name}  (${Math.round(performance.now() - t0)} ms)`);
    } catch (e) {
      fail++;
      lines.push(`FAIL  ${t.name}\n      ${e?.stack || e}`);
    }
    out.textContent = lines.join('\n');
  }
  const summary = `${fail ? 'FAILED' : 'ALL PASSED'}: ${pass} passed, ${fail} failed, ${tests.length} total`;
  const s = document.getElementById('summary');
  s.textContent = summary;
  s.className = fail ? 'fail' : 'pass';
  document.title = summary;
  document.body.dataset.done = 'true';
}
