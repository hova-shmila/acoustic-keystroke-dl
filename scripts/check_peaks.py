"""Flag clips whose energy peak may not be the keystroke, and write a page to listen to them.

For every clip in <processed_dir>/manifest_processed.csv:
  1. reload the original audio and recompute its energy curve,
  2. flag it if
       edge          the peak is within edge_margin_s of the clip start/end,
       window_edge   the peak is within window_margin_s of the cut window's edge,
       padded        the clip was shorter than the window and got zero padding,
       low_contrast  the peak is less than min_contrast_db above the clip's median energy,
       earlier_peak  another peak >= earlier_peak_ratio of the max lies earlier_peak_s
                     before it (the chosen peak may be the key release, not the press),
       stale         waveforms.npy differs from a fresh cut (rerun preprocess.py).
  3. write <out_dir>/flags.csv (every clip) and <out_dir>/index.html with the
     flagged clips plus random unflagged ones per dataset/environment.

The page plays the original clip and the cut window the model sees, draws the
waveform, energy, chosen peak and window, and records your verdict per clip
(saved in the browser; "Download verdicts" exports a CSV).
Settings: `peak_check` and `preprocess` in configs/data.yaml.

Usage:
    python scripts/check_peaks.py [--config configs/data.yaml]
"""

import argparse
import base64
import io
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

from keystroke.segmentation.peaks import cut_window, energy_curve

FLAGS = ["edge", "window_edge", "padded", "low_contrast", "earlier_peak", "stale"]
SVG_W, SVG_H = 760, 150


def clip_flags(x: np.ndarray, row: pd.Series, stored: np.ndarray, p: dict, c: dict) -> dict:
    sr = p["sample_rate"]
    energy = energy_curve(x, p["energy_window"])
    peak = int(np.argmax(energy))
    contrast_db = 10 * np.log10(energy[peak] / (np.median(energy) + 1e-20) + 1e-20)

    lo = max(0, peak - int(c["earlier_peak_s"][1] * sr))
    hi = max(lo, peak - int(c["earlier_peak_s"][0] * sr))
    earlier, earlier_ratio = -1, 0.0
    if hi > lo:
        earlier = lo + int(np.argmax(energy[lo:hi]))
        earlier_ratio = float(energy[earlier] / energy[peak])

    fresh, start, pad_l, pad_r = cut_window(x, peak, p["pre_peak_samples"], p["clip_samples"])
    in_window = peak - start
    edge, win_edge = int(c["edge_margin_s"] * sr), int(c["window_margin_s"] * sr)
    flags = {
        "edge": peak < edge or peak >= len(x) - edge,
        "window_edge": in_window < win_edge or in_window >= p["clip_samples"] - win_edge,
        "padded": pad_l + pad_r > 0,
        "low_contrast": contrast_db < c["min_contrast_db"],
        "earlier_peak": earlier_ratio >= c["earlier_peak_ratio"],
        "stale": peak != row["peak_sample"] or not np.allclose(fresh, stored, atol=1e-6),
    }
    return {
        **flags,
        "n_flags": sum(flags.values()),
        "contrast_db": round(float(contrast_db), 1),
        "earlier_ratio": round(earlier_ratio, 2),
        "peak_s": round(peak / sr, 4),
        "earlier_s": round(earlier / sr, 4) if earlier >= 0 else None,
        "_energy": energy, "_peak": peak, "_earlier": earlier, "_start": start,
    }


def wav_data_uri(x: np.ndarray, sr: int) -> str:
    """16-bit WAV, scaled to full volume so quiet clips are audible."""
    peak = float(np.max(np.abs(x))) or 1.0
    buf = io.BytesIO()
    sf.write(buf, (x / peak * 0.9).astype(np.float32), sr, format="WAV", subtype="PCM_16")
    return "data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode()


def waveform_svg(x: np.ndarray, info: dict, p: dict) -> str:
    """Waveform envelope (grey), energy in dB (blue), cut window (shaded), peak (red), earlier peak (orange)."""
    n = len(x)
    sx = SVG_W / n
    bins = np.array_split(x, SVG_W)
    amp = float(np.max(np.abs(x))) or 1.0
    mid = SVG_H / 2
    top = " ".join(f"{i},{mid - b.max() / amp * mid * 0.95:.1f}" for i, b in enumerate(bins) if len(b))
    bot = " ".join(f"{i},{mid - b.min() / amp * mid * 0.95:.1f}" for i, b in reversed(list(enumerate(bins))) if len(b))
    e = info["_energy"]
    e_db = np.clip(10 * np.log10(e / e.max() + 1e-12), -60, 0)
    step = max(1, n // SVG_W)
    energy = " ".join(f"{i * sx:.1f},{-v / 60 * SVG_H:.1f}" for i, v in zip(range(0, n, step), e_db[::step]))
    w0, w1 = max(0, info["_start"]) * sx, min(n, info["_start"] + p["clip_samples"]) * sx
    parts = [
        f'<rect x="{w0:.1f}" y="0" width="{w1 - w0:.1f}" height="{SVG_H}" class="win"/>',
        f'<polygon points="{top} {bot}" class="wave"/>',
        f'<polyline points="{energy}" class="energy"/>',
        f'<line x1="{info["_peak"] * sx:.1f}" x2="{info["_peak"] * sx:.1f}" y1="0" y2="{SVG_H}" class="peak"/>',
    ]
    if info["earlier_peak"]:
        ex = info["_earlier"] * sx
        parts.append(f'<line x1="{ex:.1f}" x2="{ex:.1f}" y1="0" y2="{SVG_H}" class="earlier"/>')
    return f'<svg viewBox="0 0 {SVG_W} {SVG_H}" preserveAspectRatio="none">{"".join(parts)}</svg>'


def pick_clips(table: pd.DataFrame, c: dict) -> pd.DataFrame:
    flagged = table[table["n_flags"] > 0].sort_values(["n_flags", "contrast_db"], ascending=[False, True])
    flagged = flagged.head(c["max_flagged"])
    ok = table[table["n_flags"] == 0]
    reference = ok.groupby(["dataset", "environment"], group_keys=False).apply(
        lambda g: g.sample(min(len(g), c["random_per_group"]), random_state=c["seed"]))
    return pd.concat([flagged, reference])


def card_html(row: pd.Series, x: np.ndarray, window: np.ndarray, info: dict, p: dict) -> str:
    sr = p["sample_rate"]
    flags = [f for f in FLAGS if info[f]] or ["reference"]
    chips = "".join(f'<span class="chip {f}">{f.replace("_", " ")}</span>' for f in flags)
    meta = (f'peak {info["peak_s"]:.3f} s of {len(x) / sr:.3f} s · contrast {info["contrast_db"]} dB'
            + (f' · earlier peak {info["earlier_ratio"]:.0%} of max at {info["earlier_s"]:.3f} s'
               if info["earlier_peak"] else ""))
    sid = row["sample_id"]
    buttons = "".join(f'<button data-v="{v}">{label}</button>'
                      for v, label in [("ok", "Peak is the press"), ("release", "Peak is the release"),
                                       ("wrong", "Not a keystroke"), ("unsure", "Unsure")])
    return f"""
<article class="card" data-id="{sid}" data-env="{row['dataset']}/{row['environment']}" data-flags="{' '.join(flags)}">
  <header><h2>{sid}</h2><div class="chips">{chips}</div></header>
  <p class="meta">{meta}</p>
  {waveform_svg(x, info, p)}
  <div class="players">
    <label>Original clip<audio controls preload="none" src="{wav_data_uri(x, sr)}"></audio></label>
    <label>Model window ({p['clip_samples'] / sr:.3f} s)<audio controls preload="none" src="{wav_data_uri(window, sr)}"></audio></label>
  </div>
  <div class="verdict">{buttons}</div>
</article>"""


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Peak Check</title>
<style>
:root {{ --bg:#f7f7f5; --card:#fff; --ink:#1d1d1b; --muted:#6b6b66; --line:#e2e2dc;
  --wave:#9a9a94; --energy:#2563eb; --peak:#dc2626; --earlier:#d97706; --win:rgba(37,99,235,.08);
  --ok:#16a34a; --bad:#dc2626; }}
@media (prefers-color-scheme: dark) {{ :root {{ --bg:#141413; --card:#1e1e1c; --ink:#ececea; --muted:#9a9a94;
  --line:#33332f; --wave:#6b6b66; --win:rgba(96,165,250,.12); --energy:#60a5fa; }} }}
* {{ box-sizing:border-box; }}
body {{ margin:0; background:var(--bg); color:var(--ink); font:14px/1.45 system-ui, sans-serif; }}
main {{ max-width:860px; margin:0 auto; padding:24px 16px 80px; }}
h1 {{ font-size:22px; margin:0 0 4px; }} .sub {{ color:var(--muted); margin:0 0 16px; }}
.legend span {{ margin-right:14px; white-space:nowrap; }} .legend i {{ display:inline-block; width:14px; height:3px; vertical-align:middle; margin-right:4px; }}
.bar {{ position:sticky; top:0; z-index:2; background:var(--bg); padding:10px 0; display:flex; flex-wrap:wrap; gap:8px; align-items:center; border-bottom:1px solid var(--line); margin-bottom:16px; }}
select, .bar button, .verdict button {{ font:inherit; color:var(--ink); background:var(--card); border:1px solid var(--line); border-radius:6px; padding:5px 10px; cursor:pointer; }}
.count {{ color:var(--muted); margin-left:auto; }}
.card {{ background:var(--card); border:1px solid var(--line); border-radius:10px; padding:14px; margin-bottom:14px; }}
.card.done {{ opacity:.6; }}
.card header {{ display:flex; flex-wrap:wrap; gap:8px; align-items:center; justify-content:space-between; }}
.card h2 {{ font-size:14px; font-family:ui-monospace, monospace; margin:0; word-break:break-all; }}
.chip {{ font-size:12px; padding:1px 8px; border-radius:99px; border:1px solid var(--line); margin-left:4px; }}
.chip.reference {{ color:var(--muted); }} .chip:not(.reference) {{ border-color:var(--peak); color:var(--peak); }}
.meta {{ color:var(--muted); margin:6px 0 8px; font-size:13px; }}
svg {{ width:100%; height:150px; display:block; border:1px solid var(--line); border-radius:6px; }}
.wave {{ fill:var(--wave); }} .energy {{ fill:none; stroke:var(--energy); stroke-width:1.3; }}
.win {{ fill:var(--win); }} .peak {{ stroke:var(--peak); stroke-width:2; }} .earlier {{ stroke:var(--earlier); stroke-width:2; stroke-dasharray:4 3; }}
.players {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; margin:10px 0; }}
.players label {{ font-size:12px; color:var(--muted); display:flex; flex-direction:column; gap:4px; }}
audio {{ width:100%; }}
.verdict {{ display:flex; flex-wrap:wrap; gap:6px; }}
.verdict button.on[data-v=ok] {{ border-color:var(--ok); color:var(--ok); font-weight:600; }}
.verdict button.on:not([data-v=ok]) {{ border-color:var(--bad); color:var(--bad); font-weight:600; }}
@media (max-width:600px) {{ .players {{ grid-template-columns:1fr; }} }}
</style></head><body><main>
<h1>Peak check</h1>
<p class="sub">{summary}</p>
<p class="legend"><span><i style="background:var(--wave)"></i>waveform</span><span><i style="background:var(--energy)"></i>energy (dB, 0 to -60)</span><span><i style="background:var(--peak)"></i>chosen peak</span><span><i style="background:var(--earlier)"></i>earlier strong peak</span><span><i style="background:var(--win);height:10px"></i>model window</span></p>
<div class="bar">
  <select id="env"><option value="">All environments</option>{env_options}</select>
  <select id="flag"><option value="">All clips</option>{flag_options}</select>
  <select id="state"><option value="">Reviewed or not</option><option value="todo">Not reviewed</option><option value="done">Reviewed</option></select>
  <button id="export">Download verdicts</button>
  <span class="count" id="count"></span>
</div>
{cards}
</main>
<script>
const KEY = "peak-check-verdicts";
let verdicts = {{}};
try {{ verdicts = JSON.parse(localStorage.getItem(KEY)) || {{}}; }} catch (e) {{}}
const save = () => {{ try {{ localStorage.setItem(KEY, JSON.stringify(verdicts)); }} catch (e) {{}} }};
const cards = [...document.querySelectorAll(".card")];
function paint(card) {{
  const v = verdicts[card.dataset.id];
  card.classList.toggle("done", !!v);
  card.querySelectorAll(".verdict button").forEach(b => b.classList.toggle("on", b.dataset.v === v));
}}
function filter() {{
  const env = document.getElementById("env").value, flag = document.getElementById("flag").value,
        state = document.getElementById("state").value;
  let shown = 0, done = 0;
  cards.forEach(c => {{
    const isDone = !!verdicts[c.dataset.id];
    const ok = (!env || c.dataset.env === env) && (!flag || c.dataset.flags.split(" ").includes(flag))
      && (!state || (state === "done") === isDone);
    c.style.display = ok ? "" : "none"; shown += ok; done += isDone;
  }});
  document.getElementById("count").textContent = `${{shown}} shown · ${{done}}/${{cards.length}} reviewed`;
}}
cards.forEach(c => {{
  paint(c);
  c.querySelectorAll(".verdict button").forEach(b => b.onclick = () => {{
    const id = c.dataset.id;
    verdicts[id] = verdicts[id] === b.dataset.v ? undefined : b.dataset.v;
    if (!verdicts[id]) delete verdicts[id];
    save(); paint(c); filter();
  }});
  c.querySelectorAll("audio").forEach(a => a.onplay = () =>
    document.querySelectorAll("audio").forEach(o => o !== a && o.pause()));
}});
["env", "flag", "state"].forEach(id => document.getElementById(id).onchange = filter);
document.getElementById("export").onclick = () => {{
  const rows = cards.map(c => [c.dataset.id, c.dataset.flags, verdicts[c.dataset.id] || ""].join(","));
  const blob = new Blob(["sample_id,flags,verdict\\n" + rows.join("\\n") + "\\n"], {{type: "text/csv"}});
  const a = Object.assign(document.createElement("a"), {{href: URL.createObjectURL(blob), download: "peak_verdicts.csv"}});
  a.click(); URL.revokeObjectURL(a.href);
}};
filter();
</script></body></html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/data.yaml")
    args = parser.parse_args()

    cfg = yaml.safe_load(Path(args.config).read_text())
    p, c = cfg["preprocess"], cfg["peak_check"]
    processed = Path(cfg["processed_dir"])
    df = pd.read_csv(processed / "manifest_processed.csv", dtype={"key": str})
    waves = np.load(processed / "waveforms.npy", mmap_mode="r")
    out_dir = Path(c["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    infos = []
    for i, row in df.iterrows():
        x, _ = sf.read(str(row["path"]), dtype="float32")
        info = clip_flags(x, row, waves[row["row"]], p, c)
        infos.append({k: v for k, v in info.items() if not k.startswith("_")})
        if (i + 1) % 1000 == 0:
            print(f"  checked {i + 1}/{len(df)}")
    table = pd.concat([df[["row", "sample_id", "dataset", "environment", "split", "key"]],
                       pd.DataFrame(infos)], axis=1)
    table.to_csv(out_dir / "flags.csv", index=False)

    print("Flagged clips per environment:")
    print(table.groupby(["dataset", "environment"])[FLAGS + ["n_flags"]]
          .agg(lambda s: int((s > 0).sum())).to_string())
    if table["stale"].any():
        print(f"WARNING: {int(table['stale'].sum())} clips differ from waveforms.npy; rerun preprocess.py")

    chosen = pick_clips(table, c)
    cards = []
    for _, t in chosen.iterrows():
        row = df.loc[df["row"] == t["row"]].iloc[0]
        x, _ = sf.read(str(row["path"]), dtype="float32")
        info = clip_flags(x, row, waves[row["row"]], p, c)
        cards.append(card_html(row, x, np.asarray(waves[row["row"]]), info, p))

    n_flagged = int((table["n_flags"] > 0).sum())
    summary = (f"{n_flagged} of {len(table)} clips flagged; showing {min(n_flagged, c['max_flagged'])} "
               f"flagged (most flags first) and {len(chosen) - min(n_flagged, c['max_flagged'])} unflagged "
               f"reference clips. Audio is volume-normalized for listening. Verdicts are saved in this browser.")
    envs = sorted(f"{d}/{e}" for d, e in table[["dataset", "environment"]].drop_duplicates().itertuples(index=False))
    html = PAGE.format(
        summary=summary,
        env_options="".join(f'<option value="{e}">{e}</option>' for e in envs),
        flag_options="".join(f'<option value="{f}">{f.replace("_", " ")} ({int(table[f].sum())})</option>'
                             for f in FLAGS) + '<option value="reference">reference</option>',
        cards="".join(cards),
    )
    (out_dir / "index.html").write_text(html, encoding="utf-8")
    print(f"\nWrote {out_dir / 'flags.csv'} ({len(table)} clips) and {out_dir / 'index.html'} "
          f"({len(cards)} clips). Open it in a browser.")


if __name__ == "__main__":
    main()
