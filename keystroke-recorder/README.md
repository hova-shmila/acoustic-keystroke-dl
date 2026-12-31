# Keystroke recorder

A static web page that guides a typer through recording each of the 36 alphanumeric keys (a–z, 0–9)
(a 2-second countdown, then 10 presses at the typer's own pace, counted by the
app). The typer records each key once: mistakes and quality problems are
warnings for the team, never a reason to repeat a key. It saves labelled WAV files straight into a folder chosen by the user,
for example on an external drive. Requirements:
[requirements.md](requirements.md).

The page runs in **desktop Chrome (or Edge) on macOS**. You don't install
anything, there is no build step and it makes no network requests. Recordings
are never saved into this repository: the browser writes them into the folder
the user picks.

## Run it

Chrome only allows the folder picker on a secure page: `https://…` or
`http://localhost`. It does not work from a `file://` address. To run it on a
Mac, serve this folder locally:

```bash
cd keystroke-recorder
python3 -m http.server 8000
```

Then open <http://localhost:8000/> in Chrome.

On Windows, Python's server may send `.js` files with the wrong type (it reads
it from the registry), and the page then stays on "Loading…". Start it this way
instead:

```powershell
cd keystroke-recorder
python -c "import http.server as s; s.SimpleHTTPRequestHandler.extensions_map['.js']='text/javascript'; s.test(s.SimpleHTTPRequestHandler, port=8000, bind='127.0.0.1')"
```

All paths are relative, so the same folder also works when published from a
subfolder, for example on GitHub Pages.

## Tests

Open <http://localhost:8000/tests/> in Chrome. The page runs the automated
tests and shows `ALL PASSED` at the top. They cover:

* **Clip cutting:** median press-to-sound delay, peak search within ±40 ms,
  resampling to 22,000 Hz, 9,000-sample clips, unclear peaks marked "review",
  no normalisation.
* **File names:** key labels, clip names, typer-name cleaning (Hebrew and
  English), `_raw` refused, names that work on macOS, Windows and exFAT.
* **Resume logic:** next key from the folder contents, clips recreated from the
  full recording, re-recording, an unplugged drive, saves that are safe to
  repeat.
* **Take checks:** press counting; wrong keys, extra and early presses ignored;
  a reminder (not a failure) after a 10-second pause; presses too close
  together, distortion, dropped audio and a different audio clock as warnings;
  only an unfinished take fails.

The folder tests use an in-memory stand-in for the folder API
(`tests/fakefs.js`).

## Code

| File | What it does |
| --- | --- |
| `js/app.js` | Screens and the recording flow |
| `js/keys.js` | The 36 recorded keys (and the 27 other R-ASCA keys, not recorded), their `KeyboardEvent.code`, the keyboard picture |
| `js/protocol.js` | Settings, limits, quality thresholds (tune these in the pilot) |
| `js/keylog.js` | Key log of one take: counted and ignored presses |
| `js/take.js` | Quality checks for a finished take |
| `js/cutting.js`, `js/dsp.js` | Cutting into clips, resampling |
| `js/wav.js` | WAV encoding and decoding |
| `js/dataset.js` | Typer folders: resume, saving, re-recording |
| `js/fsx.js` | Folder helpers: write, read back, checksum check |
| `js/store.js` | Browser storage: remembered folder, takes waiting to be saved |
| `js/recorder.js` | Microphone capture with an AudioWorklet |
