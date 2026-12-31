# Keystroke recorder: software requirements

Dec 23, 2026 · @alma

## Purpose and scope

Build a web app that opens in the browser on a MacBook, with nothing to install. It shows a person which key to press and when, records the sound, and saves correctly labelled audio to a folder they choose. It will be used for every recording session of a clean (quiet room) keystroke dataset.

The method follows the Clean set of the R-ASCA dataset ([code and clips](https://github.com/przybytniowskaj/KeystrokeDetection)): one recording per key, but with 10 presses each instead of their 15. The app also logs every real key press, because that dataset’s sound-only cutting appears to have split some presses into two clips.

**In the first version:** guided recording, automatic labels, quality checks, retakes, resume, cutting into single-keystroke clips, and a label table.

**Not in the first version:** model training, noisy-environment recording, free-text typing, cloud upload, and mobile.

In the requirements below, **Must** means needed for release and **Should** means wanted but not blocking.

## Browser platform

The app supports desktop Chrome and Edge on macOS. Saving straight into a chosen folder needs the browser’s folder picker, which [Safari and Firefox do not support](https://caniuse.com/mdn-api_window_showdirectorypicker).

- **Hosting:** a static page in its own folder in the team’s GitHub repository, published at an HTTPS address, for example with GitHub Pages. Use relative paths so it works from a subfolder. Never commit recordings to the repository. The folder picker [requires a secure page](https://developer.mozilla.org/en-US/docs/Web/API/Window/showdirectorypicker).
- **Folder access:** the user picks the folder with a click and allows writing. The app remembers it, but the browser may ask for permission again in a later session. The app sees the folder name, not its full path.
- **Audio:** capture raw samples with Web Audio (AudioWorklet) and write WAV files. Do not use MediaRecorder, because it normally produces compressed audio.
- **Keys:** use `KeyboardEvent.code`, which gives the physical key and separates left from right modifiers.
- **Caps Lock:** Chrome on macOS [sends key-down when it turns on and key-up when it turns off](https://tanstack.com/hotkeys/latest/docs/framework/vanilla/guides/key-lock-state.md). Count either event as one press.
- **Full screen:** do not use it, because Esc is a recorded key and would exit it.

## Recording protocol

Each typer records each of the 36 alphanumeric keys (a–z, then 0–9) once, and then is finished. For each key, the typer presses it 10 times in a single recording, called a **take**. After a 2-second countdown the app shows START, and the typer presses normally and casually, at their own pace (the team explains the pace before the session). The app counts the presses and ends the take by itself after the last one.

| Setting | Default | User can change |
| --- | --- | --- |
| Presses per take | 10 | Yes, 5–50 |
| Countdown before START (recorded, silent) | 2 s | Yes, minimum 2 s |
| Silence after the last press | 0.5 s | Yes, minimum 0.5 s (a clip needs about 0.3 s after the press) |
| Key order | Fixed, in the order listed below | No |

With the defaults and about one press per second, a take is about 12.5 s: 2 s countdown, 10 s of presses, 0.5 s after the last press. All 36 keys are about 7.5 minutes of recording, plus breaks. The result is 10 clips per key and 360 clips per typer.

Settings lock once a dataset has its first accepted take, so all its files stay comparable.

### Key list and labels

Decided Dec 31 2026: only the 36 alphanumeric keys are recorded, to keep a session short. The list below is the 63 keys in the R-ASCA Clean set, checked against its published folders; the app records the first 36 (letters, then digits) and keeps the other 27 in `OTHER_KEYS`, not recorded. Labels must be spelled exactly like this:

- **Letters (26):** `a` to `z`
- **Digits (10):** `0` to `9`, top row
- **Punctuation (9):** `apos` `backslash` `bracketclose` `bracketopen` `comma` `dot` `equal` `semicolon` `slash`
- **Dash (1):** `dash`
- **Editing and control (6):** `caps` `delete` `enter` `esc` `space` `tab`
- **Modifiers (7):** `ctrl` `lalt` `ralt` `lcmd` `rcmd` `lshift` `rshift`
- **Arrows (4):** `up` `down` `left` `right`

This list is built into the app and cannot be changed by the user. The app goes through the 36 recorded keys one by one.

## Screens and user flow

1. **Choose the folder.** This is the first thing the app asks. The folder can be on an external drive.
2. **Insert your name.** The app then creates `folder/name/`. If that name already exists, show its progress (for example, 17 of 36 keys done) and ask whether to continue it or enter a different name.
3. **Setup.** Allow the microphone and choose it. The first time a folder is used, also ask for the MacBook model, room and laptop position, and reuse them for every typer.
4. **Get ready.** Show the next key and count down 2, 1. Recording starts silently with the countdown, which gives the silence before the first press.
5. **START.** Show START. The typer presses the key 10 times at their own pace while the counter counts the presses.
6. **STOP.** Show STOP right after the 10th press, record 0.5 s more (counted in audio samples), then check the take, save it and cut the 10 clips.
7. **Next key.** Move on to the next key automatically. The typer records each key once: quality problems never make them repeat it (see Quality checks). Only a take that could not finish (window lost focus, microphone lost) is repeated, with a short friendly message.
8. **Finished.** After all 36 keys, tell the typer the recording is complete and show a summary.

A separate **Review** screen lists all takes, plays any of them, and lets the user mark one for re-recording.

### What the Record screen shows

- The key name in very large text, and its position highlighted on a keyboard picture.
- The words **START** and **STOP**, large and in different colours.
- A press counter: the presses counted so far (for example, 6 / 10) and a ring that fills up with each press. During the countdown the ring runs out at START.
- Gentle hints under START: "A little slower, please" right after two presses closer than one clip, and "Keep going: press …" after 10 s without a press. Hints never stop the take.
- After each key, only "<key> done." The warnings go to `takes.csv` and the Review screen, not to the typer.
- Overall progress: keys finished out of 36.
- A **Stop for now** button that works at any moment with the mouse or trackpad. No keyboard shortcuts, because every key may be a key being recorded.

**All cues are visual.** The app plays no sound while recording, because the microphone would capture it.

### Stopping and continuing

The typer can stop at any time, including in the middle of a key. Finished keys stay saved, and the unfinished take is discarded.

Before every key, the app reads the typer’s folder and works out what to record next:

1. Look at the key folders that already exist and count the clips in each.
2. A key is done when its folder holds all 10 clips.
3. The next key is the first one in the list that is not done.
4. A folder name alone does not mean the key is done. If clips are missing, recreate them from the full recording. If there is no full recording, record the key again.

The folder contents always decide, so the typer can continue on another day. All typers use the same MacBook.

## Functional requirements

| ID | Requirement | Priority |
| --- | --- | --- |
| R1 | Start and stop each recording automatically, save it after STOP, and move to the next key with no click. | Must |
| R2 | Record mono WAV, 24-bit, at 48 kHz. If the browser provides another rate, keep it and store what was used. | Must |
| R3 | Request audio with automatic gain, noise suppression and echo cancellation off. Read the settings back and warn if any is still on. | Must |
| R4 | Tell the user to set the macOS microphone mode to Standard, not Voice Isolation. | Must |
| R5 | Log the press and release time of every key during a take, and convert it to the time base of the audio. | Must |
| R6 | Identify keys by physical position, not typed character, so labels stay correct with a layout active. | Must |
| R7 | Tell left and right Shift, Option and Cmd apart. | Must |
| R8 | Block the normal browser action of every recorded key during a take. Tab must not move focus, Space must not scroll, Enter must not click a button. | Must |
| R9 | Ignore auto-repeat events when a key is held. | Must |
| R10 | If no release is reported (as with Caps Lock), leave the release time empty and do not fail the take. | Must |
| R11 | Fail the take if the tab is hidden or the window loses focus. | Must |
| R12 | Take labels only from the prompted key, confirmed by the key log. The user never types a label or filename. | Must |
| R13 | Save each accepted take and its clips to the chosen folder right after the take, with no extra click and no Downloads step. | Must |
| R14 | Stop at any moment, close the browser, and later resume at the next unfinished key, found from the existing key folders, by entering the same typer name and choosing the same folder. | Must |
| R15 | Use the same microphone for all typers in the chosen folder. Warn if the connected microphone is different. | Must |
| R16 | Let the user re-record any earlier take without losing the original. | Must |
| R17 | In an unsupported browser, show a clear message asking the user to open the page in Chrome. | Must |
| R18 | Suggest a break after every 15 minutes of recording. | Should |
| R19 | Remind the user to silence notifications and to switch off fans and air conditioning. | Should |

## Files and labels

The path is always folder, typer name, key, then one file per keystroke. The app creates the typer and key folders directly inside the folder the user chooses.

```
ChosenFolder/
  TyperName/
    a/
      a_1.wav
      a_2.wav
      ...
    space/
      space_1.wav
      ...
  TyperName2/
    ...
  _raw/                        backup and logs
    TyperName/
      recordings/a.wav
      rejected/a_take01.wav
      dataset.json
      takes.csv
      presses.csv
```

| Location | Contents |
| --- | --- |
| `TyperName/` | Single-keystroke clips only, named `<key>_<number>.wav`. No other files go here. |
| `_raw/` | Everything needed to check or recreate the clips, with one folder per typer |
| `recordings/` | Accepted full recordings, one per key, never modified |
| `rejected/` | Failed or replaced takes, kept for checking |
| `dataset.json` | Dataset name, typer name, MacBook model, browser version, microphone, audio format, room, laptop position, protocol settings, key list, app version |
| `takes.csv` | One row per take: filename, label, physical key code, take number, start time, status, fail reason, warnings, background level, checksum |
| `presses.csv` | One row per press: take filename, press number, gap (time since the previous press, or since START for press 1), press time, release time, sound peak time, clip filename, clip status |

This is a new, standalone dataset. It follows the R-ASCA recording method but contains no R-ASCA recordings and will not be merged with them.

Clips are numbered 1 to 10 in the order they were pressed. Clips from a replaced take are replaced under the same numbers. Times in the CSV files are in milliseconds from the start of the raw recording.

The app does not split the data into training, validation and test sets.

## Quality checks and cutting

The typer goes through all 36 keys once, so no quality check makes them repeat a key. A take fails only when it could not finish: the window lost focus or the page was hidden (R11), the microphone was lost, or the recording reached its maximum length. Everything else is a warning in `takes.csv`, and doubtful clips get status `review` in `presses.csv`, to check later on the Review screen.

| Check | Rule | Result |
| --- | --- | --- |
| Press count | The take ends after 10 (or the number set) presses of the correct key | Counted |
| Wrong key | A press of another key | Ignored (no clip), warning |
| Extra press | A press after the 15th, before the recording stops | Ignored, warning |
| Early press | A press more than 0.5 s before START | Ignored, warning |
| Pause | No press for 10 s after START or after the previous press | Reminder on screen |
| Fast presses | Two presses closer than one clip (0.41 s), so their clips overlap | Warning, hint on screen |
| Missing audio | Dropped audio, length or audio clock off by more than 0.1 s | Warning |
| No press sound | Sound peak less than 2 dB above background | Warning, clip `review` |
| Distortion | Any sample at 99% of maximum level or higher | Warning, the clips that contain it `review` |
| Long hold | Key held for more than 0.18 s | Warning |
| Background | Silence before the first press is more than 6 dB louder than the typer’s usual level in earlier takes | Warning |
| Weak press | Sound peak less than 10 dB above background | Warning |

The hold, background and weak-press limits are starting values. Tune them in the pilot.

**Timing.** Key times are read on the audio clock (`AudioContext.getOutputTimestamp()`), not the computer clock, and the recording stops after a number of audio samples. In Chrome on Windows the audio clock was seen running up to 5% slower than the computer clock, which moved the key times up to 0.85 s away from their sounds within one take.

### Cutting into clips

1. In each take, measure the delay from every logged press to the first clear rise in sound near it. Use the median of the 10 delays.
2. For each logged press, correct for that delay and find the loudest point within 40 ms either side. This narrow search avoids picking the release sound.
3. Convert the audio to 22,000 Hz, 16-bit, and keep 5,000 samples before and 4,000 after that point. Each clip is 9,000 samples, about 409 ms.
4. Create exactly one clip per logged press. Never create a clip from sound alone.
5. If the peak is unclear, mark the clip for review instead of guessing.
6. Do not normalise volume, remove noise or trim silence.

## Reliability and privacy

No accepted recording may be lost or overwritten, even if the external drive is unplugged.

| ID | Requirement | Priority |
| --- | --- | --- |
| N1 | Keep each take in the browser’s private storage first, write it to the chosen folder, read it back and verify the checksum, then delete the private copy. | Must |
| N2 | If the drive disconnects or folder permission is lost, keep the take in the browser, pause, and ask the user to reconnect or choose the folder again. Then finish saving. | Must |
| N3 | At the start of each session, save and delete a small test file in the folder. Show the space needed, about 190 MB of raw audio per typer at default settings and one press per second, because a web page cannot read the free space on a drive. | Must |
| N4 | Never overwrite an existing recording. When a take is replaced, move the old raw file to `rejected/` before saving the new one. | Must |
| N5 | After a crash or closed tab, resume with all accepted takes intact. Discard only the unfinished take. | Must |
| N6 | Log keys only during a take, and only in this page. | Must |
| N7 | Upload nothing. Audio and key logs stay on the MacBook and the chosen drive, with no analytics or third-party scripts. | Must |
| N8 | Require a typer name before recording and use it as the folder name. Accept Hebrew and English letters, replace characters that are not allowed in folder names, and refuse the reserved name \_raw. Never mix two typers in one folder. | Must |
| N9 | Explain the microphone and folder permissions before the browser asks, and detect when one is missing. | Must |
| N10 | Use filenames that work on macOS, Windows and exFAT drives. | Must |
| N11 | Keep working without internet once the page has loaded. | Should |

## Acceptance tests

The app is ready when all of these pass on the actual recording computer.

1. One typer recording all 36 keys produces 36 accepted takes and 360 clips, with every label matching the key log.
2. Every clip is 9,000 samples long, and no two clips come from the same press.
3. A wrong key, an extra press or a press before START gives no clip and does not stop the take; each one is listed in the take's warnings.
4. No key, including Esc, Tab, Caps Lock and both Cmd keys, leaves the page, moves focus or triggers a button during a take (pressing one of them is logged as a wrong key).
5. Labels are correct with the English layouts active.
6. After each accepted take, the raw file and 10 clips are saved, each in the typer’s folder, with the paths shown in Files and labels.
7. Unplugging the external drive during a take, then reconnecting it, loses no accepted take.
8. Stopping in the middle of a key, closing the browser, reopening the page, entering the same typer name and choosing the same folder resumes at the correct key.
9. In 50 randomly chosen clips, a person hears one complete keystroke in each and finds no app sounds.
10. Replacing a take keeps the old recording in `rejected/`.
11. Browser network tools show no audio or key data leaving the computer.

Before the full recording, run a pilot with `a`, `space`, `lshift` and `caps`. Review every clip and tune the warning limits. Include `caps` because its key events behave differently in the browser.

## Project decisions

These are settled, so development can start.

| Topic | Decision |
| --- | --- |
| App language | English |
| Computer | The same MacBook and built-in microphone for every typer |
| Number of typers | Flexible. A new typer can be added at any time by entering a new name, with no limit in the app. |
| Code location | A folder in the team’s GitHub repository |

The team may choose the web framework, provided the app stays a static page and meets the audio, key and folder requirements above.
