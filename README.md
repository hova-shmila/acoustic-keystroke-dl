# acoustic-keystroke-dl
Acoustic side-channel attack (ASCA) system that recognizes keystrokes from keyboard sound

Current goal: reproduce the CoAtNet results of Przybytniowska, Żychowski and Mańdziuk, IJCNN 2026 (Paper B) with our own code (`CLAUDE.md`). Parts of the code follow the authors' MIT-licensed code; see `THIRD_PARTY_NOTICES.md`.

## Setup

Requires **Python 3.12**. Run from the project root.

**1. Create and activate a virtual environment** (`.venv/` is git-ignored):

```powershell
# Windows (PowerShell)
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
```

```bash
# Linux / macOS
python3.12 -m venv .venv
source .venv/bin/activate
```

**2. (NVIDIA GPU only) install the CUDA build of PyTorch first.** Pick the command for your CUDA version at https://pytorch.org/get-started/locally/, for example:

```bash
pip install torch torchaudio --index-url https://download.pytorch.org/whl/cu128
```

Skip this step on a machine without an NVIDIA GPU; step 3 installs the CPU build.

**3. Install the project and its dependencies:**

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

To get exactly the versions that were tested, install from the lock file instead (CPU machines only: the lock file pins the CPU build of torch and would replace a CUDA build):

```bash
pip install -r requirements-lock.txt
pip install -e ".[dev]" --no-deps
```

**4. Point the project at the data.** Edit `raw_root` in `configs/data.yaml` to the folder that contains `train/`, `val/` and `test/` of the R-ASCA dataset (https://github.com/przybytniowskaj/KeystrokeDetection, folder `R-ASCA/`).

**5. Build the processed data and run the tests:**

```bash
python scripts/build_manifest.py
python scripts/preprocess.py
pytest
```

## Adding a dependency

Add it to `dependencies` in `pyproject.toml` (or to `dev` if only needed for tests), reinstall with `pip install -e ".[dev]"`, and refresh the lock file:

```bash
pip freeze --exclude-editable > requirements-lock.txt
```
