# Third-party notices

## KeystrokeDetection (Paper B code)

Source: https://github.com/przybytniowskaj/KeystrokeDetection, commit `1ef4724d175afc3e7d3817db5cc702f438c39005`.
Paper: J. Przybytniowska, A. Żychowski and J. Mańdziuk, "Deep Learning for Acoustic Side-Channel Attacks on
Keyboards. Sterile vs. Noisy Environments", IJCNN 2026.

This project's code is our own implementation, but these files follow the structure and settings of that code
(module names, layer layout, spectrogram pipeline, augmentation and training rules) so that the reproduction
matches it:

* `src/keystroke/models/coatnet.py` (after their `src/models/coatnet.py`)
* `src/keystroke/features/authors.py` (after their `src/utils/loading.py`)
* `src/keystroke/models/training.py`: the batch-size rule, optimizer, scheduler and early-stopping settings
  (after their `src/train_model.py` and run script)
* `configs/train_coatnet3.yaml`, `configs/features_rasca.yaml` (after their `configs/config.yaml`)
* `configs/train_coatnet4.yaml` (after `coatnet_bigger2` in their `notebooks/tested_architectures.ipynb` and the
  "chained" scheduler in their `src/train_model.py`)
* `src/keystroke/models/moat.py` (after their `src/models/moat.py`, which builds on the timm blocks
  `DepthwiseSeparableConv` and `SqueezeExcite` from timm 0.6.13, Apache-2.0, written out with the same names)
* `configs/train_moat3_window.yaml` (after `moat` `bigger_window` in their `configs/config.yaml` and the run
  in their `notebooks/evaluation.ipynb`)

Their data (`R-ASCA/`) is downloaded at run time by `scripts/fetch_data.py` and is not part of this repository.
Its public parts come from other datasets with their own terms: Harrison et al. 2023 (`practical/`),
MKA (Rawf et al. 2024, CC BY 4.0, `mka/`) and Noiseless (N. C. Duy, Kaggle, `noiseless/`).

License of KeystrokeDetection:

```
MIT License

Copyright (c) 2025 Julia Przybytniowska

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
