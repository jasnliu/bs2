# Optional reproduction of training (not needed to run bs2)

Use the installation from the root for feature generation. Training additionally needs libfluidsynth, TimGM6mb.sf2, `pyfluidsynth` (in the bs2 venv here), and a CPU PyTorch env (`../bpm2/.venv/bin/python` with PyTorch 2.8.0+cpu on this machine). No CUDA. Datasets and weights are local. Use a fresh worktree/empty output folders for reproduction; training refuses to overwrite. Library/kernel changes can change floating point results.

```bash
export OPENBLAS_NUM_THREADS=1
P=.venv/bin/python
T=../bpm2/.venv/bin/python
$P scripts/fetch_aux.py train
$P training/make_bank.py
$P training/make_bank.py --tiny
$P training/mixtures.py --count 300 --name gm300
$T training/fit.py gm300 --output models/role-gm.npz
$P training/mixtures.py --real --seed 1840 --count 650 --name sol650
$T training/fit.py gm300 sol650 --output models/role-real.npz
$P training/jazz.py
$T training/fit.py gm300 sol650 jazz18 --output models/role-samba.npz
$P training/scene_data.py
$T training/fit_scene.py
$P training/stems.py
$T training/fit.py gm300 sol650 jazz18 stems --output models/role-stems.npz
```

Real instrument bank and raw training manifests live under `data/train`; `jazz18/manifest.json` identifies the 18 separate async songs, targets and SHA-256s. `stems/sources.json` identifies the exact members and SHA-256s of the eight-song subset mixed at altered foreground and kit levels. MIDI from those particular close mics was used for weak training labels, not claimed to be ground truth and never supplied to the extractor. Long-range features at deployment see only the past; all training and inference paths initialize fresh. Stock task scoring files must never be passed to these scripts.
