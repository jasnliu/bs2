# Reproducing Foreground v1

Inference and automated tests use only the installed BS2 checkout and its normal Python venv. Do **not** run setup over a working environment. No Torch, network access or sibling repository is needed for transcription. Launch from the BS2 root.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONPATH="$PWD"
B=.venv/bin/python
sha256sum --quiet -c foreground-v1.sha256
$B -m pytest -q
./foreground.sh file --help
```

The local additive archive `build/bs2-foreground-v1-addon.tar.gz` targets a **matching BS2 installation with both earlier add-ons**. Unpack in a fresh copy, not over modified models. It has no private WAVs, event dumps or training data. Runtime model files are under `foreground_v1/weights/`. Original comparison checkout: `0344965`.

## Inspect the actual run

Private output root: [runs/foreground-v1](../../runs/foreground-v1). [Pooled summary and paired bootstrap](../../runs/foreground-v1/summary.json), [per-solo counts](paired.csv), [frozen hashes](../../runs/foreground-v1/freeze.sha256), [panel](../../runs/foreground-v1/panel.json), [alignment evidence](../../runs/foreground-v1/audit.jsonl), [pulse checks](../../runs/foreground-v1/beats.json), [piano intervention](../../runs/foreground-v1/piano-stress.json), [drum intervention](../../runs/foreground-v1/drums-stress.json), [sampled-key](../../runs/foreground-v1/swap-comparison.json) and [recorded-key](../../runs/foreground-v1/recorded.json) controls, [paced delivery](../../runs/foreground-v1/transport/paced.json) and [virtual capture](../../runs/foreground-v1/transport/virtual.json). Event arrays in `events/<policy>/auto/<song>.json` are [start sample, end sample, pitch, censored flag]. The file and socket traces in `live/` and `transport/` carry actual commitments; large throughput batches are not a valid latency clock.

In the CSV, `song` is the source index and `melid` the WJD solo ID. Exclude validation and report guitar separately to reproduce the wind headline. `N` = reference onsets; `matched` includes wrong pitches; `joint` requires both. `attacks` = inserted attacks inside pause cores; `broken` counts cores with attacks, `touched` cores with any predicted sound. `returns_ok` counts correct next notes. `length_ok` requires exact attack plus non-censored duration agreement. `scores/<split>/<policy>.json` also gives per-gap [return reference index, left, right, inserted attacks, occupied seconds, correct return]. Use the original source times for listening.

To recompute the summary and verify the saved MIDI and paired delivery results without refitting (these commands rewrite derived summaries only):

```bash
$B -m research.foreground.results
$B -m research.foreground.checks
cmp runs/foreground-v1/paired.csv research/foreground/paired.csv
```

## Rebuild from local research inputs

Use a **separate, clean research checkout** for the following. Preserve the relative sibling paths. The snapshot/align scripts, CLI and transport use exclusive destinations. Caches assume unchanged input versions. Do not mix a previous run's files with a new experiment. This is a reconstruction recipe, not an instruction to reselect the release based on reserved scores.

Read-only inputs: local WJazzD 2.1 DB, BS2 `data/ready_v2` (old manifests, training crops/features, beat checks and drum2 stress cuts), `links.txt`, and `data/wjd/manifest.csv`. Same full ensemble files formerly in the acquisition directory are now at `../bs3/eval_data`. Training augmentation reads `../bs3/data/training-v2` JazzSAMBA stems. `../bs4/data/audit/manifest.json` identifies inherited exposure. Further controls use BS4's length-v1 URMP recipes and controls, BS3's pre-existing MAESTRO arrays, the local guitar/bass fixtures and `../bpm2`. No sibling outputs. Research fitting here used Python 3.12, CPU Torch 2.14.0 and NumPy 2.5.5 in the already installed sibling environment. Seeds, loss terms, CPU threads and model exports are explicit in the training modules.

```bash
D=runs/foreground-v1
mkdir -p "$D"/{cache,events,fit}
export XDG_CACHE_HOME="$PWD/$D/cache"
T=../bs4/.venv/bin/python
$B scripts/ready/snapshot.py --folder ../bs3/eval_data --out "$D/snapshot.json"
$B scripts/ready/align_ready.py --snapshot "$D/snapshot.json" --output "$D/audit.jsonl" --workers 3
$B -m research.foreground.panel
../bpm2/.venv/bin/python -B -m research.foreground.beats
$B -m research.foreground.cache val train piano -j 4
$B -m research.foreground.render val v1 -j 3
$B -m research.foreground.score val v1
$T -m research.foreground.fit parent acoustic track
$T -m research.foreground.fit track acoustic --mix
$T -m research.foreground.recurrent
$T -c 'from research.foreground.recurrent import train;train(417)'
$B -m research.foreground.offset
$T -m research.foreground.offset --fit
$B -m research.foreground.dev v1 parent-362-e18 acoustic-362-e18 track-362-e18 --th .4 .45 .48 .5 .55 .58
$B -m research.foreground.dev track-mix-362-e18 gru-915-e10 --rest 0 3 --th .4 .45 .48 .5 .55
$B -m research.foreground.blend
```

The four frozen runtime NPZ files correspond to the same filenames in `$D/fit`. Compare arrays before running a new analysis; do not overwrite shipped files. Exact training results can depend on CPU/library versions. `dev.py` is an attack-only sweep using a nominal 48 kHz rounding grid; final scores use actual sample rates and release decisions. Reproduce the initial release grid before the cold-start guard, the matched short source controls, and final continuous-song evaluation:

```bash
$B -m research.foreground.matrix val --offset -j 3
$B -m research.foreground.calibrate
$B -m research.foreground.swaps development
for split in val held later; do
  $B -m research.foreground.matrix "$split" -j 4
  $B -m research.foreground.score "$split" v1 balanced clean open
done
$B -m research.foreground.results
$B -m research.foreground.controls piano
$B -m research.foreground.controls drums
$B -m research.foreground.swaps comparison
$B -m research.foreground.recorded
$B -m research.foreground.piano_check
$B -m research.foreground.strings
```

The batched observer shares local convolution evidence and runs the same hypothesis sequence as live. Frame assignment stops at each accepted next onset. Release features have only causal prefix operations; no backwards smoothing or revision. In the original run the long combined job was interrupted and resumed by panel with `--resume` after checking the frozen hashes. Output for a complete song was retained; partial groups were resubmitted. The final counts include both panels in full.

```bash
song=$($B -c 'from research.foreground.panel import songs;print(next(s["path"] for s in songs("later") if s["id"]=="195"))')
mkdir -p "$D/live"
./foreground.sh file "$song" --block 4093 -o "$D/live/195-balanced.mid" --events "$D/live/195-balanced.jsonl" --notes "$D/live/195-balanced.json"
./length.sh file "$song" --block 1024 -o "$D/live/195-v1.mid" --events "$D/live/195-v1.jsonl" --notes "$D/live/195-v1.json"
$B -m research.foreground.transport
$B -m research.foreground.transport --virtual
```

Virtual capture uses GCC, ALSA headers, `native/replay_pcm.c`, an isolated per-process PCM configuration, and a checksum of the entire supplied input. Neither test opens a physical MIDI port. The existing packet protocol distinguishes capture and file shutdown reasons on a censored last note. The checker permits only this documented reason change.
