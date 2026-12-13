# bs2 — the soloist's performed MIDI line

**For full-song transcription with performed lengths and cleaner pauses, use [Foreground v1](FOREGROUND.md):** `./foreground.sh file performance.wav -o data/out/solo.mid --notes data/out/solo.json`. It follows the changing foreground automatically. The earlier [Note Lengths v1](NOTE_LENGTHS.md) remains available unchanged via `./length.sh`, as do the original onset-only entrypoints.

One mono ensemble signal in; one unquantized, monophonic line of MIDI note-ons out. The same stateful detector runs on files and live input. **Experimental:** it still misses notes and follows accompaniment, especially with a loud kit. Do not use it as an unattended ground-truth labeler or connect it to a robot on the strength of a file replay. See [the new held-recording results](READY_RESULTS.md), [the original frozen baseline](RESULTS.md), and [recording provenance](research/ready2/REPRODUCE.md).

The GitHub checkout includes the inference code and runtime weights. Bring your own audio. Private datasets, generated examples, and experiment outputs are not bundled; links to those files and the full research checksum checks require the original workspace.

## New stage model

For horn solos, or when you do not know which instrument is soloing, start here. The new model was tested across 97 complete annotated solos on 62 held-out recordings; it does not run a large separator on stage. No kit reference, manual labeling, prior listening, or training on your band is required.

```bash
./setup.sh                                      # first install only
./stage.sh file /path/to/full-recording.wav -o output/solo.mid
./stage.sh file /path/to/full-recording.wav -o output/cued.mid --soloist sax
./run.sh devices                                # inspect devices; does not start capture
./stage.sh live --device 3 --soloist trumpet --timing balanced
```

Device 3 is an **example**, not a required input. Live defaults to a new **unconnected** MIDI source. No speakers, hardware MIDI outputs or recording are enabled by default. `--record NEW.wav` and `--log NEW.jsonl` are explicit opt-ins. The same `--timing quick|balanced|confirm` switch works on files and live. On the held loud-drum panel, their replay delivery p95 was 172 / 210 / 291 ms; confirm recovered 23 more notes than balanced out of 550 and emitted 8 more extras. The independent virtual ALSA receiver gave a similar result on one loud trumpet excerpt. Physical latency and musical stage response remain untested.

`--soloist` defaults to `auto`; optional choices include `sax`, `trumpet`, `trombone`, `clarinet` and `guitar`. Use `--soloist bass` to retain the legacy full-range detector: there are **no scored bass solos** in this WJD sample. A `piano` cue is accepted without subtracting piano, but piano solo transcription remains outside the task. No-cue mode is not validated for a bassist taking the lead. Supply an approximate, user-known order **if desired**, e.g. `--soloist sax --cues order.json` with `[{"t":92.0,"soloist":"bass"},{"t":170.0,"soloist":"trumpet"}]`. Times are seconds from input sample zero. The tracker starts a fresh state at each actual role change; a late or early cue may lose an entrance. Do not present WJD's precise boundaries as available stage cues.

For a prepared WJD solo, the [manifest](data/ready_v2/manifest.csv) lists the source filename ID, original sample range and private listening crop. Write MIDI on **the full recording's clock** without transcribing its heads or hand-shifting either file:

```bash
.venv/bin/python scripts/ready/export_solo.py 353 --soloist sax --clock source -o output/m353.mid
```

Choose `--clock crop` when importing next to the cut WAV instead. [Example full-source MIDI](examples/ready2/m353-source.mid) · [New results and limitations](READY_RESULTS.md) · [Reproduce or remix the drummer](research/ready2/REPRODUCE.md).

## Previous detector (unchanged)

From the project directory (tested on Linux Mint with Python 3.12):

```bash
./setup.sh                               # once on a fresh copy; no sudo, model download or training
./run.sh file /path/to/recording.wav -o output/solo.mid --json output/solo.json
./run.sh devices                         # list audio inputs and MIDI destinations
./run.sh live --device 3                 # replace 3 with the current mono input index
```

No roster, chorus plan, sound examples, prior songs or listening period. Recorded stereo files downmix to mono. For a USB input requiring **two hardware channels**, read only channel 1 with `./run.sh live --device 3 --input-channels 2 --channel 1`. Default live settings: 48 kHz, blocks of 256 input samples; hardware and driver must support the requested settings. `--rate 44100` is also available. `--device` accepts an index or an unambiguous PortAudio input name. Listed indices can change.

Live creates a **new unconnected ALSA sequencer source** called `bs2 foreground`. It does not auto-route to a drum kit, synth or robot. Ctrl-C stops. If explicitly desired, use `--port N` to target a destination from `devices`. Messages are channel 1 note-on, velocity 80, and short note-off, never pitch bend. To make a synchronized **local** test recording **only when the people being recorded consent**:

```bash
./run.sh live --device 3 --input-channels 2 --channel 1 --seconds 60 \
  --record output/rehearsal.wav --log output/rehearsal.events.jsonl
```

Recording and event logging are **off by default**. Capture errors, input discontinuities and queue overflow stop the run instead of silently closing time gaps. A partial log/WAV can remain for diagnosis. The JSONL `t` is estimated onset, `p` sounding MIDI number, `ready` last model-frame clock, `delivered` actual time just after the API sends the note. The latter is still **not** a sensor measurement of an acoustic drum response. Existing output files are not overwritten; only the file command has an explicit `--force`.

## Synchronization and limits

Audio sample **zero** is MIDI time zero, even if the first seconds are silent. The SMF uses 9,600 ticks/quarter at 500,000 µs/quarter, i.e. **19,200 ticks per second**; the constant tempo encodes seconds, not tempo estimation. Note-on tick = nearest integer to `performed_seconds × 19200`. Keep original audio at project zero and honor the SMF tempo/time base; don't stretch either import to the DAW tempo. No downbeat shift, swing/beat snapping, post-hoc corrections or FL installation. Local round-trip is within half a MIDI tick (26.1 µs); that measures file placement, **not** detector timing error. In a live MIDI cable/ALSA stream the note necessarily arrives after the real attack. Nothing is sent retroactively.

The detector does not try to recognize heads, piano solos or double-stops; output in excluded passages is unspecified. A changing F0 is treated as one scoop if its intermediate pitches don't establish a separate stable state. An additional stable target or a clear reattack can trigger a new note; rapid slides and masked reattacks can still be misgrouped. Fixed-lag path scores and time/frequency evidence decide online; there is no final song-wide pitch quantization. The learned hypotheses cover MIDI 27–100, with a strongly periodic outer-range fallback in the line-family profiles; faint five-string low B and extreme highs are not guaranteed. No artifact depends on CUDA or an NVIDIA card.

## Tests / historical provenance

For the current ready-folder experiment, use [these instructions](research/ready2/REPRODUCE.md); **do not run audio fetchers**. The fetch commands below are the record of how the original, separate tiny benchmark was built, not a step in setup or in the new experiment.

```bash
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q
.venv/bin/python scripts/fetch_wjd.py
.venv/bin/python scripts/prepare_wjd.py
.venv/bin/python scripts/skips.py
scripts/beats.sh                            # scorer/review only, requires sibling ../bpm2
.venv/bin/python scripts/timing_audit.py
.venv/bin/python scripts/fetch_aux.py guitar bass
.venv/bin/python scripts/prepare_guitar.py && .venv/bin/python scripts/prepare_bass.py
.venv/bin/python scripts/sync_supplement.py  # independent studio recordings; weak note labels
```

Run directories must have new names. The selected default, exact frozen evaluation commands, per-take results, held-out errors, and physical-live gaps are in [RESULTS.md](RESULTS.md). Public research audio is not a bundled redistributable corpus. [Model notices](models/README.md), [training reproduction](training/README.md), [score contract and splits](research/PROTOCOL.md). Deployment uses included local weights and NumPy/SciPy; tests for the external Basic Pitch comparison also use ONNX Runtime. [GPU benchmark](scripts/bench_gpu.py) is optional, requires Vulkan development headers, `glslc` and the actual Radeon compute queue. Dataset downloads and training are **not** setup steps for normal use.

**Default: `select`, CPU.** It compares harmonic peaks and three small independently trained note-candidate heads, uses recent timbre and fractional tuning as soft evidence, detects reattacks from changes at harmonics against the space between them, and commits to one foreground line after a short fixed lag. A clear attributed attack can use the most plausible pitch even when several pitches compete; this is not a guarantee that all ambiguous attacks are detected. No runtime separation or recording-specific training. `./run.sh profiles` lists research alternatives, including ablations that are deliberately worse.
