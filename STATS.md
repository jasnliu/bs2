# BS2 model performance statistics

**Local evidence as of 2026-12-08.** This is a comparison of foreground solo **note-on** detectors: can each one find the soloist’s attack and exact sounding pitch in a mono ensemble mix, without treating the accompaniment as the solo? It is not a model of note lengths, dynamics, drum generation, or physical stage response.

**Best supported default: ReadyLine v2, Balanced, no cue.** On the same 62 held recordings it got **28,745 of 38,220 notes right (75.2%)**, versus **25,206 (65.9%)** for the legacy `select`. It emitted **5,232** extra events instead of **12,030**. For a known soloist family, Confirm reached **29,413 (77.0%)**; on the boosted-drum panel its p95 replay delivery was **291 ms**, versus **210 ms** for Balanced. The older model still did better on repeated pitches and on clarinet. These tradeoffs matter for a reactive drummer.

[Scoring and data](#scope) · [Release comparison](#held) · [Instruments and entrances](#strata) · [Eight checkpoints](#checkpoints) · [All 43 legacy profiles](#legacy) · [Legacy held tests](#first-release) · [Drum stress and separators](#stress) · [Latency and compute](#latency) · [Per-solo ledger](#ledger) · [Audit and reproduction](#audit)

<a id="scope"></a>

## 1. What was scored

For the headline, match reference and predicted onsets one-to-one in time order within **±50 ms**, maximizing the number of matches and breaking ties by least total absolute timing error. **Pitch is not used to choose pairs**; joint credit then requires the exact MIDI semitone **and octave**. Scores include the first note and rests inside the specified intervals. Nothing is snapped to a beat, forgiven by ear, or revised after emission. This timing proxy is not the eventual drum model’s own quantizer. [Scorer](bs2/score.py) · [Legacy evaluation contract](research/PROTOCOL.md) · [Stage evaluation contract](research/ready2/PROTOCOL.md).

| Quantity | Definition and interpretation |
|---|---|
| Joint / verified (joint recall) | Correct time **and** pitch (`J`) / **all** pitch-verified target notes (`N`), not just the ones found. |
| Matched / misses / extras | `M` time matches; misses = reference onsets − `M`; extras = scored outputs − `M`. A time-matched wrong pitch is neither a miss nor an extra but is **not** joint-correct. |
| Exact precision / exact F1 | On fully pitch-labeled passages, `E = M + extras`; exact precision = `J/E`, exact F1 = `2J/(N+E)`. Both charge for wrong pitches. Pitch among time matches = `J/pitch-verified matches` and can be high despite low recall. |
| Octave / rest / repeat | Octave errors are wrong pitches separated by a nonzero multiple of 12. A rest extra is an extra >50 ms from all annotated sounding spans at the official tolerance; its physical source is unknown. A repeat target has the same pitch as the preceding reference within the interval; correct repeats are joint-correct attacks. |
| Onset error vs delivery | Signed onset error is predicted performed time minus annotated time; positive is late. Decision is model-ready time minus that reference. Replay delivery adds block arrival, compute and queue; receiver time is a separately measured virtual MIDI clock. All latency percentiles are **conditional on a time match**, not statistics for missed notes. |
| Weighting | Primary totals are micro (sum notes before division). Macro below averages solo percentages equally. Different doses, timing modes, family cues, and checkpoints reuse notes; never add their denominators as independent performances. A dash means unmeasured/not applicable, not zero. |

**Data behind the large comparison.** The stage team froze a snapshot of **236 unique completed source recordings** (23.72 hours of full music; three duplicate names skipped). WJD supplies transcriptions/metadata, not the source audio. Of 298 candidate solo/file pairs, 267 passed time and pitch checks, one passed for onset only, 30 failed timing. The 268 prepared solo crops cover 206 distinct recordings, 67 players and 126,280 transcribed onsets; those are **not** all held-out labels. The table uses manifest crop duration, not scored-note time or the duration of each original album track.

| Split / eligible labels | Solos | Recordings | Players | Reference onsets | Crop hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| Training, fitted | 150 | 126 | 41 | 79,497 | 4.727 |
| Training, onset only (not fitted) | 1 | 1 | 1 | 375 | 0.031 |
| Validation, model selection | 20 | 17 | 9 | 8,188 | 0.556 |
| Held, final clean test | 97 | 62 | 28 | 38,220 | 2.672 |

Players can occur in more than one row; split-specific counts need not add to 67. Recording groups were assigned before fitting; no byte-identical recordings cross splits. An affine clock fitted from human score landmarks was tested on separate landmarks, **not** aligned against detector predictions. No per-note time warping. None of 18 deliberately mismatched performance controls passed. Alignment screening can favor audible solos. The old 182-/247-note development and 220-pitch-note held samples are a **different experiment**, not training or validation of this network. [Take/crop manifest](data/ready_v2/manifest.csv) · [Snapshot](data/ready_v2/snapshot.json) · [Wrong-take control](data/ready_v2/decoys.json) · [Alignment and source audit](research/ready2/REPRODUCE.md).

<a id="held"></a>

## 2. Releases on identical held recordings

Every row below hears the same 97 complete annotated solos, covering 38,220 pitch-verified notes. `auto` gets no family identity; the supplied family is not a note, time, beat map or isolated stem. `Confirm` and `Balanced` share weights. [Legacy per-solo and aggregate score](runs/ready2-held-select/summary.json) · [ReadyLine per-solo and aggregate score](runs/ready2-held-stage/summary.json).

| Input / decoder | Joint / all targets | Outputs `E` | Exact precision | Exact F1 | Onsets matched | Misses | Extras |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy select | 25,206/38,220 (65.9%) | 40,298 | 62.5% | 64.20% | 28,268 | 9,952 | 12,030 |
| Balanced · auto | 28,745/38,220 (75.2%) | 36,235 | 79.3% | 77.21% | 31,003 | 7,217 | 5,232 |
| Balanced · known family | 28,548/38,220 (74.7%) | 35,576 | 80.2% | 77.37% | 30,826 | 7,394 | 4,750 |
| Confirm · known family | 29,413/38,220 (77.0%) | 36,907 | 79.7% | 78.30% | 31,755 | 6,465 | 5,152 |

| Input / decoder | Wrong pitch on a match | Correct pitch among matches¹ | Octave errors | Rest extras (% of extras) | Joint repeats / 2,304 | Signed onset p50 ms | Abs onset p50 / p95 ms | Decision p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy select | 3,062 | 89.2% | 306 | 3,772 (31.4%) | 1,520/2,304 (66.0%) | +2.5 | 11.1 / 36.2 | 59.8 / 102.8 |
| Balanced · auto | 2,258 | 92.7% | 174 | 1,482 (28.3%) | 1,055/2,304 (45.8%) | +4.3 | 11.1 / 34.4 | 169.5 / 201.2 |
| Balanced · known family | 2,278 | 92.6% | 186 | 1,291 (27.2%) | 1,086/2,304 (47.1%) | +3.0 | 10.9 / 34.3 | 168.0 / 200.1 |
| Confirm · known family | 2,342 | 92.6% | 186 | 1,424 (27.6%) | 1,141/2,304 (49.5%) | +2.7 | 11.0 / 34.6 | 247.6 / 279.8 |

¹ Conditional pitch is not joint recall. The new auto model recovers 3,539 more joint-correct notes and cuts extra events by 6,798 (56.5%). But repeat recovery **fell from 1,520/2,304 to 1,055/2,304**. Balanced with a named family avoids 482 extras at the cost of 197 correct notes relative to auto; Confirm with the same cue recovers 865 at the cost of 402 extras. The small onset placement errors are **not** the time at which the drummer can react.

**Variation between performances.** The auto-minus-legacy pooled joint gain was 9.26 percentage points. Resampling whole recordings in pairs (5,000 draws, seed 20261207) gives a descriptive 95% interval of **6.8 to 11.8 points**. Across 62 individual recordings, auto got more / equal / fewer joint-correct notes on **52 / 0 / 10**; it produced fewer / equal / more extras on **60 / 0 / 2**. Related musicians and sessions may recur; this is not a confidence interval for a live microphone. [Bootstrap implementation](scripts/ready/report.py).

| Decoder | Mean per-solo joint recall | Worst | 25th percentile | Median | 75th percentile | Best |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Legacy select | 67.5% | 20.7% | 62.3% | 71.4% | 75.6% | 94.8% |
| Balanced · auto | 74.2% | 22.6% | 69.6% | 77.5% | 81.6% | 92.2% |
| Balanced · known family | 74.0% | 28.9% | 70.0% | 77.0% | 81.2% | 93.1% |
| Confirm · known family | 76.7% | 28.4% | 73.1% | 79.5% | 83.5% | 94.0% |

**Does changing the onset tolerance overturn the comparison?** Diagnostic re-score of the *same archived emissions*, no new held inference. Cells are joint-correct / 38,220 (percent), then extras. Official ±50 ms counts were independently matched to both frozen summaries, including total outputs and time matches. At stricter tolerances some formerly matched events become both an extra and a miss; no model gets to change what it played.

| Mode | ±25 ms | ±50 ms (official) | ±75 ms |
| --- | ---: | ---: | ---: |
| Legacy select | 21,635/38,220 (56.6%), +16,377 | 25,206/38,220 (65.9%), +12,030 | 25,885/38,220 (67.7%), +10,926 |
| Balanced · auto | 25,019/38,220 (65.5%), +9,508 | 28,745/38,220 (75.2%), +5,232 | 29,217/38,220 (76.4%), +4,582 |
| Balanced · known family | 24,911/38,220 (65.2%), +8,962 | 28,548/38,220 (74.7%), +4,750 | 28,972/38,220 (75.8%), +4,142 |
| Confirm · known family | 25,541/38,220 (66.8%), +9,628 | 29,413/38,220 (77.0%), +5,152 | 29,882/38,220 (78.2%), +4,502 |

<a id="strata"></a>

## 3. Instruments, unseen players and entrances

Each cell is **joint notes, +extras (joint recall)**. Family rows partition all notes; player rows are a separate partition of those same notes. Player novelty here concerns the new model only, not the training histories of pretrained controls.

| Subset | Solos / players | Notes | Legacy select | Balanced auto | Balanced cued | Confirm cued |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Saxophone | 61 / 17 | 26,264 | 17,164, +8,159 (65.4%) | 20,159, +3,394 (76.8%) | 19,836, +2,942 (75.5%) | 20,448, +3,208 (77.9%) |
| Trumpet / cornet | 24 / 6 | 7,787 | 5,468, +2,882 (70.2%) | 5,724, +1,240 (73.5%) | 5,763, +1,106 (74.0%) | 5,931, +1,190 (76.2%) |
| Trombone | 8 / 3 | 2,558 | 1,883, +618 (73.6%) | 1,900, +452 (74.3%) | 1,935, +503 (75.6%) | 2,011, +547 (78.6%) |
| Clarinet family | 3 / 2 | 760 | 341, +249 (44.9%) | 292, +111 (38.4%) | 291, +129 (38.3%) | 297, +136 (39.1%) |
| Guitar | 1 / 1 | 851 | 350, +122 (41.1%) | 670, +35 (78.7%) | 723, +70 (85.0%) | 726, +71 (85.3%) |
| Player in neither training nor validation | 79 / 20 | 32,047 | 20,710, +10,525 (64.6%) | 23,893, +4,454 (74.6%) | 23,653, +3,962 (73.8%) | 24,383, +4,307 (76.1%) |
| Player also in training or validation | 18 / 8 | 6,173 | 4,496, +1,505 (72.8%) | 4,852, +778 (78.6%) | 4,895, +788 (79.3%) | 5,030, +845 (81.5%) |

Sax supplies most labels, so the pooled rate is not an average across instruments. Auto’s largest absolute gain is on sax; on clarinet it drops from 341 to 292 correct while also eliminating 138 extras. The guitar result is one solo; unnotated double-stops cannot be ruled out. WJD `bs` is **baritone sax**, not bass. No verified bass solo and no piano-solo result on this split; the explicit bass cue routes to legacy `select`, not the new weights.

**Finding the incoming player.** A clean crop starts a fresh detector; a continuous handoff does not. The second test uses 17 natural same-recording soloist transitions with ≤4 s between annotated notes, 16 s of continuous audio, no cue, no reset and no change signal. These overlap the generalization corpus; do not add them as separate held notes.

| Full-solo first note (97 starts) | Correct pitch + time | On-time wrong pitch | Missed |
| --- | ---: | ---: | ---: |
| Legacy select | 58 | 17 | 22 |
| Balanced · auto | 70 | 11 | 16 |
| Balanced · known family | 71 | 8 | 18 |
| Confirm · known family | 72 | 10 | 15 |

| Continuous, uncued | First: correct / wrong / miss | Extras ±50 ms of first note | Joint in first 5 s | Extras in first 5 s | Events in unlabeled gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Legacy select | 13 / 2 / 2 | 0 | 193/299 (64.5%) | 96 | 42 |
| Balanced auto | 13 / 1 / 3 | 0 | 219/299 (73.2%) | 42 | 7 |

Both models recovered 13/17 first notes, but in the following five seconds auto recovered 26 more notes while emitting 54 fewer extras. Events in the unannotated gap are **not** classified as false. [Transition-level evidence](runs/ready2-handoffs/summary.json).

<a id="checkpoints"></a>

## 4. ReadyLine v2: all eight saved checkpoints

One neural architecture, not eight unrelated models: 12 spectral features for each of 72 MIDI pitches (28–99), 22.05 kHz mono, a 220-sample hop (~10 ms), 1,792-sample trailing analysis window, 24-channel network with four residual blocks, family embedding and two outputs (pitch activity and attack). Auto is trained using cue dropout. `k` means **additional** updates after the 2,200-step base; that training included independently mixed drums from eight training-only donors, not a separated solo stem. The original model, the continued model and different timing decoders are distinct comparisons. [Architecture](readyline/net.py) · [Feature extractor](readyline/features.py) · [Base training manifest](runs/ready2-fit/training.json) · [Kit continuation](runs/ready2-fit-kit/training.json).

**Common operating point, not a retrospective selection.** For every checkpoint: peak threshold **0.73**, transition fallback off, Balanced. Clean validation = 20 complete solos, **8,188** reference notes. Loud validation = 9 shorter passages from validation recordings, same-recording drums boosted **+12 dB**, **413** notes. Each cell is **joint, +unmatched extras; exact F1**. Early/less confident checkpoints can look weak at the release threshold; this is not each checkpoint’s individually optimized score.

| Saved checkpoint | Score source | Clean · auto | Clean · cued | Loud · auto | Loud · cued |
| --- | ---: | ---: | ---: | ---: | ---: |
| [400](runs/ready2-fit/model-400.pt) | new run | 3,760, +2,866; 49.55% | 2,607, +1,592; 41.42% | 102, +36; 36.56% | 94, +43; 34.06% |
| [1000](runs/ready2-fit/model-1000.pt) | [clean](runs/ready2-val-1000/summary.json) / [loud](runs/ready2-loudval-1000/summary.json) | 5,849, +1,472; 72.18% | 5,796, +1,279; 73.15% | 249, +55; 67.03% | 237, +37; 67.04% |
| [1600](runs/ready2-fit/model-1600.pt) | [clean](runs/ready2-val-1600/summary.json) / [loud](runs/ready2-loudval-1600/summary.json) | 5,678, +764; 75.30% | 5,629, +701; 75.20% | 246, +24; 70.69% | 250, +16; 72.25% |
| [2200](runs/ready2-fit/model-2200.pt) | [clean](runs/ready2-val-2200/summary.json) / [loud](runs/ready2-loudval-2200/summary.json) | 6,121, +1,165; 76.15% | 5,914, +921; 76.09% | 258, +28; 72.27% | 236, +17; 69.41% |
| [k400](runs/ready2-fit-kit/model-400.pt) | new run | 6,071, +1,076; 76.13% | 6,144, +1,175; 76.11% | 277, +36; 74.36% | 284, +42; 74.44% |
| [k1000](runs/ready2-fit-kit/model-1000.pt) | [clean](runs/ready2-val-k1000/summary.json) / [loud](runs/ready2-loudval-k1000/summary.json) | 6,216, +993; 78.15% | 6,330, +1,049; 78.59% | 272, +27; 74.93% | 275, +27; 75.55% |
| [k1600](runs/ready2-fit-kit/model-1600.pt) | new run | 6,357, +1,065; 78.88% | 6,271, +935; 78.88% | 287, +31; 76.94% | 277, +24; 76.20% |
| [k2100](runs/ready2-fit-kit/model-2100.pt) | [clean](runs/ready2-val-k2100/summary.json) / [loud](runs/ready2-loudval-k2100/summary.json) | 6,461, +1,222; 78.61% | 6,400, +1,089; 78.79% | 298, +42; 77.40% | 297, +34; 78.36% |

**Original selection (before opening held results).** Five candidates had the full search: choose the operating point for each mode by `0.75 × clean F1 + 0.25 × loud F1`, then average auto and cued to select the checkpoint. This is a weighted mean of two rates, not pooling 8,601 notes. The last row won. The three new common-threshold measurements above were not retroactively entered into the release decision. [Selection record](research/ready2/SELECTION.json) · [Selection code](scripts/ready/freeze.py).

| Original candidate | Auto threshold | Auto weighted F1 | Cued threshold | Cued weighted F1 | Mean of modes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1000 | 0.73 | 70.89% | 0.73 | 71.63% | 71.26% |
| 1600 | 0.68 | 75.45% | 0.68 | 75.97% | 75.71% |
| 2200 | 0.73 | 75.18% | 0.68 | 75.17% | 75.18% |
| k1000 | 0.73 | 77.35% | 0.73 | 77.83% | 77.59% |
| k2100 | 0.73 | 78.31% | 0.73 | 78.69% | 78.50% |

On the identical clean validation set the frozen legacy baseline recorded **5,904/8,188, +2,469, exact F1 68.77%** ([baseline](runs/ready2-val-select/summary.json)). At the common cutoff, going from base 2200 to k2100 increased loud auto joint notes from 258 to 298 while extras changed from 28 to 42. Continued training changed both fit time and augmentation: this comparison does **not** isolate the causal effect of drums alone.

**Decoder and optimization controls.** The [original step-400 pilot](runs/ready2-val-400/summary.json) only searched thresholds 0.13–0.43. For step 1600 on full clean validation, the best [contour segmentation](runs/ready2-val-1600/contour.json) got auto 6,079 correct, +1,208 extras, F1 76.55%; cued 6,106, +1,232, F1 76.66%. The best [peak grid](runs/ready2-val-1600/summary.json) got auto 6,132, +1,115, F1 76.53%; cued 6,101, +1,059, F1 76.46%. Both gains for contour were under the prespecified half-point preference for the simpler peak rule. At k2100 the clean grid gives identical counts with the transition flag on or off at all eight thresholds in both modes; equality of aggregate counts is not a universal event-level guarantee. The loud grid only evaluated fallback off.

| Training phase | Published checkpoints (steps in phase) | Logged batch losses at those steps | Elapsed seconds at final saved step |
| --- | ---: | ---: | ---: |
| Base | 400, 1000, 1600, 2200 | 0.943, 0.907, 0.627, 0.58 | 454.9 |
| Kit continuation | 400, 1000, 1600, 2100 | 0.772, 0.838, 0.779, 0.992 | 268.9 |

These losses are sampled **training-batch objectives**, not note error rates or held scores. Elapsed fit times are from those logs, not inference latency. [Base fit log](data/ready_v2/train.log) · [Continuation fit log](data/ready_v2/train-kit.log) · [Training code](scripts/ready/train.py).

<a id="legacy"></a>

## 5. Legacy series: all 43 executable profiles

A **profile** changes the front end, evidence, thresholds or decoder lag; it is not necessarily an independently trained model. The 43 names below exhaust `bs2.engine.PROFILES`. The five learned local weight files are reused by many configurations. Spotify Basic Pitch, HS-TasNet, HTDemucs and FiloSax are externally pretrained comparisons, not models trained by this project. [Profile dispatch and deterministic baselines](bs2/engine.py) · [Line decoder](bs2/line.py) · [Weight provenance](models/README.md).

| Profile family | What changed |
|---|---|
| `peak`, `comb`, `voice`, `slow` | Single spectral peak → harmonic comb → adapting timbre/register → longer commitment. No learned weight file. |
| `net`, `net-slow` | Past-window Spotify Basic Pitch activations adapted to one foreground line. This is not the stock full-song polyphonic decoder. Excluded from GuitarSet comparisons because of upstream training overlap. |
| `gm`, `role`, `samba` and `-slow`; `blend`, `focus` | Successive learned candidate heads, then acoustic/timbre blending or a more conservative rest gate. `role` is the real-tone head, historically logged as “real.” |
| `scene` variants; `ridge` variants | A learned competition layer on Samba features, or a partial/ridge-consensus alternative; different lag, gates and onset choices. |
| `line`, `stem`, `band`, `attack`, `swift` and variants | Combine a second candidate head with line tracking and reattacks; variations use stem-trained evidence, register/band handling, independent attack evidence, or shorter lag. A profile containing `stem` uses extra **training** mixtures; it does not perform live separation. |
| `concert`, `tuned`, `select` and their fast/slow versions | Fuse GM, Samba and stem-trained heads. Later versions refine acoustic pitch/tuning and change the foreground acceptance rule. `select` was the original frozen default, not selected by the stage held set. |

| Locally trained legacy weights | Bytes | Training input / supervision | Evaluated through | Epochs; first → final training loss |
| --- | ---: | ---: | ---: | ---: |
| [role-gm.npz](models/role-gm.npz) | 39,616 | 300 synthetic GM mixtures | gm / gm-slow; auxiliary head for line families | [10; 0.3396 → 0.1692](runs/train-gm.log) |
| [role-real.npz](models/role-real.npz) | 39,616 | GM + 650 real-tone mixtures from 2,105 selected TinySOL samples | role / role-slow | [10; 0.2887 → 0.191](runs/train-real.log) |
| [role-samba.npz](models/role-samba.npz) | 39,616 | GM + real tones + asynchronous JazzSAMBA (18 songs), weak stem labels | samba, blend, scene inputs, ridge and later families | [10; 0.2886 → 0.2051](runs/train-samba.log) |
| [scene.npz](models/scene.npz) | 46,648 | Competition / temporal selector on synthetic and training-only ensemble features | scene family; paired with the Samba head | [12; 1.5616 → 1.1567](runs/train-scene.log) |
| [role-stems.npz](models/role-stems.npz) | 39,616 | Adds independently varied kit/comp/foreground from eight training-only songs | stem-tagged profiles and third head in concert/tuned/select | [10; 0.2508 → 0.1863](runs/train-stems.log) |

Training loss is that head’s objective, not a note accuracy and not comparable across objectives. Legacy WJD, held guitar/bass and simultaneous studio material were not used to fit these heads. The later ReadyLine model **did** use its own WJD training split. [Legacy reproduction](training/README.md).

**Expanded WJD development: 247 pitch-verified notes, six annotated passages, five audio files, four original performances.** The two Pepper excerpts come from one recording; the Ory and Armstrong solo intervals share the same WAV. Use these rows to compare designs, **not** as 43 independent estimates of generalization. The 34 linked rows are the original development experiments (historical code versions); nine labeled *new* are reproducible runs of those profiles in the current frozen code. `J` = correct pitch and onset. Each row’s denominator is 247. All replay latency numbers are software measurements in ms, subject to host load; they are not isolated speed-benchmark rankings.

| Profile | Evidence | J (% of targets) | Extras | Misses | J / timed pitch matches | Exact F1 | Rest extras | Joint repeats | Replay p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `peak` | *new* | 67 (27.1%) | 252 | 66 | 67/181 | 19.71% | 117 | 6/22 | 51.3 / 78.6 |
| `comb` | *new* | 170 (68.8%) | 249 | 25 | 170/222 | 47.35% | 156 | 9/22 | 46.8 / 75.7 |
| `voice` | [dev4-voice](runs/dev4-voice/summary.json) | 172 (69.6%) | 243 | 25 | 172/222 | 48.31% | 147 | 9/22 | 46.7 / 76.3 |
| `slow` | [dev4-slow](runs/dev4-slow/summary.json) | 177 (71.7%) | 217 | 27 | 177/220 | 51.75% | 142 | 10/22 | 137.9 / 166.3 |
| `net` | *new* | 148 (59.9%) | 373 | 27 | 148/220 | 35.24% | 180 | 11/22 | 66.8 / 104.7 |
| `net-slow` | *new* | 143 (57.9%) | 308 | 34 | 143/213 | 37.24% | 135 | 11/22 | 157.6 / 203.6 |
| `gm` | *new* | 159 (64.4%) | 238 | 31 | 159/216 | 45.36% | 122 | 10/22 | 52.6 / 85.4 |
| `gm-slow` | *new* | 169 (68.4%) | 158 | 31 | 169/216 | 54.43% | 73 | 11/22 | 167.3 / 203.6 |
| `role` | *new* | 170 (68.8%) | 328 | 18 | 170/229 | 42.29% | 173 | 14/22 | 52.1 / 84.8 |
| `role-slow` | *new* | 177 (71.7%) | 192 | 24 | 177/223 | 53.47% | 105 | 13/22 | 167.9 / 200.6 |
| `samba` | [dev4-samba](runs/dev4-samba/summary.json) | 152 (61.5%) | 320 | 36 | 152/211 | 39.07% | 183 | 10/22 | 51.4 / 87.8 |
| `samba-slow` | [dev4-samba-slow](runs/dev4-samba-slow/summary.json) | 163 (66.0%) | 190 | 41 | 163/206 | 50.70% | 108 | 12/22 | 165.5 / 199.2 |
| `blend` | [dev4-blend](runs/dev4-blend/summary.json) | 173 (70.0%) | 167 | 33 | 173/214 | 55.10% | 92 | 13/22 | 62.4 / 94.0 |
| `focus` | [dev4-focus](runs/dev4-focus/summary.json) | 165 (66.8%) | 95 | 46 | 165/201 | 60.77% | 27 | 11/22 | 67.6 / 101.7 |
| `scene` | [dev5-scene](runs/dev5-scene/summary.json) | 144 (58.3%) | 152 | 54 | 144/193 | 48.65% | 79 | 7/22 | 46.8 / 81.2 |
| `scene-slow` | [dev5-scene-slow](runs/dev5-scene-slow/summary.json) | 152 (61.5%) | 116 | 56 | 152/191 | 54.87% | 62 | 7/22 | 162.3 / 196.7 |
| `scene-hybrid` | [dev5-scene-hybrid](runs/dev5-scene-hybrid/summary.json) | 160 (64.8%) | 142 | 45 | 160/202 | 54.15% | 76 | 10/22 | 47.0 / 80.6 |
| `scene-edge` | [dev5-scene-edge](runs/dev5-scene-edge/summary.json) | 159 (64.4%) | 142 | 45 | 159/202 | 53.81% | 76 | 9/22 | 47.0 / 80.6 |
| `ridge` | [dev6-ridge](runs/dev6-ridge/summary.json) | 165 (66.8%) | 210 | 33 | 165/214 | 49.18% | 107 | 9/22 | 63.8 / 94.5 |
| `ridge-tight` | [dev6-ridge-tight](runs/dev6-ridge-tight/summary.json) | 163 (66.0%) | 180 | 35 | 163/212 | 51.02% | 85 | 9/22 | 64.6 / 97.2 |
| `ridge-slow` | [dev6-ridge-slow](runs/dev6-ridge-slow/summary.json) | 168 (68.0%) | 161 | 32 | 168/215 | 53.93% | 79 | 11/22 | 155.9 / 188.3 |
| `line` | [dev7-line](runs/dev7-line/summary.json) | 173 (70.0%) | 145 | 29 | 173/218 | 56.72% | 58 | 11/22 | 54.4 / 90.9 |
| `line-open` | [dev7-line-open](runs/dev7-line-open/summary.json) | 170 (68.8%) | 178 | 26 | 170/221 | 52.63% | 81 | 11/22 | 52.3 / 85.7 |
| `line-slow` | [dev7-line-slow](runs/dev7-line-slow/summary.json) | 171 (69.2%) | 110 | 35 | 171/212 | 60.11% | 38 | 10/22 | 158.1 / 196.6 |
| `stem` | [dev10-stem](runs/dev10-stem/summary.json) | 173 (70.0%) | 138 | 26 | 173/221 | 57.10% | 46 | 11/22 | 56.2 / 93.0 |
| `stem-open` | [dev10-stem-open](runs/dev10-stem-open/summary.json) | 171 (69.2%) | 163 | 24 | 171/223 | 54.03% | 67 | 11/22 | 53.0 / 86.0 |
| `band` | [dev8-band](runs/dev8-band/summary.json) | 167 (67.6%) | 198 | 26 | 167/221 | 50.15% | 96 | 11/22 | 53.7 / 89.8 |
| `band-stem` | *new* | 168 (68.0%) | 216 | 20 | 168/227 | 48.70% | 100 | 11/22 | 55.2 / 94.4 |
| `band-slow` | [dev8-band-slow](runs/dev8-band-slow/summary.json) | 164 (66.4%) | 158 | 35 | 164/212 | 53.16% | 73 | 10/22 | 157.8 / 196.3 |
| `attack` | [dev9b-attack](runs/dev9b-attack/summary.json) | 172 (69.6%) | 198 | 23 | 172/224 | 51.42% | 78 | 11/22 | 53.3 / 89.5 |
| `attack-stem` | [dev10-attack-stem](runs/dev10-attack-stem/summary.json) | 168 (68.0%) | 173 | 25 | 168/222 | 52.34% | 58 | 9/22 | 55.4 / 90.9 |
| `attack-slow` | [dev9b-attack-slow](runs/dev9b-attack-slow/summary.json) | 173 (70.0%) | 164 | 26 | 173/221 | 54.75% | 58 | 10/22 | 157.1 / 192.7 |
| `swift` | [dev10-swift](runs/dev10-swift/summary.json) | 168 (68.0%) | 186 | 26 | 168/221 | 51.38% | 69 | 10/22 | 45.0 / 82.6 |
| `swift-stem` | [dev10-swift-stem](runs/dev10-swift-stem/summary.json) | 166 (67.2%) | 176 | 28 | 166/219 | 51.71% | 57 | 11/22 | 47.9 / 85.2 |
| `concert` | [dev11-concert](runs/dev11-concert/summary.json) | 168 (68.0%) | 178 | 26 | 168/221 | 52.01% | 70 | 11/22 | 54.7 / 92.9 |
| `concert-fast` | [dev11-concert-fast](runs/dev11-concert-fast/summary.json) | 167 (67.6%) | 184 | 25 | 167/222 | 51.15% | 71 | 11/22 | 47.4 / 86.4 |
| `concert-slow` | [dev11-concert-slow](runs/dev11-concert-slow/summary.json) | 169 (68.4%) | 140 | 35 | 169/212 | 56.43% | 48 | 11/22 | 158.4 / 195.8 |
| `tuned` | [dev12-tuned](runs/dev12-tuned/summary.json) | 185 (74.9%) | 187 | 25 | 185/222 | 56.40% | 72 | 13/22 | 54.6 / 93.8 |
| `tuned-fast` | [dev12-tuned-fast](runs/dev12-tuned-fast/summary.json) | 183 (74.1%) | 191 | 23 | 183/224 | 55.29% | 73 | 13/22 | 46.1 / 85.9 |
| `tuned-slow` | [dev12-tuned-slow](runs/dev12-tuned-slow/summary.json) | 184 (74.5%) | 148 | 34 | 184/213 | 60.53% | 50 | 13/22 | 158.0 / 195.8 |
| `select` | [dev13-select](runs/dev13-select/summary.json) | 187 (75.7%) | 166 | 28 | 187/219 | 59.18% | 61 | 13/22 | 56.3 / 94.2 |
| `select-fast` | [dev13-select-fast](runs/dev13-select-fast/summary.json) | 183 (74.1%) | 175 | 29 | 183/218 | 57.19% | 61 | 13/22 | 49.0 / 86.0 |
| `select-slow` | [dev13-select-slow](runs/dev13-select-slow/summary.json) | 181 (73.3%) | 137 | 38 | 181/209 | 61.05% | 45 | 12/22 | 159.0 / 197.3 |

The highest exact F1 in this development table is **select-slow (61.05%; 181/247, +137)**. That was not the sole selection objective: the frozen `select` had 187 joint-correct notes, +166 extras and a roughly 94 ms p95, versus 181, +137 and roughly 197 ms for `select-slow`. On this split fewer extras can mean rejecting the soloist as well as the accompaniment. [Original choice and rationale](research/PROTOCOL.md).

**Original 182-note screening set.** Before the 65-note Jordu extension, these ten profiles were scored on the smaller set (19 repeat targets). Do not compare a 182-note fraction to a 247-note count as if the material were identical. Source links distinguish the early `role` alias and the historical implementation.

| Profile | Archive | Joint / 182 | Extras | Misses | Exact F1 | Rest extras | Joint repeats / 19 | Replay p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| peak | [dev1-peak](runs/dev1-peak/summary.json) | 61/182 (33.5%) | 211 | 46 | 23.06% | 105 | 5 | 52.5 / 79.2 |
| comb | [dev1-comb](runs/dev1-comb/summary.json) | 118/182 (64.8%) | 238 | 18 | 40.41% | 146 | 7 | 46.7 / 78.8 |
| voice | [dev1-voice](runs/dev1-voice/summary.json) | 119/182 (65.4%) | 232 | 19 | 41.25% | 138 | 7 | 46.7 / 76.8 |
| slow | [dev1-slow](runs/dev1-slow/summary.json) | 125/182 (68.7%) | 204 | 20 | 45.62% | 131 | 8 | 138.3 / 166.3 |
| net | [dev1-net](runs/dev1-net/summary.json) | 110/182 (60.4%) | 316 | 20 | 33.33% | 152 | 8 | 68.6 / 106.5 |
| net-slow | [dev1-net-slow](runs/dev1-net-slow/summary.json) | 106/182 (58.2%) | 250 | 22 | 35.81% | 120 | 10 | 161.5 / 202.9 |
| gm | [dev2-gm](runs/dev2-gm/summary.json) | 111/182 (61.0%) | 208 | 26 | 40.66% | 95 | 8 | 53.5 / 87.5 |
| gm-slow | [dev2-gm-slow](runs/dev2-gm-slow/summary.json) | 119/182 (65.4%) | 146 | 26 | 49.17% | 64 | 9 | 168.8 / 207.3 |
| role | [dev3-real](runs/dev3-real/summary.json) | 121/182 (66.5%) | 296 | 14 | 37.46% | 149 | 11 | 52.7 / 85.0 |
| role-slow | [dev3-real-slow](runs/dev3-real-slow/summary.json) | 125/182 (68.7%) | 177 | 20 | 47.98% | 93 | 10 | 168.9 / 201.2 |

**Legacy non-horn development stress.** GuitarSet scores are 43 targets from the development guitar performance; IDMT bass scores are 104 targets in two development lines. Cells give **joint correct, +extras; p95 replay ms**. Guitar+comp and guitar+comp+kit are distinct; bass clean and bass+comp+kit reuse the same bass notes. Only profiles with a completed recorded test appear. A dash means no completed run for this condition, not silence. Each value links to its source.

| Profile | Guitar + comp (43) | Guitar + comp + kit (43) | Bass clean (104) | Bass + comp + kit (104) |
| --- | ---: | ---: | ---: | ---: |
| voice | — | [30, +47; 51 ms](runs/gtr2-voice/summary.json) | [79, +219; 85 ms](runs/bass5-clean-voice/summary.json) | [44, +215; 98 ms](runs/bass5-drums-voice/summary.json) |
| gm | — | [29, +64; 82 ms](runs/gtr2-gm/summary.json) | [64, +32; 103 ms](runs/bass5-clean-gm/summary.json) | [64, +139; 97 ms](runs/bass5-drums-gm/summary.json) |
| role | [39, +41; 78 ms](runs/gtr3-real/summary.json) | — | [2, +15; 59 ms](runs/bass5-clean-role/summary.json) | [19, +151; 102 ms](runs/bass5-drums-role/summary.json) |
| samba | [38, +42; 73 ms](runs/gtr4-samba/summary.json) | — | [34, +74; 106 ms](runs/bass5-clean-samba/summary.json) | [43, +170; 98 ms](runs/bass5-drums-samba/summary.json) |
| blend | [39, +27; 91 ms](runs/stress5-guitar-mix-blend/summary.json) | — | [14, +44; 119 ms](runs/stress5-bass-clean-blend/summary.json) | [41, +110; 111 ms](runs/stress5-bass-drums-blend/summary.json) |
| focus | [37, +16; 109 ms](runs/stress5-guitar-mix-focus/summary.json) | — | [0, +0; —](runs/stress5-bass-clean-focus/summary.json) | [7, +36; 114 ms](runs/stress5-bass-drums-focus/summary.json) |
| scene | [32, +23; 84 ms](runs/stress5-guitar-mix-scene/summary.json) | — | [14, +37; 106 ms](runs/stress5-bass-clean-scene/summary.json) | [0, +37; 100 ms](runs/stress5-bass-drums-scene/summary.json) |
| scene-hybrid | [34, +20; 89 ms](runs/stress5-guitar-mix-scene-hybrid/summary.json) | — | [14, +32; 106 ms](runs/stress5-bass-clean-scene-hybrid/summary.json) | [0, +31; 82 ms](runs/stress5-bass-drums-scene-hybrid/summary.json) |
| scene-edge | [34, +20; 89 ms](runs/stress5-guitar-mix-scene-edge/summary.json) | — | [14, +32; 106 ms](runs/stress5-bass-clean-scene-edge/summary.json) | [0, +33; 81 ms](runs/stress5-bass-drums-scene-edge/summary.json) |
| ridge | [38, +46; 92 ms](runs/stress6-guitar-mix-ridge/summary.json) | — | [89, +127; 118 ms](runs/stress6-bass-clean-ridge/summary.json) | [36, +165; 115 ms](runs/stress6-bass-drums-ridge/summary.json) |
| ridge-tight | [37, +42; 97 ms](runs/stress6-guitar-mix-ridge-tight/summary.json) | — | [83, +126; 117 ms](runs/stress6-bass-clean-ridge-tight/summary.json) | [24, +119; 114 ms](runs/stress6-bass-drums-ridge-tight/summary.json) |
| ridge-slow | [37, +37; 185 ms](runs/stress6-guitar-mix-ridge-slow/summary.json) | — | [88, +126; 209 ms](runs/stress6-bass-clean-ridge-slow/summary.json) | [37, +126; 207 ms](runs/stress6-bass-drums-ridge-slow/summary.json) |
| line | [37, +26; 97 ms](runs/stress7-guitar-mix-line/summary.json) | — | [95, +20; 122 ms](runs/stress7-bass-clean-line/summary.json) | [39, +49; 136 ms](runs/stress7-bass-drums-line/summary.json) |
| line-open | [38, +28; 105 ms](runs/stress7-guitar-mix-line-open/summary.json) | — | [96, +28; 114 ms](runs/stress7-bass-clean-line-open/summary.json) | [60, +71; 136 ms](runs/stress7-bass-drums-line-open/summary.json) |
| line-slow | [36, +22; 185 ms](runs/stress7-guitar-mix-line-slow/summary.json) | — | [93, +21; 226 ms](runs/stress7-bass-clean-line-slow/summary.json) | [37, +32; 247 ms](runs/stress7-bass-drums-line-slow/summary.json) |
| stem | [36, +30; 107 ms](runs/stress10-guitar-mix-stem/summary.json) | — | [95, +23; 118 ms](runs/stress10-bass-clean-stem/summary.json) | [45, +55; 139 ms](runs/stress10-bass-drums-stem/summary.json) |
| stem-open | [36, +34; 90 ms](runs/stress10-guitar-mix-stem-open/summary.json) | — | [96, +31; 113 ms](runs/stress10-bass-clean-stem-open/summary.json) | [62, +80; 126 ms](runs/stress10-bass-drums-stem-open/summary.json) |
| band | [37, +26; 97 ms](runs/stress8-guitar-mix-band/summary.json) | — | [71, +85; 85 ms](runs/stress8-bass-clean-band/summary.json) | [57, +152; 96 ms](runs/stress8-bass-drums-band/summary.json) |
| band-slow | [36, +22; 185 ms](runs/stress8-guitar-mix-band-slow/summary.json) | — | [89, +69; 197 ms](runs/stress8-bass-clean-band-slow/summary.json) | [73, +118; 207 ms](runs/stress8-bass-drums-band-slow/summary.json) |
| attack | [35, +34; 80 ms](runs/stress9b-guitar-mix-attack/summary.json) | — | [94, +28; 115 ms](runs/stress9b-bass-clean-attack/summary.json) | [63, +58; 132 ms](runs/stress9b-bass-drums-attack/summary.json) |
| attack-stem | [33, +38; 91 ms](runs/stress10-guitar-mix-attack-stem/summary.json) | — | [94, +30; 112 ms](runs/stress10-bass-clean-attack-stem/summary.json) | [66, +60; 127 ms](runs/stress10-bass-drums-attack-stem/summary.json) |
| attack-slow | [35, +29; 183 ms](runs/stress9b-guitar-mix-attack-slow/summary.json) | — | [94, +23; 218 ms](runs/stress9b-bass-clean-attack-slow/summary.json) | [57, +42; 246 ms](runs/stress9b-bass-drums-attack-slow/summary.json) |
| swift | [34, +32; 87 ms](runs/stress10-guitar-mix-swift/summary.json) | — | [95, +31; 112 ms](runs/stress10-bass-clean-swift/summary.json) | [55, +62; 120 ms](runs/stress10-bass-drums-swift/summary.json) |
| swift-stem | [32, +38; 89 ms](runs/stress10-guitar-mix-swift-stem/summary.json) | — | [95, +31; 109 ms](runs/stress10-bass-clean-swift-stem/summary.json) | [61, +62; 124 ms](runs/stress10-bass-drums-swift-stem/summary.json) |
| concert | [34, +31; 96 ms](runs/stress11-guitar-mix-concert/summary.json) | — | [93, +28; 114 ms](runs/stress11-bass-clean-concert/summary.json) | [67, +66; 127 ms](runs/stress11-bass-drums-concert/summary.json) |
| concert-fast | [34, +32; 96 ms](runs/stress11-guitar-mix-concert-fast/summary.json) | — | [95, +31; 107 ms](runs/stress11-bass-clean-concert-fast/summary.json) | [65, +73; 124 ms](runs/stress11-bass-drums-concert-fast/summary.json) |
| concert-slow | [33, +25; 185 ms](runs/stress11-guitar-mix-concert-slow/summary.json) | — | [93, +26; 218 ms](runs/stress11-bass-clean-concert-slow/summary.json) | [67, +49; 228 ms](runs/stress11-bass-drums-concert-slow/summary.json) |
| tuned | [34, +31; 96 ms](runs/stress12-guitar-mix-tuned/summary.json) | — | [95, +28; 113 ms](runs/stress12-bass-clean-tuned/summary.json) | [67, +66; 126 ms](runs/stress12-bass-drums-tuned/summary.json) |
| tuned-fast | [34, +32; 95 ms](runs/stress12-guitar-mix-tuned-fast/summary.json) | — | [96, +29; 107 ms](runs/stress12-bass-clean-tuned-fast/summary.json) | [65, +73; 123 ms](runs/stress12-bass-drums-tuned-fast/summary.json) |
| tuned-slow | [33, +25; 184 ms](runs/stress12-guitar-mix-tuned-slow/summary.json) | — | [95, +26; 218 ms](runs/stress12-bass-clean-tuned-slow/summary.json) | [66, +49; 227 ms](runs/stress12-bass-drums-tuned-slow/summary.json) |
| select | [35, +29; 95 ms](runs/stress13-guitar-mix-select/summary.json) | — | [95, +28; 116 ms](runs/stress13-bass-clean-select/summary.json) | [66, +59; 134 ms](runs/stress13-bass-drums-select/summary.json) |
| select-fast | [34, +31; 96 ms](runs/stress13-guitar-mix-select-fast/summary.json) | — | [96, +28; 110 ms](runs/stress13-bass-clean-select-fast/summary.json) | [61, +63; 125 ms](runs/stress13-bass-drums-select-fast/summary.json) |
| select-slow | [33, +23; 181 ms](runs/stress13-guitar-mix-select-slow/summary.json) | — | [95, +24; 218 ms](runs/stress13-bass-clean-select-slow/summary.json) | [65, +41; 238 ms](runs/stress13-bass-drums-select-slow/summary.json) |
| HS-TasNet + line | — | [29, +15; 147 ms](runs/guitar-hs2-line/summary.json) | — | [62, +58; 162 ms](runs/bass-hs2-line/summary.json) |

`focus` produced no events on clean bass (0/104, zero extras, **no** matched latency); `line` recovered 95/104 there but only 39/104 with kit. The causal HS-TasNet drum suppressor before that same `line` recovered 62/104 in the kit condition. On the separate 247-note horn development set, HS-TasNet + line got **171/247**, +180 extras, p95 180.9 ms, versus **173/247**, +145, p95 90.9 ms for raw line. Subtracting an estimated drummer is not the same as finding the new soloist. [HS-TasNet horn trial](runs/dev-hs2-line/summary.json) · [Raw line](runs/dev7-line/summary.json).

<a id="first-release"></a>

## 6. Legacy release on held passages and controls

Original `select` freeze: six held WJD passages from five original takes. The Dodds transfer had uncertain sounding pitch and contributes **111 onsets but no pitch denominator**. Its 13 extras are included in the overall 107; 94 extras were in pitch-verified passages. Therefore no all-passage exact precision/F1 is presented as pitch-verified. [Frozen results with per-passage scores](runs/frozen1-wjd/summary.json) · [Take audit](research/DATA.md).

| Passage | Joint / verified | Matched / all onsets | Misses | Extras | Joint / timed verified | Rest extras | Replay p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| John Coltrane — My Favorite Things | 17/30 (56.7%) | 19/30 | 11 | 15 | 17/19 | 7 | 50.0 / 84.0 |
| Lee Morgan — The Sidewinder | 34/47 (72.3%) | 36/47 | 11 | 10 | 34/36 | 4 | 51.6 / 98.9 |
| Johnny Dodds — My Heart | — | 48/111 | 63 | 13 | — | 2 | 71.8 / 115.0 |
| John Coltrane — Blue Train | 59/67 (88.1%) | 59/67 | 8 | 9 | 59/59 | 0 | 53.4 / 101.8 |
| Curtis Fuller — Blue Train | 38/49 (77.6%) | 44/49 | 5 | 8 | 38/44 | 1 | 55.2 / 89.7 |
| Sidney Bechet — Summertime | 6/27 (22.2%) | 11/27 | 16 | 52 | 6/11 | 7 | 51.8 / 96.4 |
| All eligible intervals | 154/220 (70.0%) | 217/331 | 114 | 107 | 154/169 | 21 | 57.5 / 104.5 |

On **only the five pitch-verified passages**, 220 references, 169 time matches and 94 extras yield 58.6% exact precision and 63.77% exact F1. The widely cited **70.0%** is 154/220 joint recall, not that precision or the new stage model’s score. One octave error and 9/18 repeats joint. Matched signed onset median −1.9 ms; absolute median/p95 11.1/41.3 ms. Legacy tolerance probe (joint / 220, extras): ±25: 133, +141; ±50: 154, +107; ±75: 165, +88. [Sensitivity](runs/frozen1-wjd/sensitivity.json).

| Held controlled recording / mix | Joint / reference | Matched | Misses | Extras | Exact F1 | Rest extras | Replay p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Guitar, microphone recording alone](runs/frozen1-guitar-clean/summary.json) | 101/108 (93.5%) | 105 | 3 | 38 | 80.48% | 22 | 48.8 / 82.9 |
| [Same guitar + separate comping](runs/frozen1-guitar-mix/summary.json) | 84/108 (77.8%) | 88 | 20 | 35 | 72.73% | 11 | 48.7 / 99.5 |
| [Same guitar + comping + kit](runs/frozen1-guitar-drums/summary.json) | 55/108 (50.9%) | 58 | 50 | 20 | 59.14% | 5 | 49.2 / 93.8 |
| [Bass line, clean](runs/frozen1-bass-clean/summary.json) | 178/188 (94.7%) | 181 | 7 | 42 | 86.62% | 7 | 96.3 / 127.5 |
| [Same bass + comping + kit](runs/frozen1-bass-drums/summary.json) | 113/188 (60.1%) | 122 | 66 | 112 | 53.55% | 6 | 90.7 / 130.5 |
| [Constructed guitar → bass switch](runs/frozen1-bass-handoff/summary.json) | 176/346 (50.9%) | 189 | 157 | 143 | 51.92% | 16 | 73.0 / 126.0 |

The guitar conditions reuse the same two player-05 solos; the three reserved bass lines share the dataset player with development. Guitar stress uses a separately recorded comping take (−4 dB RMS vs guitar), then acoustic kit (+3 dB RMS vs guitar), not that performance’s drummer. At the three artificial guitar→bass switches, **0/3 first bass notes correct; all three missed; no near-first extra**. No gap was inserted. These are not physical near-kit measurements. [Artificial entrances](runs/frozen1-bass-handoff/entrances.json).

**Simultaneous studio ensemble, weak labels only.** Two JazzSAMBA recorded tunes with marked roles; reference notes are machine-derived, not the verified WJD pitch labels. Players can recur from asynchronous training. Results below are agreement with AMT under its ambiguity mask, not accuracy on a musician’s adjudication.

| Studio tune / role | Joint / AMT onsets | Extras | Missed onsets | Timed onsets | Rest extras (AMT) |
| --- | ---: | ---: | ---: | ---: | ---: |
| 54-boplicity-trumpet | 92/144 (63.9%) | 95 | 35 | 109 | 18 |
| 54-boplicity-saxophone_alto | 93/161 (57.8%) | 125 | 53 | 108 | 14 |
| 54-boplicity-bass | 87/124 (70.2%) | 95 | 25 | 99 | 6 |
| 71-some_day_my_prince_will_come-trumpet | 30/67 (44.8%) | 69 | 27 | 40 | 2 |
| 71-some_day_my_prince_will_come-saxophone_alto | 27/64 (42.2%) | 76 | 32 | 32 | 7 |
| 71-some_day_my_prince_will_come-bass | 55/72 (76.4%) | 45 | 14 | 58 | 2 |

At the two trumpet→alto boundaries both first incoming AMT notes were matched in time but wrong in pitch. The first had zero earlier extras; the second had three. This is different from the 17 natural WJD handoffs. [Studio run](runs/frozen1-sync-weak/summary.json) · [Studio entrance log](runs/frozen1-sync-weak/entrances.json).

<a id="stress"></a>

## 7. Same-recording louder drums and source separation

Separate **generating a stress test** from **helping the detector**. The stress generator used the offline drum-fine-tuned HTDemucs-FT checkpoint in the sibling `drum2` project to estimate the drummer *already in each recording*. A +`g` dB mixture is original + `(10^(g/20) − 1) × estimated drums`, with a common headroom factor for original/+6/+12. No detector is handed that drum stem. Leakage and artificial gain are possible; this does not simulate microphone position, room reflections or the robot’s kit. [Panel membership](data/ready_v2/panel.json) · [Stress construction](scripts/ready/drum_stress.py).

Each panel input is 14 s with a 10 s scored interval. Validation has nine excerpts / 413 notes; held has 14 / 550. Each cell is **joint, +extras** on the notes listed. Held Quick/Confirm at +6 were not archived; do not interpolate them.

| Panel | Input | Notes | Legacy select | Balanced auto | Quick cued¹ | Balanced cued | Confirm cued¹ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Validation | Original | 413 | 294, +73 | 317, +46 | — | 321, +39 | — |
| Validation | +6 dB drums | 413 | 275, +62 | 313, +46 | — | 313, +40 | — |
| Validation | +12 dB drums | 413 | 245, +53 | 298, +42 | — | 297, +34 | — |
| Held | Original | 550 | 293, +200 | 344, +87 | 361, +96 | 359, +94 | 381, +106 |
| Held | +6 dB drums | 550 | 279, +194 | 343, +87 | — | 346, +94 | — |
| Held | +12 dB drums | 550 | 243, +185 | 329, +78 | 336, +89 | 336, +85 | 359, +93 |

¹ These columns use the separate 256-sample replay run on held. Raw cue/auto totals come from the [validation panel](runs/ready2-panel-val/summary.json) and [held panel](runs/ready2-panel-held/summary.json). On held, original → +12 dB cost legacy select 50/550 correct notes, Balanced auto 15/550 and Balanced cued 23/550. Falling extras under a louder kit do not alone indicate an improvement: a detector can simply emit fewer notes.

**Separators as front ends.** HTDemucs-6s estimates six stems in one process; remove estimated drums, bass and piano before transcription. FiloSax HDemucs estimates sax versus backing and is not a generic trumpet/trombone model. For each line below, raw baselines were **re-aggregated on exactly the clip keys with that separated render**; they are not the whole-panel baselines. Cells are joint-correct, +extras. The `comb` column is an unlearned pitch/attack tracker on the separated signal. The original panel summaries do not contain raw-comb rows. For validation only, a new replay filled them on the original raw clips (see audit); held raw comb is not reported here. Compare raw and separated with the *same* downstream detector.

**Held: final frozen stage and legacy controls.**

| Front end / input | Clips / notes | Raw · stage cued | Separated · stage cued | Raw · legacy select | Separated · legacy select | Raw · comb | Separated · comb |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HTDemucs-6s offline · original | 6 / 248 | 191, +31 | 187, +32 | 130, +95 | 160, +79 | — | 181, +132 |
| HTDemucs-6s offline · +12 | 6 / 248 | 179, +30 | 183, +33 | 111, +82 | 161, +67 | — | 194, +142 |
| FiloSax offline · original | 3 / 108 | 85, +14 | 85, +14 | 84, +41 | 91, +56 | — | 89, +22 |
| FiloSax offline · +12 | 3 / 108 | 90, +11 | 81, +11 | 76, +32 | 88, +49 | — | 87, +24 |
| HTDemucs-6s rolling · +12 | 3 / 79 | 58, +10 | 59, +16 | 42, +50 | 50, +45 | — | 63, +63 |
| FiloSax rolling medium · +12 | 2 / 77 | 69, +2 | 64, +7 | 59, +17 | 66, +35 | — | 67, +13 |

**Validation: same detectors; more experimental front ends but even smaller matched samples.**

| Front end / input | Clips / notes | Raw · stage cued | Separated · stage cued | Raw · legacy select | Separated · legacy select | Raw · comb | Separated · comb |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| HTDemucs-6s offline · original | 3 / 135 | 102, +6 | 99, +7 | 87, +18 | 97, +16 | 94, +60 | 95, +35 |
| HTDemucs-6s offline · +12 | 3 / 135 | 90, +6 | 102, +4 | 70, +12 | 94, +14 | 85, +113 | 96, +34 |
| FiloSax offline · original | 3 / 133 | 94, +12 | 93, +6 | 80, +29 | 99, +26 | 86, +75 | 85, +20 |
| FiloSax offline · +12 | 3 / 133 | 86, +11 | 86, +4 | 60, +22 | 96, +31 | 79, +113 | 88, +26 |
| HTDemucs-6s rolling · original | 2 / 101 | 73, +5 | 75, +4 | 60, +9 | 69, +7 | 68, +50 | 68, +38 |
| HTDemucs-6s rolling · +12 | 2 / 101 | 66, +3 | 72, +3 | 53, +7 | 62, +5 | 61, +84 | 61, +39 |
| FiloSax rolling short · original | 1 / 68 | 45, +2 | 43, +1 | 36, +6 | 40, +11 | 40, +23 | 37, +8 |
| FiloSax rolling medium · original | 1 / 68 | 45, +2 | 43, +1 | 36, +6 | 45, +9 | 40, +23 | 39, +9 |
| FiloSax rolling medium · +12 | 2 / 102 | 64, +4 | 65, +2 | 48, +10 | 69, +15 | 62, +62 | 66, +14 |

For reference, **raw comb on all nine validation passages** (413 targets) recorded original: 302, +236, F1 58.58%; +6 dB: 299, +267, F1 56.26%; +12 dB: 280, +325, F1 50.22%. On the matched +12 dB validation subsets, six-stem + comb improved 85→96/135 while reducing extras 113→34 (three clips); rolling sax + comb improved 62→66/102 and reduced extras 62→14 (two clips). These are within-detector comparisons on small validation samples, not whole-panel scores or results on a live microphone.

On the six boosted held excerpts, applying offline six-stem separation to the stage model gained **4/248** correct notes (179→183) and added **3 extras** (30→33). On three boosted sax excerpts, FiloSax before stage lost **9/108** (90→81), with 11 extras either way. The separate [development pilot](runs/ready2-panel-dev-pilot/summary.json) had shown a larger cued benefit, 78→99/135 on boosted six-stem validation clips; that was an earlier detector and does not establish generalization. Rolling delivery costs below also matter. The classifiers were not retrained for each residual. These are downstream **note** scores, not separator waveform quality (no reference-stem SDR reported).

**Which external weights were actually used?** Spotify Basic Pitch is a 230,444-byte ONNX past-window ablation (`net` rows). HTDemucs-6s (54,885,744 bytes) and FiloSax (74,553,707 bytes) are optional upstream weights, not embedded in ReadyLine. HS-TasNet used separately licensed sibling weights for the development-only causal comparison above. The drum-FT generator has **no standalone solo note score**. SCNet XL IHF and Banquet are mentioned in research but have **no BS2 note or delay trial** here; no ranking is inferred. [Weight provenance and usage conditions](models/README.md) · [Separator experiments and sources](research/ready2/REPRODUCE.md).

<a id="latency"></a>

## 8. Live-equivalent timing, receiver checks and hardware

**Stage replay, same held excerpts, named family.** 22.05 kHz, 256-frame blocks, simulated sample arrival with measured per-block compute and backlog on the host. These are delivery times from the *reference* onset, not merely lookahead. `Quick` gets 4 true future feature frames (and extrapolation); `Balanced` gets 8; `Confirm` waits roughly another 8 for pitch evidence. Confirmation does not rewrite a note already sent. [Held budget scores](runs/ready2-held-budgets/summary.json) · [Transport implementation](readyline/transport.py).

| Input / budget | Joint / 550 | Extras | Exact F1 | Placement abs p50 / p95 ms | Decision p50 / p95 ms | Replay p50 / p95 ms | Largest matched replay ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Original · quick | 361/550 (65.6%) | 96 | 68.76% | 12.6 / 38.2 | 128.5 / 163.6 | 135.0 / 171.2 | 197.1 |
| Original · balanced | 359/550 (65.3%) | 94 | 68.84% | 12.6 / 37.2 | 168.8 / 203.6 | 174.1 / 209.4 | 233.7 |
| Original · confirm | 381/550 (69.3%) | 106 | 71.08% | 12.6 / 37.4 | 248.1 / 283.6 | 253.7 / 290.7 | 313.1 |
| +12 dB · quick | 336/550 (61.1%) | 89 | 66.60% | 12.0 / 38.7 | 128.2 / 165.1 | 135.0 / 172.0 | 198.9 |
| +12 dB · balanced | 336/550 (61.1%) | 85 | 67.13% | 12.6 / 38.0 | 168.2 / 205.5 | 173.8 / 209.6 | 233.7 |
| +12 dB · confirm | 359/550 (65.3%) | 93 | 69.84% | 12.3 / 38.2 | 247.9 / 285.6 | 253.0 / 291.1 | 315.1 |

| Stage replay compute only | Passage replays | Audio seconds | Summed feed compute seconds | Compute / audio | Audio seconds per compute second |
| --- | ---: | ---: | ---: | ---: | ---: |
| quick | 28 | 392.0 | 9.96 | 0.025 | 39.4× |
| balanced | 28 | 392.0 | 9.96 | 0.025 | 39.4× |
| confirm | 28 | 392.0 | 10.40 | 0.027 | 37.7× |

Compute totals use the recorded per-block wall cost of the model feed, not time spent waiting for samples, physical I/O, startup or the duration of a live session. The 28 replays per budget are the **same 14 excerpts** twice (original and +12), not 28 independent performances. Spare throughput does not cancel the intentional lookahead.

On held +12 dB, Quick and Balanced get the same **aggregate** 336 notes correct; that need not be the same 336 events. Confirm gains 23 joint-correct notes at a cost of eight additional extras over Balanced. The added median replay delay is about 79 ms. In contrast, a ~10–12 ms median timestamp error describes where to place the emitted MIDI, not when a drummer hears it.

**Validation lookahead ablation, original mix, 9 passages / 413 notes, named family.** The zero-future extrapolation experiment is not the shipping Quick preset. Each cell gives joint correct, +extras; p50/p95 replay ms. An earlier pilot and the final weights are shown separately.

| Validation run | 0 future frames | 4 (Quick) | 8 (Balanced) | 8 + later confirmation |
| --- | ---: | ---: | ---: | ---: |
| [Development pilot](runs/ready2-dev-pilot-lookahead/summary.json) | 302, +61; 89.6 / 121.7 | 311, +47; 128.5 / 162.4 | 307, +42; 166.2 / 202.9 | 320, +45; 246.6 / 285.2 |
| [Released checkpoint](runs/ready2-latency-final/summary.json) | 323, +55; 92.9 / 127.7 | 321, +38; 135.4 / 165.8 | 321, +39; 174.8 / 207.6 | 331, +40; 255.0 / 287.2 |

**Actual software MIDI receiver, virtual source.** Private 48 kHz mono ALSA/PortAudio input, 256-frame callbacks (~5.33 ms), separate timestamped ALSA MIDI receiver; reported input buffering about 10.7 ms for the release setup. This adds real scheduling/dispatch. Each row is one replay; none measure a physical ADC, actuator or performer. File/live equality is within a run on the same input, not equality across detectors.

| Trial | Matched / reference | Joint / reference | Extras | Receiver p50 / p95 ms | File/live notes agree |
| --- | ---: | ---: | ---: | ---: | ---: |
| [blend · generated notes](runs/midi-v1/result.json) | 16/16 | 16/16 | 0 | 68.2 / 73.9 | Yes |
| [line · Pepper development excerpt](runs/midi-wjd-development/result.json) | 20/21 | 20/21 | 3 | 60.6 / 88.1 | Yes |
| [select · generated notes](runs/frozen1-midi-synth/result.json) | 16/16 | 16/16 | 0 | 46.7 / 61.5 | Yes |
| [select · Pepper development excerpt](runs/frozen1-midi-pepper/result.json) | 20/21 | 20/21 | 10 | 61.3 / 90.1 | Yes |
| [Balanced cued · Desmond original](runs/ready2-midi-sax/result.json) | 21/25 | 21/25 | 2 | 184.9 / 211.1 | Yes |
| [Balanced cued · Davis +12 dB](runs/ready2-midi-loud/result.json) | 23/29 | 21/29 | 3 | 174.7 / 210.0 | Yes |
| [Confirm cued · Davis +12 dB](runs/ready2-midi-confirm/result.json) | 25/29 | 23/29 | 5 | 254.6 / 289.6 | Yes |

**Rolling separator delivery, held +12 dB.** Accounting includes real right context, arrival quantized in 256-sample blocks, saved separation compute and a serial note worker. The six-stem finite-window test avoided stock full-window padding (~650 ms window, ~186 ms hop, ~93 ms real right context); the sax medium trial had the same hop/right context. One stock padded CPU probe took 4.71 s vs 0.20–0.23 s per short call. A 93 ms right context is *not* a 93 ms delivered note. [Rolling costs and results](runs/ready2-panel-held/delivery.json) · [Window probe](data/ready_v2/roll6-probe.json).

| Held clip | Separation mode | Downstream detector | Joint / notes, extras | Measured replay p50 / p95 ms |
| --- | ---: | ---: | ---: | ---: |
| m353 · Paul Desmond | roll6-p12 | stage | 22/25, +6 | 514.4 / 569.6 |
| m353 · Paul Desmond | roll6-p12 | comb | 22/25, +22 | 375.3 / 464.1 |
| m353 · Paul Desmond | sax-medium-p12 | stage | 18/25, +5 | 499.6 / 565.1 |
| m353 · Paul Desmond | sax-medium-p12 | comb | 20/25, +11 | 356.9 / 450.7 |
| m012 · Benny Carter | sax-medium-p12 | stage | 46/52, +2 | 471.5 / 576.7 |
| m012 · Benny Carter | sax-medium-p12 | comb | 47/52, +2 | 389.7 / 464.1 |
| m320 · Miles Davis | roll6-p12 | stage | 20/29, +4 | 1060.6 / 1440.9 |
| m320 · Miles Davis | roll6-p12 | comb | 23/29, +11 | 826.0 / 1445.7 |
| m196 · J.J. Johnson | roll6-p12 | stage | 17/25, +6 | 2315.1 / 2452.6 |
| m196 · J.J. Johnson | roll6-p12 | comb | 18/25, +30 | 2237.3 / 2421.3 |
| m196 · repeat, idle host | roll6-p12 | stage | 17/25, +6 | 496.3 / 593.5 |

Across the original three rolling six-stem + stage trials p95 ranged 570–2,453 ms; rolling sax + stage was 565–577 ms on two clips. The [idle repeat](runs/ready2-idle6.json) reproduced the same trombone waveform and 17/25, +6 extras, but p95 was 593 ms. Queue and CPU load matter; the 2.45 s tail is not a universal limit, and the idle number is not a guarantee.

**CPU vs GPU: measurement, not assumption.** Bosgame EffiZen / Ryzen 9 7940HS, Radeon 780M (RADV), 16 logical CPUs, about 12.4 GiB RAM. The stage ONNX release ran on one CPU inference thread. The matched GPU experiment below was **legacy**, not ReadyLine or Demucs. GPU times include synchronization/readback; no end-to-end GPU speedup is claimed for unmeasured models.

| Measured operation on this host | CPU | Radeon Vulkan | Parity / interpretation |
|---|---:|---:|---|
| One legacy candidate head, frame median / p95 | 22.7 / 31.3 µs | 88.0 / 137.5 µs | Fenced dispatch; complete 20 s `role` replay 0.748 vs 1.062 s compute, 127 equal events. |
| Fused three heads, frame median / p95 | 69.7 / 88.4 µs | 116.9 / 226.6 µs | Single dispatch, 160 KiB arena; peak synthetic logit difference 5.72×10⁻⁶. |
| Full `select` engine, 20 s at 44.1 kHz, blocks of 256 | 2.056, 2.147 s | 2.327, 2.433 s | CPU/GPU/GPU/CPU order; 79 identical pitches, performed times and commit times. Compute seconds are **not** onset latency. |

[One-head GPU log](runs/gpu-bench.jsonl) · [Three-head and full-engine log](runs/gpu-selected.jsonl).

**Known gesture fixtures.** A controlled signal can show whether a feature is possible; it does not estimate how often it works in a real ensemble. Cells are joint correct / fixture targets, +extras. `open`, `attack` and `concert` label archived development trial names; last column is the explicitly frozen legacy release.

| Generated fixture | [open development](runs/behaviors7-open/result.json) | [attack development](runs/behaviors9b-attack/result.json) | [concert development](runs/behaviors11-concert/result.json) | [select frozen](runs/frozen1-gestures/result.json) |
| --- | ---: | ---: | ---: | ---: |
| startup | 1/1, +0 | 1/1, +0 | 1/1, +0 | 1/1, +0 |
| reattack | 2/3, +0 | 3/3, +0 | 2/3, +0 | 2/3, +0 |
| slur | 2/2, +0 | 2/2, +0 | 2/2, +0 | 2/2, +0 |
| scoop | 1/1, +0 | 0/1, +1 | 1/1, +0 | 1/1, +0 |
| settled bend | 2/2, +0 | 2/2, +0 | 2/2, +0 | 2/2, +0 |
| same pitch under kit | 3/3, +4 | 3/3, +2 | 3/3, +3 | 3/3, +3 |
| solo rest with comp | 2/2, +0 | 2/2, +0 | 2/2, +0 | 2/2, +0 |

<a id="ledger"></a>

## 9. Ledger: all 97 held solos

Rows are sorted by the stable WJD/crop key. **Each cell is joint notes, +extras**; the pitch-verified denominator appears once in the Notes column. Titles and players come from the frozen [manifest](data/ready_v2/manifest.csv); multiple players can share an original recording. The downloadable machine summaries in section 2 also give misses, octaves, rest errors, repeats, entrances and timing for each of these solos. Expand to locate a failure rather than relying on an average.

Balanced auto’s range is illustrated by Johnny Dodds — *Muskrat Ramble* (21/93, +6) versus Benny Carter — *Long Ago and Far Away* (213/231, +18). These are the extremes after sorting all 97, not independent case studies.

<details>
<summary>Show the 97 per-solo comparisons</summary>

| Crop key | Player — title | Family | Notes | Legacy select | Balanced auto | Balanced cued | Confirm cued |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| m007 | Benny Carter — I Got It Bad | sax | 558 | 433, +287 | 461, +92 | 458, +75 | 468, +81 |
| m008 | Benny Carter — It's a Wonderful World | sax | 427 | 266, +198 | 354, +35 | 352, +35 | 361, +42 |
| m009 | Benny Carter — It's a Wonderful World | sax | 249 | 162, +101 | 206, +38 | 204, +42 | 208, +45 |
| m010 | Benny Carter — Just Friends | sax | 568 | 408, +137 | 465, +59 | 461, +61 | 470, +65 |
| m011 | Benny Carter — Long Ago and Far Away | sax | 231 | 192, +70 | 213, +18 | 209, +17 | 210, +17 |
| m012 | Benny Carter — Long Ago and Far Away | sax | 254 | 204, +68 | 224, +18 | 221, +13 | 225, +15 |
| m013 | Benny Carter — Sweet Lorraine | sax | 363 | 274, +179 | 309, +43 | 309, +31 | 318, +35 |
| m058 | Charlie Parker — K.C. Blues | sax | 196 | 133, +54 | 156, +31 | 155, +27 | 155, +30 |
| m078 | Chris Potter — Anthropology | sax | 687 | 511, +88 | 603, +25 | 603, +22 | 608, +26 |
| m081 | Chris Potter — Item 1, D.I.T. | sax | 1,631 | 834, +278 | 1,172, +56 | 1,156, +48 | 1,192, +54 |
| m103 | Curtis Fuller — Down Under | trombone | 119 | 95, +23 | 91, +6 | 92, +7 | 97, +9 |
| m104 | David Liebman — Begin the Beguine | sax | 319 | 192, +113 | 218, +26 | 211, +25 | 218, +35 |
| m106 | David Liebman — I've Got You Under My Skin | sax | 914 | 636, +175 | 718, +59 | 698, +47 | 711, +60 |
| m107 | David Liebman — Milestones | sax | 502 | 357, +129 | 365, +38 | 342, +28 | 354, +31 |
| m108 | David Liebman — Nica's Dream | sax | 656 | 364, +121 | 401, +58 | 368, +53 | 390, +60 |
| m134 | Dizzy Gillespie — Be-Bop | trumpet | 536 | 364, +97 | 377, +46 | 391, +45 | 398, +49 |
| m135 | Dizzy Gillespie — Blue 'n Boogie | trumpet | 305 | 169, +60 | 133, +33 | 141, +38 | 150, +38 |
| m136 | Dizzy Gillespie — Cognac Blues | trumpet | 150 | 37, +42 | 48, +44 | 54, +34 | 60, +37 |
| m139 | Don Byas — Be-Bop | sax | 336 | 256, +89 | 269, +81 | 272, +72 | 270, +80 |
| m140 | Don Byas — Body and Soul | sax | 723 | 150, +433 | 466, +130 | 438, +99 | 476, +116 |
| m142 | Don Byas — Harvard Blues | sax | 72 | 45, +108 | 46, +28 | 48, +26 | 52, +29 |
| m143 | Don Byas — Harvard Blues | sax | 122 | 90, +69 | 96, +28 | 92, +27 | 97, +29 |
| m148 | Don Ellis — Johnny Come Lately | trumpet | 298 | 239, +67 | 237, +59 | 246, +47 | 253, +48 |
| m154 | Eric Dolphy — Aisha | sax | 379 | 210, +112 | 247, +45 | 249, +39 | 256, +38 |
| m155 | Eric Dolphy — Dahomey Dance | sax | 552 | 241, +238 | 294, +90 | 285, +78 | 299, +86 |
| m157 | Eric Dolphy — On Green Dolphin Street | clarinet | 567 | 230, +159 | 205, +84 | 164, +82 | 161, +87 |
| m166 | Freddie Hubbard — Dolphin Dance | trumpet | 421 | 338, +125 | 325, +47 | 336, +47 | 341, +54 |
| m167 | Freddie Hubbard — Down Under | trumpet | 110 | 81, +22 | 84, +17 | 88, +16 | 89, +18 |
| m168 | Freddie Hubbard — Maiden Voyage | trumpet | 552 | 326, +84 | 375, +35 | 373, +39 | 380, +43 |
| m171 | George Coleman — Maiden Voyage | sax | 224 | 145, +42 | 177, +15 | 181, +11 | 183, +14 |
| m172 | Gerry Mulligan — Bunny | sax | 231 | 176, +95 | 167, +14 | 167, +14 | 185, +16 |
| m191 | J.J. Johnson — Blues in the Closet | trombone | 812 | 567, +171 | 585, +149 | 601, +162 | 622, +174 |
| m192 | J.J. Johnson — Crazy Rhythm | trombone | 611 | 461, +52 | 482, +90 | 490, +89 | 503, +96 |
| m194 | J.J. Johnson — My Funny Valentine | trombone | 365 | 326, +81 | 311, +37 | 313, +43 | 325, +50 |
| m196 | J.J. Johnson — Walkin' | trombone | 434 | 317, +149 | 302, +92 | 309, +89 | 321, +95 |
| m217 | John Coltrane — Blues by Five | sax | 449 | 335, +114 | 364, +43 | 356, +47 | 363, +49 |
| m231 | John Coltrane — Oleo | sax | 656 | 522, +82 | 581, +39 | 581, +33 | 581, +38 |
| m234 | John Coltrane — Trane's Blues | sax | 412 | 298, +114 | 336, +46 | 327, +45 | 338, +49 |
| m235 | Johnny Dodds — Got No Blues | clarinet | 100 | 78, +62 | 66, +21 | 77, +33 | 79, +36 |
| m238 | Johnny Dodds — Muskrat Ramble | clarinet | 93 | 33, +28 | 21, +6 | 50, +14 | 57, +13 |
| m241 | Johnny Hodges — Bunny | sax | 203 | 159, +118 | 170, +50 | 166, +50 | 175, +55 |
| m243 | Joshua Redman — Blues on Sunday | sax | 619 | 408, +184 | 470, +72 | 463, +67 | 482, +76 |
| m244 | Joshua Redman — Home Fries | sax | 590 | 434, +193 | 470, +57 | 467, +48 | 479, +61 |
| m245 | Joshua Redman — I Got You | sax | 306 | 206, +64 | 252, +26 | 256, +20 | 262, +25 |
| m246 | Joshua Redman — Sweet Sorrow | sax | 502 | 354, +326 | 385, +78 | 387, +63 | 397, +70 |
| m256 | Kenny Garrett — Brother Hubbard | sax | 312 | 219, +82 | 223, +56 | 213, +47 | 219, +50 |
| m257 | Kenny Garrett — Brother Hubbard | sax | 452 | 217, +68 | 254, +61 | 248, +52 | 252, +53 |
| m261 | Kid Ory — Got No Blues | trombone | 80 | 48, +37 | 46, +29 | 42, +39 | 50, +42 |
| m263 | Kid Ory — Muskrat Ramble | trombone | 52 | 29, +43 | 34, +16 | 37, +21 | 38, +24 |
| m265 | Kid Ory — Who's it | trombone | 85 | 40, +62 | 49, +33 | 51, +53 | 55, +57 |
| m294 | Louis Armstrong — Got No Blues | trumpet | 192 | 141, +113 | 157, +54 | 156, +52 | 164, +54 |
| m296 | Louis Armstrong — Muskrat Ramble | trumpet | 81 | 61, +63 | 62, +26 | 62, +27 | 67, +29 |
| m310 | Miles Davis — Airegin | trumpet | 431 | 346, +65 | 350, +61 | 353, +55 | 367, +67 |
| m311 | Miles Davis — Bitches Brew | trumpet | 261 | 196, +174 | 191, +82 | 191, +78 | 198, +84 |
| m313 | Miles Davis — Blues by Five | trumpet | 371 | 280, +131 | 269, +63 | 270, +54 | 273, +59 |
| m314 | Miles Davis — Dolores | trumpet | 464 | 352, +36 | 400, +25 | 393, +17 | 400, +17 |
| m315 | Miles Davis — E.S.P. | trumpet | 865 | 645, +101 | 719, +68 | 719, +60 | 728, +63 |
| m316 | Miles Davis — Eighty-One | trumpet | 373 | 282, +170 | 272, +47 | 274, +33 | 284, +38 |
| m317 | Miles Davis — K.C. Blues | trumpet | 116 | 110, +41 | 105, +23 | 108, +18 | 109, +18 |
| m318 | Miles Davis — Miles Runs the Voodoo Down | trumpet | 525 | 268, +419 | 293, +146 | 302, +127 | 311, +144 |
| m319 | Miles Davis — Miles Runs the Voodoo Down | trumpet | 297 | 188, +457 | 204, +168 | 203, +151 | 207, +155 |
| m320 | Miles Davis — Oleo | trumpet | 224 | 160, +136 | 192, +24 | 194, +16 | 197, +18 |
| m321 | Miles Davis — Oleo | trumpet | 223 | 121, +133 | 177, +32 | 176, +18 | 179, +19 |
| m324 | Miles Davis — Trane's Blues | trumpet | 262 | 219, +52 | 200, +18 | 195, +13 | 208, +16 |
| m326 | Miles Davis — Vierd Blues | trumpet | 157 | 119, +108 | 105, +20 | 97, +17 | 109, +15 |
| m327 | Miles Davis — Walkin' | trumpet | 458 | 357, +108 | 370, +76 | 364, +78 | 374, +80 |
| m341 | Pat Martino — Along Came Betty | guitar | 851 | 350, +122 | 670, +35 | 723, +70 | 726, +71 |
| m346 | Paul Desmond — Alianca | sax | 203 | 141, +31 | 135, +19 | 116, +18 | 133, +21 |
| m347 | Paul Desmond — Alianca | sax | 102 | 78, +39 | 78, +16 | 73, +15 | 78, +15 |
| m348 | Paul Desmond — Alone Together | sax | 577 | 381, +169 | 448, +67 | 419, +45 | 442, +52 |
| m349 | Paul Desmond — Blue Rondo a la Turk | sax | 343 | 274, +192 | 294, +34 | 291, +27 | 303, +32 |
| m350 | Paul Desmond — Bossa Antigua | sax | 253 | 175, +147 | 196, +37 | 186, +31 | 191, +34 |
| m353 | Paul Desmond — The Girl from East 9th Street | sax | 272 | 214, +142 | 211, +82 | 193, +70 | 206, +77 |
| m368 | Roy Eldridge — King David | trumpet | 115 | 69, +78 | 79, +26 | 77, +26 | 85, +27 |
| m378 | Sonny Rollins — Airegin | sax | 552 | 369, +47 | 465, +36 | 454, +34 | 466, +39 |
| m379 | Sonny Rollins — Blue Seven | sax | 353 | 244, +114 | 276, +44 | 273, +37 | 279, +42 |
| m380 | Sonny Rollins — Blue Seven | sax | 135 | 97, +29 | 111, +24 | 112, +22 | 112, +22 |
| m381 | Sonny Rollins — Blue Seven | sax | 178 | 114, +54 | 141, +30 | 141, +23 | 148, +24 |
| m387 | Sonny Rollins — Tenor Madness | sax | 507 | 356, +132 | 378, +92 | 375, +83 | 384, +87 |
| m388 | Sonny Rollins — The Everywhere Calypso | sax | 601 | 447, +115 | 473, +87 | 486, +82 | 508, +84 |
| m389 | Sonny Rollins — The Everywhere Calypso | sax | 949 | 687, +241 | 755, +149 | 756, +134 | 786, +135 |
| m390 | Sonny Rollins — Vierd Blues | sax | 432 | 273, +179 | 328, +35 | 326, +29 | 344, +33 |
| m397 | Stan Getz — Blues in the Closet | sax | 905 | 492, +246 | 628, +210 | 622, +193 | 639, +199 |
| m398 | Stan Getz — Body and Soul | sax | 571 | 418, +404 | 459, +138 | 449, +112 | 455, +118 |
| m399 | Stan Getz — Crazy Rhythm | sax | 1,233 | 629, +133 | 976, +131 | 971, +115 | 991, +116 |
| m400 | Stan Getz — I'm Glad There Is You | sax | 187 | 139, +147 | 154, +30 | 154, +28 | 160, +28 |
| m402 | Stan Getz — My Funny Valentine | sax | 654 | 467, +143 | 525, +101 | 524, +86 | 548, +88 |
| m427 | Wayne Shorter — Dolores | sax | 418 | 273, +28 | 351, +14 | 341, +13 | 344, +13 |
| m428 | Wayne Shorter — Down Under | sax | 273 | 168, +36 | 203, +18 | 207, +11 | 204, +12 |
| m429 | Wayne Shorter — E.S.P. | sax | 360 | 272, +34 | 322, +12 | 325, +13 | 327, +16 |
| m430 | Wayne Shorter — Eighty-One | sax | 375 | 266, +151 | 307, +60 | 301, +50 | 310, +48 |
| m451 | Zoot Sims — All the Things You Are | sax | 176 | 75, +142 | 104, +45 | 94, +30 | 102, +37 |
| m452 | Zoot Sims — Dancing in the Dark | sax | 110 | 85, +132 | 79, +64 | 77, +56 | 85, +63 |
| m453 | Zoot Sims — Dancing in the Dark | sax | 169 | 135, +99 | 122, +75 | 122, +65 | 127, +70 |
| m454 | Zoot Sims — King David | sax | 103 | 49, +77 | 61, +15 | 59, +9 | 66, +9 |
| m455 | Zoot Sims — Night and Day | sax | 359 | 258, +148 | 274, +106 | 270, +91 | 278, +103 |
| m456 | Zoot Sims — Night and Day | sax | 219 | 157, +79 | 173, +68 | 176, +58 | 178, +61 |

</details>

<a id="audit"></a>

## 10. Audit, reproduction and missing evidence

**What was new for this report.** No model was trained, changed, or re-selected. No new audio was fetched, no physical devices were used, and no model was run again on held audio. The new forward passes were CPU-only on development or validation. Historical tables link to the saved run; the new values are recorded in this file. In particular:

1. **Nine legacy rows.** `peak, comb, net, net-slow, gm, gm-slow, role, role-slow, band-stem`. Use [the frozen legacy evaluator](scripts/evaluate.py) with `data/wjd/manifest.csv`, split `dev`, block size 256, original source rate, unpaced. For each profile call `bs2.io.process_file(audio, profile, 256)` once per distinct audio path; score each reference interval with `approved_readings` then `bs2.score.score`; pool with `scripts/evaluate.py:summary`. All nine had 247 verified targets. Low-priority CPU; BLAS/OMP single-threaded, Basic Pitch retains its own two-thread ONNX setting. Wall-time latency may differ on another host. The five unique WAVs and six reference JSONs match the SHA-256s of [the frozen development rerun](runs/frozen1-dev/summary.json).
2. **Three additional checkpoints at a common cutoff.** Evaluate plain `400` from its saved ONNX, and `k400`/`k1600` from the saved Torch state dict exported **in memory** as ONNX using the [original exporter](scripts/ready/export.py) (opset 17, dynamic frame axis, evaluation mode). Existing single-thread ONNX Runtime CPU; features shared per audio input, but logits and decoding independent per checkpoint and cue. For each accepted validation WAV and for each validation panel `p12.wav`, load its own note JSON, call `file_features → batched(runner, features, family_index) → decode_fast(logits, 0.73, False) → score`. Repeat with auto and the annotated family. Sum J, N, extras and M+extras, then compute F1. **Positive control:** ran the released ONNX in the same loop; all four archived cells (clean/loud × auto/cued) reproduced **joint, reference, extras, emitted, and rounded F1 exactly**. [Validation procedure](scripts/ready/validate.py) · [Panel procedure](scripts/ready/panel_eval.py).
3. **Secondary analysis of frozen events, not fresh held inference.** Read each of the 97 [stage event files](runs/ready2-held-stage) and [legacy event files](runs/ready2-frozen-select). Inside each original interval `[start,end)`, sort the saved emissions and references by performed time, rerun the original ordered `match` at 25, 50 and 75 ms, then inspect pitch. At 50 ms all four configurations reproduce the official J, N, extras, emissions and matched totals. Bootstrap and win/tie/loss use the frozen recording ID as the sampling unit; solo macro percentiles use the 97 individual crops, unweighted.

4. **Raw comb separation control (validation only).** Ran `process_file(path, 'comb', 256)` and the original `score` for the nine validation panel clips at original, +6 and +12 dB (27 raw renders, no held inference). The individual raw rows were matched by crop key and dose to the archived separated outputs. A second positive control reran `m357:six-p12` from its separated WAV: **38/68 joint, 62 matched, 18 extras**, exactly the archived comb result. This adds no new separator estimate or model tuning.

**Fingerprints.** Legacy split manifest SHA-256: `2605ae9c028c507c801ab4c5f146d69da96de10b98ff897fe3ae125ff0dc2c21`. Stage split manifest: `0be98626c5c02a655a567f6879e45c84fe1bf9baeff4b29bb51221252515a9c4`. Released 37,713-byte ONNX (identical to the kit step-2100 export): `1e408ffa420b9a01f99853fddd0d1cc6179117539a05d9c46ce5967de9c026dc`. Both the [legacy release manifest](release.sha256) and [ReadyLine release manifest](ready2-release.sha256) were checked against this checkout.

Example commands for an independent check from the BS2 root. The hash checks are read-only. The two evaluation examples below create new run directories, so use unused names or a separate research checkout.

```bash
sha256sum --quiet -c release.sha256 && sha256sum --quiet -c ready2-release.sha256
# Reproduce one of the nine new development rows:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B scripts/evaluate.py comb --split dev --name stats-check-comb
# Audit an archived validation checkpoint’s clean threshold grid; inspect auto:0.73:False and cue:0.73:False:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -B scripts/ready/validate.py runs/ready2-fit/model-400.onnx --name stats-check-val400
```

**What the report does not establish.** There is no physical near-kit capture with note truth, end-to-end acoustic/robot reaction time, joint downstream quantizer result, verified bass score for the new network, piano-solo benchmark, systematic note-off/duration score, or confidence interval for the user’s room. Secondary controls with weak AMT or synthetic labels are labeled as such; alignment and human ornament ambiguities remain. Only the frozen baseline and selected stage detector have full large-held comparisons. Scoring all discarded profiles on the held set and choosing a new winner from them would spend the test set. A subsequent model tuned to any of these held observations needs new independent recordings. [Original results](RESULTS.md) · [Stage release report](READY_RESULTS.md) · [Full reproduction notes](research/ready2/REPRODUCE.md).
