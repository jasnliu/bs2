# Ready recordings: stage-model evaluation · December 7

**On 62 held recordings, no-cue joint accuracy rose from 25,206/38,220 (65.9%) to 28,745/38,220 (75.2%). Extra events fell from 12,030 to 5,232.** Same recordings, same onset rule. Letting a known-instrument detector wait another ~80 ms recovered more real notes but also emitted more extras. Still a prototype, not a stage certification.

[Run it](README.md#new-stage-model) · [Take/crop manifest](data/ready_v2/manifest.csv) · [Reproduction, model sources and scope](research/ready2/REPRODUCE.md) · [Preregistered protocol](research/ready2/PROTOCOL.md) · [Local audition sheet](runs/ready2-review/index.html)

## 1. Generalization on complete annotated solos

97 solos, 28 foreground players and 38,220 pitch-labeled notes on the 62 held recordings (2.67 hours of cropped audio). WJD provides the human transcription, **not the original sound**. We matched the supplied recordings and cut with actual source-frame coordinates. One-to-one matching is by onset alone within ±50 ms; joint credit requires the exact sounding MIDI number including octave. This is a proxy, **not** verified downstream quantizer agreement. Missed verified pitches stay in the denominator. Extras count only inside eligible intervals including rests.

| Model / available cue | Joint / all verified | Extras | Onsets matched | Misses | Exact pitch among matched | Octave errors | Rest extras¹ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Previous frozen select; no cue | 25,206/38,220 (65.9%) | 12,030 | 28,268 | 9,952 | 25,206/28,268 | 306 | 3,772 |
| New; no cue | 28,745/38,220 (75.2%) | 5,232 | 31,003 | 7,217 | 28,745/31,003 | 174 | 1,482 |
| New; true family supplied | 28,548/38,220 (74.7%) | 4,750 | 30,826 | 7,394 | 28,548/30,826 | 186 | 1,291 |
| New; family + 80 ms confirmation | 29,413/38,220 (77.0%) | 5,152 | 31,755 | 6,465 | 29,413/31,755 | 186 | 1,424 |

No cue: **3,539 more correct notes and 6,798 fewer extras**. Paired whole-recording bootstrap, 5,000 resamples, 95% interval for the joint gain: **6.8 to 11.8 percentage points** (descriptive; musicians/sessions may recur). Supplying the family traded 197 correct notes for 482 fewer extras at the balanced setting. More context with the family recovered 865 additional correct notes at the cost of 402 extras. Do not compare the earlier 154/220 to these as if they were matched experiments.

¹ Rest extra = outside all annotated sounding spans by >50 ms; it is not proof of which accompanist caused the event. No automatic edits or forgiveness based on listening to held predictions. No human-adjudicated alternative bend labels for these new recordings.

| Subset | Previous select | New auto | New cued | New cued + confirm |
|---|---:|---:|---:|---:|
| Sax | 17164/26264, +8159 | 20159/26264, +3394 | 19836/26264, +2942 | 20448/26264, +3208 |
| Trumpet | 5468/7787, +2882 | 5724/7787, +1240 | 5763/7787, +1106 | 5931/7787, +1190 |
| Trombone | 1883/2558, +618 | 1900/2558, +452 | 1935/2558, +503 | 2011/2558, +547 |
| Clarinet | 341/760, +249 | 292/760, +111 | 291/760, +129 | 297/760, +136 |
| Guitar | 350/851, +122 | 670/851, +35 | 723/851, +70 | 726/851, +71 |
| Players in neither new training nor validation | 20710/32047, +10525 | 23893/32047, +4454 | 23653/32047, +3962 | 24383/32047, +4307 |

Each cell is joint/verified, +extras. The single held guitar performance is a diagnostic: WJD gives a monophonic transcription but its labels alone cannot rule out every unnotated double-stop. The other 96 solos are horns (baritone sax is **not** bass). No verified bass solo in this WJD test; the explicit bass cue preserves the previous bass-capable path, not an untested upgrade. Piano solos were excluded. The historical/new training data and role split are different: “unseen” here means absent from this network’s training and validation, not a guarantee of global novelty for every third-party model.

Balanced cued: signed onset error median **+3.0 ms**; absolute median/p95 **10.9/34.3 ms** on matches. Consecutive same-pitch targets: 1,086/2,304 joint. Without any cue the first note in 70/97 separately cropped solos was jointly correct. [Per-solo new scores](runs/ready2-held-stage/summary.json) and [matched baseline](runs/ready2-held-select/summary.json).

**Real handoffs, not splices.** In 17 non-overlapping transitions between different WJD soloists on the same recording with ≤4 s between the annotated notes, feed a continuous 16 s original-audio passage with no cue, no reset and no boundary indication. New: 13/17 first notes correct, 3 missed, 1 on time with wrong pitch; 0 extra events within ±50 ms of first notes. Previous: 13/17 correct, 2 missed, 2 wrong pitch. Later first-five-second joint totals are in the [transition log](runs/ready2-handoffs/summary.json). The unannotated inter-solo gap is not asserted to be silence. The family-assisted full-solo experiment is not automatic handoff detection.

## 2. Making the drummer on the same recording louder

Fourteen held 10-second scored passages (14-second inputs) from the preselected panel; the **same 550 notes** in every row. Mixture + (10^(gain/20) − 1) × its own estimated drums, in waveform amplitude; one common headroom factor for each three-way comparison. The offline stress generator used the local **fine-tuned Demucs drum checkpoint** in drum2. Front ends heard only the resulting mono signal. Drum microphone bleed, extra room reflections and robot dynamics are not simulated.

| Same-recording drum level | Previous select | New auto | New cued | New cued + confirm |
|---|---:|---:|---:|---:|
| Original | 293/550, +200 | 344/550, +87 | 359/550, +94 | 381/550, +106 |
| +6 dB | 279/550, +194 | 343/550, +87 | 346/550, +94 | not measured |
| +12 dB | 243/550, +185 | 329/550, +78 | 336/550, +85 | 359/550, +93 |

Each cell: joint/verified, +extras. These short passages are *not* an extra 550 independent untouched notes on top of the 38,220. [Paired results](runs/ready2-panel-held/summary.json).

## 3. How much delay buys accuracy?

Actual mini PC: Bosgame EffiZen, Ryzen 9 7940HS, Radeon 780M, 16 logical CPUs, ~12.4 GiB RAM. This 37 KiB ONNX detector ran on **one CPU inference thread**. Demucs experiments used CPU PyTorch; GPU was not assumed faster or required. The [older matched Vulkan test](RESULTS.md#why-this-candidate-why-not-require-a-gpu) concerned the previous model, not this one.

| Held +12 dB panel, named family | Joint / verified | Extras | Replay delivery p50 / p95 |
|---|---:|---:|---:|
| quick | 336/550 (61.1%) | 89 | 135 / 172 ms |
| balanced | 336/550 (61.1%) | 85 | 174 / 210 ms |
| confirm | 359/550 (65.3%) | 93 | 253 / 291 ms |

22.05 kHz mono file, 256-sample blocks; actual per-call compute and queue on a simulated arrival clock; delivery measured from the **reference** performed onset. [All paired budgets](runs/ready2-held-budgets/summary.json). Quick extrapolates missing future feature frames; balanced observes the full ~80 ms neural lookahead; confirm waits ~80 ms *more* for pitch evidence instead of changing timestamps after sending. Raw MIDI placement remains unquantized.

| Independent actual MIDI receiver, virtual acoustic input | Matched / reference | Joint | Extras | Receiver median / p95 |
|---|---:|---:|---:|---:|
| [Paul Desmond, clean, balanced](runs/ready2-midi-sax/result.json) | 21/25 | 21 | 2 | 185 / 211 ms |
| [Miles Davis, p12, balanced](runs/ready2-midi-loud/result.json) | 23/29 | 21 | 3 | 175 / 210 ms |
| [Miles Davis, p12, confirm](runs/ready2-midi-confirm/result.json) | 25/29 | 23 | 5 | 255 / 290 ms |

These are **real-clock** 48 kHz, mono, 256-frame PortAudio callbacks (~5.33 ms per block, reported input buffering 10.7 ms) using a private capture-only ALSA PCM and an independent ALSA MIDI receiver. Input WAV/capture were bit-identical; file and live emitted identical note numbers, onset times and commit times. Neither set of timings includes a physical microphone/interface ADC, an acoustic kit, downstream generation, actuation, or a musician’s reaction.

## 4. Does taking out piano, bass and drums help?

For each row compare **only the same recordings**, with exactly the same pitches/times as targets. The offline six-stem model estimates the three rhythm instruments in **one** process. Direct extraction uses the separate FiloSax pretrained model. Neither consumes the stem used to create the louder source. The comb is the simple harmonic pitch estimator/attack detector; the stage detector is the frozen note model.

| Held mode and source | Clips | Unseparated, stage | Separated, stage | Separated, simple comb |
|---|---:|---:|---:|---:|
| Six-stem offline, original | 6 | 191/248, +31 | 187/248, +32 | 181/248, +132 |
| Six-stem offline, +12 dB | 6 | 179/248, +30 | 183/248, +33 | 194/248, +142 |
| Sax offline, original | 3 | 85/108, +14 | 85/108, +14 | 89/108, +22 |
| Sax offline, +12 dB | 3 | 90/108, +11 | 81/108, +11 | 87/108, +24 |
| Six-stem rolling, +12 dB | 3 | 58/79, +10 | 59/79, +16 | 63/79, +63 |
| Sax rolling, +12 dB | 2 | 69/77, +2 | 64/77, +7 | 67/77, +13 |

Joint/verified, +extras. The promising earlier validation example (+12 dB, 78→99/135 with the earlier detector) did **not** translate into a comparable held benefit over the drum-augmented stage model. Subtraction sometimes helps individual clips, but the residual can contain comping or lose the foreground. The stock six-stem checkpoint pads to its training window; the full-context result is unsuitable as a live claim. The finite-window six-stem trial explicitly disabled that padding, using ~650 ms of context, ~186 ms hop, ~93 ms real right context. Direct rolling sax used the same 186 ms hop and 93 ms right context. These numbers alone understate latency.

* Actual saved block compute, 256-sample arrival and a serial pitch worker: **six-stem p95 570–2453 ms** across the held boosted trials. Queueing and other research CPU load varied by run; this is not a universal hardware limit.
* Actual saved block compute, 256-sample arrival and a serial pitch worker: **sax-specific p95 565–577 ms** across the held boosted trials. Queueing and other research CPU load varied by run; this is not a universal hardware limit.
* Repeated on the same trombone audio after the other experiments stopped: **496/593 ms median/p95** for six-stem + stage (same 17/25 joint, +6 extras). No device/clock changes.

[Measured rolling pipelines](runs/ready2-panel-held/delivery.json); [stock-versus-short computation](data/ready_v2/roll6-probe.json). Keep these as optional research methods, not the on-stage default.

## What was held back, and what is still missing

The ready-file snapshot contained 236 unique videos (23.72 h of full music); three duplicate names were skipped. Of 298 eligible candidate solo/file pairs audited, 267 passed timing and pitch checks, 1 was retained for onset only, 30 did not pass timing. Prior-exposed recordings and excluded instruments were kept out before this audit. 268 prepared crops cover 206 distinct recordings, 67 players and 126,280 reference onsets. Only 150 pitch-accepted training solos were fitted; 20 validation solos for model selection and 97 held for the final scoring. **No byte-identical recordings cross splits.** 0/18 deliberately wrong-performance controls passed the clock check. [Split and clock protocol](research/ready2/PROTOCOL.md).

No input is guaranteed to be the right take by title alone. Landmark screening can favor easier-to-hear solos; human judgments about gestures, cuts, or unnotated doubles are still missing. New direct transcriber and pretrained separators were not tuned on this final set. **Further changes prompted by these numbers require a new independent test**. No physical mic was requested or activated. Remaining stage risks include quiet solo lines, missed entrances, swing/ornament grouping, bass solos, and whether the complete drum system reacts musically. A generated boost is useful evidence, not a substitute for the eventual rehearsal.
