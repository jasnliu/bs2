# Foreground v1: can the line go quiet without losing the soloist?

[Use the model](../../FOREGROUND.md) · [Scoring plan](PROTOCOL.md) · [Counts by solo](paired.csv) · [Run it again](REPRODUCE.md)

**Yes, substantially more often, but not perfectly.** The two reserved wind panels agree: 953 → 343 and 470 → 125 attacks inside pause cores. In the combined test, 2,961 of 3,675 pause cores were entirely silent (2,270 before). The new model did not get that result just by emitting fewer notes: it found **637 more** correctly timed and pitched notes. It did lose some initial pickups. Prefer Open if recovering those outweighs the extra leakage.

## Model and experiment

The immutable comparison is BS2 Note Lengths v1, default `both` attacks + `selected` (ownership) releases, no cue. Its local acoustic model proposes both onset peaks and pitch transitions. It has some timbre memory already. Neither that memory nor monitoring the length of a note decides whether the **next** candidate is actually another player.

- [Goto's PreFEst](https://staff.aist.go.jp/m.goto/PAPER/SPECOM2004goto.pdf) tracks competing harmonic explanations of mixture audio. Predominant frequency when a line exists is different from deciding there is no foreground attack. [Salamon & Gómez](https://mtg.upf.edu/system/files/publications/SalamonGomezMelodyTASLP2012.pdf) and [the MELODIA implementation](https://essentia.upf.edu/reference/std_PredominantPitchMelodia.html) motivate melodic vs nonmelodic trajectory evidence. We cannot wait for complete contours. [Li & Zhu](https://arxiv.org/abs/2509.12712) separate a note reader and timbre representation; here there is no input source count, track clustering, isolated instrument or future pass. These are design leads, not evaluations of BS2.
- Use the existing ReadyLine-v2 ONNX **once**, then look at each candidate's harmonic build-up, relative upper partials, local contrasts, decay, simultaneous competing attacks and continuous similarity to the old piano templates. Candidate frame *i* sees parent logits through *i+3* and harmonic inputs through *i+11* (eight-frame convolution radius), already present at the original decision. No extra audio frames, wait for the next note, or revision of a sent attack. The same 4-hop group and 5-hop post-attack exclusion apply. The last incomplete buffer is handled as in v1.
- Fast and slow likely-lead profiles plus a weaker-peak backing profile update from **observations**, not just notes the model accepts. This avoids permanently locking a new player out. Two independent 32-state causal GRUs and a nonrecurrent profile head judge attack, rest, and auxiliary pitch support. Average their logits. The independent rest estimate subtracts from the attack score; no silent timeout is imposed. Before two confident anchors or when the slow profile goes stale (about 4 s without an anchor), use the original attack rule, still listening. This is evidence for musical continuity, not verified instrument identification.
- Train on 199,613 clean and 209,476 augmented candidate observations. Each training crop also has a paired version with a separate recorded piano from the **training** JazzSAMBA performances, at 0.23–0.77 of ensemble RMS. Use true WJD onset times and durations to create event, rest and pitch-support targets, not to drive the reader. No blanket rule rejects piano or a pitch range.
- Train a separate small release head on 1,530,463 WJD training frame examples, including added piano and perturbed start estimates. Keep 75% v1 ownership and 25% new support. Confirm two low frames, threshold .32, earliest test age 35 ms, estimate 10 ms before the first confirmed low frame. A new accepted attack can close the previous note earlier. Release state never changes an attack already sent.

### Development, not test evidence

15 full recordings / 18 solos, 7,836 targets, 461 pauses. Approximate attack sweeps use bounded cached proposals; full renders use the input sample rate. All learned rows below prior to the final row are diagnostic, before the cold-start fallback. They compare operating points, not isolated causal effects with identical recall.

| Candidate | Exact notes | Extras | Pause attacks | Correct returns |
|---|---:|---:|---:|---:|
| v1 (.48) | 6,243 | 1,149 | 208 | 323 |
| v1 tighter (.58) | 5,938 | 684 | 122 | 285 |
| Retrain on parent features only (.45) | 6,243 | 987 | 195 | 322 |
| Add harmonic/chord evidence (.55) | 6,216 | 654 | 118 | 330 |
| Add foreground/backing memory (.55) | 6,229 | 628 | 95 | 332 |
| Memory + piano augmentation (.50) | 6,293 | 658 | 86 | 335 |
| One event GRU (915, epoch 10, .40, rest cost 3) | 6,271 | 630 | 45 | 324 |
| Three heads (.40, rest cost 3) | 6,344 | 712 | 47 | 327 |
| **Frozen Balanced incl. cold-start rule** | **6,341** | **713** | **47** | **326** |

The unguarded ensemble sometimes promoted a weak piano onset on the same key as a horn, especially with no established profile. With the old release, only 13/41 picked-up short horns correctly stopped at the sampled-key takeover in 56 development scenes. The cold-start fallback recovered 46/49, with no startup mute. Training releases on WJD alone improved length agreement but on early piano overlap retained too much of the piano. The .25 blend at .32 preserved 47/48 early-overlap stops and retained 34/49 continuing horns under the same key on development; harder release thresholds shortened continuing horns. On the full development panel 5,854 exact attacks also met the length tolerance, compared with 5,633 for v1. This motivated the fixed compromise; it does **not** mean every source-change control improved.

## What was held back?

WJazzD 2.1 [database](https://jazzomat.hfm-weimar.de/download/download.html), recorded-time [schema](https://jazzomat.hfm-weimar.de/dbformat/dbformat.html), full local original ensemble WAVs. The old download directory is no longer the source location. 280 unique completed source IDs under `../bs3/eval_data` passed the link-list/file snapshot; all 236 original snapshot hashes matched. No downloads or changes to the audio collection. We reapplied the [Ready2 protocol](../ready2/PROTOCOL.md) to 356 candidate solo/take pairs. 322 passed clock and pitch, 33 failed timing evidence, one failed pitch transfer. Four of six spaced landmarks fit each affine reference clock; two separate verification landmarks, endpoints and ≥5 consistent anchors were required. No model output helped time alignment. Eight additional bpm2 pulse checks on later audio had median nearest-beat errors of 9–28 ms, with one half-period reading; they are sanity checks only. No beat correction, quantization, clicks or WJD features entered inference.

Keep Ready2 recording groups. Exclude six otherwise eligible solos on takes used to fit/select the inherited add-ons from validation/test. **Fit:** 150 solos / 126 takes, 79,497 notes from historical training crops. **Choose settings:** only the validation panel and separate development controls. **Compare:** process each full reserved recording continuously, without supplying family, player, score, tempo, source stems, change points or solo bounds. WJD intervals are applied **afterward**. No tuning after either reserved comparison. Aliases grouped by prior recording, track and exact file checks; later takes also screened against earlier credits. The old held recordings have published historical results. Later recordings were absent from the Ready2 snapshot; not a claim that nobody has studied them in another experiment. Not a blind player split for every prior component. The alignment filter can favor clear performances.

| Reserved wind panel | Songs / solos | WJD notes | Joint v1 → Balanced | Extras | Misses | ≥300 ms pauses | Contaminated by new attacks | Occupied seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Earlier held | 58 / 92 | 35,281 | 27,095 → 27,544 | 4,874 → 3,150 | 5,594 → 5,386 | 2,260 | 630 → 230 | 180.01 → 64.03 |
| Later, outside original snapshot | 41 / 55 | 23,354 | 18,712 → 18,900 | 2,995 → 1,790 | 2,984 → 2,915 | 1,415 | 347 → 95 | 102.84 → 29.76 |

One guitar solo is reported separately below. Seven outgoing targets (4 earlier, 3 later) were excluded at overlapping handoff boundaries per protocol. Only the annotated foreground interval, with ±50 ms edge allowance, is scored; **not** the full 10.54 hours that went into the reader. No whole-song silence expectation outside those intervals. Match ordered onsets one-to-one by time (±50 ms proxy), maximizing count then minimizing total time error; check exact concert MIDI including octave only after matching. Wrong pitch on time counts as a substitution, not an insertion. Reference groupings unchanged, including possible ambiguous ornaments. No hand corrections.

### Pooled automatic results and error checks

- v1 → Balanced: 50,057 → 50,334 time matches, 4,250 → 3,890 substitutions. Pitch precision among matches 91.51% → 92.27%; joint per emitted note 79.08% → 84.03%. Median / p95 absolute placement error 10.2 / 33.6 → 11.1 / 34.1 ms. Correct repeated-pitch targets 1,382 → 1,535 / 3,301 (second attack correct, not necessarily both). Exact notes plus duration within 60 ms **or** factor 1.5 rose 41,394 → 42,806 / 58,635; conditional length agreement 90.37% → 92.17%. Median / p95 absolute length error on measured correct notes 21.8 / 133.4 → 19.6 / 119.7 ms.
- Pauses start at the latest reference release so far, not at note-on. Inset 60 ms each side. 1,423 → 468 new attacks, 977 → 325 pauses with new attacks, **1,405 → 714 with any MIDI sound**, 282.86 → 93.79 seconds occupied out of 2,831.51. Thus 389 Balanced cores were still touched without a new attack inside. 2,076 shorter gaps (150–300 ms): 156 → 99 false attacks. For 1,096 long pauses (≥1 s): 432 → 120 with new attacks, 142.31 → 37.28 s occupied. No claimed phrase-boundary labels or downstream drum-generation result.
- Across 99 songs, pause attacks fell on 87, tied on 7 and rose on 5. Total extras fell on 94 and rose on 5. Paired song-cluster bootstrap (5,000 resamples, percentile 95%): joint change +1.09 points [+0.63,+1.57], fraction of gaps with new attacks −17.74 points [−19.80,−15.52], occupied fraction −6.68 points [−7.54,−5.78], exact returns −0.35 points [−1.59,+0.90]. Dependence between songs by the same player is not modeled.
- Last notes before pauses: 2,867 → 2,915 / 3,675 exact. First notes back: 2,707 → 2,694. First notes of all scored solos: 101 → 97 / 147. For 23 non-overlapping musician changes ≤4 s apart, first note correct / wrong pitch / missed went **17/1/5 → 15/1/7**. Neither produced a second extra within ±50 ms of the entrance. First 5 s: 290 → 285 correct / 395; 65 → 38 extras. Open recovered 292 with 44 extras. *My Funny Valentine* (176) at 196.339 s: Balanced missed the quiet sax pickup; Open kept it. *Walkin’* (271) at 218.735 s: both missed the trombone pickup. No promise of tracking two similar musicians reliably.
- Listening flags: *Bye Bye Blackbird* (056) around 284.5–286.9 s, six attacks removed. *Doodlin’* (089) at 231.1–232.4 s still had three. *Crazy Rhythm* (072) around 256.24–258.21 s worsened from seven to ten; an audible answering line competes with the annotated player. Check by ear before using those examples. Retain all as scored. A WJD discrepancy is not by itself proof of piano leakage.

| Family | Notes | Joint v1 → Balanced | Extras | Pause attacks |
|---|---:|---:|---:|---:|
| Sax incl. baritone | 41,255 | 32,734 → 33,327 | 5,186 → 3,409 | 881 → 301 |
| Trumpet/cornet | 13,158 | 10,212 → 10,164 | 1,984 → 1,023 | 406 → 97 |
| Trombone | 2,558 | 1,866 → 1,938 | 405 → 307 | 119 → 69 |
| Clarinet incl. bass clarinet | 1,664 | 995 → 1,015 | 294 → 201 | 17 → 1 |

Open kept 10,286 trumpet/cornet notes with 125 pause attacks, a useful alternative when quiet trumpet is being lost. Separate WJD guitar (one solo, double-stop eligibility uncertain): 709 → 761 / 851 correct, but extras **32 → 61**, pause attacks 11 → 16. Additional existing [non-horn controls](../DATA.md): held GuitarSet clean 94 → 95 / 108 joint (10 extras each); added comp and drums 88 → 85 (24 → 15 extras). IDMT bass diagnostics 0 / 188 joint for both, clean and stressed. Do not use this as a general bass reader.

### Is it piano?

On 133 scored solos with piano explicitly credited in the WJD lineup, 1,351 → 444 pause attacks; on the other 14 solos, 72 → 24. Credits establish neither the source of each attack nor whether piano was sounding at that instant.

**Intervention:** use a 14 s cut around the middle eligible pause with adequate context from each of the 55 later solos. Grade the central 12 s, both original and with independent recorded jazz comping added at half the ensemble RMS, common gain. Donor: [JazzSAMBA](https://zenodo.org/records/24626406) Ornithology source-validation piano, not in the seven donor performances used for fitting. Neither donor nor player ID goes to the reader. Same 2,992 WJD notes and 170 pauses, separate from the main score. These are constructed perturbations with a single donor performance, not naturally occurring new recordings.

| Condition | Exact notes | All extras | Attacks in pauses | Pauses with new attacks | Core occupied / 109.29 s |
|---|---:|---:|---:|---:|---:|
| Original v1 | 2,345 | 396 | 42 | 34 | 7.94 s |
| Original Balanced | 2,351 | 238 | 12 | 12 | 4.43 s |
| Added piano v1 | 2,189 | 483 | 90 | 63 | 13.08 s |
| Added piano Balanced | 2,244 | 276 | 21 | 17 | 3.24 s |

Thus the added piano increased pause attacks by **48 vs 9**. This does not guarantee every individual difference came from that keyboard. Changing mixture level can mask another source too.

**Same pitch, deliberately hard:** replayed the existing short, cold-start horn/piano interventions, 109 per treatment. Success 115 ms after the change requires initial correct horn pickup and the *entire* MIDI line silent after a stop, or the *original ID* still sounding for a hold. Recorded [MAESTRO](https://magenta.tensorflow.org/datasets/maestro) key at horn cutoff: 69/81 established stops for both; piano enters 95 ms before cutoff: **61 → 56 / 79**; concurrent real horn and piano: **35 → 37 / 81** holds. Sampled piano: 56 → 51 / 81 stops, 55 → 46 / 80 early-overlap stops, 53 → 54 / 81 holds. These focus mostly on release behavior before much player history exists. The model does not reliably separate unison sources.

**Piano is not disabled.** Unscored check, *Agitation* (004) after the independently checked piano entrance: the automatic reader still emitted a line (e.g. MIDI 67 at 354.025 s); the explicit piano fallback reproduced every v1 packet on a separate ten-second input. No piano accuracy score, no claim of preserving chords or all piano notes.

**Drums and cue:** 12 previously made, matched drum2 stress cuts from held wind solos, 453 notes / 25 pauses, reusing the existing original stereo drum estimate. Original, +6 dB, +12 dB: v1 joint 282/279/268, extras 85/81/78, pause attacks 11/10/8; Balanced joint 273/271/261, extras 42/39/40, pause attacks 2/2/2. Fewer extras here cost notes. Supplying only the correct family throughout the original cut: joint 281 → 283, extras 87 → 38, pause attacks 12 → 1. Not an automatic full-song cue test. The original mixtures and shared stress gain were fixed; no separator runs live.

## Timing and verification

AMD Ryzen 9 7940HS, mono CPU ONNX Runtime, 48 kHz, 480 samples per block, Unix sequenced-packet receiver in a second process. File path uses 1,777-sample outer blocks for comparison; both internally advance in 10 ms chunks. Five 14 s paced source cuts from songs 005, 195, 089, 056, 042 (including two real changes). Includes computation, input buffering, real-time pacing and local receiver; some concurrent CPU work. This is **not** hardware microphone latency.

| Delivery vs WJD source clock, median / p95 ms | Note Lengths v1 | Balanced |
|---|---:|---:|
| Any time-matched onset | 172.9 / 203.0 (178) | 181.3 / 213.5 (172) |
| Correct pitch and onset | 172.8 / 202.8 (163) | 181.3 / 213.4 (158) |
| Release of correct uncensored note | 183.1 / 249.4 (162) | 190.0 / 253.8 (157) |

209 annotated attacks in these cuts. On **156 common correct events** the median paired difference was +1.87 ms; p95 +43.05 ms. 134 had identical commitment samples. The other candidates can land in different four-frame groups despite unchanged lookahead. The median of differences need not equal the difference of two medians. No <100 ms claim. A separate byte-verified, capture-only software ALSA/PortAudio input through `live` (10 s of 005, same block/rate, independent simulated ADC epoch) produced 27 correct attacks / 35 for each: 171.9/201.4 vs 188.5/214.9 ms. No device, player or robot on stage was tested.

All 253 v1 and 208 Balanced replayed pairs and 32/31 virtual-capture pairs matched their file output in pitch, samples, IDs, durations and commits. Censored capture shutdown is named differently from file shutdown. File SMF is independently decoded. An entire stereo take (195) through both installed file commands, 1,185/1,086 pairs including unscored material, agreed exactly with the batched study for pitch, start, end and censorship. The batched renderer shares acoustic computation, not decisions; no offline speed figure is substituted for latency.

**Stopping point:** stricter suppression removes more real returns; WJD-only release fitting fails same-pitch interventions; profile tracking and two recurrent heads already substantially outperform threshold-only selection without waiting for future notes. The next useful evidence is independent handoff and real unison material, particularly soft brass entrances, not more tuning on these same two panels. No model here predicts the drums, proves physical-stage performance, or guarantees the identity of every player.
