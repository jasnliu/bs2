# bs2 — frozen research candidate

**Held-out Weimar: 154/220 (70.0%) had both a matched onset and the exact sounding MIDI note. 107 extra events** across all eligible passages. This is **not** practically 100%. The result supports a local prototype and a controlled rehearsal, not unattended annotation or autonomous use on a physical kit. These were recording replays and controlled tests. We did not record a live musician or activate a physical microphone, loudspeaker, or robot.

## What was frozen

Default `select`, CPU, selected **before** held inference. Whole takes stayed together. Engine/scorer/weights/manifests: [release hashes](release.sha256); [selection record](research/PROTOCOL.md), [development comparisons](research/DEVELOPMENT.md), [exact take and clock audit](research/DATA.md). All empirical rows below are from this host, not published benchmarks. Scoring proxy: ordered one-to-one onset match within ±50 ms independently of pitch, minimize timing error among maximum-cardinality matchings. No downstream quantizer was supplied. Notes remain unquantized.

## Primary results: original recordings and Weimar note annotations

| Held passage | Joint / verified | Extras | Matched onsets / all | Misses | Exact / time-matched verified | Conservative rest extras | Delivery p50/p95 ms¹ |
|---|---:|---:|---:|---:|---:|---:|---:|
| Coltrane — My Favorite Things | 17/30 (56.7%) | 15 | 19/30 | 11 | 17/19 | 7 | 50.0/84.0 |
| Morgan — The Sidewinder | 34/47 (72.3%) | 10 | 36/47 | 11 | 34/36 | 4 | 51.6/98.9 |
| Dodds — My Heart (onset only) | — | 13 | 48/111 | 63 | — | 2 | 71.8/115.0 |
| Coltrane — Blue Train | 59/67 (88.1%) | 9 | 59/67 | 8 | 59/59 | 0 | 53.4/101.8 |
| Fuller — Blue Train | 38/49 (77.6%) | 8 | 44/49 | 5 | 38/44 | 1 | 55.2/89.7 |
| Bechet — Summertime | 6/27 (22.2%) | 52 | 11/27 | 16 | 6/11 | 7 | 51.8/96.4 |
| ALL | 154/220 (70.0%) | 107 | 217/331 | 114 | 154/169 | 21 | 57.5/104.5 |

Of 169 verified time matches, 154 had the exact pitch (91.1%); 1 octave error. The other 51 verified notes were missed, **not** removed from the headline. Dodds contributed 111 time targets but no pitch targets. Of the 107 extras, 94 were in the pitch-verified passages. 9/18 consecutively repeated-pitch reference targets were jointly correct. Here “rest extra” is an unmatched onset farther than 50 ms from all annotated sounding spans; it is a conservative diagnostic, not a human source attribution. The two Blue Train passages share a take.

¹ **Different clocks:** matched notes have signed onset error median -1.9 ms; absolute median/p95 11.1/41.3 ms. File replay input-to-emission median/p95/max 57.5/104.5/121.7 ms. These use each reference's actual onset, audio buffer arrival (256 frames), measured per-call software compute and accumulated backlog. Native source rates 22.05/44.1/48 kHz; no ADC or physical MIDI in this measurement. Reporting only the timestamp or time since the model frame would understate latency.

Timing sensitivity, not a change of scoring rule: ±25 ms: 133/220 joint, 141 extras, ±50 ms: 154/220 joint, 107 extras, ±75 ms: 165/220 joint, 88 extras. Poor results are not explained by a single tolerance setting. [Machine scores](runs/frozen1-wjd/summary.json) · [listen to flagged errors locally](runs/frozen1-wjd/review.html).

## Held non-horn recordings and loud-drum stress

| Condition (not independent replications) | Joint / targets | Extras | Misses | Exact among matches | Delivery p50/p95 ms¹ |
|---|---:|---:|---:|---:|---:|
| [Acoustic guitar, mic alone](runs/frozen1-guitar-clean/summary.json) | 101/108 (93.5%) | 38 | 3 | 101/105 | 48.8/82.9 |
| [Guitar + separate comping take](runs/frozen1-guitar-mix/summary.json) | 84/108 (77.8%) | 35 | 20 | 84/88 | 48.7/99.5 |
| [Guitar + comp + recorded kit](runs/frozen1-guitar-drums/summary.json) | 55/108 (50.9%) | 20 | 50 | 55/58 | 49.2/93.8 |
| [Electric bass line, clean](runs/frozen1-bass-clean/summary.json) | 178/188 (94.7%) | 42 | 7 | 178/181 | 96.3/127.5 |
| [Bass + comp + recorded kit](runs/frozen1-bass-drums/summary.json) | 113/188 (60.1%) | 112 | 66 | 113/122 | 90.7/130.5 |
| [Artificial guitar-to-bass handoff, continuous comp/kit](runs/frozen1-bass-handoff/summary.json) | 176/346 (50.9%) | 143 | 157 | 176/189 | 73.0/126.0 |

Across 3 constructed changes, 0 first bass notes were jointly correct, 3 missed and 0 right-time/wrong-pitch; 0 extras within the first-note window. The bass lines start immediately after guitar; this fixture cannot reveal premature events in a nonexistent gap. These are controlled private mixtures, **not** a near-kit microphone or independent live performances. Loud drums lower recall even though true bass/guitar still play. Bass score-like onset uncertainty is described in DATA.md.

## Simultaneous studio ensemble replay — weak labels, not the headline

These are recordings of a combo actually playing together, replayed from sample zero, not real-time capture of the user’s band. Human-marked solo sections, but **machine-derived** wind/bass notes. Same session players as some asynchronous training; different tunes, performances and recording protocol. Mask only ambiguous simultaneous AMT spans, not rests. Numbers are agreement with AMT, **not verified note accuracy**.

| Preferred mix / role | Joint agreement / labels | Extras | Missed AMT onsets |
|---|---:|---:|---:|
| 54-boplicity-trumpet | 92/144 | 95 | 35 |
| 54-boplicity-saxophone alto | 93/161 | 125 | 53 |
| 54-boplicity-bass | 87/124 | 95 | 25 |
| 71-some day my prince will come-trumpet | 30/67 | 69 | 27 |
| 71-some day my prince will come-saxophone alto | 27/64 | 76 | 32 |
| 71-some day my prince will come-bass | 55/72 | 45 | 14 |

At the two annotated trumpet-to-alto boundaries, the first eligible AMT note outcome was 54: pitch (0 earlier extras, 1 near first), 71: pitch (3 earlier extras, 1 near first). Here `ok` = both right; `pitch` = time only; `miss` = no time match. A metadata bar boundary may not be an acoustic entrance. [Detailed entrances](runs/frozen1-sync-weak/entrances.json).

## Real-time software transport and musical edge cases

* **16 known generated notes**: 16/16 joint, 0 extras; actual receiver latency median/p95 **46.7/61.5 ms**. File and live adapter emitted identical pitch, performed time and decision time through the end of input. Captured source samples were bit-identical; independent MIDI receiver saw 16 ons and 16 offs. [Measurement](runs/frozen1-midi-synth/result.json).
* **Pepper excerpt resampled to 48 kHz as a known input**: 20/21 joint, 10 extras; actual receiver latency median/p95 **61.3/90.1 ms**. File and live adapter emitted identical pitch, performed time and decision time through the end of input. Captured source samples were bit-identical; independent MIDI receiver saw 30 ons and 30 offs. [Measurement](runs/frozen1-midi-pepper/result.json).

Host: Bosgame EffiZen Series, Ryzen 9 7940HS (16 logical CPUs), Radeon 780M/RADV, ~12.4 GiB RAM, Linux. Interface for these transport trials: **private capture-only virtual ALSA PCM**, monotonic 48 kHz clock, float mono, 256-frame PortAudio callbacks (5.33 ms; stream reports 10.67 ms input latency), actual ALSA sequencer virtual source and a timestamped receiving client. Timer at the input supplies independent sample-zero truth; receiver includes driver/user-space dispatch. Starts from zero with no listening period; each trial constructs a fresh engine. No speakers, physical mic, acoustic propagation, robot, or physical MIDI interface. A TONOR TD510 USB input is enumerated separately; its real capture latency is **not measured** here.

Known generated gestures, not an estimate of ensemble accuracy:
* startup: 1/1 joint, 0 extras.
* reattack: 2/3 joint, 0 extras.
* slur: 2/2 joint, 0 extras.
* scoop: 1/1 joint, 0 extras.
* settled bend: 2/2 joint, 0 extras.
* same pitch under kit: 3/3 joint, 3 extras.
* solo rest with comp: 2/2 joint, 0 extras.

The startup check includes the first note at sample zero. No grace period in natural scores. Bends are not continuous MIDI events: a short scoop is one attack, a new established/slurred pitch can start another. The scorer supports documented human-approved alternative groupings; none has been independently approved for these recordings. Current WJD figures use the published readings; genuinely disputed gestures await listening. The review HTML plays original context on demand and never changes labels.

## Why this candidate; why not require a GPU?

* On 247 expanded development notes the default got 187 joint with 166 extras. `select-fast` got 183 and 175 extras, ~86 ms p95; `select-slow` got 181 and 137 extras, ~197 ms p95. Saving 29 extras at the cost of 6 more jointly incorrect notes and roughly another 100 ms does not justify the slower universal mode. No configuration met 100 ms on every source/event.
* Raw peak tracking got 61/182 on the original development split. Harmonic tracking got 119/182 but 232 extras. Basic Pitch past-only, learned timbre, scene competition, partial consensus, separate onset evidence, fractional ensemble tuning, and register-aware role memory were compared, including regressions. E.g. acoustic pitch refinement raised same-lag 168→185/247 but added 9 extras; the final stricter selector retained 187 with 166 extras. A bass-biased mask improved louder-bass recall at the expense of false bass during ensemble playing. [Full tables with denominators](research/DEVELOPMENT.md).
* Research-only actual causal HS-TasNet drum suppression: 171/247 with 180 extras on development at 180.9 ms p95 versus raw `line` 173/247 and 145 extras at 91 ms. Bass/kit improved from 39→62/104 but at 161.9 ms p95, not the faster profile's latency. Music demixing does not by itself identify the new soloist; those model weights also prohibit production use.
* Actual AMD **compute-only** Vulkan queue (not software emulation); fused all three candidate networks into a single dispatch with a 160 KiB arena. Maximum synthetic logit difference 5.7e-06; all 79 MIDI events matched exactly on the same 20 s recording. Three heads, including readback: CPU 69.7 µs vs GPU 116.9 µs median. Full-engine compute, balanced CPU/GPU/GPU/CPU order: CPU 2.06, 2.15 s vs GPU 2.33, 2.43 s. **CPU is the default for this model, not a claim about larger networks.** [Raw GPU measurement](runs/gpu-selected.jsonl).

## Reproduce and next decision

From the project root, after the optional dataset preparation in [README](README.md):

```bash
.venv/bin/python scripts/verify_release.py
scripts/final_eval.sh my-new-prefix
OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/virtual_midi_test.py --profile select --example synthetic --name my-midi-test
scripts/build_gpu.sh
VK_DRIVER_FILES=/usr/share/vulkan/icd.d/radeon_icd.json OPENBLAS_NUM_THREADS=1 .venv/bin/python scripts/bench_triple.py --profile select
```

**Next necessary test:** independent capture in the target room, microphone near a genuinely playing acoustic kit, with permission from the musicians. Use the unconnected MIDI source plus the optional synchronized WAV/JSONL capture in README. A near-kit mono WAV supplied instead would permit realistic acoustic replay but would not verify actual live device latency. A known reference/loopback is needed to verify physical input-to-MIDI timing; a timestamp since our own estimated onset is not ground truth. The automatic targets, especially on historical bends and the studio bass handoffs, are not a substitute for a musician checking some mistakes. Further tuning against these held predictions would retire them from final-test use. No claim of perfection or completed rehearsal validation.
