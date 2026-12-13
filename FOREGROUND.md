# BS2 Foreground v1 — automatic, with performed note lengths

For a whole jazz recording, start with **Balanced**. It reduced unwanted attacks inside WJD pauses by **67.1%** versus Note Lengths v1. The model keeps listening during a pause. It can reject a piano chord without muting the piano permanently or requiring the operator to tell it when to switch players.

## Use it

From the BS2 directory (existing installation; for a new checkout use `./setup.sh` first):

```bash
./foreground.sh file "/path/to/song.wav" -o data/out/solo.mid --notes data/out/solo.json
```

The default is `--policy balanced --role auto`. Input may be stereo; it is downmixed to mono. Use new output names inside this project. Optional `--events data/out/events.jsonl` saves both event and commitment times. All three policies use the same trained weights, audio window and live algorithm:

- **Balanced** is the recommended compromise for drum-model training.
- **`--policy open`** if picking up the first note back matters more. It recovered the most correct notes and the most correct returns, with somewhat more accompaniment.
- **`--policy clean`** if unwanted notes are especially costly. The cleanest pauses came at a real cost in missed entrances.

Leave the role automatic for changing soloists. `--role sax|trumpet|trombone|clarinet|guitar` supplies one family to the parent reader throughout the input, not change times. No cue is needed or inferred from the filename. There is no piano veto. For a known **piano** excerpt, `--role piano` deliberately preserves the entire old auto Note Lengths v1 path. It is not a new piano transcriber or polyphonic output. For the old release on any input, keep using `./length.sh`. No prior model or command was replaced.

### Software receiver, paced file or live input

```bash
# First terminal. Start a fresh receiver for each session.
./foreground.sh receive --socket data/out/fg.sock --log data/out/received.jsonl
# Second terminal. Choose one:
./foreground.sh replay "/path/to/song.wav" --socket data/out/fg.sock
./foreground.sh live --device YOUR_INPUT --rate 48000 --block 480 --socket data/out/fg.sock
```

Use `./run.sh devices` to list inputs. The receiver uses the [Note Lengths v1 protocol](note_length_v1/README.md) and does not control a robot. For local integration use `from foreground_v1.runtime import create`; one `create(sample_rate)` per song/session, consume the iterator from every `.feed(mono_float32)`, then `.finish()`. **Do not reset at every phrase or WAV block.** Keep the default 10 ms input buffer at 48 kHz for live work. The command writes performed unquantized sample times, not receipt times. Each note-on is final when sent; its paired note-off follows later. A safety close at EOF has a censored duration, not a known phrase ending.

## What changed in the transcription?

99 full ensemble recordings (10.54 h input), 147 annotated wind solos, **58,635** scored WJD notes, automatic from sample zero. Only reference solo intervals are graded. A new attack inside a gap is one failure; a held-over note can also fill silence without a new attack.

| Policy | Timed, exact pitch / all | Extras | Misses | Attacks inside pauses | Pauses with new attacks / 3,675 | Pause time silent |
|---|---:|---:|---:|---:|---:|---:|
| Note Lengths v1 | 45,807 (78.12%) | 7,869 | 8,578 | 1,423 | 977 (26.6%) | 90.01% |
| **Balanced** | **46,444 (79.21%)** | **4,940** | **8,301** | **468** | **325 (8.8%)** | **96.69%** |
| Open | 46,987 (80.13%) | 5,968 | 7,437 | 598 | 414 (11.3%) | 95.78% |
| Clean | 45,388 (77.41%) | 3,694 | 9,946 | 378 | 278 (7.6%) | 97.31% |

A pause here is ≥300 ms between an annotated note's release and the next onset; ignore 60 ms at either edge. Onsets are matched one-to-one within ±50 ms before checking pitch (a proxy, not verified rhythmic quantization). The number correct **including tolerant length** improved from 41,394 to 42,806. During 1,096 pauses of at least a second, Balanced reduced false attacks from **732 to 202**.

**Trade-offs:** Balanced got 2,694 of 3,675 returns exactly right vs 2,707 for v1; Open got 2,766. First notes at 23 annotated handoffs: 15 Balanced, 17 v1, 16 Open, 12 Clean. Ensemble responses, overlapping piano on the same key, short pickups and quiet instrument changes remain difficult. There is no reliable bass-solo result. This is not ground truth and does not label heads or solo boundaries.

**Timing:** no additional acoustic lookahead. In five paced 48 kHz replays, median / p95 attack delivery for exact notes was **181 / 213 ms** vs **173 / 203 ms** for v1. Private virtual capture and file-to-receiver parity were checked, **not** a physical microphone or live band.

[Evidence, ablations and limitations](research/foreground/REPORT.md) · [Per-solo scores](research/foreground/paired.csv) · [Reproduce](research/foreground/REPRODUCE.md) · [Frozen scoring plan](research/foreground/PROTOCOL.md)

Local example, original song 195 (*Orbits*), both from source zero: [Balanced MIDI](runs/foreground-v1/live/195-balanced.mid), [v1 MIDI](runs/foreground-v1/live/195-v1.mid). Around **78.30–80.07 s**, three spurious attacks disappear. This song also shows a trade-off: across its two scored sections the new model lost six exact notes but removed 42 extras. The recording and local outputs are not bundled.
