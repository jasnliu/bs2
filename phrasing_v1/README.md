# Phrasing v1 — opt-in BS2 reader
From the **BS2** directory:
```bash
./phrase.sh file your-take.wav -o phrasing_v1/your-take.mid
./phrase.sh file your-take.wav --role trumpet -o phrasing_v1/your-take-trumpet.mid
```
Defaults of the original `./stage.sh` are untouched. Use `--engine original` to reproduce its Balanced policy in this observer, or use `./stage.sh` for the original frozen implementation. All outputs must be new paths inside this project. No quantization: MIDI and live packets use the estimated source onset. Sounding-length evidence changes attack decisions, not playback note-offs (still at most 40 ms). The detector does not wait for a full release.

* `selected`: the pre-comparison development choice, duration and foreground evidence with eight extra frames (~80 ms); use `low-latency` to avoid that wait; no chart, identity or meter required.
* `low-latency`, `round1`, `round2`, `threshold`, `basic`, `duration`, `context`, `both`, `fixed`, `shortspan`, `long`: frozen alternatives; see `presets.json` and [round results](../PHRASING_ROUNDS.md). `long` actually consumes eight extra frames (~80 ms). `fixed` learns an initial harmonic fingerprint from confident attacks then holds it; it is **not** a guarantee of recognizing a musician.
* Optional `--role sax|trumpet|trombone` means that family is the target throughout this request; it does not supply solo boundaries. For a supplied measure/chorus timetable use `--engine both --boundaries downbeats.json`: a strictly increasing JSON list of nonnegative **source seconds** such as `[0.1, 2.05, 4.03]`. No note is snapped there; only the foreground profile can be refreshed at those markers. Use a separate stream for a different known soloist, rather than assuming the whole ensemble track is one solo.
* File, paced replay, and capture use the same 10-ms internal processor. To test streaming, start `./phrase.sh receive --socket phrasing_v1/demo.sock --log phrasing_v1/new-events.jsonl`, then in another terminal `./phrase.sh replay your-take.wav --socket phrasing_v1/demo.sock`. The socket carries the MIDI note-on, session/event ID, sample rate and performed-onset sample atomically. `live` is capture-input-only; no robot or physical MIDI output is opened. The measured tests used software input only.
