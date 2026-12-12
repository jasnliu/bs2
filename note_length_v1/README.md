# Performed note lengths, version 1

For one foreground trumpet, saxophone or trombone in mono ensemble audio. The new command emits note lengths; the original commands still reproduce the old models. No quantization, tempo, sheet music, piano channel, or pre-supplied note boundaries are required. Stereo files are folded to mono. Requires the existing base and its **phrasing-v1** installation. This is not an isolated audio stem, a phrase boundary detector or a polyphonic transcription.

From this project's root (choose output names that do not yet exist):

```bash
./length.sh file '/path/to/performance.wav' -o data/out/solo-lengths.mid \
    --notes data/out/solo-lengths.json --events data/out/solo-events.jsonl
# Software receiver, BEFORE starting capture; open in its own terminal:
./length.sh receive --socket note_length_v1/session.sock --log data/out/received-lengths.jsonl
# In a second terminal, choose one of these:
./length.sh replay '/path/to/performance.wav' --socket note_length_v1/session.sock
./length.sh live --device YOUR_INPUT --rate 48000 --block 480 --socket note_length_v1/session.sock
```

The receiver is independent and single-session; restart it for the next input. None of these commands sends hardware MIDI or contacts a robot. The older onset-only receiver does not understand this protocol. Destination files and the socket belong inside the current project. Default = the earlier recommended live **attack** setting (BS2 `both`, BS4 `selected`) plus the new **release** setting selected on development. `--engine` selects the previous model for attacks: for example BS2 `--engine selected` uses more lookahead. `--release round1` runs the simpler harmonic persistence rule; `--release round2` is the best learned variant on WJD development alone; default `--release selected` also weighs source handoff controls. `--role sax|trumpet|trombone` can supply instrument family; default auto. `--boundaries input.json` with compatible attack models accepts externally supplied source-time measure/chorus boundaries from the earlier extension, not note endings.

**Consumer contract.** Each Unix `SOCK_SEQPACKET` JSON record has one type. Note events have `protocol=solo-length-v1`, session UUID, 1-based packet sequence and note ID, MIDI bytes, original source sample, rate and source seconds (`t`). The monotonic capture/replay anchor is `zero_ns`; `send_ns` and receiver-side `rx_ns` measure actual dispatch/arrival, not performed time. `commit_sample` is how many source samples the model had seen at commitment. In `file --events`, session/receipt fields are not applicable.

- `note_on`: pitch `p`, `onset_sample`, MIDI [144,p,80]. No duration field: use the attack immediately.
- `note_off`: [128,p,0], same ID and pitch, `offset_sample`, `duration_samples`, `duration_s`, source seconds. An estimated release is sent only after acoustic evidence of a release or a newly committed monophonic attack. The timestamp can precede the decision or receipt. The detector is not infallible.
- A same-pitch reattack **accepted by the attack reader** has its own ID; off precedes on, even when their performed samples coincide. A real gap can precede the next attack. There is never more than one active note. An attack the reader misses cannot be restored simply by estimating lengths.
- A final cut while still active produces a safety note-off at the last observed sample, `length_status=censored`, `duration_s=null` and `duration_samples=null`. `rendered_duration_s` gives the *observed, clipped* span, not a guessed acoustic release. The optional notes JSON preserves this distinction; plain SMF cannot. Every normal session sends a terminal `end` packet with final packet count; the independent receiver rejects broken/unpaired sessions and removes its own socket. EOF is not a phrase ending.
- SMF type 0 uses 9,600 ticks/quarter at 120 BPM strictly as a conversion (19,200 ticks/s); both endpoints are decoded and checked by the writer. The JSON sample indices retain full precision. Neither the notes nor their lengths are snapped to a musical grid.
