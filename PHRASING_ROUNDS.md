# BS2 phrasing experiment — two rounds

The existing `./stage.sh` and original models have not changed. The new **self-contained** opt-in launcher is `./phrase.sh`. No BS4 directory is required for inference.

| No-cue option | Gap F1 | Four-attack F1 | Eight-attack recall | Paired receiver median ms |
| --- | --- | --- | --- | --- |
| original | 67.15 | 44.00 | 41.43 | 191 |
| round1 | 67.59 | 44.71 | 43.02 | not paced |
| selected | 69.55 | 48.07 | 46.12 | 266 |
| both | 69.44 | 48.27 | 46.98 | 186 |
| low-latency | 68.86 | 47.25 | 45.21 | 186 |

110 non-fit/non-development takes, 58,792 performed target notes. Selected uses real sounding-support evidence and ~80 ms additional listening. Use both or low-latency for live input if that delay is too costly. Rigidly holding an initial fingerprint was not a consistent win. On 57 historical comparison performances the selected model cut extras from 4,867 to 3,997, but true repeated-pitch joint hits fell from 986 to 836 (2,161 targets); stronger attack suppression is not always better.

[How to run](phrasing_v1/README.md) · [Full report, limitations and BS4 comparison](../bs4/PHRASING_ROUNDS.md) · [MIDI examples](../bs4/examples/phrasing-v1/README.md).
