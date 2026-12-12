# BS2 with performed note lengths

Use this **new, opt-in** entrypoint for mono jazz horn solos:
```bash
./length.sh file "/path/to/ensemble.wav" -o data/out/solo.mid --notes data/out/solo.json
```
The live option sends a note-on immediately on the existing BS2 `both` schedule, then an estimated release with the same note ID. No quantization; no advance duration guess on the attack; at most one note at a time. Unresolved ends at a recording cut are explicitly censored in JSON. For the slower old attack setting use `--engine selected`. Existing `stage.sh`, `phrase.sh`, model files and add-ons are untouched. This add-on does not fix a reattack the parent did not detect.

On matched attacks in five comparison sax recordings, the chosen BS2 rule distinguished a rest from a connected note with **90.3% balanced accuracy**, compared with **62.4%** from holding to the next attack. Overall 1,484/2,667 reference notes had the correct attack and pitch; 50.5% of all targets had both plus a tolerable length. In matched source-swap tests with real piano on the same key, it correctly ended 69/81 established horns but retained only 35/81 when the horn actually continued under that piano (109 total scenes per condition). Material has prior/uncertain exposure, not a fresh live claim.

[Usage and paired socket schema](note_length_v1/README.md) · [complete BS2/BS4 comparison](../bs4/NOTE_LENGTHS.md) · [MIDI and listening examples](../bs4/examples/note-length-v1/README.md) · [local replay results](note_length_v1/verification/) · [versioned add-on](build/bs2-note-lengths-v1-addon.tar.gz)
