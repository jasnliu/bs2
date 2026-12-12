"""Render the second release report from saved results, including paired recording bootstrap."""
import csv,json
from collections import defaultdict,Counter
from pathlib import Path
import numpy as np
from snapshot import ROOT,DATA
def load(p):return json.loads((ROOT/p).read_text())
def pct(j,n):return f'{100*j/n:.1f}%'
def i(v):return f'{v:,}'
def joint(s):return f"{i(s['joint'])}/{i(s['verified'])} ({pct(s['joint'],s['verified'])})"
def small(s):return f"{s['joint']}/{s['verified']}, +{s['extras']}"
def main():
    r=list(csv.DictReader((DATA/'manifest.csv').open()));held=[v for v in r if v['split']=='held'];idx={v['key']:v for v in r}
    old=load('runs/ready2-held-select/summary.json');new=load('runs/ready2-held-stage/summary.json');panel=load('runs/ready2-panel-held/summary.json');budget=load('runs/ready2-held-budgets/summary.json');rows=[]
    add=rows.append;A=old['groups']['select:all'];U=new['groups']['auto:all'];C=new['groups']['cue:all'];S=new['groups']['cue-confirm:all']
    # Paired bootstrap resamples whole recordings, not individual notes.
    byvid=defaultdict(lambda:np.zeros(4,int))
    for v in held:
        k=v['key'];a=old['by_solo'][k]['select'];b=new['by_solo'][k]['auto']
        byvid[v['vid']]+=[a['verified'],b['joint']-a['joint'],b['extras']-a['extras'],1]
    b=np.stack(list(byvid.values()));rng=np.random.default_rng(20261207);dist=b[rng.integers(len(b),size=(5000,len(b)))].sum(1);ci=np.percentile(100*dist[:,1]/dist[:,0],(2.5,97.5))
    add('# Ready recordings: stage-model evaluation · December 7\n')
    add(f"**On 62 held recordings, no-cue joint accuracy rose from {joint(A)} to {joint(U)}. Extra events fell from {i(A['extras'])} to {i(U['extras'])}.** Same recordings, same onset rule. Letting a known-instrument detector wait another ~80 ms recovered more real notes but also emitted more extras. Still a prototype, not a stage certification.\n")
    add('[Run it](README.md#new-stage-model) · [Take/crop manifest](data/ready_v2/manifest.csv) · [Reproduction, model sources and scope](research/ready2/REPRODUCE.md) · [Preregistered protocol](research/ready2/PROTOCOL.md) · [Local audition sheet](runs/ready2-review/index.html)\n')
    add('## 1. Generalization on complete annotated solos\n')
    add('97 solos, 28 foreground players and 38,220 pitch-labeled notes on the 62 held recordings (2.67 hours of cropped audio). WJD provides the human transcription, **not the original sound**. We matched the supplied recordings and cut with actual source-frame coordinates. One-to-one matching is by onset alone within ±50 ms; joint credit requires the exact sounding MIDI number including octave. This is a proxy, **not** verified downstream quantizer agreement. Missed verified pitches stay in the denominator. Extras count only inside eligible intervals including rests.\n')
    add('| Model / available cue | Joint / all verified | Extras | Onsets matched | Misses | Exact pitch among matched | Octave errors | Rest extras¹ |')
    add('|---|---:|---:|---:|---:|---:|---:|---:|')
    for name,s in [('Previous frozen select; no cue',A),('New; no cue',U),('New; true family supplied',C),('New; family + 80 ms confirmation',S)]:
        add(f"| {name} | {joint(s)} | {i(s['extras'])} | {i(s['matched'])} | {i(s['misses'])} | {i(s['joint'])}/{i(s['pitched_matches'])} | {s['octaves']} | {i(s['rest_extras'])} |")
    add(f"\nNo cue: **{U['joint']-A['joint']:,} more correct notes and {A['extras']-U['extras']:,} fewer extras**. Paired whole-recording bootstrap, 5,000 resamples, 95% interval for the joint gain: **{ci[0]:.1f} to {ci[1]:.1f} percentage points** (descriptive; musicians/sessions may recur). Supplying the family traded {U['joint']-C['joint']} correct notes for {U['extras']-C['extras']} fewer extras at the balanced setting. More context with the family recovered {S['joint']-C['joint']} additional correct notes at the cost of {S['extras']-C['extras']} extras. Do not compare the earlier 154/220 to these as if they were matched experiments.\n")
    add('¹ Rest extra = outside all annotated sounding spans by >50 ms; it is not proof of which accompanist caused the event. No automatic edits or forgiveness based on listening to held predictions. No human-adjudicated alternative bend labels for these new recordings.\n')
    add('| Subset | Previous select | New auto | New cued | New cued + confirm |\n|---|---:|---:|---:|---:|')
    for g in ('sax','trumpet','trombone','clarinet','guitar','unseen-train-or-val'):
        add('| '+('Players in neither new training nor validation' if g=='unseen-train-or-val' else g.title())+' | '+' | '.join(small(m['groups'][k+':'+g]) for m,k in [(old,'select'),(new,'auto'),(new,'cue'),(new,'cue-confirm')])+' |')
    add('\nEach cell is joint/verified, +extras. The single held guitar performance is a diagnostic: WJD gives a monophonic transcription but its labels alone cannot rule out every unnotated double-stop. The other 96 solos are horns (baritone sax is **not** bass). No verified bass solo in this WJD test; the explicit bass cue preserves the previous bass-capable path, not an untested upgrade. Piano solos were excluded. The historical/new training data and role split are different: “unseen” here means absent from this network’s training and validation, not a guarantee of global novelty for every third-party model.\n')
    repeat=C['repeat_correct'];add(f"Balanced cued: signed onset error median **{C['timing_ms']['p50']:+.1f} ms**; absolute median/p95 **{C['timing_ms']['abs_p50']:.1f}/{C['timing_ms']['abs_p95']:.1f} ms** on matches. Consecutive same-pitch targets: {i(repeat)}/{i(C['repeat_targets'])} joint. Without any cue the first note in {new['entrances_correct_wrong_missed']['auto'][0]}/97 separately cropped solos was jointly correct. [Per-solo new scores](runs/ready2-held-stage/summary.json) and [matched baseline](runs/ready2-held-select/summary.json).\n")
    h=load('runs/ready2-handoffs/summary.json');sums=lambda name,key:sum(v['result'][name][key] for v in h);a=Counter(v['result']['stage-auto']['first'] for v in h);b=Counter(v['result']['select']['first'] for v in h)
    add(f"**Real handoffs, not splices.** In {len(h)} non-overlapping transitions between different WJD soloists on the same recording with ≤4 s between the annotated notes, feed a continuous 16 s original-audio passage with no cue, no reset and no boundary indication. New: {a['ok']}/{len(h)} first notes correct, {a['miss']} missed, {a['pitch']} on time with wrong pitch; {sums('stage-auto','extra_near_first')} extra events within ±50 ms of first notes. Previous: {b['ok']}/{len(h)} correct, {b['miss']} missed, {b['pitch']} wrong pitch. Later first-five-second joint totals are in the [transition log](runs/ready2-handoffs/summary.json). The unannotated inter-solo gap is not asserted to be silence. The family-assisted full-solo experiment is not automatic handoff detection.\n")
    add('## 2. Making the drummer on the same recording louder\n')
    add('Fourteen held 10-second scored passages (14-second inputs) from the preselected panel; the **same 550 notes** in every row. Mixture + (10^(gain/20) − 1) × its own estimated drums, in waveform amplitude; one common headroom factor for each three-way comparison. The offline stress generator used the local **fine-tuned Demucs drum checkpoint** in drum2. Front ends heard only the resulting mono signal. Drum microphone bleed, extra room reflections and robot dynamics are not simulated.\n')
    add('| Same-recording drum level | Previous select | New auto | New cued | New cued + confirm |\n|---|---:|---:|---:|---:|')
    for c,nm in [('clean','Original'),('p6','+6 dB'),('p12','+12 dB')]:
        add('| '+nm+' | '+' | '.join(small(panel['aggregate'][c+':'+m]) for m in ('select','stage-auto','stage-cue'))+' | '+(small(budget['aggregate'][c+':confirm']) if c!='p6' else 'not measured')+' |')
    add('\nEach cell: joint/verified, +extras. These short passages are *not* an extra 550 independent untouched notes on top of the 38,220. [Paired results](runs/ready2-panel-held/summary.json).\n')
    add('## 3. How much delay buys accuracy?\n')
    add('Actual mini PC: Bosgame EffiZen, Ryzen 9 7940HS, Radeon 780M, 16 logical CPUs, ~12.4 GiB RAM. This 37 KiB ONNX detector ran on **one CPU inference thread**. Demucs experiments used CPU PyTorch; GPU was not assumed faster or required. The [older matched Vulkan test](RESULTS.md#why-this-candidate-why-not-require-a-gpu) concerned the previous model, not this one.\n')
    add('| Held +12 dB panel, named family | Joint / verified | Extras | Replay delivery p50 / p95 |\n|---|---:|---:|---:|')
    for name in ('quick','balanced','confirm'):
        s=budget['aggregate']['p12:'+name];add(f"| {name} | {joint(s)} | {s['extras']} | {s['latency_ms']['p50']:.0f} / {s['latency_ms']['p95']:.0f} ms |")
    add('\n22.05 kHz mono file, 256-sample blocks; actual per-call compute and queue on a simulated arrival clock; delivery measured from the **reference** performed onset. [All paired budgets](runs/ready2-held-budgets/summary.json). Quick extrapolates missing future feature frames; balanced observes the full ~80 ms neural lookahead; confirm waits ~80 ms *more* for pitch evidence instead of changing timestamps after sending. Raw MIDI placement remains unquantized.\n')
    add('| Independent actual MIDI receiver, virtual acoustic input | Matched / reference | Joint | Extras | Receiver median / p95 |\n|---|---:|---:|---:|---:|')
    for k in ('sax','loud','confirm'):
        q=load(f'runs/ready2-midi-{k}/result.json');nm=idx[q['key']]['performer']+', '+q['condition']+', '+q['timing']
        add(f"| [{nm}](runs/ready2-midi-{k}/result.json) | {q['matched']}/{q['reference']} | {q['joint']} | {q['extras']} | {q['receiver_ms_p50']:.0f} / {q['receiver_ms_p95']:.0f} ms |")
    add('\nThese are **real-clock** 48 kHz, mono, 256-frame PortAudio callbacks (~5.33 ms per block, reported input buffering 10.7 ms) using a private capture-only ALSA PCM and an independent ALSA MIDI receiver. Input WAV/capture were bit-identical; file and live emitted identical note numbers, onset times and commit times. Neither set of timings includes a physical microphone/interface ADC, an acoustic kit, downstream generation, actuation, or a musician’s reaction.\n')
    add('## 4. Does taking out piano, bass and drums help?\n')
    add('For each row compare **only the same recordings**, with exactly the same pitches/times as targets. The offline six-stem model estimates the three rhythm instruments in **one** process. Direct extraction uses the separate FiloSax pretrained model. Neither consumes the stem used to create the louder source. The comb is the simple harmonic pitch estimator/attack detector; the stage detector is the frozen note model.\n')
    add('| Held mode and source | Clips | Unseparated, stage | Separated, stage | Separated, simple comb |\n|---|---:|---:|---:|---:|')
    pc=panel['per_clip']
    for c,nm in [('six-clean','Six-stem offline, original'),('six-p12','Six-stem offline, +12 dB'),('sax-offline-clean','Sax offline, original'),('sax-offline-p12','Sax offline, +12 dB'),('roll6-p12','Six-stem rolling, +12 dB'),('sax-medium-p12','Sax rolling, +12 dB')]:
        keys=[k.split(':')[0] for k in pc if k.endswith(':'+c)];base=c.split('-')[-1]
        def cell(mode,det):
            vals=[pc[k+':'+mode][det] for k in keys];return small({kk:sum(v[kk] for v in vals) for kk in ('joint','verified','extras')})
        add(f"| {nm} | {len(keys)} | {cell(base,'stage-cue')} | {cell(c,'stage-cue')} | {cell(c,'comb')} |")
    add('\nJoint/verified, +extras. The promising earlier validation example (+12 dB, 78→99/135 with the earlier detector) did **not** translate into a comparable held benefit over the drum-augmented stage model. Subtraction sometimes helps individual clips, but the residual can contain comping or lose the foreground. The stock six-stem checkpoint pads to its training window; the full-context result is unsuitable as a live claim. The finite-window six-stem trial explicitly disabled that padding, using ~650 ms of context, ~186 ms hop, ~93 ms real right context. Direct rolling sax used the same 186 ms hop and 93 ms right context. These numbers alone understate latency.\n')
    dl=load('runs/ready2-panel-held/delivery.json');z=[q for q in dl if q['decoder']=='stage'];ranges=lambda x:(min(x),max(x))
    for tag,title in [('roll6','six-stem'),('sax-medium','sax-specific')]:
        ll=[q['stage']['latency_ms']['p95'] for q in z if q['cut'].startswith(tag)];lo,hi=ranges(ll);add(f"* Actual saved block compute, 256-sample arrival and a serial pitch worker: **{title} p95 {lo:.0f}–{hi:.0f} ms** across the held boosted trials. Queueing and other research CPU load varied by run; this is not a universal hardware limit.")
    idle=ROOT/'runs/ready2-idle6.json'
    if idle.exists():
        q=load('runs/ready2-idle6.json');add(f"* Repeated on the same trombone audio after the other experiments stopped: **{q['p50']:.0f}/{q['p95']:.0f} ms median/p95** for six-stem + stage (same {q['joint']}/{q['verified']} joint, +{q['extras']} extras). No device/clock changes.")
    add('\n[Measured rolling pipelines](runs/ready2-panel-held/delivery.json); [stock-versus-short computation](data/ready_v2/roll6-probe.json). Keep these as optional research methods, not the on-stage default.\n')
    add('## What was held back, and what is still missing\n')
    add('The ready-file snapshot contained 236 unique videos (23.72 h of full music); three duplicate names were skipped. Of 298 eligible candidate solo/file pairs audited, 267 passed timing and pitch checks, 1 was retained for onset only, 30 did not pass timing. Prior-exposed recordings and excluded instruments were kept out before this audit. 268 prepared crops cover 206 distinct recordings, 67 players and 126,280 reference onsets. Only 150 pitch-accepted training solos were fitted; 20 validation solos for model selection and 97 held for the final scoring. **No byte-identical recordings cross splits.** 0/18 deliberately wrong-performance controls passed the clock check. [Split and clock protocol](research/ready2/PROTOCOL.md).\n')
    add('No input is guaranteed to be the right take by title alone. Landmark screening can favor easier-to-hear solos; human judgments about gestures, cuts, or unnotated doubles are still missing. New direct transcriber and pretrained separators were not tuned on this final set. **Further changes prompted by these numbers require a new independent test**. No physical mic was requested or activated. Remaining stage risks include quiet solo lines, missed entrances, swing/ornament grouping, bass solos, and whether the complete drum system reacts musically. A generated boost is useful evidence, not a substitute for the eventual rehearsal.\n')
    (ROOT/'READY_RESULTS.md').write_text('\n'.join(rows))
if __name__=='__main__':main()
