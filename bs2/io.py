"""Block adapter shared by the file and live front ends; unquantized one-line SMF."""
from dataclasses import asdict
from pathlib import Path
import time
import numpy as np
import mido
import soundfile as sf
from .engine import Engine, DEFAULT_PROFILE

def write_midi(events, dst):
    m=mido.MidiFile(type=0,ticks_per_beat=9600);tr=m.add_track()
    tr.append(mido.MetaMessage('set_tempo',tempo=500000,time=0))
    # Tick zero is source sample zero. The constant SMF tempo is only a seconds-to-ticks scale.
    times=[max(0,round(e['t']*19200)) for e in events];last=0
    for i,(tick,e) in enumerate(zip(times,events)):
        off=tick+768
        if i+1<len(times):off=min(off,times[i+1])
        tr.append(mido.Message('note_on',note=e['p'],velocity=80,time=tick-last))
        tr.append(mido.Message('note_off',note=e['p'],velocity=0,time=off-tick));last=off
    m.save(dst)

def process_file(path, profile=DEFAULT_PROFILE, block=256, pace=False):
    if not 1<=block<=65536:raise ValueError('invalid block size')
    out=[];cpu=[];deadlines=[];backlog=0.;samples=0
    with sf.SoundFile(path) as f:
        sr=f.samplerate;channels=f.channels;eng=Engine(sr,profile);start=time.perf_counter()
        for buf in f.blocks(blocksize=block,always_2d=True,dtype='float32'):
            if not np.isfinite(buf).all():raise ValueError('nonfinite input audio; no MIDI written')
            samples+=len(buf);end=samples/sr
            if pace:time.sleep(max(0.,start+end-time.perf_counter()))
            before=time.perf_counter();ev=eng.feed(buf.mean(axis=1));wall=time.perf_counter();dt=wall-before
            # Timestamp at completion, not decision-frame center. No guessed ADC delay.
            done=wall-start if pace else max(backlog,end)+dt
            backlog=done;cpu.append(dt*1000);deadlines.append((done-end)*1000)
            out.extend(dict(asdict(e),delivered=done) for e in ev)
        # No file-only flush or using knowledge that the performance has ended.
    return out,dict(sample_rate=sr,channels=channels,block=block,seconds=samples/sr,profile=profile,
        measurement='paced software input through callback return; no ADC/MIDI driver' if pace else 'simulated input clock, measured per-block CPU wall, explicit queue; no ADC/MIDI driver',
        cpu_ms_p50=float(np.median(cpu)) if cpu else 0.,cpu_ms_p95=float(np.percentile(cpu,95)) if cpu else 0.,
        max_queue_and_compute_ms=max(deadlines,default=0.),cpu_seconds=sum(cpu)/1000)
