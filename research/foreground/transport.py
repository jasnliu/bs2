"""End-to-end CLI verification. Software input only; no physical devices or MIDI ports."""
import argparse, hashlib, json, os, subprocess
from collections import defaultdict
import numpy as np
import soundfile as sf
import mido
from .panel import D, ROOT, read, write, songs
from .score import examples, match

# Two handoffs, two accompaniment-heavy sections and a fast line. Chosen before
# final scores. Source starts in seconds; all inputs are 48 kHz.
CUTS = [('005',148), ('195',91), ('089',226), ('056',280), ('042',10)]
SR = 48000
BASE = D/'transport'

def run(cmd, **kwargs):
    p=subprocess.run([str(x) for x in cmd],capture_output=True,text=True,timeout=120,**kwargs)
    if p.returncode:raise RuntimeError(str(cmd)+' '+p.stderr[-1800:])

def log(p):
    return [json.loads(s) for s in p.read_text().splitlines()]

def validate(mid, notes, events):
    assert len(events)==len(notes)*2 and len(notes)
    m=mido.MidiFile(mid)
    msgs=[];tick=0
    for v in m.tracks[0]:
        tick+=v.time
        if v.type in ('note_on','note_off'):msgs.append((v.type,v.note,tick*.5/m.ticks_per_beat))
    assert len(events)==len(msgs)
    for j,(e,msg) in enumerate(zip(events,msgs)):
        n=notes[j//2];kind='note_off' if j%2 else 'note_on'
        assert n['note_id']==e['note_id']==j//2+1
        assert kind==e['type']==msg[0] and n['pitch']==e['p']==msg[1]
        assert e['source_sample']==n['offset_sample' if j%2 else 'onset_sample']
        assert abs(msg[2]-e['source_sample']/e['rate'])<=1/19200
        assert e['commit_sample']>=e['source_sample']>=0
        if not j%2:assert 'duration_s' not in e
        else:assert n['duration_s']==e['duration_s'] and n['offset_sample']>n['onset_sample']
        if j:assert events[j-1]['source_sample']<=e['source_sample']

def reference(idx,start,duration):
    rr=[]
    for split in ('val','held','later'):
        for key,_,notes,*_ in examples(split):
            if key==idx:
                rr += [dict(x,t=x['t']-start) for x in notes if .15<=x['t']-start<duration-.25]
    return sorted(rr,key=lambda n:n['t'])

def measure(events,rr):
    arr=defaultdict(list)
    on=events[::2];off=events[1::2]
    for i,j in match([v['t'] for v in rr],[e['t'] for e in on]):
        r=rr[i];a=on[j];b=off[j]
        arr['matched_on'].append(1000*(a['rx']-r['t']))
        if r['p']!=a['p']:continue
        arr['exact_on'].append(1000*(a['rx']-r['t']))
        arr['on_compute'].append(1000*(a['rx']-a['commit_sample']/SR))
        if b['duration_s'] is None:continue
        arr['exact_off'].append(1000*(b['rx']-r['t']-r['dur']))
        arr['est_off'].append(1000*(b['rx']-b['t']))
    return dict(arr)

def verify(version,idx,start,virtual=False):
    name=idx+'-'+version+('-virtual' if virtual else '')
    dest=BASE/name
    if (dest/'result.json').exists():return read(dest/'result.json')
    dest.mkdir(parents=True,exist_ok=False)
    song=next(s for s in read(D/'panel.json') if s['id']==idx)
    duration=14 if not virtual else 10
    with sf.SoundFile(song['path']) as f:
        assert f.samplerate==SR;f.seek(SR*start)
        x=f.read(SR*duration,dtype='float32',always_2d=True).mean(1)
    wav=dest/'input.wav';sf.write(wav,x,SR,subtype='FLOAT')
    cmd=ROOT/('length.sh' if version=='v1' else 'foreground.sh')
    mid=dest/'notes.mid';ns=dest/'notes.json';ev=dest/'file.jsonl'
    run([cmd,'file',wav,'--block','1777','-o',mid,'--events',ev,'--notes',ns])
    events=log(ev);notes=read(ns);validate(mid,notes,events)
    sock=dest/'r.sock';rxpath=dest/'rx.jsonl';env=None
    args=['replay',wav]
    if virtual:
        lib=dest/'libreplay.so';conf=dest/'private.conf'
        run(['gcc','-O2','-fPIC','-DPIC','-shared',ROOT/'native/replay_pcm.c','-lasound','-o',lib])
        conf.write_text(f'pcm_type.bs2replay {{ lib "{lib}" }}\npcm.bs2replay {{ type bs2replay hint {{ show on description "Private replay only" }} }}\npcm.!default {{ type bs2replay }}\n')
        x.astype('<f4').tofile(dest/'capture.raw')
        env=dict(os.environ,ALSA_CONFIG_PATH=str(conf),BS2_REPLAY_RAW=str(dest/'capture.raw'),
                 BS2_REPLAY_CLOCK=str(dest/'epoch'),JACK_NO_START_SERVER='1')
        args=['live','--device','bs2replay','--seconds',str(duration),'--rate',str(SR),'--capture-checksum',dest/'cap.json']
    proc=subprocess.Popen([cmd,'receive','--socket',sock,'--log',rxpath],stderr=subprocess.PIPE,text=True)
    try:
        if 'Receiver ready' not in proc.stderr.readline():raise RuntimeError(proc.stderr.read())
        run([cmd,*args,'--block','480','--socket',sock],env=env)
        if proc.wait(5):raise RuntimeError(proc.stderr.read())
    finally:
        if proc.poll() is None:proc.terminate();proc.wait(5)
    assert not sock.exists()
    delivered=log(rxpath)
    assert len(delivered)==len(events)
    for a,b in zip(events,delivered):
        # A finite capture reports 'capture_end', a file reports 'stream_end'.
        # Only the terminal, censored shutdown reason differs by design.
        if virtual and a.get('reason')=='stream_end_censored':
            assert a is events[-1] and a['length_status']=='censored'
            a=dict(a,reason='capture_end_censored')
        assert all(b[k]==v for k,v in a.items()),(a,b)
    if virtual:
        cap=read(dest/'cap.json');assert cap['frames']==len(x)
        assert cap['sha256']==hashlib.sha256(x.astype('<f4').tobytes()).hexdigest()
        epoch=int((dest/'epoch').read_text().strip())
        for e in delivered:e['rx']=(e['rx_ns']-epoch)/1e9
    rr=reference(idx,start,duration)
    result=dict(song=idx,version=version,source_start=start,virtual=virtual,physical=False,
                seconds=duration,N=len(rr),pairs=len(notes),latency=measure(delivered,rr))
    write(dest/'result.json',result)
    print(name,len(notes),'pairs verified',flush=True)
    return result

def main(virtual):
    rows=[]
    for j,(key,start) in enumerate(CUTS[:1] if virtual else CUTS):
        for version in (['v1','balanced'] if j%2==0 else ['balanced','v1']):
            rows.append(verify(version,key,start,virtual))
    summary={}
    for version in ('v1','balanced'):
        v=[r for r in rows if r['version']==version]
        delays=defaultdict(list)
        for r in v:
            for k,a in r['latency'].items():delays[k]+=a
        summary[version]=dict(ref=sum(r['N'] for r in v),pairs=sum(r['pairs'] for r in v),
          latency_ms={k:dict(n=len(a),median_p95_max=np.percentile(a,[50,95,100]).tolist()) for k,a in delays.items()})
    print(summary)
    write(BASE/('virtual.json' if virtual else 'paced.json'),summary)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--virtual',action='store_true');main(p.parse_args().virtual)
