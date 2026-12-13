"""Large input calls for throughput. The same fixed receptive field, not a latency benchmark."""
import argparse, time
import numpy as np
import soundfile as sf
from concurrent.futures import ProcessPoolExecutor
from note_length_v1.stream import Stream,config
from readyline.features import FAMILY
from .panel import D,songs,write,sha

def reader(sr,policy,role='auto'):
    if policy=='v1':
        return Stream(sr,'bs2','both',config()['presets']['selected'],role)
    from foreground_v1.runtime import create
    return create(sr,policy,role).s

def render(x,sr,engine):
    h=round(.01*sr);n=len(x)//h*h
    for j in range(0,n,160*h):
        yield from engine.feed(x[j:min(j+160*h,n)])

def pair(events):
    active=None
    for e in events:
        if e['type']=='note_on':
            assert active is None
            active=e
        else:
            assert active and active['note_id']==e['note_id'] and active['p']==e['p']
            yield [active['source_sample'], e['source_sample'], e['p'], e['length_status']=='censored']
            active=None
    assert active is None

def generate(job):
    song,policy,role=job
    out=D/'events'/policy/role/(song['id']+'.json')
    if out.exists():return 0
    assert sha(__import__('pathlib').Path(song['path']))==song['sha256']
    with sf.SoundFile(song['path']) as f:
        sr=f.samplerate;h=round(.01*sr)
        engine=reader(sr,policy,role)
        def events():
            for x in f.blocks(blocksize=160*h,dtype='float32',always_2d=True):
                yield from render(x.mean(1),sr,engine)
            yield from engine.finish(len(f))
        v=list(pair(events()))
        write(out,dict(sr=sr,policy=policy,id=song['id'],role=role,notes=v))
        return len(v)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('split',choices=['val','held','later'])
    ap.add_argument('policies',nargs='+')
    ap.add_argument('--cue',action='store_true')
    ap.add_argument('-j',type=int,default=4)
    a=ap.parse_args()
    jobs=[(u,p,r) for u in songs(a.split) for p in a.policies
          for r in (sorted({FAMILY[s['instrument']] for s in u['solos']}) if a.cue else ['auto'])]
    start=time.time()
    with ProcessPoolExecutor(a.j) as pool:
        n=0
        for j,count in enumerate(pool.map(generate,jobs)):
            n+=count
            if (j+1)%10==0 or j+1==len(jobs):print(a.split,j+1,n,round(time.time()-start,1),flush=True)
