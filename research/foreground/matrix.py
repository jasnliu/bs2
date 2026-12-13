"""Paired study renderer. Share acoustic compute, never state, across decisions.

Batch calls re-use only the fixed convolution halo, the candidate's first 11
harmonic frames, and causal recurrence. This is NOT the latency benchmark.
Every policy assigns frames up to (not including) its own next accepted onset.
"""
import argparse,time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
import soundfile as sf
from foreground_v1.features import Reader,PROB
from foreground_v1.runtime import Tracker,Gate,POLICIES
from phrasing_v1.observe import Observer
from phrasing_v1.decision import Decide
from note_length_v1.evidence import Tap,cent
from note_length_v1.model import Net,WEIGHTS,OwnershipFeatures
from note_length_v1.stream import config
from readyline.features import clock
from .panel import D,sha,write,songs

def gather(x, sr, role='auto', policies=None, *, preguard=False):
    """Return each policy's onsets & its per-note 10ms raw evidence."""
    ob=Observer(sr,role);tap=Tap(ob.runner);ob.runner=tap
    reader=Reader(ob);tracker=Tracker()
    gates={'v1':Decide(dict(threshold=.48,recover=True)),**{p:Gate(p) for p in POLICIES}}
    if policies:gates={k:gates[k] for k in policies}
    candidates={p:[] for p in gates}
    raw={p:[] for p in gates}
    cursor=0
    f=np.empty((0,73),'f');o=np.empty((0,72),'f');h=np.empty((0,72,12),'f')
    current={p:-1 for p in gates}
    def advance(n):
        nonlocal f,o,h,cursor
        if n<=0:return
        rows=np.arange(n)
        a=f[:n,:-1];best=a.max(1);second=np.partition(a,-2,axis=1)[:,-2]
        for name,lists in candidates.items():
            anchors=lists[-1] if lists else np.empty((0,2),int)
            changes=anchors[:,0]-cursor
            assert not len(changes) or (changes.min()>=0 and changes.max()<n)
            idx=np.r_[current[name],anchors[:,1]][np.searchsorted(changes,rows,side='right')]
            current[name]=idx[-1]
            pr=f[rows,idx]
            rival=np.where(pr==best,second,best)
            adj=np.maximum(f[rows,np.maximum(0,idx-1)],f[rows,np.minimum(71,idx+1)])
            raw[name].append(np.column_stack((pr,rival,f[:n,-1],adj,o[rows,idx],h[rows,idx])))
        cursor+=n;f=f[n:].copy();o=o[n:].copy();h=h[n:].copy()
    for buf in x:
        z=reader.rows(ob.feed(buf))
        if not tap.new:continue
        f=np.concatenate([f,*[v[0] for v in tap.new]])
        o=np.concatenate([o,*[v[1] for v in tap.new]])
        h=np.concatenate([h,*[v[2] for v in tap.new]])
        tap.new=[]
        logits=tracker.predict(z) if z is not None else None
        if preguard and z is not None:
            # Only for reproducing the initial development calibration table.
            logits = logits[0], np.ones(len(z),bool)
        for name,dec in gates.items():
            if z is None:accepted=np.empty((0,2),int)
            else:
                hit=dec.take(z,z[:,PROB]) if name=='v1' else dec.select(z,logits)
                accepted=hit[:,:2].astype(int)
            candidates[name].append(accepted)
        advance(len(f)-3)
    for name in candidates:candidates[name].append(np.empty((0,2),int))
    advance(len(f))
    return {name:(np.concatenate(candidates[name]),np.concatenate(raw[name])) for name in candidates}

def release(v,raw,sr,size,variants):
    if not len(v):return {k:[] for k in variants}
    t=clock(np.arange(len(raw),dtype='d'));starts=v[:,0];on=cent(starts,sr)
    owner=np.cumsum(np.bincount(starts,minlength=len(t)))-1
    age=t-on[owner]/sr
    # Each feature prefix depends only on its own previous frames.
    x=np.empty((len(t),97),'f');x[:starts[0]]=0
    limit=np.r_[starts[1:],len(t)]
    for i,(a,j) in enumerate(v):
        b=limit[i]
        x[a:b]=OwnershipFeatures(on[i]/sr,j+28).push(raw[a:b],t[a:b])
    nets={name:net(x) for name,(net,c) in variants.items()}
    out={}
    for name,(_,c) in variants.items():
        low=(age>=c['minage'])&(nets[name]<c['threshold'])&(owner>=0)
        k=c['confirm'];ok=low.copy()
        for j in range(1,k):ok[:-j]&=low[j:]
        hits=np.flatnonzero(ok&(np.arange(len(t))+k<=limit[owner]))
        ids,index=np.unique(owner[hits],return_index=True)
        off=np.r_[on[1:],size];censor=np.zeros(len(on),int);censor[-1]=1
        off[ids]=np.maximum(on[ids]+1,np.rint((t[hits[index]]+c['shift'])*sr).astype(int))
        censor[ids]=0
        assert np.all(on<off) and np.all(off[:-1]<=on[1:])
        out[name]=np.column_stack((on,off,v[:,1]+28,censor)).tolist()
    return out

def blocks(f):
    h=round(.01*f.samplerate)
    for a in f.blocks(blocksize=h*160,dtype='float32',always_2d=True):
        yield a[:len(a)//h*h].mean(1)

def defaults():
    return Net(WEIGHTS/'bs2-ownership.npz'),config()['presets']['selected']

def render(args):
    song,mode=args
    assert sha(Path(song['path']))==song['sha256']
    with sf.SoundFile(song['path']) as f:
        sr=f.samplerate
        if mode=='offset':
            result=gather(blocks(f),sr,policies=['balanced'],preguard=True)
            for name,(v,raw) in result.items():
                np.savez(D/'calibrate'/(song['id']+'.npz'),v=v,raw=raw,size=len(f),sr=sr)
            return
        result=gather(blocks(f),sr)
        old=defaults()
        from foreground_v1.runtime import release_settings
        for name,(v,raw) in result.items():
            opts={'main':old if name=='v1' else release_settings()}
            out=release(v,raw,sr,len(f),opts)['main']
            dest=D/'events'/name/'auto'/(song['id']+'.json')
            data=dict(sr=sr,policy=name,id=song['id'],role='auto',notes=out)
            if dest.exists():
                import json
                assert json.loads(dest.read_text())==data, (name,song['id'],'batch mismatch')
            else:write(dest,data)

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('split',choices=['val','held','later','all'])
    ap.add_argument('--offset',action='store_true')
    ap.add_argument('--resume',action='store_true',help='after rechecking freeze hashes')
    ap.add_argument('-j',type=int,default=4)
    opt=ap.parse_args()
    (D/'calibrate').mkdir(exist_ok=True)
    assert not opt.offset or opt.split=='val'
    jobs=songs(opt.split) if opt.split!='all' else songs('held')+songs('later')
    if opt.resume:
        assert not opt.offset
        for line in (D/'freeze.sha256').read_text().splitlines():
            digest, p = line.split('  ',1)
            assert sha(Path(p))==digest,p
        jobs=[u for u in jobs if not all((D/'events'/k/'auto'/(u['id']+'.json')).exists() for k in ['v1',*POLICIES])]
    jobs.sort(key=lambda s:-s['frames']/s['sr'])
    begin=time.time()
    with ProcessPoolExecutor(opt.j) as ex:
        tasks=[ex.submit(render,(u,'offset' if opt.offset else 'all')) for u in jobs]
        from concurrent.futures import as_completed
        for j,f in enumerate(as_completed(tasks),1):
            f.result()
            if j%5==0 or j==len(tasks):print(opt.split,j,len(jobs),round(time.time()-begin,1),flush=True)
