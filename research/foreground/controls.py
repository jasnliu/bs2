"""Independent recorded-piano intervention, existing drum2 stress and optional cues."""
from collections import defaultdict, Counter
import argparse
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly
from readyline.features import FAMILY
from .panel import D,ROOT,PRE,STEMS,read,write,songs
from .score import grade,examples,gaps
from .matrix import gather,release,defaults
from foreground_v1.runtime import release_settings

def evaluate(x,sr,rr,lo,hi,role='auto'):
    h=round(.01*sr);n=len(x)//h*h
    refs={}
    for name,(v,raw) in gather((x[j:min(n,j+160*h)] for j in range(0,n,160*h)),sr,role).items():
        cfg=defaults() if name=='v1' else release_settings()
        out=release(v,raw,sr,len(x),dict(main=cfg))['main']
        pred=[(a/sr,b/sr,p,c) for a,b,p,c in out]
        d,_,_,_=grade(rr,pred,lo,hi)
        refs[name]=d
    return refs

def piano():
    # Keep this donor performance entirely out of the fitting code.
    r,=[r for r in read(STEMS/'catalog.json') if r['split']=='source-validation']
    src=np.load(STEMS/r['stems']['piano_left'],mmap_mode='r')
    rng=np.random.default_rng(135)
    catalog={u['id']:u for u in songs('later')}
    for idx,s,rr,lo,hi,_ in examples('later'):
        if s['instrument']=='g':continue
        pauses=[(a+b)/2 for _,a,b,g in gaps(rr) if g>=.3 and a>lo+6 and b<hi-6]
        if not pauses:continue
        center=pauses[len(pauses)//2]
        with sf.SoundFile(catalog[idx]['path']) as f:
            sr=f.samplerate;start=round((center-7)*sr)
            f.seek(start);x=f.read(14*sr,dtype='float32',always_2d=True).mean(1)
        if len(x)!=14*sr:continue
        donor=int(rng.uniform(43,101)*16000)
        p=resample_poly(src[donor:donor+14*16000].astype('f')/32768,sr,16000)
        # Non-oracle global level: added piano RMS = half of original ensemble RMS.
        ratio=.5*np.sqrt(np.mean(x*x)/np.mean(p*p))
        mix=x+ratio*p
        gain=.9/max(.9,abs(x).max(),abs(mix).max())
        q=[dict(v,t=v['t']-start/sr) for v in rr if 1<=v['t']-start/sr<13]
        for cond,signal in [('original',x),('added',mix)]:
            yield dict(key=s['key'],id=idx,start=start,piano_start=donor,ratio=ratio,gain=gain,
                       condition=cond,stats=evaluate(gain*signal,sr,q,1,13))

def drums():
    solos={s['key']:s for u in songs('held') for s in u['solos']}
    for d in sorted((PRE/'stress').iterdir()):
        if d.name not in solos or solos[d.name]['instrument']=='g':continue
        ref=read(d/'ref.json')
        lo,hi=ref['intervals'][0];rr=[v for v in ref['notes'] if lo<=v['t']<hi]
        for cond in ['clean','p6','p12','cue']:
            x,sr=sf.read(d/((cond if cond!='cue' else 'clean')+'.wav'),dtype='float32')
            role=FAMILY[solos[d.name]['instrument']] if cond=='cue' else 'auto'
            yield dict(key=d.name,condition=cond,role=role,stats=evaluate(x,sr,rr,lo,hi,role))

def main(arm):
    v=list(piano() if arm=='piano' else drums())
    d=defaultdict(Counter)
    for r in v:
        for k,z in r['stats'].items():d[r['condition']+'/'+k].update(z)
    write(D/(arm+'-stress.json'),dict(rows=v,summary=dict(d)))
    for k,z in d.items():
        print(k,*[round(z[s],2) for s in 'solos N joint misses extras rests attacks broken core_s occupied_s returns_ok length_ok'.split()])

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('arm',choices=['drums','piano'])
    main(p.parse_args().arm)
