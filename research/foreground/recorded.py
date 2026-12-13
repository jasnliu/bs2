"""Replay the pre-existing same-key MAESTRO recipes; do not select keys via model outputs."""
from collections import Counter,defaultdict
import numpy as np
import soundfile as sf
from .panel import ROOT,D,read,write
from .matrix import release,defaults,gather
from foreground_v1.runtime import release_settings

def main():
    src=ROOT.parent/'bs4/data/length-v1'
    prev=read(src/'eval/maestro.json')
    d=src/'controls/comparison'
    groups={m['key'][:-5]:m for m in read(d/'index.json') if m['kind']=='stop'}
    counts=defaultdict(Counter)
    for r in prev['recipes']:
        key=r['group'];m=groups[key]
        stopped,sr=sf.read(d/(key+'-stop.wav'),dtype='float32')
        held,_=sf.read(d/(key+'-continue.wav'),dtype='float32')
        pi=r['piano'];assert sr==16000 and m['pitch']==pi['midi_number']
        i=round(pi['on']*sr)
        piano=np.load(ROOT.parent/'bs3'/pi['path'],mmap_mode='r')[i:i+round(.43*sr)].astype('f')/32768
        piano[:16]*=np.linspace(0,1,16);piano[-160:]*=np.linspace(1,0,160)
        cut=round(m['cut']*sr);lead=round(m['test_on']*sr)
        rms=lambda x:float(np.sqrt(np.mean(x*x)))
        piano*=r['gain']*rms(stopped[lead:cut])/(rms(piano)+1e-9)
        for kind,j,horn in [('takeover',cut,stopped),('overlap',cut-1520,stopped),('overlay',cut,held)]:
            x=np.pad(horn,(0,max(0,j+len(piano)-len(horn))))
            x[j:j+len(piano)]+=piano;x*=r['scale']
            for name,(v,raw) in gather([x[:len(x)//160*160]],sr,policies=['v1','balanced']).items():
                net=defaults() if name=='v1' else release_settings()
                rows=release(v,raw,sr,len(x),dict(test=net))['test']
                initial=[n for n in rows if abs(n[0]/sr-m['test_on'])<=.06 and n[2]==m['pitch']]
                active=[n for n in rows if n[0]/sr<=m['probe']<n[1]/sr]
                q=counts[name+'-'+kind];q['n']+=1;q['initial']+=bool(initial)
                q['stopped_silent']+=bool(initial and not active)
                q['prior_still']+=bool(initial and initial[0] in active)
    for k,r in counts.items():
        print(k,dict(r))
        if k.startswith('v1-'):
            baseline=prev['results']['bs2']['selected'][k[3:]]
            assert all(baseline[n]==v for n,v in r.items())
    write(D/'recorded.json',counts)
if __name__=='__main__':main()
