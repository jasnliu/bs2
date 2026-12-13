"""Release ablations before freezing the automatic policies; no test songs."""
from collections import defaultdict,Counter
import numpy as np
from .panel import D,write,read,ROOT
from .matrix import release,defaults,Net,gather,blocks,sf
from .score import grade,match,examples

def candidates():
    v1,c=defaults();tuned=Net(D/'fit/offset.npz')
    opts={'base':(v1,c)}
    for n,net in [('old',v1),('new',tuned)]:
        for th in (.25,.42,.60):
            for shift in (-.02,0):
                opts[f'{n}-{th}-{shift}']=(net,dict(c,threshold=th,shift=shift))
    from foreground_v1.runtime import Blend
    for weight in (.25,.50):
        for th in (.32,.4,.48):
            opts[f'blend-{weight}-{th}']=(Blend(v1,tuned,weight),dict(c,threshold=th,shift=-.01))
    return opts

def calibrate():
    opts=candidates();stats=defaultdict(Counter);errors=defaultdict(list)
    prev=''
    for key,s,rr,lo,hi,change in examples('val'):
        if key!=prev:
            z=dict(np.load(D/'calibrate'/(key+'.npz')));sr=int(z['sr'])
            sets=release(z['v'],z['raw'],sr,int(z['size']),opts)

            prev=key
        for name,out in sets.items():
            pred=[(i/sr,j/sr,p,c) for i,j,p,c in out]
            r,_,de,_=grade(rr,pred,lo,hi,change)
            stats[name].update(r);errors[name].extend(de)
            links=match([n['t'] for n in rr],[n[0] for n in pred])
            for i,j in links:
                a,b,p,c=pred[j];t=rr[i]['t'];d=rr[i]['dur']
                if p!=rr[i]['p']:continue
                if d>=.3:
                    stats[name]['holds']+=1;stats[name]['truncated']+=int(b-a<.65*d)
                if i+1<len(rr) and rr[i+1]['t']-t-d<.03:
                    stats[name]['connected']+=1;stats[name]['false_gaps']+=int(rr[i+1]['t']-b>.09)
    for name,r in stats.items():
        r['med_ms']=np.median(errors[name])
        print(name,*[round(r[k],2) for k in 'joint length_ok attacks broken touched occupied_s holds truncated connected false_gaps med_ms'.split()],flush=True)
    write(D/'offsets.json',dict(stats))
if __name__=='__main__':calibrate()
