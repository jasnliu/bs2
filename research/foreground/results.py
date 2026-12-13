"""Recompute paired song-cluster effects from the saved WJD scores."""
from collections import Counter, defaultdict
import numpy as np
from .panel import D,read,write
from .score import total

def load(split,name):
    return read(D/'scores'/split/(name+'.json'))['rows']

def group(name):
    return [r for s in ('held','later') for r in load(s,name) if r['family']!='guitar']

def compare(rows,baseline):
    rng=np.random.default_rng(62315)
    out={};indices=np.array(sorted({r['song'] for r in rows}))
    ix=rng.integers(len(indices),size=(5000,len(indices)))
    assert {r['key'] for r in rows}=={r['key'] for r in baseline}
    def counts(data):
        d=defaultdict(Counter)
        for r in data:d[r['song']].update(r['counts'])
        return d
    a,b=counts(baseline),counts(rows)
    for measure,den in [('attacks','rests'),('broken','rests'),('touched','rests'),('occupied_s','core_s'),
                        ('returns_ok','rests'),('joint','N'),('extras','N'),('length_ok','N'),('misses','N')]:
        aa,bb,nn=[np.array([d[k][col] for k in indices]) for d,col in ((a,measure),(b,measure),(a,den))]
        diff=bb-aa
        rate=100*diff[ix].sum(1)/nn[ix].sum(1)
        out[measure]=dict(N=len(indices),delta=diff.sum(),delta_per100=100*diff.sum()/nn.sum(),
            lower=int((diff<0).sum()),same=int((diff==0).sum()),higher=int((diff>0).sum()),
            CI_per100=np.percentile(rate,[2.5,97.5]).tolist())
    return out

def summary():
    result={}
    for name in ['v1','balanced','open','clean']:
        rows=group(name)
        subs={k:total([r for r in rows if r['family']==k])for k in sorted({r['family'] for r in rows})}
        for x in (True,False):
            subs['piano' if x else 'unlisted']=total([r for r in rows if r['piano']==x])
        result[name]=dict(total=total(rows),subgroups=subs,songs=len({r['song'] for r in rows}),
                          comparison=compare(rows,group('v1')) if name!='v1' else {})
        print(name,result[name]['songs'],*[round(result[name]['total'].get(k,0),2) for k in
              'N joint length_ok extras misses wrong rests attacks broken touched core_s occupied_s returns_ok handoffs handoff_ok'.split()])
    write(D/'summary.json',result)

if __name__=='__main__':summary()
