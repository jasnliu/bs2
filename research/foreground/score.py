"""Reference-only scoring. Inputs ordered by time. Never use pitch to match."""
import argparse
from collections import Counter
from functools import lru_cache
import numpy as np
from bs2.score import match
from readyline.features import FAMILY
from .panel import D,write,read,songs,notes

def gaps(rr):
    end=-1
    for i,n in enumerate(rr):
        gap=n['t']-end
        if i and gap>=.150-1e-9:
            yield i,end+.060,n['t']-.060,gap
        end=max(end,n['t']+n['dur'])

@lru_cache(None)
def examples(split):
    out=[]
    for u in songs(split):
        for k,s in enumerate(u['solos']):
            a=u['solos'][k-1] if k else None
            change=bool(a and a['performer']!=s['performer'] and 0<=s['first']-a['end']<=4)
            bound=u['solos'][k+1]['first']-.05 if k+1<len(u['solos']) else np.inf
            lo=max(0,s['first']-.05);hi=min(s['end']+.05,bound)
            rr=notes(s)
            # One output cannot belong to two different players near a change.
            if bound<s['end']+.05:rr=[v for v in rr if v['t']+.05<bound]
            out.append((u['id'],s,rr,lo,hi,change))
    return out

def grade(rr,pred,lo,hi,change=False):
    ev=[v for v in pred if lo<=v[0]<hi]
    pt=np.array([v[0] for v in ev])
    rt=np.array([v['t'] for v in rr])
    links=match(rt,pt)
    good={i for i,j in links if rr[i]['p']==ev[j][2]}
    paired=dict(links)
    d=Counter(N=len(rr),outputs=len(ev),matched=len(links),joint=len(good),
              misses=len(rr)-len(links),extras=len(ev)-len(links),wrong=len(links)-len(good),
              solos=1,first=int(0 in good),first_hit=int(0 in paired))
    dt=[];de=[]
    for i,j in links:
        dt.append((pt[j]-rt[i])*1000)
        if i in good and not ev[j][3]:
            dur=ev[j][1]-pt[j];truth=rr[i]['dur']
            de.append(abs(dur-truth)*1000)
            d['length_ok']+=int(abs(dur-truth)<=.060 or truth/1.5<=dur<=truth*1.5)
    for i in range(1,len(rr)):
        if rr[i]['p']==rr[i-1]['p']:
            d['repeats']+=1;d['repeat_ok']+=int(i in good)
    if change:
        d['handoffs']=1;d['handoff_ok']=d['first'];d['handoff_hit']=d['first_hit']
        d['handoff_wrong']=d['first_hit']-d['first']
        d['handoff_first_extra']=max(0,int(np.count_nonzero(abs(pt-rt[0])<=.05))-d['first_hit'])
        cut=rt[0]+5
        d['start5_N']=int((rt<cut).sum());d['start5_joint']=int(sum(rt[i]<cut for i in good))
        used={j for i,j in links}
        d['start5_extras']=sum(t<cut and j not in used for j,t in enumerate(pt))
    detail=[]
    end=np.array([v[1] for v in pred]);start=np.array([v[0] for v in pred])
    for i,a,b,g in gaps(rr):
        j=int(start.searchsorted(a));k=int(start.searchsorted(b))
        occ=float((np.minimum(end[max(j-1,0):k],b)-np.maximum(start[max(j-1,0):k],a)).clip(0).sum())
        assert occ<=b-a+1e-6
        for prefix in (['short_'] if g<.3-1e-9 else (['','long_'] if g>=1-1e-9 else [''])):
            for name,x in dict(rests=1,core_s=b-a,occupied_s=occ,attacks=k-j,broken=int(k!=j),touched=int(occ>1e-8),
                               returns=int(i in paired),returns_ok=int(i in good),before_ok=int(i-1 in good)).items():
                d[prefix+name]+=x
        detail.append([i,a,b,k-j,occ,int(i in good)])
    return dict(d),dt,de,detail

def total(rows):
    counts=Counter()
    for r in rows:counts.update(r['counts'])
    def quant(k):
        a=[abs(x) for r in rows for x in r[k]]
        return np.percentile(a,[50,95]).tolist() if a else []
    return dict(counts,abs_onset_ms=quant('onset_ms'),abs_duration_ms=quant('duration_ms'))

def run(split,policy,cue=False):
    rows=[]
    for idx,s,rr,lo,hi,c in examples(split):
        role=FAMILY[s['instrument']] if cue else 'auto'
        obj=read(D/'events'/policy/role/(idx+'.json'));sr=obj['sr']
        pred=[(a/sr,b/sr,p,e) for a,b,p,e in obj['notes']]
        m,dt,de,detail=grade(rr,pred,lo,hi,c)
        rows.append(dict(song=idx,key=s['key'],family=FAMILY[s['instrument']],piano=s['piano_credit'],
                         excluded_tail=s['n']-len(rr),counts=m,onset_ms=dt,duration_ms=de,gaps=detail))
    groups={'main':[r for r in rows if r['family']!='guitar']}
    for f in sorted({r['family'] for r in rows}):groups[f]=[r for r in rows if r['family']==f]
    for k in (True,False):groups['credited' if k else 'unlisted']=[r for r in groups['main'] if r['piano']==k]
    summary={k:total(v) for k,v in groups.items() if v}
    dest=D/'scores'/split/(policy+('-cue' if cue else '')+'.json')
    write(dest,dict(summary=summary,rows=rows))
    print(split,policy,cue,summary['main'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split')
    p.add_argument('policies',nargs='+')
    p.add_argument('--cue',action='store_true')
    args=p.parse_args()
    for name in args.policies:run(args.split,name,args.cue)
