"""Evaluation only: matches times before inspecting either pitch."""
import numpy as np

def match(ref,pred,tolerance=.05,quantizer=None):
    """Sparse ordered matching: maximize pairs, then minimize total |delta|.
    Fenwick tree stores best chains; one reference cannot extend itself.
    The quantizer, when supplied, maps times to hashable rhythmic positions.
    """
    a=np.asarray(ref,dtype=float); b=np.asarray(pred,dtype=float)
    if len(a)>1 and np.any(np.diff(a)<0) or len(b)>1 and np.any(np.diff(b)<0):raise ValueError('Unsorted onset list')
    # chain = (count, negative cumulative error, negative serial) with deterministic ties
    tree=[(0,0.,0)]*(len(b)+1); nodes=[None]
    if quantizer is not None:
        cells={}
        for j,t in enumerate(b):cells.setdefault(quantizer(t),[]).append(j)
    for i,t in enumerate(a):
        if quantizer is None:
            lo,hi=b.searchsorted(t-tolerance-1e-10),b.searchsorted(t+tolerance+1e-10,side='right');js=range(lo,hi)
        else:js=cells.get(quantizer(t),())
        updates=[]
        for j in js:
            k=j;v=(0,0.,0)
            while k:
                v=max(v,tree[k]);k-=k&-k
            nodes.append((i,j,-v[2]));updates.append((j+1,(v[0]+1,v[1]-abs(t-b[j]),1-len(nodes))))
        for k,v in updates:
            while k<len(tree):
                tree[k]=max(tree[k],v);k+=k&-k
    result=[];idx=-max(tree)[2]
    while idx:
        i,j,idx=nodes[idx];result.append((i,j))
    return result[::-1]

def score(ref,pred,intervals,tol=.05):
    """ref records {t,p[,dur]}, p=None means unverified. pred {t,p,ready}."""
    result=dict(reference=0,verified=0,matched=0,pitched_matches=0,joint=0,extras=0,misses=0,octaves=0,
                rest_extras=0,repeat_targets=0,repeat_correct=0, timing_ms=[],latency_ms=[],decision_ms=[],details=[])
    for lo,hi in intervals:
        r=sorted((x for x in ref if lo<=x['t']<hi),key=lambda x:x['t']);e=sorted((x for x in pred if lo<=x['t']<hi),key=lambda x:x['t'])
        pairs=match([x['t'] for x in r],[x['t'] for x in e],tol);ri=dict(pairs);ej={j for _,j in pairs}
        result['reference']+=len(r);result['verified']+=sum(x['p'] is not None for x in r);result['matched']+=len(pairs)
        result['extras']+=len(e)-len(pairs);result['misses']+=len(r)-len(pairs)
        for i,x in enumerate(r):
            j=ri.get(i); repeat=i>0 and x['p'] is not None and r[i-1]['p']==x['p']
            result['repeat_targets']+=repeat
            if j is None:
                result['details'].append({'kind':'miss','t':x['t'],'p':x['p']});continue
            y=e[j]; pp=x['p']; ok=pp is not None and pp==y['p']
            result['pitched_matches']+=pp is not None;result['joint']+=ok;result['repeat_correct']+=bool(repeat and ok)
            result['octaves']+=bool(pp is not None and not ok and abs(pp-y['p'])%12==0)
            result['timing_ms'].append(1000*(y['t']-x['t']))
            result['decision_ms'].append(1000*(y['ready']-x['t']))
            if 'delivered' in y:result['latency_ms'].append(1000*(y['delivered']-x['t']))
            result['details'].append({'kind':'ok' if ok else ('unknown' if pp is None else 'pitch'),'t':x['t'],'p':pp,'prediction':y})
        for j,y in enumerate(e):
            if j not in ej:
                # Conservative diagnostic only: away from annotated sounding spans and boundary uncertainty.
                rest=not any(x['t']-tol<=y['t']<=x['t']+x.get('dur',0)+tol for x in r)
                result['rest_extras']+=rest;result['details'].append({'kind':'extra','rest':rest,**y})
    return result
def sequence_distance(a,b):
    row=np.arange(len(b)+1)
    for t,p in enumerate(a,1):
        nxt=np.zeros(len(b)+1,dtype=int);nxt[0]=t
        for i,q in enumerate(b,1):nxt[i]=min(nxt[i-1]+1,row[i]+1,row[i-1]+(p!=q))
        row=nxt
    return int(row[-1])

def approved_readings(ref,pred,groups,tol=.05):
    """Choose only among human-approved, explicitly bounded alternatives, before regular time-only scoring.
    Group window must cover the whole gesture and be independent of predictions. Prefer fewer local
    timing errors, then lower onset distance, then the original. Never choose by pitch or change pitch labels.
    """
    notes=list(ref);log=[];end=-1.
    for g in sorted(groups,key=lambda g:g['interval'][0]):
        lo,hi=g['interval']
        if lo<end or hi<=lo or not g.get('reviewer') or not g.get('reason'):raise ValueError('unreviewed or overlapping gesture')
        end=hi;orig=sorted([n for n in notes if lo<=n['t']<hi],key=lambda n:n['t'])
        variants=[orig]+g['alternatives'];e=sorted(x['t'] for x in pred if lo<=x['t']<hi);rank=[]
        for i,variant in enumerate(variants):
            if not variant or not all(lo<=x['t']<hi for x in variant):raise ValueError('invalid grouping')
            t=[x['t'] for x in variant];pairs=match(t,e,tol)
            rank.append((len(t)+len(e)-2*len(pairs),sum(abs(t[k]-e[j]) for k,j in pairs),i))
        choice=min(rank)[-1];notes=[n for n in notes if not lo<=n['t']<hi]+variants[choice]
        log.append(dict(interval=[lo,hi],reading=choice,reviewer=g['reviewer'],reason=g['reason'],base_notes=len(orig),selected_notes=len(variants[choice])))
    return sorted(notes,key=lambda x:x['t']),log
