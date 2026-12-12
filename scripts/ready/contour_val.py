import csv,json,sys,argparse
import numpy as np
from collections import defaultdict
from snapshot import ROOT,DATA
sys.path.insert(0,str(ROOT));from readyline.runtime import probabilities
from readyline.features import FAMILY,P,clock
from bs2.score import match
# Vectorize the same finite-window features as the streaming contour decoder.
def events(z,gate,repeat,prom,hold):
    f,o=probabilities(z);i=np.arange(11,len(f));v=sum(f[i-k] for k in range(hold))/hold;p=v.argmax(1)
    stable=(v[np.arange(len(i)),p]>=gate)
    for k in range(hold):stable&=f[i-k,p]>=gate*.6
    vv=np.stack([o[i+k,p] for k in range(-8,0)],axis=1);pos=vv.argmax(1)
    use=(vv.max(1)>.35)&(vv.max(1)-vv.min(1)>.10)
    ix=i-hold+2;still=np.ones(len(i),bool)
    for k in range(-hold,-9,-1):
        still&=f[i+k+1,p]>.25
        ix[still]-=1
    # deque[-hold] is absolute i-hold+1; if it already fails, decoder picks i-hold+2.
    ix=np.where(use,i-8+pos,ix);rep=(o[i-3,p]>=repeat)&(o[i-3,p]-np.minimum.reduce([o[i+k,p] for k in (-9,-7,-5)])>=prom)
    for k in (-6,-5,-4):rep&=o[i-3,p]>o[i+k,p]
    for k in (-2,-1,0):rep&=o[i-3,p]>=o[i+k,p]
    state=-1;sil=0;last=-10.;lastp=-1;em=[]
    for j in range(len(i)):
        if not stable[j]:
            sil+=1
            if sil>=3:state=-1
            continue
        sil=0;q=p[j]
        if q!=state:state=q;tx=ix[j]
        elif rep[j]:tx=i[j]-3
        else:continue
        t=float(clock(tx))
        if t<0 or t-last<(.070 if lastp==q else .04):continue
        last=t;lastp=q
        em.append((t,int(P[q]),int(i[j])))
    return em
def quick(notes,ev,iv):
    l,h=iv[0];e=[(t,p) for t,p,_ in ev if l<=t<h];rr=[(n['t'],n['p']) for n in notes if l<=n['t']<h]
    m=match([t for t,p in rr],[t for t,p in e]);return np.array([sum(rr[i][1]==e[j][1] for i,j in m),len(rr),len(e)-len(m),len(e)])
def main():
    ap=argparse.ArgumentParser();ap.add_argument('dir');a=ap.parse_args();d=ROOT/'runs'/a.dir;agg=defaultdict(lambda:np.zeros(4,'i8'))
    for r in csv.DictReader((DATA/'manifest.csv').open()):
        if r['split']!='val' or r['status']!='accepted':continue
        ref=json.loads((ROOT/r['reference']).read_text())
        for cue in ('auto',FAMILY[r['instrument']]):
            z=np.load(d/(r['key']+'-'+cue+'.npy')).astype('f')
            for gate,rep,prom,hold in [(g,b,.12,h) for g in (.20,.35,.50) for b in (.57,.70,.82) for h in (3,5)]:
                e=events(z,gate,rep,prom,hold);k=f'{"auto" if cue=="auto" else "cue"}:{gate}:{rep}:{prom}:{hold}';agg[k]+=quick(ref['notes'],e,ref['intervals'])
    report={k:dict(joint=int(j),ref=int(n),extras=int(e),emitted=int(p),exact_f1=round(2*j/(n+p),5)) for k,(j,n,e,p) in agg.items()};(d/'contour.json').write_text(json.dumps(report,indent=1)+'\n');print(sorted(report.items(),key=lambda kv:-kv[1]['exact_f1'])[:4])
if __name__=='__main__':main()
