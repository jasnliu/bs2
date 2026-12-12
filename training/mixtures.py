"""Generate bounded-memory training examples from independent instrument samples; no evaluation files."""
import argparse,sys
from pathlib import Path
from collections import defaultdict
import numpy as np
from scipy import signal
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from bs2.role import R,H,W,P,batch_feats
D=ROOT/'data/train/derived'
class Bank:
    def __init__(self,real=False):
        self.tables=[];self.ids=defaultdict(list)
        for j,mode in enumerate(['gm','real'] if real else ['gm']):
            self.tables.append(np.load(D/f'{mode}_samples.npy',mmap_mode='r'))
            for i,(g,p) in enumerate(np.load(D/f'{mode}_keys.npy')):self.ids[int(g),int(p)].append((j,i))
        self.ranges={g:sorted(p for gg,p in self.ids if gg==g) for g in sorted(set(g for g,p in self.ids))}
    def tone(self,rg,pg,p,d,semitones=0.,scoop=0.):
        pitches=self.ranges[pg];key=p if (pg,p) in self.ids else min(pitches,key=lambda q:abs(q-p))
        entries=self.ids[pg,key];table,i=entries[rg.integers(len(entries))];src=self.tables[table][i]
        t=np.arange(max(32,int(d*R)))/R
        # Small attack scoops, vibrato and different transfers; no MIDI annotations are taken from real songs.
        vibr=rg.uniform(0,.14) if pg!=128 else 0
        phase=np.cumsum(2**((p-key+semitones+scoop*np.exp(-t/.026)+vibr*np.sin(2*np.pi*rg.uniform(4.2,7)*t))/12))-1
        phase=np.maximum(0,phase)
        if phase[-1]>=len(src)-1:
            phase=np.where(phase<len(src)-1,phase,len(src)*.55+(phase-len(src))%int(len(src)*.43))
        ix=phase.astype(int);q=phase-ix
        x=(src[ix].astype('f')*(1-q)+src[np.minimum(ix+1,len(src)-1)].astype('f')*q)
        x*=np.minimum(1,(t+.0001)/.002)*np.minimum(1,(d-t)/min(.035,d/3))
        return x
def synth(rg,b,sec=5.2):
    n=int(R*sec);y=np.zeros(n,'f');target=np.full(1+n//H,-1,int);at=np.zeros_like(target);groups=np.zeros_like(target)
    beat=rg.uniform(.24,.64);key=rg.integers(0,12);scale=np.array([0,2,3,5,7,9,10]);kind=rg.choice([1,2,3,4],p=[.54,.24,.17,.05])
    ins={1:[56,57,59,60,64,65,66,67,68,69,70,71,73],2:[24,25,26,27,28],3:[32,33,34,35],4:[40,41]}
    real={1:[200,201,202,203,204,205,206,207,212],3:[211],4:[208,209,210]}
    if kind in real and 200 in b.ranges and rg.random()<.70:ins[kind]=[g for g in real[kind] if g in b.ranges]
    pg=int(rg.choice(ins[kind])); leadcenter={1:67,2:62,3:44,4:65}[kind]+rg.integers(-5,6)
    levels=10**(rg.uniform(-7,2,size=4)/20);detune=rg.uniform(-.42,.42)
    def add(t,pg,p,d,gain,scoop=0.,tune=0.):
        start=max(0,int(t*R));nn=min(n-start,int(d*R))
        if nn<32:return
        x=b.tone(rg,pg,p,d,detune+tune,scoop)[:nn]
        y[start:start+nn]+=gain*x
    # Piano / guitar chords, walking bass and sampled kit with independent dynamics.
    CP=int(rg.choice([0,0,1,4,5,11,16,24,26]));BP=int(rg.choice([32,33,34,35]))
    for i,t in enumerate(np.arange(rg.uniform(0,.16),sec,beat)):
        root=key+[0,5,7,2][i//4%4]
        if kind!=3 or rg.random()<.24:
            p=int(35+(root+int(rg.choice([0,4,7,9]))-35)%12)
            add(t,BP,p,beat*rg.uniform(.55,1.05),levels[0]*rg.uniform(.4,1))
        if rg.random()<.64:
            t0=t+rg.choice([0,0,.64])*beat
            for j,h in enumerate(rg.choice([[0,4,7],[0,3,7],[3,7,10],[0,5,10]])):
                p=int(47+(root-47)%12+h+rg.choice([0,0,0,12]))
                add(t0+j*rg.uniform(0,.013),CP,p,beat*rg.uniform(.32,1.3),levels[1]*rg.uniform(.22,.75))
        if rg.random()<.89:
            for perc,dt in [(int(rg.choice([42,44,46,51,53])),0),(36 if i%2==0 else 38,0),(51,.64*beat)]:
                if rg.random()<.76:add(t+dt,128,perc,rg.uniform(.06,.44),levels[2]*rg.uniform(.12,1.3))
    # Occasionally a horn counterline, or single piano interjections, as harder negatives.
    if rg.random()<.34:
        other=int(rg.choice([0,1,57,65,68,71]));t=rg.uniform(.3,1.0)
        while t<sec:
            add(t,other,int(rg.integers(50,79)),rg.uniform(.1,.4),rg.uniform(.12,.7));t+=rg.uniform(.26,1.5)
    # Walking notes and repeated-note groups, rests *within* the solo, chromatic pickups and jumps.
    i=int(rg.integers(2,7));t=rg.choice([0.,.04,rg.uniform(.08,.9)])
    while t<sec-.04:
        d=beat*rg.choice([.28,.36,.50,.64,1.,1.,1.4,2.]);gate=rg.uniform(.62,.99)
        if rg.random()<.18:d+=rg.uniform(.04,.18)
        p=int(np.clip(leadcenter+scale[i%7]+12*(i//7)-6+rg.choice([0,0,0,1,-1]),29,94))
        if len(b.ranges[pg])<65:p=int(np.clip(p,min(b.ranges[pg]),max(b.ranges[pg])))
        if rg.random()<.86:
            add(t,pg,p,d*gate,levels[3]*rg.uniform(.55,1.3),rg.uniform(-1.6,.5) if rg.random()<.18 else 0,rg.uniform(-.12,.12))
            # Frame centered on 768 / R samples before the right edge; physical sound starts at t.
            j=max(0,round((t*R+W/2)/H)-1);l=min(len(at),round(((t+d*gate)*R+W/2)/H)-1)
            if j<l:target[j:l]=p-P[0];groups[j:l]=kind;at[j:min(l,j+2)]=1
        t+=d
        if rg.random()<.18:t+=beat*rg.uniform(.5,2.2)
        i=int(np.clip(i+rg.choice([-5,-3,-2,-1,-1,0,0,1,1,2,3,5]),-7,14))
    # Reverb, room coloration, vintage transfers, noise and input gain.
    if rg.random()<.72:
        original=y.copy()
        for _ in range(rg.integers(1,5)):
            j=rg.integers(90,1800);y[j:]+=original[:-j]*rg.uniform(-.22,.29)
    if rg.random()<.65:y=signal.sosfilt(signal.butter(2,rg.uniform(1900,9200),fs=R,output='sos'),y).astype('f')
    if rg.random()<.6:y=signal.sosfilt(signal.butter(2,rg.uniform(45,340),'high',fs=R,output='sos'),y).astype('f')
    y+=rg.normal(0,rg.uniform(.0002,.026)*max(.1,y.std()),len(y)).astype('f')
    y*=rg.uniform(.22,.9)/max(.01,np.max(abs(y)))
    return y,target,groups,at
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--real',action='store_true');ap.add_argument('--seed',type=int,default=840);ap.add_argument('--count',type=int,default=400);ap.add_argument('--name',required=True)
    a=ap.parse_args();b=Bank(a.real);rg=np.random.default_rng(a.seed);X=[];Y=[]
    path=D/a.name;path.mkdir(exist_ok=False)
    for song in range(a.count):
        y,t,g,att=synth(rg,b);f=batch_feats(y);T=len(f);t=t[:T];g=g[:T];att=att[:T]
        # Stratified negative sampling is independent of learned predictions. Include confusable nearby notes.
        strength=(f[:,:,17]+f[:,:,19]+.7*f[:,:,21]+.5*f[:,:,23])
        sel=rg.choice(T,size=min(150,T),replace=False);tt=[];pp=[]
        for row in sel:
            peak=np.argpartition(strength[row],-7)[-7:];pitch=t[row];extra=([pitch,pitch-1,pitch+1,pitch-12,pitch+12] if pitch>=0 else [])
            idx=np.unique(np.clip(np.r_[peak,rg.integers(len(P),size=3),np.array(extra,dtype=int)],0,len(P)-1))
            tt.extend([row]*len(idx));pp.extend(idx)
        tt=np.array(tt);pp=np.array(pp);yes=(pp==t[tt]);typ=np.where(yes,g[tt],0);ons=np.where(yes,att[tt],0)
        X.append(f[tt,pp].astype('float16'));Y.append(np.stack([typ,ons],axis=-1).astype('uint8'))
        if len(X)>=25 or song+1==a.count:
            np.savez(path/f'{song:05d}.npz',x=np.concatenate(X),y=np.concatenate(Y));X.clear();Y.clear()
            print(a.name,song+1,flush=True)
if __name__=='__main__':main()
