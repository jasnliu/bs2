"""Score-to-raw-audio concordance audit, never imported by the extractor.
Compare WJD's note activity to independent local spectral energy at its harmonics.
No estimated note events, beat grids or adaptive DTW are used. shift = source minus WJD clip.
"""
import argparse, sqlite3
from math import gcd
import numpy as np
import soundfile as sf
from scipy import signal, fft
from scipy.ndimage import uniform_filter1d
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
DB=ROOT/'data/wjd/raw/wjazzd.db'
P=np.arange(32,101)
def features(y,sr,hop=.01):
    rate=16000; g=gcd(sr,rate)
    y=signal.resample_poly(np.asarray(y).reshape(len(y),-1).mean(axis=1),rate//g,sr//g)
    w=1024; n=4096; h=round(rate*hop)
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(y,(w//2,w//2)),w)[::h]
    fs=440.*2**((P-69)/12)
    out=[]
    for i in range(0,len(frames),512):
        a=abs(fft.rfft(frames[i:i+512]*np.hanning(w),n=n))
        S=np.log1p(20*a/np.maximum(1e-5,np.mean(a,axis=1,keepdims=True)))
        def E(mult):
            x=fs[:,None]*np.arange(1,6)*mult*n/rate
            x=np.clip(x,0,n//2-1.01); k=x.astype(int); q=x-k
            return np.sum((S[:,k]*(1-q)+S[:,k+1]*q)*np.array([1,.85,.7,.6,.5]),axis=2)
        sal=E(1)-.5*(E(2**(-1.65/12))+E(2**(1.65/12)))
        out.append(sal)
    return np.vstack(out)
def loadrefs(c,id):
    return np.array(c.execute('select onset,pitch,duration from melody where melid=? order by onset',(int(id),)).fetchall())
def match(A, ref,step=.01,scales=(1.,), restrict=None,min_coverage=.68):
    # The full shorter side must be represented. Normalize by active reference frames.
    best=(-1e9,0,1,0)
    for scale in scales:
        r=np.zeros((int((ref[:,0]+ref[:,2]).max()*scale/step)+4,len(P)),np.float32)
        for t,p,d in ref:
            p=round(p)-P[0]
            if 0<=p<len(P):
                i=max(0,round(t*scale/step)); j=max(i+1,round((t+d)*scale/step))
                r[i:j,p]=1
        T=len(A); L=len(r); n=fft.next_fast_len(T+L-1)
        ix=np.where(r.any(axis=0))[0]
        def corr(a,b):
            z=(fft.rfft(a,n=n,axis=0)*fft.rfft(b[::-1],n=n,axis=0)).sum(axis=1)
            return fft.irfft(z,n)[:T+L-1]
        weights=np.ones((T,1),np.float32)
        rsum=r.sum(axis=1,keepdims=True)
        count=corr(weights,rsum)
        z=corr(A[:,ix].astype('f'),r[:,ix])/np.maximum(1,count)
        shift=np.arange(len(z))-L+1
        span=np.minimum(T,shift+L)-np.maximum(0,shift)
        valid=(span>=min(T,L)*min_coverage)&(count>=min(T,L)*.30)
        if restrict:valid&=(shift*step>=restrict[0])&(shift*step<=restrict[1])
        z[~valid]=-1e9
        k=np.argmax(z)
        if z[k]>best[0]:best=(float(z[k]),shift[k]*step,scale,int(np.round(count[k])))
    return best
def main():
    ap=argparse.ArgumentParser();ap.add_argument('audio');ap.add_argument('--range',nargs=2,type=float);ap.add_argument('--ids',nargs='+',type=int);ap.add_argument('--instrument');ap.add_argument('--scales',nargs='+',type=float,default=[1.]);ap.add_argument('--restrict',nargs=2,type=float)
    a=ap.parse_args(); y,sr=sf.read(a.audio);y=y[round(a.range[0]*sr):round(a.range[1]*sr)] if a.range else y
    A=features(y,sr,.02); c=sqlite3.connect(DB); scores=[]
    for i,perf,title,inst in c.execute('select melid,performer,title,instrument from solo_info'):
        if a.ids and i not in a.ids or a.instrument and inst!=a.instrument:continue
        scores.append((match(A,loadrefs(c,i),.02,a.scales,a.restrict),i,perf,title))
    for x in sorted(scores,reverse=True)[:5]:print(x)
if __name__=='__main__':main()
