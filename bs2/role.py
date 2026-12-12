"""Small causal candidate classifier and spectral features. Training code never imported here."""
from pathlib import Path
from collections import deque
import numpy as np
from scipy import fft
from scipy.special import softmax,expit

R=22050; H=256; W=1536; FFT=4096; P=np.arange(27,101); F0=440.*2**((P-69)/12)
# Keep harmonics and interleaved half-harmonics: octave ghosts and chord fragments
# can share a partial but seldom have the same entire peak and valley pattern.
PART=np.array([.5,1,1.5,2,2.5,3,3.5,4,4.5,5,6,7,8,9,10,12])
TAPER=np.hanning(W).astype('f');SHORT=np.hanning(640).astype('f')
SCALES=2**(np.array([-.28,0,.28])/12)
def table(mult):
    pos=(F0[:,None,None]*PART[None,:,None]*mult[None,None,:])*FFT/R
    pos=np.clip(pos,0,FFT//2-1.01);i=pos.astype(np.int32)
    return i,(pos-i).astype('f')
MID=table(SCALES);SIDE=table(2**(np.array([-1.55,1.55])/12))
def sample(S,t):
    i,f=t
    return S[...,i]*(1-f)+S[...,i+1]*f
def acoustic(frames):
    """Batched trailing windows; every row uses its own past samples only."""
    m=abs(fft.rfft(frames*TAPER,FFT,axis=-1));sm=abs(fft.rfft(frames[:,-640:]*SHORT,FFT,axis=-1))
    # Normalize within the present frame only (broadband noise suppresses harmonic contrast).
    level=np.maximum(.025,m.max(1,keepdims=True));m=np.log1p(160*m/level);sm=np.log1p(310*sm/level)
    center=sample(m,MID).max(-1);side=sample(m,SIDE).mean(-1);sh=sample(sm,MID).max(-1)
    base=np.concatenate([center,center-side,sh[:,:, [1,3,5,7,9,10]]],axis=-1)
    return base.astype('f')
def inputs(base,past):
    """Combine current candidate spectrum with short- and longer-term movement in its partials."""
    inds=[1,3,5,7,9,10,11,12]
    d=base[...,inds]
    ds=[d-p[...,inds] for p in past]
    reg=np.broadcast_to(((P-65)/22).astype('f').reshape((1,)*(base.ndim-2)+(len(P),1)),base.shape[:-1]+(1,))
    return np.concatenate([base,*ds,reg],axis=-1)
def batch_feats(x):
    a=np.lib.stride_tricks.sliding_window_view(np.pad(x,(W-H,0)),W)[::H]
    base=np.concatenate([acoustic(a[i:i+32]) for i in range(0,len(a),32)])
    t=np.arange(len(a));return inputs(base,[base[np.clip(t-d,0,None)] for d in (2,6,14)])
class Learner:
    def __init__(self,path):
        self.model_name=Path(path).name
        with np.load(path,allow_pickle=False) as z:self.w={k:z[k].copy() for k in z}
        self.hist=deque(maxlen=15)
    def features(self,frame):
        base=acoustic(frame[None])[0]
        if not self.hist:self.hist.extend([base]*14)
        self.hist.append(base)
        a=inputs(base,[self.hist[-1-d] for d in (2,6,14)])
        return a,base
    def feed(self,frame):
        a,base=self.features(frame)
        out=self.forward(a)
        return softmax(out[:,:5],axis=1),expit(out[:,5]),base
    def forward(self,a):
        w=self.w
        a=np.maximum(0,((a-w['mean'])/w['std'])@w['A']+w['a'])
        a=np.maximum(0,a@w['B']+w['b']);return a@w['C']+w['c']
