"""Shared conditioning features; input frames are strictly trailing window samples."""
import numpy as np
from scipy.fft import rfft
RATE,HOP,W,N=22050,220,1792,4096
P=np.arange(28,100);F=440*2**((P[:,None]-69)/12);HARM=np.arange(1,9)
C=12
def positions(x):
    x=np.clip(x,0,N//2-1.001)
    return x.astype(np.int32),(x-x.astype(int)).astype('f')
K,Q=positions(F*HARM*N/RATE);KL,QL=positions(F*HARM[:4]*2**(-1.5/12)*N/RATE);KR,QR=positions(F*HARM[:4]*2**(1.5/12)*N/RATE)
WIN=np.hanning(W).astype('f')
def features(frames):
    a=abs(rfft(frames*WIN,n=N)).astype('f')
    # Per-frame normalization only; an absolute silence/low level floor is retained.
    s=np.log1p(4.*a/(.035+a.mean(1,keepdims=True)))
    def it(k,q):return s[:,k]*(1-q)+s[:,k+1]*q
    v=it(K,Q)
    return np.concatenate((v/5,(v[:,:,:4]-.5*(it(KL,QL)+it(KR,QR)))/2),axis=-1).astype('f')
class Frames:
    def __init__(self): self.buf=np.zeros(W-HOP,'f')
    def push(self,y):
        self.buf=np.concatenate([self.buf,np.asarray(y,dtype='f')])
        if len(self.buf)<W:return np.empty((0,len(P),C),'f')
        a=np.lib.stride_tricks.sliding_window_view(self.buf,W)[::HOP]
        z=features(a);self.buf=self.buf[len(a)*HOP:].copy()
        return z
def file_features(y):
    f=Frames();return np.concatenate([f.push(y[i:i+HOP*128]) for i in range(0,len(y),HOP*128)])
FAMILY={'as':'sax','bs':'sax','ss':'sax','ts':'sax','ts-c':'sax','tp':'trumpet','cor':'trumpet','tb':'trombone','cl':'clarinet','bcl':'clarinet','g':'guitar'}
FAMILIES=('auto','sax','trumpet','trombone','clarinet','guitar')
def clock(i):
    return ((np.asarray(i)+1)*HOP-W/2)/RATE
