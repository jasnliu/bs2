"""Past-only harmonic/percussive scoring evidence; do not remove unpitched attack evidence."""
import numpy as np
from scipy.ndimage import percentile_filter,maximum_filter1d,uniform_filter1d
from collections import deque
from .engine import PITCH,FREQ
from .role import R
H=np.arange(1,10);fq=FREQ[:,None]*H;k=np.clip(np.rint(fq*4096/R).astype(int),1,2046)
def from_mag(m,past):
 # Persistent narrow spectral peaks are less likely to be a single close drum attack.
 # A nonzero current-frame passthrough keeps the first note usable.
 past.append(m)
 h=np.median(np.stack(past),axis=0);bg=uniform_filter1d(m,31,mode='nearest')
 mask=.24+.76*(h*h+.20*m*m)/(h*h+.20*m*m+1.7*bg*bg+.000001)
 a=m*mask;pk=maximum_filter1d(a,3,mode='nearest')
 # Adjacent semitones can be unresolved for low fundamentals; use several upper partials,
 # without assuming the bass is always the foreground. Normalize within the low register.
 contrast=np.maximum(0,pk-.85*uniform_filter1d(a,25,mode='nearest'))
 ix=k[:28];v=np.sqrt(contrast[ix]);wei=1/np.sqrt(H);s=(v*wei).sum(1)
 s*=.45+.55*np.minimum(1,2.3*(v[:,::2]*wei[::2]).sum(1)/(s+.0001))
 return s/max(.001,s.max())
