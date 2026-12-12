"""Independent physical pitch evidence. One trailing window; no tuning or instrument roster required."""
from functools import lru_cache
import numpy as np
from scipy import fft
from .role import R,W
WIN=np.hanning(W).astype('f');NFFT=4096
def measure(x):
 # Normalized square difference/autocorrelation per lag, mild pre-emphasis resists a
 # walking bass obscuring an independent upper line. Select the first comparable positive peak.
 z=x[1:]-.78*x[:-1];e=np.r_[0.,np.cumsum(z.astype(float)**2)]
 m=abs(fft.rfft(x*WIN,NFFT))
 if e[-1]/len(z)<1.e-9:return m,None,0.
 ac=fft.irfft(abs(fft.rfft(z,4096))**2,4096);lag=np.arange(6,min(770,len(z)-40))
 nsdf=2*ac[lag]/np.maximum(1.e-12,e[-1]-e[lag]+e[len(z)-lag]);peaks=np.flatnonzero((nsdf[1:-1]>=nsdf[:-2])&(nsdf[1:-1]>nsdf[2:]))+1
 if not len(peaks):return m,None,0.
 v=nsdf[peaks];best=max(v)
 if best<.60:return m,None,best
 k=peaks[np.flatnonzero(v>=max(.60,best*.918))[0]];a,b,c=nsdf[k-1:k+2];adj=np.clip(.5*(a-c)/(a-2*b+c-1.e-15),-.5,.5)
 p=69+12*np.log2((R/(lag[k]+adj))/440)
 return m,float(p),float(b)
@lru_cache(maxsize=300)
def bounds(p):
 h=np.arange(1,13);hz=440*2**((p-69)/12)*h;ok=(hz>=170)&(hz<R*.46);b=hz[ok]*NFFT/R
 return [(max(1,int(np.floor(k*2**(-1.04/12)))),min(NFFT//2-1,int(np.ceil(k*2**(1.04/12)))),k) for k in b]
def fine(m,p):
 # Robustly combine resolved partials; different instruments can contribute individual peaks.
 # Require local peaks, significance above local shoulders and multi-partial agreement.
 reports=[];weight=[];floor=max(.005,m.max()*.012)
 for lo,hi,k in bounds(p):
  if hi-lo<3:continue
  j=lo+int(m[lo:hi+1].argmax())
  if j==lo or j==hi or m[j]<floor:continue
  a,b,c=np.log(np.maximum(1.e-9,m[j-1:j+2]));adj=np.clip(.5*(a-c)/(a-2*b+c-1.e-12),-.5,.5)
  delta=12*np.log2((j+adj)/k)
  if abs(delta)<=.99 and m[j]>1.18*min(m[lo],m[hi]):
   reports.append(delta);weight.append(np.sqrt(m[j]))
 if len(reports)<2:return None
 a=np.asarray(reports);w=np.asarray(weight);support=(abs(a-a[:,None])<.21);i=np.argmax(support@w);ok=support[i]
 if ok.sum()<2 or w[ok].sum()<.58*w.sum():return None
 return float(p+np.average(a[ok],weights=w[ok]))
