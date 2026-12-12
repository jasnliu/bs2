"""Geometry-only reference clock: score-vs-mixed-audio spectrogram, no bs2 predictions.
Six separate local offset searches. Fit an affine clock on four; two are held out for verification."""
import argparse,json,sqlite3,math,time
from pathlib import Path
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import numpy as np, soundfile as sf
from scipy import signal,fft
from snapshot import DATA,DB,stat
H=.01;RATE=12000;P=np.arange(29,101);F=440*2**((P-69)/12);N=2048;W=768;HOP=int(H*RATE)
def spec(y,sr):
    g=math.gcd(sr,RATE);y=signal.resample_poly(y,RATE//g,sr//g)
    frames=np.lib.stride_tricks.sliding_window_view(np.pad(y,W//2),W)[::HOP]
    a=abs(fft.rfft(frames*np.hanning(W).astype('f'),n=N)).astype('f')
    a=np.log1p(a*15/np.maximum(.02,a.mean(1,keepdims=True)))
    def harmonic(cents):
        x=F[:,None]*np.arange(1,5)*(2**(cents/1200))*N/RATE
        k=np.clip(x.astype(int),0,N//2-1);frac=np.clip(x-k,0,1).astype('f')
        return ((a[:,k]*(1-frac)+a[:,k+1]*frac)*np.array([1,.85,.55,.38],dtype='f')).sum(2)
    s=harmonic(0)-.5*(harmonic(-152)+harmonic(152))
    s-=s.mean(1,keepdims=True);s-=s.mean(0,keepdims=True)
    return s,a
def read(f,start,end):
    sr=f.samplerate;i=max(0,round(start*sr));j=min(len(f),round(end*sr))
    if j<=i:return None,0
    f.seek(i);return f.read(j-i,dtype='float32',always_2d=True).mean(1),i/sr
def anchor(f,ref,center,radius,approx):
    R=8.;notes=ref[(ref[:,0]>=center-radius)&(ref[:,0]<center+radius)]
    notes=notes[(notes[:,1]>=P[0])&(notes[:,1]<=P[-1])]
    if len(notes)<4:return None
    y,org=read(f,approx+center-radius-R-.4,approx+center+radius+R+2)
    if y is None or len(y)<.5*f.samplerate:return None
    s,a=spec(y,f.samplerate);c=np.vstack([np.zeros((1,len(P)),'f'),np.cumsum(s,axis=0)])
    t,p,d=notes.T;pi=np.floor(p+.5).astype(int)-P[0];ds=np.maximum(3,np.round(np.minimum(d,.80)/H).astype(int));ts=np.rint((t+approx-org)/H).astype(int)
    lags=np.arange(-round(R/H),round(R/H)+1);ix=lags[:,None]+ts;valid=((ix.min(1)>=0)&((ix+ds).max(1)<len(s)))
    ix=ix.clip(0,len(s)-1);end=(ix+ds).clip(0,len(s));length=np.maximum(1,end-ix);ons=c[end,pi]-c[ix,pi]
    # Contrast against the same pitch immediately outside each labeled note and the local ensemble bed.
    fore=np.maximum(ix-5,0);after=np.minimum(end+5,len(s))
    sc=(ons/length-.19*((c[ix,pi]-c[fore,pi])/np.maximum(1,ix-fore)+(c[after,pi]-c[end,pi])/np.maximum(1,after-end))).mean(1)
    sc[~valid]=-np.inf
    if not np.any(valid):return None
    k=sc.argmax();exclude=(np.abs(lags-lags[k])>28)&valid
    if exclude.sum()<10:return None
    med=np.median(sc[exclude]);mad=max(.07,1.4826*np.median(abs(sc[exclude]-med)))
    # Check pitch transfer independently, using short stable interiors and weighted high partials.
    cents=np.arange(-120,121,10);curves=[]
    for t0,p0,d0 in notes:
        if d0<.075:continue
        j=int(round((t0+approx+lags[k]*H+min(.08,.45*d0)-org)/H))
        if not 0<=j<len(a):continue
        sp=a[max(j-1,0):j+2].mean(0);base=440*2**((p0-69)/12)
        harmon=np.arange(2,9);x=base*harmon[:,None]*2**(cents[None,:]/1200)*N/RATE
        ok=x[:,-1]<N//2-1
        if not ok.any():continue
        e=np.average(np.interp(x[ok],np.arange(len(sp)),sp),axis=0,weights=1/np.sqrt(harmon[ok]))
        curves.append((e-e.mean())/(e.std()+.15))
    return dict(t=float(np.mean(t)),shift=float(approx+lags[k]*H),z=float((sc[k]-med)/mad),margin=float((sc[k]-max(sc[exclude]))/mad),n=len(notes),pitch_curve=np.mean(curves,axis=0).round(3).tolist() if curves else None)
def affine(anchors,dur):
    # Do not use verification landmarks to refine the clock.
    train=[anchors[i] for i in (0,2,3,5) if anchors[i] and anchors[i]['z']>=2.5 and anchors[i]['margin']>=.20]
    if len(train)<3:return None
    best=None
    for i,a in enumerate(train):
        for b in train[i+1:]:
            if abs(a['t']-b['t'])<.2*dur:continue
            slope=(a['shift']-b['shift'])/(a['t']-b['t']);bias=a['shift']-slope*a['t']
            if abs(slope)>.055:continue
            good=[r for r in train if abs(r['shift']-(bias+slope*r['t']))<=.045]
            if len(good)<3:continue
            rank=(len(good),-sum(abs(r['shift']-bias-slope*r['t']) for r in good))
            if best is None or rank>best[0]:best=(rank,good)
    if best is None:return None
    u=best[1];s,b=np.polyfit([r['t'] for r in u],[r['shift'] for r in u],1)
    return float(s+1),float(b)
def process(arg):
    file,r=arg;ref=np.array(sqlite3.connect(f'file:{DB}?mode=ro',uri=True).execute('select onset,pitch,duration from melody where melid=? order by onset',(r['melid'],)).fetchall())
    start,end=ref[0,0],ref[-1,0]+ref[-1,2];dur=end-start
    # Published JazzTube offsets are approx. solo excerpt zero (0.2s grid), NOT an onset annotation.
    guesses=[r['jt'],r['solostart_sec']];guesses=[float(x) for x in guesses if x is not None]
    if not guesses:return dict(**r,audit='no metadata clock')
    with sf.SoundFile(file['path']) as f:
        if stat(Path(file['path']))!=file['stat']:raise ValueError('snapshot changed: '+file['path'])
        for k,approx in enumerate(guesses):
            if k and abs(approx-guesses[0])<4:continue
            radius=min(6.,dur*.07)
            aa=[anchor(f,ref,start+dur*q,radius,approx) for q in (.072,.235,.405,.60,.77,.926)]
            fit=affine(aa,dur);out=dict(**r,audit='insufficient independent timing evidence',anchors=aa,guess=approx)
            if not fit:continue
            scale,shift=fit;ok=[bool(a and a['z']>=2.5 and a['margin']>=.20 and abs(a['shift']-shift-(scale-1)*a['t'])<=.036) for a in aa]
            out.update(scale=scale,shift=shift,consistent=ok)
            if not (sum(ok)>=5 and ok[0] and ok[1] and ok[4] and ok[5]):continue
            curves=[a['pitch_curve'] for a,v in zip(aa,ok) if v and a.get('pitch_curve')];cents=10*(np.argmax(np.mean(curves,axis=0))-12) if curves else 999
            out.update(audit='accepted' if abs(cents)<=50 and abs(1200*np.log2(scale))<=50 else 'onset only: pitch transfer uncertain',transfer_cents=int(cents));return out
    return out
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--snapshot',type=Path,default=DATA/'snapshot.json');ap.add_argument('--output',type=Path,default=DATA/'audit.jsonl');ap.add_argument('--workers',type=int,default=2);a=ap.parse_args();snap=json.loads(a.snapshot.read_text());files={f['vid']:f for f in snap['files']}
    args=[(files[r['vid']],r) for r in snap['candidates'] if r['status']=='candidate']
    with a.output.open('x') as out,ProcessPoolExecutor(a.workers) as ex:
        cnt=Counter()
        for j,res in enumerate(ex.map(process,args,chunksize=1)):
            out.write(json.dumps(res)+'\n');out.flush();cnt[res['audit']]+=1
            if j%20==0:print(j+1,cnt,flush=True)
    print(cnt)
if __name__=='__main__':main()
