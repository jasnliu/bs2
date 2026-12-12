"""One mono stream in, irreversible note-on decisions out. No scorer, beat map or file lookahead."""
from collections import deque
from dataclasses import dataclass
import numpy as np
from scipy import fft, signal
from scipy.ndimage import uniform_filter1d

DEFAULT_PROFILE='select'
RATE=22050
HOP=128
STEP=HOP/RATE
PITCH=np.arange(27,101)   # MIDI 27..100: includes four-string bass E1, not five-string B0
FREQ=440*2**((PITCH-69)/12)
N=len(PITCH)
PROFILES=('peak','comb','voice','slow','net','net-slow','gm','gm-slow','role','role-slow','samba','samba-slow','blend','focus','scene','scene-slow','scene-hybrid','scene-edge','ridge','ridge-tight','ridge-slow','line','line-open','line-slow','stem','stem-open','band','band-stem','band-slow','attack','attack-stem','attack-slow','swift','swift-stem','concert','concert-fast','concert-slow','tuned','tuned-fast','tuned-slow','select','select-fast','select-slow')
@dataclass(frozen=True)
class Event:
    t: float
    p: int
    ready: float

class RateConverter:
    """Causal AA filter + interpolation on an absolute sample grid. No symmetric resampling."""
    def __init__(self,sr,target=RATE):
        if not 8000<=sr<=192000:raise ValueError('supported sample rates: 8000..192000 Hz')
        self.target=target;self.sr=sr;self.in_count=0;self.out_count=0;self.last=0.
        self.sos=signal.butter(6, .92*target/sr,output='sos') if sr>target else None
        self.zi=np.zeros((len(self.sos),2)) if self.sos is not None else None
    def feed(self,a):
        a=np.ascontiguousarray(a,dtype='f')
        if not len(a) or self.sr==self.target:return a
        if self.sos is not None:a,self.zi=signal.sosfilt(self.sos,a,zi=self.zi)
        end=self.in_count+len(a)-1
        stop=end*self.target//self.sr+1
        k=np.arange(self.out_count,stop,dtype=np.int64)*self.sr
        i=k//self.target-self.in_count+1;frac=(k%self.target)/self.target
        x=np.r_[self.last,a]
        out=(1-frac)*x[i]+frac*x[np.minimum(i+1,len(x)-1)]
        self.last=a[-1];self.in_count+=len(a);self.out_count=stop
        return out.astype('f')

class Spectrum:
    def __init__(self):
        self.win=np.hanning(1280).astype('f');nfft=4096;self.nfft=nfft
        h=np.arange(1,10)
        freq=FREQ[None,:,None]*2**(np.array([-.30,0,.30])[:,None,None]/12)*h[None,None,:]
        def table(freq):
            bins=np.clip(freq*nfft/RATE,0,nfft//2-1.001);i=bins.astype(int)
            return i,(bins-i).astype('f')
        self.table=table(freq)
        self.off=[table(freq*(2**(v/12))) for v in (-1.5,1.5)]
        self.hweights=np.array([1,.85,.77,.70,.57,.48,.4,.32,.27],dtype='f')*(freq<.48*RATE)
        self.direct=table(FREQ);self.short=np.hanning(512).astype('f')
        self.level=.005;self.voice=None;self.location=None
    @staticmethod
    def interp(x,t):
        k,q=t;return x[k]*(1-q)+x[k+1]*q
    def step(self,y,profile):
        mag=abs(fft.rfft(y*self.win,self.nfft))
        # Temper bass/drum energy; keep the amplitude ordering of simultaneous partials.
        whiten=mag / np.maximum(.025,uniform_filter1d(mag,65,mode='nearest'))**.52
        spec=np.sqrt(whiten)
        A=self.interp(spec,self.table)
        B=(self.interp(spec,self.off[0])+self.interp(spec,self.off[1]))*.5
        peaks=np.maximum(A-.72*B,0)*self.hweights
        s=peaks.sum(2)
        # A proposed low fundamental supported only by even multiples is often an octave ghost.
        s*=.60+.40*np.minimum(1,2.2*peaks[:,:,::2].sum(2)/(s+1e-5))
        k=s.argmax(0);ind=np.arange(N);timb=peaks[k,ind];s=s[k,ind]
        if profile=='peak':s=self.interp(mag,self.direct)
        energy=s.max();self.level=max(.15,energy,self.level*.995)
        score=s/(.56*self.level+.44*energy+1.e-6)
        tone=np.sum(np.maximum(A[k,ind]-B[k,ind],0)*self.hweights[k,ind],axis=1)/(s+1.e-5)
        if profile=='peak':tone=np.ones_like(s)
        # Short-window evidence for same-pitch reattacks, independent of state switches.
        short=abs(fft.rfft(y[-512:]*self.short,self.nfft))
        env=(self.interp(short,self.table)[1,:,:5]*self.hweights[1,:,:5]).sum(1)
        return score,tone,timb,env,mag.max()

class Path:
    def __init__(self,lag):
        ds=abs(PITCH[:,None]-PITCH[None,:]);self.trans=np.zeros((N+1,N+1),dtype='f')
        self.trans[1:,1:]=-(1.65+.035*np.minimum(ds,24));np.fill_diagonal(self.trans,0.)
        self.trans[0,1:]=-1.1;self.trans[1:,0]=-1.05;self.dp=np.zeros(N+1,'f');self.dp[1:]=-1.
        self.bp=deque(maxlen=lag+1);self.lag=lag
    def step(self,s,rest):
        z=self.dp[:,None]+self.trans;i=np.argmax(z,axis=0)
        self.dp=z[i,np.arange(N+1)]+np.r_[rest,s];self.dp-=max(self.dp)
        self.bp.append(i)
        if len(self.bp)<=self.lag:return None
        j=int(self.dp.argmax())
        for b in list(self.bp)[:0:-1]:j=int(b[j])
        return j-1

class Net:
    """Re-run frozen Spotify ONNX on a window of PAST audio. Do not use its offline decoder."""
    def __init__(self):
        import onnxruntime as ort
        op=ort.SessionOptions();op.intra_op_num_threads=2;op.inter_op_num_threads=1
        self.s=ort.InferenceSession(str(PathlibModel()),op,providers=['CPUExecutionProvider'])
        self.name=self.s.get_inputs()[0].name;self.buf=np.zeros(43844,'f');self.n=0
    def push(self,x):
        self.buf[:-len(x)]=self.buf[len(x):];self.buf[-len(x):]=x;self.n+=len(x)
    def infer(self):
        note,on=self.s.run(['StatefulPartitionedCall:1','StatefulPartitionedCall:2'],{self.name:self.buf[None,:,None]})
        return note[0][:,PITCH-21].copy(),on[0][:,PITCH-21].copy()

def PathlibModel():
    from pathlib import Path
    return Path(__file__).resolve().parents[1]/'models/basic-pitch.onnx'

class Engine:
    def __init__(self,sr,profile=DEFAULT_PROFILE):
        if profile not in PROFILES:raise ValueError(profile)
        self.sr=sr;self.profile=profile;self.conv=RateConverter(sr);self.pending=np.empty(0,'f')
        self.y=np.zeros(1280,'f');self.spec=Spectrum();self.clock=0;self.steps=0
        self.lag=20 if profile=='slow' else (2 if profile=='peak' else 4)
        self.path=Path(self.lag);self.meta=deque(maxlen=self.lag+1);self.state=-1;self.last_on=-10.
        self.hist=deque(maxlen=26);self.timb=None;self.reg=None;self.lastenv=0.;self.peak=0.;self.valley=0.;self.last_s=-1.
        self.role=None;self.scene=None;self.line=None
        if profile in ('gm','gm-slow','role','role-slow','samba','samba-slow','blend','focus','scene','scene-slow','scene-hybrid','scene-edge','ridge','ridge-tight','ridge-slow','line','line-open','line-slow','stem','stem-open','band','band-stem','band-slow','attack','attack-stem','attack-slow','swift','swift-stem','concert','concert-fast','concert-slow','tuned','tuned-fast','tuned-slow','select','select-fast','select-slow'):
            from .role import Learner,W
            self.role=Learner(PathlibModel().with_name('role-gm.npz' if profile.startswith('gm') else ('role-real.npz' if profile.startswith('role') else ('role-stems.npz' if profile.startswith('stem') or profile in ('band-stem','attack-stem','swift-stem') else 'role-samba.npz'))))
            self.ring=np.zeros(W,'f');self.lag=12 if profile.endswith('-slow') else (3 if profile in ('blend','focus') else 2)
            self.path=Path(self.lag);self.meta=deque(maxlen=self.lag+1);self.prior=np.ones(4,'f')/4
            self.atprev=0.;self.atarmed=True
            if profile.startswith('scene'):
                from .scene import Scene
                self.scene=Scene(PathlibModel().with_name('scene.npz'))
                self.lag=12 if profile.endswith('-slow') else 2
                self.path=Path(self.lag);self.meta=deque(maxlen=self.lag+1)
                self.global_attack=0.
            if profile.startswith('ridge'):
                self.lag=11 if profile=='ridge-slow' else 3
                self.path=Path(self.lag);self.meta=deque(maxlen=self.lag+1)
                self.truepitch=None;self.adapt_floor=0.;self.clarity=.0
            if profile.startswith(('line','stem','band','attack','swift','concert','tuned','select')):
                from .line import Line
                self.aux=Learner(PathlibModel().with_name('role-gm.npz'))
                if profile.startswith(('concert','tuned','select')):self.studio=Learner(PathlibModel().with_name('role-stems.npz'))
                mode='line-open' if profile.endswith('-open') else profile
                self.line=Line(11 if profile.endswith('-slow') else (1 if profile.startswith('swift') or profile in ('concert-fast','tuned-fast','select-fast') else 2),mode)
        self.net=Net() if profile.startswith('net') else None;self.netuntil=-1;self.netprev=-1
    def feed(self,a):
        if np.ndim(a)!=1:raise ValueError('one mono channel required')
        x=np.r_[self.pending,self.conv.feed(a)];n=len(x)//HOP*HOP;events=[]
        for i in range(0,n,HOP):
            chunk=x[i:i+HOP];self.y[:-HOP]=self.y[HOP:];self.y[-HOP:]=chunk;self.clock+=HOP;self.steps+=1
            if self.role is not None:
                self.ring[:-HOP]=self.ring[HOP:];self.ring[-HOP:]=chunk
                if self.steps%2==0:events+=self._role()
            elif self.net is not None:
                self.net.push(chunk)
                if self.steps%6==0:events+=self._net()
            else:events+=self._spectral()
        self.pending=x[n:].copy()
        return events
    def _spectral(self):
        now=self.clock/RATE; t=max(0.,now-len(self.y)/RATE/2)
        s,tone,timb,env,peak=self.spec.step(self.y,self.profile)
        self.hist.append((now,env))
        adapt=self.profile in ('voice','slow')
        rest=.56
        if adapt and self.timb is not None:
            v=timb/(np.linalg.norm(timb,axis=1)[:,None]+1e-6)
            similarity=v@self.timb
            s=s*(.65+.39*similarity)
            s+=.065*np.exp(-abs(PITCH-self.reg)/9)
            rest=.58
        if self.profile!='peak':s=s*np.clip(.65+.64*tone,.65,1.18)
        if peak<.045:s*=0
        self.meta.append((t,env,s,timb))
        j=self.path.step(s,rest)
        if j is None:return []
        t,env,s,timb=self.meta[0];old=self.state;self.state=j
        if j<0:return []
        onset=None
        if j!=old:
            onset=t
            # Focus on the selected partials and refine within audio that has already arrived.
            if self.profile!='peak':
                h=[(q-.5*512/RATE,e[j]) for q,e in self.hist if t-.045<=q-.5*512/RATE<=t+.018]
                if len(h)>=3:
                    times,amp=map(np.asarray,zip(*h));k=np.argmax(np.diff(amp))
                    if amp[k+1]-amp[k]>.15*(amp.max()+.05):onset=max(0.,times[k]-.004)
            self.peak=self.valley=float(env[j]);self.last_s=t
        else:
            amp=float(env[j]);self.peak=max(amp,self.peak*.994)
            if amp<self.valley or self.last_s==t:self.valley=amp
            if self.profile!='peak' and t-self.last_on>.058 and self.valley<.63*self.peak and amp>max(.12,.88*self.peak,1.6*self.valley):
                onset=max(0,t-.004);self.peak=self.valley=amp
            if amp>=.85*self.peak:self.valley=amp
        if adapt and s[j]>=.66:
            v=timb[j]/(np.linalg.norm(timb[j])+1e-6)
            self.timb=v if self.timb is None else .973*self.timb+.027*v
            self.timb=self.timb/(np.linalg.norm(self.timb)+1e-6)
            self.reg=PITCH[j] if self.reg is None else .976*self.reg+.024*PITCH[j]
        if onset is not None and onset>self.last_on+.023:
            self.last_on=onset;return [Event(float(onset),int(PITCH[j]),now)]
        return []
    def _role(self):
        from .role import W
        now=self.clock/RATE;t=now-W/(2*RATE)
        if self.line is not None:return self.line.step(self,t,now)
        if self.scene is not None:return self._scene_frame(t,now)
        if self.profile.startswith('ridge'):return self._ridge(t,now)
        probs,at,base=self.role.feed(self.ring);typ=probs[:,1:]
        weights=.65+.35*self.prior/max(self.prior)
        lead=typ@weights
        sal=np.log(np.maximum(.001,lead));rest=np.log(.30)
        if self.profile in ('blend','focus'):
            # A short-time source prior, not an instrument roster. Forget stale identities.
            score,tone,timb,env,amp=self.spec.step(self.y,'voice')
            color=timb/(np.linalg.norm(timb,axis=1)[:,None]+1e-6)
            agree=1. if self.timb is None else np.clip(color@self.timb,.05,1.)
            sal+=.80*np.log(np.maximum(.03,score*np.clip(.65+.64*tone,.65,1.18)))+.38*np.log(agree)
            rest=np.log(.30 if self.profile=='blend' else .46)
            jj=int(np.argmax(sal))
            if sal[jj]>rest+.20:
                decay=.96 if self.timb is not None and color[jj]@self.timb>.55 else .88
                self.timb=color[jj] if self.timb is None else decay*self.timb+(1-decay)*color[jj]
                self.timb/=np.linalg.norm(self.timb)+1e-6
        if abs(self.ring).max()<.00025:sal[:]=-10.
        self.meta.append((t,at,lead,typ,base))
        j=self.path.step(sal,rest)
        if j is None:return []
        t,at,lead,typ,base=self.meta[0];old=self.state;self.state=j
        self.prior=self.prior*.997+.003*.25
        if j<0:self.atprev=0.;self.atarmed=True;return []
        if lead[j]>.45:
            v=typ[j]/max(.001,sum(typ[j]));self.prior=.96*self.prior+.04*v
        t=max(0.,t);onset=None
        if old!=j:
            onset=t;self.atarmed=False
        elif at[j]<.30:self.atarmed=True
        elif self.atarmed and at[j]>.59 and at[j]>self.atprev and t-self.last_on>.050:
            onset=t;self.atarmed=False
        self.atprev=at[j]
        if onset is not None and onset>self.last_on+.022:
            self.last_on=onset;return [Event(onset,int(PITCH[j]),now)]
        return []
    def _ridge(self,t,now):
        from .ridge import measure,fine
        pr,at,base=self.role.feed(self.ring);typ=pr[:,1:]
        lead=typ@(.64+.36*self.prior/max(self.prior))
        v,tone,timb,env,peak=self.spec.step(self.y,'voice')
        color=timb/(np.linalg.norm(timb,axis=1)[:,None]+1.e-6)
        sim=1. if self.timb is None else np.clip(color@self.timb,.05,1.)
        q=np.log(np.maximum(.001,lead))+.80*np.log(np.maximum(.03,v*np.clip(.65+.64*tone,.65,1.18)))+.38*np.log(sim)
        rest=np.log(.40 if self.profile=='ridge-tight' else .34)
        m,pure,clarity=measure(self.ring)
        self.clarity=.86*self.clarity+.14*max(0.,clarity)
        if pure is not None and 19.5<pure<108.5:
            # A coherent isolated line is positive evidence even when a classifier trained
            # on ensembles dislikes its instrument. Do not blindly follow a low frequency.
            i=int(np.clip(round(pure)-PITCH[0],0,N-1))
            u=np.clip((clarity-.70)/.24,0,1)*np.clip((self.clarity-.44)/.31,0,1)
            q[i]=max(q[i],rest-.48+1.72*u)
        if peak<.05:q[:]=-20.
        j0=int(q.argmax())
        if q[j0]>rest+.22:
            self.timb=color[j0] if self.timb is None else .96*self.timb+.04*color[j0];self.timb/=np.linalg.norm(self.timb)+1e-6
            weights=typ[j0];self.prior=.965*self.prior+.035*weights/max(.001,sum(weights))
        else:self.prior=.997*self.prior+.003*.25
        self.meta.append((max(0.,t),at,env,m,pure,clarity,q));j=self.path.step(q,rest)
        if j is None:return []
        t,at,env,m,pure,clarity,q=self.meta[0];old=self.state;self.state=j
        if j<0:self.truepitch=None;self.atarmed=True;return []
        coarse=int(PITCH[j]);a=[]
        for _,_,_,mag,p,clar,sal in list(self.meta)[:3]:
            if p is not None and clar>.84 and (abs(coarse-p)<1.1 or j in (0,N-1) and abs(coarse-p)<9):
                a.extend([p,p])
            else:
                f=fine(mag,coarse)
                if f is not None:a.append(f)
        cont=float(np.median(a)) if a else coarse
        pitch=int(np.clip(np.floor(cont+.5),0,127))
        if self.truepitch is not None and abs(cont-self.truepitch)<.57:pitch=self.truepitch
        amp=float(env[j]);attack=False
        if pitch!=self.truepitch:
            attack=True;self.atarmed=False;self.peak=self.valley=amp
        else:
            self.peak=max(amp,self.peak*.985);self.valley=min(self.valley,amp)
            if at[j]<.26:self.atarmed=True
            if t-self.last_on>.055 and (self.atarmed and at[j]>.61 and at[j]>self.atprev or
                    self.valley<.46*self.peak and amp>max(.13,.82*self.peak,1.8*self.valley)):
                attack=True;self.atarmed=False;self.peak=self.valley=amp
            elif amp>.87*self.peak:self.valley=amp
        self.atprev=at[j];self.truepitch=pitch
        if attack and t-self.last_on>.032:
            self.last_on=t;return [Event(t,pitch,now)]
        return []
    def _scene_frame(self,t,now):
        from scipy.special import expit,logsumexp
        f,base=self.role.features(self.ring);q,act=self.scene.forward(f[None],self.role.w)[0].T
        if self.profile in ('scene-hybrid','scene-edge'):
            spec,tone,*_=self.spec.step(self.y,'voice')
            q=q+.7*np.log(np.maximum(.05,spec*np.clip(.65+.64*tone,.65,1.18)))
        silence=abs(self.ring).max()<.00025
        if silence:q=np.full_like(q,-24.)
        # State scores against the separately learned scene rest (fixed zero during training).
        rest=-.35;at=expit(act);self.meta.append((max(0.,t),q,at))
        j=self.path.step(q*.55,rest*.55)
        if j is None:return []
        t,q,at=self.meta[0];state=j;old=self.state;self.state=j;fallback=False
        # When the onset evidence is unambiguous but several pitches compete, commit
        # the most plausible one rather than waiting for the next note to decide.
        k=int(np.argmax(q+np.log(np.maximum(.001,at))))
        onset_strength=float(at[k]*expit(logsumexp(q)-rest))
        if self.profile=='scene-edge' and j<0 and onset_strength>.78 and self.global_attack<=.72 and t-self.last_on>.065:
            j=k;fallback=True
        self.global_attack=onset_strength
        if j<0:self.atarmed=True;self.atprev=0.;return []
        onset=None
        if j!=old or fallback:onset=t;self.atarmed=False
        elif at[j]<.31:self.atarmed=True
        elif self.atarmed and at[j]>.62 and at[j]>self.atprev and t-self.last_on>.050:
            onset=t;self.atarmed=False
        self.atprev=at[j]
        if onset is not None and onset>self.last_on+.025:
            self.last_on=onset;return [Event(onset,int(PITCH[j]),now)]
        return []
    def _net(self):
        n,o=self.net.infer(); lag=12 if self.profile=='net-slow' else 3
        now=self.clock/RATE;start=now-43844/RATE
        events=[]
        # Sliding window advances exactly 3 network frames (3*256 samples).
        for fi in range(172-lag-3,172-lag):
            t=start+fi*256/RATE
            if t<0:continue
            v=n[fi].copy()
            if self.reg is not None:v*=.82+.18*np.exp(-abs(PITCH-self.reg)/12.)
            j=int(v.argmax()); conf=v[j]
            if conf<.23:j=-1
            attack=False
            if j>=0:
                attack=self.state!=j or (t-self.last_on>.072 and o[fi,j]>.43 and
                     o[fi,j]>=o[max(0,fi-1),j] and o[fi,j]>o[min(171,fi+1),j])
                self.reg=PITCH[j] if self.reg is None else .95*self.reg+.05*PITCH[j]
            self.state=j
            if attack and t-self.last_on>.024:
                self.last_on=t;events.append(Event(t,int(PITCH[j]),now))
        return events
