"""Optional external instrument cues. Never reads WJD or needs a roster."""
from dataclasses import asdict
from pathlib import Path
import json,time
import numpy as np,soundfile as sf
from bs2.engine import Engine,Event
from .runtime import StageEngine,Runner,WEIGHTS,Confirmation
from .features import FAMILIES
ROLES=(*FAMILIES,'bass','piano')
CONFIG=Path(__file__).resolve().parents[1]/'models/readyline-v2.json'
def read_cues(path):
    if path is None:return []
    value=json.loads(Path(path).read_text())
    if not isinstance(value,list):raise ValueError('cues must be a list of {t, soloist}')
    last=-1;out=[]
    for r in value:
        t=float(r['t']);role=r['soloist']
        if not np.isfinite(t) or t<0 or t<=last or role not in ROLES:raise ValueError('invalid or unordered soloist cue')
        out.append((t,role));last=t
    return out
class Performance:
    def __init__(self,sr,role='auto',cues=(),path=WEIGHTS,config=None,timing="balanced"):
        self.timing=timing
        if timing not in ("quick","balanced","confirm"):raise ValueError("unknown timing policy")
        self.sr=sr;self.pos=0;self.zero=0;self.i=0;self.role=None
        if role not in ROLES:raise ValueError('invalid soloist family')
        self.cues=[(round(t*sr),v) for t,v in cues];self.config=json.loads(CONFIG.read_text()) if config is None else config
        self.runner=Runner(path) if role in FAMILIES or any(r in FAMILIES for _,r in self.cues) else None
        self.set(role)
    def set(self,r):
        if r==self.role:return
        self.role=r;self.zero=self.pos
        if r in FAMILIES:
            cfg=self.config['auto' if r=='auto' else 'cue'];self.eng=StageEngine(self.sr,r,runner=self.runner,future=4 if self.timing=='quick' else 8,threshold=cfg.get('threshold',.7),transition=cfg.get('transition',False))
            if cfg.get('decoder')=='contour':
                from .contour import Contour
                self.eng.dec=Contour(**cfg['params'])
            if self.timing=='confirm':self.eng.dec=Confirmation(self.eng.dec)
        else:
            # WJD in this snapshot contains no verified bass solo; preserve the legacy full-range
            # path. A piano cue isn't an instruction to mute, or a claim of piano transcription.
            self.eng=Engine(self.sr,'select')
    def feed(self,y):
        y=np.asarray(y,dtype='f');ev=[];n=0
        if not np.isfinite(y).all():raise ValueError('nonfinite samples')
        while n<len(y):
            while self.i<len(self.cues) and self.cues[self.i][0]<=self.pos:
                self.set(self.cues[self.i][1]);self.i+=1
            take=min(len(y)-n,self.cues[self.i][0]-self.pos) if self.i<len(self.cues) else len(y)-n
            off=self.zero/self.sr;ev.extend(Event(e.t+off,e.p,e.ready+off) for e in self.eng.feed(y[n:n+take]))
            self.pos+=take;n+=take
        return ev
def process(path,role='auto',cues=(),block=256,engine_factory=Performance,pace=False,timing="balanced"):
    with sf.SoundFile(path) as f:
        sr=f.samplerate;eng=engine_factory(sr,role,cues,timing=timing);n=0;done=0.;out=[];cpu=0.;t0=time.perf_counter()
        for v in f.blocks(blocksize=block,dtype='float32',always_2d=True):
            n+=len(v);arr=n/sr
            if pace:time.sleep(max(0.,arr+t0-time.perf_counter()))
            start=time.perf_counter();ev=eng.feed(v.mean(1));end=time.perf_counter();dt=end-start;cpu+=dt
            done=end-t0 if pace else max(done,arr)+dt;out.extend(dict(asdict(e),delivered=done) for e in ev)
        return out,dict(sample_rate=sr,frames=n,seconds=n/sr,channels=f.channels,block=block,role=role,cues=list(cues),cpu_seconds=cpu,clock='paced replay' if pace else 'simulated sample arrival, measured queue+compute; no hardware ADC',model='readyline-v2',timing=timing)
