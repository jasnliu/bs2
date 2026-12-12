"""Opt-in streaming engine for an installed base. Does not change or retrain the base reader."""
import json
from pathlib import Path
from bs2.engine import Event
from .decision import *
from .boundaries import BoundaryContext
ROOT=Path(__file__).resolve().parents[1];PKG=Path(__file__).resolve().parent
def settings(preset):
    m=json.loads((PKG/'presets.json').read_text())
    if preset not in m['presets']:raise ValueError('unknown preset: '+preset+'; available: '+', '.join(m['presets']))
    return m['base'],m['presets'][preset]
class Engine:
    def __init__(self,sr,cfg,role='auto'):
        b,c=cfg['base'],cfg['cfg'];self.b=b;self.sr=sr
        if b=='bs2':self.ob=Observer(sr,role)
        elif b=='bs4':
            from bs4.engine import Wave
            from bs4.attack import shift
            self.ob=Observer(sr,role,ROOT/'data/weights/fine-direct_0.35-550.onnx',Wave(sr,'direct:0.35'),shift)
        else:raise ValueError(b)
        if c.get("arm")=="long":
            from .long import LongObserver
            self.ob=LongObserver(self.ob)
        self.d=Decide(c,Net(PKG/'weights'/f"{b}-{c['arm']}.npz") if c['round']==2 else None)
        if cfg.get('boundaries') is not None:
            if c['arm'] not in ('both','context'):raise ValueError('boundaries require --engine both or context')
            self.d.ctx=BoundaryContext(cfg['boundaries'])
    def feed(self,x):
        z=self.d.push(self.ob.feed(x));ev=events(z,self.sr,.5 if self.b=='bs4' else 0)
        return [Event(e['t'],e['p'],self.ob.ready(v[I])) for e,v in zip(ev,z)]
