"""Fused GPU candidate heads, one copy/submission/fence per frame vs three CPU heads; no physical I/O."""
import json,sys,time,argparse
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from bs2.vkrole import Vulkan
from bs2.role import Learner
from bs2.io import process_file
ap=argparse.ArgumentParser();ap.add_argument('--check',action='store_true');ap.add_argument('--profile',default='select');a=ap.parse_args()
if not a.profile.startswith(('concert','tuned','select')):raise ValueError('three-head decoder required')
names=['role-samba.npz','role-gm.npz','role-stems.npz'];learners=[Learner(ROOT/'models'/p) for p in names];g=Vulkan([l.w for l in learners]);rng=np.random.default_rng(2026);f=rng.normal(size=(74,63)).astype('f')
cpu=lambda x:np.stack([l.forward(x) for l in learners]);d=float(np.max(abs(cpu(f)-g(f))));assert d<.001
print(json.dumps(dict(stage='smoke',device=g.d.vk_name().decode(),arena_bytes=163840,dispatches=g.d.vk_dispatches(),max_logit_error=d)),flush=True)
if not a.check:
 info={}
 for name,fn in [('CPU',cpu),('Radeon',g)]:
  v=[]
  for k in range(310):
   t=time.perf_counter_ns();fn(f);v.append((time.perf_counter_ns()-t)/1000)
  info[name]=dict(zip(('p50_us','p95_us'),np.percentile(v[10:],[50,95])))
 print(json.dumps(dict(stage='three_heads',**info)),flush=True)
 orig=Learner.forward;cache=None
 def hybrid(self,f):
  global cache
  idx=names.index(self.model_name)
  if idx==0:cache=g(f)
  return cache[idx]
 take=ROOT/'data/wjd/derived/pepper-intro.wav';reports={};gold=None
 # Balanced order with two independent cold engine constructions per backend. No first-note warmup.
 for label in ['CPU','GPU','GPU','CPU']:
  try:
   if label=='GPU':Learner.forward=hybrid
   ev,info=process_file(take,a.profile,256)
  finally:Learner.forward=orig
  sig=[(x['t'],x['p'],x['ready']) for x in ev]
  if gold is None:gold=sig
  assert sig==gold,'MIDI event discrepancy'
  reports.setdefault(label,[]).append(info['cpu_seconds'])
 print(json.dumps(dict(stage='full_stream',profile=a.profile,source='pepper-intro 20s, mono 44100 Hz, 256-frame blocks',identical_events=len(gold),all_pitch_time_ready_equal=True,dispatches=g.d.vk_dispatches(),engine_compute_seconds=reports)),flush=True)
g.close()
