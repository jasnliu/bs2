"""Compare the *same* learned forward pass and then the entire mono file. No physical I/O."""
import argparse,sys,os,time,json
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from bs2.vkrole import Vulkan
from bs2.role import Learner
from bs2.io import process_file
a=argparse.ArgumentParser();a.add_argument('--check',action='store_true');a.add_argument('--profile',default='role');a.add_argument('--file',default='data/wjd/derived/pepper-intro.wav');args=a.parse_args()
modelname=('role-real.npz' if args.profile in ('role','role-slow') else ('role-stems.npz' if 'stem' in args.profile else ('role-gm.npz' if args.profile.startswith('gm') else 'role-samba.npz')))
w=Learner(ROOT/'models'/modelname).w
def cpu(x):
 h=np.maximum(0,((x-w['mean'])/w['std'])@w['A']+w['a']);return np.maximum(0,h@w['B']+w['b'])@w['C']+w['c']
g=Vulkan(w);rng=np.random.default_rng(2604);x=rng.normal(size=(74,63)).astype('f')
diff=float(np.max(abs(cpu(x)-g(x))));assert diff<.001, diff
print(json.dumps(dict(device=g.d.vk_name().decode(),synthetic_max_logit_error=diff,dispatches=g.d.vk_dispatches(),arena_bytes=65536)),flush=True)
if not args.check:
 def bench(fn):
  v=[]
  for _ in range(510):
   t=time.perf_counter_ns();fn(x);v.append((time.perf_counter_ns()-t)/1e3)
  return dict(zip(['median_us','p95_us'],np.percentile(v[10:],[50,95])))
 print(json.dumps(dict(one_frame_cpu=bench(cpu),one_frame_gpu_fenced=bench(g))),flush=True)
 def replay(forward):
  orig=Learner.forward
  try:
   if forward is not None:Learner.forward=lambda self,x:forward(x) if self.model_name==modelname else orig(self,x)
   return process_file(ROOT/args.file,args.profile,256)
  finally:Learner.forward=orig
 if args.profile in ('voice','comb','peak','slow','net','net-slow'):raise ValueError('profile has no candidate MLP')
 a,ai=replay(None);b,bi=replay(g)
 equal=[(x['t'],x['p'],x['ready']) for x in a]==[(x['t'],x['p'],x['ready']) for x in b]
 print(json.dumps(dict(equal_events=equal,events=len(a),file=args.file,offloaded=modelname,dispatches=g.d.vk_dispatches(),cpu=ai,gpu=bi)),flush=True);assert equal
g.close()
