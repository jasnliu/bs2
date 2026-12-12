import math,tempfile
from pathlib import Path
import mido,numpy as np,pytest,soundfile as sf
from bs2.engine import Engine,RateConverter
from bs2.io import process_file,write_midi
from bs2.role import Learner,batch_feats,W,H
ROOT=Path(__file__).resolve().parents[1]
def test_seconds_to_smf_round_trip(tmp_path):
 ev=[dict(t=t,p=p,delivered=t+.16) for t,p in [(0.73141,60),(.76544,60),(1.00487,72),(9.44311,59)]]
 dest=tmp_path/'a.mid';write_midi(ev,dest);m=mido.MidiFile(dest);t=0.;on=[];off=[];active=None
 for msg in m:
  t+=msg.time
  if msg.type=='note_on':assert active is None;active=msg.note;on.append((t,msg.note))
  elif msg.type=='note_off':assert msg.note==active;active=None;off.append(t)
  else:assert msg.is_meta
 assert all(p==e['p'] and abs(s-e['t'])<=.5/19200+1e-12 for (s,p),e in zip(on,ev));assert len(on)==len(off)==len(ev)
 assert all(t1<=t2 for t1,t2 in zip(off,[s for s,p in on[1:]]))
@pytest.mark.parametrize('sr',[8000,22050,44100,48000,96000])
def test_resampling_partition(sr):
 samples=np.random.default_rng(4).normal(0,.24,size=10003).astype('f')
 a=RateConverter(sr).feed(samples);b=RateConverter(sr)
 np.testing.assert_allclose(np.concatenate([b.feed(q) for q in np.array_split(samples,109)]),a,rtol=2e-6,atol=1e-7)
def tones(sr):
 t=np.arange(round(sr*.95))/sr;x=t*0
 for s,p in [(0,60),(.19,62),(.37,62),(.69,69)]:
  d=t-s;mask=(d>=0)&(d<.145);f=440*2**((p-69)/12);x[mask]=.45*np.sin(2*np.pi*f*d[mask])+.15*np.sin(4*np.pi*f*d[mask])
 return x.astype('f')
@pytest.mark.parametrize('profile',['peak','voice','net','gm','blend','scene','ridge','line','select'])
def test_partition_and_immutable_prefix(profile):
 sr=48000;x=tones(sr);split=24037
 def take(x,block):
  en=Engine(sr,profile);out=[]
  for i in range(0,len(x),block):out+=en.feed(x[i:i+block])
  return out
 events=take(x,256);assert events==take(x,373)
 early=take(x[:split],143);alt=take(np.r_[x[:split],np.zeros(len(x)-split,'f')],321)
 assert early and early==[e for e in events if e.ready<=split/sr] and early==[e for e in alt if e.ready<=split/sr]
 assert all(e.t<=e.ready for e in events) and all(a.t<b.t for a,b in zip(events,events[1:]))
@pytest.mark.parametrize('profile',['voice','net','samba','scene','line','select'])
def test_silence(profile):
 assert Engine(48000,profile).feed(np.zeros(48000,'f'))==[]
def test_training_stream_features_identical():
 x=tones(22050);expect=batch_feats(x);l=Learner(ROOT/'models/role-real.npz');y=np.zeros(W,'f');f=[]
 for k in range(0,len(x)-H+1,H):
  y[:-H]=y[H:];y[-H:]=x[k:k+H];f.append(l.features(y)[0])
 np.testing.assert_allclose(expect,np.array(f),atol=2e-6)
def test_real_wav_seconds_persist(tmp_path):
 src=ROOT/'data/wjd/derived/coleman.wav'
 if not src.exists():pytest.skip('optional original mixture not installed')
 ev,_=process_file(src,'blend');assert len(ev)>3
 out=tmp_path/'test.mid';write_midi(ev,out);t=0.;times=[]
 for msg in mido.MidiFile(out):
  t+=msg.time
  if msg.type=='note_on':times.append(t)
 assert max(abs(np.asarray(times)-[x['t'] for x in ev]))<.5/19200+1e-12

def test_every_fitted_profile_boots():
 from bs2.engine import PROFILES
 for p in PROFILES:
  if 'stem' in p and not (ROOT/'models/role-stems.npz').exists():continue
  a=Engine(22050,p).feed(tones(22050))
  assert all(isinstance(e.p,int) and 0<=e.p<=127 and e.t<=e.ready for e in a)
