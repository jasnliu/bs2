"""Recordings and a real capture callback use the same streaming adapter; no microphone-to-robot routing."""
from pathlib import Path
import argparse,contextlib,hashlib,json,os,queue,socket,sys,time,uuid
import numpy as np,soundfile as sf
from .runtime import ROOT as R,Engine,settings
from bs2.io import write_midi
import mido
def decode(p):
 t=0.;tempo=500000;v=[];m=mido.MidiFile(p)
 for e in mido.merge_tracks(m.tracks):
  t+=mido.tick2second(e.time,m.ticks_per_beat,tempo)
  if e.type=='set_tempo':tempo=e.tempo
  elif e.type=='note_on' and e.velocity:v.append(dict(t=t,p=e.note))
 return v
def resolve(name,boundaries=None):
 b,c=settings(name)
 v=None if boundaries is None else json.loads(Path(boundaries).read_text())
 return dict(base=b,cfg=c,boundaries=v)
def dest(path):
 p=Path(path).resolve()
 if not p.is_relative_to(R):raise ValueError('choose an output inside this project root')
 if p.exists() or Path(path).is_symlink():raise FileExistsError(str(p))
 p.parent.mkdir(exist_ok=True,parents=True);return p
class Blocks:
 """Fixed internal decision boundaries, regardless of external sound-device buffer size."""
 def __init__(self,sr,cfg,role='auto'):
  self.sr=sr;self.q=max(1,round(sr*.01));self.eng=Engine(sr,cfg,role);self.buf=np.empty(0,'f');self.seen=0
 def process(self,x):
  a=np.concatenate((self.buf,np.asarray(x,dtype='f')));n=len(a)//self.q*self.q
  for i in range(0,n,self.q):
   self.seen+=self.q
   for e in self.eng.feed(a[i:i+self.q]):
    sample=max(0,round(e.t*self.sr))
    yield dict(p=int(e.p),t=sample/self.sr,onset_sample=sample,decision_s=e.ready,commit_sample=self.seen)
  self.buf=a[n:].copy()
def jsonlog(path,events):
 with open(path,'x') as f:
  for e in events:f.write(json.dumps(e,separators=(',',':'))+'\n')
def write_file(path,events):
 if path.exists():raise FileExistsError(str(path))
 write_midi(events,path)
 got=decode(path)
 if len(got)!=len(events) or any(q['p']!=e['p'] or abs(q['t']-e['t'])>.5/19200+1e-9 for q,e in zip(got,events)):raise RuntimeError('MIDI tick/clock verification failed')
def file(a):
 o=dest(a.output);l=dest(a.events) if a.events else None
 if o==l:raise ValueError('distinct output paths required')
 with sf.SoundFile(a.input) as f:
  e=Blocks(f.samplerate,resolve(a.engine,a.boundaries),a.role);vs=[z for x in f.blocks(blocksize=a.block,always_2d=True,dtype='float32') for z in e.process(x.mean(1))]
 write_file(o,vs)
 if l:jsonlog(l,vs)
 print(f'{len(vs)} notes; tick round trip verified -> {o}')
def nanos():return time.monotonic_ns()
def send(s,record):
 b=json.dumps(record,separators=(',',':')).encode();n=s.send(b)
 if n!=len(b):raise RuntimeError('incomplete message')
class Sender:
 def __init__(self,sock,sr,cfg,role):
  self.sock=sock;self.sr=sr;self.e=Blocks(sr,cfg,role);self.count=0;self.sid=uuid.uuid4().hex
 def feed(self,x,zero):
  for v in self.e.process(x):
   commit=nanos();self.count+=1
   rec=dict(type='note_on',session=self.sid,id=self.count,midi=[144,v['p'],80],rate=self.sr,zero_ns=zero,commit_ns=commit,**v)
   rec['send_ns']=nanos();send(self.sock,rec)
def replay(a,s):
 with sf.SoundFile(a.input) as f:
  sr=f.samplerate;n=0;eng=Sender(s,sr,resolve(a.engine,a.boundaries),a.role);zero=nanos()
  for x in f.blocks(blocksize=a.block,dtype='float32',always_2d=True):
   n+=len(x);time.sleep(max(0,(zero+round(n/sr*1e9)-nanos())/1e9));eng.feed(x.mean(1),zero)
 return eng.count
def live(a,s):
 import sounddevice as sd
 audit=dest(a.capture_checksum) if a.capture_checksum else None;digest=hashlib.sha256() if audit else None
 sr=a.rate;eng=Sender(s,sr,resolve(a.engine,a.boundaries),a.role);fifo=queue.Queue(40);fault=[];first=None;zero=None;n=0
 def cb(data,frames,ts,status):
  if status or fifo.full():fault.append(str(status) or 'capture backlog');raise sd.CallbackAbort
  stamp=nanos();fifo.put_nowait((float(ts.inputBufferAdcTime),stamp-round((ts.currentTime-ts.inputBufferAdcTime)*1e9),data[:,0].copy()))
 with sd.InputStream(device=a.device,samplerate=sr,blocksize=a.block,channels=1,dtype='float32',latency='low',callback=cb) as stream:
  print(f'Opened input only: {sr} Hz, {a.block} frames; reported ADC buffer {stream.latency:.4f} s.',file=sys.stderr,flush=True)
  while not fault:
   if a.seconds and n/sr>=a.seconds:break
   try:adc,anchor,x=fifo.get(timeout=.2)
   except queue.Empty:
    if not stream.active:break
    continue
   if first is None:first=adc;zero=anchor
   if abs(adc-first-n/sr)>max(.03,3*a.block/sr):raise RuntimeError('input clock discontinuity')
   if digest:digest.update(x.astype('<f4',copy=False).tobytes())
   eng.feed(x,zero);n+=len(x)
  if fault:raise RuntimeError(fault[0])
 if audit:
  with audit.open('x') as f:json.dump(dict(frames=n,rate=sr,sha256=digest.hexdigest(),zero_ns=zero),f)
 return eng.count
def receive(a):
 path=dest(a.socket);log=dest(a.log) if a.log else None
 if log==path:raise ValueError('distinct socket and log paths required')
 with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET) as srv,contextlib.ExitStack() as stack:
  srv.bind(str(path));ino=path.stat().st_ino;os.chmod(path,0o600)
  try:
   srv.listen(1);print('Receiver ready: '+str(path),file=sys.stderr,flush=True);conn,_=srv.accept();stack.enter_context(conn);last=0;out=stack.enter_context(log.open('x')) if log else sys.stdout
   while b:=conn.recv(8192):
    e=json.loads(b)
    if e.get('type')=='end':break
    if e['midi']!=[144,e['p'],80] or e['id']!=last+1 or e['onset_sample']<0 or not 0<=e['p']<=127:raise ValueError('incomplete or unordered MIDI packet')
    e['rx_ns']=nanos();e['rx']=(e['rx_ns']-e['zero_ns'])/1e9;last=e['id']
    print(json.dumps(e,separators=(',',':')),file=out,flush=True)
  finally:
   if path.exists() and path.stat().st_ino==ino:path.unlink()
def main():
 ap=argparse.ArgumentParser();sub=ap.add_subparsers(dest='cmd',required=True)
 f=sub.add_parser('file');f.add_argument('input');f.add_argument('-o','--output',required=True);f.add_argument('--events')
 r=sub.add_parser('replay');r.add_argument('input');l=sub.add_parser('live');l.add_argument('--device');l.add_argument('--rate',type=int,default=48000);l.add_argument('--seconds',type=float);l.add_argument('--capture-checksum',help='optional SHA256 of captured mono samples, no audio saved')
 for p in (f,r,l):
  p.add_argument('--engine',default='selected',help='selected, original, round1, duration, context, both, fixed or basic');p.add_argument('--boundaries',help='optional JSON list of externally supplied downbeat or chorus times, in source seconds; use with both/context');p.add_argument('--role','--soloist',choices=['auto','sax','trumpet','trombone'],default='auto');p.add_argument('--block',type=int,default=480)
 rx=sub.add_parser('receive');rx.add_argument('--log')
 for p in (rx,r,l):p.add_argument('--socket',default=str(R/'phrasing_v1/receiver.sock'))
 sub.add_parser('devices');a=ap.parse_args()
 if hasattr(a,'block') and not 1<=a.block<=65536:ap.error('invalid block')
 if a.cmd=='devices':
  import sounddevice as sd
  print(sd.query_devices());return
 if a.cmd=='file':file(a);return
 if a.cmd=='receive':receive(a);return
 if a.cmd=='live' and a.device and a.device.isdigit():a.device=int(a.device)
 with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET) as s:
  s.connect(str(Path(a.socket).resolve()));s.settimeout(3)
  try:n=replay(a,s) if a.cmd=='replay' else live(a,s);print(f'{n} timestamped MIDI note-ons sent')
  finally:
   try:send(s,{'type':'end'})
   except OSError:pass
if __name__=='__main__':main()
