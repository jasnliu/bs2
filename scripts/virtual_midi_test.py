"""PortAudio -> bs2 -> actual ALSA sequencer -> timestamped receiver; private virtual PCM timed from sample zero.
No ALSA hardware capture/output. Never opens a pre-existing MIDI port. No microphones or speakers.
"""
import os,sys,subprocess,json,time,textwrap,argparse
from pathlib import Path
import numpy as np,soundfile as sf
from scipy import signal
import rtmidi
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from bs2.io import process_file
from bs2.score import match
ap=argparse.ArgumentParser();ap.add_argument('--profile',default='blend');ap.add_argument('--name',required=True);ap.add_argument('--example',choices=['synthetic','pepper-fast'],default='synthetic');a=ap.parse_args()
d=ROOT/'runs'/a.name;d.mkdir(exist_ok=False);lib=ROOT/'build/libasound_module_pcm_bs2replay.so'
subprocess.run(['gcc','-O2','-fPIC','-DPIC','-shared',str(ROOT/'native/replay_pcm.c'),'-lasound','-o',str(lib)],check=True)
# Private config for named PortAudio input and sequencer. "type hw" here is only the MIDI sequencer.
conf=d/'alsa.conf';conf.write_text(f'pcm_type.bs2replay {{ lib "{lib}" }}\npcm.bs2replay {{ type bs2replay hint {{ show on description "bs2 replay only" }} }}\npcm.!default {{ type bs2replay }}\nseq.default {{ type hw }}\n')
rate=48000;times=np.arange(16)*.31+.6;pitches=[64,64,67,69,72,74,74,71,67,65,65,62,64,67,69,67]
y=np.zeros(round((times[-1]+.55)*rate),'f')
for t,p in zip(times,pitches):
 dt=np.arange(int(.18*rate))/rate;f=440*2**((p-69)/12)
 y[round(t*rate):round(t*rate)+len(dt)]=(.3*np.minimum(1,dt/.006)*np.minimum(1,(.18-dt)/.018)*(np.sin(2*np.pi*f*dt)+.6*np.sin(4*np.pi*f*dt)+.21*np.sin(6*np.pi*f*dt)))
if a.example=='pepper-fast':
 src=ROOT/'data/wjd/derived/pepper-fast.wav';yy,sr=sf.read(src,dtype='float32');g=np.gcd(sr,rate);y=signal.resample_poly(yy,rate//g,sr//g).astype('f')
 ref=json.loads(src.with_suffix('.ref.json').read_text());times=np.array([n['t'] for n in ref['notes']]);pitches=[n['p'] for n in ref['notes']]
y.astype('<f4').tofile(d/'input.raw');sf.write(d/'input.wav',y,rate,subtype='FLOAT')
env=dict(os.environ,ALSA_CONFIG_PATH=str(conf),BS2_REPLAY_RAW=str(d/'input.raw'),BS2_REPLAY_CLOCK=str(d/'epoch'),JACK_NO_START_SERVER='1')
# Receiver creates a new named virtual input, and bs2 creates its own unconnected source.
receiver=rtmidi.MidiIn();ports_before=receiver.get_ports()
if any('bs2 foreground' in s for s in ports_before):raise RuntimeError('an existing bs2 source would make the test ambiguous')
received=[]
def callback(msg,_):
 data,_dt=msg;received.append((time.monotonic_ns(),data))
receiver.set_callback(callback)
with (d/'live.log').open('w') as log:
 proc=subprocess.Popen([str(ROOT/'run.sh'),'live','--device','bs2replay','--profile',a.profile,'--seconds',str(len(y)/rate+.1),'--record',str(d/'captured.wav'),'--log',str(d/'events.jsonl')],env=env,stdout=log,stderr=log)
 try:
  st=time.monotonic()
  while proc.poll() is None and time.monotonic()-st<8:
   ports=receiver.get_ports();p=[i for i,s in enumerate(ports) if 'bs2 foreground' in s and s not in ports_before]
   if p:receiver.open_port(p[0]);break
   time.sleep(.003)
  proc.wait(timeout=12)
 finally:
  if proc.poll() is None:proc.kill();proc.wait()
  receiver.close_port()
if proc.returncode:raise RuntimeError((d/'live.log').read_text()[-1800:])
epochs=(d/'epoch').read_text().splitlines()
if len(epochs)!=1:raise RuntimeError('expected one start; got '+str(epochs))
epoch=int(epochs[0]);m=[((ns-epoch)/1e9,msg[1]) for ns,msg in received if msg[0]&240==144 and msg[2]]
logged=[json.loads(s) for s in (d/'events.jsonl').read_text().splitlines()]
offline,_=process_file(d/'input.wav',a.profile,256)
cap,cs=sf.read(d/'captured.wav',dtype='float32')
assert cs==rate and len(cap)>=len(y) and np.array_equal(cap[:len(y)],y), 'virtual capture differs from source'
same=[(e['t'],e['p'],e['ready']) for e in offline]==[(e['t'],e['p'],e['ready']) for e in logged if e['ready']<=len(y)/rate+1e-10]
assert [p for _,p in m]==[e['p'] for e in logged], 'MIDI receiver disagrees with log'
ix=[j for j,e in enumerate(logged) if e['ready']<=len(y)/rate+1e-10];pairs=[(i,ix[k]) for i,k in match(times,[logged[j]['t'] for j in ix])];delay=[1000*(m[j][0]-times[i]) for i,j in pairs]
res=dict(example=a.example,capture_bit_exact=True,profile=a.profile,measurement='real-time virtual ALSA input sample zero to receiving ALSA MIDI client callback; known source, no ADC or physical MIDI',hardware_capture=False,rate=rate,block=256,reference=len(times),matched=len(pairs),joint=sum(int(pitches[i]==m[j][1]) for i,j in pairs),extras=len(ix)-len(pairs),tail_after_file=len(logged)-len(ix),file_live_equal=same,logged=len(logged),midi_note_ons=len(m),midi_note_offs=sum((msg[0]&240)==128 for ns,msg in received),latency_ms=delay,median_ms=float(np.median(delay)) if delay else None,p95_ms=float(np.percentile(delay,95)) if delay else None)
(d/'result.json').write_text(json.dumps(res,indent=2));print(res);assert same
