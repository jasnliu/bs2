"""Source-time MIDI note pairs, usable as a file or a live socket protocol. No physical MIDI output."""
import argparse,contextlib,hashlib,io,json,os,queue,socket,sys,time,uuid
from pathlib import Path
import mido,numpy as np,soundfile as sf
from .stream import Blocks,config
from .evidence import ROOT
def dest(s):
    p=Path(s)
    if p.is_symlink():raise FileExistsError(str(p))
    p=p.resolve()
    if not p.is_relative_to(ROOT):raise ValueError('choose output paths inside this project root')
    if p.exists():raise FileExistsError(str(p))
    p.parent.mkdir(parents=True,exist_ok=True);return p
def writer(events,sr):
    m=mido.MidiFile(type=0,ticks_per_beat=9600);track=m.add_track();track.append(mido.MetaMessage('set_tempo',tempo=500000));last=0;opened=None;notes=[];expect=[]
    for e in events:
        tick=round(e['source_sample']*19200/sr);p=e['p'];typ=e['type']
        if typ=='note_on':
            assert opened is None;opened=(e,tick);vel=80
        elif typ=='note_off':
            assert opened is not None;start,j=opened;assert start['p']==p and start['note_id']==e['note_id'];tick=max(j+1,tick);vel=0;opened=None
            notes.append(dict(note_id=e['note_id'],pitch=p,onset_s=start['t'],offset_s=e['t'],onset_sample=start['source_sample'],offset_sample=e['source_sample'],rate=sr,duration_s=e['duration_s'],rendered_duration_s=e['rendered_duration_s'],release_reason=e['reason'],length_status=e['length_status']))
        else:raise ValueError(typ)
        if tick<last:raise ValueError('overlapping MIDI output')
        track.append(mido.Message(typ,note=p,velocity=vel,time=tick-last));expect.append((typ,p,tick));last=tick
    assert opened is None
    out=io.BytesIO();m.save(file=out);data=out.getvalue();parsed=mido.MidiFile(file=io.BytesIO(data));got=[];t=0
    for a in parsed.tracks[0]:
        t+=a.time
        if a.type in ('note_on','note_off'):got.append((a.type,a.note,t))
    if got!=expect:raise RuntimeError('SMF note-on/off verification failed')
    return data,notes
def make(sr,a):
    cfg=config();b=cfg['base'];k=a.engine or cfg['default_attack'];rc=cfg['presets'][a.release]
    return Blocks(sr,b,k,rc,a.role,json.loads(Path(a.boundaries).read_text()) if a.boundaries else None)
def file(a):
    paths=[dest(x) for x in (a.output,a.events,a.notes) if x]
    if len(set(paths))!=len(paths):raise ValueError('distinct output paths required')
    with sf.SoundFile(a.input) as f:
        sr=f.samplerate;e=make(sr,a);out=[v for x in f.blocks(blocksize=a.block,dtype='float32',always_2d=True) for v in e.feed(x.mean(1))];out+=e.finish()
    mid,ns=writer(out,sr)
    with open(a.output,'xb') as f:f.write(mid)
    if a.events:
        with open(a.events,'x') as f:
            for v in out:print(json.dumps(v,separators=(',',':')),file=f)
    if a.notes:
        with open(a.notes,'x') as f:json.dump(ns,f,indent=1)
    print(f'{len(ns)} paired notes, {sum(n["length_status"]=="censored" for n in ns)} censored; both MIDI endpoints verified -> {a.output}')
def ns():return time.monotonic_ns()
def send(s,d):
    raw=json.dumps(d,separators=(',',':')).encode()
    if s.send(raw)!=len(raw):raise RuntimeError('short socket message')
class Sender:
    def __init__(self,s,sr,a):
        self.s=s;self.e=make(sr,a);self.sid=uuid.uuid4().hex;self.seq=0;self.zero=None
    def emit(self,vs):
        for v in vs:
            self.seq+=1;send(self.s,dict(v,protocol='solo-length-v1',session=self.sid,seq=self.seq,zero_ns=self.zero,send_ns=ns()))
    def finish(self,why):
        self.emit(self.e.finish(why));send(self.s,dict(type='end',session=self.sid,count=self.seq,reason=why))
def replay(a,s):
    with sf.SoundFile(a.input) as f:
        tx=Sender(s,f.samplerate,a);tx.zero=ns();n=0;why='stream_end'
        try:
            for x in f.blocks(blocksize=a.block,always_2d=True,dtype='float32'):
                n+=len(x);time.sleep(max(0,tx.zero*1e-9+n/f.samplerate-ns()*1e-9));tx.emit(tx.e.feed(x.mean(1)))
        except KeyboardInterrupt:why='interrupted'
        except BaseException:why='input_error';raise
        finally:tx.finish(why)
def live(a,s):
    import sounddevice as sd
    sr=a.rate;tx=Sender(s,sr,a);fifo=queue.Queue(40);fault=[];first=None;n=0;why='capture_end';end=round(a.seconds*sr) if a.seconds else None
    audit=dest(a.capture_checksum) if a.capture_checksum else None;dig=hashlib.sha256()
    def cb(data,frames,ts,status):
        if status or fifo.full():fault.append(str(status) or 'input backlog');raise sd.CallbackAbort
        fifo.put_nowait((float(ts.inputBufferAdcTime),ns()-round((ts.currentTime-ts.inputBufferAdcTime)*1e9),data[:,0].copy()))
    try:
        with sd.InputStream(device=a.device,samplerate=sr,blocksize=a.block,channels=1,dtype='float32',latency='low',callback=cb) as st:
            while not fault and (end is None or n<end):
                try:adc,anchor,x=fifo.get(timeout=.2)
                except queue.Empty:
                    if not st.active:raise RuntimeError('capture ended unexpectedly')
                    continue
                if first is None:first=adc;tx.zero=anchor
                if abs(adc-first-n/sr)>max(.03,3*a.block/sr):raise RuntimeError('input clock discontinuity')
                if end is not None:x=x[:end-n]
                if audit:dig.update(x.astype('<f4',copy=False).tobytes())
                n+=len(x);tx.emit(tx.e.feed(x))
            if fault:raise RuntimeError(fault[0])
    except KeyboardInterrupt:why='interrupted'
    except BaseException:why='capture_error';raise
    finally:tx.finish(why)
    if audit:
        with audit.open('x') as f:json.dump(dict(frames=n,rate=sr,sha256=dig.hexdigest(),zero_ns=tx.zero),f)
def receive(a):
    p=dest(a.socket);log=dest(a.log) if a.log else None
    if log==p:raise ValueError('distinct socket/log required')
    with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET) as srv,contextlib.ExitStack() as stack:
        srv.bind(str(p));ino=p.stat().st_ino;os.chmod(p,0o600)
        try:
            srv.listen(1);print('Receiver ready: '+str(p),file=sys.stderr,flush=True);s,_=srv.accept();stack.enter_context(s)
            f=stack.enter_context(log.open('x')) if log else sys.stdout
            active=None;last_id=0;seq=0;sid=None;rate=None;zero=None;prev=-1;commit=-1
            while True:
                raw=s.recv(8192);arr=ns()
                if not raw:raise RuntimeError('incomplete stream: no terminal record')
                v=json.loads(raw)
                if v['type']=='end':
                    if active is not None or v['count']!=seq or (sid is not None and v['session']!=sid):raise ValueError('unpaired stream end')
                    if v.get('reason') in ('input_error','capture_error'):raise RuntimeError('sender reported '+v['reason'])
                    break
                if sid is None:sid=v['session'];rate=v['rate'];zero=v['zero_ns']
                seq+=1;t=v['source_sample'];i=v['note_id'];p0=v['p'];c=v['commit_sample'];typ=v['type']
                if not (v['protocol']=='solo-length-v1' and sid==v['session'] and seq==v['seq'] and v['rate']==rate and v['zero_ns']==zero and t>=prev and c>=commit and c>=t>=0 and 0<=p0<=127):raise ValueError('invalid timestamp or session')
                prev=t;commit=c
                if typ=='note_on':
                    if active is not None or i!=last_id+1 or v['midi']!=[144,p0,80] or v['onset_sample']!=t or 'duration_s' in v:raise ValueError('overlapping or malformed note-on')
                    active=(i,p0,t);last_id=i
                elif typ=='note_off':
                    if active!=(i,p0,v['onset_sample']) or t<=active[2] or v['offset_sample']!=t or v['midi']!=[128,p0,0]:raise ValueError('unpaired note-off')
                    delta=t-active[2];expected=None if v['length_status']=='censored' else delta
                    if v['duration_samples']!=expected or v['duration_s']!=(None if expected is None else delta/rate):raise ValueError('invalid duration')
                    active=None
                else:raise ValueError('unknown packet')
                v['rx_ns']=arr;v['rx']=(arr-zero)/1e9;print(json.dumps(v,separators=(',',':')),file=f,flush=True)
        finally:
            if p.exists() and p.stat().st_ino==ino:p.unlink()
def main():
    ap=argparse.ArgumentParser(description='Monophonic performed note-on AND note-off, source-clock seconds.');sub=ap.add_subparsers(dest='cmd',required=True)
    f=sub.add_parser('file');f.add_argument('input');f.add_argument('-o','--output',required=True);f.add_argument('--events');f.add_argument('--notes')
    r=sub.add_parser('replay');r.add_argument('input');l=sub.add_parser('live');l.add_argument('--device');l.add_argument('--rate',type=int,default=48000);l.add_argument('--seconds',type=float);l.add_argument('--capture-checksum')
    rx=sub.add_parser('receive');rx.add_argument('--log')
    for p in (r,l,rx):p.add_argument('--socket',default=str(ROOT/'note_length_v1/length.sock'))
    for p in (f,r,l):
        p.add_argument('--engine','--attacks',help='unchanged onset preset; default: prior live recommendation');p.add_argument('--release',default='selected',choices=list(config()['presets']));p.add_argument('--role','--soloist',choices=('auto','sax','trumpet','trombone'),default='auto');p.add_argument('--boundaries');p.add_argument('--block',type=int,default=480)
    a=ap.parse_args()
    if hasattr(a,'block') and not 1<=a.block<=65536:ap.error('invalid block')
    if getattr(a,'seconds',None) is not None and a.seconds<=0:ap.error('seconds must be positive')
    if a.cmd=='file':return file(a)
    if a.cmd=='receive':return receive(a)
    if getattr(a,'device',None) and a.device.isdigit():a.device=int(a.device)
    with socket.socket(socket.AF_UNIX,socket.SOCK_SEQPACKET) as s:
        s.connect(str(Path(a.socket).resolve()));s.settimeout(3)
        return (replay if a.cmd=='replay' else live)(a,s)
if __name__=='__main__':main()
