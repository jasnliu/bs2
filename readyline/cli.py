"""Stage front end. Opt-in, keeps the preceding frozen engine and benchmark reproducible."""
import argparse,json,sys,queue,time,heapq
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from .transport import Performance,process,read_cues,ROLES
from bs2.io import write_midi
def live(a,cues):
    import rtmidi,sounddevice as sd,soundfile as sf
    eng=Performance(a.rate,a.soloist,cues,timing=a.timing)
    fifo=queue.Queue(maxsize=16);fault=[];midi=rtmidi.MidiOut();pending=[];active={};sent=0;zero=None;count=0
    def cb(data,n,ts,status):
        if status or fifo.full():fault.append(str(status) or 'capture queue overflow');raise sd.CallbackAbort
        fifo.put_nowait((ts.inputBufferAdcTime,data[:,a.channel-1].copy()))
    try:
        if a.port is None:midi.open_virtual_port('bs2 foreground')
        else:midi.open_port(a.port)
        with ExitStack() as stack:
            log=stack.enter_context(a.log.open('x')) if a.log else None
            wav=stack.enter_context(sf.SoundFile(a.record,'x',a.rate,1,subtype='FLOAT',format='WAV')) if a.record else None
            stream=stack.enter_context(sd.InputStream(device=a.device,samplerate=a.rate,blocksize=a.block,channels=a.input_channels,latency='low',dtype='float32',callback=cb))
            print(f'Live {a.rate} Hz / {a.block} samples; reported input latency {1000*stream.latency:.1f} ms; '+('unconnected virtual MIDI source' if a.port is None else 'explicit MIDI destination'),file=sys.stderr,flush=True)
            while not fault and (zero is None or a.seconds is None or stream.time<zero+a.seconds):
                while pending and pending[0][0]<=time.monotonic():
                    _,p,j=heapq.heappop(pending)
                    if active.get(p)==j:midi.send_message([128,p,0]);del active[p]
                try:adc,x=fifo.get(timeout=.004)
                except queue.Empty:continue
                if zero is None:zero=adc
                if abs(adc-zero-sent/a.rate)>max(.03,3*a.block/a.rate):raise RuntimeError('input clock discontinuity')
                sent+=len(x)
                if wav is not None:wav.write(x)
                for e in eng.feed(x):
                    # Keep the delivered line monophonic even on fast notes and repeated pitches.
                    for p in list(active):midi.send_message([128,p,0]);del active[p]
                    midi.send_message([144,e.p,80]);done=stream.time-zero;count+=1;active[e.p]=count
                    heapq.heappush(pending,(time.monotonic()+.04,e.p,count))
                    if log:print(json.dumps(dict(asdict(e),delivered=done)),file=log,flush=True)
            if fault:raise RuntimeError('capture stopped: '+fault[0])
    except KeyboardInterrupt:pass
    finally:
        for p in active:midi.send_message([128,p,0])
        midi.close_port()
    print(f'{count} note-ons sent',file=sys.stderr)
def main():
    ap=argparse.ArgumentParser(prog='stage.sh');sp=ap.add_subparsers(dest='cmd',required=True)
    f=sp.add_parser('file');f.add_argument('audio',type=Path);f.add_argument('-o','--output',type=Path,required=True);f.add_argument('--json',type=Path);f.add_argument('--paced',action='store_true')
    l=sp.add_parser('live');l.add_argument('--device');l.add_argument('--port',type=int);l.add_argument('--seconds',type=float);l.add_argument('--log',type=Path);l.add_argument('--record',type=Path);l.add_argument('--rate',type=int,default=48000);l.add_argument('--input-channels',choices=(1,2),type=int,default=1);l.add_argument('--channel',choices=(1,2),type=int,default=1)
    for p in (f,l):
        p.add_argument('--timing',choices=('quick','balanced','confirm'),default='balanced');p.add_argument('--soloist',choices=ROLES,default='auto');p.add_argument('--cues',type=Path,help='optional source-time JSON cue list');p.add_argument('--block',type=int,default=256)
    a=ap.parse_args()
    if not 1<=a.block<=65536:ap.error('invalid buffer size')
    outs=[p for p in ((a.output,a.json) if a.cmd=='file' else (a.log,a.record)) if p]
    if len(set(p.resolve() for p in outs))!=len(outs) or any(p.exists() or p.is_symlink() for p in outs):ap.error('use distinct new output paths; will not overwrite')
    cues=read_cues(a.cues)
    for p in outs:p.parent.mkdir(parents=True,exist_ok=True)
    if a.cmd=='file':
        ev,info=process(a.audio,a.soloist,cues,a.block,pace=a.paced,timing=a.timing);write_midi(ev,a.output)
        if a.json:a.json.write_text(json.dumps(dict(info=info,events=ev),indent=1)+'\n')
        print(f'{len(ev)} notes -> {a.output}')
    else:
        if not 8000<=a.rate<=192000 or a.channel>a.input_channels or a.seconds is not None and a.seconds<=0:ap.error('invalid stream configuration')
        if a.device and a.device.isdigit():a.device=int(a.device)
        live(a,cues)
if __name__=='__main__':main()
