import argparse,json,sys,time,heapq,queue
from contextlib import ExitStack
from dataclasses import asdict
from pathlib import Path
from .engine import Engine,PROFILES,DEFAULT_PROFILE
from .io import write_midi,process_file

def live(args):
    import sounddevice as sd,rtmidi
    import numpy as np
    eng=Engine(args.rate,args.profile);output=rtmidi.MidiOut()
    if args.port is None:output.open_virtual_port('bs2 foreground')
    else:output.open_port(args.port)
    fifo=queue.Queue(maxsize=8);offs=[];latest={};tzero=None
    events=0;fault=[];stats=[];sent=0;last_pitch=None
    def cb(indata,frames,clock,status):
        if status or fifo.full():
            fault.append(str(status) or 'analysis queue overflow');raise sd.CallbackAbort
        fifo.put_nowait((clock.inputBufferAdcTime,indata[:,args.channel-1].copy()))
    try:
        with ExitStack() as stack:
            statslog=stack.enter_context(args.log.open('x')) if args.log else None
            wav=None
            if args.record:
                import soundfile as sf
                wav=stack.enter_context(sf.SoundFile(args.record,mode='x',samplerate=args.rate,channels=1,format='WAV',subtype='FLOAT'))
            stream=stack.enter_context(sd.InputStream(device=args.device,samplerate=args.rate,blocksize=args.block,channels=args.input_channels,
                            dtype='float32',latency='low',callback=cb))
            print(f'Listening: {args.rate} Hz, block {args.block}, input latency reported {stream.latency*1000:.1f} ms, port {output.get_ports() if args.port is not None else "bs2 foreground (unconnected virtual source)"}. Ctrl-C to stop.',file=sys.stderr,flush=True)
            while not fault and (not args.seconds or tzero is None or stream.time<tzero+args.seconds):
                while offs and offs[0][0]<=time.monotonic():
                    _,pitch,i=heapq.heappop(offs)
                    if latest.get(pitch)==i:output.send_message([0x80,pitch,0]);latest.pop(pitch)
                try:adc,x=fifo.get(timeout=.004)
                except queue.Empty:continue
                if tzero is None:tzero=adc
                if abs(adc-(tzero+sent/args.rate))>max(.03,3*args.block/args.rate):
                    raise RuntimeError('ADC timestamp discontinuity; stopped instead of silently shifting events')
                if not np.isfinite(x).all():raise RuntimeError('nonfinite capture samples; stopped')
                if wav is not None:wav.write(x)
                sent+=len(x)
                for e in eng.feed(x):
                    # True monophonic playback; old scheduled offs cannot cut a reattack.
                    if last_pitch is not None and last_pitch in latest:
                        output.send_message([0x80,last_pitch,0]);latest.pop(last_pitch)
                    output.send_message([0x90,e.p,80]);done=stream.time-tzero
                    events+=1;latest[e.p]=events;last_pitch=e.p;heapq.heappush(offs,(time.monotonic()+.04,e.p,events))
                    stats.append(1000*(done-e.t))
                    if statslog:
                        print(json.dumps(dict(asdict(e),delivered=done)),file=statslog,flush=True)
            if fault:raise RuntimeError('capture stopped: '+fault[0])
    except KeyboardInterrupt:pass
    finally:
        for p in latest:output.send_message([0x80,p,0])
        output.close_port()
    if stats:
        import numpy as np
        print(f'{events} events; estimated onset to MIDI send (not verified physical onset), p50/p95: {np.percentile(stats,[50,95])} ms',file=sys.stderr)

def main():
    ap=argparse.ArgumentParser(prog='bs2');sp=ap.add_subparsers(dest='cmd',required=True)
    f=sp.add_parser('file');f.add_argument('audio',type=Path);f.add_argument('-o','--output',type=Path,required=True);f.add_argument('--json',type=Path);f.add_argument('--paced',action='store_true');f.add_argument('--force',action='store_true')
    l=sp.add_parser('live');l.add_argument('--device',help='PortAudio input device name or numeric index');l.add_argument('--rate',type=int,default=48000);l.add_argument('--port',type=int,help='destination index (default: create unconnected virtual MIDI source)');l.add_argument('--seconds',type=float);l.add_argument('--log',type=Path,help='new JSONL commitment log');l.add_argument('--record',type=Path,help='explicitly save the exact mono input to a new local WAV (off by default)');l.add_argument('--input-channels',type=int,choices=[1,2],default=1);l.add_argument('--channel',type=int,choices=[1,2],default=1,help='one input channel to use, numbered from 1')
    for s in (f,l):s.add_argument('--block',type=int,default=256);s.add_argument('--profile',metavar='NAME',default=DEFAULT_PROFILE,help='override tested default (see profiles)')
    sp.add_parser('devices');sp.add_parser('profiles',help='list experimental decoder comparisons');a=ap.parse_args()
    if a.cmd in ('file','live') and a.profile not in PROFILES:ap.error('unknown profile; run bs2 profiles')
    if a.cmd=='profiles':print(' '.join(PROFILES));return
    if a.cmd=='file':
        outputs=[p.resolve() for p in (a.output,a.json) if p]
        if a.audio.resolve() in outputs or len(set(outputs))<len(outputs):ap.error('output paths must differ from each other and the input')
        if not a.force and any(p.exists() for p in outputs):ap.error('refusing to overwrite; use --force or a new filename')
        for p in outputs:p.parent.mkdir(parents=True,exist_ok=True)
        ev,info=process_file(a.audio,a.profile,a.block,a.paced)
        write_midi(ev,a.output)
        if a.json:a.json.write_text(json.dumps(dict(info=info,events=ev),indent=1)+'\n')
        print(f'{len(ev)} notes -> {a.output}')
    elif a.cmd=='devices':
        import sounddevice as sd,rtmidi
        print(sd.query_devices());print('MIDI destinations:',list(enumerate(rtmidi.MidiOut().get_ports())))
    else:
        if a.channel>a.input_channels or not 1<=a.block<=65536 or not 8000<=a.rate<=192000 or a.seconds is not None and a.seconds<=0:ap.error('invalid channel, rate, block size, or duration')
        outs=[p.resolve() for p in (a.log,a.record) if p is not None]
        if len(set(outs))!=len(outs) or any(p.exists() for p in outs):ap.error('live log/record must be distinct new paths')
        for p in outs:p.parent.mkdir(parents=True,exist_ok=True)
        if a.device is not None and a.device.isdigit():a.device=int(a.device)
        live(a)
if __name__=='__main__':main()
