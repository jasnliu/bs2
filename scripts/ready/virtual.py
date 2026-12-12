"""Independent real-time arrival clock for a ready ensemble recording. Private silent capture-only PCM.
The actual ALSA MIDI receiver is monitored; never open a physical capture, playback or MIDI destination."""
import argparse,json,os,subprocess,time,sys
from pathlib import Path
import numpy as np,rtmidi,soundfile as sf
from scipy import signal
from snapshot import ROOT,DATA
sys.path.insert(0,str(ROOT))
from bs2.score import score,match
from readyline.transport import process
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--key',required=True);ap.add_argument('--cond',choices=['clean','p12'],default='clean');ap.add_argument('--soloist',default='auto');ap.add_argument('--timing',choices=('quick','balanced','confirm'),default='balanced');ap.add_argument('--name',required=True);args=ap.parse_args()
    d=ROOT/'runs'/args.name;d.mkdir(exist_ok=False);lib=ROOT/'build/libasound_module_pcm_ready2.so'
    subprocess.run(['gcc','-O2','-fPIC','-DPIC','-shared',str(ROOT/'native/replay_pcm.c'),'-lasound','-o',str(lib)],check=True)
    conf=d/'alsa.conf';conf.write_text(f'pcm_type.bs2replay {{ lib "{lib}" }}\npcm.bs2replay {{ type bs2replay hint {{ show on description "bs2 replay only" }} }}\npcm.!default {{ type bs2replay }}\nseq.default {{ type hw }}\n')
    src=DATA/'stress'/args.key;yy,sr=sf.read(src/(args.cond+'.wav'),dtype='f');rf=json.loads((src/'ref.json').read_text())
    rate=48000;y=signal.resample_poly(yy,320,147).astype('f');assert sr==22050
    y.astype('<f4').tofile(d/'input.raw');sf.write(d/'input.wav',y,rate,subtype='FLOAT')
    env=dict(os.environ,ALSA_CONFIG_PATH=str(conf),BS2_REPLAY_RAW=str(d/'input.raw'),BS2_REPLAY_CLOCK=str(d/'epoch'),JACK_NO_START_SERVER='1')
    rc=rtmidi.MidiIn();ports=rc.get_ports()
    if any('bs2 foreground' in p for p in ports):raise RuntimeError('existing MIDI source would make this test ambiguous')
    got=[];rc.set_callback(lambda msg,_:got.append((time.monotonic_ns(),msg[0])))
    with (d/'live.log').open('w') as log:
        proc=subprocess.Popen([str(ROOT/'stage.sh'),'live','--device','bs2replay','--soloist',args.soloist,'--timing',args.timing,'--seconds','14.15','--record',str(d/'captured.wav'),'--log',str(d/'events.jsonl')],env=env,stdout=log,stderr=log)
        try:
            st=time.monotonic()
            while proc.poll() is None and time.monotonic()-st<8:
                p=[i for i,s in enumerate(rc.get_ports()) if 'bs2 foreground' in s and s not in ports]
                if p:rc.open_port(p[0]);break
                time.sleep(.003)
            proc.wait(timeout=24)
        finally:
            if proc.poll() is None:proc.kill();proc.wait()
            rc.close_port()
    if proc.returncode:raise RuntimeError((d/'live.log').read_text()[-1500:])
    ep=(d/'epoch').read_text().splitlines();assert len(ep)==1;epoch=int(ep[0]);ons=[((ns-epoch)/1e9,msg[1]) for ns,msg in got if msg[0]&240==144 and msg[2]]
    log=[json.loads(s) for s in (d/'events.jsonl').read_text().splitlines()];cap,cs=sf.read(d/'captured.wav',dtype='f');assert cs==rate and len(cap)>=len(y) and np.array_equal(y,cap[:len(y)])
    assert [e['p'] for e in log]==[p for _,p in ons],'MIDI receiver differs from log'
    offline,_=process(d/'input.wav',args.soloist,timing=args.timing);a=[(e['t'],e['p'],e['ready']) for e in offline];b=[(e['t'],e['p'],e['ready']) for e in log if e['ready']<=len(y)/rate+1e-9];assert a==b,'file vs live mismatch'
    for i,e in enumerate(log):e['delivered']=ons[i][0]
    s=score(rf['notes'],log,rf['intervals']);lat=s['latency_ms']
    assert lat
    out=dict(key=args.key,condition=args.cond,role=args.soloist,timing=args.timing,input='private 48 kHz ALSA PCM through PortAudio, actual independent ALSA sequencer receiver',physical=False,block=256,capture_bit_identical=True,file_live_events_equal=True,recording_sample_zero='independently timed in the PCM',midi_ons=len(ons),midi_offs=sum((m[0]&240)==128 for ns,m in got),reference=s['verified'],joint=s['joint'],extras=s['extras'],matched=s['matched'],receiver_ms_p50=float(np.median(lat)),receiver_ms_p95=float(np.percentile(lat,95)),receiver_ms_max=float(max(lat)),measured_ms=lat)
    (d/'result.json').write_text(json.dumps(out,indent=1));print({k:v for k,v in out.items() if k!='measured_ms'})
if __name__=='__main__':main()
