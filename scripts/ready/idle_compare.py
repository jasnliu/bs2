import json,sys,time
from dataclasses import asdict
import numpy as np,soundfile as sf
from snapshot import ROOT,DATA
sys.path.insert(0,str(ROOT))
from readyline.transport import Performance
from bs2.score import score
def main():
    d=DATA/'stress/m196';q=json.loads((d/'idle6-p12.json').read_text());y,sr=sf.read(d/'idle6-p12.wav',dtype='f');rf=json.loads((d/'ref.json').read_text())
    orig,sr2=sf.read(d/'roll6-p12.wav',dtype='f');assert sr==sr2 and np.allclose(y,orig,rtol=0,atol=1e-6)
    eng=Performance(sr,'trombone');ev=[];done=0;prior=0
    for b in q['timing']:
        n=round(b['output_end']*sr);t=time.perf_counter();ee=eng.feed(y[prior:n]);wall=time.perf_counter()-t
        prior=n;done=max(done,np.ceil(b['arrival']*sr/256)*256/sr)+b['cost']+wall
        ev.extend(dict(asdict(e),delivered=done) for e in ee)
    s=score(rf['notes'],ev,rf['intervals']);assert s['matched'];out=dict(key='m196',condition='p12',joint=s['joint'],verified=s['verified'],extras=s['extras'],p50=np.median(s['latency_ms']),p95=np.percentile(s['latency_ms'],95),stem_waveform_reproduced=True)
    (ROOT/'runs/ready2-idle6.json').write_text(json.dumps(out,indent=1));print(out)
if __name__=='__main__':main()
