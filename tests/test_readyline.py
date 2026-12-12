from pathlib import Path
import sys,json
import numpy as np,pytest,soundfile as sf
from readyline.runtime import StageEngine,Runner,batched,decode_fast,WEIGHTS,Confirmation,confirmed_logits
from readyline.features import RATE,HOP,P,FAMILIES,file_features,Frames
from readyline.transport import Performance,read_cues
from bs2.io import write_midi
ROOT=Path(__file__).resolve().parents[1]
@pytest.fixture(scope='module')
def signal():
    # Deterministic non-private tone. Include silence, repeated attacks, noisy underlay, pitch changes.
    y=np.zeros(RATE*4,'f');rng=np.random.default_rng(7);y+=rng.normal(0,.0008,len(y)).astype('f')
    for j,p in enumerate((63,63,67,70,72,70,63)):
        st=round((.3+.39*j)*RATE);dt=np.arange(round(.20*RATE))/RATE;f=440*2**((p-69)/12)
        y[st:st+len(dt)]+=(np.exp(-dt*3)*np.minimum(1,dt/.008)*(.2*np.sin(2*np.pi*f*dt)+.12*np.sin(4*np.pi*f*dt)+.04*np.sin(6*np.pi*f*dt))).astype('f')
    return y
def test_features_are_sample_partition_invariant(signal):
    ff=Frames();split=np.concatenate([ff.push(signal[j:j+367]) for j in range(0,len(signal),367)]);assert np.allclose(split,file_features(signal),rtol=1e-6,atol=2e-6)
def run(e,y,block):return [(ev.t,ev.p,ev.ready) for i in range(0,len(y),block) for ev in e.feed(y[i:i+block])]
@pytest.mark.parametrize('confirm',[False,True])
def test_vectorization_and_no_future_revision(signal,confirm):
    runner=Runner(WEIGHTS);cfg=json.loads((ROOT/'models/readyline-v2.json').read_text())['cue'];th=cfg['threshold']
    def mk():
        e=StageEngine(RATE,'sax',runner=runner,threshold=th)
        if confirm:e.dec=Confirmation(e.dec)
        return e
    normal=run(mk(),signal,256);assert normal==run(mk(),signal,517)
    changed=signal.copy();cut=2*RATE;changed[cut:]=changed[cut:][::-1]
    assert [x for x in normal if x[2]<=2]==[x for x in run(mk(),changed,256) if x[2]<=2]
    z=batched(runner,file_features(signal),FAMILIES.index('sax'));fast=decode_fast(confirmed_logits(z) if confirm else z,th)
    assert len(normal)>0 and len(normal)==len(fast)
    assert np.allclose(normal,[(x['t'],x['p'],x['ready']+(8*HOP/RATE if confirm else 0)) for x in fast],atol=1e-9,rtol=0)
def test_silence_and_bass_cue(signal):
    perf=Performance(RATE,'sax',[(2.,'bass')])
    assert run(Performance(RATE,'auto'),np.zeros(RATE*2,'f'),256)==[]
    a=run(perf,signal,409);assert all(t<r and 0<=p<=127 for t,p,r in a)
    assert a==run(Performance(RATE,'sax',[(2.,'bass')]),signal,256)
    bass=run(Performance(RATE,'bass'),signal[2*RATE:],409)
    assert np.allclose([v for v in a if v[0]>=2],[(t+2,p,r+2) for t,p,r in bass])
def test_bad_cue_sheet(tmp_path):
    p=tmp_path/'cues.json';p.write_text('[{"t":2,"soloist":"sax"},{"t":1,"soloist":"bass"}]')
    with pytest.raises(ValueError):read_cues(p)
def test_boost_identity_and_no_overwrite(tmp_path,signal):
    sys.path.insert(0,str(ROOT/'scripts/ready'));from mix_drums import render
    a=tmp_path/'a.wav';b=tmp_path/'b.wav';d=tmp_path/'d.wav'
    sf.write(a,signal,RATE,subtype='FLOAT');sf.write(b,signal*.25,RATE,subtype='FLOAT');g=render(a,b,d,6.02059991328)
    assert np.allclose(sf.read(d)[0],g*1.25*signal,atol=1e-6)
    with pytest.raises(ValueError):render(a,b,d,0)
