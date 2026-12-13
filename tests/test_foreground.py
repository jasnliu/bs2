from research.foreground.score import grade

def test_foreground_counts():
    rr=[dict(t=t,p=60,dur=d) for t,d in [(1,.2),(1.5,.5),(3,.2),(3.3,.2)]]
    # Octave substitution, correct repeated pitch held too long, piano intrusion, miss, censored.
    pred=[(1,1.2,72,False),(1.5,2.3,60,False),(2.4,2.6,50,False),(3.3,3.5,60,True)]
    m,_,_,_=grade(rr,pred,.9,3.6,True)
    assert (m['extras'],m['misses'],m['wrong'],m['joint'])==(1,1,1,2)
    assert (m['rests'],m['attacks'],m['broken'],m['touched'])==(2,1,1,1)
    assert (m['long_rests'],m['repeat_ok'],m['handoff_wrong'])==(1,2,1)
    assert abs(m['occupied_s']-.44)<1e-8
    assert not m['length_ok']

def test_gap_with_no_new_attack_is_not_necessarily_silent():
    rr=[dict(t=t,p=62,dur=.2) for t in (1,2)]
    m,_,_,_=grade(rr,[(1,2,62,False)],.95,2.3)
    assert not m['attacks'] and m['touched']==1 and m['broken']==0
    assert abs(m['occupied_s']-m['core_s'])<1e-8

import numpy as np
import pytest
from foreground_v1.runtime import create, POLICIES, release_settings
from note_length_v1.stream import Blocks, config
from research.foreground.matrix import gather, release, defaults
from research.foreground.render import pair


def line(sr):
    x = np.zeros(round(3.75*sr),'f')
    for j,p in enumerate([62,64,64,67,70,66,64,62,65]):
        start = round(sr*(.1+.34*j))
        t = np.arange(int(.25*sr))/sr
        phase = 2*np.pi*440*2**((p-69)/12)*t
        x[start:start+len(t)] += (.22*np.minimum(1,t/.01)*np.exp(-t*2)*
             sum(np.sin(k*phase)/k for k in range(1,7))).astype('f')
    return x


def run(engine,x,block):
    return [e for i in range(0,len(x),block) for e in engine.feed(x[i:i+block])] + engine.finish()


def test_replay_partition_prefix_and_lookahead():
    sr = 48000
    x = line(sr)
    direct = run(create(sr),x,480)
    assert len(direct) >= 6 and run(create(sr),x,1733)==direct
    cut = sr*2
    changed=x.copy();changed[cut:]=0
    prefix=lambda ev: [e for e in ev if e['commit_sample']<=cut]
    assert prefix(direct) == prefix(run(create(sr),changed,257))
    for e in direct[::2]:
        assert e['type']=='note_on' and 'duration_s' not in e
        assert 0 <= e['commit_sample']/sr-e['decision_s']+.0001 <= .0101
    assert all(a['source_sample']<=b['source_sample'] for a,b in zip(direct,direct[1:]))


@pytest.mark.parametrize('sr',[16000,22050,44100,48000])
def test_batched_scorer_identical_to_public_stream(sr):
    x=line(sr);h=round(sr*.01)
    n=len(x)//h*h
    matrix=gather([x[:n]],sr)
    for policy,(v,raw) in matrix.items():
        if policy=='v1':
            engine=Blocks(sr,'bs2','both',config()['presets']['selected'])
            cfg=defaults()
        else:
            engine=create(sr,policy)
            cfg=release_settings()
        rows=release(v,raw,sr,len(x),dict(test=cfg))['test']
        assert len(rows)>=2 and rows==list(pair(run(engine,x,4096)))


def test_piano_bypass_and_input_safety():
    sr=22050;x=line(sr)
    legacy=Blocks(sr,'bs2','both',config()['presets']['selected'])
    assert run(create(sr,role='piano'),x,460)==run(legacy,x,115)
    with pytest.raises(ValueError):create(sr,policy='fallback')
    with pytest.raises(ValueError):list(create(sr).feed([0,np.nan]))
    assert not run(create(sr),np.zeros(sr,dtype='f'),372)
