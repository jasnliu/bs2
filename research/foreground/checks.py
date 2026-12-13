"""Release receipts: paired delivery, file/MIDI equivalence and per-solo counts."""
import csv
import numpy as np
from .panel import ROOT, D, read, write, sha
from .results import load
from .transport import BASE, CUTS, log, reference, match, validate

def delivery():
    out=[]
    for idx,start in CUTS:
        rr=reference(idx,start,14)
        pairs=[]
        for version in ('v1','balanced'):
            ons=log(BASE/(idx+'-'+version)/'rx.jsonl')[::2]
            links=match([r['t'] for r in rr],[a['t'] for a in ons])
            pairs.append({j:ons[k] for j,k in links if rr[j]['p']==ons[k]['p']})
        for j in sorted(set(pairs[0])&set(pairs[1])):
            a,b=pairs[0][j],pairs[1][j]
            delay=(b['rx']-a['rx'])*1000
            commit=(b['commit_sample']-a['commit_sample'])/48
            out.append([1000*(a['rx']-rr[j]['t']),1000*(b['rx']-rr[j]['t']),delay,commit,delay-commit])
    write(D/'common-latency.json',dict(count=len(out),columns=[
          'v1_ms','balanced_ms','delta_ms','commit_delta_ms','compute_delta_ms'],rows=out))
    print('Common exact notes',len(out),'median, p95 (ms)',np.percentile(out,[50,95],axis=0).round(2))

def verify():
    for line in (D/'freeze.sha256').read_text().splitlines():
        digest,p=line.split('  ',1)
        assert sha(ROOT/p)==digest,p
    for version in ('v1','balanced'):
        p=D/'live'/('195-'+version)
        ev=log(p.with_suffix('.jsonl'));ns=read(p.with_suffix('.json'))
        validate(p.with_suffix('.mid'),ns,ev)
        raw=read(D/'events'/version/'auto/195.json')['notes']
        expected=[[r['onset_sample'],r['offset_sample'],r['pitch'],int(r['length_status']=='censored')] for r in ns]
        assert expected==raw
        print(version,'file = MIDI = batched for',len(raw),'pairs')

def table():
    fields='N joint matched extras misses wrong length_ok repeats repeat_ok rests attacks broken touched core_s occupied_s returns_ok long_rests long_attacks handoffs handoff_ok'.split()
    dest=D/'paired.csv'
    with dest.open('w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['panel','song','melid','family','piano_credit','policy',*fields])
        for split in ('val','held','later'):
            for name in ('v1','balanced','open','clean'):
                for r in load(split,name):
                    values=[round(r['counts'].get(k,0),5) for k in fields]
                    w.writerow([split,r['song'],int(r['key'][1:]),r['family'],int(r['piano']),name,*values])
    print(dest)

if __name__=='__main__':
    verify();delivery();table()
