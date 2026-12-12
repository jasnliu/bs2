import json
from snapshot import DATA
from align_ready import process
x=json.loads((DATA/'snapshot.json').read_text());records=[r for r in x['candidates'] if r['status']=='candidate' and r['jt'] is not None];files={f['vid']:f for f in x['files']};out=[]
for k in range(0,90,5):
    a,b=records[k],records[k+17];f=files[a['vid']]
    assert a['vid']!=b['vid'] and a['trackid']!=b['trackid']
    # Keep the real recording's likely offset but deliberately use the wrong performance's notes.
    r=process((f,dict(b,jt=a['jt'],solostart_sec=a['jt'])));out.append(dict(file=f['vid'],wrong_melid=r['melid'],audit=r['audit']))
(DATA/'decoys.json').write_text(json.dumps(out,indent=1)+'\n');print(sum(r['audit']!='insufficient independent timing evidence' for r in out),'of',len(out),'incorrect pairings passed')
