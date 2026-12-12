"""Train only on designated train WAVs. No held notes/audio or metrics are opened."""
import argparse,csv,json,sys,time,hashlib,random
from pathlib import Path
from snapshot import ROOT,DATA,sha
sys.path.insert(0,str(ROOT))
import numpy as np,torch
from torch.nn import functional as F
from readyline.net import Net
from readyline.features import P,FAMILY,FAMILIES
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--steps',type=int,default=2200);ap.add_argument('--threads',type=int,default=4);ap.add_argument('--dir',type=Path,default=ROOT/'runs/ready2-fit');ap.add_argument('--resume',type=Path);ap.add_argument('--kit',action='store_true');a=ap.parse_args();a.dir.mkdir(exist_ok=False)
    np.random.seed(421);rng=np.random.default_rng(422 if a.kit else 421);torch.manual_seed(421);torch.set_num_threads(a.threads);torch.set_num_interop_threads(1)
    rows=[r for r in csv.DictReader((DATA/'manifest.csv').open()) if r['split']=='train' and r['status']=='accepted'];sets=[];families=[]
    for r in rows:
        dest=DATA/'features'/r['key'];y=np.load(str(dest)+'.y.npz');role=FAMILIES.index(FAMILY[r['instrument']]);sets.append((np.load(str(dest)+'.x.npy',mmap_mode='r'),y['active'],y['on'],y['weight'],y['mask'],role));families.append(role)
    loud=[np.load(str(DATA/'features'/r['key'])+'.loud.npy',mmap_mode='r') for r in rows] if a.kit else []
    (a.dir/'training.json').write_text(json.dumps(dict(keys=[r['key'] for r in rows],manifest=sha(DATA/'manifest.csv'),seed=421,args=sys.argv,families=FAMILIES),indent=1))
    model=Net().to(memory_format=torch.channels_last);opt=torch.optim.AdamW(model.parameters(),lr=.0012 if a.resume else .0027,weight_decay=.002)
    if a.resume:model.load_state_dict(torch.load(a.resume,weights_only=True,map_location='cpu'))
    # Temper instrument imbalance without treating every note of the shortest solo as independent.
    cnt=np.bincount(families);prob=np.array([np.sqrt(len(x[0]))/(cnt[x[-1]]**.35) for x in sets]);prob/=prob.sum()
    bs,T=8,112;tick=time.perf_counter()
    for step in range(1,a.steps+1):
        X=[];A=[];O=[];Weight=[];M=[];role=[]
        for idx in rng.choice(len(sets),bs,p=prob):
            x,act,on,ww,msk,rr=sets[idx]
            if loud and rng.random()<.42:x=loud[idx]
            j=rng.integers(0,len(x)-T+1);s=slice(j,j+T)
            aug=int(rng.integers(-3,4)) if rng.random()<.66 else 0
            inp=np.roll(np.array(x[s],dtype='f4'),aug,axis=1)
            if aug>0:inp[:,:aug]=0
            if aug<0:inp[:,aug:]=0
            inp*=rng.uniform(.87,1.13,(1,1,inp.shape[-1])).astype('f')
            X.append(inp);aa=np.where(act[s]>=0,act[s]+aug,-1);oo=np.where(on[s]>=0,on[s]+aug,-1)
            A.append(np.where((aa<0)|(aa>=len(P)),len(P),aa));O.append(np.clip(oo,0,len(P)-1));Weight.append(np.where((oo>=0)&(oo<len(P)),ww[s],0));M.append(msk[s]);role.append(0 if rng.random()<.40 else rr)
        x=torch.from_numpy(np.stack(X).transpose(0,3,1,2)).contiguous(memory_format=torch.channels_last);a0=torch.from_numpy(np.stack(A).astype('i8'));o=torch.from_numpy(np.stack(O).astype('i8'))
        w=torch.from_numpy(np.stack(Weight).astype('f'));mask=torch.from_numpy(np.stack(M));mask[:,:8]=False;mask[:,-8:]=False
        pred=model(x,torch.tensor(role));fr,ob=pred[:,0],pred[:,1]
        logits=F.pad(fr,(0,1),value=0.)
        fl=F.cross_entropy(logits.flatten(0,1),a0.flatten(),reduction='none').reshape_as(a0)
        # Weighted binary cross entropy on each onset/pitch cell with Gaussian targets (no note-end labels at inference).
        labels=torch.zeros_like(ob).scatter(2,o[:,:,None],w[:,:,None])
        loss=(fl*mask).sum()/mask.sum().clamp_min(1)
        ol=(F.softplus(ob)*(1-labels)+F.softplus(-ob)*labels*32).mean(-1)
        loss+=2*(ol*mask).sum()/mask.sum().clamp_min(1)
        opt.zero_grad(set_to_none=True);loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),3.);opt.step()
        if step==1400:
            for g in opt.param_groups:g['lr']=.0006 if a.resume else .0012
        if step%100==0:
            print(step,round(loss.item(),3),round(time.perf_counter()-tick,1),flush=True)
        if step in (400,1000,1600,a.steps):
            torch.save(model.state_dict(),a.dir/f'model-{step}.pt')
if __name__=='__main__':main()
