import sys
from pathlib import Path
import numpy as np,torch
from torch import nn
root=Path(__file__).resolve().parents[1];dest=root/'models/scene.npz'
assert not dest.exists();ds=sorted((root/'data/train/derived/scene').glob('*.npz'))
rg=np.random.default_rng(752);torch.manual_seed(825);torch.set_num_threads(4)
def get(p):
 with np.load(p) as z:return torch.from_numpy(z['x'].astype('f')),torch.from_numpy(z['t'].astype('int64')+1),torch.from_numpy(z['a'].astype('f'))
x,_,_=get(ds[0]);mu=x.mean((0,1));sd=x.std((0,1)).clamp_min(.12);net=nn.Sequential(nn.Linear(len(mu),64),nn.ReLU(),nn.Linear(64,32),nn.ReLU(),nn.Linear(32,2))
opt=torch.optim.AdamW(net.parameters(),lr=.0013)
for ep in range(12):
 losses=[]
 if ep in (6,9):
  for v in opt.param_groups:v['lr']*=.55
 for fn in rg.permutation(ds):
  x,t,a=get(fn);x=(x-mu)/sd
  for ind in torch.randperm(len(x)).split(144):
   q,at=net(x[ind]).unbind(-1);target=t[ind];rows=torch.arange(len(ind))
   logits=torch.cat((torch.zeros(len(ind),1),q),dim=1)
   main=nn.functional.cross_entropy(logits,target,reduction='none')*(1+.45*a[ind]);v=(target>0)
   ons=nn.functional.binary_cross_entropy_with_logits(at[rows,(target-1).clamp_min(0)],a[ind],reduction='none',pos_weight=torch.tensor(4.))
   loss=main.mean()+.35*(ons*v).mean()+.08*torch.nn.functional.softplus(at).mean()
   opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
 print(ep,round(float(np.mean(losses)),4),flush=True)
v={'mean':mu.numpy(),'std':sd.numpy()}
for k,l in zip('ABC',net[::2]):v[k]=l.weight.detach().numpy().T;v[k.lower()]=l.bias.detach().numpy()
np.savez(dest,**v)
