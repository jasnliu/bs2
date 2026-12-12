"""Fit pointwise shared-pitch network on generated mixtures only. CPU; deploy as plain NumPy."""
import sys,argparse
from pathlib import Path
import numpy as np
import torch
from torch import nn
ROOT=Path(__file__).resolve().parents[1]
ap=argparse.ArgumentParser();ap.add_argument('folders',nargs='+');ap.add_argument('--epochs',type=int,default=10);ap.add_argument('--output',required=True);a=ap.parse_args()
torch.manual_seed(1234);torch.set_num_threads(4);rg=np.random.default_rng(243)
files=[f for name in a.folders for f in sorted((ROOT/'data/train/derived'/name).glob('*.npz'))]
assert files and not Path(a.output).exists()
def read(f):
 with np.load(f) as z:return torch.from_numpy(z['x'].astype('f')),torch.from_numpy(z['y'].astype(np.int64))
x,_=read(files[0]);mu=x.mean(0);sd=x.std(0).clamp_min(.12)
model=nn.Sequential(nn.Linear(x.shape[1],80),nn.ReLU(),nn.Linear(80,48),nn.ReLU(),nn.Linear(48,6))
opt=torch.optim.AdamW(model.parameters(),lr=.0016); cw=torch.tensor([1.,2.4,2.4,2.4,2.4])
for ep in range(a.epochs):
 losses=[]
 if ep==int(a.epochs*.7):
  for pg in opt.param_groups:pg['lr']*=.45
 for f in rg.permutation(files):
  x,y=read(f);x=(x-mu)/sd
  for ind in torch.randperm(len(x)).split(1536):
   z=model(x[ind]);typ,at=y[ind].T
   loss=nn.functional.cross_entropy(z[:,:5],typ,weight=cw)+.42*nn.functional.binary_cross_entropy_with_logits(z[:,5],at.float(),weight=torch.where(typ>0,1.,.1),pos_weight=torch.tensor(3.))
   opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
 print(ep,round(np.mean(losses),4),flush=True)
w={'mean':mu.numpy(),'std':sd.numpy()}
for k,l in zip('ABC',model[::2]):
 w[k]=l.weight.detach().numpy().T;w[k.lower()]=l.bias.detach().numpy()
np.savez(a.output,**w)
