"""Third round: learned event history vs explicit foreground/backing prototypes."""
import time
import torch
from torch import nn
from torch.nn.functional import binary_cross_entropy_with_logits
import numpy as np
from .fit import load
from .panel import D,write

class Head(nn.Module):
    def __init__(self,width):
        super().__init__()
        self.dense=nn.Sequential(nn.Linear(width,64), nn.SiLU(), nn.Dropout(.17))
        self.rnn=nn.GRU(64,32,batch_first=True)
        self.out=nn.Sequential(nn.Linear(96,32),nn.SiLU(),nn.Dropout(.1),nn.Linear(32,3))
    def forward(self,x):
        u=self.dense(x)
        h,_=self.rnn(u)
        return self.out(torch.cat((u,h),-1))

def train(seed=915,epochs=18):
    torch.set_num_threads(1);torch.set_num_interop_threads(1);torch.manual_seed(seed)
    x,y,w=load('track',['train','piano'])
    mu=x.mean(0,dtype='d').astype('f');sd=np.maximum(x.std(0),.012)
    x-=mu;x/=sd;np.clip(x,-6,6,out=x)
    X,Y,W=map(torch.from_numpy,(x,y,w))
    model=Head(x.shape[1]);opt=torch.optim.AdamW(model.parameters(),lr=.003,weight_decay=.02)
    wt=torch.tensor([1.,.5,.32])
    t0=time.time();log=[]
    for ep in range(1,epochs+1):
        if ep==13:opt.param_groups[0]['lr']=.00085
        # Consecutive observation blocks; random cut positions. Crossing a training
        # song boundary sometimes requires recovering a new source without a reset.
        order=torch.arange(len(X)//48*48).roll(int(torch.randint(0,48,()))).reshape(-1,48)
        losses=[]
        for rows in torch.randperm(len(order)).split(96):
            ix=order[rows];z=model(X[ix]+.03*torch.randn(len(ix),48,x.shape[1]))
            loss=(W[ix]*(binary_cross_entropy_with_logits(z,Y[ix],reduction='none')*wt).sum(-1)).mean()
            opt.zero_grad(set_to_none=True);loss.backward();opt.step()
            losses.append(loss.item())
        log.append(float(np.mean(losses)))
        print(ep,round(log[-1],5),round(time.time()-t0,1),flush=True)
        if ep in (4,10,epochs):
            a=dict(arm='track',mu=mu,sd=sd)
            for i,layer in enumerate([model.dense[0],model.out[0],model.out[3]],1):
                a['w'+str(i)]=layer.weight.detach().numpy().T
                a['b'+str(i)]=layer.bias.detach().numpy()
            for k,v in model.rnn.named_parameters():
                a[k]=v.detach().numpy().T
            dest=D/'fit'/f'gru-{seed}-e{ep}.npz'
            np.savez(dest,**a)
            from foreground_v1.model import Classifier
            model.eval()
            with torch.no_grad():expected=model(X[:600][None])[0].numpy()
            got=Classifier(dest).forward(x[:600])
            np.testing.assert_allclose(expected,got,atol=3e-5)
            model.train()
    write(D/'fit'/f'gru-{seed}.json',dict(seed=seed,loss=log))

if __name__=='__main__':train()
