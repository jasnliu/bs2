"""Tiny local spectrogram-to-foreground frame/onset network; left/right dependencies explicit."""
import torch
from torch import nn
from torch.nn import functional as F
from .features import C,P,FAMILIES
RADIUS=8
class Block(nn.Module):
    def __init__(self,width,t,p):
        super().__init__();self.k=nn.Conv2d(width,width,3,padding=(t,p),dilation=(t,p),groups=width)
        self.mix=nn.Conv2d(width,width,1)
    def forward(self,x):return x+.65*self.mix(F.silu(self.k(x)))
class Net(nn.Module):
    def __init__(self,width=24):
        super().__init__();self.stem=nn.Conv2d(C,width,1)
        self.bias=nn.Parameter(torch.zeros(1,width,1,len(P)));self.role=nn.Embedding(len(FAMILIES),width)
        self.layers=nn.ModuleList(Block(width,t,p) for t,p in [(1,1),(2,2),(4,4),(1,1)])
        self.local=nn.Conv2d(width,2,1)
        # Compare each candidate to the current ensemble's strongest and typical candidates.
        self.context=nn.Sequential(nn.Conv2d(3*width,width,1),nn.SiLU(),nn.Conv2d(width,2,1))
    def forward(self,x,role):
        x=F.silu(self.stem(x)+self.bias+self.role(role)[:,:,None,None])
        for layer in self.layers:x=layer(x)
        pool=torch.cat((x.amax(-1,keepdim=True),x.mean(-1,keepdim=True)),dim=1)
        return self.local(x)+self.context(torch.cat((x,pool.expand(-1,-1,-1,x.shape[-1])),dim=1))
