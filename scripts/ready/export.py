"""Export a trusted locally trained compact state dict. Export dependencies are not runtime dependencies."""
import argparse,sys
from pathlib import Path
from snapshot import ROOT
sys.path.insert(0,str(ROOT))
import torch
from readyline.net import Net
from readyline.features import C,P
def main():
    ap=argparse.ArgumentParser();ap.add_argument('weights',type=Path);ap.add_argument('out',type=Path);a=ap.parse_args()
    m=Net().eval();m.load_state_dict(torch.load(a.weights,weights_only=True,map_location='cpu'));torch.set_num_threads(1)
    torch.onnx.export(m,(torch.randn(1,C,36,len(P)),torch.tensor([0])),a.out,input_names=['audio','role'],output_names=['logits'],dynamic_axes={'audio':{2:'frames'},'logits':{2:'frames'}},opset_version=17,dynamo=False)
if __name__=='__main__':main()
