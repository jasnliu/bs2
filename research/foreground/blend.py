"""Development only. Ensemble neighboring CPU event readers before thresholding."""
from .dev import infer,dev,show,write,D,np
SMALL=['gru-915-e10','gru-417-e10']
LARGE=SMALL+['track-mix-362-e18']
def trial(name,arms):
    sets=[infer(a) for a in arms]
    q={k:np.mean([r[k] for r in sets],axis=0) for k in sets[0]}
    trials=[]
    for rest in (0,1.5,3,5):
        rows=dev(name,[.32,.35,.38,.4,.42,.45,.48,.5,.54,.58],rest=rest,custom=q)
        show(rows);trials+=rows
    write(D/'dev'/(name+'.json'),trials)
if __name__=='__main__':
    trial('dual',SMALL)
    trial('trio',LARGE)
