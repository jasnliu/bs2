"""Small note-level voice model. Only NumPy/SciPy and the installed BS2 reader at runtime."""
from pathlib import Path
import numpy as np
from scipy.special import expit, logit
from phrasing_v1.observe import I, PIT, ACT, PEAK, SHIFT
from .features import PROB, ACOUSTIC

WEIGHTS = Path(__file__).with_name('weights')


class Memory:
    """Two interruptible timbre tracks: likely lead and likely backing.

    Updating on *observations*, not output notes, allows a new player to be
    learned even if the decoder initially distrusts the handoff.
    """
    def __init__(self):
        self.templates = np.zeros((3, 20), 'f')
        self.last = np.full(3, -10000)
        self.pitch = np.zeros(3, 'f')
        self.count = np.zeros(3, int)

    def push(self, z):
        # Relative harmonic amplitudes, local prominence and later decay.
        a = z[:, ACOUSTIC:]
        amp = (a[:,24:32] + a[:,36:44]) * .5
        shape = np.column_stack((amp - amp.mean(1, keepdims=True),
                                 a[:,32:36], a[:,36:44]-a[:,24:32]))
        cent = np.empty((len(z), 3, 20), 'f')
        meta = np.empty((len(z), 3, 3), 'f')
        for i,row in enumerate(z):
            t = int(row[I])
            age = t-self.last
            cent[i] = self.templates
            meta[i,0] = np.minimum(age,400)
            meta[i,1] = np.abs(self.pitch-row[PIT])
            meta[i,2] = self.count
            if not row[PEAK]:
                continue
            # Short/slow foreground anchors, plus a distinct bed of weak peaks.
            if row[PROB] > .62 and row[ACT] > .45:
                tracks = (0,1)
            elif row[PROB] < .32:
                tracks = (2,)
            else:
                continue
            for k in tracks:
                if age[k] < 5:
                    continue
                if age[k] > (200, 650, 500)[k]:
                    self.count[k] = 0
                self.count[k] += 1
                alpha = 1. / min(self.count[k], (4,18,12)[k])
                self.templates[k] += alpha*(shape[i]-self.templates[k])
                self.pitch[k] += alpha*(row[PIT]-self.pitch[k])
                self.last[k] = t
        # Stale/cold evidence is neutral, not a penalty or a forced rest.
        self.established = (meta[:,2,1] >= 2) & (meta[:,0,1] < 400)
        valid = (meta[:,2] >= 2) & (meta[:,0] < 400)
        dif = (cent-shape[:,None,:])*valid[:,:,None]
        dist = np.abs(dif)
        m = np.stack((np.log1p(meta[:,0]), np.minimum(meta[:,1],24)*valid,
                      np.minimum(meta[:,2],5), dist[:,:,:8].mean(2),
                      dist[:,:,8:12].mean(2), dist[:,:,12:].mean(2)),axis=1)
        return np.column_stack((m.reshape(len(z),-1), dif[:,1], dif[:,2],
                                dist[:,1,:12]-dist[:,2,:12]))


def inputs(z, arm, memory=None):
    # Never learn file position, source ID, lineup, or time relative to a solo boundary.
    x = np.column_stack((z[:,1:SHIFT],z[:,SHIFT+1:ACOUSTIC],
                         logit(np.clip(z[:,PROB],.001,.999))))
    if arm == 'parent':
        return x
    x = np.column_stack((x,z[:,ACOUSTIC:]))
    if arm == 'track':
        return np.column_stack((x,memory.push(z)))
    if arm == 'acoustic':
        return x
    raise ValueError(arm)


class Classifier:
    def __init__(self, path):
        with np.load(path,allow_pickle=False) as data:
            self.a = dict(data)
        self.arm = str(self.a['arm'])
        self.memory = Memory()
        self.hidden = np.zeros(32, 'f')

    def __call__(self, z):
        a = self.a
        x = np.clip((inputs(z,self.arm,self.memory) - a['mu']) / a['sd'], -6, 6)
        return self.forward(x)

    def recurrent(self, x):
        a = self.a
        u = x @ a['weight_ih_l0'] + a['bias_ih_l0']
        out = np.empty((len(x), 32), 'f')
        for i, row in enumerate(u):
            past = self.hidden @ a['weight_hh_l0'] + a['bias_hh_l0']
            gates = expit(row[:64] + past[:64])
            update = gates[32:]
            new = np.tanh(row[64:] + gates[:32] * past[64:])
            self.hidden = new + update * (self.hidden - new)
            out[i] = self.hidden
        return np.column_stack((x, out))

    def forward(self, x):
        a = self.a
        for i in ('1','2'):
            if i == '2' and 'weight_ih_l0' in a:
                x = self.recurrent(x)
            x = x @ a['w'+i] + a['b'+i]
            x *= expit(x)
        return x @ a['w3'] + a['b3']
