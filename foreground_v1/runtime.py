"""Opt-in adaptive foreground reader for BS2's existing performed-length transport."""
import numpy as np
from scipy.special import expit
from note_length_v1.stream import Blocks, config
from note_length_v1.model import Net, WEIGHTS as LENGTH_WEIGHTS
from phrasing_v1.decision import Decide
from .features import Reader, PROB
from .model import Classifier, Memory, inputs, WEIGHTS

MODELS = ('gru-915-e10', 'gru-417-e10', 'track-mix-362-e18')
# Minimum score and rest cost. The same evidence deadlines apply to all three.
POLICIES = {'balanced': (.40, 3.), 'clean': (.50, 3.), 'open': (.35, 1.5)}


class Tracker:
    def __init__(self):
        self.memory = Memory()
        self.heads = [Classifier(WEIGHTS / (name + '.npz')) for name in MODELS]

    def predict(self, z):
        x = inputs(z, 'track', self.memory)
        outputs = []
        for head in self.heads:
            a = head.a
            outputs.append(head.forward(np.clip((x-a['mu'])/a['sd'], -6, 6)))
        # Cold start: no waiting for a profile and no trusting an empty one.
        # Run the legacy reader until there are two recent strong anchors.
        return np.mean(outputs,axis=0), self.memory.established


class Gate(Decide):
    def __init__(self, policy):
        threshold, self.rest = POLICIES[policy]
        super().__init__({'threshold':threshold, 'recover':True})

    def select(self, z, logits):
        # The attack and rest heads vote independently. A rest is not a dead
        # period: the very next candidate can win, even on a different source.
        logits, ready = logits
        score = expit(logits[:,0] - self.rest * expit(logits[:,1]))
        score = np.where(ready, score, (z[:,PROB] >= .48).astype('f'))
        return self.take(z, score)


class Decision(Gate):
    def __init__(self, observer, policy):
        super().__init__(policy)
        self.reader = Reader(observer)
        self.tracker = Tracker()

    def push(self, obs):
        z = self.reader.rows(obs)
        if z is None:
            return obs
        return self.select(z, self.tracker.predict(z))


def create(sr, policy='balanced', role='auto'):
    """Fresh, independent session. A fixed cue, if given, applies to the whole input."""
    if policy not in POLICIES:
        raise ValueError('unknown foreground policy: '+str(policy))
    # This is an explicit fall-back to original v1, not a polyphonic piano model.
    bypass = role == 'piano'
    stream = Blocks(sr, 'bs2', 'both', config()['presets']['selected'], 'auto' if bypass else role)
    if not bypass:
        stream.s.net, stream.s.c = release_settings()
        eng = stream.s.ev.eng
        eng.d = Decision(eng.ob, policy)
    return stream


class Blend:
    def __init__(self, old, new, weight):
        self.old, self.new, self.weight = old, new, weight

    def __call__(self, x):
        return self.old(x)*(1-self.weight) + self.new(x)*self.weight


def release_settings():
    # Retain most of v1's ownership evidence: WJD alone over-held same-key piano.
    net = Blend(Net(LENGTH_WEIGHTS/'bs2-ownership.npz'), Net(WEIGHTS/'offset.npz'), .25)
    cfg = dict(config()['presets']['selected'], threshold=.32, shift=-.01)
    return net, cfg
