"""Candidate evidence from the *existing* ReadyLine analysis window.

For candidate i the parent has computed logits through i+3 using input through
i+3+RADIUS. Do not use additional logits or any data beyond that bound.
"""
import numpy as np
from note_length_v1.model import piano_bank
from phrasing_v1.observe import I, PIT, WIDTH
from phrasing_v1.decision import Context, Net, scores
from phrasing_v1.runtime import PKG, settings
from readyline.features import C, P
from readyline.runtime import RADIUS

# Layout: parent observation + parent context + parent probability, then timbre features.
PROB = WIDTH + 9
ACOUSTIC = PROB + 1
PAST = 20
FUTURE = 3 + RADIUS


class Window:
    """Pass through ONNX once, keeping the trailing window and its real right context."""
    def __init__(self, runner):
        self.runner = runner
        self.parts = []
        self.history = np.zeros((PAST, len(P), C), 'f')
        self.start = -PAST
        self.right = None

    def run(self, x, role):
        self.parts.append(x[RADIUS:-RADIUS].copy())
        self.right = x[-RADIUS:].copy()
        return self.runner.run(x, role)

    def collect(self, obs):
        if not self.parts:
            assert not len(obs)
            return None
        x = np.concatenate([self.history, *self.parts, self.right])
        self.parts.clear()
        start = self.start
        self.history = x[-PAST-RADIUS:-RADIUS].copy()
        self.start += len(x) - PAST - RADIUS
        if not len(obs):
            return None
        i = obs[:, I].astype(int) - start
        p = obs[:, PIT].astype(int)
        assert i.min() >= 12 and i.max() + FUTURE < len(x)
        return describe(x, i, p)


def describe(x, i, p):
    # Profile changes after a transient, not a requirement that a note last 110 ms.
    v = x[i[:, None] + np.arange(-11, FUTURE+1), p[:, None]]
    pre, edge, body, late = [v[:, a:b].mean(1) for a,b in ((2,9),(11,14),(15,19),(19,23))]
    both = v[:, 13:22].mean(1)
    raw = (pre, edge, body, late)
    changes = (body-pre, late-edge, v[:, 12:22].std(1))
    # Piano resemblance is continuous, never a veto. Use the v1 release templates.
    amp = np.expm1(5*both[:, :8])
    amp /= np.maximum(.0001, np.linalg.norm(amp, axis=1, keepdims=True))
    sim = np.einsum('ijk,ik->ij', piano_bank()[p], amp)
    shape = both[:, :8] - both[:, :8].mean(1, keepdims=True)
    cols = [*raw, *changes, shape, amp, sim.max(1), sim.mean(1)]
    # New chord? Measure simultaneous competitors, not just the strongest partial.
    reg = np.arange(len(P))
    far = abs(reg[None, :] - p[:, None]) > 2
    for offset in (2, 9):
        a = x[i + offset]
        atk = a - x[i-5]
        for field in (a[:, :, :8].mean(2), a[:, :, 8:].mean(2),
                      atk[:, :, :8].mean(2), atk[:, :, 8:].mean(2)):
            at = field[np.arange(len(p)), p]
            rival = np.where(far, field, -10.)
            cols.extend((at, at - rival.max(1), at - field.mean(1),
                         (rival > at[:,None]).sum(1) / len(P)))
    return np.column_stack(cols).astype('f')


class Reader:
    """One passive tap upstream of the immutable release head."""
    def __init__(self, observer):
        self.window = Window(observer.runner)
        observer.runner = self.window
        self.ctx = Context()
        self.cfg = settings('both')[1]
        self.net = Net(PKG/'weights/bs2-both.npz')

    def rows(self, obs):
        timbre = self.window.collect(obs)
        if not len(obs):
            return None
        z = self.ctx.enrich(obs)
        prior = scores(z, self.cfg, self.net)
        return np.column_stack((z, prior, timbre))
