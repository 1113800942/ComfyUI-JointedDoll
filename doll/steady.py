"""Module STEADY: calms the motion of one Person. (1) repairs short recognition blips, (2) smooths jitter. When a limb is hidden behind the body the recogniser may guess a different
pose for a few frames and then come back. A limb that jumps away and returns within `longest` frames is bridged smoothly.
In/out: a Person. Real fast moves are left alone: they do not jump back. Never mixes frames across a cut or a gap."""
import numpy as np
from scipy.signal import savgol_filter
from scipy.spatial.transform import Rotation as Rot, Slerp

F = np.array([1., -1., -1.])
CHAINS = {  # root the limb hangs from, joints that reveal a jump, every joint that moves with the limb
    "armL": (37, (75, 76, 78), tuple(range(75, 110))),
    "armR": (37, (39, 40, 42), tuple(range(39, 74))),
    "legL": (1, (2, 3), tuple(range(2, 18))),
    "legR": (1, (18, 19), tuple(range(18, 34))),
}


def _repair(J, R, jump=32., back=60., longest=12):
    J, R, n = J.copy(), R.copy(), len(J)
    fixed = []
    for name, (root, key, chain) in CHAINS.items():
        C = R[:, root].transpose(0, 2, 1)
        L = np.einsum("nab,nkbc->nkac", C, R[:, chain])
        O = np.einsum("nab,nkb->nka", C, (J[:, chain] - J[:, [root]]) * F)
        K = [chain.index(k) for k in key]
        ang = lambda a, b: np.degrees(np.arccos(np.clip((np.einsum("kab,kab->k", L[a][K], L[b][K]) - 1) / 2, -1, 1))).max()
        i = 1
        while i < n:
            if ang(i - 1, i) > jump:
                a = i - 1
                ends = [e for e in range(i + 1, min(n, i + longest + 1)) if ang(e - 1, e) > jump and ang(a, e) < back]
                if ends:
                    b = ends[0]
                    t = np.arange(a + 1, b)
                    u = (t - a) / (b - a)
                    for c in range(len(chain)):
                        L[a + 1:b, c] = Slerp([a, b], Rot.from_matrix(L[[a, b], c]))(t).as_matrix()
                        O[a + 1:b, c] = O[a, c] + u[:, None] * (O[b, c] - O[a, c])
                    fixed.append((name, a + 1, b - 1))
                    i = b
            i += 1
        P = R[:, root]
        R[:, chain] = np.einsum("nab,nkbc->nkac", P, L)
        J[:, chain] = np.einsum("nab,nkb->nka", P, O) * F + J[:, [root]]
    return J, R, fixed


def _smooth(J, R, cam, window=7):
    n = len(J)
    w = min(window, n if n % 2 else n - 1)
    if w < 5:
        return J, R, cam
    f = lambda x: savgol_filter(x, w, 2, axis=0, mode="interp")
    u, _, vt = np.linalg.svd(f(R))
    d = np.sign(np.linalg.det(u @ vt))
    u[..., -1] *= d[..., None]
    return f(J), u @ vt, f(cam)


def spans(p, leap=.5):
    """Runs of frames without a gap or a cut (a body cannot move half a metre sideways in one frame)."""
    out, a = [], None
    for f in range(len(p.seen)):
        cut = a is not None and p.seen[f] and np.abs((p.cam[f] - p.cam[f - 1])[:2]).max() > leap
        if a is not None and (not p.seen[f] or cut):
            out.append((a, f))
            a = None
        if a is None and p.seen[f]:
            a = f
    return out + ([(a, len(p.seen))] if a is not None else [])


def steady(p):
    for a, b in spans(p):
        J, R, _ = _repair(p.joints[a:b], p.rots[a:b])
        p.joints[a:b], p.rots[a:b], p.cam[a:b] = _smooth(J, R, p.cam[a:b])
    return p
