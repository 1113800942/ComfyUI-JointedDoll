"""Module REST: which way is up when somebody does not stand on her feet (kneels, sits on the floor, lies, goes on all fours).
In: camera-space points of the body in a few frames. Out: floor direction, or None if she stands and the soles know better.
A body at rest lies on the floor so that it does not tip over: of all likely camera tilts that one is taken in which the weight is above
what touches the floor, much of the body touches it, and the camera is not tilted more than needed."""
import numpy as np
from scipy.spatial import ConvexHull, QhullError

LEVEL = np.array([0., -1., 0.])                                 # camera space: +Y down, +Z away
WEIGHT = {1: .22, 37: .22, 110: .05, 113: .08, 3: .09, 19: .09, 2: .06, 18: .06, 4: .03, 20: .03, 40: .02, 76: .02, 42: .015, 78: .015}
LEGS = ((3, 4), (19, 20))                                       # knee, ankle
TOUCH, OFF = .045, .33                                          # metres: counts as touching; further beside her feet than this nobody stands
STANDS = .3                                                     # share of frames on the feet that is enough to trust the soles


def _outside(q, pts):
    """How far q lies outside the area covered by pts (2D); negative = inside."""
    if len(pts) < 3:
        return np.linalg.norm(pts - q, axis=1).min()
    try:
        h = ConvexHull(pts, qhull_options="QJ")
    except QhullError:
        return np.linalg.norm(pts - q, axis=1).min()
    d = (h.equations[:, :2] @ q + h.equations[:, 2]).max()
    if d <= 0:
        return d
    v = pts[h.vertices]
    w = np.roll(v, -1, 0) - v
    t = np.clip(((q - v) * w).sum(1) / np.maximum((w * w).sum(1), 1e-9), 0, 1)
    return np.linalg.norm(v + t[:, None] * w - q, axis=1).min()


def _flat(up):
    a = np.cross(up, [0., 0., 1.])
    a /= np.linalg.norm(a)
    return np.stack([a, np.cross(up, a)], 1)


def _weight(J):
    return sum(w * J[i] for i, w in WEIGHT.items()) / sum(WEIGHT.values())


def stands(J, body, feet, up=LEVEL):
    """On her feet (or sitting on something with the feet on the floor)?"""
    leg = max((J[k] - J[a]) @ up / max(np.linalg.norm(J[k] - J[a]), 1e-6) for k, a in LEGS)
    h = feet @ up
    if leg < .5 or h.min() > (body @ up).min() - .01:
        return False
    A = _flat(up)
    return _outside(_weight(J) @ A, feet[h < h.min() + TOUCH] @ A) < OFF


def _cost(J, body, feet, high, up, pitch, roll):
    hb, hf, A = body @ up, feet @ up, _flat(up)
    low = min(hb.min(), min(J[a] @ up for _, a in LEGS) - .06)   # toes may hang below: the recogniser likes to bend them down
    on = hb < low + TOUCH
    far = np.linalg.norm(body[on & high] - J[1], axis=1)
    alone = .4 * (pitch > 20 and (not len(far) or far.max() < .3))      # lying or leaning back: something above the hips should touch as well
    pts = np.concatenate([body[on], feet[hf < low + TOUCH]]) if (hf < low + TOUCH).any() else body[on]
    off = max(_outside(_weight(J) @ A, pts @ A), 0) if len(pts) else 1.
    return 6 * min(off, .5) - 6 * min(on.mean(), .25) + .9 * (max(pitch, 0) / 35) ** 2 + (min(pitch, 0) / 12) ** 2 + .25 * (roll / 8) ** 2 + alone


def from_above(up):
    """The camera looks down so much that only floor is behind the body, no wall."""
    return np.degrees(np.arctan2(-up[2], -up[1])) > 25


def tilt(frames, high):
    """frames: (joints, body points, foot points) of some frames; high: which body points are above the hips."""
    grid = [(p, r) for p in range(-20, 75, 5) for r in (-8, 0, 8)]
    ups = []
    for p, r in grid:
        a, b = np.radians(p), np.radians(r)
        ups.append(np.array([np.sin(b), -np.cos(a) * np.cos(b), -np.sin(a) * np.cos(b)]))
    total = [np.mean([_cost(J, b, f, high, u, p, r) for J, b, f in frames]) for (p, r), u in zip(grid, ups)]
    return ups[int(np.argmin(total))]
