"""Module PRESENCE: decides who is really in the picture, frame by frame, and gives everybody a number.
`settle` takes out the scraps; once it is clear who is who (IDENTITY), `mend` fills short losses and `number` counts.

The tracker sometimes hands over a scrap (a boot at the edge, a sliver behind somebody) and the pose step turns it into a whole
invented body: those are the ghosts. It also loses people for a few frames: those would blink. Rules, all without fixed pixel sizes:
  1. a frame counts only if enough of the body is visible, compared with the body itself and with the same person around that time
  2. a body mostly outside the picture needs more than that: from a paw or an elbow at the edge the pose step invents somebody
  3. nobody turns upside down and back within a few frames
  4. a loss of up to GAP frames is bridged from the frames before and after, but not across a cut and not if she had left the picture.
     Up to COVERED frames if she could not be seen: somebody else was in front of her on the way from where she was to where
     she comes out
  5. somebody seen for only a moment is not a person and gets no number"""
import numpy as np
from scipy.spatial.transform import Rotation as Rot, Slerp

GAP = 12        # frames that may be bridged (half a second at 24 fps)
COVERED = 60    # frames that may be bridged behind somebody else (two and a half seconds)
FRONT = .5      # share of the body covered by others: somebody stands in front of her
MOSTLY = .6     # share of her main joints behind others on the way: she could not be seen (measured: hidden from .71, not hidden up to .44)
BODY = ((110, 113, .13), (37, 36, .19), (35, 1, .19), (39, 40, .07), (75, 76, .07), (40, 42, .06), (76, 78, .06),
        (2, 3, .11), (18, 19, .11), (3, 4, .08), (19, 20, .08))        # joint, joint, thickness in metres
MOMENT = 6      # fewer real frames than this in one appearance = a scrap
SHARE = .10     # visible part of the body, at least (measured: scraps up to .08, people mostly hidden from .16)
AROUND = 36     # frames before and after that show how much of this person can usually be seen
USUAL = .12     # visible part compared with that, at least
EDGE = .30      # the same for a body with less than half of its main joints in the picture
FLIP, TURN, SPELL = 75, 50, 6      # degrees off her usual direction, degrees from one frame to the next, frames
WHOLE = 24      # frames; whoever is there for less in the whole clip is numbered after all others (in short clips: a third of the longest stay)
MAIN = (1, 2, 3, 18, 19, 37, 39, 40, 75, 76, 110, 113)          # hips, knees, chest, shoulders, elbows, neck, head


def _paper(p, W, H, joints=slice(None)):
    """Joints on the picture, 0..1 inside it: (x, y)."""
    P = p.joints[:, joints] + p.cam[:, None]
    z = np.maximum(P[..., 2], .05)
    return P[..., 0] / z * p.focal[:, None] / W + .5, P[..., 1] / z * p.focal[:, None] / H + .5


def _body_box(p, W, H):
    """Share of the picture taken by the box round the body, per frame."""
    x, y = _paper(p, W, H)
    return np.ptp(np.clip(x, 0, 1), axis=1) * np.ptp(np.clip(y, 0, 1), axis=1)


def _flipped(p, ok):
    """Frames in which the body lies the wrong way round for a moment: it jumps there and jumps back, or that is all there is of it."""
    out = np.zeros_like(ok)
    f = np.flatnonzero(ok)
    if len(f) < 3 * SPELL:
        return out
    up = p.joints[f, 37] - p.joints[f, 1]
    up /= np.maximum(np.linalg.norm(up, axis=1, keepdims=True), 1e-6)
    step = np.degrees(np.arccos(np.clip((up[1:] * up[:-1]).sum(1), -1, 1)))
    jumps = np.flatnonzero((step > TURN) | (np.diff(f) > GAP)) + 1
    jumps = np.r_[0, jumps, len(f)]
    for a, b in zip(jumps[:-1], jumps[1:]):
        if b - a <= SPELL and f[b - 1] - f[a] < SPELL:
            near = np.r_[up[max(0, a - AROUND):a], up[b:b + AROUND]]
            usual = np.median(near, 0)
            off = np.degrees(np.arccos(np.clip(up[a:b] @ usual / max(np.linalg.norm(usual), 1e-6), -1, 1)))
            if (off > FLIP).all():
                out[f[a:b]] = True
    return out


def _real(p, W, H):
    if p.area is None:
        return p.seen.copy()
    ok = p.seen & (p.area > 0) & (p.area >= SHARE * _body_box(p, W, H))
    x, y = _paper(p, W, H, MAIN)
    out = ((x > 0) & (x < 1) & (y > 0) & (y < 1)).mean(1) < .5
    for f in np.flatnonzero(ok):
        near = p.area[max(0, f - AROUND):f + AROUND + 1]
        ok[f] = p.area[f] >= (EDGE if out[f] else USUAL) * np.percentile(near[near > 0], 80)
    p.gone = p.seen & out & ~ok
    p.behind = np.zeros_like(ok) if p.hidden is None else p.seen & ~out & ~ok & (p.hidden >= FRONT)
    return ok


def _runs(seen, gap):
    """Appearances: (first, last) with holes of up to `gap` frames inside."""
    out = []
    for f in np.flatnonzero(seen):
        if out and f - out[-1][1] - 1 <= gap:
            out[-1][1] = f
        else:
            out.append([f, f])
    return out


def _bridge(p, a, b):
    """Fill the frames between a and b (both seen)."""
    t = np.arange(a + 1, b)
    u = ((t - a) / (b - a))[:, None]
    p.cam[t] = p.cam[a] + u * (p.cam[b] - p.cam[a])
    p.focal[t] = p.focal[a] + u[:, 0] * (p.focal[b] - p.focal[a])
    p.joints[t] = p.joints[a] + u[..., None] * (p.joints[b] - p.joints[a])
    for k in range(p.rots.shape[1]):
        p.rots[t, k] = Slerp([a, b], Rot.from_matrix(p.rots[[a, b], k]))(t).as_matrix()
    if p.hidden is not None:
        p.hidden[t] = max(p.hidden[a], p.hidden[b]) if p.behind is None else np.where(p.behind[t], np.maximum(p.hidden[t], FRONT), max(p.hidden[a], p.hidden[b]))
    p.seen[t] = True


def _front(q, t, points, W, H):
    """(points,) bool: which points (metres, camera) lie behind the body of q in frame t."""
    P = q.joints[t] + q.cam[t]
    z = np.maximum(P[:, 2], .05)
    xy = P[:, :2] / z[:, None] * q.focal[t]
    at = points[:, :2] / np.maximum(points[:, 2:], .05) * q.focal[t]
    out = np.zeros(len(points), bool)
    for a, b, r in BODY:
        d = xy[b] - xy[a]
        u = np.clip(((at - xy[a]) @ d) / max(float(d @ d), 1e-9), 0, 1)
        depth = z[a] + u * (z[b] - z[a])
        out |= (np.linalg.norm(at - xy[a] - u[:, None] * d, axis=1) < r / depth * q.focal[t]) & (points[:, 2] > depth)
    return out


def _covered(p, a, b, others, W, H):
    """Share of her main joints behind somebody else on the way from frame a to frame b."""
    A, B = (p.joints[f, MAIN] + p.cam[f] for f in (a, b))
    out = []
    for t in np.unique(np.linspace(a + 1, b - 1, 9).round().astype(int)):
        at = A + (t - a) / (b - a) * (B - A)
        x, y = at[:, 0] / np.maximum(at[:, 2], .05) * p.focal[a] / W, at[:, 1] / np.maximum(at[:, 2], .05) * p.focal[a] / H
        hit = (np.abs(x) > .5) | (np.abs(y) > .5)                # outside the picture counts as covered, too
        for q in others:
            if q.seen[t]:
                hit |= _front(q, t, at, W, H)
        out.append(hit.mean())
    return float(np.mean(out))


def _may(p, a, b, others, size):
    """Can the loss between a and b (both seen) be bridged?"""
    n = b - a - 1
    if n <= GAP:
        return True
    return n <= COVERED and size is not None and _covered(p, a, b, others, size[1], size[0]) >= MOSTLY


def settle(people, size):
    H, W = size
    for p in people:
        p.seen = _real(p, W, H)
    return [p for p in people if p.seen.any()]


def mend(people, cuts=(), size=None):
    cuts, kept = np.asarray(cuts, int), []
    before = [p.copy() for p in people] if size is not None else []
    for k, p in enumerate(people):
        real = np.flatnonzero(p.seen & ~_flipped(p, p.seen))
        few = min(MOMENT, max(1, len(p.seen) // 3))    # a still image or a very short clip has few frames to offer
        p.seen[:] = False
        others = before[:k] + before[k + 1:]
        same = [i + 1 for i, (a, b) in enumerate(zip(real[:-1], real[1:]))
                if b - a - 1 > GAP and not (_whole(p, a, b, cuts) and _may(p, a, b, others, size))]
        for here in np.split(real, same):              # one appearance after the other
            if len(here) < few:
                continue
            p.seen[here] = True
            for a, b in zip(here[:-1], here[1:]):
                if b - a > 1 and _whole(p, a, b, cuts):
                    _bridge(p, a, b)
        if p.seen.any():
            kept.append(p)
    return kept


def _whole(p, a, b, cuts):
    """No cut between a and b, and she has not left the picture."""
    return not ((cuts > a) & (cuts <= b)).any() and (p.gone is None or not p.gone[a + 1:b].any())


def number(people, size):
    """The way anybody would count on the first picture: from left to right. Whoever comes in later follows in order of arrival, short visits last."""
    H, W = size
    whole = min(WHOLE, max((int(p.seen.sum()) for p in people), default=0) / 3)
    first = {id(p): int(np.argmax(p.seen)) for p in people}

    def there(p):
        """At the start: in the very first pictures, or found a moment late although she stands fully in the picture (not walking in at the edge)."""
        f = first[id(p)]
        x = _paper(p, W, H, list(MAIN))[0][f]
        return f <= 2 or (f < GAP and x.min() > 0 and x.max() < 1)
    start = {id(p) for p in people if there(p)}
    at = max((first[i] for i in start), default=0)              # everybody is looked at in the same picture: the camera may be moving

    def place(p):
        f = first[id(p)]
        if id(p) in start:
            on = np.flatnonzero(p.seen)
            f, late = int(on[np.argmin(abs(on - at))]), 0
        else:
            late = f + 1
        return (p.seen.sum() < whole, late, p.cam[f, 0] / max(p.cam[f, 2], 1e-3))
    return sorted(people, key=place)
