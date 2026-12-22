"""Module IDENTITY: recognises people who come back, so they keep their number and colour.
In: Person list after PRESENCE, with `look` = (frames, colours by part of the body, faces) of every few frames, or None; cuts.
Out: Person list with one Person for everybody. Without `look` nothing changes.

First cut, then compare. The follower gives a new number to somebody who was out of the picture and sometimes hands an old number
to somebody else, so its numbers only count within one piece: no gap, no camera cut, no sudden change of looks, no jump into
the place where somebody else was a moment ago. Then (rules of
the H3MD Director's keyframe step, after Zhang et al., "Tracking Persons-of-Interest via Unsupervised Representation Adaptation"):
  1. the clip teaches itself what tells its people apart: two halves of one piece are one person, two pieces on screen together
     are two people. Each cue (hair, sleeves, shoes, face ...) counts as much as it separates these two in THIS clip
  2. pieces are joined, most alike first; never two seen together, never when somebody else fits as well
  3. there are as many people as were on screen together; a smaller piece joins the one it is clearly closest to. If that is
     not clear, it belongs to whoever was in that place just before or after, then to whoever went behind somebody a moment
     ago and has not come out yet; otherwise it stays a person of its own"""
import numpy as np

JOIN = .5                   # 0 = as alike as two different people of this clip, 1 = as alike as one person
FLOOR = .30                 # enough while there are more groups than people
DOUBT = .20                 # no joining if somebody else fits within this
CLEAR = .45                 # a small piece joins the closest person if that one is ahead of the next by this
CHANGE, SIDE = -.15, 4      # looks change inside a piece: the sides score below CHANGE, with SIDE looks on each
FEW = 4                     # fewer looks than this teach nothing
SHARE = 12                  # frames two pieces may have in common and still be one person (half a second: pictures that melt into each other)
TWICE, SHORT = .15, 36      # two bodies nearer than this (metres), for at most so many frames, are one person followed twice
NEXT = 12                   # frames; a longer hole ends a piece
LOST = 48                   # frames; so long somebody may stay behind somebody else
WEIGHT = 24                 # frames; only people seen for this long can put a match in doubt
STEP = .30                  # metres; no further than this from one frame to the next is the same place
AWAY = .60                  # metres sideways or up; further than this from one frame to the next, into somebody else's place: the number changed hands
FRONT = .5                  # share of the body covered by others: somebody stands in front of her
BODY = (1, 34, 35, 36, 37, 110, 113)        # hip, back, neck, head
PRIOR = 6                   # so many made-up examples stand in for a clip that teaches little: (different, spread, same)
MADE_UP = {"colour": (.45, .18, .80), "face": (.05, .10, .60)}


def _unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


def _mean(x):
    """Mean over looks of (looks, parts, numbers), unit length; a part never seen stays nan."""
    x = _unit(x)
    ok = np.isfinite(x).all(-1)
    s = np.where(ok[..., None], x, 0).sum(0)
    return np.where(ok.any(0)[:, None], _unit(s), np.nan)


class _Look:
    """Looks of one piece (or of a part of it), and how alike two of them are, cue by cue; nan = cannot say."""

    def __init__(self, colour, face):
        self.colour, self.face, self.n = colour, face, len(colour)
        self.mc, self.mf = _mean(colour), _mean(face[:, None])

    def part(self, a, b):
        return _Look(self.colour[a:b], self.face[a:b])

    def cues(self, other):
        return np.concatenate([(self.mc * other.mc).sum(-1), (self.mf * other.mf).sum(-1)])


class _Scale:
    """What likeness means in this clip."""

    def __init__(self, looks, together):
        same = [x.part(0, x.n // 2).cues(x.part(x.n // 2, x.n)) for x in looks if x.n >= 2 * FEW]
        other = [looks[i].cues(looks[j]) for i, j in together]
        C = looks[0].mc.shape[0] + 1
        lo, sd, hi = np.array([MADE_UP["colour"]] * (C - 1) + [MADE_UP["face"]]).T

        def learn(x, m):
            x = np.asarray(x, float).reshape(-1, C)
            ok = np.isfinite(x)
            n = ok.sum(0) + PRIOR
            mean = (np.where(ok, x, 0).sum(0) + PRIOR * m) / n
            return mean, (np.where(ok, np.square(np.where(ok, x, 0) - mean), 0).sum(0) + PRIOR * sd ** 2) / n
        self.lo, v0 = learn(other, lo)
        self.hi, v1 = learn(same, hi)
        self.w = np.maximum(self.hi - self.lo, 0) / (.5 * (v0 + v1))

    def __call__(self, a, b):
        c = a.cues(b)
        ok = np.isfinite(c)
        full = ((self.hi - self.lo) * self.w)[ok].sum()
        return float(((c - self.lo) * self.w)[ok].sum() / full) if full > 1e-6 else np.nan


def _handed(people):
    """Per number the frames in which it jumps from one person to another: far from where it was, right where another number was.
    What everybody does at once is the camera and does not count; nor does depth, which the pose step often gets wrong in a crowd."""
    F = len(people[0].seen)
    at = np.stack([p.joints[:, BODY].mean(1) + p.cam for p in people])
    last = np.full(len(people), -99)
    out = [[] for _ in people]
    for f in range(F):
        here = [k for k, p in enumerate(people) if p.seen[f]]
        both = [k for k in here if f - last[k] <= NEXT]
        if len(both) > 1:
            step = np.stack([at[k, f] - at[k, last[k]] for k in both])
            camera = np.median(step, 0)
            for k, d in zip(both, step):
                if np.linalg.norm((d - camera)[:2]) > AWAY and any(
                        q != k and f - last[q] <= 2 and np.linalg.norm(at[k, f] - at[q, last[q]] - camera) < STEP for q in range(len(people))):
                    out[k].append(f)
        last[here] = f
    return out


def _pieces(people, cuts, handed):
    out = []
    for k, p in enumerate(people):
        f = np.flatnonzero(p.seen)
        if not len(f):
            continue
        edge = {int(x) for x in f[1:][np.diff(f) > NEXT]} | {int(c) for c in cuts} | set(handed[k])
        for r in np.split(f, np.searchsorted(f, sorted(edge))):
            if len(r):
                out.append((k, int(r[0]), int(r[-1]) + 1))
    return out


def _open(x):
    """All zero = not seen = nan."""
    x = x.astype(np.float32)
    return np.where(x.any(-1, keepdims=True), x, np.nan)


def _look(p, a, b):
    f, colour, face = p.look
    i = (f >= a) & (f < b)
    return f[i], _Look(_open(colour[i]), _open(face[i]))


def _trim(people, pieces):
    """First and last frame of a piece are frames in which somebody is there."""
    out = []
    for k, a, b in pieces:
        f = np.flatnonzero(people[k].seen[a:b]) + a
        if len(f):
            out.append((k, int(f[0]), int(f[-1]) + 1))
    return out


def _split(people, piece, scale):
    """Cut a piece where somebody else takes over."""
    k, a, b = piece
    f, x = _look(people[k], a, b)
    best = None
    for j in range(SIDE, x.n - SIDE + 1):
        s = scale(x.part(0, j), x.part(j, x.n))
        if s < CHANGE and (best is None or s < best[0]):
            best = (s, int(f[j]))
    return [piece] if best is None else _split(people, (k, a, best[1]), scale) + _split(people, (k, best[1], b), scale)


def _shared(people, pieces):
    """(pieces, pieces) frames in which both are there, each in a place of her own."""
    out = np.zeros((len(pieces), len(pieces)), int)
    for i, (k, a, b) in enumerate(pieces):
        for j, (l, c, d) in enumerate(pieces[:i]):
            x, y = max(a, c), min(b, d)
            if x < y:
                p, q = people[k], people[l]
                f = np.flatnonzero(p.seen[x:y] & q.seen[x:y]) + x
                same = int((_trunk(p, f, q, f) < TWICE).sum())
                out[i, j] = out[j, i] = len(f) - (same if same <= SHORT else 0)
    return out


def _trunk(p, f, q, g):
    """Metres between the trunk of p in frames f and that of q in frames g."""
    return np.linalg.norm((p.joints[f][:, BODY] - q.joints[g][:, BODY]).mean(1) + p.cam[f] - q.cam[g], axis=1)


def _runs_on(people, pieces, handed):
    """(pieces, pieces) 2 = one goes on where the other stops, by the follower's number or in the same place;
    1 = one went behind somebody shortly before the other came out from behind somebody; 0 = neither."""
    out = np.zeros((len(pieces), len(pieces)), int)
    at = [np.flatnonzero(people[k].seen[a:b]) + a for k, a, b in pieces]

    def covered(p, a, b):
        """Was somebody in front of her around these frames?"""
        a, b = max(a, 0), max(b, 0)
        return p.behind is not None and (p.behind[a:b].any() or (p.hidden[a:b] * p.seen[a:b] >= FRONT).any())

    for i, (k, a, b) in enumerate(pieces):
        for j, (l, c, d) in enumerate(pieces):
            if i == j:
                continue
            if k == l:
                p = people[k]
                scraps = 0 if p.behind is None else int(p.behind[b:max(b, c)].sum())     # the follower still had her
                near = 0 <= c - b - scraps <= NEXT and not any(b <= f <= c for f in handed[k])
            else:                                                # beginning and end of j next to a frame of i
                near = False
                for e, side in ((c, -1), (d - 1, 1)):
                    f = at[i][(side * (at[i] - e) > 0) & (side * (at[i] - e) <= 3)]
                    if len(f) and _trunk(people[k], f[-1:] if side < 0 else f[:1], people[l], [e])[0] < STEP:
                        near = True
            if near:
                out[i, j] = out[j, i] = 2
            elif not out[i, j] and 0 <= c - b <= LOST and covered(people[k], b - 3, b + 6) and covered(people[l], c - 6, c + 3):
                out[i, j] = out[j, i] = 1
    return out


def group(pieces, looks, shared, runs_on, scale, most):
    """Which pieces are one person: list of index lists. most = people on screen together."""
    P = len(pieces)
    like = np.array([[np.nan if i == j else scale(looks[i], looks[j]) for j in range(P)] for i in range(P)])
    n = np.sqrt([max(1, x.n) for x in looks])
    lasts = [b - a >= WEIGHT for _, a, b in pieces]

    def score(g, h):
        """Two short visits prove little: whoever comes for a moment is compared with the long pieces of the others."""
        g, h = ([i for i in a if lasts[i] or not any(lasts[i] for i in a)] for a in (g, h))
        x, w = like[np.ix_(g, h)], np.outer(n[g], n[h])
        ok = np.isfinite(x)
        return float((x[ok] * w[ok]).sum() / w[ok].sum()) if ok.any() else np.nan

    length = lambda g: sum(pieces[i][2] - pieces[i][1] for i in g)

    def met(g, h):
        return shared[np.ix_(g, h)].sum() > SHARE

    sets, small = [[i] for i in range(P) if looks[i].n >= FEW], [[i] for i in range(P) if looks[i].n < FEW]
    while len(sets) > 1:
        S = len(sets)
        M = np.array([[g is h or met(g, h) for h in sets] for g in sets])
        X = np.array([[np.nan if M[i, j] else score(sets[i], sets[j]) for j in range(S)] for i in range(S)])
        long = [length(g) >= WEIGHT for g in sets]
        todo = sorted(((X[i, j], i, j) for i in range(S) for j in range(i + 1, S) if X[i, j] >= FLOOR), reverse=True)
        pair = None
        for s, i, j in todo:
            if s < JOIN and S <= most and s - np.nanmax([0, *np.delete(X[i], j), *np.delete(X[:, j], i)]) < DOUBT:
                continue                                         # enough people already: only if nobody else comes near
            if any(long) and not (long[i] or long[j]):
                continue                                         # two short visits first have to find somebody we know
            # somebody who was seen together with the partner fits as well: not clear which
            if any(long[c] and M[c, y] and c != y and not M[c, x] and X[x, c] > s - DOUBT for x, y in ((i, j), (j, i)) for c in range(S)):
                continue
            pair = (i, j)
            break
        if pair is None:
            break
        sets[pair[0]] += sets.pop(pair[1])
    sets.sort(key=lambda g: -length(g))
    people, rest = sets[:most], sets[most:] + small
    for g in sorted(rest, key=length, reverse=True):
        free = [h for h in people[:most] if not met(g, h)]
        ranked = sorted(((score(g, h), i) for i, h in enumerate(free) if np.isfinite(score(g, h))), reverse=True)
        ahead = ranked[0][0] - (ranked[1][0] if len(ranked) > 1 else 0) if ranked else 0
        if ranked and ranked[0][0] > FLOOR and ahead >= (DOUBT if ranked[0][0] > JOIN else CLEAR):
            free[ranked[0][1]].extend(g)                         # clearly this one
        else:
            people.append(g)
    # what is still open: whoever was there just before or after, then whoever is still behind somebody
    for how in (2, 1):
        for g in sorted(people[most:], key=length):
            near = [(np.nan_to_num(score(g, h), nan=0.), i) for i, h in enumerate(people)
                    if h is not g and not met(g, h) and length(h) >= length(g) and runs_on[np.ix_(g, h)].max() == how]
            near.sort(reverse=True)
            if near and (how == 2 or (near[0][0] > CHANGE and (len(near) == 1 or near[0][0] - near[1][0] >= DOUBT))):
                people[near[0][1]].extend(g)
                people = [h for h in people if h is not g]
    # strangers who came more than once
    left = people[most:]
    while True:
        pairs = [(score(g, h), i, j) for i, g in enumerate(left) for j, h in enumerate(left[:i]) if not met(g, h) and score(g, h) >= JOIN]
        if not pairs:
            break
        _, i, j = max(pairs)
        left[j] += left.pop(i)
    people = people[:most] + left
    return people


def _fits(q, p, frames):
    """Which frames of p can fill holes of q: in the middle of what q already has, only a body in the same place."""
    have = np.flatnonzero(q.seen)
    ok = np.ones(len(frames), bool)
    for i, f in enumerate(frames):
        j = np.searchsorted(have, f)
        if 0 < j < len(have) and have[j] - have[j - 1] <= NEXT + 1:
            near = have[j - 1] if f - have[j - 1] <= have[j] - f else have[j]
            ok[i] = _trunk(q, [near], p, [f])[0] < AWAY
    return ok


def recognise(people, cuts=(), second=24):
    if len(people) < 2 or any(p.look is None for p in people):
        return people
    handed = _handed(people)
    pieces = _pieces(people, cuts, handed)
    looks = [_look(people[k], a, b)[1] for k, a, b in pieces]
    big = [i for i, x in enumerate(looks) if x.n >= FEW]
    shared = _shared(people, pieces)
    met = [(i, j) for i in big for j in big if i < j and shared[i, j] > SHARE]
    scale = _Scale(looks, met)
    pieces = _trim(people, [q for p in pieces for q in _split(people, p, scale)])
    looks = [_look(people[k], a, b)[1] for k, a, b in pieces]
    crowd = np.sort(np.sum([p.seen for p in people], 0))[::-1]
    most = max(1, int(crowd[min(second, len(crowd)) - 1]))       # on screen together for at least a second
    out = []
    for g in group(pieces, looks, _shared(people, pieces), _runs_on(people, pieces, handed), scale, most):
        q = people[pieces[g[0]][0]].copy()
        q.seen[:] = False
        for n in ("gone", "behind"):                             # what the follower saw of her just before and after each piece
            if getattr(q, n) is not None:
                here = np.zeros_like(q.seen)
                for k, a, b in (pieces[i] for i in g):
                    here[max(0, a - LOST):b + LOST] |= getattr(people[k], n)[max(0, a - LOST):b + LOST]
                setattr(q, n, here)
        for i in sorted(g, key=lambda i: pieces[i][1] - pieces[i][2]):                             # longest first; the others fill what is open
            k, a, b = pieces[i]
            f = np.flatnonzero(people[k].seen[a:b] & ~q.seen[a:b]) + a
            q.take(people[k], f[_fits(q, people[k], f)])
        out.append(q)
    return out
