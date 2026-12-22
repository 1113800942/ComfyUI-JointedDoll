"""Module HORIZON: where the studio wall meets the floor in every frame, so the room follows the camera of the original.
In: per frame the height of the floor under the person furthest back (share of the picture, nan = nobody), cuts. Out: one line per frame.
The line rests while people only dance on the spot and moves smoothly when the camera zooms or tilts."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d

REST = .03          # the line stays put while the feet stay within this share of the picture height
BEHIND = .035       # the wall starts this far behind the feet
AHEAD = 20          # frames the line looks ahead and back
LOW, HIGH = -.3, 1.3    # above the picture: the camera looks down on somebody lying, only floor is seen


def _follow(y):
    out = np.empty_like(y)
    x = y[0]
    for i, v in enumerate(y):
        x = min(max(x, v - REST), v + REST)
        out[i] = x
    return out


def lines(feet, cuts=()):
    y = np.asarray(feet, float)
    out = np.full(len(y), .84)
    edges = [0, *sorted(int(c) for c in cuts if 0 < c < len(y)), len(y)]
    rest = None
    for a, b in zip(edges[:-1], edges[1:]):
        ok = np.flatnonzero(np.isfinite(y[a:b]))
        if not len(ok):
            out[a:b] = .84 if rest is None else rest
            continue
        s = np.interp(np.arange(b - a), ok, y[a:b][ok]).clip(max=HIGH + .1)
        s = .5 * (_follow(s) + _follow(s[::-1])[::-1])           # never more than REST away from the feet
        s = minimum_filter1d(s, 2 * AHEAD + 1, mode="nearest")   # already up when a fast zoom gets there, so no foot stands on the wall
        out[a:b] = np.clip(gaussian_filter1d(s, AHEAD / 2.5, truncate=2.5, mode="nearest") - BEHIND, LOW, HIGH)
        rest = out[b - 1]
    return out
