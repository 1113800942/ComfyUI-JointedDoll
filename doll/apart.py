"""Module APART: bodies do not stand inside each other. The pose model judges the distance of each person on its own, so two people
one behind the other can end up in the same place. The one who is hidden behind the other moves back along the line of sight,
just far enough; on the picture she stays where she is.
In/out: Person list (after STEADY). `hidden` = share of the body covered by others (None = decide by distance)."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, maximum_filter1d

BODY = (1, 34, 35, 36, 37, 110, 113)        # hip, back, neck, head
ROOM = .30                          # metres between two trunks
MOST = .60                          # never moved further than this


def _trunk(p):
    return p.joints[:, BODY] + p.cam[:, None]


def keep_apart(people):
    if len(people) < 2:
        return people
    F, T = len(people[0].seen), [_trunk(p) for p in people]
    push = np.zeros((len(people), F))
    for i in range(len(people)):
        for j in range(i + 1, len(people)):
            both = np.flatnonzero(people[i].seen & people[j].seen)
            if not len(both):
                continue
            d = np.linalg.norm(T[i][both, :, None] - T[j][both, None], axis=-1).min((1, 2))      # nearest points of the two trunks
            close = d < ROOM
            if not close.any():
                continue
            a, b = both[close], (ROOM - d[close])
            zi, zj = T[i][a, :, 2].mean(1), T[j][a, :, 2].mean(1)
            if people[i].hidden is not None and people[j].hidden is not None:
                # one answer for the whole meeting: who is covered more while they are close
                back = i if np.median(people[i].hidden[a] - people[j].hidden[a]) > 0 else j
            else:
                back = i if np.median(zi - zj) > 0 else j
            gap = (zi - zj) if back == i else (zj - zi)          # how far behind she already is
            need = np.clip(np.sqrt(np.maximum(ROOM ** 2 - np.maximum(d[close] ** 2 - gap ** 2, 0), 0)) - gap, 0, MOST)
            np.maximum.at(push[back], a, need)
    for k, p in enumerate(people):
        if push[k].any():
            s = gaussian_filter1d(maximum_filter1d(push[k], 9), 4)                                # eases in and out
            c = T[k].mean(1)
            p.cam += c * (s / np.maximum(c[:, 2], .5))[:, None]
    return people
