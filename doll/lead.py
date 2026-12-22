"""Module LEAD: finds the lead by itself. In: numbered people. Out: her place in the list.
It chooses a person, not a place: once chosen she is followed wherever she goes. Every frame has one vote and shares it out: the bigger, the nearer to the middle and the less covered somebody is, the larger her part.
Whoever has most votes after the whole clip is the lead, so one frame, a close-up of somebody else or a late entrance decides nothing."""
import numpy as np

CHEST = 110             # joint that says where the body is in the picture
MIDDLE = .30            # distance from the middle, as a share of the width, at which being central counts for about a third


def find(people, size):
    H, W = size
    if not people:
        return None
    part = np.zeros((len(people), len(people[0].seen)))
    for i, p in enumerate(people):
        on = np.flatnonzero(p.seen)
        at = p.joints[on, CHEST] * [1, 1, 1] + p.cam[on]
        z = np.maximum(at[:, 2], 1e-3)
        big = (p.focal[on] / z / H) ** 2                         # area she takes in the picture
        side = (at[:, 0] / z * p.focal[on]) / W                  # 0 = middle, .5 = edge
        free = 1 - (p.hidden[on] if p.hidden is not None else 0) * .8
        part[i, on] = big * np.exp(-(side / MIDDLE) ** 2) * free + 1e-9
    votes = (part / np.maximum(part.sum(0), 1e-12)).sum(1)
    return int(np.argmax(votes)) if votes.max() > 0 else None

