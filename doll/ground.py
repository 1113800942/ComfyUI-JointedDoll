"""Module GROUND: where the floor is in every frame. It follows the supporting foot (the recogniser's distance to the camera drifts,
so one fixed floor would leave the feet floating); in a jump the floor stays where the feet left it.
`level` finds which way is up, `floors` where the ground is.
In: per frame the lowest points of both feet (n,2,3), floor direction. Out: list of (normal, point)."""
import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d


def level(contacts, up, slack=.03, trust=.6, most=12.):
    """Better floor direction for the whole clip: the one in which both feet stand at the same height whenever they stand.
    The soles alone are some degrees off, enough to pull the shadow away from one foot in a wide stance.
    contacts: (n,2,3); frames with a raised foot hardly count, few frames change little."""
    e = np.asarray(contacts, float)
    e = e[:, 1] - e[:, 0]
    u = up.copy()
    for _ in range(30):
        w = 1 / (1 + (e @ u / slack) ** 2)
        d = np.linalg.solve((e * w[:, None]).T @ e + trust * np.eye(3), -((e * w[:, None]).T @ e) @ up)
        u = up + d - up * (d @ up)
        u /= np.linalg.norm(u)
    turn = np.degrees(np.arccos(np.clip(u @ up, -1, 1)))
    if turn > most:                                              # more than that is not an error of the soles
        u = up + (u - up) * most / turn
        u /= np.linalg.norm(u)
    return u


def floors(contacts, up, body=None, near=.07, hold=12):
    """body: (n,3) lowest point of the rest of the body; it carries her when she kneels, sits or lies."""
    C = np.asarray(contacts, float)
    h = C @ up                                                   # height of both feet
    if body is not None:
        C = np.concatenate([C, np.asarray(body, float)[:, None]], 1)
    low = (C @ up).min(1)
    env = minimum_filter1d(low, 2 * hold + 1, mode="nearest")
    air = low - gaussian_filter1d(env, hold / 2, mode="nearest") > .16   # both feet clearly off the floor
    t = np.arange(len(low))
    base = np.interp(t, t[~air], low[~air]) if (~air).any() else low
    N = []
    for c, hh, lo in zip(C, h, low):
        n, e = up, c[1] - c[0]
        L = np.linalg.norm(e)
        k = np.clip((1.6 * near - (max(hh) - lo)) / (.6 * near), 0, 1) if L > .15 else 0   # both feet stand: floor touches both
        n = up - k * (up @ (e / max(L, 1e-6))) * e / max(L, 1e-6)
        N.append(n / np.linalg.norm(n))
    N = gaussian_filter1d(np.array(N), 1.2, axis=0, mode="nearest")
    N /= np.linalg.norm(N, axis=1, keepdims=True)
    P = C[t, (C @ up).argmin(1)] + (base - low)[:, None] * up
    return list(zip(N, P))


def lowest(foot, up, scale):
    """Contact point of one foot: middle of the lowest few millimetres of its sole."""
    h = foot @ up
    return foot[h <= h.min() + .004 * scale].mean(0)
