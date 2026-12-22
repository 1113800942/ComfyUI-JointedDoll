"""Module POSE: hangs a jointed doll on one person (forward kinematics).
In: doll data + joints, rotations and camera of one frame. Out: camera-space vertices.
Only place that knows the skeleton layout. The doll keeps its own proportions; bone directions come from the person."""
import numpy as np
import torch

F = np.array([1., -1., -1.])
Y = np.array([0., 1., 0.])


def _half(a, b):
    u, _, vt = np.linalg.svd(a + b)
    if np.linalg.det(u @ vt) < 0:
        u[:, -1] *= -1
    return u @ vt


def _turn(u, to, k):
    """Rotation that brings direction u the fraction k of the way to `to`."""
    ax = np.cross(u, to)
    s = np.linalg.norm(ax)
    if s < 1e-6 or k <= 0:
        return np.eye(3)
    ax, th = ax / s, np.arctan2(s, u @ to) * k
    K = np.array([[0, -ax[2], ax[1]], [ax[2], 0, -ax[0]], [-ax[1], ax[0], 0]])
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def body_scale(d, joints):
    """Size of the doll for this person in one frame (use the median of a clip, so it never grows or shrinks)."""
    J = joints * F
    ln = lambda a, b: np.linalg.norm(a - b)
    mid = lambda a, b: .5 * (a + b)
    legs = sum(ln(J[a], J[b]) for a, b in ((2, 3), (3, 4), (18, 19), (19, 20))) / 2
    return (legs + ln(mid(J[2], J[18]), J[37]) + ln(J[37], J[110]) + ln(J[110], J[113])) / float(d["height"])


def _sole(d, rots, i):
    return rots[d["n_drv"][i]] @ d["rest_r"][d["n_drv"][i]].T @ Y


def sole_up(d, rots):
    """Which way is up, as both soles see it (camera space)."""
    u = sum(_sole(d, rots, i) for i in d["feet"]) + Y
    return u / np.linalg.norm(u) * F


LEG = ((2, 3, 4), (18, 19, 20))                                 # hip, knee, ankle: right leg, left leg as the skeleton counts them


def _folded(J, up, i):
    """0..1: the shin lies instead of standing (kneeling, sitting on the floor, lying)."""
    _, k, a = LEG[i]
    return float(np.clip((.5 - (J[k] - J[a]) @ up / max(np.linalg.norm(J[k] - J[a]), 1e-6)) / .15, 0, 1))


def _lay_feet(d, G, T, J, up, scale):
    """Toes of a lying shin that would stick into the floor are laid on it, pointing away along the shin."""
    fold = [_folded(J, up, i) for i in range(2)]
    if max(fold) == 0:
        return
    low = min([J[k] @ up - .055 * scale for _, k, _ in LEG] + [J[a] @ up - (.05 if fold[i] > .5 else .085) * scale for i, (_, _, a) in enumerate(LEG)]
              + [J[42] @ up - .03 * scale, J[78] @ up - .03 * scale, J[1] @ up - .13 * scale])          # joints of hands and hips, less the flesh around them
    for i, toe in zip(d["feet"], d["toes"]):
        leg = min(range(2), key=lambda n: np.linalg.norm(J[LEG[n][2]] - T[i]))
        t = G[i] @ toe * scale
        L, need = np.linalg.norm(t), low + .02 * scale - T[i] @ up
        if fold[leg] == 0 or t @ up >= need:
            continue
        shin = J[LEG[leg][2]] - J[LEG[leg][1]]
        flat = [v - (v @ up) * up for v in (t, shin)]
        way = flat[0] / L + flat[1] / max(np.linalg.norm(shin), 1e-6)
        rise = np.clip(need / L, -.95, .95)
        to = way / max(np.linalg.norm(way), 1e-6) * np.sqrt(1 - rise ** 2) + rise * up
        G[i] = _turn(t / L, to, fold[leg]) @ G[i]


def solve(d, joints, rots, cam, scale, up):
    """Rotation and position of every doll node, camera space. `up` = floor direction of the clip."""
    J, up = joints * F, up * F
    par, pos, drv, half, A = d["n_parent"], d["n_pos"], d["n_drv"], d["n_half"], d["n_A"]
    n = len(par)
    G, T = np.zeros((n, 3, 3)), np.zeros((n, 3))
    for i in range(n):
        G[i] = rots[drv[i]] @ d["rest_r"][drv[i]].T @ A[i]
    for i in range(n):
        if half[i] >= 0:                       # link pieces (double joints, waist) take the halfway rotation
            G[i] = _half(G[par[i]], G[half[i]])
    for i in d["feet"]:                        # a sole that is nearly level stands flat on the floor
        u = _sole(d, rots, i)
        lean = np.degrees(np.arccos(np.clip(u @ up, -1, 1)))
        G[i] = _turn(u, up, np.clip((40 - lean) / 18, 0, 1)) @ G[i]
    for i in range(n):
        T[i] = 0 if par[i] < 0 else T[par[i]] + G[par[i]] @ (pos[i] - pos[par[i]]) * scale
    k = d["anchors"][:, 2]
    if "toes" in d:
        _lay_feet(d, G, T + sum(w * (J[int(j)] - T[int(i)]) for i, j, w in d["anchors"]) / k.sum(), J, up, scale)
    off = sum(w * (J[int(j)] - T[int(i)]) for i, j, w in d["anchors"]) / k.sum()
    return F[:, None] * G * scale, (T + off) * F + cam


def skin(d, nodes, part=None):
    """Vertices (camera space) for solved nodes; `part` = only these vertices."""
    l, j, w = (d[k] if part is None else d[k][part] for k in "ljw")
    G, T = (torch.as_tensor(np.asarray(x, np.float32), device=l.device) for x in nodes)
    return ((torch.einsum("vkab,vkb->vka", G[j], l) + T[j]) * w[..., None]).sum(1)
