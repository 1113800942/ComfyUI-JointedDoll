"""Module RENDER-3: glossy shell. In: camera-space mesh, colours, and what each vertex is made of. Out: RGB + alpha.
Lacquered plates with silver rims, a graphite waist and neck, polished ball joints. The reflections come from a photo studio that is
worked out from the direction alone, so nothing has to be loaded. Shadows, occlusion and normals are those of RENDER-2."""
import numpy as np
import torch
import torch.nn.functional as F
from .raster import rasterize
from .shade import ShadowMap, _ao, _dir, vertex_normals

RIM, GROOVE = .0050, .0007          # metres: width of the silver rim, half width of a panel line
PLATE, GRAPHITE, METAL = 0, 1, 2
NEAR = .016                         # only points this close to a rim are measured exactly
WHITE = (.93, .93, .94)


def _step(a, b, x):
    t = ((x - a) / (b - a)).clamp(0, 1)
    return t * t * (3 - 2 * t)


class Suit:
    """What the glossy look needs to know about one doll body. Built once per body."""

    def __init__(self, z, dev):
        names = [str(x) for x in z["tags"]]
        tag, j, w = np.asarray(z["tag"]), np.asarray(z["j"]), np.asarray(z["w"])
        pos = np.asarray(z["n_pos"])
        rest = ((np.asarray(z["l"]) + pos[j]) * w[..., None]).sum(1)
        is_ = lambda *k: np.isin(tag, [names.index(q) for q in k if q in names])
        made = np.where(is_("waist", "neck"), GRAPHITE, np.where(is_("ball", "shoulder"), METAL, PLATE))
        to = lambda x, t=np.float32: torch.from_numpy(np.asarray(x).astype(t)).to(dev)
        self.rest, self.rim, self.made, self.part, self.rims = to(rest), to(z["rim"]), to(made, np.int64), to(tag, np.int64), to(z["rim_points"])
        nodes = [str(x) for x in z["names"]]
        self.names = names
        self.at = {k: to(pos[nodes.index(k if k == "neck" else k + "L")]) for k in ("neck", "th", "kn", "sh", "ft", "fa", "ha")}


def _rim(suit, X, part, rough):
    """Distance to the nearest rim of the same part, exact where it matters."""
    out = rough.clone()
    near = (rough < NEAR).nonzero()[:, 0]
    if len(near) and len(suit.rims):
        q = torch.cat([X[near], part[near, None].to(X.dtype)], -1)
        out[near] = torch.cat([torch.cdist(q[i:i + 8192], suit.rims).amin(1) for i in range(0, len(q), 8192)])
    return out


def _panels(suit, X, part):
    """Distance to the panel lines in the rest position; .2 = none near."""
    far = torch.full((len(X),), .2, device=X.device)
    x, y, z = X.unbind(-1)
    ax = x.abs()
    is_ = lambda k: part == suit.names.index(k)
    top = suit.at["neck"][1] - .055
    chest = is_("chest")
    ln = torch.where(chest & (y < top), ax, far)                  # a centre line that opens into a V
    ln = torch.where(chest, torch.minimum(ln, ((y - top) - ax * .55).abs() * .88), ln)
    ln = torch.where(is_("hip") & (z > 0), (y - suit.at["th"][1] - .040).abs(), ln)
    front = torch.tensor([0., 0., 1.], device=X.device)
    for p, a, b, r0, r1 in (("tight", "th", "kn", .30, .84), ("calf", "sh", "ft", .20, .80), ("foreArm", "fa", "ha", .28, .80)):
        A, D = suit.at[a], suit.at[b] - suit.at[a]
        L = D.norm()
        D = D / L
        r = torch.stack([ax, y, z], -1) - A
        t = (r @ D) / L
        side = F.normalize(torch.linalg.cross(D, front), dim=0)
        outside = (r @ side) * torch.sign(side[0]) > 0
        along = torch.where((t > r0) & (t < r1) & outside, (r @ torch.linalg.cross(side, D)).abs(), far)
        ring = torch.where(t < r1, (t - r0).abs() * L, far)
        ln = torch.where(is_(p), torch.minimum(along, ring), ln)
    return ln


def _studio(R, rough):
    """What is seen in direction R (+Y down, +Z away): dark walls, light floor and ceiling, two tall lamps, a window behind the camera."""
    x, y, z = R[:, 0], -R[:, 1], R[:, 2]
    k = .04 + rough
    az = torch.atan2(x, -z)
    lamp = lambda a, wide, lo, hi: _step(-k, k, wide - (az - a).abs()) * _step(-k, k, y - lo) * _step(-k, k, hi - y)
    room = .16 + .42 * _step(-.15, 1., y) + .34 * _step(.02, -.5, y)
    return (room + 2.6 * lamp(-.95, .30, -.10, .85) + 1.5 * lamp(1.25, .13, -.45, .9) + lamp(2.7, .25, -.4, .9)
            + lamp(-2.5, .22, -.4, .9) + 1.3 * _step(.80 - k, .80 + k, y))


def render(parts, focal, W, H, ss=2):
    """parts: (vertices, faces, colours, Suit, shine) per doll; shine 1 = the plates are metal too, camera space (+Y down). Returns (H,W,3) rgb, (H,W) alpha."""
    dev = parts[0][0].device
    w, h, f = W * ss, H * ss, focal * ss
    first = np.cumsum([0] + [len(p[0]) for p in parts])
    verts = torch.cat([p[0] for p in parts])
    faces = torch.cat([p[1] + int(o) for p, o in zip(parts, first)])
    colors, made, rough = torch.cat([p[2] for p in parts]), torch.cat([p[3].made for p in parts]), torch.cat([p[3].rim for p in parts])
    shine = torch.cat([torch.full((len(p[0]),), float(p[4]), device=dev) for p in parts])
    z, fi, b = rasterize(verts, faces, f, w, h)
    m = fi >= 0
    rgb = torch.zeros((h, w, 3), device=dev)
    if m.any():
        n = vertex_normals(verts, faces)
        t = faces[fi[m]]
        bb = b[m][..., None]
        N = F.normalize((n[t] * bb).sum(1), dim=-1)
        C, P = (colors[t] * bb).sum(1), (verts[t] * bb).sum(1)
        V = F.normalize(-P, dim=-1)
        N = torch.where((N * V).sum(-1, keepdim=True) < 0, -N, N)
        M, r0 = made[t[:, 0]], (rough[t] * bb[..., 0]).sum(1)
        rim, line = torch.full_like(r0, .2), torch.full_like(r0, .2)
        for o, p in zip(first, parts):                           # every doll in its own rest position
            on = ((t[:, 0] >= int(o)) & (t[:, 0] < int(o) + len(p[0]))).nonzero()[:, 0]
            if len(on):
                k = t[on] - int(o)
                X, part = (p[3].rest[k] * bb[on]).sum(1), p[3].part[k[:, 0]]
                rim[on], line[on] = _rim(p[3], X, part, r0[on]), _panels(p[3], X, part)
        x = _light(N, V, P, C, M, shine[t[:, 0]], rim, line, ShadowMap(verts, faces, _dir(-.62, -.80, -.62, dev)), _ao(P, N, z, f), f)
        rgb[m] = x
    a = m.float()
    ds = lambda x: F.avg_pool2d(x.permute(2, 0, 1)[None], ss)[0].permute(1, 2, 0)
    rgb, a = ds(rgb), ds(a[..., None])[..., 0]
    return (rgb / a.clamp(min=1e-6)[..., None]).clamp(0, 1), a


def _light(N, V, P, C, M, shine, rim, line, shadow, ao, f):
    c = lambda *v: torch.tensor(v, device=N.device)
    pixel = P[:, 2] / f                                          # metres covered by one pixel, so edges stay smooth at any distance
    plate = (M == PLATE).float()
    edge = (1 - _step(RIM - pixel, RIM + pixel, rim)) * plate
    fade = (GROOVE * 2 / pixel).clamp(max=1)                     # far away a line gets fainter instead of flickering
    groove = (1 - _step(GROOVE, GROOVE + 1.6 * pixel, line)) * plate * (1 - edge) * fade.sqrt()
    metal = torch.maximum(edge, (M == METAL).float())
    dark = (M == GRAPHITE).float()
    key = shadow.l
    vis = shadow.visibility(P, N)
    k = ((N @ key + .12) / 1.12).clamp(min=0) * vis
    sky, front = .5 - .5 * N[:, 1], (-N[:, 2]).clamp(min=0)
    lit = .66 * k[:, None] * c(1.03, 1., .965) + (ao * (.27 + .27 * sky + .20 * front))[:, None] * c(.965, .985, 1.03)
    nv = (N * V).sum(-1).clamp(0, 1)
    R = 2 * nv[:, None] * N - V
    fr = (1 - nv) ** 5
    open_ = (ao * 1.15 - .12).clamp(0, 1) * (.55 + .45 * vis)
    sharp, soft = _studio(R, .03), _studio(R, .22)
    lacquer = C * lit * (1 - .75 * groove)[:, None] + ((.045 + .75 * fr) * (.7 * sharp + .3 * soft) * open_)[:, None]
    chrome = C * (1.5 * (.70 + .30 * fr) * (.30 * sharp + .70 * soft) * open_.clamp(min=.3) * (1 - .75 * groove))[:, None] + .22 * C * lit
    lacquer = torch.where(shine[:, None] > .5, chrome, lacquer)
    graphite = c(.075, .08, .09) * lit * 1.2 + ((.07 + .8 * fr) * (.45 * sharp + .55 * soft) * open_)[:, None] * c(.95, 1., 1.08)
    ball = M == METAL
    silver = c(.86, .88, .92) * ((.70 + .30 * fr) * (.45 * sharp + .55 * soft) * torch.where(ball, open_.clamp(min=.2), open_.clamp(min=.42)))[:, None]
    silver = silver + torch.where(ball, .10, .34)[:, None] * lit
    x = lacquer * (1 - dark)[:, None] + graphite * dark[:, None]
    x = x * (1 - metal)[:, None] + silver * metal[:, None]
    return x * (1 + x * .10) / (1 + x * .24)
