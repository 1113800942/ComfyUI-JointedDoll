"""Module RENDER-2: studio lighting. In: camera-space mesh + vertex colours. Out: RGB + alpha.
Only place that knows about lights. Soft-box key light with real cast shadows (shadow map, PCSS-like blur),
sky/bounce fill, multi-scale ambient occlusion, matte plaster material."""
import numpy as np
import torch
import torch.nn.functional as F
from .raster import rasterize


def vertex_normals(v, f):
    a, b, c = v[f[:, 0]], v[f[:, 1]], v[f[:, 2]]
    n = torch.cross(b - a, c - a, dim=-1)
    out = torch.zeros_like(v)
    for i in range(3):
        out.index_add_(0, f[:, i], n)
    return F.normalize(out, dim=-1, eps=1e-9)


def _dir(x, y, z, dev):
    return F.normalize(torch.tensor([x, y, z], device=dev, dtype=torch.float32), dim=0)


class ShadowMap:
    """Orthographic depth from the light. visibility(points) -> 0..1, softer the further the blocker is."""

    def __init__(self, verts, faces, light, res=900):
        dev = verts.device
        up = torch.tensor([0., 0., 1.], device=dev)
        self.u = F.normalize(torch.linalg.cross(up, light), dim=0)
        self.w = torch.linalg.cross(light, self.u)
        self.l = light
        self.c = 0.5 * (verts.amax(0) + verts.amin(0))
        q = self._to(verts)
        self.ext = float(q[:, :2].abs().max()) * 1.06 + .02
        D = 200.0                                    # far pinhole = orthographic
        cam = torch.stack([q[:, 0], q[:, 1], D - q[:, 2]], -1)
        self.res = res
        z, _, _ = rasterize(cam, faces, res * 0.5 / self.ext * D, res, res)
        self.h = torch.where(torch.isinf(z), torch.full_like(z, -1e3), D - z)   # height towards the light

    def _to(self, p):
        d = p - self.c
        return torch.stack([d @ self.u, d @ self.w, d @ self.l], -1)

    def visibility(self, p, n, size=0.16, taps=40, search=.05, widest=.07):
        q = self._to(p + n * 0.004)
        g = torch.arange(taps, device=p.device, dtype=torch.float32)
        r = ((g + .5) / taps).sqrt()
        a = g * 2.399963
        px = torch.stack([r * a.cos(), r * a.sin()], -1)
        rot = torch.frac(torch.sin(q[:, 0] * 1271.1 + q[:, 1] * 3117.7) * 43758.5) * 6.2832
        cr, sr = rot.cos()[:, None], rot.sin()[:, None]
        ox, oy = px[:, 0] * cr - px[:, 1] * sr, px[:, 0] * sr + px[:, 1] * cr

        def look(rad):
            x = ((q[:, 0, None] + ox * rad) / self.ext * .5 + .5) * self.res
            y = ((q[:, 1, None] + oy * rad) / self.ext * .5 + .5) * self.res
            return self.h[y.long().clamp(0, self.res - 1), x.long().clamp(0, self.res - 1)]
        bias = .006
        h = look(search)
        blk = h > q[:, 2, None] + bias
        gap = ((h - q[:, 2, None]) * blk).sum(1) / blk.sum(1).clamp(min=1)
        rad = (gap * size * 1.6).clamp(.004, widest)[:, None]
        return 1 - (look(rad) > q[:, 2, None] + bias + rad * .35).float().mean(1)


def _ao(P, N, z, focal, radii=(0.018, 0.05, 0.13), taps=14):
    """Screen-space hemisphere occlusion from the depth buffer."""
    H, W = z.shape
    far = torch.where(torch.isinf(z), torch.full_like(z, 1e6), z)
    occ = torch.zeros(len(P), device=P.device)
    g = torch.arange(taps, device=P.device, dtype=torch.float32)
    jit = torch.frac(torch.sin(P[:, 0] * 917.3 + P[:, 1] * 2371.9) * 43758.5) * 6.2832
    for R in radii:
        acc = torch.zeros_like(occ)
        for i in range(taps):
            r = R * float(((g[i] + .5) / taps) ** .5)
            a = jit + float(g[i]) * 2.399963
            sx = P[:, 0] * focal / P[:, 2] + W / 2 + a.cos() * r * focal / P[:, 2]
            sy = P[:, 1] * focal / P[:, 2] + H / 2 + a.sin() * r * focal / P[:, 2]
            xi, yi = sx.long().clamp(0, W - 1), sy.long().clamp(0, H - 1)
            zz = far[yi, xi]
            Q = torch.stack([(sx - W / 2) / focal * zz, (sy - H / 2) / focal * zz, zz], -1)
            d = Q - P
            L = d.norm(dim=-1).clamp(min=1e-5)
            acc += ((d * N).sum(-1) / L - .08).clamp(min=0) * (1 - (L / (2.2 * R))).clamp(0, 1)
        occ += acc / taps
    return (1 - 1.15 * occ).clamp(0.12, 1)


def on_floor(verts, faces, focal, W, H, plane, size=.24):
    """How much light is left on the ground plane (normal, point) under one doll: (H,W), 1 = untouched. Studio backdrop only.
    Two parts: the soft shadow of the body from the big lamp above (sharp at the feet, vague under a raised arm), and the
    dark line where the soles touch the floor. Everything is soft, so half the resolution is enough."""
    dev, h, w = verts.device, (H + 1) // 2, (W + 1) // 2
    up, pt = (torch.as_tensor(np.asarray(q, np.float32), device=dev) for q in plane)
    yy, xx = torch.meshgrid(torch.arange(h, device=dev) * 2. + 1, torch.arange(w, device=dev) * 2. + 1, indexing="ij")
    ry, rx = (yy - H / 2) / focal, (xx - W / 2) / focal
    den = rx * up[0] + ry * up[1] + up[2]
    z = (pt @ up) / torch.where(den.abs() < 1e-5, torch.full_like(den, 1e-5), den)
    ok = (z > .1) & ((z - verts[:, 2].mean()).abs() < 3)
    out = torch.ones((h, w), device=dev)
    P = torch.stack([rx * z, ry * z, z], -1)[ok]
    if len(P):
        lamp = ShadowMap(verts, faces, F.normalize(up + torch.tensor([-.10, 0., .04], device=dev), dim=0))
        body = lamp.visibility(P, up.expand_as(P), size, taps=72, search=.17, widest=.16)
        out[ok] = (1 - .40 * (1 - body)) * (1 - .55 * _contact(verts, P, up, pt))
    out = F.avg_pool2d(F.pad(out[None, None], (2, 2, 2, 2), mode="replicate"), 5, 1)
    return F.interpolate(out, size=(H, W), mode="bilinear", align_corners=False)[0, 0]


def _contact(verts, P, up, pt, reach=.05, cell=.008):
    """0..1: how close the doll is to each floor point, seen from straight above (soles only)."""
    dev = verts.device
    h = (verts - pt) @ up
    low = verts[h < reach]
    if not len(low):
        return torch.zeros(len(P), device=dev)
    a = F.normalize(torch.linalg.cross(up, torch.tensor([0., 0., 1.], device=dev)), dim=0)
    b = torch.linalg.cross(up, a)
    q = torch.stack([(low - pt) @ a, (low - pt) @ b], -1)
    lo = q.amin(0) - .12
    n = ((q.amax(0) + .12 - lo) / cell).long() + 1
    n = n.clamp(max=1200)
    g = torch.zeros(int(n[0] * n[1]), device=dev)
    i = ((q - lo) / cell).long()
    i = i[:, 0].clamp(0, int(n[0]) - 1) * n[1] + i[:, 1].clamp(0, int(n[1]) - 1)
    g.scatter_reduce_(0, i, (1 - h[h < reach].clamp(min=0) / reach), "amax")
    g = g.view(1, 1, int(n[0]), int(n[1]))
    g = F.max_pool2d(g, 3, 1, 1)
    for _ in range(2):                                           # soft edge, about two centimetres
        g = F.avg_pool2d(g, 5, 1, 2)
    p = (torch.stack([(P - pt) @ a, (P - pt) @ b], -1) - lo) / cell / n * 2 - 1
    return F.grid_sample(g, p[None, None].flip(-1), align_corners=False, padding_mode="zeros")[0, 0, 0].clamp(0, 1)


def _satin(N, V, key, vis, ao):
    """What brushed metal shows of the studio: a light ceiling, a darker horizon, the big lamp as a broad streak."""
    R = 2 * (N * V).sum(-1, keepdim=True) * N - V
    up = -R[:, 1]
    room = .20 + .55 * (up * .5 + .5) ** 2 + .22 * (-up).clamp(min=0)
    lamp = (R @ key).clamp(min=0)
    edge = (1 - (N * V).sum(-1).clamp(0, 1)) ** 4
    return (room + .95 * lamp ** 7 * (.35 + .65 * vis) + .35 * edge) * (.25 + .75 * ao)


def render(verts, faces, colors, focal, W, H, ss=2, normals=None, shine=None):
    """verts: camera space (+Y down). shine: per vertex, 0 = plaster, 1 = brushed metal. Returns (H,W,3) rgb, (H,W) alpha."""
    dev = verts.device
    w, h, f = W * ss, H * ss, focal * ss
    z, fi, b = rasterize(verts, faces, f, w, h)
    m = fi >= 0
    rgb = torch.zeros((h, w, 3), device=dev)
    if m.any():
        n = vertex_normals(verts, faces) if normals is None else normals
        t = faces[fi[m]]
        bb = b[m][..., None]
        N = F.normalize((n[t] * bb).sum(1), dim=-1)
        C = (colors[t] * bb).sum(1)
        P = (verts[t] * bb).sum(1)
        V = F.normalize(-P, dim=-1)
        N = torch.where((N * V).sum(-1, keepdim=True) < 0, -N, N)
        key, rim = _dir(-.62, -.80, -.62, dev), _dir(.75, -.55, .55, dev)
        vis = ShadowMap(verts, faces, key).visibility(P, N)
        ao = _ao(P, N, z, f)
        k = ((N @ key + .12) / 1.12).clamp(min=0) * vis
        sky = .5 - .5 * N[:, 1]                      # soft ceiling light
        front = (-N[:, 2]).clamp(min=0)
        r = (N @ rim).clamp(min=0) ** 1.5
        warm, cool = torch.tensor([1.03, 1.0, .965], device=dev), torch.tensor([.965, .985, 1.03], device=dev)
        lit = .70 * k[:, None] * warm + (ao * (.24 + .25 * sky + .17 * front))[:, None] * cool + .16 * (r * ao)[:, None]
        hv = F.normalize(key + V, dim=-1)
        spec = .05 * (N * hv).sum(-1).clamp(min=0) ** 18 * vis
        x = C * lit + spec[:, None]
        if shine is not None:
            s = (shine[t] * bb[..., 0]).sum(1)[:, None]
            x = x * (1 - s) + (C * (.25 * lit + 1.05 * _satin(N, V, key, vis, ao)[:, None])) * s
        x = x * (1 + x * .10) / (1 + x * .22)        # gentle highlight roll-off
        rgb[m] = x
    a = m.float()
    ds = lambda x: F.avg_pool2d(x.permute(2, 0, 1)[None], ss)[0].permute(1, 2, 0)
    rgb, a = ds(rgb), ds(a[..., None])[..., 0]
    return (rgb / a.clamp(min=1e-6)[..., None]).clamp(0, 1), a
