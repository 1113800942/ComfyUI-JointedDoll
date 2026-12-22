"""Module RENDER-1: triangle rasteriser (torch only, CPU or CUDA).
In: camera-space vertices (+X right, +Y down, +Z forward), faces, focal, size.
Out: per-pixel depth, face index and barycentrics. Knows nothing about people or colours."""
import torch


def rasterize(verts, faces, focal, W, H, budget=6_000_000):
    dev = verts.device
    z = verts[:, 2].clamp(min=0.05)
    p = torch.stack([0.5 * W + focal * verts[:, 0] / z, 0.5 * H + focal * verts[:, 1] / z], -1)[faces]
    fz = z[faces]
    ok = (verts[:, 2] > 0.05)[faces].all(-1)
    area = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0])
    lo = (p.amin(1) - 0.5).ceil().long().clamp(min=0)
    hi = (p.amax(1) - 0.5).floor().long()
    hi = torch.stack([hi[:, 0].clamp(max=W - 1), hi[:, 1].clamp(max=H - 1)], -1)
    size = (hi - lo + 1)
    keep = ok & (area.abs() > 1e-9) & (size > 0).all(-1)
    zbuf = torch.full((H * W,), float("inf"), device=dev)
    fbuf = torch.full((H * W,), -1, dtype=torch.long, device=dev)
    bbuf = torch.zeros((H * W, 3), device=dev)
    ids = keep.nonzero()[:, 0]
    if not len(ids):
        return zbuf.view(H, W), fbuf.view(H, W), bbuf.view(H, W, 3)
    ext = size[ids].amax(-1)
    lim, prev = 2, 0
    while prev < max(W, H):
        sel = ids[(ext > prev) & (ext <= lim)]
        step = max(1, budget // (lim * lim))
        off = torch.arange(lim, device=dev)
        oy, ox = torch.meshgrid(off, off, indexing="ij")
        ox, oy = ox.reshape(-1), oy.reshape(-1)
        for s in range(0, len(sel), step):
            f = sel[s:s + step]
            x = lo[f, 0, None] + ox
            y = lo[f, 1, None] + oy
            q = p[f]
            X, Y = x + 0.5, y + 0.5
            w0 = ((q[:, 1, 0, None] - X) * (q[:, 2, 1, None] - Y) - (q[:, 1, 1, None] - Y) * (q[:, 2, 0, None] - X)) / area[f, None]
            w1 = ((q[:, 2, 0, None] - X) * (q[:, 0, 1, None] - Y) - (q[:, 2, 1, None] - Y) * (q[:, 0, 0, None] - X)) / area[f, None]
            w2 = 1 - w0 - w1
            m = (w0 >= 0) & (w1 >= 0) & (w2 >= 0) & (x <= hi[f, 0, None]) & (y <= hi[f, 1, None])
            fi, k = m.nonzero(as_tuple=True)
            if not len(fi):
                continue
            b = torch.stack([w0[fi, k], w1[fi, k], w2[fi, k]], -1)
            # perspective-correct depth
            iz = (b / fz[f[fi]]).sum(-1)
            d = 1 / iz
            b = b / fz[f[fi]] * d[:, None]
            px = y[fi, k] * W + x[fi, k]
            zbuf.scatter_reduce_(0, px, d, "amin")
            win = d == zbuf[px]
            fbuf[px[win]] = f[fi[win]]
            bbuf[px[win]] = b[win]
        prev, lim = lim, lim * 2
    return zbuf.view(H, W), fbuf.view(H, W), bbuf.view(H, W, 3)
