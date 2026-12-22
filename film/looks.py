"""Module LOOKS: notes what everybody looks like, so people who come back can be recognised later (doll/identity.py).
In: frames, masks and poses of one part. Out: for every few frames and every person
  look_row  which row of the poses it belongs to
  colour    (parts of the body, bins)  colours of hair, face, chest, belly, upper arms, forearms, thighs, shins, feet,
            each taken where the pose says it is and only inside the person's own mask. All zero = covered or out of the picture"""
import numpy as np
import torch
import torch.nn.functional as F

EVERY = 4                       # one look every so many frames
SMALL = 4                       # colours are read at a quarter of the size
FEWEST = 12                     # pixels; less than this is not a look
DARK = .04                      # mean brightness; in darker pictures there are no colours to read
LIGHTS = 8                      # steps from dark to bright
TINTS = (-25., -12., -5., 0., 5., 12., 25.)                     # finer near grey: white clothes differ only a little
TOP = 127                       # added to the 127 joints: top of the head
LIMBS = [(113, TOP, .085), (110, 113, .07), (37, 36, .16), (35, 1, .14), (39, 40, .05), (75, 76, .05), (40, 42, .04), (76, 78, .04),
         (2, 3, .07), (18, 19, .07), (3, 4, .05), (19, 20, .05), (4, 4, .09), (20, 20, .09)]      # joint, joint, thickness in metres
PARTS = [(0,), (1,), (2,), (3,), (4, 5), (6, 7), (8, 9), (10, 11), (12, 13)]      # which limbs make a part
BINS = LIGHTS * (len(TINTS) + 1) ** 2


def nothing():
    return {"look_row": np.zeros(0, np.int32), "colour": np.zeros((0, len(PARTS), BINS), np.uint8)}


def _daylight(rgb):
    """Takes the colour of the stage light out: the picture as a whole becomes grey."""
    mean = rgb.mean((0, 1))
    return (rgb * (mean.mean() / mean.clamp(min=1e-3)).clamp(1 / 3, 3)).clamp(0, 1)


def _lab(rgb):
    """(...,3) 0..1 -> Lab, D65"""
    x = torch.where(rgb > .04045, ((rgb + .055) / 1.055) ** 2.4, rgb / 12.92)
    m = torch.tensor([[.412453, .357580, .180423], [.212671, .715160, .072169], [.019334, .119193, .950227]], device=rgb.device)
    y = x @ m.T / torch.tensor([.950456, 1., 1.088754], device=rgb.device)
    y = torch.where(y > .008856, y.clamp(min=1e-6) ** (1 / 3), 7.787 * y + 16 / 116)
    return torch.stack([116 * y[..., 1] - 16, 500 * (y[..., 0] - y[..., 1]), 200 * (y[..., 1] - y[..., 2])], -1)


def _cells(rgb):
    """Which bin every pixel falls into."""
    lab = _lab(rgb)
    edges = torch.tensor(TINTS, device=rgb.device)
    n = len(TINTS) + 1
    light = (lab[..., 0] / 100.01 * LIGHTS).long().clamp(0, LIGHTS - 1)
    return light * n * n + torch.bucketize(lab[..., 1].contiguous(), edges, right=True) * n + torch.bucketize(lab[..., 2].contiguous(), edges, right=True)


def _capsules(joints, cam, focal, H, W, h, w, dev):
    """(limbs, h, w) bool: where each limb of one person is on the picture of size h x w."""
    J = torch.from_numpy(joints + cam).to(dev)
    J = torch.cat([J, J[113:114] + 1.1 * (J[113:114] - J[110:111])])
    z = J[:, 2].clamp(min=.05)
    p = torch.stack([(J[:, 0] / z * focal + W / 2) * w / W, (J[:, 1] / z * focal + H / 2) * h / H], -1)
    size = focal / float(z[1]) * w / W                           # pixels per metre
    a, b = p[[l[0] for l in LIMBS]], p[[l[1] for l in LIMBS]]
    r = torch.tensor([l[2] for l in LIMBS], device=dev) * size
    y, x = torch.meshgrid(torch.arange(h, device=dev) + .5, torch.arange(w, device=dev) + .5, indexing="ij")
    q = torch.stack([x, y], -1)[None] - a[:, None, None]
    d = (b - a)[:, None, None]
    t = ((q * d).sum(-1) / (d * d).sum(-1).clamp(min=1e-6)).clamp(0, 1)
    return (q - t[..., None] * d).norm(dim=-1) < r[:, None, None].clamp(min=.7)


@torch.inference_mode()
def note(frames, packed, rows, dev):
    n, H, W, _ = frames.shape
    h, w = H // SMALL, W // SMALL
    row, colour = [], []
    for f in range(0, n, EVERY):
        here = np.flatnonzero(rows["frame"] == f)
        if not len(here):
            continue
        rgb = F.interpolate(frames[f].to(dev).movedim(-1, 0)[None].float() / 255, size=(h, w), mode="area")[0].movedim(0, -1)
        if float(rgb.mean()) < DARK:
            continue
        cell = _cells(_daylight(rgb))
        bits = packed[f].to(dev)
        full = ((bits.unsqueeze(-1) >> torch.arange(8, device=dev, dtype=torch.uint8)) & 1).flatten(-2).float()
        for i in here:
            limbs = _capsules(rows["joints"][i], rows["cam"][i], float(rows["focal"][i]), H, W, h, w, dev)
            mine = F.interpolate(full[int(rows["track"][i])][None, None], size=(h, w), mode="area")[0, 0] > .9
            look = np.zeros((len(PARTS), BINS), np.uint8)
            for k, part in enumerate(PARTS):
                m = limbs[list(part)].any(0) & mine
                if int(m.sum()) >= FEWEST:
                    c = torch.bincount(cell[m], minlength=BINS).float()
                    look[k] = ((c / c.sum()).sqrt() * 255).round().to(torch.uint8).cpu().numpy()
            if look.any():
                row.append(i)
                colour.append(look)
    return {"look_row": np.array(row, np.int32), "colour": np.stack(colour)} if row else nothing()
