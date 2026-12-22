"""Module BODY: 3D pose of the people in one part of the clip with SAM 3D Body (ComfyUI's own code).
In: frames (uint8), packed masks. Out: flat arrays, one row for every person really visible in a frame.
People who stand so close that the model draws one body twice are looked at again, one at a time, with the others painted out.
Nobody is computed who is not in the picture, and masks are unfolded for one small batch at a time, so the memory
does not grow with the length of the clip."""
import numpy as np
import torch
import torch.nn.functional as F

import comfy.model_management as mm
from comfy.ldm.sam3.tracker import unpack_masks
from comfy_extras.sam3d_body.utils import _bbox_from_mask, cam_int_from_fov, run_batched_frames

MAIN = (1, 2, 3, 18, 19, 37, 39, 40, 75, 76, 110, 113)          # hips, knees, chest, shoulders, elbows, neck, head
TWICE = .22                     # two bodies nearer than this (share of the size of the smaller mask) are the same body drawn twice
KEEP = {"joints": "pred_joint_coords", "rots": "pred_global_rots", "cam": "pred_cam_t", "focal": "focal_length"}


def batch_size(hands, total=None):
    """People per batch for this graphics card: the full 64 from 20 GB on, fewer on small cards."""
    total = mm.get_total_memory(mm.get_torch_device()) if total is None else total
    each = 200 if hands else 112                                 # MB, ComfyUI's own calibration
    return int(np.clip((total / 2 ** 20 - 5500) / each, 4, 64))


def nobody():
    """The answer for a part without people."""
    return {"joints": np.zeros((0, 127, 3), np.float32), "rots": np.zeros((0, 127, 3, 3), np.float32), "cam": np.zeros((0, 3), np.float32),
            "focal": np.zeros(0, np.float32), "area": np.zeros(0, np.float32), "frame": np.zeros(0, np.int32), "person": np.zeros(0, np.int32),
            "track": np.zeros(0, np.int32), "hidden": np.zeros(0, np.float32)}


def _paper(rows, H, W):
    """Main joints on the picture: (rows, joints, 2) pixels."""
    P = rows["joints"][:, MAIN] + rows["cam"][:, None]
    return P[..., :2] / np.maximum(P[..., 2:], .05) * rows["focal"][:, None, None] + np.array([W / 2, H / 2], np.float32)


def _crowded(who, spots, sizes):
    """Rows whose body lies on top of somebody else's in the same frame: the model has drawn the same body twice."""
    out = np.zeros(len(who), bool)
    for f in np.unique(who[:, 0]):
        i = np.flatnonzero(who[:, 0] == f)
        if len(i) > 1:
            d = np.linalg.norm(spots[i][:, None] - spots[i][None], axis=-1).mean(-1) / np.sqrt(np.minimum(sizes[i][:, None], sizes[i][None]))
            np.fill_diagonal(d, 9)
            out[i] = d.min(1) < TWICE
    for k in np.unique(who[:, 1]):                               # the frames around it too, or the body would jump back and forth
        i = np.flatnonzero(who[:, 1] == k)
        f = who[i, 0]
        hit = f[out[i]]
        if len(hit):
            out[i] = np.abs(f[:, None] - hit[None]).min(1) <= 6
    return out


def solve(model, frames, packed, fov, hands, tick):
    """tick(share of this part that is done)."""
    n, H, W, _ = frames.shape
    bits = packed.flatten(2)
    area = np.stack([np.unpackbits(bits[f].numpy(), axis=-1).mean(-1) for f in range(n)])     # share of the picture
    who = np.argwhere(area > 0)                                  # (frame, person), in order of time
    dev, inner, size = mm.get_torch_device(), model.model, batch_size(hands)
    cam = cam_int_from_fov(H, W, float(fov))
    if len(who):
        mm.load_models_gpu([model], memory_required=inner.memory_used_forward(min(size, len(who)), hands))

    def masks(some):
        small = unpack_masks(packed[some[:, 0], some[:, 1]].to(dev))
        return F.interpolate(small[:, None].float(), size=(H, W), mode="bilinear", align_corners=False)[:, 0] > .5

    def run(who, alone, share):
        """alone: everybody else is painted out of the picture first."""
        rows, done = {k: [] for k in KEEP}, []
        for a in range(0, len(who), size):
            mm.throw_exception_if_processing_interrupted()
            some = who[a:a + size]
            big = masks(some)
            there = big.flatten(1).any(1).cpu().numpy()
            some, big = some[there], big[torch.from_numpy(there).to(dev)]
            if len(some):
                pictures = {f: frames[int(f)].to(dev) for f in np.unique(some[:, 0])}
                look = [pictures[f] for f in some[:, 0]]
                if alone:
                    for i, (f, k) in enumerate(some):
                        rest = [q for q in np.flatnonzero(area[f] > 0) if q != k]
                        if rest:
                            others = masks(np.array([(f, q) for q in rest])).any(0) & ~big[i]
                            look[i] = torch.where(others[..., None], torch.tensor([124, 116, 104], dtype=torch.uint8, device=dev), look[i])
                big = big.to(torch.uint8)
                got = run_batched_frames(inner, look, [_bbox_from_mask(m)[None].cpu() for m in big], [m[None, ..., None] for m in big],
                                         inner.image_size, "full" if hands else "body", cam_int=cam, crops_per_chunk=size)
                for k, name in KEEP.items():
                    rows[k] += [np.asarray(p[0][name], np.float32) for p in got]
                done.append(some)
            share(min(1., (a + size) / len(who)))
        if not done:
            return np.zeros((0, 2), int), {k: nobody()[k] for k in rows}
        who = np.concatenate(done)
        return who, {k: np.stack(v).reshape(len(who), *nobody()[k].shape[1:]) for k, v in rows.items()}

    who, out = run(who, False, lambda x: tick(.9 * x))
    if not len(who):
        return nobody()
    sizes = area[who[:, 0], who[:, 1]] * H * W
    twice = _crowded(who, _paper(out, H, W), sizes)
    if twice.any():
        again, new = run(who[twice], True, lambda x: tick(.9 + .1 * x))
        at = {(f, k): i for i, (f, k) in enumerate(who.tolist())}
        i = np.array([at[f, k] for f, k in again.tolist()], int)
        for k in KEEP:
            out[k][i] = new[k]
    out.update(frame=who[:, 0].astype(np.int32), person=who[:, 1].astype(np.int32), track=who[:, 1].astype(np.int32), area=area[who[:, 0], who[:, 1]].astype(np.float32),
               hidden=_hidden(who, _paper(out, H, W), packed, H, W))
    return out


def _hidden(who, spots, packed, H, W):
    """Share of the main joints of each row that lie under somebody else's mask: who is behind whom."""
    h, w = packed.shape[2], packed.shape[3] * 8
    x = np.clip(spots[..., 0] / W * w, 0, w - 1).astype(int)
    y = np.clip(spots[..., 1] / H * h, 0, h - 1).astype(int)
    p = packed.numpy()
    under = (p[who[:, 0, None], :, y, x // 8] >> (x % 8)[..., None]) & 1      # (rows, joints, people)
    under[np.arange(len(who)), :, who[:, 1]] = 0
    return under.any(-1).mean(1).astype(np.float32)
