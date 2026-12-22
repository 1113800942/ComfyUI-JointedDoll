"""Module FOLLOW: finds and follows people through one part of the clip with SAM 3 (ComfyUI's own tracker node).
In: frames of the part, who was there at the end of the part before. Out: packed masks (frames, people, rows, bytes).
People keep their place in the list from part to part, so nobody changes number at a seam."""
import torch

from comfy_extras.nodes_sam3 import SAM3_VideoTrack

SPECK = 400             # pixels of the 1008-pixel tracker mask; less than this is not handed on


class _Frames:
    """uint8 frames that turn into the float pictures the tracker expects only when it asks for them."""
    dtype, device = torch.float32, torch.device("cpu")

    def __init__(self, x, first=False):
        self.x, self.first = x, first                            # first = channels first
        n, h, w, c = x.shape
        self.shape = (n, c, h, w) if first else (n, h, w, c)

    def __getitem__(self, i):
        if isinstance(i, tuple):                                 # images[..., :3]
            return self
        x = self.x[i].float() / 255
        return x.movedim(-1, 1) if self.first else x

    def movedim(self, a, b):
        return _Frames(self.x, True)


def follow(model, conditioning, frames, start, threshold, max_objects):
    """start: (K,h,w) masks for the first of `frames`, or None."""
    track = SAM3_VideoTrack.execute(images=_Frames(frames), model=model, conditioning=conditioning,
                                    initial_mask=None if start is None else start.float(),
                                    detection_threshold=threshold, max_objects=max_objects, detect_interval=1).args[0]
    masks = track["packed_masks"]
    return None if masks is None else masks.cpu()


def places_gone(packed, max_objects, lead, least=48):
    """Frame at which this part should end because every place is taken (from there on nobody new is found); else its length.
    A crowd that fills the places by itself gains nothing from an early end, so then the part stays whole."""
    n, k = packed.shape[:2]
    if k < max_objects:
        return n
    there = packed.flatten(2).any(-1)
    last_come = int(max(torch.argmax(there[:, i].int()) for i in range(k) if there[:, i].any()))
    stop = last_come + 1
    if stop - lead < least or stop >= n or int(there[last_come].sum()) > .75 * max_objects:
        return n
    return stop


def hand_over(packed):
    """Who is there in the last frame: (indices, (K,h,w) bool masks)."""
    last = packed[-1]
    m = ((last.unsqueeze(-1) & torch.tensor([1, 2, 4, 8, 16, 32, 64, 128], dtype=torch.uint8)) > 0).flatten(-2)
    keep = (m.flatten(1).sum(1) >= SPECK).nonzero()[:, 0]
    return keep.tolist(), m[keep]
