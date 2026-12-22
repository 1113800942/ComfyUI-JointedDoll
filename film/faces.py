"""Module FACES: tells apart people in the same costume. Optional: it needs InsightFace and one of its model folders
(models/insightface/models/antelopev2 or buffalo_l), as ReActor, PuLID or InstantID install them. Nothing is installed or
downloaded here; without them, and for animals, people are told apart by colours alone (film/looks.py).
Faces are only compared with each other inside one clip.
In: frames, masks, poses and the rows that have a look. Out: face (looks, 512), all zero = no face seen."""
import contextlib
import io
import logging
import os

import numpy as np

LOG = logging.getLogger("JointedDoll")
EVERY = 8                       # frames; one in two looks also gets a face
SMALLEST, SURE = 24, .6         # pixels, and how sure the detector has to be
NEAR = .8                       # head joint and middle of the face, in face sizes
FOLDERS = ("antelopev2", "buffalo_l")
NUMBERS = 512


def nothing(n=0):
    return np.zeros((n, NUMBERS), np.float16)


def folder():
    """(root, name) of the first model folder there is, or None."""
    try:
        import insightface  # noqa: F401
        import folder_paths
    except Exception:
        return None
    roots = [os.path.join(folder_paths.models_dir, "insightface")]
    with contextlib.suppress(Exception):
        roots = [*folder_paths.get_folder_paths("insightface"), *roots]
    for name in FOLDERS:
        for root in roots:
            at = os.path.join(root, "models", name)
            if os.path.isdir(at) and any(x.endswith(".onnx") for x in os.listdir(at)):
                return root, name
    return None


class Reader:
    """Loaded for one run, gone afterwards."""

    def __init__(self):
        self.where, self.app = folder(), None
        self.name = self.where[1] if self.where else ""          # part of the cache key

    def _load(self):
        try:
            from insightface.app import FaceAnalysis
            with contextlib.redirect_stdout(io.StringIO()):
                self.app = FaceAnalysis(name=self.where[1], root=self.where[0], allowed_modules=["detection", "recognition"],
                                        providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
                self.app.prepare(ctx_id=0, det_size=(640, 640))
            LOG.info("[JointedDoll] faces: InsightFace %s", self.where[1])
        except Exception as e:
            LOG.warning("[JointedDoll] InsightFace cannot be used (%s): people are told apart by colours alone", e)
            self.where = None

    def note(self, frames, packed, rows, look_row):
        """frames: (n,H,W,3) uint8 on the CPU."""
        out = nothing(len(look_row))
        if self.where and self.app is None and len(look_row):
            self._load()
        if self.app is None or not len(look_row):
            return out
        _, H, W, _ = frames.shape
        for f in np.unique(rows["frame"][look_row]):
            if f % EVERY:
                continue
            here = np.flatnonzero(rows["frame"][look_row] == f)
            try:
                found = self.app.get(np.ascontiguousarray(frames[int(f)].numpy()[..., ::-1]))
            except Exception as e:
                LOG.warning("[JointedDoll] InsightFace stopped (%s): people are told apart by colours alone", e)
                self.app = self.where = None
                return out
            found = [x for x in found if x.bbox[2] - x.bbox[0] >= SMALLEST and x.det_score >= SURE and x.normed_embedding is not None]
            if found:
                i = look_row[here]
                P = rows["joints"][i, 113] + rows["cam"][i]
                heads = P[:, :2] / np.maximum(P[:, 2:], .05) * rows["focal"][i, None] + np.array([W / 2, H / 2])
                bits = packed[int(f)].numpy()
                for a, b in _pairs(np.array([x.bbox for x in found]), heads, [bits[t] for t in rows["track"][i]], H, W):
                    out[here[b]] = found[a].normed_embedding
        return out

    def close(self):
        self.app = None


def _pairs(boxes, heads, masks, H, W):
    """(face, person): nearest first, one face for one person, and it has to lie in that person's mask."""
    mid, size = (boxes[:, :2] + boxes[:, 2:]) / 2, boxes[:, 2:] - boxes[:, :2]
    d = np.linalg.norm((heads[None] - mid[:, None]) / size[:, None], axis=-1)
    faces, people, out = set(), set(), []
    for a, b in sorted(np.argwhere(d < NEAR).tolist(), key=lambda x: d[x[0], x[1]]):
        if a in faces or b in people:
            continue
        m = masks[b]
        h, w = m.shape[0], m.shape[1] * 8
        x = np.clip((mid[a, 0] + size[a, 0] * np.linspace(-.25, .25, 5)) / W * w, 0, w - 1).astype(int)
        y = np.clip((mid[a, 1] + size[a, 1] * np.linspace(-.25, .25, 5)) / H * h, 0, h - 1).astype(int)
        if ((m[np.ix_(y, x // 8)] >> (x % 8)) & 1).mean() > .5:
            faces.add(a)
            people.add(b)
            out.append((a, b))
    return out
