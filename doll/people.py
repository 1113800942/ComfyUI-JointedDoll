"""Module PEOPLE: the only place that knows the layout of MHR_POSE_DATA and SAM3_TRACK_DATA.
In: both. Out: Person list; each has per-frame joints, rotations, camera, or a hole where the person is not seen."""
from dataclasses import dataclass, fields, replace

import numpy as np
import torch


@dataclass
class Person:
    seen: np.ndarray    # (F,) bool
    joints: np.ndarray  # (F,127,3)
    rots: np.ndarray    # (F,127,3,3)
    cam: np.ndarray     # (F,3)
    focal: np.ndarray   # (F,)
    area: np.ndarray = None  # (F,) visible share of the picture, if a tracker is connected
    look: tuple = None       # what this person looks like: (frames, colours by part of the body, faces) of every few frames, if the long-video step noted it
    hidden: np.ndarray = None  # (F,) share of the body covered by others, if known
    gone: np.ndarray = None    # (F,) bool, set by PRESENCE: she has left the picture, only a scrap of her is still there
    behind: np.ndarray = None  # (F,) bool, set by PRESENCE: somebody stands in front of her, only a scrap of her is still there

    def copy(self):
        return replace(self, **{n: getattr(self, n).copy() for n in self._arrays()})

    def _arrays(self):
        return [f.name for f in fields(self) if f.name not in ("look", "gone", "behind") and getattr(self, f.name) is not None]

    def take(self, other, frames):
        """These frames become those of `other`."""
        for n in self._arrays():
            getattr(self, n)[frames] = getattr(other, n)[frames]


def _areas(track, frames, count):
    """(F,N) share of the picture the tracker gave to each person; 0 = not seen. None if the track belongs to something else."""
    packed = track.get("packed_masks") if isinstance(track, dict) else None
    if packed is None or packed.shape[0] != frames or packed.shape[1] != count:
        return None
    p = packed.reshape(frames, count, -1).to(torch.uint8).cpu().numpy()          # one bit per pixel
    return np.stack([np.unpackbits(p[f], axis=-1).mean(-1) for f in range(frames)]).astype(float)


def join_people(rows):
    """Person list from the long-video step: dictionaries that already have one row per frame."""
    return [Person(p["seen"], p["joints"], p["rots"], p["cam"], p["focal"], p["area"], p["look"], p["hidden"]) for p in rows]


def read_people(pose, track=None):
    frames = pose["frames"]
    F, N = len(frames), max((len(f) for f in frames), default=0)
    see = np.array([[k < len(f) and f[k].get("pred_joint_coords") is not None for k in range(N)] for f in frames], bool).reshape(F, N)
    area = None
    if isinstance(track, dict) and track.get("packed_masks", 0) is None:
        see[:] = False                                # the tracker found nobody in the whole clip
    elif track is not None and N:
        area = _areas(track, F, N)
        if area is None:
            raise ValueError("track_data does not belong to this pose_data (different number of frames or people). "
                             "Connect the same track_data that went into 'Run SAM3D Body Prediction'.")
        see &= area > 0                               # the pose step invents a body for an empty mask
    people = []
    for k in range(N):
        if not see[:, k].any():
            continue
        first = int(np.argmax(see[:, k]))

        def grab(key, shape):
            return np.stack([np.asarray(frames[f][k][key] if see[f, k] else frames[first][k][key], float).reshape(-1)[:int(np.prod(shape))].reshape(shape)
                             for f in range(F)])
        people.append(Person(see[:, k].copy(), grab("pred_joint_coords", (127, 3)), grab("pred_global_rots", (127, 3, 3)),
                             grab("pred_cam_t", (3,)), grab("focal_length", (1,))[:, 0], None if area is None else area[:, k]))
    return people, tuple(int(x) for x in pose["image_size"])
