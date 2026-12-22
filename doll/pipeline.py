"""Module PIPELINE: runs the modules in order. The only file that calls more than one of them.

pose_data + track_data -> PEOPLE -> PRESENCE (scraps) -> IDENTITY -> PRESENCE (short losses, numbers) -> LEAD (if only the lead is wanted) -> STEADY -> APART -> POSE -> REST (which way is up, if nobody stands) -> GROUND, HORIZON (studio only) -> COLOR -> SHADE or GLOSS (RASTER) -> BACKDROP -> images, mask
render_frames hands out one frame at a time (long videos); render_clip collects them (IMAGE batches)."""
import functools
import os

import numpy as np
import torch

from . import backdrop as bg
from . import gloss, ground, horizon, lead, pose, rest, shade
from .color import SHINE, paint
from .people import read_people
from .apart import keep_apart
from .identity import recognise
from .presence import mend, number, settle
from .steady import spans, steady

ASSETS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "assets")


STYLES = {"athletic": "athletic", "shell": "athletic", "classic": "doll"}      # look -> which set of bodies; "shell" is lacquer on the bare body


@functools.lru_cache(maxsize=6)
def _load(body, clothes, dev, style="classic"):
    bare = style == "shell" or not clothes
    with np.load(os.path.join(ASSETS, f"{STYLES[style]}_{body}{'' if bare else '_clothed'}.npz")) as z:
        d = {k: z[k] for k in z.files}
    if style == "shell":
        d["suit"] = gloss.Suit(d, dev)
    for k, t in (("l", np.float32), ("w", np.float32), ("t", np.float32), ("f", np.int64), ("j", np.int64)):
        d[k] = torch.from_numpy(d[k].astype(t)).to(dev)
    d["foot_verts"] = [(d["j"][:, 0] == int(i)).nonzero()[:, 0] for i in d["feet"]]
    d["toes"] = [_toe(d["l"][v, 0].cpu().numpy()) for v in d["foot_verts"]]
    other = (~torch.isin(d["j"][:, 0], torch.as_tensor(np.asarray(d["feet"], np.int64), device=dev))).nonzero()[:, 0]
    d["body_verts"] = other[torch.linspace(0, len(other) - 1, 900, device=dev).long()]          # enough to see what touches the floor
    names = [str(x) for x in d["names"]]
    below = [i for i, n in enumerate(names) if n in ("pelvis", "waist") or n[:-1] in ("th", "kn", "sh", "ft")]
    d["high"] = ~np.isin(d["j"][d["body_verts"], 0].cpu().numpy(), below)
    return d


def _toe(foot):
    """From the ankle to the tip of the toes, in the coordinates of the foot."""
    far = np.linalg.norm(foot, axis=1)
    return foot[far > np.quantile(far, .97)].mean(0)


class _Actor:
    """One person wearing one doll."""

    def __init__(self, person, body, color, clothes, floor, dev, style="classic"):
        self.p, self.d = person, _load(body, clothes, dev, style)
        d, on = self.d, np.flatnonzero(person.seen)
        self.color = paint(color, d["t"])
        self.shine = SHINE.get(color, 0.)
        if style == "shell" and color == "white":
            self.color = torch.tensor(gloss.WHITE, device=self.color.device).expand_as(self.color)
        self.scale = float(np.median([pose.body_scale(d, person.joints[f]) for f in on]))
        some = on[::max(1, len(on) // 40)]
        self.up = rest.LEVEL
        seen = [(person.joints[f] + person.cam[f], self.points(f, d["body_verts"]), self.points(f, torch.cat(d["foot_verts"])[::25])) for f in some]
        feet = [f for f, x in zip(some, seen) if rest.stands(*x)]
        self.rests = len(feet) < rest.STANDS * len(some)
        if self.rests:
            self.up = rest.tilt(seen, d["high"])
        else:
            up = np.median([pose.sole_up(d, person.rots[f]) for f in (on if len(feet) == len(some) else feet)], 0)
            self.up = up / np.linalg.norm(up)
        self.floor, self.far = {}, {}
        if floor:
            if not self.rests:
                self.up = ground.level([self.contacts(f) for f in on[::max(1, len(on) // 240)]], self.up)
            for a, b in spans(person):
                at = [self.nodes(f) for f in range(a, b)]
                body = [self.points(f, d["body_verts"], n) for f, n in zip(range(a, b), at)]
                feet = [self.contacts(f, n) for f, n in zip(range(a, b), at)]
                self.floor.update(zip(range(a, b), ground.floors(feet, self.up, [ground.lowest(x, self.up, self.scale) for x in body])))
                sole = torch.cat(d["foot_verts"])[::25]
                self.far.update((f, self.behind(f, x, self.points(f, sole, n))) for f, x, n in zip(range(a, b), body, at))

    def points(self, f, part, n=None):
        return pose.skin(self.d, n or self.nodes(f), part).cpu().numpy()

    def behind(self, f, body, feet):
        """The point on the floor furthest back under whatever stands or lies on it, so that nothing of her is in front of the wall."""
        n, pt = self.floor[f]
        near = [x[(x - pt) @ n < reach] for x, reach in ((feet, .04), (body, .12))]
        if ((body - pt) @ n).min() > .05:                        # on her feet
            near = near[:1]
        x = np.concatenate([*near, pt[None]])
        x = x - ((x - pt) @ n)[:, None] * n
        return x[np.argmin(x[:, 1] / x[:, 2])]

    def contacts(self, f, n=None):
        """Lowest point of both feet."""
        n = n or self.nodes(f)
        return [ground.lowest(pose.skin(self.d, n, v).cpu().numpy(), self.up, self.scale) for v in self.d["foot_verts"]]

    def nodes(self, f):
        p = self.p
        return pose.solve(self.d, p.joints[f], p.rots[f], p.cam[f], self.scale, self.up)

    def feet(self, H):
        """Height of the floor under this person in every frame, as a share of the picture; nan = not there."""
        y = np.full(len(self.p.seen), np.nan)
        for f, pt in self.far.items():
            y[f] = -1. if self.rests and rest.from_above(self.up) else pt[1] / pt[2] * self.p.focal[f] / H + .5
        return y


@torch.inference_mode()
def render_frames(people, size, frames, looks, default, clothes, background, steady_motion, device, cuts=(), tick=lambda: None, style="classic", show="everybody"):
    """One frame after the other: (picture (H,W,3), mask (H,W)), both on `device`. Nothing is collected, so the clip may be long."""
    H, W = size
    people = number(mend(recognise(settle(people, (H, W)), cuts), cuts, (H, W)), (H, W))
    looks = [looks[i] if i < len(looks) else default for i in range(len(people))]
    if show != "everybody" and people:                           # whoever stays keeps the number and the look she has among all of them
        stay = [lead.find(people, (H, W))] if show == "lead" else [i for i, (_, c) in enumerate(looks) if c == show]
        if not stay:
            raise ValueError(f"show: the person marked {show} is not in this film, only {len(people)} {'person was' if len(people) == 1 else 'people were'} found.")
        people, looks = [people[i] for i in stay], [looks[i] for i in stay]
    if steady_motion:
        people = [steady(p) for p in people]
    if any(p.hidden is not None for p in people):                # only the long-video step knows who covers whom
        people = keep_apart(people)
    studio = background == "studio"
    actors = []
    for i, p in enumerate(people):
        actors.append(_Actor(p, *looks[i], clothes, studio, device, style))
        tick()
    line = [None] * frames
    if studio:
        feet = np.stack([a.feet(H) for a in actors]) if actors else np.full((1, frames), np.nan)
        some = np.isfinite(feet).any(0)
        far = np.full(frames, np.nan)
        far[some] = np.nanmin(feet[:, some], 0)
        line = horizon.lines(far, cuts)
    at, back = object(), None
    for f in range(frames):
        if back is None or (studio and line[f] != at):
            at, back = line[f], bg.backdrop(background, W, H, line[f], device)
        B = back
        here = [a for a in actors if a.p.seen[f]]
        alpha = torch.zeros((H, W), device=device)
        if here:
            focal = float(here[0].p.focal[f])
            V = []
            for a in here:
                v = pose.skin(a.d, a.nodes(f))
                if studio:
                    B = B * shade.on_floor(v, a.d["f"], focal, W, H, a.floor[f])[..., None]
                V.append(v)
            if style == "shell":
                rgb, alpha = gloss.render([(v, a.d["f"], a.color, a.d["suit"], a.shine) for v, a in zip(V, here)], focal, W, H)
            else:
                first = np.cumsum([0] + [len(v) for v in V])
                rgb, alpha = shade.render(torch.cat(V), torch.cat([a.d["f"] + int(o) for a, o in zip(here, first)]), torch.cat([a.color for a in here]), focal, W, H,
                                          shine=torch.cat([torch.full((len(v),), a.shine, device=device) for v, a in zip(V, here)]) if any(a.shine for a in here) else None)
            B = rgb * alpha[..., None] + B * (1 - alpha[..., None])
        yield B.clamp(0, 1), alpha
        tick()


def render_clip(pose_data, track_data, looks, default, clothes, background, steady_motion, device, tick=lambda: None, style="classic", show="everybody"):
    """looks: (body, colour) for each person from left to right; anyone beyond the list gets `default`."""
    people, (H, W) = read_people(pose_data, track_data)
    F = len(pose_data["frames"])
    images, mask = torch.zeros((F, H, W, 3)), torch.zeros((F, H, W))
    for f, (picture, alpha) in enumerate(render_frames(people, (H, W), F, looks, default, clothes, background, steady_motion, device, tick=tick, style=style, show=show)):
        images[f], mask[f] = picture.cpu(), alpha.cpu()
    return images, mask
