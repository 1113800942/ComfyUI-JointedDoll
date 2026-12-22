"""Module MAKE: the conductor for whole videos. The only file here that calls more than one module.

analyse: VIDEO -> SOURCE -> (part by part: FOLLOW -> BODY -> LOOKS, FACES -> STORE) -> motion
render:  motion -> doll/pipeline.py -> SINK -> finished film

motion = {"parts": [arrays of one part], "frames", "size", "fps", "film"}
A part is at most PART frames, and ends sooner if the follower has no free places left: a place is used up by everybody who
comes in, and once all are taken nobody new would be seen. The next part starts with only the people who are there. Each part starts on the last frame of the part before, only for the follower; every pose is
computed once, because the pose step looks at one frame at a time."""
import itertools

import numpy as np
import torch

import comfy.model_management

from . import body, faces, follow, looks, sink, source, store

PART = 600                      # frames; about 20 to 25 seconds
WHAT = ("joints", "rots", "cam", "focal", "hidden")      # what is kept of a person in every frame
ROOM = 3 << 30                  # bytes of working-size pictures held at a time
FORMAT = 3                      # raise when the content of a part changes: old files are then ignored


def _small(x):
    """Tiny grey picture, to notice cuts."""
    return torch.nn.functional.interpolate(x.float().mean(-1)[None, None] / 255, size=(32, 32), mode="area")[0, 0]


def analyse(video, tracker, conditioning, model, fov, megapixels, threshold, max_objects, hands, seconds, cache, names, progress):
    """seconds: longest stretch to work on, 0 = the whole clip. names: whatever else tells two runs apart (models, prompt).
    progress(share of the clip that is done)."""
    film, reader = source.Film(video, megapixels), faces.Reader()
    keep = store.Store(cache, store.key(FORMAT, PART, film.identity(), megapixels, round(float(fov), 2), threshold, max_objects, hands, float(seconds), reader.name, *names))
    most = max(1, round(seconds * film.fps)) if seconds > 0 else None
    total = min(film.count(), most or 1 << 60)
    parts, done, line = [], 0, None
    for i in itertools.count():
        part = keep.read(i)
        if part is None:
            before = parts[-1] if parts else None
            if line is None:                                     # go on where the store ends: one frame earlier, for the follower
                line = itertools.islice(film.frames(max(0, done - 1)), None if most is None else most - max(0, done - 1))
                last = next(line, None) if done else None
            part, last, line = _part(film, line, last, before, tracker, conditioning, model, fov, threshold, max_objects, hands, reader,
                               lambda share, n: progress((done + share * n) / max(total, done + n)))
            if part is None:                                     # the clip ended exactly with the part before
                if parts:
                    keep.write(i - 1, {**parts[-1], "end": True})
                break
            keep.write(i, part)
        parts.append(part)
        done += int(part["frames"])
        progress(done / max(total, done))
        if part["end"]:
            break
    reader.close()
    if not done:
        raise ValueError("The video has no frames (check start_time and duration).")
    return {"parts": parts, "frames": done, "size": tuple(int(x) for x in parts[0]["size"]), "fps": film.fps, "film": film}


def _part(film, line, last, before, tracker, conditioning, model, fov, threshold, max_objects, hands, reader, progress):
    first = next(line, None)
    if first is None:
        return None, last, line
    most = int(np.clip(ROOM // first.numel(), 120, PART))
    lead = 0 if last is None else 1                              # the seam frame is shown to the follower, not computed again
    frames = torch.empty((lead + most, *first.shape), dtype=torch.uint8)      # filled in place, so the pictures exist once
    if lead:
        frames[0] = last
    n, change, before_small = 0, [], _small(last if lead else first)
    for x in itertools.chain([first], itertools.islice(line, most - 1)):
        frames[lead + n] = x
        small = _small(x)
        change.append(float((small - before_small).abs().mean()))
        before_small, n = small, n + 1
    frames, change, final = frames[:lead + n], np.array(change, np.float32), x
    progress(.02, n)
    names, start = (before["carry_names"].tolist(), torch.from_numpy(before["carry"])) if before is not None and len(before["carry_names"]) else ([], None)
    fresh = int(before["next_name"]) if before is not None else 0
    end = n < most
    packed = follow.follow(tracker, conditioning, frames, start, threshold, max_objects)
    stop = lead + n if packed is None else follow.places_gone(packed, max_objects, lead)
    if stop < lead + n:                                          # hand the rest back; the next part sees it with free places
        line = itertools.chain(frames[stop:].clone(), line)
        frames, packed, change, n, end = frames[:stop], packed[:stop], change[:stop - lead], stop - lead, False
        final = frames[-1].clone()
    progress(.2, n)
    out = {"frames": n, "size": np.array(film.size), "change": change, "end": end}
    if packed is None:
        out.update(body.nobody(), **looks.nothing(), face=faces.nothing(), carry_names=np.zeros(0, int), carry=np.zeros((0, 8, 8), bool), next_name=fresh)
        return out, final, line
    names = names + list(range(fresh, fresh + packed.shape[1] - len(names)))
    there, masks = follow.hand_over(packed)
    out.update(carry_names=np.array([names[k] for k in there], int), carry=masks.numpy(), next_name=max([fresh, *(x + 1 for x in names)]))
    got = body.solve(model, frames[lead:], packed[lead:], fov, hands, lambda share: progress(.2 + .8 * share, n))
    got.update(looks.note(frames[lead:], packed[lead:], got, comfy.model_management.get_torch_device()))
    got["face"] = reader.note(frames[lead:], packed[lead:], got, got["look_row"])
    got["person"] = np.array(names, np.int32)[got["person"]]
    out.update(got)
    return out, final, line


def people(motion):
    """The parts joined: one dictionary of arrays per person, over the whole clip (hole = not visible)."""
    F, at, seen = motion["frames"], 0, {}
    for part in motion["parts"]:
        f = part["frame"] + at
        for k in np.unique(part["person"]):
            i = part["person"] == k
            p = seen.setdefault(int(k), {"seen": np.zeros(F, bool), "area": np.zeros(F), "rows": [], "look": []})
            p["seen"][f[i]], p["area"][f[i]] = True, part["area"][i]
            q = i[part["look_row"]]                              # looks are taken every few frames
            p["look"].append((f[part["look_row"][q]], part["colour"][q], part["face"][q]))
            p["rows"].append((f[i], {n: part[n][i] for n in WHAT}))
        at += int(part["frames"])
    out = []
    for k in sorted(seen):
        p, rows = seen[k], seen[k].pop("rows")
        for n in WHAT:
            x = np.empty((F, *rows[0][1][n].shape[1:]), rows[0][1][n].dtype)
            x[:] = rows[0][1][n][0]
            for f, r in rows:
                x[f] = r[n]
            p[n] = x
        p["look"] = tuple(np.concatenate(x) for x in zip(*p["look"]))
        out.append(p)
    return out


def cuts(motion):
    """Frames where the camera cuts to another shot."""
    d = np.concatenate([p["change"] for p in motion["parts"]])
    near = np.array([np.median(d[max(0, i - 6):i + 7]) for i in range(len(d))])
    return np.flatnonzero((d > .10) & (d > 5 * near + .02))


def write(motion, frames, path):
    """frames: (H,W,3) tensors 0..1 from the pipeline, in order."""
    H, W = motion["size"]
    out = sink.Sink(path, H, W, motion["fps"], motion["film"].sound())
    try:
        for x in frames:
            out.write((x * 255).round().to(torch.uint8).cpu().numpy())
    finally:
        out.close()
