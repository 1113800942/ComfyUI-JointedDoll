"""Check program for whole videos. Usage: python check_long.py <ComfyUI folder> <video with sound> [minutes]
Finder and pose model are replaced by stand-ins that write down what they were asked, so this runs without a graphics card.
Every rule comes from the requirements: nothing computed twice, nobody computed who is not there, no frame lost at a seam,
a stopped run goes on where it stopped, sound in step, memory does not grow with the length."""
import ast, io, os, shutil, sys, tempfile, time
COMFY, VIDEO, MINUTES = sys.argv[1], sys.argv[2], float(sys.argv[3]) if len(sys.argv) > 3 else 0
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [COMFY, ROOT]
sys.argv = ["x", "--cpu"]
import comfy.options
comfy.options.enable_args_parsing()
import av, numpy as np, torch
from comfy_api.latest import InputImpl, Types
import comfy.utils
from film import body, faces, follow, looks, make, sink, source, store
bad = 0


def ok(name, good, note=""):
    global bad
    bad += not good
    print(("PASS " if good else "FAIL ") + name, note, flush=True)


# 1 structure
rules = {"film/make.py": {"body", "faces", "follow", "looks", "sink", "source", "store"}, "nodes.py": {"doll.backdrop", "doll.color", "doll.people", "doll.pipeline", "film"}}
for f in ["nodes.py"] + ["film/" + x for x in sorted(os.listdir(ROOT + "/film")) if x.endswith(".py")]:
    uses = set()
    for n in ast.walk(ast.parse(open(f"{ROOT}/{f}", encoding="utf8").read())):
        if isinstance(n, ast.ImportFrom) and n.level:
            uses |= {n.module} if n.module else {a.name for a in n.names}
    ok(f"structure {f}", uses <= rules.get(f, set()), str(uses - rules.get(f, set())))

# 2 reading: the same frames as ComfyUI's own reader, one at a time
whole = InputImpl.VideoFromFile(VIDEO)
with torch.inference_mode():
    for name, v in (("trimmed", whole.as_trimmed(1.0, 1.5)), ("from the end", InputImpl.VideoFromFile(VIDEO, start_time=-1.0)), ("in memory", InputImpl.VideoFromFile(io.BytesIO(open(VIDEO, "rb").read())).as_trimmed(2.0, .5))):
        c = v.get_components()
        film = source.Film(v, .3)
        got = list(film.frames())
        H, W = film.size
        want = comfy.utils.common_upscale(c.images[..., :3].movedim(-1, 1), W, H, "area", "disabled").movedim(1, -1)
        same = len(got) == len(want) and max(float((a.float() / 255 - b).abs().max()) for a, b in zip(got, want)) <= 1.01 / 255
        ok(f"frames equal ComfyUI's reader: {name}", same, f"{len(got)} frames {W}x{H}")
        late = list(film.frames(5))
        ok(f"going on in the middle: {name}", len(late) == len(got) - 5 and torch.equal(late[0], got[5]))
        n = sum(x.shape[1] for x in film.sound()[2])
        ok(f"sound as long as the picture: {name}", abs(n / film.sound()[0] - len(got) / float(film.fps)) < .06, f"{n / film.sound()[0]:.3f} s / {len(got) / float(film.fps):.3f} s")
    made = InputImpl.VideoFromComponents(Types.VideoComponents(images=c.images, audio=c.audio, frame_rate=c.frame_rate))
    ok("video made of pictures works too", len(list(source.Film(made, .3).frames())) == len(c.images) and source.Film(made, .3).sound() is not None)

# 3 parts. Stand-ins: person 0 always there, 1 leaves at frame 150, 2 arrives at frame 130, 3 is an empty mask that never shows
asked, posed = [], []
HM = 64


def world(f):
    m = np.zeros((4, HM, HM), bool)
    m[0, 10:50, 4:20] = True
    m[1, 10:50, 24:40] = f < 150
    m[2, 10:50, 44:60] = f >= 130
    return m


class Clock:
    at = 0


def fake_follow(model, cond, frames, start, threshold, most):
    n, first = len(frames), Clock.at - (start is not None)
    asked.append((first, n))
    rows, slots = [], [w for w in range(4) if start is not None and any(np.array_equal(s.numpy(), world(first)[w]) for s in start)]
    if start is None:
        slots = []
    for f in range(first, first + n):
        w = world(f)
        slots += [k for k in range(3) if w[k].any() and k not in slots]
        rows.append([w[k] for k in slots])
    K = len(slots) + 1                                           # one track that never shows anybody
    out = np.zeros((n, K, HM, HM), bool)
    for i, r in enumerate(rows):
        out[i, :len(r)] = r
    Clock.at = first + n
    fake_follow.slots = slots
    return torch.from_numpy(np.packbits(out, axis=-1, bitorder="little"))


def fake_solve(model, frames, packed, fov, hands, tick):
    base = Clock.at - len(frames)
    see = np.argwhere(packed.flatten(2).any(-1).numpy())
    posed.extend((base + f, fake_follow.slots[k]) for f, k in see)
    r = body.nobody()
    r.update(frame=see[:, 0].astype(np.int32), person=see[:, 1].astype(np.int32), track=see[:, 1].astype(np.int32), hidden=np.zeros(len(see), np.float32), area=np.ones(len(see), np.float32),
             joints=np.zeros((len(see), 127, 3), np.float32), rots=np.zeros((len(see), 127, 3, 3), np.float32),
             cam=np.array([[fake_follow.slots[k], 0, base + f] for f, k in see], np.float32).reshape(-1, 3), focal=np.ones(len(see), np.float32))
    tick(1.)
    return r


real = follow.follow, body.solve, follow.SPECK, make.PART, make.ROOM
follow.follow, body.solve, follow.SPECK, make.ROOM = fake_follow, fake_solve, 10, 1 << 40
tmp = tempfile.mkdtemp()


def run(seconds=0, part=100, thr=.7, stop=None, cache=tmp):
    asked.clear(); posed.clear(); Clock.at = 0
    make.PART = part

    def progress(x):
        if stop is not None and x > stop:
            raise KeyboardInterrupt
    with torch.inference_mode():
        return make.analyse(whole.as_trimmed(0, 9), None, None, None, 0, .25, thr, 16, True, seconds, cache, ["m"], progress)


truth = [(f, k) for f in range(216) for k in range(3) if world(f)[k].any()]
m = run()
F = m["frames"]
ok("no frame lost, none twice", F == 216 and sorted(posed) == truth, f"{F} frames, {len(posed)} poses instead of {F * 4}")
ok("nobody computed who is not there", len(posed) == sum(world(f)[:3].any((1, 2)).sum() for f in range(216)))
ok("seams: one frame shown again to the finder only", asked == [(0, 100), (99, 101), (199, 17)], str(asked))
p = make.people(m)
ok("same person, same number after a seam", len(p) == 3 and all(len(set(q["cam"][q["seen"], 0])) == 1 for q in p), f"{len(p)} people")
ok("every pose in its own frame", all((q["cam"][q["seen"], 2] == np.flatnonzero(q["seen"])).all() for q in p))
ok("comes and goes at the right frame", [int(q["seen"].sum()) for q in sorted(p, key=lambda q: q["cam"][np.argmax(q["seen"]), 0])] == [216, 150, 86])
m = run()
ok("second run computes nothing", not posed and not asked and m["frames"] == 216)
shutil.rmtree(tmp); os.makedirs(tmp)
try:
    run(stop=.75)
except KeyboardInterrupt:
    pass
m2 = run()
ok("a stopped run goes on after the last finished part", asked == [(-1, 101), (99, 17)] or [n for _, n in asked] in ([101, 17], [17]), str(asked))
ok("and ends with all frames", m2["frames"] == 216)
run(thr=.6)
ok("other settings are not mixed up", len(posed) > 0)
m = run(seconds=5)
ok("max_seconds: the rest is not computed", m["frames"] == 120 and max(f for f, _ in posed) == 119, f"{m['frames']} frames")
m = run(part=108)
ok("clip that ends exactly on a seam", m["frames"] == 216)
m = run(part=108); ok("and is known to be complete", not posed and not asked)
m = run(cache=os.path.join(VIDEO, "no"))
ok("no writable disk: works, keeps nothing", m["frames"] == 216)
store.LIMIT, lim = 1000, store.LIMIT
os.makedirs(tmp + "/somebody_elses"); open(tmp + "/somebody_elses/x.bin", "wb").write(b"0" * 5000)
run(thr=.55)
left = sorted(os.listdir(tmp))
ok("old clips are cleaned up, other files never", len(left) == 2 and "somebody_elses" in left, str(len(left)))
store.LIMIT = lim

# 3a where the parts are kept: ComfyUI's temp folder, or the one place this machine names; no other drive is ever looked at
a, b = os.path.join(tmp, "t"), os.path.join(tmp, "u"); os.makedirs(b)
ok("kept in ComfyUI's temp folder", store.root(a, b) == os.path.join(a, "jointed_doll"))
open(os.path.join(b, store.PLACE), "w").write(os.path.join(tmp, "mine") + "\n")
ok("or where this machine says", store.root(a, b) == os.path.join(tmp, "mine"))
open(os.path.join(b, store.PLACE), "w").write("not a full path\n")
ok("nonsense there is ignored", store.root(a, b) == os.path.join(a, "jointed_doll"))
import re
ok("no drive letters and no fixed places in the code", not [f for r, _, fs in os.walk(ROOT) for f in fs if f.endswith(".py") and "tests" not in r and re.search(r"[A-Z]:[\\/]|ascii_uppercase|/home/|expanduser", open(os.path.join(r, f), encoding="utf8").read())])
shutil.rmtree(b)


class _Old:                                                      # a video of ComfyUI before 0.47: no cropping
    def __init__(self, v): self.v = v
    def __getattr__(self, n):
        if n == "get_active_crop_rect": raise AttributeError(n)
        return getattr(self.v, n)


ok("ComfyUI before 0.47: the same clip has the same name", source.Film(_Old(whole), 1.0).identity() == source.Film(whole, 1.0).identity() or not hasattr(whole, "get_active_crop_rect") or whole.get_active_crop_rect() is None)

# 3b people come and go all the time: more visitors than places. Visitor v is there from frame 20v to 20v+30
follow.follow, body.solve, HMV = None, None, 64
def visitors(f):
    return [v for v in range(max(0, (f - 30) // 20), f // 20 + 1) if 20 * v <= f < 20 * v + 30 and 20 * v < 216]


def few_places(model, cond, frames, start, threshold, most):
    n, first = len(frames), Clock.at - (start is not None)
    asked.append((first, n))
    slots = [] if start is None else visitors(first)[:len(start)]
    out = np.zeros((n, most, 64, 64), bool)
    for i in range(n):
        for v in visitors(first + i):
            if v not in slots and len(slots) < most:             # like the real one: no place left, nobody new
                slots.append(v)
            if v in slots:
                out[i, slots.index(v), 5:60, 5:60] = True
    few_places.slots, few_places.base = slots, first + (start is not None)
    return torch.from_numpy(np.packbits(out[:, :max(1, len(slots))], axis=-1, bitorder="little"))


def solve_v(model, frames, packed, fov, hands, tick):
    base = few_places.base
    see = np.argwhere(packed.flatten(2).any(-1).numpy())
    posed.extend((base + f, few_places.slots[k]) for f, k in see)
    Clock.at = base + len(frames)
    r = body.nobody()
    r.update(frame=see[:, 0].astype(np.int32), person=see[:, 1].astype(np.int32), track=see[:, 1].astype(np.int32), hidden=np.zeros(len(see), np.float32), area=np.ones(len(see), np.float32), joints=np.zeros((len(see), 127, 3), np.float32),
             rots=np.zeros((len(see), 127, 3, 3), np.float32), cam=np.array([[few_places.slots[k], 0, base + f] for f, k in see], np.float32).reshape(-1, 3), focal=np.ones(len(see), np.float32))
    tick(1.)
    return r


follow.follow, body.solve, follow.SPECK = few_places, solve_v, 10
asked.clear(); posed.clear(); Clock.at, make.PART = 0, 200
with torch.inference_mode():
    m = make.analyse(whole.as_trimmed(0, 9), None, None, None, 0, .25, .7, 6, True, 0, tmp, ["visitors"], lambda x: None)
want_v = sorted((f, v) for f in range(216) for v in visitors(f))
ok("more visitors than places: nobody is missed", m["frames"] == 216 and sorted(posed) == want_v, f"{len(posed)} of {len(want_v)} poses, parts {asked}")
p = make.people(m)
ok("and everybody keeps one number", len(p) == len({v for _, v in want_v}) and all(len(set(q["cam"][q["seen"], 0])) == 1 for q in p), f"{len(p)} people")
follow.follow, body.solve = fake_follow, fake_solve

# 3c looks: colours are read where the pose says the part is
J = np.zeros((127, 3), np.float32)
for i, xyz in {113: (0, -.75, 0), 110: (0, -.62, 0), 37: (0, -.5, 0), 36: (0, -.35, 0), 35: (0, -.2, 0), 1: (0, 0, 0), 39: (-.2, -.5, 0), 40: (-.35, -.3, 0), 42: (-.45, -.1, 0), 75: (.2, -.5, 0), 76: (.35, -.3, 0), 78: (.45, -.1, 0),
               2: (-.1, 0, 0), 3: (-.12, .4, 0), 4: (-.12, .8, 0), 18: (.1, 0, 0), 19: (.12, .4, 0), 20: (.12, .8, 0)}.items():
    J[i] = xyz
row = {"joints": J[None], "cam": np.array([[0, 0, 4.]], np.float32), "focal": np.array([1400.], np.float32), "frame": np.zeros(1, int), "track": np.zeros(1, int)}
pic = torch.full((1, 800, 480, 3), 40, dtype=torch.uint8)
y = lambda v: int(v / 4 * 1400 + 400)
pic[0, y(-.9):y(-.6)] = torch.tensor([20, 20, 20], dtype=torch.uint8)
pic[0, y(-.6):y(.02)] = torch.tensor([200, 30, 30], dtype=torch.uint8)
pic[0, y(.02):y(.42)] = torch.tensor([30, 30, 200], dtype=torch.uint8)
pic[0, y(.42):] = torch.tensor([240, 240, 240], dtype=torch.uint8)
full = torch.full((1, 1, 1008, 126), 255, dtype=torch.uint8)
CPU = torch.device("cpu")
seen = looks.note(pic, full, row, CPU)
def one(rgb):
    """The bin a plain picture of this colour falls into, next to the same surroundings."""
    x = looks._cells(looks._daylight(torch.nn.functional.interpolate(pic[0].movedim(-1, 0)[None].float() / 255, size=(200, 120), mode="area")[0].movedim(0, -1)))
    return int(x[rgb // 4, 60])


top = [int(np.argmax(c)) if c.any() else None for c in seen["colour"][0]]
want_c = [one(y(v)) for v in (-.8, -.68, -.4, -.1, -.4, -.2, .2, .6, .8)]
ok("looks: hair, face, chest, belly, arms, legs, feet each get their own colour", top == want_c and len(set(top)) == 4, str((top, want_c)))
half = full.clone(); half[:, :, 504:] = 0
part = looks.note(pic, half, row, CPU)["colour"][0]
ok("looks: a covered part is left open, not guessed", part[0].any() and not part[7].any() and not part[8].any())
some = torch.rand(40, 40, 3) * .5 + .2
tint = lambda x: looks._lab(x)[..., 1:]
off, on = (float((tint(f(some * torch.tensor([1., .8, .55]))) - tint(f(some))).abs().mean()) for f in (lambda x: x, looks._daylight))
ok("looks: the colour of the stage light is taken out", on < .4 * off, f"tints {off:.1f} off, now {on:.1f}")
ok("looks: a black picture says nothing", len(looks.note(pic * 0, full, row, CPU)["look_row"]) == 0)

# 3d faces: optional, one face for one person, only inside her own mask
from types import SimpleNamespace as NS
def face(x, y, s, who, sure=.9):
    return NS(bbox=np.array([x - s / 2, y - s / 2, x + s / 2, y + s / 2], float), det_score=sure, normed_embedding=np.eye(512)[who])
two = {k: np.repeat(v, 2, 0).copy() for k, v in row.items()}
two["cam"][1, 0] = .3                                            # a second woman half a head further right
two["track"] = np.array([0, 1])
left = np.zeros((1008, 126), np.uint8); left[:, :70] = 255
right = 255 - left
masks = torch.from_numpy(np.stack([left, right])[None])
head = [(240 + c * 350, y(-.75)) for c in (0, .3)]
r = faces.Reader()
r.where, r.app = ("", "x"), NS(get=lambda im: [face(*head[1], 60, 7), face(*head[0], 60, 5), face(60, 700, 60, 9), face(*head[0], 10, 3), face(*head[0], 60, 4, .2)])
got = r.note(pic, masks, two, np.array([0, 1]))
ok("faces: everybody gets her own face, strangers and doubtful ones nobody", got.argmax(1).tolist() == [5, 7] and got.any(1).all(), str(got.argmax(1).tolist()))
masks[:, 1] = 0
ok("faces: a face outside the mask is somebody else's", r.note(pic, masks, two, np.array([0, 1])).any(1).tolist() == [True, False])
r.app = NS(get=lambda im: 1 / 0)
ok("faces: InsightFace that fails does not stop the run", not r.note(pic, masks, two, np.array([0, 1])).any() and r.app is None)
r = faces.Reader(); r.where = None
ok("faces: works without InsightFace", r.note(pic, masks, two, np.array([0, 1])).shape == (2, 512))

# 4 cuts
d = np.random.default_rng(0).random(216).astype(np.float32) * .02
d[80] = .35
ok("a cut is noticed, dancing is not", make.cuts({"parts": [{"change": d[:100]}, {"change": d[100:]}]}).tolist() == [80])

# 5 writing: size, rate, length, sound in step
m = run(seconds=6)
out = os.path.join(tmp, "out.mp4")
H, W = m["size"]
make.write(m, (torch.full((H, W, 3), (i % 24) / 24) for i in range(m["frames"])), out)
c = InputImpl.VideoFromFile(out).get_components()
o = whole.as_trimmed(0, 6).get_components()
ok("film: frames, size, rate", tuple(c.images.shape) == (144, H, W, 3) and c.frame_rate == o.frame_rate, str((tuple(c.images.shape), c.frame_rate)))
ok("film: right picture at the right time", all(abs(float(c.images[i].mean()) - (i % 24) / 24) < .02 for i in range(0, 144, 7)))
a, b = (x.audio["waveform"][0].mean(0).numpy() for x in (c, o))
n = min(len(a), len(b)); A, B = np.abs(a[:n]), np.abs(b[:n])
k = 4096
cc = np.fft.irfft(np.fft.rfft(a[:n], 2 * n) * np.conj(np.fft.rfft(b[:n], 2 * n)))
shift = int(np.argmax(cc)); shift = shift - 2 * n if shift > n else shift
ok("film: sound of the original, in step", abs(shift) < .03 * o.audio["sample_rate"] and cc.max() / np.sqrt((a[:n] ** 2).sum() * (b[:n] ** 2).sum()) > .95, f"{shift / o.audio['sample_rate'] * 1000:.0f} ms off")
ok("film: sound as long as the picture", abs(len(a) / c.audio["sample_rate"] - 6) < .1, f"{len(a) / c.audio['sample_rate']:.2f} s")
again = InputImpl.VideoFromFile(out); again.save_to(os.path.join(tmp, "saved.mp4"))
ok("Save Video keeps it as it is", os.path.getsize(os.path.join(tmp, "saved.mp4")) > .9 * os.path.getsize(out))
quiet = m["film"]; quiet.sound = lambda: None
make.write(m, (torch.zeros((H, W, 3)) for i in range(5)), out)
ok("video without sound works", InputImpl.VideoFromFile(out).get_components().audio is None)

# 6 graphics cards
follow.follow, body.solve, follow.SPECK, make.PART, make.ROOM = real
ok("batch follows the card", [body.batch_size(True, g << 30) for g in (6, 8, 12, 16, 24, 32)] == [4, 13, 33, 54, 64, 64], str([body.batch_size(True, g << 30) for g in (6, 8, 12, 16, 24, 32)]))

# 7 memory over a long clip, real sizes
if MINUTES:
    import gc, threading
    del a, b, c, o, m, m2, p, made, got, want, late, film, quiet, A, B, cc
    gc.collect()
    def rss():
        return int(open("/proc/self/statm").read().split()[1]) * 4096 / 2 ** 30
    total = int(MINUTES * 60 * 24)
    HM = 1008

    class Long:
        size, fps = (1368, 768), 24
        def __init__(self, *a): pass
        def count(self): return total
        def identity(self): return "long"
        def sound(self): return None
        def frames(self, skip=0):
            for i in range(skip, total):
                yield torch.full((1368, 768, 3), i % 255, dtype=torch.uint8)
    people_n = 5

    def lf(model, cond, frames, start, thr, most):
        x = torch.zeros((len(frames), people_n, HM, HM // 8), dtype=torch.uint8); x[:, :, 100:900, 20:60] = 255
        return x

    def ls(model, frames, packed, fov, hands, tick):
        n = len(frames) * people_n
        r = body.nobody()
        r.update(frame=np.repeat(np.arange(len(frames)), people_n).astype(np.int32), person=np.tile(np.arange(people_n), len(frames)).astype(np.int32), track=np.tile(np.arange(people_n), len(frames)).astype(np.int32), hidden=np.zeros(n, np.float32), area=np.ones(n, np.float32),
                 joints=np.ones((n, 127, 3), np.float32), rots=np.ones((n, 127, 3, 3), np.float32), cam=np.ones((n, 3), np.float32), focal=np.ones(n, np.float32))
        return r
    source.Film, follow.follow, body.solve = Long, lf, ls
    peak, go = [rss()], [True]
    base = peak[0]

    def watch():
        while go[0]:
            peak.append(rss()); time.sleep(.05)
    threading.Thread(target=watch, daemon=True).start()
    m = make.analyse(None, None, None, None, 0, 1., .7, 16, True, 0, tmp, ["m"], lambda x: None)
    disk = sum(e.stat().st_size for d in os.scandir(tmp) if d.is_dir() for e in os.scandir(d)) / 2 ** 30
    a = max(peak); held = rss(); p = make.people(m); b = max(peak); go[0] = False
    ok(f"{MINUTES:g} minutes, {people_n} people: memory", b - base < 6.5, f"peak {b - base:.1f} GB while computing {a - base:.1f}, held afterwards {held - base:.1f}; all frames at once would be {total * 1368 * 768 * 12 / 2 ** 30:.0f} GB; disk {disk:.2f} GB")
shutil.rmtree(tmp, ignore_errors=True)

# 8 the node's choices: names, numbers and what the workflow's windows say about them
import importlib, json
sys.path.insert(0, os.path.dirname(ROOT))
nodes = importlib.import_module(os.path.basename(ROOT) + ".nodes")
base = dict(body="female", skin_color="white", style="athletic", show="everybody", background="studio")
place = {"body": 0, "skin_color": 1, "style": 2, "show": 3, "background": 4}
means = {"all": "everybody"}
for kind in ("video", "image"):
    g = json.load(open(ROOT + f"/example_workflows/JointedDoll_{kind}-RH.json", encoding="utf8"))
    N = {n["id"]: n for n in g["nodes"]}
    seen = 0
    for l, a, i, b, j, _ in g["links"]:
        name = N[b]["inputs"][j]["name"]
        if name in place:
            said = re.findall(r"(\d) (\w+)", N[a]["title"].split(":", 1)[1])
            got = [(n, nodes.look_of(**{**base, name: int(n)})[place[name]]) for n, _ in said]
            ok(f"{kind}: window '{name}' says what its numbers do", len(said) >= 3 and [(n, means.get(w, w)) for n, w in said] == got, str(got))
            seen += 1
    ok(f"{kind}: all five number windows are there", seen == 5)
ok("names work too, however written", nodes.look_of("Male", " Silver", "SHELL", "Lead", "Green") == ("male", "silver", "shell", "lead", "green"))
L = nodes.marks_of({}, "male blue, same, 1, female 2")
ok("people: one line, from left to right, names or numbers", L[:5] == [("male", "blue"), (None, None), (None, "pink"), ("female", "yellow"), (None, None)], str(L[:5]))
ok("people: numbers alone, whatever stands between them", nodes.marks_of({}, "1、2，0;4")[:5] == [(None, "pink"), (None, "yellow"), (None, None), (None, "blue"), (None, None)])
ok("people: empty changes nothing", nodes.marks_of({"person_2_color": "blue"}, "")[:3] == [(None, None), (None, "blue"), (None, None)])


def said(f):
    try:
        f()
    except ValueError as e:
        return str(e)
    return ""


ok("a wrong word or number is refused, with what is allowed", "male" in said(lambda: nodes.marks_of({}, "male, tall")) and "0 white" in said(lambda: nodes.look_of(1, 9, 1, 0, 1)) and "7 lead" in said(lambda: nodes.look_of(1, 0, 1, 8, 1)))
ok("two people without a comma are refused", "comma" in said(lambda: nodes.marks_of({}, "1 2 3")) and "comma" in said(lambda: nodes.marks_of({}, "male female 1")))
now = dict(body="female", skin_color=1, background=1, clothes=True, steady_motion=True, style=1)
V, R = nodes.JointedDollVideo.check_lazy_status, nodes.JointedDollRender.check_lazy_status
ok("a wrong setting stops the run before the motion is asked for", "skin color" in said(lambda: V(motion=None, show=0, people="0, 1", **now)) and "nobody" in said(lambda: V(motion=None, show=3, people="2", **now)) and "skin color" in said(lambda: R(pose_data=None, show=1, **now)))
ok("a good setting asks for it, once", V(motion=None, show=2, people="0, 2", **now) == ["motion"] and V(motion={}, show=0, **now) == [] and R(pose_data=None, track_data=None, show=7, **now) == ["pose_data", "track_data"] and R(pose_data={}, show=0, **now) == [])
S = {n: c.define_schema() for n, c in (("video", nodes.JointedDollVideo), ("image", nodes.JointedDollRender))}
ok("both nodes offer the same look", [i.id for i in S["video"].inputs[1:]] == [i.id for i in S["image"].inputs[2:]])

print("RESULT:", "ALL PASS" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
