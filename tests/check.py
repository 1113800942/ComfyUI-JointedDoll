"""Check program. Usage: python check.py <pose.pkl> [out_dir]   (pose.pkl = list of single-person MHR_POSE_DATA, one per frame)
Every rule comes from the requirements; nothing ships unless all lines say PASS."""
import ast, os, pickle, sys
import numpy as np, torch
from scipy import ndimage as nd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from doll import ground, pose
from doll.color import COLORS
from doll.people import read_people
from doll.pipeline import _Actor, _load, render_clip
bad = 0


def ok(name, good, note=""):
    global bad
    bad += not good
    print(("PASS " if good else "FAIL ") + name, note, flush=True)


# 1 structure: modules only talk through the pipeline
allowed = {"shade": {"raster"}, "gloss": {"raster", "shade"}, "pipeline": {"backdrop", "gloss", "ground", "pose", "shade", "color", "people", "steady", "presence", "horizon", "identity", "apart", "lead", "rest"}}
for f in sorted(os.listdir(ROOT + "/doll")):
    if f.endswith(".py"):
        uses = set()
        for n in ast.walk(ast.parse(open(f"{ROOT}/doll/{f}", encoding="utf8").read())):
            if isinstance(n, ast.ImportFrom) and n.level:
                uses |= {n.module} if n.module else {a.name for a in n.names}
            ok_import = not (isinstance(n, (ast.Import, ast.ImportFrom)) and any("comfy" in (a.name or "") for a in n.names))
            if not ok_import:
                ok(f"structure {f}", False, "imports comfy")
        if uses - allowed.get(f[:-3], set()):
            ok(f"structure {f}", False, str(uses))
ok("structure: module borders", bad == 0)

clip = pickle.load(open(sys.argv[1], "rb"))
out = sys.argv[2] if len(sys.argv) > 2 else None
CPU = torch.device("cpu")
W0 = {**clip[0]}


def make(idx, people=1, size=(640, 360), shift=.62):
    """Clip of `people` copies side by side, each dancing at another moment."""
    H0, _ = W0["image_size"]
    k = size[0] / H0
    fr = []
    for i in idx:
        row = []
        for q in range(people):
            p = dict(clip[(i + 17 * q) % len(clip)]["frames"][0][0])
            c = np.asarray(p["pred_cam_t"], float).reshape(3).copy()
            c[0] += (q - (people - 1) / 2) * shift * 2
            c[2] *= 1 if people == 1 else 1.9
            row.append({**p, "pred_cam_t": c, "focal_length": np.asarray(p["focal_length"], float) * k})
        fr.append(row)
    return {**W0, "frames": fr, "image_size": size}


def pack(m):                                                    # same bit layout as the SAM3 tracker
    return torch.from_numpy(np.packbits(m, axis=-1, bitorder="little"))


same = ("female", "white")


def run(P, track=None, looks=(), clothes=True, bg="green", steady=True, default=same, style="classic", show="everybody"):
    return render_clip(P, track, list(looks), default, clothes, bg, steady, CPU, style=style, show=show)


def save(im, name):
    if out:
        from PIL import Image
        Image.fromarray((np.concatenate([x.numpy() for x in im], 1) * 255).astype("u1")).save(f"{out}/{name}.png")


# 2 every body, clothed and not, on a still image
tiles = []
for body in ("female", "male", "neutral"):
    for cl in (True, False):
        im, m = run(make([14], size=(960, 540)), clothes=cl, default=(body, "white"))
        lb, n = nd.label(m[0].numpy() > .5)
        s = np.sort(np.bincount(lb.ravel())[1:])[::-1]
        ok(f"still {body} {'clothed' if cl else 'unclothed'}", im.shape == (1, 960, 540, 3) and m.shape == (1, 960, 540) and len(s) >= 1 and s[1:].sum() < .02 * s[0] and bool(torch.isfinite(im).all()))
        tiles.append(im[0, 150:900])
save(tiles, "bodies")

# 2b the other styles: every body, one piece, right size, both hands and shoes, no holes at bent joints
from doll import gloss
from doll.pipeline import STYLES
tiles, tall = [], {}
for style in STYLES:
    for body in ("female", "male", "neutral"):
        im, m = run(make([14], size=(960, 540)), default=(body, "white"), style=style)
        lb, n = nd.label(m[0].numpy() > .5)
        s = np.sort(np.bincount(lb.ravel())[1:])[::-1]
        y = np.flatnonzero((m[0].numpy() > .5).any(1))
        tall[style, body] = np.ptp(y)
        d = _load(body, True, CPU, style)
        both = all((d["j"][:, 0] == int(np.where(d["names"] == h)[0][0])).sum() > 50 for h in ("hmL", "hmR", "ftL", "ftR"))
        ok(f"style {style}: {body}", bool(torch.isfinite(im).all()) and s[1:].sum() < .02 * s[0] and both)
        tiles.append(im[0, 150:900])
save(tiles, "styles")
ok("every style has the same size on the picture", all(abs(tall[a, b] / tall["classic", b] - 1) < .06 for a, b in tall), str({k[0][:4] + " " + k[1]: int(v) for k, v in tall.items()}))
A, _ = run(make([14], size=(960, 540)), style="shell", default=("male", "white"))
B, _ = run(make([14], size=(960, 540)), style="shell", default=("male", "white"), clothes=False)
ok("the shell does not depend on clothes", torch.equal(A, B))
A, m = run(make([14], size=(960, 540)), style="shell", default=("male", "orange"))
x = A[0][m[0] > .99]
ok("a coloured shell: colour, graphite and silver are all there", float((x[:, 0] > 2 * x[:, 2]).float().mean()) > .3 and float((x.amax(1) < .16).float().mean()) > .03 and float(((x.amin(1) > .5) & (x.amax(1) - x.amin(1) < .12)).float().mean()) > .005)
two = [(b, c) for b, c in (("female", "orange"), ("male", "blue"))]
P2 = make([5], 2, (540, 1920))
A, m2 = run(P2, looks=two, style="shell")
ok("two different bodies in shells in one picture", float(((A[0, ..., 0] > 2 * A[0, ..., 2]) & (m2[0] > .99)).float().sum()) > 500 and float(((A[0, ..., 2] > 1.4 * A[0, ..., 0]) & (m2[0] > .99)).float().sum()) > 500)

# 3 clip: size constant, feet on the floor, no jumps
P = make(range(len(clip)))
people, _ = read_people(P)
from doll.steady import steady
a = _Actor(steady(people[0]), *same, True, True, CPU)
gap = []
V = []
for f in range(len(clip)):
    n = a.nodes(f)
    pl, pt = a.floor[f]
    gap.append(min(((ground.lowest(pose.skin(a.d, n, v).numpy(), a.up, a.scale) - pt) @ pl) for v in a.d["foot_verts"]))
    V.append(pose.skin(a.d, n, slice(None, None, 97)).numpy())
h = [np.diff([(ground.lowest(pose.skin(a.d, a.nodes(f), v).numpy(), a.up, a.scale) - a.floor[f][1]) @ a.floor[f][0] for v in a.d["foot_verts"]])[0] for f in range(len(clip))]
ok("the floor is level with both feet, so the shadow meets both", np.median(np.abs(h)) < .02, f"middle {np.median(np.abs(h))*100:.1f} cm")
from doll import horizon
t = np.arange(240)
y = .80 + .015 * np.sin(t / 5)
ok("studio wall rests while people dance on the spot", np.ptp(horizon.lines(y)) < .002, f"{np.ptp(horizon.lines(y))*100:.2f} %")
z = np.where(t < 80, .80, np.where(t < 160, .80 + (t - 80) / 80 * .2, 1.0)) + .01 * np.sin(t / 5)
q = horizon.lines(z)
ok("studio wall follows the camera, smoothly and behind the feet", q[-1] - q[0] > .12 and np.abs(np.diff(q)).max() < .006 and (q < z).all(), f"{q[0]:.2f} -> {q[-1]:.2f}")
z = np.where(t < 100, 1.25, np.where(t < 110, 1.25 - (t - 100) * .04, .85))
q = horizon.lines(z)
ok("fast zoom out: nobody ever stands on the wall", (q <= z - .004).all() and np.abs(np.diff(q)).max() < .04, f"smallest distance {(z - q).min()*100:.1f} %, largest step {np.abs(np.diff(q)).max()*100:.1f} %")
q = horizon.lines(np.where(t < 100, .80, .95), [100])
ok("studio wall changes at once with a cut", abs(q[99] - .765) < .01 and abs(q[100] - .915) < .01)
ok("feet touch the floor in every frame", np.abs(gap).max() < .012, f"worst {np.abs(gap).max()*100:.1f} cm")
V = np.stack(V)
acc = np.linalg.norm(V[2:] - 2 * V[1:-1] + V[:-2], axis=-1).max(1) * 100
ok("no limb jumps", acc.max() < 35, f"worst {acc.max():.0f} cm")
hands = [int(np.where(a.d["names"] == h)[0][0]) for h in ("hmL", "hmR", "ftL", "ftR")]
ok("both hands and feet in the model", all((a.d["j"][:, 0] == h).sum() > 50 for h in hands))

# 3b kneeling, sitting on the floor, lying: the floor is where the body rests, the toes do not go through it, nobody floats in front of the wall
from doll import rest
z = np.load(os.path.join(ROOT, "tests", "poses.npz"))


def still(n, F=3):
    from doll.people import Person
    return Person(np.ones(F, bool), *(np.repeat(z[f"{n}/{q}"][None], F, 0) for q in ("joints", "rots", "cam")), np.full(F, float(z[f"{n}/focal"])), np.full(F, .1))


for n, on_feet, low, high in (("kneeling_01", 0, -10, 15), ("kneeling_07", 0, -10, 15), ("cute_02", 0, -10, 15), ("kneeling_10", 0, -10, 15), ("kneeling-all-fours_02", 0, -10, 15),
                              ("lying_02", 0, -10, 15), ("lying_06", 0, 20, 50), ("lying_07", 0, 40, 65), ("lying_10", 0, 35, 65),
                              ("standing_02", 1, -15, 25), ("special_02", 1, -15, 25), ("sitting_05", 1, -15, 25), ("squatting_06", 1, -15, 25), ("squatting_10", 1, -15, 25)):
    a = _Actor(still(n), *same, True, True, CPU, "athletic")
    pitch = float(np.degrees(np.arctan2(-a.up[2], -a.up[1])))
    N, pt = a.floor[1]
    h = [(a.points(1, v) - pt) @ N for v in a.d["foot_verts"]] + [(a.points(1, a.d["body_verts"]) - pt) @ N]
    wall = a.feet(1256)[1] - horizon.BEHIND
    y = np.concatenate([a.points(1, v)[::20] for v in a.d["foot_verts"]]); y = y[(y - pt) @ N < .05]
    ok(f"floor: {n}", a.rests == (not on_feet) and low <= pitch <= high and min(x.min() for x in h) > -.03 and (y[:, 1] / y[:, 2] * a.p.focal[1] / 1256 + .5).min() > wall,
       f"camera {pitch:.0f} degrees down, deepest point {min(x.min() for x in h)*100:.1f} cm, feet {((y[:, 1] / y[:, 2] * a.p.focal[1] / 1256 + .5).min() - wall)*100:.1f} % in front of the wall")
p_ = still("special_02")
was, pose._lay_feet = pose._lay_feet, lambda *x: None
b = _Actor(p_, *same, True, True, CPU, "athletic").points(0, slice(None, None, 50))
pose._lay_feet = was
ok("a raised foot of somebody standing is left alone", np.allclose(b, _Actor(p_, *same, True, True, CPU, "athletic").points(0, slice(None, None, 50))))

# 4 five people: count, numbering, colours, ghosts
names = ["pink", "blue", "yellow", "orange", "purple"]
P5 = make([5, 6, 7, 8, 9, 10], 5, (540, 1920))
looks = [(b, c) for b, c in zip(("female", "male", "neutral", "female", "male"), names)]
H, W = P5["image_size"]
mask = np.ones((6, 5, 64, 64), bool)
mask[2:, 1] = False                                             # person 2 leaves after frame 2
im, m = run(P5, {"packed_masks": pack(mask)}, looks)
save([im[0], im[3]], "five")


def seen_colors(x, mm):
    x = x.numpy()[mm.numpy() > .9]
    r = {}
    for c in names:
        t = np.array(COLORS[c]); t = t / np.linalg.norm(t)
        r[c] = ((x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-6)) @ t)
    k = np.array(list(r)); w = k[np.argmax(np.stack(list(r.values())), 0)]
    return {c: int((w == c).sum()) for c in names}


c0, c3 = seen_colors(im[0], m[0]), seen_colors(im[3], m[3])
ok("five people, five colours", min(c0.values()) > 800, str(c0))
ok("ghost left out while the tracker sees nothing", c3["blue"] < .1 * c0["blue"], str(c3))
im2, m2 = run(P5, None, looks)
r1, r2 = run(P5, {"packed_masks": pack(mask)}, looks, steady=False)[0], run(P5, None, looks, steady=False)[0]
far = slice(int(W * .66), None)                                 # persons 4 and 5, away from the hidden person's shadow
ok("other people unchanged by the hidden one", float((r1[0][:, far] - r2[0][:, far]).abs().mean()) < .004 and float((r1[3][:, far] - r2[3][:, far]).abs().mean()) < .004, f"{float((r1[3][:, far] - r2[3][:, far]).abs().mean()):.4f}")
xs = [float(np.median(np.where((im[0].numpy() * [1, 1, 1] @ np.array([1., 1, 1]) > 0) & (m[0].numpy() > .9) & (np.abs(im[0].numpy() / np.linalg.norm(im[0].numpy(), axis=-1, keepdims=True) @ (np.array(COLORS[c]) / np.linalg.norm(COLORS[c]))) > .985))[1])) for c in ("pink", "blue", "purple")]
ok("numbered left to right", xs[0] < xs[1] < xs[2], str([round(x) for x in xs]))
rev = {**P5, "frames": [f[::-1] for f in P5["frames"]]}
im3, _ = run({**rev, "frames": rev["frames"][:1]}, None, looks)
im4, _ = run({**P5, "frames": P5["frames"][:1]}, None, looks)
ok("numbering does not depend on tracker order", float((im3 - im4).abs().max()) < .02)

# 5 presence: losses, scraps, numbering (same faults as in the real five-person clip)
from doll import presence
def cast(area, small=None, F=30):
    """Three people side by side for F frames with a given (F,3) mask area; returns the settled Person list."""
    Q = make(range(F), 3, (540, 1920))
    ppl, size = read_people(Q)
    for k, p in enumerate(ppl):
        p.area = np.asarray(area, float)[:, k]
        p.seen = p.area > 0
        p.tag = k
        if small is not None and k == 0:
            p.cam[small, 2] *= 2.0                              # the pose step sees a tiny far-away person in a sliver
    return presence.number(presence.mend(presence.settle(ppl, size)), size)


full = np.full((30, 3), .03)
A = full.copy(); A[10:15, 1:] = 0
r = cast(A)
ok("people lost for 5 frames are filled in", [p.tag for p in r] == [0, 1, 2] and all(p.seen.all() for p in r))
j = r[1].joints + r[1].cam[:, None]
ok("filled frames move smoothly", np.abs(np.diff(j[9:16], axis=0)).max() < .25, f"{np.abs(np.diff(j[9:16], axis=0)).max()*100:.0f} cm")
A = full.copy(); A[8:22, 1] = 0
ok("somebody away for longer is not filled in", int(cast(A)[1].seen.sum()) == 16)
A = full.copy(); A[:, 1] = 0; A[2:6, 1] = .0006; A[11, 1] = .0001
ok("scrap of a mask: no doll, no number", [p.tag for p in cast(A)] == [0, 2])
A = full.copy(); A[10:, 2] = 0; A[24, 2] = .002
r = cast(A)
ok("one-frame flash at the edge is not drawn", int(r[2].seen.sum()) == 10 and not r[2].seen[24])
A = full.copy(); A[12:, 0] = .0015
r = cast(A, small=slice(12, 30))
ok("body that suddenly shrinks at the edge is not drawn", int(r[0].seen.sum()) == 12, str(int(r[0].seen.sum())))
A = full.copy(); A[:14, 0] = 0
ok("late arrival is numbered after the others", [p.tag for p in cast(A)] == [1, 2, 0])

def one_person(F=60):
    q = read_people(make(range(1), 1, (540, 1920)))[0][0]
    return type(q)(np.ones(F, bool), *(np.repeat(getattr(q, n), F, 0) for n in ("joints", "rots", "cam", "focal")), np.full(F, .05))
SIZE = (1920, 540)
q = one_person()
base_n = int(presence.settle([q], SIZE)[0].seen.sum())
def over(q, a, b):
    q.joints[a:b, :, 1:] *= -1                                   # upside down
    return q
def up_side(q):
    return (q.joints[:, 37, 1] < q.joints[:, 1, 1])[q.seen]
right = up_side(one_person()).all()
for a, b in ((30, 33), (57, 60), (0, 4)):
    r = presence.mend(presence.settle([over(one_person(), a, b)], SIZE))[0]
    ok(f"nobody stands on her head for a moment: frames {a}-{b}", base_n == 60 and right and up_side(r).all() and r.seen.sum() == (60 if a == 30 else 60 - (b - a)), str(int(r.seen.sum())))
r = presence.mend(presence.settle([over(one_person(), 20, 40)], SIZE))[0]
ok("a handstand is left alone", r.seen.all() and (~up_side(r)).sum() == 20)
q = one_person(); q.cam[40:, 0] = q.cam[40, 2] * .62 * 540 / q.focal[40]; q.area[40:] = .011
r = presence.settle([q], SIZE)[0]
ok("a paw left at the edge does not become a person", r.seen[:40].all() and not r.seen[40:].any(), str(int(r.seen.sum())))
q = one_person(); q.cam[40:50, 0] = q.cam[40, 2] * .62 * 540 / q.focal[40]; q.area[40:50] = .011
ok("somebody who has left is not drawn until she is back", presence.mend(presence.settle([q], SIZE))[0].seen.tolist() == [f < 40 or f >= 50 for f in range(60)])
q = one_person(); q.cam[40:, 0] = q.cam[40, 2] * .62 * 540 / q.focal[40]; q.area[40:] = .025
ok("half a person at the edge stays", presence.settle([q], SIZE)[0].seen.all())

# 5b identity: who comes back is recognised, by looks, not by the number the follower gave
from doll import identity
rng = np.random.default_rng(3)
def hist(x):
    x = np.abs(x)
    return np.sqrt(x / x.sum(-1, keepdims=True))
PAL = rng.gamma(.15, size=(6, 5, 150)) + 1e-4                    # everybody's own colours, by part of the body
FACE = rng.normal(size=(6, 512))
def visits(plan, F=200, alike=0., faces=False, noise=1.):
    """plan: (follower's number, who it really is, first frame, last frame + 1). alike: 1 = everybody in the same clothes."""
    base, _ = read_people(make(range(1), 1, (540, 1920)))
    pal = (1 - alike) * PAL + alike * PAL[:1]
    out = {}
    for k, who, a, b in plan:
        if k not in out:
            q = base[0]
            out[k] = type(q)(np.zeros(F, bool), *(np.repeat(getattr(q, n), F, 0) for n in ("joints", "rots", "cam", "focal")), np.zeros(F),
                             (np.zeros(0, int), np.zeros((0, 5, 150)), np.zeros((0, 512))), np.zeros(F))
        f = np.arange(a, b, 4)
        colour = hist(pal[who] * rng.gamma(4, .25, size=(len(f), 5, 150)))
        colour[rng.random((len(f), 5)) < .3] = 0                 # parts are hidden now and then
        face = FACE[who] + rng.normal(size=(len(f), 512)) * noise
        face[(np.arange(len(f)) % 2 == 1) | (rng.random(len(f)) < .3) | (not faces)] = 0
        old = out[k].look
        out[k].look = tuple(np.concatenate(x) for x in zip(old, (f, colour, face / np.maximum(np.linalg.norm(face, axis=-1, keepdims=True), 1e-9))))
        out[k].seen[a:b], out[k].area[a:b] = True, .03
        out[k].cam[a:b, 0] = who
    return [out[k] for k in out]


def mixed(people):
    return any(len(set(p.cam[p.seen, 0].astype(int))) > 1 for p in people)


def same_people(plan, **how):
    """Every returned Person must hold exactly one real person, and every real person must be in one Person."""
    r = identity.recognise(visits(plan, **how))
    names = [set(p.cam[p.seen, 0].astype(int)) for p in r]
    return len(r) == len({w for _, w, _, _ in plan}) and all(len(n) == 1 for n in names) and sum(int(p.seen.sum()) for p in r) == sum(b - a for _, _, a, b in plan)


ok("who comes back with a new number is recognised", same_people([(0, 0, 0, 60), (1, 1, 0, 200), (2, 0, 90, 150), (3, 2, 100, 200), (4, 0, 170, 200)]))
ok("an old number given to somebody else is noticed", same_people([(0, 0, 0, 50), (1, 1, 0, 60), (0, 2, 80, 140), (2, 0, 90, 200), (1, 1, 100, 200)]))
ok("two at the same time are never one person", len(identity.recognise(visits([(0, 3, 0, 200), (1, 3, 0, 200)]))) == 2)
SAME = [(0, 0, 0, 50), (1, 1, 0, 60), (2, 2, 0, 90), (3, 0, 100, 200), (4, 1, 110, 200), (5, 2, 120, 200)]
ok("everybody in the same clothes: told apart by their faces", same_people(SAME, alike=1., faces=True))
ok("everybody in the same clothes, no faces: nobody gets somebody else's number", not mixed(identity.recognise(visits(SAME, alike=1.))), f"{len(identity.recognise(visits(SAME, alike=1.)))} numbers for 3 people")
ok("a number that changes hands without a gap is noticed", same_people([(0, 0, 0, 100), (1, 1, 0, 100), (0, 1, 100, 200), (1, 0, 100, 200)]))
def swapped(a, b, zoom=0.):
    """Two women with their own numbers; from frame a to b the follower gives each of them the other's number."""
    q = visits([(0, 0, 0, 200), (1, 1, 0, 200), (2, 2, 0, 200)])
    for n in ("joints", "rots", "cam", "focal", "area", "hidden"):
        x, y = getattr(q[0], n), getattr(q[1], n)
        x[a:b], y[a:b] = y[a:b].copy(), x[a:b].copy()
    for x, y in zip(q[0].look[1:], q[1].look[1:]):
        i, j = ((q[k].look[0] >= a) & (q[k].look[0] < b) for k in (0, 1))
        x[i], y[j] = y[j].copy(), x[i].copy()
    for p in q:
        p.cam[100:] += np.array([zoom, 0, 2 * zoom])             # the camera jumps back and to the side
    return q
r = identity.recognise(swapped(60, 63))
ok("numbers that change places for three frames are put right", len(r) == 3 and not mixed(r), str([sorted(set(p.cam[p.seen, 0].astype(int))) for p in r]))
r = identity.recognise(swapped(60, 60, .9))
ok("a camera that jumps does not make new people", len(r) == 3 and all(p.seen.sum() == 200 for p in r), str(len(r)))
q = visits([(0, 0, 0, 100), (1, 0, 94, 200), (2, 1, 0, 200)]); q[1].seen[96:98] = False; q[0].cam[90:, 2] += 1.5
r = presence.mend(identity.recognise(q))
z = r[0].cam[90:110, 2]
ok("a body somewhere else does not fill a hole", len(r) == 2 and np.abs(np.diff(z)).max() < 1.6 and (np.abs(np.diff(z)) > .5).sum() <= 2, str(np.round(z, 1).tolist()))
q = visits([(0, 0, 0, 80), (0, 0, 80, 92), (0, 0, 92, 200), (1, 1, 0, 200)]); i = (q[0].look[0] >= 80) & (q[0].look[0] < 92)
q[0].look[1][i] = hist(rng.gamma(.15, size=(int(i.sum()), 5, 150)) + 1e-4)
ok("a short flash of light does not make a new person", len(identity.recognise(q)) == 2)
q = visits([(0, 0, 0, 100), (1, 1, 0, 200), (2, 0, 90, 200)])
ok("somebody followed twice for a moment is one person", len(identity.recognise(q)) == 2)
q = visits([(0, 0, 0, 50), (1, 0, 50, 56), (2, 0, 56, 120), (3, 1, 0, 120), (0, 0, 60, 60)])
q[1].look = tuple(x[:0] for x in q[1].look)
ok("a new number in the same place without a look is the same person", len(identity.recognise(q)) == 2)
r = presence.mend(identity.recognise(visits([(0, 0, 0, 60), (1, 0, 68, 120), (2, 1, 0, 200)])))
ok("a short loss between two numbers is filled", sorted(int(p.seen.sum()) for p in r) == [120, 200], str([int(p.seen.sum()) for p in r]))
r = presence.mend(visits([(0, 0, 0, 60), (0, 0, 68, 120)]), [64])
ok("but not across a cut", int(r[0].seen.sum()) == 112)
def crossing(back=2, plan=((0, 0, 0, 200), (1, 1, 0, 90), (2, 1, 120, 200)), front=0, **how):
    """0 stands in front, 1 walks past behind her: out of sight from 90 to 120, then found again under another number."""
    q = visits(list(plan), **how)
    t = np.linspace(-1, 1, 200)
    for k, p in enumerate(q):
        p.behind = np.zeros(200, bool); p.gone = np.zeros(200, bool)
        if k == 0:
            p.cam[:, 0] = 0
        else:
            p.cam[:, 2] += back
            p.cam[:, 0] = 1.2 * t if k < 3 else p.cam[:, 0]
    q[0].cam[:, 0] += front
    for p, f in ((q[1], slice(84, 90)), (q[2], slice(120, 126))):
        p.hidden[f] = .8
    return q
r = presence.mend(identity.recognise(crossing(alike=1.)), size=SIZE)
ok("who walks behind somebody and comes out is the same, although her looks say nothing", len(r) == 2, str(len(r)))
ok("and is there all the time in between, behind", all(p.seen.all() for p in r) and (r[1].cam[90:120, 2] > r[0].cam[90:120, 2] + 1).all() and (r[1].hidden[90:120] >= .5).all(),
   str([int(p.seen.sum()) for p in r]))
one = [(0, 0, 0, 200), (1, 1, 0, 90), (1, 1, 120, 200), (2, 2, 0, 200)]
q = crossing(plan=one); q[1].hidden[:] = 0; q[2].cam[:, 0] = 9; q[2].hidden[:] = 0
ok("nobody seen, but somebody stood in front all the way: filled", presence.mend(q, size=SIZE)[1].seen.all())
q = crossing(plan=one, front=5); q[1].hidden[:] = 0; q[2].cam[:, 0] = 9; q[2].hidden[:] = 0
ok("nobody in front: she was away, nothing is filled", int(presence.mend(q, size=SIZE)[1].seen.sum()) == 170)
q = crossing(plan=[(0, 0, 0, 200), (1, 1, 0, 90), (1, 1, 110, 200), (2, 2, 0, 200)], front=5); q[1].behind[90:93] = True; q[2].cam[:, 0] = 9; q[2].hidden[:] = 0
ok("a glimpse of her is not enough if nobody stands in front afterwards", int(presence.mend(q, size=SIZE)[1].seen.sum()) == 180)
q = crossing(plan=[(0, 0, 0, 200), (1, 1, 0, 50), (1, 1, 120, 200), (2, 2, 0, 200)]); q[2].cam[:, 0] = 9; q[2].hidden[:] = 0
ok("away for more than two and a half seconds: nothing is filled", int(presence.mend(q, size=SIZE)[1].seen.sum()) == 130)
r = presence.number(visits([(0, 0, 100, 110), (1, 1, 120, 200), (2, 2, 0, 200)]), SIZE)
ok("short visits are numbered last", [int(p.cam[p.seen, 0][0]) for p in r] == [2, 1, 0])
L = np.array([[0, -.5, .5, .1], [-.5, 0, 0, .4], [.5, 0, 0, 1.2], [.1, .4, 1.2, 0]])      # two long pieces, two short ones that look like each other
class Fixed:
    def __init__(self, i): self.i, self.n = i, 8
got = identity.group([(0, 0, 100), (1, 0, 100), (2, 110, 125), (3, 150, 165)], [Fixed(i) for i in range(4)],
                     np.array([[0, 100, 0, 0], [100, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]), np.zeros((4, 4), int), lambda a, b: L[a.i, b.i], 2)
ok("two short visits that look alike are compared with the people first", [2, 3] not in [sorted(g)[-2:] for g in got], str(got))
ok("strangers stay strangers", same_people([(0, 0, 0, 40), (1, 1, 50, 90), (2, 2, 100, 140), (3, 3, 150, 200), (4, 4, 0, 200)]))
q = visits([(0, 0, 0, 60), (1, 1, 90, 150)])
q[0].look = None
ok("a dancer alone who comes back is the same dancer", same_people([(0, 0, 0, 60), (1, 0, 90, 150), (2, 0, 170, 200)]))
ok("without looks nothing changes", [id(p) for p in identity.recognise(q)] == [id(p) for p in q])
r = visits([(0, 0, 0, 60), (1, 1, 0, 200), (2, 0, 90, 150)]); r[2].look = tuple(x * np.nan if i else x for i, x in enumerate(r[2].look))
ok("somebody whose looks are unknown keeps her own number", len(identity.recognise(r)) == 3)

# 5c apart: nobody stands inside somebody else
from doll import apart
def pair(dz, hidden=(0, .6)):
    p = visits([(0, 0, 0, 60), (1, 1, 0, 60)], 60)
    for k, x in enumerate(p):
        x.cam[:, 0] = .05 * k
        x.cam[:, 2] += dz * k
        x.hidden[:] = hidden[k]
    before = [(x.cam + x.joints[:, 37]).copy() for x in p]
    return before, [x.cam + x.joints[:, 37] for x in apart.keep_apart(p)]
b, a = pair(.02)
ok("doubled bodies are pulled apart, the hidden one goes back", np.linalg.norm(a[0] - a[1], axis=1).min() > .25 and np.allclose(a[0], b[0]) and (a[1][:, 2] > b[1][:, 2] + .15).all(), f"{np.linalg.norm(a[0] - a[1], axis=1).min():.2f} m")
u = lambda v: v[:, :2] / v[:, 2:]
ok("and stays where she is on the picture", np.abs(u(a[1]) - u(b[1])).max() < .02, f"{np.abs(u(a[1]) - u(b[1])).max():.3f}")
b, a = pair(.8)
ok("people with room between them are not touched", np.allclose(a[0], b[0]) and np.allclose(a[1], b[1]))

# 6 backgrounds, mask, empty frames, wrong track
for bg in ("green", "blue", "black", "white", "gray", "studio"):
    im, m = run(make([20], size=(480, 270)), bg=bg)
    corner = im[0, 5, 5]
    ok(f"background {bg}", float(m[0, 5, 5]) == 0 and float(m.max()) > .99, str([round(float(x), 2) for x in corner]))
im, m = run({**P, "frames": [[], P["frames"][3], []], "image_size": (480, 270)})
ok("frame without anyone = plain background", float(m[0].max()) == 0 and float(m[1].max()) > .9)
im, m = run({**P, "frames": [[], []]})
ok("clip without anyone does not crash", im.shape[0] == 2 and float(m.max()) == 0)
im, m = run(P5, {"packed_masks": None})
ok("tracker found nobody = plain background", float(m.max()) == 0)
try:
    run(P5, {"packed_masks": pack(mask[:3])})
    ok("wrong track_data is refused", False)
except ValueError:
    ok("wrong track_data is refused", True)
A, _ = run(make([3, 4, 5], size=(480, 270))); B, _ = run(make([3, 4, 5], size=(480, 270)))
ok("same input, same picture", torch.equal(A, B))

# 12 one person only: the lead by herself, or whoever is marked with the colour
from doll import lead
from doll.color import MARKS, SHOW, SKINS, check
from doll.people import Person


def troupe(xs, zs, F=240, W=1000, H=1000, hidden=None):
    """xs, zs: per person a number or F numbers: place from left (-) to right (+) and distance, in metres."""
    out = []
    for k, (x, z) in enumerate(zip(xs, zs)):
        cam = np.zeros((F, 3)); cam[:, 0], cam[:, 2] = x, z
        out.append(Person(np.ones(F, bool), np.zeros((F, 127, 3)), np.tile(np.eye(3), (F, 127, 1, 1)), cam, np.full(F, 1000.), None, None, None if hidden is None else hidden[k]))
    return out


t = np.linspace(0, 1, 240)
S = (1000, 1000)
ok("lead: five in a row, the one in the middle", lead.find(troupe([-2, -1, 0, 1, 2], [6] * 5), S) == 2)
ok("lead: the biggest, although a little to the side", lead.find(troupe([-1.6, -.5, 1.2, 1.8], [7, 3.5, 7, 7]), S) == 1)
walk = 1.6 * np.sin(t * 12)
ok("lead: she walks, turns and changes places, still her", lead.find(troupe([-1.5, walk, 1.5, 0], [6, 4, 6, 7.5]), S) == 1)
ok("lead: she dances all over the stage, the chorus stands behind her", lead.find(troupe([-2, -1, 1.9 * np.sin(t * 9), 1, 2], [7, 7, 5, 7, 7]), S) == 2)
ok("lead: all of one size, she comes back to the middle most often", lead.find(troupe([1.5 * np.sin(t * 9 + 1.5), 1.5 * np.sin(t * 9) * (t > .7), 1.5 * np.sin(t * 9 + 3)], [5] * 3), S) == 1)
late = troupe([0, -1.2], [5, 6]); late[0].seen[:200] = False
ok("lead: a late guest in the middle is not the lead", lead.find(late, S) == 1)
first = troupe([np.where(t < .1, 0, 1.8), np.where(t < .1, -1.8, 0)], [5, 5])
ok("lead: the first moment alone decides nothing", lead.find(first, S) == 1)
ok("lead: nobody there", lead.find([], S) is None)
ok("one table: the same number is the same colour as skin, mark and choice", all(SKINS[i] == SHOW[i] == c for i, c in enumerate(MARKS, 1)) and SHOW[0] == "everybody" and SHOW[7] == "lead" and SKINS[0] == "white" and "black" not in COLORS and set(SKINS) == set(COLORS))


def refused(skin, marks, show):
    try:
        check(skin, marks, show)
    except ValueError as e:
        return str(e)


no = [None] * 4
ok("rule: a person cannot have the skin colour", "person 2" in (refused("pink", [None, "pink"], "everybody") or ""))
ok("rule: the skin colour names nobody", "skin color" in (refused("pink", ["blue"], "pink") or ""))
ok("rule: a colour nobody is marked with names nobody", "person 1 blue" in (refused("white", ["blue", None], "yellow") or "") and "nobody" in (refused("white", no, "pink") or ""))
ok("rule: everything else is allowed", not any(refused(*x) for x in (("pink", ["blue"], "blue"), ("white", no, "everybody"), ("white", no, "lead"), ("blue", no, "everybody"), ("silver", ["pink", "pink"], "pink"))))
P3 = make([5, 6, 7], 3, (540, 1920))
three = [("male", c) for c in ("pink", "blue", "yellow")]
A, ma = run(P3, looks=three)
hue = {"blue": lambda x: x[..., 2] > 1.6 * x[..., 0], "yellow": lambda x: (x[..., 0] > 3 * x[..., 2]) & (x[..., 1] > 2 * x[..., 2])}
for c in ("blue", "yellow"):
    B, mb = run(P3, looks=three, show=c)
    on = mb[0] > .99
    ok(f"show {c}: only she is drawn, in her own colour and place", 500 < int(on.sum()) < int((ma[0] > .99).sum()) * .6 and float(hue[c](B[0])[on].float().mean()) > .7 and float((on & (ma[0] > .5)).sum() / on.sum()) > .97)
B, mb = run(P3, looks=three, show="lead")
ok("show lead: one person", .15 < float(mb[0].sum() / ma[0].sum()) < .6, f"{float(mb[0].sum() / ma[0].sum()):.2f}")
pair = [("male", "pink"), ("male", "white"), ("male", "pink")]
B, mb = run(P3, looks=pair, show="pink")
ok("two with the same mark: both stay", .4 < float(mb[0].sum() / ma[0].sum()) < .9, f"{float(mb[0].sum() / ma[0].sum()):.2f}")
try:
    run(P3, looks=three + [("male", "purple")], show="purple"); ok("show: a marked person who is not in the film", False)
except ValueError as e:
    ok("show: a marked person who is not in the film is said to be missing", "only 3 people" in str(e))

# 12b every colour in every look: told apart from all others, joints and seams visible, silver shines
tiles, mean = [], {}
for style in STYLES:
    row = []
    for c in SKINS:
        im, m = run(make([14], size=(480, 270)), default=("male", c), style=style, bg="studio")
        x = im[0][m[0] > .99]
        mean[style, c] = x.mean(0).numpy()
        ok(f"{style} {c}: light and dark parts", float(x.amax(1).quantile(.95) - x.amax(1).quantile(.03)) > .22, f"{float(x.amax(1).quantile(.95) - x.amax(1).quantile(.03)):.2f}")
        row.append(im[0, 70:455])
    tiles.append(np.concatenate(row, 1))
    d = min((float(np.linalg.norm(mean[style, a] - mean[style, b])), a, b) for i, a in enumerate(SKINS) for b in SKINS[:i])
    ok(f"{style}: no two colours look alike", d[0] > .07, str(d))
if out:
    from PIL import Image
    Image.fromarray((np.concatenate(tiles, 0) * 255).astype("u1")).save(f"{out}/colors.png")


# 12c counting: the way the user counts on the first picture
def standing(xs, firsts, pan=0., F=100):
    """People in a row at the places xs (metres, left to right), first seen in frame `firsts`, camera moving to the right by `pan` metres a frame."""
    out = troupe([x - pan * np.arange(F) for x in xs], [6.] * len(xs), F=F)
    for k, (p, a) in enumerate(zip(out, firsts)):
        p.joints[:, :, 0] = np.linspace(-.25, .25, 127)          # half a metre wide
        p.seen[:a] = False
        p.tag = k
    return out


count = lambda *a, **k: [p.tag for p in presence.number(standing(*a, **k)[::-1], S)]
ok("numbers: from left to right", count([-2, -1, 0, 1, 2], [0] * 5) == [0, 1, 2, 3, 4])
ok("numbers: moving camera, the last one walks in at the edge a moment later", count([0, 1, 2, 2.9, 3.3], [0, 0, 0, 0, 8], pan=.08) == [0, 1, 2, 3, 4])
ok("numbers: somebody in the middle found a moment late still counts in the row", count([-2, -1, 0, 1], [0, 0, 7, 0]) == [0, 1, 2, 3])
ok("numbers: whoever walks in from the left later comes last", count([-2.9, -1, 0, 1], [8, 0, 0, 0]) == [1, 2, 3, 0] and count([-2, -1, 0, 1], [30, 0, 0, 0]) == [1, 2, 3, 0])


# 13 the workflows that come with the pack: complete, only standard nodes, the user's choices in one column under the trim window
import json
for name in ("video", "image", "video-RH", "image-RH"):
    g = json.load(open(f"{ROOT}/example_workflows/JointedDoll_{name}.json", encoding="utf8"))
    N = {n["id"]: n for n in g["nodes"]}
    good = all(b in N and a in N and i < len(N[a]["outputs"]) and N[b]["inputs"][j]["link"] == l and l in N[a]["outputs"][i]["links"] for l, a, i, b, j, _ in g["links"])
    own_nodes = [n["type"] for n in g["nodes"] if n["properties"].get("cnr_id") != "comfy-core" and n["type"] != "MarkdownNote"]
    ok(f"workflow {name}: every wire has two ends, no foreign nodes", good and all(t.startswith("JointedDoll") for t in own_nodes) and any(n["type"] in ("SaveVideo", "SaveImage") for n in g["nodes"]))
    if name == "video":
        ok("workflow video: for one's own machine, the settings are on the node, whole video", not [n for n in g["nodes"] if n["type"].startswith("Primitive")] and next(n for n in g["nodes"] if n["id"] == 2)["widgets_values"][1] == 0)
    if name.endswith("-RH"):
        trim = next(n for n in g["nodes"] if n["type"] == ("Video Slice" if name == "video-RH" else "LoadImage") and n["pos"][0] == 0)
        below = sorted((n for n in g["nodes"] if n["pos"][0] == 0 and n["pos"][1] > trim["pos"][1]), key=lambda n: n["pos"][1])
        to = [N[b]["inputs"][j]["name"] for n in below for l, a, i, b, j, _ in g["links"] if a == n["id"]]
        ok(f"workflow {name}: all choices in one column", to == ["megapixels", "style", "body", "clothes", "skin_color", "people", "show", "background", "text"], str(to))
        others = [n for n in g["nodes"] if n["pos"][0] > 0]
        ok(f"workflow {name}: nothing overlaps", not [1 for i, a in enumerate(others) for b in others[:i] if a["pos"][0] < b["pos"][0] + b["size"][0] and b["pos"][0] < a["pos"][0] + a["size"][0] and a["pos"][1] - 30 < b["pos"][1] + b["size"][1] and b["pos"][1] - 30 < a["pos"][1] + a["size"][1]])
        if name == "video-RH":
            ok("workflow video-RH: whole video by default, no limit", trim["widgets_values"][1] == 0 and "cut it into" in json.dumps(g))
        ok(f"workflow {name}: windows do not overlap", all(a["pos"][1] + a["size"][1] + 30 <= b["pos"][1] for a, b in zip([trim, *below], below)))


# 14 ready to be published: the same version everywhere, licences and credits there, nothing private inside
import re
rd = lambda f: open(f"{ROOT}/{f}", encoding="utf8").read()
v = re.search(r'VERSION = "([\d.]+)"', rd("nodes.py")).group(1)
ok("the same version in node, project file, readmes and changelog", f'version = "{v}"' in rd("pyproject.toml") and all(f"v{v}" in rd(f).splitlines()[0] for f in ("README.md", "README.zh-CN.md")) and f"## {v} " in rd("CHANGELOG.md"), v)
ok("licence and notices", "GNU AFFERO GENERAL PUBLIC LICENSE" in rd("LICENSE") and "Attribution 4.0" in rd("LICENSES/CC-BY-4.0.txt") and "Apache License" in rd("LICENSES/Apache-2.0_MHR.txt") and all(a in rd(f) for a in ("MotionStreamStudios", "ChamberSu", "MHR") for f in ("NOTICE.md", "README.md", "README.zh-CN.md")))
have = {f for f in os.listdir(f"{ROOT}/assets")}
ok("every doll file is there and has an owner", have == {f"{s}_{b}{c}.npz" for s in ("athletic", "doll") for b in ("female", "male", "neutral") for c in ("", "_clothed")}, str(len(have)))
texts = [os.path.join(r, f) for r, _, fs in os.walk(ROOT) for f in fs if f.endswith((".py", ".js", ".md", ".json", ".toml", ".yml", ".txt")) and "__pycache__" not in r and "tests" not in r]
ok("nothing private: no user names, no local folders", not [t for t in texts if re.search(r"glynd|D:\\|E:\\|/tmp/|Backstreet", open(t, encoding="utf8").read())])

print("RESULT:", "ALL PASS" if not bad else f"{bad} FAILED")
sys.exit(bool(bad))
