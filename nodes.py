"""NODES: the ComfyUI face of the package. Only widgets and wiring live here.
Jointed Doll Render: poses in, pictures out (doll/pipeline.py). Fits behind any SAM 3D Body workflow.
Jointed Doll Motion + Jointed Doll Video: whole videos, part by part (film/make.py)."""
import hashlib
import os
import re
import uuid

import comfy.model_management
import comfy.utils
import folder_paths
from comfy_api.latest import ComfyExtension, InputImpl, io

from .doll.backdrop import BACKDROPS
from .doll.color import MARKS, SHOW, SKINS, check
from .doll.people import join_people
from .doll.pipeline import STYLES, render_clip, render_frames

VERSION = "0.3.4"
BODIES = ["female", "male", "neutral"]
SLOTS = 6
PoseData = io.Custom("MHR_POSE_DATA")
TrackData = io.Custom("SAM3_TRACK_DATA")
BodyModel = io.Custom("SAM3D_BODY_MODEL")
Motion = io.Custom("JOINTED_DOLL_MOTION")
CREDIT = "Doll models: 'Rigged Characters' by MotionStreamStudios and 'Ball Joint Doll Basemesh' by ChamberSu (both CC BY 4.0)."


def choice(id, options, default, **more):
    """A drop-down that also takes a name or a number from another node, so a workflow can put it wherever its users look for it."""
    return io.MultiType.Input(io.Combo.Input(id, options=list(options), default=default, **more), types=[io.String, io.Int])


def chosen(name, value, options, first=1):
    """The option itself, or its number; `first` = number of the first one."""
    v = str(value).strip().lower()
    if v.isdigit() and 0 <= int(v) - first < len(options):
        return options[int(v) - first]
    if v not in options:
        raise ValueError(f"{name}: '{value}' is not one of these: " + ", ".join(f"{i} {o}" for i, o in enumerate(options, first)))
    return v


def look_inputs():
    """Everything about the look; the same for both render nodes."""
    people = []
    for i in range(1, SLOTS + 1):
        who = f"person {i}, counted from left to right at the start; people who come in later follow. 'same' = like everybody."
        people += [
            io.Combo.Input(f"person_{i}_body", options=["same"] + BODIES, default="same", tooltip="Body of " + who),
            io.Combo.Input(f"person_{i}_color", options=["same", *MARKS], default="same",
                           tooltip=f"Marks {who} To keep only this person, choose the same color in 'show'. The skin color cannot be used here."),
        ]
    return [
        choice("body", BODIES, "female", tooltip="Doll body for everyone."),
        io.Boolean.Input("clothes", default=True, label_on="clothed", label_off="unclothed",
                         tooltip="Clothed: moulded top and shorts. Unclothed: all joints visible."),
        choice("skin_color", SKINS, "white", display_name="skin color",
               tooltip="Color of everybody who is not marked with an own color below. Do not take green on a green background or blue on a blue one if you want to key the film."),
        choice("background", BACKDROPS, "studio",
               tooltip="'studio' is a finished grey photo studio with floor shadows. Green or blue = material for keying."),
        io.Boolean.Input("steady_motion", default=True,
                         tooltip="Removes jitter and repairs limbs that jump for a few frames while hidden."),
        *people,
        choice("style", STYLES, "athletic", optional=True,
               tooltip="athletic: lifelike body, matte, with or without clothes. shell: the same body in glossy plates with silver rims "
                       "and metal joints ('clothes' has no effect). classic: the plain doll of the first versions."),
        choice("show", SHOW, "everybody", optional=True,
               tooltip="everybody. A color: only the person marked with it above. lead: only the lead, found automatically: whoever is biggest, most central "
                       "and longest in view over the whole clip."),
        io.String.Input("people", default="", optional=True, force_input=True,
                        tooltip="Only for a text window of your own, instead of the person_1 ... settings: from left to right, separated by commas, a color as name or number, "
                                "a body, or both: '1, 2, 3' or 'male blue, female pink, same'."),
    ]


def look_of(body, skin_color, style, show, background):
    return chosen("body", body, BODIES), chosen("skin color", skin_color, SKINS, 0), chosen("style", style, list(STYLES)), chosen("show", show, SHOW, 0), chosen("background", background, list(BACKDROPS))


def marks_of(slots, people=""):
    """(body or None, colour or None) for as many people as there can be."""
    said = [x.lower().split() for x in re.sub(r"[\n，、；;]", ",", people or "").rstrip(", ").split(",")]
    marks = []
    for i in range(64):
        b, c = (None if x == "same" else x for x in (slots.get(f"person_{i + 1}_body", "same"), slots.get(f"person_{i + 1}_color", "same")))
        words = said[i] if i < len(said) else []
        for word in words:
            if word in BODIES:
                b = word
            elif word in MARKS:
                c = word
            elif word.isdigit() and 0 < int(word) <= len(MARKS):
                c = MARKS[int(word) - 1]
            elif word not in ("same", "0"):
                raise ValueError(f"people: '{word}' (person {i + 1}) is neither a body ({', '.join(BODIES)}) nor a color ({', '.join(f'{k} {m}' for k, m in enumerate(MARKS, 1))}).")
        if len(words) > 2 or sum(w not in BODIES for w in words) > 1:
            raise ValueError(f"people: '{' '.join(words)}' is too much for one person. Put a comma between two people.")
        marks.append((b, c))
    return marks


def settle_look(body, skin_color, style, show, background, slots, people):
    """The settings as names, and (body, colour) for each person. Refuses what cannot work."""
    body, skin, style, show, background = look_of(body, skin_color, style, show, background)
    marks = marks_of(slots, people)
    check(skin, [c for _, c in marks], show)
    return [(b or body, c or skin) for b, c in marks], (body, skin), style, show, background


def ticker(steps):
    bar = comfy.utils.ProgressBar(max(1, steps))

    def tick():
        comfy.model_management.throw_exception_if_processing_interrupted()
        bar.update(1)
    return tick


class JointedDollRender(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="JointedDollRender",
            display_name=f"Jointed Doll Render v{VERSION}",
            category="image/animation",
            description="Turns SAM 3D Body poses into ball-jointed dolls. Replaces the white-model render step. " + CREDIT,
            search_aliases=["mannequin", "doll", "white model", "sam3d body render", "ball joint"],
            inputs=[
                PoseData.Input("pose_data", lazy=True, tooltip="From 'Run SAM3D Body Prediction'."),
                TrackData.Input("track_data", optional=True, lazy=True,
                                tooltip="From 'Run SAM3 Video Track'. Connect it for several people: scraps the "
                                        "tracker picks up are left out (no ghost figures) and short losses are filled in."),
                *look_inputs(),
            ],
            outputs=[io.Image.Output(display_name="images"), io.Mask.Output(display_name="mask")],
        )

    @classmethod
    def check_lazy_status(cls, body, skin_color, background, style="athletic", show="everybody", people="", **rest):
        settle_look(body, skin_color, style, show, background, rest, people)          # a wrong setting stops here, before any pose is computed
        return [k for k in ("pose_data", "track_data") if k in rest and rest[k] is None]

    @classmethod
    def execute(cls, pose_data, body, clothes, skin_color, background, steady_motion, track_data=None, style="athletic", show="everybody", people="", **slots) -> io.NodeOutput:
        looks, default, style, show, background = settle_look(body, skin_color, style, show, background, slots, people)
        images, mask = render_clip(pose_data, track_data, looks, default, clothes, background, steady_motion,
                                   comfy.model_management.get_torch_device(), ticker(len(pose_data["frames"])), style, show)
        return io.NodeOutput(images, mask)


class JointedDollMotion(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="JointedDollMotion",
            display_name=f"Jointed Doll Motion v{VERSION}",
            category="image/animation",
            description="Finds, follows and poses everybody in a whole video, part by part. Computes only people who are "
                        "really in the picture, keeps finished parts on disk and never computes them again.",
            search_aliases=["mannequin", "doll", "long video", "sam3d body video"],
            inputs=[
                io.Video.Input("video"),
                io.Model.Input("sam3_model", tooltip="SAM 3.1, from Load Checkpoint."),
                io.Conditioning.Input("conditioning", tooltip="What to look for, usually 'person'."),
                BodyModel.Input("sam3d_body_model", tooltip="From 'Load SAM3D Body'."),
                io.Float.Input("fov", default=0.0, min=0.0, max=170.0, step=0.01,
                               tooltip="Vertical camera angle in degrees, best from MoGe. 0 = a normal lens."),
                io.Float.Input("megapixels", default=1.0, min=0.25, max=4.0, step=0.05,
                               tooltip="Working size and size of the finished film. 1.0 is about 768 x 1368, 2.0 is 1080p."),
                io.Float.Input("max_seconds", default=0.0, min=0.0, max=3600.0, step=1.0,
                               tooltip="Longest stretch to work on; the rest of the video is left out. 0 = no limit."),
                io.Float.Input("detection_threshold", default=0.7, min=0.0, max=1.0, step=0.01, advanced=True,
                               tooltip="How sure the detector must be before somebody new is followed."),
                io.Int.Input("max_objects", default=32, min=1, max=64, advanced=True,
                             tooltip="Places for people. Keep it well above the number of people at one time: everybody who comes back in may take a new one."),
                io.Boolean.Input("hand_refinement", default=True, advanced=True, tooltip="Better fingers, about twice the time."),
            ],
            outputs=[Motion.Output(display_name="motion")],
        )

    @classmethod
    def execute(cls, video, sam3_model, conditioning, sam3d_body_model, fov, megapixels, max_seconds, detection_threshold, max_objects,
                hand_refinement) -> io.NodeOutput:
        from .film import make, store
        bar = comfy.utils.ProgressBar(1000)

        def progress(share):
            comfy.model_management.throw_exception_if_processing_interrupted()
            bar.update_absolute(int(min(1., share) * 1000))
        motion = make.analyse(video, sam3_model, conditioning, sam3d_body_model, fov, megapixels, detection_threshold, max_objects,
                              hand_refinement, max_seconds, store.root(folder_paths.get_temp_directory(), folder_paths.get_user_directory()),
                              [_mark(sam3_model), _mark(sam3d_body_model), _mark(conditioning)], progress)
        return io.NodeOutput(motion)


class JointedDollVideo(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="JointedDollVideo",
            display_name=f"Jointed Doll Video v{VERSION}",
            category="image/animation",
            description="Turns a motion into a finished film of ball-jointed dolls with the sound of the original. " + CREDIT,
            search_aliases=["mannequin", "doll", "white model", "long video", "ball joint"],
            inputs=[Motion.Input("motion", lazy=True, tooltip="From 'Jointed Doll Motion'."), *look_inputs()],
            outputs=[io.Video.Output(display_name="video")],
        )

    @classmethod
    def check_lazy_status(cls, body, skin_color, background, motion=None, style="athletic", show="everybody", people="", **rest):
        settle_look(body, skin_color, style, show, background, rest, people)          # a wrong setting stops here, before the motion is computed
        return ["motion"] if motion is None else []

    @classmethod
    def execute(cls, motion, body, clothes, skin_color, background, steady_motion, style="athletic", show="everybody", people="", **slots) -> io.NodeOutput:
        from .film import make
        looks, default, style, show, background = settle_look(body, skin_color, style, show, background, slots, people)
        crowd = join_people(make.people(motion))
        os.makedirs(folder_paths.get_temp_directory(), exist_ok=True)
        path = os.path.join(folder_paths.get_temp_directory(), f"JointedDoll_{uuid.uuid4().hex[:12]}.mp4")
        make.write(motion, (picture for picture, _ in render_frames(
            crowd, motion["size"], motion["frames"], looks, default, clothes, background, steady_motion,
            comfy.model_management.get_torch_device(), make.cuts(motion), ticker(motion["frames"] + len(crowd)), style, show)), path)
        return io.NodeOutput(InputImpl.VideoFromFile(path))


def _mark(thing):
    """A short text that differs between two models or prompts (a few numbers from a few layers)."""
    h = hashlib.sha256()
    if isinstance(thing, list):                                  # conditioning
        layers = {str(i): x for i, c in enumerate(thing) for x in (c[0],)}
    else:
        inner = thing.model
        layers = inner.state_dict()
        h.update(str(sorted(map(str, getattr(thing, "patches", {})))).encode())
    names = sorted(layers)
    for n in names[::max(1, len(names) // 12)]:
        x = layers[n]
        h.update(f"{n}{tuple(x.shape)}".encode())
        h.update(x.detach().reshape(-1)[:256].float().cpu().numpy().tobytes())
    return h.hexdigest()


class JointedDollExtension(ComfyExtension):
    async def get_node_list(self):
        return [JointedDollRender, JointedDollMotion, JointedDollVideo]


async def comfy_entrypoint():
    return JointedDollExtension()
