# ComfyUI-JointedDoll v0.3.4

English | [简体中文](README.zh-CN.md)

Turns the people in a video or picture into ball-jointed dolls. Video in, finished doll film out, with the sound of the original.

[![A dance and the same dance with dolls](docs/images/dance.webp)](docs/images/JointedDoll_dance.mp4)

*Above: the original. Below: the result, style shell, everybody marked with an own color. Click for the whole clip with sound.*

[![One dancer and the same dance with a doll](docs/images/solo.webp)](docs/images/JointedDoll_solo.mp4)

*One person, style shell, white. Click for the whole clip with sound.*

![A picture and the same pose in two styles](docs/images/picture.jpg)

*A picture works too: original, style athletic, style shell.*


| Node | What it does |
|---|---|
| **Jointed Doll Motion** | video -> motion. Finds, follows and poses everybody, part by part |
| **Jointed Doll Video** | motion -> finished film |
| **Jointed Doll Render** | SAM 3D Body poses -> pictures. Replaces the last step (white model) of any SAM 3D Body workflow; use it for pictures and short clips |

## Install
1. Put this folder into `ComfyUI/custom_nodes/`: `git clone https://github.com/1113800942/ComfyUI-JointedDoll`, or unpack the zip there. No extra Python packages.
2. Get the two required models of the table under *Example workflows*.
3. Restart ComfyUI and open **Templates -> ComfyUI-JointedDoll -> JointedDoll_video**.

ComfyUI must have the built-in SAM 3D Body nodes; 0.47 or newer is recommended (before 0.45 the whole video is held in memory). **Graphics memory: 16 GB or more is recommended.** Tested with ComfyUI 0.49 on Windows with an NVIDIA card. Mac is not tested.

## Look (Jointed Doll Video and Jointed Doll Render)
| Option | Choices |
|---|---|
| body | female, male, neutral |
| style | **athletic** (default): lifelike body, matte. **shell**: the same body in glossy plates with silver rims, graphite waist and metal joints; `clothes` has no effect, `white` is a pure white shell, any other color tints the plates. **classic**: the plain doll of the versions before 0.3 |
| clothes | clothed, unclothed |
| skin color | color of everybody: 0 white, 1 pink, 2 yellow, 3 green, 4 blue, 5 orange, 6 purple, 7 gray, 8 silver (metal) |
| show | 0 **everybody**; 1 to 6 **a color** (same numbers as above): only the person marked with it; 7 **lead**: only the lead, found by itself in one run: whoever is biggest, most central and longest in view over the whole clip, then followed wherever she goes |
| background | studio (grey photo studio with shadows, ready to publish), green, blue, black, white, gray |
| steady_motion | removes jitter, repairs limbs that jump while hidden |
| people | only for a text window of your own (as in the -RH workflow) instead of person_1 ...: one line, from left to right, color as number or name, body, or both: `1, 2, 3` or `male blue, female pink, same` |
| person_1 ... person_6 body / color | an own body for one person, or a color that marks her: pink, yellow, green, blue, orange, purple. Counted from left to right at the start (people who come in later follow, short visits come last); `same` = like everybody |

![The nine colors](docs/images/colors.jpg)

**One person only.** Mark her with a color and choose the same color in `show`. If you can count her at the start, one run is enough. If the group starts close together, mark all of them, run once, see which color she has, choose it in `show` and run again; the second run needs no new poses. She keeps the color she is marked with. Two people with the same mark both stay.

**The skin color cannot mark anybody.** The drop-downs do not offer it for a single person, and `show` offers only colors somebody is marked with. Where numbers are typed in (RunningHub), the run stops at once with a message, before anything is computed. Do not key a green doll from a green background, or a blue one from blue.

People lost for up to 12 frames are filled in, up to 60 frames (2.5 seconds) if somebody else was standing in front of them all the way: they are then drawn on their way behind that person; scraps the tracker picks up are left out (no ghost figures), also when only a hand or a shoe is left at the edge of the picture.
In the studio the line between wall and floor follows the camera of the original. Whoever kneels, sits on the floor or lies rests on it with the whole body; somebody sitting on a chair keeps the pose, the chair is not drawn.

**Everybody keeps one number and one color**, also after leaving the picture, being hidden or a cut. The clip is cut into pieces wherever somebody comes, goes, suddenly looks different or jumps into somebody else's place; the pieces are then matched by the colors of hair, clothes, arms, legs and shoes. When several people fit equally well nobody is guessed: that piece belongs to whoever was in that place just before, or to whoever went behind somebody a moment ago; otherwise it gets a number of its own.
People in the same costume can only be told apart by their faces. If InsightFace and one of its model folders (`models/insightface/models/antelopev2` or `buffalo_l`) are already installed, as many packs do, they are used by themselves; without them only colors count. This pack installs and downloads nothing.
People who stand so close that the pose model draws the same body twice are posed again one at a time, with the others painted out, and dolls do not stand inside each other.

## Motion (Jointed Doll Motion)
| Option | Meaning |
|---|---|
| fov | camera angle from MoGe; 0 = a normal lens |
| megapixels | working size and size of the film: 1.0 is about 768 x 1368, 2.0 is 1080p |
| max_seconds | longest stretch to work on, the rest is left out; 0 = no limit |
| detection_threshold | how sure the detector must be before somebody new is followed |
| max_objects | places for people; keep it well above the number of people at one time, because everybody who comes back in may take a new one. For one person only use `show`, not this |
| hand_refinement | better fingers, about twice the time |

**Nothing is computed twice.** Only people really in the picture are posed. Finished parts are kept on disk: another colour, body or background needs no new poses, and a run that was stopped goes on after the last finished part. The files are small (about 20 MB per minute and person) and the oldest are removed once they pass 3 GB. Place: ComfyUI's own temp folder, which ComfyUI empties when it starts. To keep them longer or elsewhere, write the folder you want (one line, full path) into `jointed_doll_cache.txt` in ComfyUI's user folder. No other place on the machine is looked at.

**Memory does not grow with the length.** The clip is worked on in parts of at most 600 frames; the number of people per batch follows the size of the graphics card.

## Example workflows
`example_workflows/JointedDoll_video.json`, `JointedDoll_image.json`, and `JointedDoll_video-RH.json` for RunningHub. They use only nodes that come with ComfyUI plus these; no other pack is needed.

In `JointedDoll_video-RH.json` everything a user may want to change is in the first column: video, trim (duration 0 = whole video; cut a very long video into pieces), size, style, body, clothes, skin color, people, show, background, what to look for. These are standard ComfyUI nodes, because RunningHub shows only those when an app is published. `JointedDoll_image-RH.json` is the same for a picture. On your own machine use `JointedDoll_video.json` and `JointedDoll_image.json`: there the same settings are on the node itself. The windows take a name or its number. Colors have one number everywhere (1 pink ... 6 purple); body, style and background count from 1.

| File | Folder | Link | Size | Needed |
|---|---|---|---|---|
| sam3.1_multiplex_fp16.safetensors | models/checkpoints | https://huggingface.co/Comfy-Org/sam3.1 | 1.6 GB | required (finds and follows people) |
| sam_3d_body_dinov3_bf16.safetensors | models/detection | https://huggingface.co/Comfy-Org/sam-3d-body | 2.6 GB | required (3D pose) |
| moge_2_vitl_normal_fp16.safetensors | models/geometry_estimation | https://huggingface.co/Comfy-Org/MoGe | 0.6 GB | optional (camera angle); without it delete the MoGe nodes and leave fov at 0 |

Any other version of these files works; pick it in the loader.

## Structure
`nodes.py` holds the widgets. Two halves that never call each other:

- `film/`: whole videos. `make` (order of work) -> `source` (read video and sound), `follow` (finder), `body` (3D poses), `looks` (colors of everybody), `faces` (optional), `store` (disk), `sink` (write the film).
- `doll/`: the picture. `pipeline` (order of work) -> `people` (read data), `presence` (who is really there, numbering), `identity` (who comes back), `lead` (the one person to show), `steady` (motion), `apart` (nobody inside somebody else), `pose` (skeleton), `rest` (which way is up if nobody stands), `ground` (floor), `horizon` (studio wall), `color`, `shade` + `raster` (light), `backdrop`.

Modules never call each other except through `make` and `pipeline`. `tests/check.py` (picture) and `tests/check_long.py` (whole videos) verify that and the output.

## Reference pictures
`reference_images/` holds front, side and back of two dolls in one picture each: `JointedDoll_reference_athletic.png` and `JointedDoll_reference_shell.png`. Use them as reference pictures in a video model such as MiniMax H3, which then copies the original video with this doll. That is a second way to a doll film; it needs more hardware, more time and a written prompt, and it follows the motion less exactly than these nodes.

## License and credits
Code: AGPL-3.0-or-later with an attribution term, Copyright (C) 2026 YJ. The doll models keep the license of their authors (CC BY 4.0):

- styles athletic and shell: "Rigged Characters" by **MotionStreamStudios** (Sketchfab)
- style classic: "Ball Joint Doll Basemesh" and "Ball Joint Doll Rigged Basemesh - Male ver" by **ChamberSu** (Sketchfab)
- hands: MHR body model by Meta, Apache License 2.0

What was changed and all details: [NOTICE.md](NOTICE.md). Changes from version to version: [CHANGELOG.md](CHANGELOG.md).
