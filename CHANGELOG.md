# Changelog

## 0.3.4 (2026-12-22)
- Kneeling, sitting on the floor, lying, on all fours: the floor is found from what the body rests on, not only from the feet; shadows and the wall follow
- Toes that the recognition bends down through the floor are laid on it
- A camera that looks down on somebody lying shows floor only, no wall

## 0.3.3 (2026-12-22)
- Lighter colors: red became pink, blue is a sky blue, green and purple are light

## 0.3.2 (2026-12-22)
- `color` is now `skin color`, the color of everybody; new: green, gray, silver
- A person is picked by the color she is marked with: person_1 ... person_6, then the same color in `show`
- One number for a color everywhere: 0 white / everybody, 1 red, 2 yellow, 3 green, 4 blue, 5 orange, 6 purple; `show` 7 = lead
- The skin color cannot mark anybody: the drop-downs do not offer it, and a wrong setting stops the run before anything is computed
- New workflow `JointedDoll_image-RH`: the picture workflow for RunningHub
- `each different` is gone; `people` is now only an input for a text window

## 0.3.1 (2026-12-22)
- New `show`: everybody, only the lead (found by itself over the whole clip), or only the person of one color
- `color` can give everybody another color; `people` sets an own look for each person in one line
- `body`, `color`, `style`, `background` and `show` also take a name or a number from another node
- New workflow `JointedDoll_video-RH` for RunningHub: all choices as standard ComfyUI nodes in one column
- Finished parts are kept in ComfyUI's temp folder; another place only if this machine names one
- Works with ComfyUI versions that cannot crop videos yet

## 0.3.0 (2026-12-22)
- Two new looks on a new body: `athletic` (matte, with or without clothes) and `shell` (glossy plates, silver rims, metal joints); the first doll stays as `classic`

## 0.2.6 (2026-12-22)
- Whoever is hidden behind somebody for up to 2.5 seconds stays in the film and keeps the color

## 0.2.0 - 0.2.5 (2026-12-22)
- Whole videos: Jointed Doll Motion and Jointed Doll Video, part by part, with the original sound; nothing is computed twice
- Everybody keeps one number and one color, also after a cut or after leaving the picture; no ghost figures
- Dolls stand on the floor; grey photo studio with shadows

## 0.1.0 (2026-12-21)
- First version: Jointed Doll Render, behind any SAM 3D Body workflow
