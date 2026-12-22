"""Module COLOR: the doll colours and the one rule about them: a person is picked by the colour she is marked with, so that colour must be hers.
In: colour name + per-vertex seam mask. Out: vertex colours. No black: joints and seams could not be seen any more."""
import torch

COLORS = {
    "white": (.90, .885, .865),
    "pink": (.95, .50, .66),
    "yellow": (.92, .72, .13),
    "green": (.40, .82, .55),
    "blue": (.36, .70, .95),
    "orange": (.93, .43, .11),
    "purple": (.70, .54, .93),
    "gray": (.46, .46, .47),
    "silver": (.62, .635, .66),
}
SHINE = {"silver": 1.}                                           # metal instead of plaster or lacquer
MARKS = ("pink", "yellow", "green", "blue", "orange", "purple")   # one table everywhere: 1 pink ... 6 purple
SKINS = ("white", *MARKS, "gray", "silver")                      # by number from 0
SHOW = ("everybody", *MARKS, "lead")                             # by number from 0


def paint(name, seam):
    base = torch.tensor(COLORS[name], device=seam.device)
    dark = base * torch.tensor([.18, .15, .14], device=seam.device)
    return dark + seam[:, None] * (base - dark)


def check(skin, marks, show):
    """marks: colour of person 1, 2 ... or None. Says at once what cannot work, before anything is computed."""
    for i, c in enumerate(marks, 1):
        if c == skin:
            raise ValueError(f"person {i}: {c} is already the skin color of everybody. Choose another color for this person, or another skin color.")
    if show in MARKS:
        if show == skin:
            raise ValueError(f"show: {show} is the skin color, so it does not say who is meant. Choose everybody (0), or mark the person you want with another color and choose that one.")
        if show not in marks:
            there = ", ".join(f"person {i} {c}" for i, c in enumerate(marks, 1) if c)
            raise ValueError(f"show: nobody is marked {show}. " + (f"Marked are: {there}." if there else f"Give the person you want this color first (person 1 = first from the left at the start)."))
