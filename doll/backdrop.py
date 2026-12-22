"""Module BACKDROP: what is behind the dolls. In: name, size, horizon. Out: (H,W,3) image. Knows nothing about people."""
import torch

BACKDROPS = {"studio": None, "green": (.17, .71, .30), "blue": (.10, .25, .85), "black": (0., 0., 0.), "white": (1., 1., 1.), "gray": (.42, .42, .42)}


def backdrop(name, W, H, horizon, dev):
    flat = BACKDROPS[name]
    if flat is not None:
        return torch.tensor(flat, device=dev).expand(H, W, 3)
    y = torch.arange(H, device=dev)[:, None] / H
    x = torch.arange(W, device=dev)[None] / W - .5
    wall = .27 + .21 * torch.exp(-((y - .68) / .28) ** 2 - (x / .75) ** 2) + .15 * torch.exp(-(y / .24) ** 2)
    floor = .70 + .15 * ((y - horizon) / max(1 - horizon, .05)).clamp(0, 1)
    k = torch.sigmoid((y - horizon) / .008)
    grey = wall * (1 - k) + floor * k
    grain = torch.frac(torch.sin((x * W).round() * 12.9898 + (y * H).round() * 78.233) * 43758.5) - .5
    return (grey + grain * .006)[..., None] * torch.tensor([1.0, .975, .95], device=dev)      # a breath of grain: no bands in the smooth wall
