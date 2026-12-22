"""Module SOURCE: reads a ComfyUI VIDEO frame by frame, so the clip never sits in memory as a whole.
In: VIDEO, working size in megapixels. Out: frames (uint8, working size), sound, rate, size, an identity for the store.
The only place that knows how ComfyUI hands over a video."""
import hashlib
import io
import math
import os
from fractions import Fraction

import av
import numpy as np
import torch

import comfy.model_management
import comfy.utils

STEP = 8


class _Bin:
    """Takes the transparency of a video that has one, and forgets it."""
    def append(self, x):
        pass


def working_size(H, W, megapixels):
    """Same rule as the core node 'Scale Image to Total Pixels' (steps of 8)."""
    k = math.sqrt(megapixels * 1024 * 1024 / (W * H))
    return max(STEP, round(H * k / STEP) * STEP), max(STEP, round(W * k / STEP) * STEP)


class Film:
    def __init__(self, video, megapixels):
        self.video, self.megapixels = video, megapixels
        self.whole = None                                        # a video that already sits in memory
        if not hasattr(video, "_decode_frames"):
            self.whole = video.get_components()
        self.fps = Fraction(self.whole.frame_rate if self.whole else video.get_frame_rate())
        self.size = None                                         # (H, W), known after the first frame

    def count(self):
        """Number of frames, estimated from the file; good enough for a progress bar."""
        if self.whole:
            return len(self.whole.images)
        try:
            return max(1, int(self.video.get_frame_count()))
        except Exception:
            return 1

    def identity(self):
        """Same file, same trim, same size = same text."""
        h = hashlib.sha256()
        if self.whole:
            x = self.whole.images
            h.update(str(tuple(x.shape)).encode())
            for i in np.unique(np.linspace(0, len(x) - 1, 24).astype(int)):
                h.update((x[int(i), ::4, ::4] * 255).byte().cpu().numpy().tobytes())
        else:
            src = self.video.get_stream_source()
            if isinstance(src, io.BytesIO):
                h.update(src.getbuffer())
            else:
                s = os.stat(src)
                h.update(f"{os.path.abspath(src)}|{s.st_size}|{s.st_mtime_ns}".encode())
            crop = getattr(self.video, "get_active_crop_rect", None)                # ComfyUI before 0.47 has no cropping
            h.update(repr((self.video.get_active_trim_window(), crop() if crop else None)).encode())
        return h.hexdigest()

    def _raw(self):
        if self.whole:
            yield from self.whole.images
            return
        src = self.video.get_stream_source()
        with av.open(src, mode="r") as box:
            stream = box.streams.video[0]
            stream.thread_type = "AUTO"
            for img in self.video._decode_frames(box, stream, None, [], _Bin()):
                x = torch.from_numpy(np.ascontiguousarray(img))
                yield x.float() / 255 if x.dtype == torch.uint8 else x

    def frames(self, skip=0):
        """Working-size frames, (H,W,3) uint8 on the CPU. `skip` = frames already done (decoded, not scaled)."""
        dev = comfy.model_management.get_torch_device()
        for i, x in enumerate(self._raw()):
            if self.size is None:
                self.size = working_size(x.shape[0], x.shape[1], self.megapixels)
            if i < skip:
                continue
            x = x[..., :3].to(dev).movedim(-1, 0)[None]
            x = comfy.utils.common_upscale(x, self.size[1], self.size[0], "area", "disabled")
            yield (x[0].movedim(0, -1) * 255).clamp(0, 255).to(torch.uint8).cpu()

    def sound(self):
        """(sample rate, layout, generator of (channels, samples) blocks) in step with the first frame, or None."""
        if self.whole:
            a = self.whole.audio
            if not a:
                return None
            w = a["waveform"][0].float().cpu().numpy()
            return int(a["sample_rate"]), _layout(len(w)), (w[:, i:i + 2048] for i in range(0, w.shape[1], 2048))
        with av.open(self.video.get_stream_source(), mode="r") as box:
            s = next((s for s in reversed(box.streams.audio) if s.codec_context is not None), None)
            if s is None or not s.codec_context.sample_rate:
                return None
            rate, ch, index = int(s.codec_context.sample_rate), s.codec_context.layout.nb_channels, s.index
        return rate, _layout(ch), self._sound(index, rate, _layout(ch))

    def _sound(self, index, rate, layout):
        start, length = self.video.get_active_trim_window()
        at, end = 0, int(length * rate) if length else None      # samples handed out so far, samples wanted
        with av.open(self.video.get_stream_source(), mode="r") as box:
            s = box.streams[index]
            fit = av.audio.resampler.AudioResampler(format="fltp", layout=layout, rate=rate)
            if start:
                box.seek(int(start / s.time_base), stream=s)
            for frame in box.decode(s):
                t = None if frame.time is None else int(round((frame.time - start) * rate))
                x = np.concatenate([f.to_ndarray() for f in fit.resample(frame)] or [np.zeros((_channels(layout), 0), np.float32)], 1)
                if at == 0 and t is not None:
                    x = x[:, -t:] if t < 0 else np.concatenate([np.zeros((len(x), t), np.float32), x], 1)
                if end is not None:
                    x = x[:, :max(0, end - at)]
                    if at >= end:
                        return
                if x.shape[1]:
                    at += x.shape[1]
                    yield x


def _layout(channels):
    return "mono" if channels == 1 else "stereo"


def _channels(layout):
    return 1 if layout == "mono" else 2
