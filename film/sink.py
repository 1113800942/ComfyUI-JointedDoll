"""Module SINK: writes the finished film frame by frame (H.264, AAC), sound woven in as it goes.
In: path, size, rate, sound from SOURCE. Nothing is collected in memory."""
from fractions import Fraction

import av
import numpy as np
from av.video.reformatter import ColorPrimaries, ColorRange, ColorTrc

BT709 = 1


def _tag(x):
    x.color_primaries, x.color_trc, x.colorspace, x.color_range = ColorPrimaries.BT709, ColorTrc.IEC61966_2_1, BT709, ColorRange.MPEG


class Sink:
    def __init__(self, path, H, W, fps, sound=None, crf=18):
        self.box = av.open(path, mode="w", format="mp4", options={"movflags": "faststart"})
        self.fps = Fraction(round(fps * 1000), 1000)
        v = self.v = self.box.add_stream("h264", rate=self.fps)
        v.width, v.height, v.pix_fmt, v.options = W, H, "yuv420p", {"crf": str(crf)}
        _tag(v.codec_context)
        self.n, self.a, self.at = 0, None, 0
        if sound:
            self.rate, self.layout, self.blocks = sound
            self.a = self.box.add_stream("aac", rate=self.rate, layout=self.layout)

    def write(self, rgb):
        """rgb: (H,W,3) uint8 array"""
        f = av.VideoFrame.from_ndarray(rgb, format="rgb24").reformat(format="yuv420p", dst_colorspace=BT709)
        _tag(f)
        self.box.mux(self.v.encode(f))
        self.n += 1
        self._sound(float(self.n / self.fps))

    def _sound(self, until):
        while self.a is not None and self.at < until * self.rate:
            x = next(self.blocks, None)
            if x is None:
                self.blocks = iter(())
                return
            f = av.AudioFrame.from_ndarray(np.ascontiguousarray(x), format="fltp", layout=self.layout)
            f.sample_rate, f.pts = self.rate, self.at
            self.at += x.shape[1]
            self.box.mux(self.a.encode(f))

    def close(self):
        self.box.mux(self.v.encode(None))
        if self.a is not None:
            self.box.mux(self.a.encode(None))
        self.box.close()
