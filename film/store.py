"""Module STORE: keeps finished parts on disk, so nothing is computed twice.
Same video + same settings = same folder. A run that was stopped goes on after the last finished part; another colour,
body or background needs no new poses at all. Knows files only, nothing about people or models."""
import hashlib
import json
import logging
import os
import shutil
import time

import numpy as np

LOG = logging.getLogger("JointedDoll")
MARK = "jointed_doll.json"      # only folders with this file are ever cleaned up
PLACE = "jointed_doll_cache.txt"
LIMIT = 3 << 30                 # bytes kept on disk; the oldest clips go first


def root(temp_dir, user_dir):
    """ComfyUI's own temp folder, unless this machine names another place in <ComfyUI user folder>/jointed_doll_cache.txt (one line: a folder)."""
    try:
        with open(os.path.join(user_dir, PLACE), encoding="utf-8-sig") as f:
            named = f.readline().strip().strip('"')
        if named and os.path.isabs(named):
            return named
    except OSError:
        pass
    return os.path.join(temp_dir, "jointed_doll")


def key(*things):
    return hashlib.sha256(json.dumps(things, default=str).encode()).hexdigest()[:20]


def _size(folder):
    return sum(e.stat().st_size for e in os.scandir(folder) if e.is_file())


class Store:
    """Parts 0, 1, 2 ... of one clip. Without a writable disk it simply remembers nothing."""

    def __init__(self, base, name):
        self.dir = os.path.join(base, name)
        try:
            os.makedirs(self.dir, exist_ok=True)
            with open(os.path.join(self.dir, MARK), "w", encoding="utf8") as f:
                json.dump({"used": time.strftime("%Y-%m-%d %H:%M:%S")}, f)
            self._tidy(base)
        except OSError as e:
            LOG.warning("[JointedDoll] cannot write to %s (%s): poses are not kept for the next run", base, e)
            self.dir = None

    def _tidy(self, base):
        old = [e.path for e in os.scandir(base) if e.is_dir() and e.path != self.dir and os.path.isfile(os.path.join(e.path, MARK))]
        old.sort(key=lambda p: os.path.getmtime(os.path.join(p, MARK)), reverse=True)
        total = _size(self.dir)
        for p in old:
            total += _size(p)
            if total > LIMIT:
                shutil.rmtree(p, ignore_errors=True)

    def _file(self, i):
        return os.path.join(self.dir, f"part_{i:03d}.npz")

    def read(self, i):
        if self.dir is None or not os.path.isfile(self._file(i)):
            return None
        try:
            with np.load(self._file(i)) as z:
                return {k: z[k] for k in z.files}
        except Exception:                                        # damaged file: compute that part again
            return None

    def write(self, i, part):
        if self.dir is None:
            return
        try:
            with open(self._file(i) + ".tmp", "wb") as f:
                np.savez(f, **part)
            os.replace(self._file(i) + ".tmp", self._file(i))
        except OSError as e:
            LOG.warning("[JointedDoll] part %d not kept on disk: %s", i + 1, e)
