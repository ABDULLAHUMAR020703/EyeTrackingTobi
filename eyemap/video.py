"""Frame-accurate access to video frames at given timestamps.

OpenCV's seeking (CAP_PROP_POS_FRAMES) is not frame-accurate for many MP4 files: it can land on a
nearby keyframe and silently return the wrong frame. So we never seek. Each request list is served by
reading the video forward from the start (grab() skips decoding of frames we don't need to keep where
the backend allows it). Slower, but every frame is exactly the one asked for.
"""
from __future__ import annotations

from pathlib import Path

import cv2


class FrameSource:
    def __init__(self, path: Path):
        self.path = str(path)
        self.cap = None
        self._open()
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.n_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 10**9
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    def _open(self):
        if self.cap is not None:
            self.cap.release()
        self.cap = cv2.VideoCapture(self.path)
        if not self.cap.isOpened():
            raise IOError(f"Cannot open video {self.path}")
        self.cur = -1  # index of the last frame read

    def frame_index(self, t_ms: float) -> int:
        return max(0, min(self.n_frames - 1, int(round(t_ms / 1000.0 * self.fps))))

    def frames_at(self, times_ms):
        """Yield (position_in_input, frame or None), reading the video strictly forward."""
        order = sorted(range(len(times_ms)), key=lambda i: times_ms[i])
        frame, frame_idx = None, None
        for k in order:
            fi = self.frame_index(times_ms[k])
            if fi == frame_idx:
                yield k, frame
                continue
            if fi <= self.cur:
                self._open()  # going backwards: restart from the beginning instead of seeking
            ok = True
            while self.cur < fi - 1 and ok:
                ok = self.cap.grab()
                self.cur += 1
            if ok:
                ok, frame = self.cap.read()
                self.cur += 1
            if not ok:
                frame = None
            frame_idx = fi if ok else None
            yield k, frame

    def close(self):
        if self.cap is not None:
            self.cap.release()
