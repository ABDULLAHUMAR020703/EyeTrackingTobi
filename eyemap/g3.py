"""Read Tobii Pro Glasses 3 recording folders straight from the glasses / SD card.

A recording folder holds scenevideo.mp4, gazedata.gz (one JSON object per gaze sample),
recording.g3 (JSON) and meta/ (participant etc.). Drop all recording folders into one folder and point
`auto: recordings_dir:` at it. Fixations are computed here with an I-VT velocity filter that follows the
Pro Lab "Attention" preset (parameters below, all configurable under gaze.glasses3).
"""
from __future__ import annotations

import gzip
import json
import os
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

DEFAULTS = dict(
    hfov_deg=95.0,        # horizontal field of view of the scene camera
    velocity_deg_s=100.0,  # below this speed the eye is "fixating" (Pro Lab Attention preset)
    window_ms=20.0,       # speed is measured over this window
    gap_ms=75.0,          # gaps in the data longer than this (blinks, lost tracking) break a fixation
    merge_gap_ms=75.0,    # fixations closer than this in time ...
    merge_angle_deg=0.5,  # ... and in angle are one fixation
    min_fixation_ms=60.0,
)
_UUID = re.compile(r"^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$", re.I)


def find_recordings(root: Path, max_depth: int = 3) -> list[Path]:
    root = Path(root)
    found = []
    for dirpath, dirs, files in os.walk(root):
        depth = len(Path(dirpath).relative_to(root).parts)
        if "scenevideo.mp4" in files and "gazedata.gz" in files:
            found.append(Path(dirpath))
            dirs[:] = []
        elif depth >= max_depth:
            dirs[:] = []
        else:
            dirs.sort()
    return sorted(found)


def _read_text(p: Path) -> str:
    try:
        raw = p.read_bytes()[:4096]
    except OSError:
        return ""
    for enc in ("utf-8", "utf-16"):
        try:
            return raw.decode(enc).strip("\x00 \r\n\t")
        except UnicodeDecodeError:
            continue
    return ""


def _clean_name(s) -> str:
    s = re.sub(r"[\x00-\x1f]+", " ", str(s)).strip()
    return "" if not s or _UUID.match(s) or len(s) > 80 else s


def participant_name(folder: Path) -> str:
    """Best effort: the 'participant' file in meta/ may be plain text or JSON."""
    txt = _read_text(Path(folder) / "meta" / "participant")
    if not txt:
        return ""
    try:
        obj = json.loads(txt)
    except ValueError:
        return _clean_name(txt)
    if isinstance(obj, dict):
        for k in ("name", "participant", "displayname", "firstname"):
            if isinstance(obj.get(k), str) and _clean_name(obj[k]):
                return _clean_name(obj[k])
        return ""
    return _clean_name(obj) if isinstance(obj, str) else ""


_GAZE_CACHE: dict = {}


def _shape(o, depth=0):
    """Structure of a JSON value without its values (safe to share when reporting a format problem)."""
    if isinstance(o, dict):
        return {k: _shape(v, depth + 1) for k, v in list(o.items())[:12]} if depth < 4 else "{...}"
    if isinstance(o, list):
        return [type(o[0]).__name__ if o else "empty", len(o)]
    return type(o).__name__


def read_gaze(folder: Path):
    """Return (t_seconds, x, y) of the valid samples, x/y normalised 0..1 across the scene video."""
    folder = Path(folder)
    p = folder / "gazedata.gz"
    key = (str(p.resolve()), p.stat().st_mtime)
    if key in _GAZE_CACHE:
        return _GAZE_CACHE[key]
    t, x, y, total, first = [], [], [], 0, None
    with gzip.open(p, "rt", encoding="utf-8", errors="replace") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                o = json.loads(line)
            except ValueError:
                continue
            if o.get("type", "gaze") != "gaze":
                continue
            total += 1
            first = first if first is not None else o
            d = o.get("data") or {}
            g = d.get("gaze2d")
            ts = o.get("timestamp")
            if ts is None or not g or len(g) < 2 or g[0] is None or g[1] is None:
                continue
            t.append(float(ts))
            x.append(float(g[0]))
            y.append(float(g[1]))
    if not total:
        raise ValueError(f"{p} has no gaze samples. Expected one JSON object per line with 'timestamp' and data.gaze2d.")
    if not t:
        raise ValueError(f"{p}: none of the {total} samples has a valid gaze2d point. Structure of the first sample "
                         f"(names only, no values): {_shape(first)}")
    out = (np.array(t), np.array(x), np.array(y), total)
    _GAZE_CACHE.clear()
    _GAZE_CACHE[key] = out
    return out


def _dirs(x, y, hfov_deg, aspect):
    """Pinhole camera: unit viewing directions for normalised image points (aspect = height / width)."""
    k = 2 * np.tan(np.radians(hfov_deg) / 2)
    v = np.stack([(x - 0.5) * k, (y - 0.5) * k * aspect, np.ones_like(x)], axis=-1)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def _angle(a, b):
    cross = np.linalg.norm(np.cross(a, b), axis=-1)
    return np.degrees(np.arctan2(cross, (a * b).sum(-1)))


def detect_fixations(t, x, y, aspect=9 / 16, **kw) -> pd.DataFrame:
    """I-VT. t in seconds, x/y normalised. Returns start_s, end_s, x, y (normalised)."""
    c = {**DEFAULTS, **kw}
    cols = ["start_s", "end_s", "x", "y"]
    if len(t) < 3:
        return pd.DataFrame(columns=cols)
    order = np.argsort(t)
    t, x, y = t[order], x[order], y[order]
    dt_med = float(np.median(np.diff(t))) or 0.01
    seg = np.concatenate([[0], np.cumsum(np.diff(t) > c["gap_ms"] / 1000.0)])  # breaks at data gaps
    d = _dirs(x, y, c["hfov_deg"], aspect)
    half = c["window_ms"] / 2000.0
    lo = np.searchsorted(t, t - half, side="left")
    hi = np.searchsorted(t, t + half, side="right") - 1
    # keep the window inside the current segment, and at least one sample wide
    first = np.searchsorted(seg, seg, side="left")
    last = np.searchsorted(seg, seg, side="right") - 1
    lo, hi = np.maximum(lo, first), np.minimum(hi, last)
    lo = np.minimum(lo, np.arange(len(t)))
    hi = np.maximum(hi, np.arange(len(t)))
    lo = np.where(lo == hi, np.maximum(first, np.arange(len(t)) - 1), lo)
    hi = np.where(lo == hi, np.minimum(last, np.arange(len(t)) + 1), hi)
    span = np.maximum(t[hi] - t[lo], 1e-6)
    vel = _angle(d[lo], d[hi]) / span
    fix = vel < c["velocity_deg_s"]

    runs, i, n = [], 0, len(t)
    while i < n:
        if not fix[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and fix[j + 1] and seg[j + 1] == seg[i]:
            j += 1
        runs.append([t[i], t[j] + dt_med, x[i:j + 1].sum(), y[i:j + 1].sum(), j - i + 1, d[i:j + 1].sum(0)])
        i = j + 1
    merged = []
    for r in runs:
        if merged:
            p = merged[-1]
            gap = r[0] - p[1]
            da = _angle(p[5] / np.linalg.norm(p[5]), r[5] / np.linalg.norm(r[5]))
            if gap <= c["merge_gap_ms"] / 1000.0 and da <= c["merge_angle_deg"]:
                p[1], p[2], p[3], p[4], p[5] = r[1], p[2] + r[2], p[3] + r[3], p[4] + r[4], p[5] + r[5]
                continue
        merged.append(r)
    rows = [(r[0], r[1], r[2] / r[4], r[3] / r[4]) for r in merged if (r[1] - r[0]) * 1000 >= c["min_fixation_ms"]]
    return pd.DataFrame(rows, columns=cols)


def video_size(folder: Path):
    cap = cv2.VideoCapture(str(Path(folder) / "scenevideo.mp4"))
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return w, h, (n / fps if fps else float("nan"))


def fixations_from_folder(folder: Path, gcfg: dict | None = None) -> pd.DataFrame:
    """start_ms, duration_ms, x, y (pixels of the scene video), like the Pro Lab loader."""
    params = {**DEFAULTS, **((gcfg or {}).get("glasses3") or {})}
    t, x, y, _ = read_gaze(folder)
    w, h, _ = video_size(folder)
    if w <= 0 or h <= 0:
        raise IOError(f"Cannot read the video size of {Path(folder) / 'scenevideo.mp4'}")
    f = detect_fixations(t, x, y, aspect=h / w, **params)
    return pd.DataFrame({"start_ms": f["start_s"] * 1000, "duration_ms": (f["end_s"] - f["start_s"]) * 1000,
                         "x": f["x"] * w, "y": f["y"] * h})


def scan(root: Path, gcfg: dict | None = None):
    """Find all recording folders. Returns (recording dicts for the config, overview table)."""
    folders = find_recordings(root)
    if not folders:
        raise FileNotFoundError(f"No Glasses 3 recording folders (with scenevideo.mp4 and gazedata.gz) found in {root}")
    names = [participant_name(f) or f.name for f in folders]
    counts = pd.Series(names).value_counts()
    seen: dict = {}
    recs, rows = [], []
    for f, nm in zip(folders, names):
        label = nm
        if counts[nm] > 1:  # same person recorded more than once
            seen[nm] = seen.get(nm, 0) + 1
            label = f"{nm} ({seen[nm]})"
        try:
            t, _, _, total = read_gaze(f)
            w, h, vdur = video_size(f)
        except (ValueError, OSError) as e:                    # unusable recording (e.g. eyes never tracked): skip it, keep the others
            msg = str(e).split(". Structure")[0]
            print(f"WARNING: skipping recording folder '{f.name}' - {msg}")
            rows.append(dict(folder=f.name, participant=label, video_s=None, gaze_s=None, valid_gaze_pct=0.0,
                             video_size="", note="SKIPPED: no usable gaze/video"))
            continue
        recs.append(dict(name=label, participant=label, video=f / "scenevideo.mp4", gaze=f, recording_filter=None,
                         participant_filter=None, time_offset_ms=0))
        rows.append(dict(folder=f.name, participant=label, video_s=round(vdur, 1), gaze_s=round(float(t.max() - t.min()), 1),
                         valid_gaze_pct=round(100 * len(t) / total, 1), video_size=f"{w}x{h}"))
    if not recs:
        raise ValueError(f"None of the recording folders in {root} has usable gaze data and video.")
    return recs, pd.DataFrame(rows)
