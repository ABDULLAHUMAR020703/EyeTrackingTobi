"""`eyemap probe`: why does one recording map badly while others map fine? Takes a random sample of fixations from a recording
(and from a comparison recording that works), measures the video frames and tries the matcher under a few settings.
Prints numbers only (no images, no names of files), so the table is safe to share. Changes nothing."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .matcher import SiftMatcher
from .references import load_references, preprocess
from .video import FrameSource

VARIANTS = [("as configured", {}),
            ("whole frame (no crop around gaze)", {"roi_size": 0}),
            ("whole frame, 1.5x enlarged", {"roi_size": 0, "frame_upscale": 1.5}),
            ("crop 900, 1.5x enlarged", {"frame_upscale": 1.5})]


def _sample(m: pd.DataFrame, name: str, n: int, seed: int) -> pd.DataFrame:
    g = m[(m["recording"] == name) & np.isfinite(m["gaze_x"]) & np.isfinite(m["gaze_y"])]
    return g.sample(n=min(n, len(g)), random_state=seed).sort_values("start_ms")


def probe_recording(cfg, refs, matchers, rec, rows) -> dict:
    src = FrameSource(rec["video"])
    times = (rows["start_ms"] + 0.5 * rows["duration_ms"]).tolist()
    sharp, bright, kps, inside = [], [], [], 0
    wins = {label: [] for label, _ in VARIANTS}
    size = None
    for j, frame in src.frames_at(times):
        if frame is None:
            continue
        size = frame.shape[1], frame.shape[0]
        r = rows.iloc[j]
        gxy = (float(r["gaze_x"]), float(r["gaze_y"]))
        inside += int(0 <= gxy[0] < size[0] and 0 <= gxy[1] < size[1])
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        sharp.append(float(cv2.Laplacian(cv2.resize(g, (960, 540)), cv2.CV_64F).var()))
        bright.append(float(g.mean()))
        kps.append(len(matchers[0].sift.detect(preprocess(frame, cfg["matching"]["clahe"]), None)))
        for (label, _), mt in zip(VARIANTS, matchers):
            found = mt.match(frame, gxy)
            wins[label].append(max((c.inliers for c in found.values()), default=0))
    src.close()
    n = len(kps)
    mi = cfg["matching"]["min_inliers"]
    return dict(frames=n, size=f"{size[0]}x{size[1]}" if size else "?", gaze_inside_pct=round(100 * inside / max(n, 1)),
                sharpness=round(float(np.median(sharp)), 1) if n else None, brightness=round(float(np.median(bright))) if n else None,
                keypoints=int(np.median(kps)) if n else None,
                **{label: f"{round(100 * np.mean([v >= mi for v in vals]))}%  (median inliers {int(np.median(vals))})" if n else "-"
                   for label, vals in wins.items()})


def probe(cfg: dict, recording: str, compare: str | None = None, n: int = 40, seed: int = 0):
    out = Path(cfg["output_dir"])
    mf = out / "mapped_fixations.csv"
    if not mf.exists():
        print(f"No {mf} yet - run 'eyemap run' first.")
        return None
    m = pd.read_csv(mf, keep_default_na=False, na_values=[""])
    names = [r["name"] for r in cfg["recordings"]]
    if recording not in names:
        raise ValueError(f"Unknown recording '{recording}'. Available: {', '.join(names)}")
    if compare is None:                                              # the recording that maps best is the natural yardstick
        used = m[m["status"] == "mapped"].groupby("recording").size().drop(labels=[recording], errors="ignore")
        compare = used.idxmax() if len(used) else None
    if compare is not None and compare not in names:
        raise ValueError(f"Unknown recording '{compare}'. Available: {', '.join(names)}")
    print(f"Loading screenshots from {cfg['references_dir']} ...")
    refs = load_references(cfg["references_dir"], cfg["matching"])
    matchers = [SiftMatcher(refs, {**cfg["matching"], **over}) for _, over in VARIANTS]
    recs = {r["name"]: r for r in cfg["recordings"]}
    res = {}
    for who in [recording] + ([compare] if compare else []):
        rows = _sample(m, who, n, seed)
        if not len(rows):
            print(f"'{who}' has no fixations with a gaze position.")
            continue
        print(f"Probing '{who}' ({len(rows)} fixations) ...")
        try:
            res[who] = probe_recording(cfg, refs, matchers, recs[who], rows)
        except (OSError, ValueError) as e:
            print(f"  cannot read the video of '{who}': {e}")
    if not res:
        return None
    t = pd.DataFrame(res)
    t.columns = [f"{c}{'  <- the problem one' if c == recording else '  <- yardstick' if c == compare else ''}" for c in t.columns]
    t.index = [{"frames": "frames read", "size": "video size", "gaze_inside_pct": "gaze inside the frame",
                "sharpness": "sharpness (higher = sharper)", "brightness": "brightness (0-255)", "keypoints": "image features found"}.get(i, f"maps with: {i}") for i in t.index]
    print("\n" + t.to_string() + "\n")
    print("'maps with' = share of the sampled frames where at least one screen matched well enough to be used.")
    return res
