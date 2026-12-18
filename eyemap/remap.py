"""Second attempt at the fixations that were not mapped; everything already mapped is left untouched.

Only fixations with status no_screen / no_geometry are processed (never ones you reviewed by hand):
  1. feature matching again on altered versions of the frame (washed-out screen, flat contrast,
     small phone) at more moments of the fixation
  2. alignment from the nearest mapped fixation (see track.py)
A new result is accepted only if it passes the normal confidence rules; otherwise the row stays as it was.
Results are saved after every recording, so an interrupted remap continues where it stopped.
"""
from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from tqdm import tqdm

from .gaze_io import load_fixations
from . import equate
from .matcher import SiftMatcher
from .refsets import RefSets
from .pipeline import _confidence, _track_rescue
from .references import imwrite, load_references
from .safeio import atomic_csv, safe_name
from .verify import twin_check
from .video import FrameSource


def _darken(img):  # bright phone screen that the scene camera overexposed
    lut = (255 * (np.arange(256) / 255.0) ** 2.4).astype(np.uint8)
    return cv2.LUT(img, lut)


def _stretch(img):  # flat, low-contrast screen (glare, dim)
    lo, hi = np.percentile(img[::4, ::4], (2, 98))
    return np.clip((img.astype(np.float32) - lo) * (255.0 / max(hi - lo, 20)), 0, 255).astype(np.uint8)


def _sharpen(img):  # soft focus / mild motion blur
    return cv2.addWeighted(img, 1.8, cv2.GaussianBlur(img, (0, 0), 2.0), -0.8, 0)


def _accept(found, refs, frame, gaze_xy, cfg):
    """Return (screen, Candidate, confidence, runner_up) if one frame's matches are trustworthy, else None."""
    rcfg, R = cfg["review"], len(refs)
    if not found:
        return None
    s = max(found, key=lambda r: found[r].score)
    cd = found[s]
    if cd.inliers < rcfg["min_inliers"] or cd.score < cfg["temporal"]["none_score"]:
        return None
    twin = {}
    rivals = sorted(r for r in found if r != s and r in refs[s].lookalikes)
    if rivals:
        win, margin = twin_check(frame, s, rivals, found, refs, gaze_xy, cfg["matching"]["mask_gaze_radius"])
        if win is not None:
            if win != s:
                return None
            twin[0] = (s, margin)
    scores = np.zeros((1, R))
    for r, c in found.items():
        scores[0, r] = c.score
    state = np.array([s])
    conf, parts = _confidence([found], scores, state, state, R, rcfg, twin, refs)
    if conf[0] < rcfg["min_confidence"] or parts[0]["few"] or parts[0]["close"]:
        return None
    return s, cd, float(conf[0]), parts[0]["ru"]


def _remap_recording(rec, rows, todo_ids, refs, matchers, cfg):
    """rows: this recording's part of mapped_fixations. Returns {fix_id: new values}."""
    R = len(refs)
    names = [r.name for r in refs]
    fix = load_fixations(rec["gaze"], cfg["gaze"], rec["recording_filter"], rec["participant_filter"])
    fix["start_ms"] += rec["time_offset_ms"]
    fix["end_ms"] += rec["time_offset_ms"]
    fix = fix.reset_index(drop=True)
    F = len(fix)
    pos = {int(f): i for i, f in enumerate(fix["fix_id"])}
    todo = sorted(pos[f] for f in todo_ids if f in pos)
    gaze = fix[["x", "y"]].to_numpy(float)
    src = FrameSource(rec["video"])

    def frames(ids, frac, label):
        sub = fix.iloc[ids]
        times = (sub["start_ms"] + frac * sub["duration_ms"]).tolist()
        for k, frame in tqdm(src.frames_at(times), total=len(times), desc=f"  {label}", unit="fix"):
            yield ids[k], frame

    by_id = rows.set_index("fix_id")
    mapped_screen = {}  # position -> screen index, for rows already mapped with confidence
    for fid, row in by_id.iterrows():
        if fid in pos and row["status"] in ("mapped", "offscreen") and str(row["needs_review"]).lower() != "true" and row["screen"] in names:
            mapped_screen[pos[fid]] = names.index(row["screen"])

    best = [dict() for _ in range(F)]
    states = np.full(F, R)
    conf = np.zeros(F)
    got = {}

    def take(i, res):
        s, cd, c, ru = res
        got[i] = (s, cd, c, ru)
        states[i], conf[i] = s, c
        best[i][s] = cd

    # 1) matching again on altered frames
    passes = [("washed-out screen", "normal", _darken), ("low contrast", "normal", _stretch),
              ("small phone", "zoom", _sharpen)]
    for label, matcher, alter in passes:
        for frac in (0.5, 0.3, 0.7):
            ids = [i for i in todo if i not in got]
            if not ids:
                break
            for fi, frame in frames(ids, frac, f"{label} @{frac:.0%}"):
                if frame is None:
                    continue
                img = alter(frame)
                near = [mapped_screen[j] for j in (fi - 1, fi + 1) if j in mapped_screen]
                found = matchers[matcher].match(img, tuple(gaze[fi]), near)
                res = _accept(found, refs, img, tuple(gaze[fi]), cfg)
                if res:
                    take(fi, res)
                else:  # keep weak matches: good starting points for alignment
                    for r, cd in found.items():
                        if r not in best[fi] or cd.score > best[fi][r].score:
                            best[fi][r] = cd

    # 2) alignment from neighbours: find where the phone was in the nearest mapped fixations
    left = [i for i in todo if i not in got]
    if left and cfg["tracking"]["enabled"]:
        anchors = set()
        mp = np.array(sorted(mapped_screen))
        for i in left:
            k = np.searchsorted(mp, i)
            anchors.update(int(j) for j in mp[max(0, k - 2):k + 2])
        anchors = sorted(anchors)
        if anchors:
            for fi, frame in frames(anchors, 0.5, "locating neighbours"):
                s = mapped_screen[fi]
                found = matchers["normal"].match(frame, tuple(gaze[fi]), [s])
                if s in found and found[s].inliers >= cfg["review"]["min_inliers"]:
                    states[fi], conf[fi] = s, 1.0
                    best[fi] = {s: found[s]}
        tracked = _track_rescue(fix, best, states, conf, refs, gaze, frames, cfg, only=set(left))
        for i, res in tracked.items():
            if res[2] >= cfg["review"]["min_confidence"]:
                take(i, res)
    src.close()

    out = {}
    for i, (s, cd, c, ru) in got.items():
        method = cd.method if "remap" in cd.method else f"{cd.method}+remap"
        out[int(fix["fix_id"].iloc[i])] = dict(
            screen=names[s], ref_x=cd.ref_x, ref_y=cd.ref_y, status="mapped" if cd.inside else "offscreen",
            confidence=round(c, 3), score=round(float(cd.score), 2), inliers=int(cd.inliers), method=method,
            runner_up=names[ru] if ru >= 0 else "", needs_review=False, review_reason="")
    return out


def _still_unmapped_sheet(rec, rows, ids, path, n=12):
    """A grid of frames from fixations that stay unmapped, so you can see why. Stays on this computer."""
    sub = rows[rows["fix_id"].isin(ids)].sort_values("start_ms")
    if not len(sub):
        return
    sub = sub.iloc[np.unique(np.linspace(0, len(sub) - 1, min(n, len(sub))).astype(int))]
    src = FrameSource(rec["video"])
    times = (sub["start_ms"] + 0.5 * sub["duration_ms"]).tolist()
    tiles = {}
    for k, frame in src.frames_at(times):
        if frame is None:
            continue
        row = sub.iloc[k]
        img = frame.copy()
        if np.isfinite(row["gaze_x"]) and np.isfinite(row["gaze_y"]):
            cv2.circle(img, (int(row["gaze_x"]), int(row["gaze_y"])), 30, (0, 255, 0), 4)
        img = cv2.resize(img, (640, int(640 * img.shape[0] / img.shape[1])), interpolation=cv2.INTER_AREA)
        cv2.putText(img, f"{row['start_ms'] / 1000:.1f}s", (8, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
        tiles[k] = img
    src.close()
    if not tiles:
        return
    t = [tiles[k] for k in sorted(tiles)]
    t += [np.zeros_like(t[0])] * (-len(t) % 3)
    imwrite(path, np.vstack([np.hstack(t[i:i + 3]) for i in range(0, len(t), 3)]), 85)


def remap(cfg: dict, sample: int = 0) -> int:
    """Retry unmapped fixations. sample > 0: try only that many (spread over all) and change nothing."""
    out_dir = Path(cfg["output_dir"])
    mf = out_dir / "mapped_fixations.csv"
    if not mf.exists():
        print(f"No {mf} yet - run 'eyemap run' first.")
        return 0
    mapped = pd.read_csv(mf, keep_default_na=False, na_values=[""])
    for col in ("screen", "status", "method", "runner_up", "review_reason"):
        mapped[col] = mapped[col].astype(object).where(mapped[col].notna(), "")
    open_ = mapped["status"].isin(["no_screen", "no_geometry"]) & ~mapped["review_reason"].str.startswith("manually")
    todo = mapped[open_]
    total = len(todo)
    if not total:
        print("Nothing to remap.")
        return 0
    if sample and sample < total:
        todo = todo.sample(sample, random_state=0)
    print(f"{total} fixations are unmapped; trying {len(todo)} of them. Already mapped ones are not touched.")

    mcfg = cfg["matching"]
    sets = RefSets(cfg)
    if not sample:
        mapped.to_csv(out_dir / f"mapped_fixations.before_remap_{time.strftime('%Y%m%d_%H%M%S')}.csv", index=False)

    t0, recovered, on_screen = time.time(), 0, 0
    for rec in cfg["recordings"]:
        ids = set(todo.loc[todo["recording"] == rec["name"], "fix_id"].astype(int))
        if not ids:
            continue
        print(f"\nRecording '{rec['name']}': retrying {len(ids)} fixations")
        rows = mapped[mapped["recording"] == rec["name"]]
        try:
            rs = sets.get(rec["name"])
            if "matchers" not in rs.extra:
                rs.extra["matchers"] = {"normal": rs.sift, "zoom": SiftMatcher(rs.refs, dict(mcfg, roi_size=600, frame_upscale=2.0))}
            refs, matchers = rs.refs, rs.extra["matchers"]
            new = _remap_recording(rec, rows, ids, refs, matchers, cfg)
        except OSError as e:
            print(f"  Skipped: cannot read the files of this recording ({e}). Its fixations are unchanged.")
            continue
        recovered += len(new)
        on_screen += sum(v["status"] == "mapped" for v in new.values())
        print(f"  recovered {len(new)} of {len(ids)}")
        _still_unmapped_sheet(rec, rows, ids - set(new), out_dir / "still_unmapped" / f"{safe_name(rec['name'])}.jpg")
        if not sample and new:
            idx = {int(r.fix_id): i for i, r in rows.iterrows()}
            for fid, vals in new.items():
                for k, v in vals.items():
                    mapped.at[idx[fid], k] = v
            mapped, _ = equate.apply_to_mapped(cfg, mapped)          # a participant's own screens -> their Figma screens
            atomic_csv(mapped, mf)

    took = time.time() - t0
    print(f"\nRecovered {recovered} of {len(todo)} tried ({100 * recovered / len(todo):.1f}%), "
          f"{on_screen} of them on a screen (usable in visuals). Took {took / 60:.0f} min.")
    if sample:
        k = total / len(todo)
        print(f"TRIAL ONLY - nothing was changed. On all {total} unmapped fixations expect roughly "
              f"{int(on_screen * k)} more usable ones, in about {took * k / 60:.0f} min or less.")
    print(f"Frames that stayed unmapped (look at these to see why): {out_dir / 'still_unmapped'}")
    return recovered
