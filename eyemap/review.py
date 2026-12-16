"""Review queue for uncertain fixations, and applying your corrections."""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .references import imwrite
from .safeio import atomic_csv, backup_file, safe_name
from .video import FrameSource


def _thumb(img, pt, label, height=420, color=(0, 0, 255)):
    h, w = img.shape[:2]
    s = height / h
    t = cv2.resize(img, (max(1, int(w * s)), height))
    if pt is not None and np.all(np.isfinite(pt)):
        p = (int(pt[0] * s), int(pt[1] * s))
        cv2.circle(t, p, 14, color, 3)
        cv2.circle(t, p, 3, color, -1)
    cv2.rectangle(t, (0, 0), (t.shape[1], 26), (0, 0, 0), -1)
    cv2.putText(t, label[:40], (5, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return t


def write_review(mapped: pd.DataFrame, cfg: dict, refs) -> None:
    out_dir = Path(cfg["output_dir"])
    rev = mapped[mapped["needs_review"]].copy()
    img_dir = out_dir / "review"
    rev["image"] = ""
    rev["correct_screen"] = ""
    by_name = {r.name: r for r in refs}
    max_images = cfg["review"]["max_images"]
    recs = {r["name"]: r for r in cfg["recordings"]}

    todo = rev.head(max_images)
    for rec_name, grp in todo.groupby("recording"):
        try:
            src = FrameSource(recs[rec_name]["video"])
        except (IOError, KeyError) as e:
            print(f"  Recording '{rec_name}': no review images (cannot read its video: {e}).")
            continue
        times = (grp["start_ms"] + 0.5 * grp["duration_ms"]).tolist()
        idx = grp.index.tolist()
        for k, frame in src.frames_at(times):
            row = grp.loc[idx[k]]
            if frame is None:
                continue
            gx, gy = row["gaze_x"], row["gaze_y"]
            H, W = frame.shape[:2]
            half = 300
            x0 = int(np.clip(gx - half, 0, max(0, W - 2 * half)))
            y0 = int(np.clip(gy - half, 0, max(0, H - 2 * half)))
            crop = frame[y0 : y0 + 2 * half, x0 : x0 + 2 * half]
            panels = [_thumb(crop, (gx - x0, gy - y0), f"video t={row['start_ms']/1000:.1f}s", color=(0, 255, 0))]
            if row["screen"] in by_name:
                panels.append(_thumb(by_name[row["screen"]].image, (row["ref_x"], row["ref_y"]), f"chosen: {row['screen']} ({row['confidence']:.2f})"))
            if row["runner_up"] in by_name:
                panels.append(_thumb(by_name[row["runner_up"]].image, None, f"runner-up: {row['runner_up']}", color=(0, 165, 255)))
            sheet = np.hstack(panels)
            name = f"{safe_name(rec_name)}_{int(row['fix_id']):05d}.jpg"
            imwrite(img_dir / name, sheet, 85)
            rev.loc[idx[k], "image"] = f"review/{name}"
        src.close()

    cols = ["recording", "fix_id", "start_ms", "screen", "status", "confidence", "runner_up", "review_reason", "image", "correct_screen"]
    rev[cols].to_csv(out_dir / "review.csv", index=False)


def apply_review(cfg: dict) -> pd.DataFrame:
    """Apply the 'correct_screen' column you filled in review.csv to mapped_fixations.csv.

    correct_screen: a screen name, 'none' (no screen visible), or 'ok' (accept as is). Blank = leave flagged.
    """
    out_dir = Path(cfg["output_dir"])
    mapped = pd.read_csv(out_dir / "mapped_fixations.csv", keep_default_na=False, na_values=[""])
    rev = pd.read_csv(out_dir / "review.csv", dtype={"correct_screen": str}, keep_default_na=False)
    cands = pd.read_csv(out_dir / "candidates.csv")
    backup_file(out_dir / "mapped_fixations.csv", "before_review")
    for col in ("screen", "status", "method", "runner_up", "review_reason"):   # an all-empty column loads as float, which cannot hold text
        if col in mapped.columns:
            mapped[col] = mapped[col].astype(object).where(mapped[col].notna(), "")
    if "mapping_source" not in mapped.columns:
        mapped["mapping_source"] = "auto"
    mapped["mapping_source"] = mapped["mapping_source"].fillna("auto").astype(object)
    key = ["recording", "fix_id"]
    mapped = mapped.set_index(key)
    cands = cands.set_index(key + ["screen"])
    n = 0
    for _, r in rev.iterrows():
        val = str(r["correct_screen"]).strip()
        if not val:
            continue
        k = (r["recording"], r["fix_id"])
        if val.lower() == "ok":
            pass
        elif val.lower() == "none":
            mapped.loc[k, ["screen", "status"]] = ["", "no_screen"]
            mapped.loc[k, ["ref_x", "ref_y"]] = [np.nan, np.nan]
        else:
            mapped.loc[k, "screen"] = val
            ck = (r["recording"], r["fix_id"], val)
            if ck in cands.index:
                c = cands.loc[ck]
                mapped.loc[k, ["ref_x", "ref_y"]] = [c["ref_x"], c["ref_y"]]
                mapped.loc[k, "status"] = "mapped" if bool(c["inside"]) else "offscreen"
            else:
                mapped.loc[k, ["ref_x", "ref_y"]] = [np.nan, np.nan]
                mapped.loc[k, "status"] = "no_geometry"
        mapped.loc[k, "needs_review"] = False
        mapped.loc[k, "review_reason"] = f"manually reviewed: {val}"
        if val.lower() != "ok":                      # 'ok' keeps the automatic result; anything else is a hand decision
            mapped.loc[k, "mapping_source"] = "manual"
        n += 1
    mapped = mapped.reset_index()
    atomic_csv(mapped, out_dir / "mapped_fixations.csv")
    print(f"Applied {n} review decisions. Backup: mapped_fixations.before_review*.csv")
    return mapped
