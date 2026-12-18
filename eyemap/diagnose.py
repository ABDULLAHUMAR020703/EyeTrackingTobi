"""Explain where fixations went and why a screen has little or no data. Prints numbers only (no images),
so the output is safe to share."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

from .references import IMG_EXT, imread


def _reason_kind(r: str) -> str:
    r = str(r)
    if not r:
        return ""
    for key, label in [("few matches", "few matches"), ("close call", "look-alike screens"),
                       ("temporal smoothing", "frame disagreed with neighbours"), ("screen changed", "screen changed mid-fixation"),
                       ("inferred from neighbouring", "screen known, position not"), ("tracking", "tracking not certain"),
                       ("low confidence", "low confidence"), ("manually", "reviewed")]:
        if key in r:
            return label
    return "other"


def diagnose(cfg: dict) -> None:
    out = Path(cfg["output_dir"])
    mf = out / "mapped_fixations.csv"
    if not mf.exists():
        print(f"No {mf} yet - run 'eyemap run' first.")
        return
    df = pd.read_csv(mf, keep_default_na=False, na_values=[""])
    flagged = df["needs_review"].astype(str).str.lower().eq("true")
    used = df["status"].eq("mapped") & ~flagged
    tracked = df["method"].astype(str).str.contains("tracked")

    print("\n=== Where the fixations went (per recording) ===")
    rows = []
    for rec, g in df.groupby("recording", sort=False):
        f = flagged[g.index]
        rows.append(dict(
            recording=rec, fixations=len(g),
            used_in_visuals=int(used[g.index].sum()),
            used_pct=round(100 * used[g.index].mean(), 1),
            recovered_by_tracking=int((tracked[g.index] & used[g.index]).sum()),
            flagged_for_review=int(f.sum()),
            looked_off_screen=int((g["status"] == "offscreen").sum()),
            no_screen_found=int((g["status"] == "no_screen").sum()),
            screen_known_no_position=int((g["status"] == "no_geometry").sum()),
        ))
    t = pd.DataFrame(rows)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(t.to_string(index=False))
    tot = len(df)
    print(f"\nAll recordings: {int(used.sum())} of {tot} fixations used in visuals ({100 * used.mean():.1f}%).")
    print("  no_screen_found  = phone not in view / looking elsewhere, OR the screen could not be recognised")
    print("  looked_off_screen = phone recognised, but the gaze was beside it (bezel, hand, table)")

    kinds = df.loc[flagged, "review_reason"].map(_reason_kind).value_counts()
    if len(kinds):
        print("\n=== Why fixations were flagged for review ===")
        for k, n in kinds.items():
            print(f"  {n:6d}  {k}")

    print("\n=== Per screen ===")
    from .equate import all_grabbed

    hidden = all_grabbed(cfg)
    shots = sorted(p for p in Path(cfg["references_dir"]).iterdir() if p.suffix.lower() in IMG_EXT and p.stem not in hidden)
    cands = out / "candidates.csv"
    cdf = pd.read_csv(cands) if cands.exists() else None
    min_inl = cfg["review"]["min_inliers"]
    srows = []
    for p in shots:
        img = imread(p)
        name = p.stem
        g = df[df["screen"] == name]
        row = dict(screen=name, size=f"{img.shape[1]}x{img.shape[0]}", chosen=len(g), used=int(used[g.index].sum()),
                   flagged=int(flagged[g.index].sum()))
        if cdf is not None:
            c = cdf[cdf["screen"] == name]
            row["strong_matches_anywhere"] = int((c["inliers"] >= min_inl).sum())
            # how often it was the runner-up of a fixation given to another screen
            row["was_runner_up"] = int((df["runner_up"] == name).sum())
        srows.append(row)
    s = pd.DataFrame(srows)
    with pd.option_context("display.width", 220, "display.max_columns", 30):
        print(s.to_string(index=False))

    print("\n=== Hints ===")
    hints = 0
    for _, r in s.iterrows():
        if r["used"] == 0:
            hints += 1
            if r.get("strong_matches_anywhere", 0) == 0:
                print(f"- {r['screen']}: never recognised in any video. Check that this screenshot is what the phone really "
                      f"showed (same design version, language, light/dark mode, same scroll position/top of the page). "
                      f"If participants never opened it, this is expected.")
            elif r.get("was_runner_up", 0) > 0:
                print(f"- {r['screen']}: recognised but always lost to a similar screen ({int(r['was_runner_up'])} times runner-up). "
                      f"Review those fixations in review.csv, or add temporal.transitions to the config.")
            else:
                print(f"- {r['screen']}: recognised sometimes, but never confidently. Review it in review.csv.")
    if used.mean() < 0.5:
        hints += 1
        print("- Under half of all fixations are used. Common reasons: the phone is small in the video, heavy motion blur, "
              "or screenshots that differ from what was on screen. Send this output for tuning advice.")
    if kinds.get("look-alike screens", 0) > 0.1 * tot:
        hints += 1
        print("- Many 'look-alike screens' flags: screens that differ only in small details. Reviewing a few in review.csv "
              "and adding temporal.transitions (which screen can follow which) helps most.")
    if not hints:
        print("- Nothing unusual.")
