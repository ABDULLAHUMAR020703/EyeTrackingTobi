"""`eyemap recover`: look at the hand decisions that a re-run could not put back (manual_unrestored.csv) and, only where a
fixation with the same recording, start time and gaze position exists in the current mapping, offer to apply them.

Nothing is ever applied to a fixation that merely has the same id or is "close": that is the whole point.
  eyemap recover config.yaml            report + write recovered_corrections.csv (nothing changes)
  eyemap recover config.yaml --apply    apply the compatible ones (same validation, backup and atomic write as apply-fix)
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from .fix import apply_corrections, reference_images, read_mapped
from .safeio import GAZE_TOL_PX, LEDGER, START_TOL_MS, _num, atomic_csv, manual_rows

OUT_CSV = "recovered_corrections.csv"
OUT_REPORT = "manual_recovery_report.csv"


def _decision(r):
    """(screen, x, y) in the format corrections.csv understands, or None if the old decision cannot be expressed there."""
    status, screen = str(r.get("status", "")), str(r.get("screen", "") if not pd.isna(r.get("screen", "")) else "")
    if status == "no_screen" and not screen:
        return "none", None, None
    x, y = _num(r.get("ref_x")), _num(r.get("ref_y"))
    if status == "mapped" and screen and np.isfinite(x) and np.isfinite(y):
        return screen, x, y
    return None


def recover(cfg: dict, apply: bool = False) -> dict:
    out = Path(cfg["output_dir"])
    led_path, mf = out / LEDGER, out / "mapped_fixations.csv"
    if not led_path.exists():
        print(f"Nothing to recover: no {LEDGER} (every hand decision was restored, or there never were any).")
        return dict(compatible=0, applied=0)
    if not mf.exists():
        print(f"No {mf} yet - run 'eyemap run' first.")
        return dict(compatible=0, applied=0)
    led = pd.read_csv(led_path, keep_default_na=False, na_values=[""])
    if not len(led):
        print(f"Nothing to recover: {LEDGER} is empty.")
        return dict(compatible=0, applied=0)
    mapped = read_mapped(mf)
    screens = set(reference_images(cfg))
    manual = manual_rows(mapped)
    rows, comp, done = [], [], []                  # done: ledger row numbers that are safe to drop once their decision is in the mapping
    for li, r in led.iterrows():
        rec, fid = str(r["recording"]), int(r["fix_id"])
        st, gx, gy = _num(r.get("start_ms")), _num(r.get("gaze_x")), _num(r.get("gaze_y"))
        sub = mapped[mapped["recording"].astype(str) == rec]
        hit = sub[(sub["start_ms"].sub(st).abs() <= START_TOL_MS) & (sub["gaze_x"].sub(gx).abs() <= GAZE_TOL_PX) & (sub["gaze_y"].sub(gy).abs() <= GAZE_TOL_PX)]
        rep = dict(recording=rec, old_fix_id=fid, new_fix_id=None, outcome="", reason="", was=r.get("outcome"), _li=li)
        dec = _decision(r)
        if len(hit) > 1:
            rep.update(outcome="ambiguous", reason=f"{len(hit)} fixations match (ids {', '.join(map(str, hit['fix_id'].astype(int)))})")
        elif len(hit) == 0:
            near = sub.iloc[(sub["start_ms"] - st).abs().argsort()[:3]] if len(sub) else sub
            rep.update(outcome="no_match", reason="no fixation with this start time and position now; nearest: " + (
                "; ".join(f"#{int(n.fix_id)} start {abs(n.start_ms - st):.0f} ms away, gaze {max(abs(n.gaze_x - gx), abs(n.gaze_y - gy)):.1f} px away"
                          for n in near.itertuples()) or "none"))
        else:
            t = hit.iloc[0]
            rep["new_fix_id"] = int(t["fix_id"])
            if bool(manual[hit.index[0]]):
                rep.update(outcome="already_decided", reason="the new fixation already carries a hand decision")
                done.append(li)
            elif dec is None:
                rep.update(outcome="not_expressible", reason="the old decision (e.g. off-screen / no geometry) cannot be written to corrections.csv; use `eyemap fix`")
            elif dec[0] != "none" and dec[0] not in screens:
                rep.update(outcome="screen_missing", reason=f"screen '{dec[0]}' is no longer in the screenshots folder")
            else:
                rep.update(outcome="compatible", reason="same recording, start time and gaze position")
                comp.append(dict(recording=rec, fix_id=int(t["fix_id"]), screen=dec[0],
                                 ref_x="" if dec[1] is None else dec[1], ref_y="" if dec[2] is None else dec[2], start_ms=float(t["start_ms"]), _li=li))
        rows.append(rep)
    # several ledger decisions for one new fixation: a conflict, never resolved automatically
    by_target = {}
    for c in comp:
        by_target.setdefault((c["recording"], c["fix_id"]), []).append(c)
    clash = {id(c) for cs in by_target.values() if len(cs) > 1 for c in cs}
    if clash:
        bad_li = {c["_li"] for c in comp if id(c) in clash}
        for rep in rows:
            if rep["_li"] in bad_li:
                rep.update(outcome="ambiguous", reason="several saved decisions compete for the same fixation; decide with `eyemap fix`")
        comp = [c for c in comp if id(c) not in clash]
    report = pd.DataFrame(rows).drop(columns="_li")
    atomic_csv(report, out / OUT_REPORT)
    corr = pd.DataFrame(comp, columns=["recording", "fix_id", "screen", "ref_x", "ref_y", "start_ms"])
    atomic_csv(corr, out / OUT_CSV)
    counts = report["outcome"].value_counts().to_dict() if len(report) else {}
    print(f"{len(led)} hand decision(s) were not restored by earlier re-runs:")
    for k in ("compatible", "already_decided", "ambiguous", "no_match", "screen_missing", "not_expressible"):
        if counts.get(k):
            print(f"  {k}: {counts[k]}")
    for rep in rows:
        if rep["outcome"] not in ("compatible", "already_decided"):
            print(f"      {rep['recording']} #{rep['old_fix_id']}: {rep['outcome']} - {rep['reason']}")
    print(f"Report: {out / OUT_REPORT}")
    res = dict(compatible=len(comp), applied=0)
    if not apply:
        if comp:
            print(f"{len(comp)} can be re-applied. Check {out / OUT_CSV}, then run again with --apply "
                  f"(or: eyemap apply-fix <config> --corrections {out / OUT_CSV}).")
        return res
    if comp:                                                           # all-or-nothing; raises before anything is changed if a row is bad
        res["applied"] = apply_corrections(cfg, out / OUT_CSV)["applied"]
    drop = set(done) | {c["_li"] for c in comp}                       # only reached once the mapping really holds those decisions
    if drop:
        keep = led.drop(index=sorted(drop)).reset_index(drop=True)
        atomic_csv(keep, led_path)
        print(f"{len(drop)} decision(s) removed from {LEDGER}; {len(keep)} remain.")
    return res
