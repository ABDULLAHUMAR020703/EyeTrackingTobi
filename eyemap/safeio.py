"""Safe file handling for mapped_fixations.csv: atomic writes, never-overwritten backups, keeping hand decisions."""
from __future__ import annotations

import os
import re
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd

def safe_name(s) -> str:
    """A string usable inside a file name on every OS (Windows forbids  \\ / : * ? " < > |  in names)."""
    return re.sub(r"[^\w\-.]+", "_", str(s)).strip("._") or "_"


MANUAL = "manually"   # review_reason prefix of every hand-made decision (remap / diagnose / run rely on it)
_CARRY = ["screen", "ref_x", "ref_y", "status", "needs_review", "review_reason", "mapping_source"]


def atomic_csv(df: pd.DataFrame, path) -> None:
    """Write to a temp file in the same folder, flush to disk, then replace: a crash never leaves a half-written CSV."""
    path = Path(path)
    tmp = path.with_name(path.name + ".tmp")
    try:
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            df.to_csv(f, index=False)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except PermissionError:
        tmp.unlink(missing_ok=True)
        raise PermissionError(f"Cannot write {path.name}: close it in Excel (or any other program that has it open) and try again.")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def backup_file(path, tag: str) -> Path:
    """Copy path to <stem>.<tag>.csv; an existing backup is never overwritten (a timestamp is added instead)."""
    path = Path(path)
    dst = path.with_name(f"{path.stem}.{tag}.csv")
    stamp, k = time.strftime("%Y%m%d_%H%M%S"), 0
    while dst.exists():
        dst = path.with_name(f"{path.stem}.{tag}_{stamp}{'' if not k else '_' + str(k)}.csv")
        k += 1
    shutil.copy2(path, dst)
    return dst


def manual_rows(df: pd.DataFrame) -> pd.Series:
    if "review_reason" not in df.columns:
        return pd.Series(False, index=df.index)
    rr = df["review_reason"]
    return rr.astype(object).where(rr.notna(), "").astype(str).str.startswith(MANUAL)


# --- identity of a fixation -------------------------------------------------------------------------------
# fix_id is only a position in the start-time-sorted list (gaze_io.load_fixations: np.arange), so it is stable for identical
# input but shifts if the fixation list changes (other gaze filter, edited export, a dropped row). A fixation is therefore
# identified by (recording, start_ms, gaze_x, gaze_y), which come straight from the source data. The pipeline writes these
# floats unrounded, so a rebuild reproduces them exactly; the tolerances only cover text round trips / unit conversion.
START_TOL_MS = 1.0
GAZE_TOL_PX = 1.0
LEDGER = "manual_unrestored.csv"          # hand decisions that could not be put back; kept until recovered
REPORT = "manual_restore_report.csv"      # outcome of the last re-run, one row per hand decision
_LEDGER_COLS = ["recording", "fix_id", "start_ms", "duration_ms", "gaze_x", "gaze_y", "screen", "ref_x", "ref_y", "status",
                "review_reason", "mapping_source", "outcome", "reason"]


def _num(v, default=np.nan):
    try:
        return float(v)
    except (TypeError, ValueError):
        return default


def _ids(vals, n=10):
    vals = list(vals)
    return ", ".join(vals[:n]) + (f", ... (+{len(vals) - n})" if len(vals) > n else "")


def _write_ledger(out_dir: Path, rows: list) -> None:
    if not rows:
        return
    path = out_dir / LEDGER
    cur = pd.read_csv(path, keep_default_na=False, na_values=[""]) if path.exists() else pd.DataFrame(columns=_LEDGER_COLS)
    add = pd.DataFrame(rows).reindex(columns=_LEDGER_COLS)
    both = pd.concat([cur.reindex(columns=_LEDGER_COLS), add], ignore_index=True)
    # one record per distinct decision: the same decision re-recorded by a later run replaces itself, but two *different*
    # decisions on one fixation (a conflict) are both kept
    f0 = lambda v: f"{_num(v):.0f}" if np.isfinite(_num(v)) else ""
    both["_k"] = both["recording"].astype(str) + "|" + both["fix_id"].map(f0) + "|" + both["start_ms"].map(f0) + "|" + both["gaze_x"].map(f0) + \
        "|" + both["gaze_y"].map(f0) + "|" + both["screen"].fillna("").astype(str) + "|" + both["ref_x"].map(f0) + "|" + both["ref_y"].map(f0)
    both = both.drop_duplicates("_k", keep="last").drop(columns="_k")
    atomic_csv(both, path)


def carry_over_manual(old_path, new: pd.DataFrame, keep: bool = True):
    """Before a full re-run replaces mapped_fixations.csv: back it up if it holds hand decisions, and put those
    decisions back into the new mapping - but only onto the *same* fixation, never onto a doubtful one.

    A decision is restored when exactly one new fixation in the same recording has the same start time and gaze position
    (within START_TOL_MS / GAZE_TOL_PX). The fix_id is not required to be the same (it can shift), but is reported when it did.
    Otherwise the decision is *unmatched* (nothing like it exists any more), *ambiguous* (several candidates, or two decisions
    compete for one fixation) or *rejected* (the id exists but is a different fixation). Those are written to
    manual_unrestored.csv (kept across runs, see `eyemap recover`) and listed in manual_restore_report.csv.

    Returns (new_df, summary) - summary is None when there was nothing to carry over.
    """
    old_path = Path(old_path)
    if not old_path.exists():
        return new, None
    out_dir = old_path.parent
    try:
        old = pd.read_csv(old_path, keep_default_na=False, na_values=[""])
    except Exception:
        return new, dict(total=0, backup=backup_file(old_path, "before_run"), restored=[], unmatched=[], ambiguous=[], rejected=[],
                         note="the previous mapped_fixations.csv could not be read; a copy was kept", report=pd.DataFrame())
    man = old[manual_rows(old)]
    if not len(man):
        return new, None
    backup = backup_file(old_path, "before_run")
    new = new.copy()
    if "mapping_source" not in new.columns:
        new["mapping_source"] = "auto"
    for c in ("screen", "status", "review_reason", "mapping_source"):
        new[c] = new[c].astype(object)

    by_rec = {}
    for rec, grp in new.groupby(new["recording"].astype(str), sort=False):
        by_rec[rec] = (grp.index.to_numpy(), grp["fix_id"].astype(int).to_numpy(), grp["start_ms"].astype(float).to_numpy(),
                       grp["gaze_x"].astype(float).to_numpy(), grp["gaze_y"].astype(float).to_numpy())
    dup_old = man.groupby([man["recording"].astype(str), man["fix_id"].astype(int)]).size()

    verdicts = []                       # one per old manual row
    for _, r in man.iterrows():
        rec, fid = str(r["recording"]), int(r["fix_id"])
        label = f"{rec} #{fid}"
        st, gx, gy = _num(r.get("start_ms")), _num(r.get("gaze_x")), _num(r.get("gaze_y"))
        v = dict(row=r, label=label, rec=rec, fid=fid, target=None, new_id=None, outcome="", reason="")
        verdicts.append(v)
        if dup_old.get((rec, fid), 0) > 1:
            v.update(outcome="ambiguous", reason="two hand decisions in the previous mapping share this recording and fix_id")
            continue
        if rec not in by_rec:
            v.update(outcome="unmatched", reason="this recording is not in the new mapping")
            continue
        idx, ids, starts, gxs, gys = by_rec[rec]
        hit = (np.abs(starts - st) <= START_TOL_MS) & (np.abs(gxs - gx) <= GAZE_TOL_PX) & (np.abs(gys - gy) <= GAZE_TOL_PX)
        if hit.sum() == 1:
            k = int(np.flatnonzero(hit)[0])
            v.update(target=int(idx[k]), new_id=int(ids[k]), outcome="restored")
            if int(ids[k]) != fid:
                v["reason"] = f"fixation moved from id {fid} to id {int(ids[k])}"
        elif hit.sum() > 1:
            v.update(outcome="ambiguous", reason=f"{int(hit.sum())} fixations share this start time and gaze position (ids {_ids(map(str, ids[hit]), 5)})")
        else:
            same_id = ids == fid
            if same_id.any():
                k = int(np.flatnonzero(same_id)[0])
                v.update(outcome="rejected", reason=f"id {fid} exists in the new mapping but is a different fixation "
                         f"(start differs by {abs(starts[k] - st):.0f} ms, gaze by {max(abs(gxs[k] - gx), abs(gys[k] - gy)):.1f} px)")
            else:
                near = np.abs(starts - st).min() if len(starts) else np.nan
                v.update(outcome="unmatched", reason=f"no fixation at this start time and position in the new mapping (nearest start is {near:.0f} ms away)")
    # two decisions competing for one new fixation: restore neither
    claims = {}
    for v in verdicts:
        if v["outcome"] == "restored":
            claims.setdefault(v["target"], []).append(v)
    for t, vs in claims.items():
        if len(vs) > 1:
            for v in vs:
                v.update(outcome="ambiguous", target=None, reason=f"{len(vs)} hand decisions compete for the same new fixation ({_ids(x['label'] for x in vs)})")

    ledger, report = [], []
    for v in verdicts:
        r = v["row"]
        if v["outcome"] == "restored" and keep:
            i = v["target"]
            for c in _CARRY:
                val = r[c] if c in old.columns else None
                if c == "mapping_source" and (val is None or pd.isna(val)):
                    val = "manual"
                if c in ("screen", "review_reason", "status") and (val is None or pd.isna(val)):
                    val = ""
                if c == "needs_review":
                    val = False
                new.iat[i, new.columns.get_loc(c)] = val
        else:
            if v["outcome"] == "restored":                      # --discard-manual
                v.update(outcome="discarded", reason="--discard-manual")
            led = {c: r.get(c) for c in _LEDGER_COLS if c in old.columns}
            led.update(outcome=v["outcome"], reason=v["reason"])
            ledger.append(led)
        report.append(dict(recording=v["rec"], old_fix_id=v["fid"], new_fix_id=v["new_id"], outcome=v["outcome"], reason=v["reason"],
                           start_ms=_num(r.get("start_ms")), gaze_x=_num(r.get("gaze_x")), gaze_y=_num(r.get("gaze_y")),
                           screen=r.get("screen"), ref_x=r.get("ref_x"), ref_y=r.get("ref_y")))
    rep = pd.DataFrame(report)
    atomic_csv(rep, out_dir / REPORT)
    _write_ledger(out_dir, ledger)
    pick = lambda o: [v for v in verdicts if v["outcome"] == o]
    summary = dict(total=len(man), backup=backup, report=rep, restored=pick("restored") if keep else [],
                   unmatched=pick("unmatched"), ambiguous=pick("ambiguous"), rejected=pick("rejected"), discarded=pick("discarded"),
                   moved=[v for v in verdicts if v["outcome"] == "restored" and v["reason"]] if keep else [])
    return new, summary


def print_restore_summary(s, keep: bool = True) -> None:
    if s is None:
        return
    if s.get("note"):
        print(f"Warning: {s['note']} ({s['backup'].name}).")
        return
    print(f"\nHand-made decisions in the previous mapping: {s['total']}   (copy kept: {s['backup'].name})")
    print(f"  restored:  {len(s['restored'])}" + (f"  ({len(s['moved'])} under a different fixation id: {_ids(v['label'] + ' -> #' + str(v['new_id']) for v in s['moved'])})" if s["moved"] else ""))
    for key, title in (("unmatched", "unmatched"), ("ambiguous", "ambiguous"), ("rejected", "rejected (incompatible)"), ("discarded", "discarded on request")):
        items = s[key]
        if items:
            print(f"  {title}: {len(items)}")
            for v in items[:10]:
                print(f"      {v['label']}: {v['reason']}")
            if len(items) > 10:
                print(f"      ... and {len(items) - 10} more (see {REPORT})")
    bad = len(s["unmatched"]) + len(s["ambiguous"]) + len(s["rejected"]) + len(s["discarded"])
    print(f"  details: {REPORT}" + (f"   not restored: {LEDGER}   (retry later with: eyemap recover <config>)" if bad else ""))
