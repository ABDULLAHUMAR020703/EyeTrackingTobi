"""End-to-end mapping of fixations onto reference screenshots.

Per recording:
  1. SIFT matching on the middle frame of every fixation (+ extra frames for weak ones)
  2. choose one screen per fixation (Viterbi temporal smoothing)
  3. re-check fixations around screen changes (did the screen change during the fixation?)
  4. re-match hard fixations with SuperPoint + LightGlue (if installed), choose again
  5. confidence score per fixation; anything uncertain goes to the review queue
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

from . import checkpoint
from .gaze_io import load_fixations
from .matcher import Candidate, SiftMatcher, make_lightglue
from .references import load_references
from .safeio import atomic_csv, carry_over_manual, print_restore_summary
from .review import write_review
from .temporal import viterbi
from .verify import twin_check
from .video import FrameSource


def run(cfg: dict, keep_manual: bool = True, fresh: bool = False, only: list | None = None) -> pd.DataFrame:
    out_dir = Path(cfg["output_dir"])
    names_all = [r["name"] for r in cfg["recordings"]]
    if only is not None:
        bad = [n for n in only if n not in names_all]
        if bad:
            raise ValueError(f"Unknown recording(s) for --only: {', '.join(bad)}. Available: {', '.join(names_all)}")
        if not (out_dir / "mapped_fixations.csv").exists():
            print("Note: there is no earlier mapping yet, so the other recordings will be missing from the results until you run them.")
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"Loading screenshots from {cfg['references_dir']} ...")
    refs = load_references(cfg["references_dir"], cfg["matching"])
    print(f"  {len(refs)} screens: {', '.join(r.name for r in refs)}")
    sift = SiftMatcher(refs, cfg["matching"])
    lg_opt = cfg["matching"]["lightglue"]
    lg = None
    if lg_opt is True or str(lg_opt).lower() == "true":
        from .matcher import LightGlueMatcher

        lg = LightGlueMatcher(refs, cfg["matching"])  # fail loudly if explicitly requested
    elif str(lg_opt).lower() == "auto":
        lg = make_lightglue(refs, cfg["matching"])

    rows, cands, skipped, not_selected = [], [], {}, []
    scr_hash, code = checkpoint.screens_hash(cfg["references_dir"]), checkpoint.code_hash()
    for rec in cfg["recordings"]:
        if only is not None and rec["name"] not in only:
            not_selected.append(rec["name"])                  # --only: leave this recording's earlier result exactly as it is
            continue
        missing = [f"{k} file not found: {rec[k]}" for k in ("video", "gaze") if not Path(rec[k]).exists()]
        if missing:
            skipped[rec["name"]] = "; ".join(missing)
            print(f"\nWARNING: recording '{rec['name']}' skipped - {skipped[rec['name']]}")
            continue
        try:
            fp = checkpoint.fingerprint(rec, cfg, scr_hash, code, lg is not None)
            got, why = (None, "--fresh") if fresh else checkpoint.load(out_dir, rec["name"], fp)
            if got:
                r, c, when = got
                print(f"\nRecording '{rec['name']}': {len(r)} fixations - reused the result saved {when} (nothing it depends on has changed)")
            else:
                if why not in ("no checkpoint", "--fresh"):
                    print(f"\nRecording '{rec['name']}': saved result not reused ({why}); mapping it again.")
                r, c = process_recording(rec, refs, sift, lg, cfg)
                if len(r):
                    checkpoint.save(out_dir, rec["name"], fp, r, c)
        except (OSError, ValueError) as e:                    # unreadable video / export, or no rows for this recording: skip it, keep going
            skipped[rec["name"]] = str(e)
            print(f"\nWARNING: recording '{rec['name']}' skipped - {e}")
            continue
        if not len(r):
            skipped[rec["name"]] = "no fixations"
            print(f"\nWARNING: recording '{rec['name']}' has no fixations; skipped.")
            continue
        rows.append(r)
        cands.append(c)
    if not rows:
        raise RuntimeError("No recording could be processed: " + "; ".join(f"'{k}': {v}" for k, v in skipped.items()))
    mapped = pd.concat(rows, ignore_index=True)
    candidates = pd.concat(cands, ignore_index=True)
    if skipped or not_selected:                               # never lose earlier results of a recording that was not (re)processed now
        mapped, candidates, kept = _keep_previous(out_dir, mapped, candidates, set(skipped) | set(not_selected))
        rank = {n: i for i, n in enumerate(names_all)}
        mapped = mapped.assign(_r=mapped["recording"].map(lambda r: rank.get(str(r), 10**6))).sort_values("_r", kind="stable").drop(columns="_r").reset_index(drop=True)
        candidates = candidates.assign(_r=candidates["recording"].map(lambda r: rank.get(str(r), 10**6))).sort_values("_r", kind="stable").drop(columns="_r").reset_index(drop=True)
        for name in kept:
            print(f"  '{name}': its previous mapping was kept as it was.")
        if not_selected:
            print(f"{len(not_selected)} recording(s) left as they were (--only): {', '.join(not_selected)}")
        if skipped:
            print(f"{len(skipped)} recording(s) were not re-mapped this time: {', '.join(skipped)}")
    mapped, summary = carry_over_manual(out_dir / "mapped_fixations.csv", mapped, keep_manual)
    print_restore_summary(summary, keep_manual)
    atomic_csv(mapped, out_dir / "mapped_fixations.csv")
    candidates.to_csv(out_dir / "candidates.csv", index=False)
    write_review(mapped, cfg, refs)

    print("\nResult:")
    print(mapped.groupby(["recording", "status"]).size().unstack(fill_value=0).to_string())
    print(f"Fixations flagged for review: {int(mapped['needs_review'].sum())} of {len(mapped)} (see review.csv)")
    print(f"Done in {time.time() - t0:.0f} s. Output: {out_dir}")
    return mapped


def _decide(best, R, names, tcfg, min_inliers_visible=20):
    F = len(best)
    scores = np.zeros((F, R))
    max_inl = np.zeros(F)
    for i in range(F):
        for ri, cd in best[i].items():
            scores[i, ri] = cd.score
            max_inl[i] = max(max_inl[i], cd.inliers)
    # Many geometrically consistent matches prove that *a* screen is visible, even when it is unclear
    # which of several near-identical screens it is. Then "no screen" must not win.
    visible = max_inl >= min_inliers_visible
    none_emit = np.where(visible, 0.0, tcfg["none_score"])
    raw = np.where(visible | (scores.max(axis=1) >= tcfg["none_score"]), scores.argmax(axis=1), R) if F and R else np.full(F, R)
    states = viterbi(scores, names, tcfg, none_emit) if tcfg["enabled"] and F else raw
    return scores, raw, states


def _keep_previous(out_dir: Path, mapped: pd.DataFrame, candidates: pd.DataFrame, names: set):
    """Rows of recordings that could not be processed now are carried over unchanged from the previous run, if there was one."""
    kept = []
    mf, cf = out_dir / "mapped_fixations.csv", out_dir / "candidates.csv"
    if mf.exists():
        old = pd.read_csv(mf, keep_default_na=False, na_values=[""])
        keep = old[old["recording"].astype(str).isin(names)]
        if len(keep):
            kept = sorted(set(keep["recording"].astype(str)))
            mapped = pd.concat([mapped, keep], ignore_index=True)
            if cf.exists():
                oc = pd.read_csv(cf)
                candidates = pd.concat([candidates, oc[oc["recording"].astype(str).isin(names)]], ignore_index=True)
    return mapped, candidates, kept


def process_recording(rec: dict, refs, sift: SiftMatcher, lg, cfg: dict):
    mcfg, rcfg, tcfg = cfg["matching"], cfg["review"], cfg["temporal"]
    names = [r.name for r in refs]
    fix = load_fixations(rec["gaze"], cfg["gaze"], rec["recording_filter"], rec["participant_filter"])
    fix["start_ms"] += rec["time_offset_ms"]
    fix["end_ms"] += rec["time_offset_ms"]
    F, R = len(fix), len(refs)
    print(f"\nRecording '{rec['name']}': {F} fixations")
    src = FrameSource(rec["video"])
    gaze = fix[["x", "y"]].to_numpy(float)
    best: list[dict] = [dict() for _ in range(F)]

    def frames(fix_ids, frac, label):
        sub = fix.iloc[fix_ids]
        times = (sub["start_ms"] + frac * sub["duration_ms"]).tolist()
        for k, frame in tqdm(src.frames_at(times), total=len(times), desc=f"  {label}", unit="fix"):
            yield fix_ids[k], frame

    def sift_pass(fix_ids, frac, label):
        prev: list[int] = []
        for fi, frame in frames(fix_ids, frac, label):
            found = sift.match(frame, tuple(gaze[fi]), prev)
            for ri, cd in found.items():
                if ri not in best[fi] or cd.score > best[fi][ri].score:
                    best[fi][ri] = cd
            if found:
                prev = [max(found, key=lambda i: found[i].score)]

    def weak(i):
        return not best[i] or max(c.inliers for c in best[i].values()) < rcfg["min_inliers"]

    # 1) SIFT on all fixations
    sift_pass(list(range(F)), 0.5, "matching")
    for frac in mcfg["extra_samples"]:
        ids = [i for i in range(F) if weak(i)]
        if ids:
            sift_pass(ids, frac, f"retry weak @{frac:.0%}")

    # 2) choose screens
    scores, raw, states = _decide(best, R, names, tcfg, rcfg["min_inliers"])

    # 2b) twin check: near-identical screens are told apart by comparing pixels where they differ
    twin: dict[int, tuple[int, float]] = {}
    if rcfg.get("twin_check", True):
        todo = {}
        for i in range(F):
            s = int(states[i])
            if s < R and s in best[i] and best[i][s].H is not None:
                rivals = {r for r, cd in best[i].items() if r != s and cd.H is not None
                          and refs[r].image.shape == refs[s].image.shape and best[i][s].unique - cd.unique < 6}
                rivals |= refs[s].lookalikes  # always compare against known look-alikes, matched or not
                if rivals:
                    todo[i] = (s, sorted(rivals))
        if todo:
            ids = list(todo)
            for fi, frame in frames(ids, 0.5, "twin-screen check"):
                s, rivals = todo[fi]
                cands = dict(best[fi])
                for r in rivals:
                    if r not in cands:  # same layout -> the chosen screen's alignment applies to its twin
                        c0 = best[fi][s]
                        cands[r] = Candidate(0.0, 0, 0, c0.ref_x, c0.ref_y, c0.inside, c0.method + "+twin", c0.H)
                win, margin = twin_check(frame, s, rivals, cands, refs, tuple(gaze[fi]), mcfg["mask_gaze_radius"])
                if win is not None:
                    twin[fi] = (win, margin)
                    if win not in best[fi]:
                        best[fi][win] = cands[win]
                    best[fi][win].score += rcfg.get("twin_bonus", 20.0)
            scores, raw, states = _decide(best, R, names, tcfg, rcfg["min_inliers"])

    # 3) screen changes during a fixation
    changed = {}
    if rcfg["check_transitions"] and F > 1:
        boundary = [i for i in range(F) if (i > 0 and states[i] != states[i - 1]) or (i < F - 1 and states[i] != states[i + 1])]
        for frac in (0.1, 0.9):
            if not boundary:
                break
            for fi, frame in frames(boundary, frac, f"screen-change check @{frac:.0%}"):
                s = int(states[fi])
                found = sift.match(frame, tuple(gaze[fi]), [s] if s < R else [])
                if not found:
                    continue
                top = max(found, key=lambda r: found[r].score)
                own = found[s].score if s in found else 0.0
                if top != s and found[top].score >= tcfg["none_score"] and found[top].score > 1.3 * own:
                    changed[fi] = names[top]

    # 4) deep-learning re-check of hard fixations
    conf, _ = _confidence(best, scores, raw, states, R, rcfg, twin, refs)
    if lg is not None:
        hard = [i for i in range(F) if conf[i] < rcfg["min_confidence"] or weak(i)]
        if hard:
            lg_best: dict[int, dict] = {}
            for frac in (0.5, 0.25, 0.75):
                for fi, frame in frames(hard, frac, f"LightGlue re-check @{frac:.0%}"):
                    cand = set(np.argsort(-scores[fi])[:5].tolist())
                    for j in (fi - 1, fi, fi + 1):
                        if 0 <= j < F and states[j] < R:
                            cand.add(int(states[j]))
                    found = lg.match(frame, tuple(gaze[fi]), sorted(cand))
                    d = lg_best.setdefault(fi, {})
                    for ri, cd in found.items():
                        if ri not in d or cd.score > d[ri].score:
                            d[ri] = cd
            for fi, d in lg_best.items():
                if d:  # keep one scale (LightGlue) within a fixation
                    best[fi] = d
            scores, raw, states = _decide(best, R, names, tcfg, rcfg["min_inliers"])
            conf, _ = _confidence(best, scores, raw, states, R, rcfg, twin, refs)
    conf, parts = _confidence(best, scores, raw, states, R, rcfg, twin, refs)

    # 5) rescue: align screenshots directly to frames that feature matching could not handle
    tracked = {}
    if cfg["tracking"]["enabled"]:
        tracked = _track_rescue(fix, best, states, conf, refs, gaze, frames, cfg)
        for i, (s, cd, tconf, ru) in tracked.items():
            states[i] = raw[i] = s
            best[i][s] = cd
            conf[i] = tconf
            parts[i] = dict(ru=ru, few=False, close=tconf < rcfg["min_confidence"])
            changed.pop(i, None)
    src.close()

    # 6) rows
    out_rows, cand_rows = [], []
    for i in range(F):
        f = fix.iloc[i]
        s = int(states[i])
        for ri, cd in best[i].items():
            cand_rows.append(dict(recording=rec["name"], fix_id=int(f["fix_id"]), screen=names[ri], score=round(cd.score, 2),
                                  inliers=cd.inliers, unique=cd.unique, ref_x=cd.ref_x, ref_y=cd.ref_y, inside=cd.inside, method=cd.method))
        reasons = []
        screen, rx, ry, score, inl, method = "", np.nan, np.nan, 0.0, 0, ""
        if s == R:
            status = "no_screen"
        else:
            screen = names[s]
            cd = best[i].get(s)
            if cd is None:
                status = "no_geometry"
                reasons.append("screen inferred from neighbouring fixations, no match in this frame")
            else:
                rx, ry, score, inl, method = cd.ref_x, cd.ref_y, cd.score, cd.inliers, cd.method
                status = "mapped" if cd.inside else "offscreen"
        p = parts[i]
        if s < R and p["few"]:
            reasons.append(f"few matches ({inl})")
        if s < R and p["close"] and p["ru"] >= 0:
            reasons.append(f"close call vs '{names[p['ru']]}'")
        elif s < R and p["close"] and i in tracked:
            reasons.append("recovered by tracking, but not certain")
        if raw[i] != s:
            was = names[raw[i]] if raw[i] < R else "no screen"
            reasons.append(f"changed by temporal smoothing (frame alone said '{was}')")
        if i in changed:
            reasons.append(f"screen changed during fixation (also saw '{changed[i]}')")
        if conf[i] < rcfg["min_confidence"] and not reasons:
            reasons.append("low confidence")
        ru = p["ru"]
        out_rows.append(dict(
            recording=rec["name"], participant=rec["participant"], fix_id=int(f["fix_id"]),
            start_ms=float(f["start_ms"]), duration_ms=float(f["duration_ms"]),
            gaze_x=float(f["x"]), gaze_y=float(f["y"]),
            screen=screen, ref_x=rx, ref_y=ry, status=status, confidence=round(float(conf[i]), 3),
            score=round(score, 2), inliers=inl, method=method,
            runner_up=names[ru] if ru >= 0 else "", runner_up_score=round(float(scores[i, ru]) if ru >= 0 else 0.0, 2),
            needs_review=bool(reasons), review_reason="; ".join(reasons),
        ))
    return pd.DataFrame(out_rows), pd.DataFrame(cand_rows)


def _confidence(best, scores, raw, states, R, rcfg, twin, refs):
    """0..1 confidence = identity certainty x geometry certainty.

    identity: how many more *screen-specific* features the chosen screen matched than the
    best alternative (shared headers/nav bars don't count). geometry: total inliers.
    """
    F = len(best)
    conf = np.zeros(F)
    parts = []
    for i in range(F):
        s = int(states[i])
        other = scores[i].copy()
        if s < R:
            other[s] = 0
        ru = int(other.argmax()) if R and other.max() > 0 else -1
        p = dict(ru=ru, few=False, close=False)
        if s == R:
            top = scores[i].max() if R else 0.0
            conf[i] = float(np.clip(1 - top / max(rcfg.get("none_score_ref", 24.0), 1e-6), 0, 1))
        else:
            cd = best[i].get(s)
            if cd is None:
                conf[i] = 0.0
            else:
                ru_unique = best[i][ru].unique if ru in best[i] else 0
                lead = cd.unique - ru_unique
                if ru < 0 and not (refs and refs[s].lookalikes):
                    id_conf = 1.0  # nothing else matched and the screen has no look-alikes
                else:  # a screen must show its own distinctive features to be trusted
                    id_conf = 1 - np.exp(-max(lead, 0) / 4.0)
                if twin and i in twin and twin[i][0] == s:  # pixel check confirmed this screen over its look-alikes
                    id_conf = max(id_conf, 1 - np.exp(-twin[i][1] / 0.08))
                geo_conf = 1 - np.exp(-cd.inliers / 15.0)
                conf[i] = id_conf * geo_conf
                p["few"] = cd.inliers < rcfg["min_inliers"]
                p["close"] = id_conf < 0.6
            if raw[i] != s:
                conf[i] *= 0.5
        parts.append(p)
    return conf, parts


def _track_rescue(fix, best, states, conf, refs, gaze, frames, cfg, only=None):
    """Fixations without trustworthy geometry are aligned starting from the nearest confident neighbour.

    Returns {fixation: (screen, Candidate, confidence, runner_up)} for the ones that pass all checks."""
    from .track import ecc_align

    tc, rcfg, mcfg = cfg["tracking"], cfg["review"], cfg["matching"]
    F, R = len(fix), len(refs)
    start = fix["start_ms"].to_numpy(float)
    end = fix["end_ms"].to_numpy(float)

    def solid(i):
        s = int(states[i])
        cd = best[i].get(s) if s < R else None
        return cd is not None and cd.H is not None and conf[i] >= rcfg["min_confidence"] and cd.inliers >= rcfg["min_inliers"]

    anchors = np.array([solid(i) for i in range(F)])
    todo = {}
    for i in range(F):
        if anchors[i] or (only is not None and i not in only):
            continue
        inits = []  # (screen, H0, time gap)
        for step in (-1, 1):
            j = i + step
            while 0 <= j < F and not anchors[j]:
                j += step
            if not 0 <= j < F:
                continue
            gap = start[i] - end[j] if step < 0 else start[j] - end[i]
            if gap > tc["max_gap_ms"]:
                continue
            sj = int(states[j])
            inits.append((sj, best[j][sj].H, gap))
            for lk in refs[sj].lookalikes:  # same layout: same alignment is a valid start
                inits.append((lk, best[j][sj].H, gap))
        for r, cd in best[i].items():  # the frame's own (weak) matches are good starting points too
            if cd.H is not None:
                inits.append((r, cd.H, 0.0))
        if inits:
            todo[i] = inits
    if not todo:
        return {}
    out = {}
    ids = sorted(todo)
    pending = {i: {} for i in ids}  # fixation -> {screen: (cc, H)}
    for frac in tc["samples"]:
        ids = [i for i in ids if i not in out]
        if not ids:
            break
        for fi, frame in frames(ids, frac, f"tracking rescue @{frac:.0%}"):
            if frame is None:
                continue
            res = pending[fi]
            for r, H0, _ in todo[fi]:
                H, cc = ecc_align(frame, refs[r].image, H0, tuple(gaze[fi]), mcfg["mask_gaze_radius"], tc["work_height"], mcfg["min_screen_area_px"])
                if H is not None and cc > res.get(r, (0.0, None))[0]:
                    res[r] = (cc, H)
            got = _track_decide(fi, res, todo[fi], refs, frame, gaze, mcfg, tc, rcfg)
            if got is not None:
                out[fi] = got
    print(f"  tracking rescue: {len(out)} of {len(todo)} unmapped/uncertain fixations recovered")
    return out


def _track_decide(fi, res, inits, refs, frame, gaze, mcfg, tc, rcfg):
    import cv2

    if not res:
        return None
    order = sorted(res, key=lambda r: -res[r][0])
    s = order[0]
    cc, H = res[s]
    if cc < tc["min_correlation"]:
        return None
    second = res[order[1]][0] if len(order) > 1 else 0.0
    ru = order[1] if len(order) > 1 else -1
    # identity: the best screen must clearly out-correlate every other candidate ...
    margin = cc - second
    id_conf = 1 - np.exp(-max(margin, 0) / tc["margin_scale"]) if len(order) > 1 else 0.9
    # ... and look-alikes (same layout, small differences) are settled by the pixel check
    rivals = sorted(r for r in res if r != s and r in refs[s].lookalikes)
    if rivals:
        cands = {r: Candidate(0.0, 0, 0, 0, 0, True, "tracked", res[r][1]) for r in [s] + rivals}
        win, tm = twin_check(frame, s, rivals, cands, refs, tuple(gaze[fi]), mcfg["mask_gaze_radius"])
        if win is None or win != s:
            return None  # alignment and pixel check disagree: leave it unmapped rather than guess
        id_conf = max(id_conf, 1 - np.exp(-tm / 0.08))
    # a screen nobody nearby was on needs a much clearer win
    near = {r for r, _, g in inits if g > 0}
    if s not in near and margin < 2 * tc["margin_scale"]:
        return None
    geo_conf = float(np.clip((cc - tc["min_correlation"]) / (1 - tc["min_correlation"]) * 1.5 + 0.3, 0, 1))
    tconf = float(id_conf * geo_conf)
    try:
        p = cv2.perspectiveTransform(np.float32([[gaze[fi]]]), np.linalg.inv(H))[0, 0]
    except (cv2.error, np.linalg.LinAlgError):
        return None
    w, h = refs[s].w, refs[s].h
    mx, my = mcfg["inside_margin_frac"] * w, mcfg["inside_margin_frac"] * h
    inside = bool(-mx <= p[0] <= w + mx and -my <= p[1] <= h + my)
    cd = Candidate(round(cc * 40, 2), 0, 0, float(p[0]), float(p[1]), inside, "tracked", H)
    return s, cd, tconf, ru
