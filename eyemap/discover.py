"""Pair scene videos in a folder with the recordings inside one Pro Lab export.

Order of evidence:
  1. explicit pairs from the config        (video file -> participant or recording name)
  2. file name contains the participant name or the recording name
  3. video length == span of that recording's gaze timestamps (only when clear-cut)
Anything unclear is reported, never guessed.
"""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import pandas as pd

from .gaze_io import list_recordings

VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".wmv"}


def _tok(s) -> str:
    return " " + re.sub(r"[^a-z0-9]+", " ", str(s).lower()).strip() + " "


def video_duration_s(path: Path) -> float:
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    cap.release()
    return float(n / fps) if fps > 0 and n > 0 else float("nan")


def match_videos(videos_dir: Path, gaze_path: Path, gaze_cfg: dict, pairs: dict | None = None) -> pd.DataFrame:
    recs = list_recordings(gaze_path, gaze_cfg).reset_index(drop=True)
    vids = sorted(p for p in Path(videos_dir).iterdir() if p.suffix.lower() in VIDEO_EXT)
    if not vids:
        raise FileNotFoundError(f"No videos found in {videos_dir}")
    vdur = {v: video_duration_s(v) for v in vids}
    assigned: dict[Path, tuple[int, str]] = {}
    notes: dict[Path, str] = {}
    used: set[int] = set()
    ambiguous_recs: set[int] = set()

    def find_rec(name):
        t = _tok(name)
        hits = [i for i, r in recs.iterrows() if _tok(r["recording"]) == t or (r["participant"] and _tok(r["participant"]) == t)]
        return hits

    # 1) explicit pairs
    for vname, target in (pairs or {}).items():
        v = next((x for x in vids if x.name.lower() == str(vname).lower()), None)
        if v is None:
            raise ValueError(f"auto.pairs: video '{vname}' not found in {videos_dir}")
        hits = find_rec(target)
        if len(hits) != 1:
            raise ValueError(f"auto.pairs: '{target}' matches {len(hits)} recordings in the export (need exactly 1)")
        assigned[v] = (hits[0], "set in config")
        used.add(hits[0])

    # 2) file name
    for v in vids:
        if v in assigned:
            continue
        stem = _tok(v.stem)
        hits = [i for i, r in recs.iterrows() if i not in used and (
            _tok(r["recording"]) in stem or (r["participant"] and _tok(r["participant"]).strip() and _tok(r["participant"]) in stem))]
        if len(hits) == 1:
            assigned[v] = (hits[0], "file name")
            used.add(hits[0])
        elif len(hits) > 1:
            notes[v] = "file name fits several recordings: " + ", ".join(recs.loc[hits, "recording"])

    # 3) duration
    pool_v = [v for v in vids if v not in assigned and v not in notes and vdur[v] == vdur[v]]
    pool_r = [i for i in recs.index if i not in used]
    while pool_v and pool_r:
        cands = sorted((abs(vdur[v] - recs.at[i, "duration_s"]), v, i) for v in pool_v for i in pool_r)
        d, v, i = cands[0]
        tol = max(2.0, 0.01 * vdur[v])
        if d > tol:
            break
        rivals = [c for c in cands[1:] if (c[1] == v or c[2] == i) and c[0] <= tol and c[0] - d < 1.0]
        if rivals:
            # ambiguous: never guess. Every video and recording involved is left for the user to pair.
            vids_inv = {v} | {c[1] for c in rivals}
            recs_inv = {i} | {c[2] for c in rivals}
            rec_names = ", ".join(sorted(recs.at[j, "recording"] for j in recs_inv))
            for vv in vids_inv:
                notes[vv] = f"same length as other videos/recordings ({rec_names}); rename it or use auto.pairs"
                if vv in pool_v:
                    pool_v.remove(vv)
            ambiguous_recs |= recs_inv
            if any(c[2] == i for c in rivals):
                for j in recs_inv:
                    if j in pool_r:
                        pool_r.remove(j)
            continue
        assigned[v] = (i, "video length")
        used.add(i)
        pool_v.remove(v)
        pool_r.remove(i)

    rows = []
    for v in vids:
        if v in assigned:
            i, how = assigned[v]
            r = recs.loc[i]
            diff = abs(vdur[v] - r["duration_s"])
            warn = ""
            if how != "video length" and diff > max(2.0, 0.01 * vdur[v]):
                warn = f"CHECK: video is {vdur[v]:.0f}s but gaze data spans {r['duration_s']:.0f}s"
            rows.append(dict(video=v.name, recording=r["recording"], participant=r["participant"],
                             video_s=round(vdur[v], 1), gaze_s=round(r["duration_s"], 1), matched_by=how, note=warn))
        else:
            rows.append(dict(video=v.name, recording="", participant="", video_s=round(vdur[v], 1), gaze_s=None,
                             matched_by="NOT MATCHED", note=notes.get(v, "no recording with this name or length")))
    for i, r in recs.iterrows():
        if i not in used:
            amb = i in ambiguous_recs
            rows.append(dict(video="", recording=r["recording"], participant=r["participant"], video_s=None,
                             gaze_s=round(r["duration_s"], 1), matched_by="NOT PAIRED" if amb else "no video yet",
                             note="several videos could be this one - skipped" if amb else "skipped"))
    return pd.DataFrame(rows)


def recordings_from_matches(m: pd.DataFrame, videos_dir: Path, gaze_path: Path) -> list[dict]:
    ok = m[(m["video"] != "") & (m["recording"] != "")]
    # label each recording by participant name when that is unique, else by recording name
    counts = ok["participant"].value_counts()
    recs = []
    for _, r in ok.iterrows():
        label = r["participant"] if r["participant"] and counts.get(r["participant"], 0) == 1 else r["recording"]
        recs.append(dict(name=str(label), participant=str(r["participant"] or label), video=Path(videos_dir) / r["video"],
                         gaze=Path(gaze_path), recording_filter=str(r["recording"]), participant_filter=None, time_offset_ms=0))
    return recs


def print_matches(m: pd.DataFrame) -> None:
    with pd.option_context("display.max_rows", 500, "display.width", 200, "display.max_colwidth", 60):
        print("\nVideo <-> recording pairing:")
        print(m.fillna("").to_string(index=False))
    bad = m[m["matched_by"] == "NOT MATCHED"]
    chk = m[m["note"].astype(str).str.startswith("CHECK")]
    if len(bad):
        print(f"\n{len(bad)} video(s) could not be paired and will be skipped. Rename them to include the participant "
              f"or recording name, or add them under auto.pairs in the config.")
    if len(chk):
        print(f"{len(chk)} pairing(s) have very different lengths - please check them.")
