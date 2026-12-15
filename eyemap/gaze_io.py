"""Load fixations from a Tobii Pro Lab export (or a simple fixation CSV)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

CANDIDATES = {
    "timestamp": ["recording timestamp", "timestamp"],
    "type": ["eye movement type"],
    "index": ["eye movement type index"],
    "duration": ["eye movement event duration", "gaze event duration"],
    "fix_x": ["fixation point x"],
    "fix_y": ["fixation point y"],
    "gaze_x": ["gaze point x", "gaze2d x"],
    "gaze_y": ["gaze point y", "gaze2d y"],
    "recording": ["recording name"],
    "participant": ["participant name"],
}


def _norm(s) -> str:
    return re.sub(r"\s+", " ", str(s).strip().lower())


def find_column(df: pd.DataFrame, key: str, overrides: dict, required: bool = True):
    if overrides.get(key):
        col = overrides[key]
        if col not in df.columns:
            raise KeyError(f"Column '{col}' (configured for '{key}') not in file. Columns: {list(df.columns)}")
        return col
    normed = {_norm(c): c for c in df.columns}
    for cand in CANDIDATES[key]:
        for n, orig in normed.items():
            if n == cand or n.startswith(cand + " [") or n.startswith(cand + " ("):
                return orig
    if required:
        raise KeyError(
            f"Could not find a column for '{key}' (looked for {CANDIDATES[key]}). "
            f"Set gaze.columns.{key} in the config. Columns in file: {list(df.columns)}"
        )
    return None


def _num(s: pd.Series) -> pd.Series:
    # Pro Lab exports can use decimal commas depending on Windows locale.
    return pd.to_numeric(s.astype(str).str.replace(",", ".", regex=False).str.strip(), errors="coerce")


def _ts_factor(col_name: str, values: pd.Series, unit: str) -> float:
    """Factor converting the timestamp column to milliseconds."""
    if unit == "ms":
        return 1.0
    if unit == "us":
        return 0.001
    name = _norm(col_name)
    if "[μs]" in name or "[us]" in name or "[µs]" in name:
        return 0.001
    if "[ms]" in name:
        return 1.0
    d = np.diff(np.sort(values.dropna().unique()))
    d = d[d > 0]
    if len(d) and np.median(d) > 200:  # 50-100 Hz samples are 10-20 ms apart, i.e. 10000-20000 us
        return 0.001
    return 1.0


def load_fixations(path: Path, gaze_cfg: dict, recording_filter: str | None = None,
                   participant_filter: str | None = None) -> pd.DataFrame:
    """Return DataFrame: fix_id, start_ms, duration_ms, end_ms, x, y (x, y in scene-video pixels)."""
    fmt = gaze_cfg.get("format", "prolab_tsv")
    if fmt == "fixations_csv":
        df = pd.read_csv(path, sep=None, engine="python")
        for c in ("start_ms", "duration_ms", "x", "y"):
            if c not in df.columns:
                raise KeyError(f"fixations_csv needs column '{c}'")
        fix = df[["start_ms", "duration_ms", "x", "y"]].apply(_num)
    elif fmt == "glasses3":
        from .g3 import fixations_from_folder

        fix = fixations_from_folder(path, gaze_cfg)
    elif fmt == "prolab_tsv":
        fix = _load_prolab(path, gaze_cfg, recording_filter, participant_filter)
    else:
        raise ValueError(f"Unknown gaze.format '{fmt}'")

    fix = fix.dropna(subset=["start_ms", "x", "y"]).sort_values("start_ms").reset_index(drop=True)
    fix["duration_ms"] = fix["duration_ms"].fillna(0)
    fix["end_ms"] = fix["start_ms"] + fix["duration_ms"]
    fix.insert(0, "fix_id", np.arange(len(fix)))
    return fix


def _norm_val(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().str.replace(r"\s+", " ", regex=True)


_CACHE: dict = {}


def read_export(path: Path, gaze_cfg: dict):
    """Read only the needed columns of a Pro Lab export, once per file (cached).

    Returns (df, cols) where cols maps role -> column name (or None)."""
    path = Path(path)
    ov = gaze_cfg.get("columns", {}) or {}
    key = (str(path.resolve()), path.stat().st_mtime, tuple(sorted(ov.items())))
    if key in _CACHE:
        return _CACHE[key]
    head = pd.read_csv(path, sep="\t", nrows=0, encoding="utf-8-sig")
    cols = {
        "recording": find_column(head, "recording", ov, required=False),
        "participant": find_column(head, "participant", ov, required=False),
        "timestamp": find_column(head, "timestamp", ov),
        "type": find_column(head, "type", ov),
        "index": find_column(head, "index", ov),
        "duration": find_column(head, "duration", ov, required=False),
        "fix_x": find_column(head, "fix_x", ov, required=False),
        "fix_y": find_column(head, "fix_y", ov, required=False),
    }
    if cols["fix_x"] is None or cols["fix_y"] is None:
        cols["fix_x"], cols["fix_y"] = find_column(head, "gaze_x", ov), find_column(head, "gaze_y", ov)
    needed = list(dict.fromkeys(c for c in cols.values() if c))
    print(f"Reading {path.name} ...")
    df = pd.read_csv(path, sep="\t", dtype=str, usecols=needed, low_memory=False, encoding="utf-8-sig")
    _CACHE.clear()  # keep at most one big export in memory
    _CACHE[key] = (df, cols)
    return df, cols


def list_recordings(path: Path, gaze_cfg: dict) -> pd.DataFrame:
    """One row per recording in the export: recording, participant, duration_s (span of its timestamps)."""
    df, cols = read_export(path, gaze_cfg)
    ts_raw = _num(df[cols["timestamp"]])
    ts = ts_raw * _ts_factor(cols["timestamp"], ts_raw, gaze_cfg.get("timestamp_unit", "auto"))
    rec = df[cols["recording"]] if cols["recording"] else pd.Series("recording", index=df.index)
    part = df[cols["participant"]] if cols["participant"] else pd.Series("", index=df.index)
    t = pd.DataFrame({"recording": rec, "participant": part, "ts": ts}).dropna(subset=["ts"])
    out = t.groupby("recording", sort=False).agg(
        participant=("participant", lambda s: ", ".join(sorted(set(map(str, s.dropna()))))),
        start=("ts", "min"), end=("ts", "max"),
    ).reset_index()
    out["duration_s"] = (out["end"] - out["start"]) / 1000.0
    return out[["recording", "participant", "duration_s"]]


def _load_prolab(path: Path, gaze_cfg: dict, recording_filter: str | None, participant_filter: str | None = None) -> pd.DataFrame:
    df, cols = read_export(path, gaze_cfg)
    rec_col, part_col, ts_col = cols["recording"], cols["participant"], cols["timestamp"]
    type_col, idx_col, dur_col, fx, fy = cols["type"], cols["index"], cols["duration"], cols["fix_x"], cols["fix_y"]

    if participant_filter:
        if part_col is None:
            raise ValueError("participant_filter is set but the export has no 'Participant name' column; tick it in Pro Lab's Data Export.")
        people = df[part_col].dropna().unique()
        df = df[_norm_val(df[part_col]) == " ".join(str(participant_filter).lower().split())]
        if df.empty:
            raise ValueError(f"No rows for participant '{participant_filter}'. Participants in the export: {list(people)}")

    if rec_col is not None:
        names = df[rec_col].dropna().unique()
        if recording_filter:
            df = df[_norm_val(df[rec_col]) == " ".join(str(recording_filter).lower().split())]
            if df.empty:
                raise ValueError(f"No rows with {rec_col} == '{recording_filter}'. Available: {list(names)}")
        elif len(names) > 1:
            who = f" for participant '{participant_filter}'" if participant_filter else ""
            people = list(df[part_col].dropna().unique()) if part_col and not participant_filter else None
            hint = f" Participants: {people}." if people else ""
            raise ValueError(
                f"Export contains {len(names)} recordings{who}: {list(names)}. Set 'participant_filter' "
                f"(participant name) or 'recording_filter' (recording name) for each recording in the config.{hint}"
            )

    ts_raw = _num(df[ts_col])
    ts = ts_raw * _ts_factor(ts_col, ts_raw, gaze_cfg.get("timestamp_unit", "auto"))

    work = pd.DataFrame(
        {
            "ts": ts,
            "type": df[type_col].astype(str).str.strip().str.lower(),
            "idx": _num(df[idx_col]),
            "x": _num(df[fx]),
            "y": _num(df[fy]),
            "dur": _num(df[dur_col]) if dur_col else np.nan,
        }
    )
    work = work[(work["type"] == "fixation") & work["idx"].notna() & work["ts"].notna()]
    if work.empty:
        raise ValueError(
            "No fixation rows found. In Pro Lab, export with the gaze filter set to "
            "'Tobii I-VT (Attention)' (not Raw) so 'Eye movement type' contains Fixation."
        )
    g = work.groupby("idx")
    fix = pd.DataFrame(
        {
            "start_ms": g["ts"].min(),
            "duration_ms": g["dur"].first(),
            "x": g["x"].mean(),
            "y": g["y"].mean(),
        }
    )
    span = g["ts"].max() - g["ts"].min()
    fix["duration_ms"] = fix["duration_ms"].fillna(span)
    return fix.reset_index(drop=True)
