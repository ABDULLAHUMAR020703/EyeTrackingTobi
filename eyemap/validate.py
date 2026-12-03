"""Compare automatic mapping against a manual (ground-truth) mapping."""
from __future__ import annotations

import numpy as np
import pandas as pd


def compare(mapped_csv, manual_csv, recording: str | None = None, tolerance_ms: float = 60.0) -> dict:
    """manual_csv columns: start_ms, screen ('' or 'none' = no screen), x, y  (screenshot pixels)."""
    auto = pd.read_csv(mapped_csv, keep_default_na=False, na_values=[""])
    man = pd.read_csv(manual_csv, keep_default_na=False, na_values=[""])
    if recording:
        auto = auto[auto["recording"] == recording]
    man["screen"] = man["screen"].fillna("").astype(str).replace({"none": ""})
    auto = auto.sort_values("start_ms")
    man = man.sort_values("start_ms")
    m = pd.merge_asof(man, auto, on="start_ms", direction="nearest", tolerance=tolerance_ms, suffixes=("_true", ""))
    m = m[m["fix_id"].notna()]
    m["screen"] = m["screen"].fillna("").astype(str)
    m["screen_true"] = m["screen_true"].fillna("").astype(str)
    same = m["screen_true"] == m["screen"]
    both = m[same & (m["screen_true"] != "") & m["ref_x"].notna() & m["x"].notna()]
    err = np.hypot(both["ref_x"] - both["x"], both["ref_y"] - both["y"])
    conf = m[~same].groupby(["screen_true", "screen"]).size().sort_values(ascending=False).head(10)
    res = dict(
        compared=len(m),
        screen_accuracy=float(same.mean()) if len(m) else float("nan"),
        median_error_px=float(err.median()) if len(err) else float("nan"),
        p90_error_px=float(err.quantile(0.9)) if len(err) else float("nan"),
    )
    print(f"Compared fixations : {res['compared']}")
    print(f"Same screen        : {res['screen_accuracy']:.1%}")
    print(f"Position error (px): median {res['median_error_px']:.1f}, 90th pct {res['p90_error_px']:.1f}")
    if len(conf):
        print("Most common confusions (true -> auto):")
        for (a, b), n in conf.items():
            print(f"  {a or 'no screen'} -> {b or 'no screen'}: {n}")
    return res
