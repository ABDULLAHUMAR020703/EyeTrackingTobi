"""Configuration loading with sensible defaults."""
from __future__ import annotations

import copy
from pathlib import Path

from .safeio import safe_name

import yaml

DEFAULTS: dict = {
    "references_dir": "screens",
    "output_dir": "output",
    "recordings": [],
    "gaze": {
        # prolab_tsv: Tobii Pro Lab data export (tab separated, one row per gaze sample)
        # fixations_csv: one row per fixation with columns start_ms, duration_ms, x, y
        "format": "prolab_tsv",
        "timestamp_unit": "auto",  # auto | ms | us
        "columns": {},  # optional overrides, e.g. {"timestamp": "Recording timestamp [ms]"}
        # glasses3: raw recording folders from Tobii Pro Glasses 3 (fixations are computed, see g3.py);
        # optional tuning under "glasses3": {velocity_deg_s: 100, min_fixation_ms: 60, ...}
    },
    "matching": {
        "ref_width": 750,  # screenshots are resized to this width for feature extraction (any height)
        "ref_scales": [1.0, 0.5],  # extra smaller copy: matches the phone when it looks small in the video
        "frame_upscale": 1.0,  # enlarge the area around the gaze before matching (helps a small/far phone; slower)
        "ref_features": 4000,
        "frame_features": 5000,
        "roi_size": 900,  # crop this many px around the gaze point (0 = whole frame)
        "extra_samples": [0.2, 0.8],  # extra frames (fraction of fixation) tried when the middle frame is weak
        "top_k": 5,  # screens fully checked per frame after the quick vote
        "ratio": 0.75,  # Lowe ratio test
        "min_inliers": 12,
        "ransac_reproj_px": 6.0,
        "min_screen_area_px": 2500,
        "shared_weight": 0.25,  # weight of features that also appear on other screens
        "clahe": True,
        "inside_margin_frac": 0.02,
        # radius (px) around the gaze point ignored when matching - hides a red gaze marker burned
        # into an exported video. Use the raw scene video (no overlay) when you can.
        "mask_gaze_radius": 40,
        # deep-learning re-check of hard fixations: false (default), true, or "auto" (use if installed)
        "lightglue": False,
        "lightglue_resize": 1024,
        "lightglue_max_keypoints": 1024,
        "lightglue_threads": 0,  # 0 = half the CPU cores
    },
    "temporal": {
        "enabled": True,
        "switch_penalty": 8.0,
        "none_score": 12.0,
        "transitions": {},  # optional {screen: [screens it can go to]}
    },
    "tracking": {
        # rescue fixations that feature matching missed (motion blur, glare) by aligning the screenshot
        # directly to the frame, starting from the nearest confidently mapped fixation
        "enabled": True,
        "max_gap_ms": 3000,  # how far away (in time) the neighbouring mapped fixation may be
        "samples": [0.5, 0.25, 0.75],  # frames tried within the fixation
        "min_correlation": 0.6,  # pixel correlation the aligned screenshot must reach
        "margin_scale": 0.05,  # how much better than other screens it must correlate
        "work_height": 360,
    },
    "review": {
        "min_inliers": 20,
        "min_confidence": 0.6,  # below this a fixation goes to the review queue
        "check_transitions": True,  # flag fixations during which the screen changed
        "twin_check": True,  # pixel comparison between near-identical screens
        "max_images": 400,
    },
    "viz": {
        "heatmap_sigma_frac": 0.035,
        "beeswarm_video": True,  # animated bee swarm per screen (mp4)
        # False = fixations flagged for review are left out of visuals/metrics until you review them
        "include_unreviewed": False,
        "auto_aoi": True,  # detect UI blocks (cards, buttons...) as areas of interest on screens without your own AOIs
    },
    "aois": {},  # {screen: [{name, x, y, w, h}]}  in screenshot pixels
    "tois": [],  # [{name, start_ms, end_ms, recordings: [optional list]}]
    "visits": {"max_gap_ms": 2000},  # a screen visit continues across look-aways shorter than this
}


def _merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict) and k not in ("columns", "transitions", "aois"):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    with open(path, "r", encoding="utf-8") as f:
        user = yaml.safe_load(f) or {}
    cfg = _merge(DEFAULTS, user)
    base = path.parent

    def res(p):
        p = Path(p)
        return p if p.is_absolute() else (base / p)

    cfg["references_dir"] = res(cfg["references_dir"])
    cfg["output_dir"] = res(cfg["output_dir"])
    cfg["recordings"] = cfg.get("recordings") or []
    cfg["_matches"] = None
    cfg["_g3"] = None
    if (cfg.get("auto") or {}).get("recordings_dir"):
        # folders copied straight from the glasses: one subfolder per recording
        from .g3 import scan

        rdir = res(cfg["auto"]["recordings_dir"])
        cfg["gaze"]["format"] = "glasses3"
        recs, overview = scan(rdir, cfg["gaze"])
        cfg["_g3"] = overview
        cfg["recordings"] += recs
    elif cfg.get("auto"):
        # folder of scene videos + one Pro Lab export with all recordings: pair them automatically
        from .discover import match_videos, recordings_from_matches

        auto = cfg["auto"]
        for k in ("videos_dir", "gaze"):
            if k not in auto:
                raise ValueError(f"auto: missing '{k}'")
        vdir, gpath = res(auto["videos_dir"]), res(auto["gaze"])
        m = match_videos(vdir, gpath, cfg["gaze"], auto.get("pairs") or {})
        cfg["_matches"] = m
        explicit = {Path(res(r["video"])).name.lower() for r in cfg["recordings"] if "video" in r}
        cfg["recordings"] += [r for r in recordings_from_matches(m, vdir, gpath) if Path(r["video"]).name.lower() not in explicit]
    if not cfg["recordings"]:
        raise ValueError("Config has no 'recordings' (and 'auto' found no video/recording pairs).")
    for i, rec in enumerate(cfg["recordings"]):
        for key in ("video", "gaze"):
            if key not in rec:
                raise ValueError(f"recordings[{i}] is missing '{key}'")
            rec[key] = Path(rec[key]) if Path(rec[key]).is_absolute() else res(rec[key])
        rec.setdefault("name", Path(rec["video"]).stem)
        rec.setdefault("participant", rec["name"])
        rec.setdefault("time_offset_ms", 0)
        rec.setdefault("recording_filter", None)
        rec.setdefault("participant_filter", None)
    seen: dict = {}
    for rec in cfg["recordings"]:                       # names identify recordings everywhere (CSV keys, output file names)
        key = safe_name(rec["name"]).lower()            # file names are case-insensitive on Windows
        if key in seen:
            a, b = seen[key], str(rec["name"])
            raise ValueError(f"Recordings '{a}' and '{b}' " + ("have the same name" if a == b else "would write the same output files")
                             + "; give each recording a unique name.")
        seen[key] = str(rec["name"])
    return cfg
