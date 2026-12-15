"""Command line: eyemap run | remap | viz | apply-review | validate | synth"""
from __future__ import annotations

import argparse
import sys

from .config import load_config


def main(argv=None):
    p = argparse.ArgumentParser(prog="eyemap", description="Map wearable eye-tracking fixations onto UI screenshots, locally.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="map all recordings, then build heatmaps/scanpaths/metrics")
    r.add_argument("config")
    r.add_argument("--no-viz", action="store_true")

    mt = sub.add_parser("match", help="show which video is paired with which recording (auto mode), without mapping")
    mt.add_argument("config")

    dg = sub.add_parser("diagnose", help="explain where fixations went and why a screen has little data (numbers only)")
    dg.add_argument("config")

    rm = sub.add_parser("remap", help="retry only the unmapped fixations; mapped ones are kept")
    rm.add_argument("config")
    rm.add_argument("--sample", type=int, default=0, help="trial: try only N unmapped fixations and change nothing")

    ck = sub.add_parser("check", help="accuracy check: random mapped fixations side by side with the video")
    ck.add_argument("config")
    ck.add_argument("-n", type=int, default=20)

    v = sub.add_parser("viz", help="rebuild visualisations and metrics from mapped_fixations.csv")
    v.add_argument("config")

    a = sub.add_parser("apply-review", help="apply corrections from review.csv, then rebuild visualisations")
    a.add_argument("config")

    val = sub.add_parser("validate", help="compare automatic mapping with a manual mapping CSV")
    val.add_argument("mapped_csv")
    val.add_argument("manual_csv")
    val.add_argument("--recording")

    s = sub.add_parser("synth", help="generate synthetic test data")
    s.add_argument("out_dir")
    s.add_argument("--seconds", type=float, default=60)
    s.add_argument("--participants", type=int, default=2)
    s.add_argument("--hard", action="store_true", help="realistic footage: small phone, motion blur, 3x screenshots")

    args = p.parse_args(argv)
    if args.cmd == "run":
        from .pipeline import run
        from .viz import make_all

        cfg = load_config(args.config)
        _show_matches(cfg)
        run(cfg)
        if not args.no_viz:
            make_all(cfg)
    elif args.cmd == "match":
        cfg = load_config(args.config)
        if cfg["_g3"] is not None:
            _show_matches(cfg)
        elif cfg["_matches"] is None:
            print("No 'auto' section in the config; recordings are listed explicitly:")
            for r in cfg["recordings"]:
                print(f"  {r['name']}: {r['video']}  <-  {r['gaze']}")
        else:
            _show_matches(cfg)
    elif args.cmd == "diagnose":
        from .diagnose import diagnose

        diagnose(load_config(args.config))
    elif args.cmd == "remap":
        from .remap import remap
        from .viz import make_all

        cfg = load_config(args.config)
        if remap(cfg, args.sample) and not args.sample:
            make_all(cfg)
    elif args.cmd == "check":
        from .check import check

        check(load_config(args.config), args.n)
    elif args.cmd == "viz":
        from .viz import make_all

        make_all(load_config(args.config))
    elif args.cmd == "apply-review":
        from .review import apply_review
        from .viz import make_all

        cfg = load_config(args.config)
        apply_review(cfg)
        make_all(cfg)
    elif args.cmd == "validate":
        from .validate import compare

        compare(args.mapped_csv, args.manual_csv, args.recording)
    elif args.cmd == "synth":
        from .synth import generate

        generate(args.out_dir, duration_s=args.seconds, participants=args.participants, hard=args.hard)
    return 0


def _show_matches(cfg):
    g3 = cfg.get("_g3")
    if g3 is not None:
        import pandas as pd

        with pd.option_context("display.width", 200, "display.max_rows", 500):
            print("\nRecording folders found:")
            print(g3.to_string(index=False))
        bad = g3[(g3["video_s"] - g3["gaze_s"]).abs() > 5]
        if len(bad):
            print(f"{len(bad)} recording(s) have a video and gaze data of clearly different length - please check them.")
        print()
        return
    m = cfg.get("_matches")
    if m is None:
        return
    from pathlib import Path

    from .discover import print_matches

    print_matches(m)
    out = Path(cfg["output_dir"])
    out.mkdir(parents=True, exist_ok=True)
    m.to_csv(out / "recording_matches.csv", index=False)
    print(f"(saved to {out / 'recording_matches.csv'})\n")


if __name__ == "__main__":
    sys.exit(main())
