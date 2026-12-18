"""Command line: eyemap run | remap | check | why | probe | grab | equate | fix | apply-fix | recover | viz | apply-review | validate | synth"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .config import load_config


def main(argv=None):
    p = argparse.ArgumentParser(prog="eyemap", description="Map wearable eye-tracking fixations onto UI screenshots, locally.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="map all recordings, then build heatmaps/scanpaths/metrics")
    r.add_argument("config")
    r.add_argument("--no-viz", action="store_true")
    r.add_argument("--fresh", action="store_true",
                   help="map every recording again, ignoring results saved by an earlier (interrupted or finished) run")
    r.add_argument("--only", nargs="+", metavar="NAME",
                   help="map only these recordings (exact names); every other recording keeps its earlier result unchanged")
    r.add_argument("--discard-manual", action="store_true",
                   help="start clean: do not put hand-made corrections (fix / apply-review) back after re-mapping")

    mt = sub.add_parser("match", help="show which video is paired with which recording (auto mode), without mapping")
    mt.add_argument("config")

    dg = sub.add_parser("diagnose", help="explain where fixations went and why a screen has little data (numbers only)")
    dg.add_argument("config")

    rm = sub.add_parser("remap", help="retry only the unmapped fixations; mapped ones are kept")
    rm.add_argument("config")
    rm.add_argument("--sample", type=int, default=0, help="trial: try only N unmapped fixations and change nothing")

    wy = sub.add_parser("why", help="tap-to-answer page for UNMAPPED frames: no phone / blurry / screen missing / should have mapped")
    wy.add_argument("config")
    wy.add_argument("-n", type=int, default=45, help="how many frames to show (spread over the recordings)")
    wy.add_argument("--seed", type=int, default=0)
    wy.add_argument("--recording", default=None, help="only this recording (exact name), e.g. one that mapped nothing")

    gb = sub.add_parser("grab", help="make reference screens from one recording's own video (for a phone that looks different from Figma)")
    gb.add_argument("config")
    gb.add_argument("--recording", required=True, help="exact recording name")
    gb.add_argument("--every", type=float, default=2.0, help="seconds between the frames shown in the page")
    gb.add_argument("--apply", nargs="?", const="", default=None, metavar="grabs.json",
                    help="cut the marked screens out of the video and save them in the screens folder (default file: <output>/grabs.json)")
    gb.add_argument("--overwrite", action="store_true", help="replace a screen file that already has that name")

    orr = sub.add_parser("orient", help="turn / mirror screens made with `grab` that came out sideways, upside down or mirrored")
    orr.add_argument("config")
    orr.add_argument("--recording", required=True)
    orr.add_argument("--screens", nargs="+", metavar="NAME")
    orr.add_argument("--apply", nargs="?", const="", default=None, metavar="orient_answers.json")

    eq = sub.add_parser("equate", help="say which of a participant's own screens is which Figma screen, so results use only the Figma screens")
    eq.add_argument("config")
    eq.add_argument("--recording", required=True, help="exact recording name the grabbed screens belong to")
    eq.add_argument("--screens", nargs="+", metavar="NAME", help="names of the grabbed screens (default: those in output/grabs.json)")
    eq.add_argument("--apply", nargs="?", const="", default=None, metavar="equate_answers.json",
                    help="check the downloaded file, store the pairing and convert that recording's dots (default file: <output>/equate_answers.json)")

    pr = sub.add_parser("probe", help="compare a badly mapped recording with a good one: frame quality + matching under a few settings (numbers only)")
    pr.add_argument("config")
    pr.add_argument("--recording", required=True, help="the recording that maps badly (exact name)")
    pr.add_argument("--compare", default=None, help="a recording that maps well (default: the one with most mapped fixations)")
    pr.add_argument("-n", type=int, default=40, help="fixations sampled per recording")

    ck = sub.add_parser("check", help="accuracy check: random mapped fixations side by side with the video")
    ck.add_argument("config")
    ck.add_argument("-n", type=int, default=20)

    fx = sub.add_parser("fix", help="click-to-correct page: fix screen and position by hand (offline HTML)")
    fx.add_argument("config")
    fx.add_argument("--which", default="flagged", help="flagged, unmapped, random, screens=NAME,NAME (combine with commas)")
    fx.add_argument("-n", type=int, default=60, help="how many for 'random'")
    fx.add_argument("--seed", type=int, default=0)
    fx.add_argument("--limit", type=int, default=0, help="cap the number of fixations shown (0 = all)")
    fx.add_argument("--include-fixed", action="store_true", help="also show fixations you already fixed by hand")
    fx.add_argument("--recording", default=None, help="only this recording (exact name), e.g. one the pipeline could not map")

    af = sub.add_parser("apply-fix", help="apply corrections.csv from the fix page, then rebuild visualisations")
    af.add_argument("config")
    af.add_argument("--corrections", help="default: <output_dir>/corrections.csv")
    af.add_argument("--allow-legacy", action="store_true",
                    help="accept a file without start_ms (applied by fix_id alone - only if the mapping was not rebuilt since)")

    rc = sub.add_parser("recover", help="re-apply hand decisions a re-run could not restore, only onto the very same fixation")
    rc.add_argument("config")
    rc.add_argument("--apply", action="store_true", help="apply the compatible ones (default: report only)")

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
        names = [r["name"] for r in cfg["recordings"]]
        bad = [n for n in (args.only or []) if n not in names]
        if bad:
            print(f"Error: unknown recording(s) for --only: {', '.join(bad)}. Available: {', '.join(names)}")
            return 1
        run(cfg, keep_manual=not args.discard_manual, fresh=args.fresh, only=args.only)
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
    elif args.cmd == "grab":
        from .grab import GrabError, grab_apply, grab_page

        cfg = load_config(args.config)
        try:
            if args.apply is None:
                grab_page(cfg, args.recording, args.every)
            else:
                grab_apply(cfg, args.recording, args.apply or None, args.overwrite)
        except (ValueError, GrabError) as e:
            print(f"Error: {e}")
            return 1
    elif args.cmd == "orient":
        from .equate import EquateError
        from .orient import orient_apply, orient_page

        cfg = load_config(args.config)
        try:
            if args.apply is None:
                orient_page(cfg, args.recording, args.screens)
            else:
                orient_apply(cfg, args.recording, args.apply or None)
        except (ValueError, EquateError) as e:
            print(f"Error: {e}")
            return 1
    elif args.cmd == "equate":
        from .equate import EquateError, equate_apply, equate_page

        cfg = load_config(args.config)
        try:
            if args.apply is None:
                equate_page(cfg, args.recording, args.screens)
            else:
                from .viz import make_all

                res = equate_apply(cfg, args.recording, args.apply or None)
                if res["moved"] and (Path(cfg["output_dir"]) / "mapped_fixations.csv").exists():
                    make_all(cfg)
                    print(f"Visualisations rebuilt in {Path(cfg['output_dir']) / 'viz'}  |  open {Path(cfg['output_dir']) / 'report.html'}")
        except (ValueError, EquateError) as e:
            print(f"Error: {e}")
            return 1
    elif args.cmd == "probe":
        from .probe import probe

        probe(load_config(args.config), args.recording, args.compare, args.n)
    elif args.cmd == "why":
        from .why import why

        why(load_config(args.config), args.n, args.seed, args.recording)
    elif args.cmd == "check":
        from .check import check

        check(load_config(args.config), args.n)
    elif args.cmd == "fix":
        from .fix import fix

        try:
            fix(load_config(args.config), args.which, args.n, args.seed, args.limit, args.include_fixed, args.recording)
        except ValueError as e:
            print(f"Error: {e}")
            return 1
    elif args.cmd == "apply-fix":
        from pathlib import Path

        from .fix import CorrectionError, apply_corrections
        from .viz import make_all

        cfg = load_config(args.config)
        try:
            res = apply_corrections(cfg, args.corrections or Path(cfg["output_dir"]) / "corrections.csv", args.allow_legacy)
        except CorrectionError as e:
            print(f"Error: {e}")
            return 1
        if res["applied"]:
            make_all(cfg)
    elif args.cmd == "recover":
        from .fix import CorrectionError
        from .recover import recover
        from .viz import make_all

        cfg = load_config(args.config)
        try:
            res = recover(cfg, args.apply)
        except CorrectionError as e:
            print(f"Error: {e}")
            return 1
        if res["applied"]:
            make_all(cfg)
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
