"""Heatmaps, scanpaths, bee-swarm dot plots and metrics from mapped fixations."""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from .insights import dwell_chart, gaze_plot, screen_flow, timelines, write_auto_aois  # noqa: E402
from .references import IMG_EXT, imread, imwrite  # noqa: E402


def usable(df: pd.DataFrame, include_flagged: bool = False) -> pd.DataFrame:
    """Fixations used for visuals/metrics: mapped onto a screen and not waiting for review."""
    flagged = df["needs_review"].astype(str).str.lower().eq("true")
    keep = df["status"].eq("mapped") & (include_flagged | ~flagged)
    return df[keep].copy()


def _safe(s: str) -> str:
    return re.sub(r"[^\w\-.]+", "_", str(s))


def _heat_lut():
    # Tobii-like: transparent -> green -> yellow -> red
    xs = np.linspace(0, 1, 256)
    stops = [(0.0, (0, 200, 0)), (0.45, (0, 230, 255)), (1.0, (0, 0, 230))]  # BGR
    lut = np.zeros((256, 3), np.float32)
    for (a, ca), (b, cb) in zip(stops[:-1], stops[1:]):
        m = (xs >= a) & (xs <= b)
        t = ((xs[m] - a) / (b - a))[:, None]
        lut[m] = np.array(ca) * (1 - t) + np.array(cb) * t
    return lut


_LUT = _heat_lut()


def heatmap(img, pts, weights, sigma_frac):
    acc = _density(img, pts, weights, sigma_frac)
    if acc.max() <= 0:
        return img.copy()
    color = _LUT[(acc * 255).astype(np.uint8)]
    alpha = np.clip(np.power(acc, 0.6) * 0.8, 0, 0.78)[..., None]
    alpha[acc < 0.03] = 0
    return (img * (1 - alpha) + color * alpha).astype(np.uint8)


def with_scale(img, low="low", high="high"):
    """Colour scale bar under a heatmap."""
    w = img.shape[1]
    s = max(0.6, w / 500.0)
    bh = int(34 * s)
    bar = np.full((bh, w, 3), 255, np.uint8)
    x0, x1 = int(0.18 * w), int(0.82 * w)
    grad = _LUT[np.linspace(0, 255, x1 - x0).astype(int)].astype(np.uint8)
    bar[int(8 * s):int(20 * s), x0:x1] = grad[None, :, :]
    fs, th = 0.4 * s, max(1, int(round(s)))
    cv2.putText(bar, low, (int(0.02 * w), int(19 * s)), cv2.FONT_HERSHEY_SIMPLEX, fs, (60, 60, 60), th, cv2.LINE_AA)
    cv2.putText(bar, high, (x1 + int(6 * s), int(19 * s)), cv2.FONT_HERSHEY_SIMPLEX, fs, (60, 60, 60), th, cv2.LINE_AA)
    return np.vstack([img, bar])


def scanpath(img, df):
    out = img.copy()
    s = img.shape[1] / 400.0
    pts = df[["ref_x", "ref_y"]].to_numpy()
    for a, b in zip(pts[:-1], pts[1:]):
        cv2.line(out, tuple(map(int, a)), tuple(map(int, b)), (255, 120, 0), max(1, int(2 * s)), cv2.LINE_AA)
    for n, ((x, y), d) in enumerate(zip(pts, df["duration_ms"]), 1):
        r = int((6 + np.sqrt(max(d, 0)) * 0.6) * s)
        ov = out.copy()
        cv2.circle(ov, (int(x), int(y)), r, (0, 0, 255), -1, cv2.LINE_AA)
        out = cv2.addWeighted(ov, 0.45, out, 0.55, 0)
        cv2.circle(out, (int(x), int(y)), r, (0, 0, 180), max(1, int(s)), cv2.LINE_AA)
        cv2.putText(out, str(n), (int(x - r / 2), int(y + r / 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.45 * s, (255, 255, 255), max(1, int(s)), cv2.LINE_AA)
    return out


PALETTE = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75),
           (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207)]  # RGB


def _bgr(i):
    r, g, b = PALETTE[i % len(PALETTE)]
    return (b, g, r)


def _density(img, pts, weights, sigma_frac):
    h, w = img.shape[:2]
    acc = np.zeros((h, w), np.float32)
    for (x, y), wt in zip(pts, weights):
        xi, yi = int(round(x)), int(round(y))
        if 0 <= xi < w and 0 <= yi < h:
            acc[yi, xi] += wt
    if acc.max() > 0:
        acc = cv2.GaussianBlur(acc, (0, 0), max(2.0, sigma_frac * w))
        acc /= acc.max()
    return acc


def opacity_map(img, pts, weights, sigma_frac):
    """'Fog' view: only what people looked at is visible."""
    acc = _density(img, pts, weights, sigma_frac)
    vis = np.clip(acc * 1.6, 0, 1)[..., None]
    return (img * vis + 15 * (1 - vis)).astype(np.uint8)


def relative_weights(df):
    """Each participant contributes equally (Tobii 'relative duration')."""
    tot = df.groupby("participant")["duration_ms"].transform("sum")
    return (df["duration_ms"] / tot.replace(0, 1)).to_numpy()


def aoi_overlay(img, areas, stats):
    out = img.copy()
    s = img.shape[1] / 400.0
    for i, a in enumerate(areas):
        x, y, w, h = int(a["x"]), int(a["y"]), int(a["w"]), int(a["h"])
        ov = out.copy()
        cv2.rectangle(ov, (x, y), (x + w, y + h), _bgr(i), -1)
        out = cv2.addWeighted(ov, 0.25, out, 0.75, 0)
        cv2.rectangle(out, (x, y), (x + w, y + h), _bgr(i), max(1, int(2 * s)))
        st = stats.get(a["name"], {})
        lines = [a["name"]]
        if st:
            lines.append(f"seen in {st['pct']:.0f}% of visits")
            lines.append(f"dwell {st['dwell']/1000:.1f} s")
            if np.isfinite(st["ttff"]):
                lines.append(f"TTFF {st['ttff']/1000:.2f} s")
        fs = 0.42 * s
        th = max(1, int(round(s)))
        sizes = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0] for t in lines]
        lh = max(sz[1] for sz in sizes) + int(6 * s)
        bw, bh = max(sz[0] for sz in sizes) + int(10 * s), lh * len(lines) + int(6 * s)
        bx = min(x + 3, img.shape[1] - bw - 2)
        by = y + 3 if y + 3 + bh < img.shape[0] else max(0, y - bh - 3)
        cv2.rectangle(out, (bx, by), (bx + bw, by + bh), (255, 255, 255), -1)
        cv2.rectangle(out, (bx, by), (bx + bw, by + bh), _bgr(i), th)
        for k, t in enumerate(lines):
            cv2.putText(out, t, (bx + int(5 * s), by + lh * (k + 1)), cv2.FONT_HERSHEY_SIMPLEX, fs,
                        (20, 20, 20), th + (1 if k == 0 else 0), cv2.LINE_AA)
    return out


def beeswarm_video(img, g, visits, path, fps=10, max_s=60, trail_ms=600):
    """Animated bee swarm: every participant's fixations replayed on the screen, time-aligned to the
    moment that screen appeared (each visit starts at t=0)."""
    h, w = img.shape[:2]
    scale = min(1.0, 900 / h)
    W, H = int(w * scale) // 2 * 2, int(h * scale) // 2 * 2
    base = cv2.resize(img, (W, H))
    tracks = []
    for _, v in visits.iterrows():
        f = g[(g["recording"] == v["recording"]) & (g["start_ms"] >= v["start_ms"]) & (g["start_ms"] < v["end_ms"])]
        if len(f):
            tracks.append((v["participant"], f["start_ms"].to_numpy() - v["start_ms"], f["duration_ms"].to_numpy(),
                           f["ref_x"].to_numpy() * scale, f["ref_y"].to_numpy() * scale))
    if not tracks:
        return
    parts = sorted({t[0] for t in tracks}, key=str)
    color = {p: _bgr(i) for i, p in enumerate(parts)}
    end = min(max_s * 1000, max(float((t[1] + t[2]).max()) for t in tracks))
    path.parent.mkdir(parents=True, exist_ok=True)
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    for t in np.arange(0, end + 1000 / fps, 1000 / fps):
        fr = base.copy()
        for p, st, du, xs, ys in tracks:
            for s0, d0, x, y in zip(st, du, xs, ys):
                if s0 <= t <= s0 + d0:
                    cv2.circle(fr, (int(x), int(y)), 11, color[p], -1, cv2.LINE_AA)
                    cv2.circle(fr, (int(x), int(y)), 11, (255, 255, 255), 2, cv2.LINE_AA)
                elif s0 + d0 < t <= s0 + d0 + trail_ms:
                    cv2.circle(fr, (int(x), int(y)), 5, color[p], -1, cv2.LINE_AA)
        x = 6
        cv2.rectangle(fr, (0, 0), (W, 22), (255, 255, 255), -1)
        for p in parts:
            cv2.circle(fr, (x + 6, 11), 6, color[p], -1, cv2.LINE_AA)
            cv2.putText(fr, str(p), (x + 16, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
            x += 30 + 9 * len(str(p))
        cv2.rectangle(fr, (0, H - 26), (W, H), (0, 0, 0), -1)
        cv2.putText(fr, f"t = {t/1000:5.1f} s since screen appeared   ({len(tracks)} visits)", (6, H - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        vw.write(fr)
    vw.release()


def beeswarm(img, df, path):
    """Static bee swarm: all fixations, one colour per participant, size = duration."""
    h, w = img.shape[:2]
    fig, ax = plt.subplots(figsize=(6, 6 * h / w) if h < w else (6 * w / h, 6), dpi=150)
    ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    parts = sorted(df["participant"].unique(), key=str)
    for i, p in enumerate(parts):
        g = df[df["participant"] == p]
        ax.scatter(g["ref_x"], g["ref_y"], s=12 + g["duration_ms"] / 20, alpha=0.75, label=str(p),
                   color=np.array(PALETTE[i % len(PALETTE)]) / 255, edgecolors="white", linewidths=0.5)
    ax.set_axis_off()
    if len(parts) <= 20:
        ax.legend(loc="upper right", fontsize=6, framealpha=0.7)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _banner(img, lines):
    """Add a white caption band above an image (screen name + how much data is in it)."""
    w = img.shape[1]
    # largest font where every line fits the image width (title a bit bigger), capped for big images
    widest = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 1.0 * (1.15 if k == 0 else 1), 2)[0][0] for k, t in enumerate(lines))
    fs = min(0.92 * w / max(1, widest), w / 400.0)
    s = fs / 0.5
    th = max(1, int(round(s * 0.8)))
    lh = cv2.getTextSize("Ag", cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0][1] + int(8 * s)
    band = np.full((lh * len(lines) + int(8 * s), w, 3), 255, np.uint8)
    for k, t in enumerate(lines):
        cv2.putText(band, t, (int(0.03 * w), lh * (k + 1)), cv2.FONT_HERSHEY_SIMPLEX, fs * (1.15 if k == 0 else 1),
                    (20, 20, 20), th + (1 if k == 0 else 0), cv2.LINE_AA)
    return np.vstack([band, img])


def contact_sheet(tiles, height=700, cols=5):
    """All screens side by side in one image. tiles: list of (image, caption lines)."""
    if not tiles:
        return None
    ims = []
    for img, lines in tiles:
        im = cv2.resize(img, (int(img.shape[1] * height / img.shape[0]), height))
        ims.append(_banner(im, lines))
    cw = max(i.shape[1] for i in ims)
    ch = max(i.shape[0] for i in ims)
    cols = min(cols, len(ims))
    rows = (len(ims) + cols - 1) // cols
    gap = 16
    sheet = np.full((rows * (ch + gap) + gap, cols * (cw + gap) + gap, 3), 235, np.uint8)
    for n, im in enumerate(ims):
        r, c = divmod(n, cols)
        y, x = gap + r * (ch + gap), gap + c * (cw + gap)
        sheet[y:y + im.shape[0], x:x + im.shape[1]] = im
    return sheet


def _consolidated(ok, visits, shots, cfg, out_dir):
    """Everything combined: all recordings, all participants, all visits per screen."""
    sigma = cfg["viz"]["heatmap_sigma_frac"]
    cdir = out_dir / "consolidated"
    rows, sheets = [], {"heatmap_duration": [], "heatmap_relative_duration": [], "heatmap_count": [], "opacity_map": []}
    n_people = ok["participant"].nunique()
    for screen in sorted(shots):
        img = imread(shots[screen])
        g = ok[ok["screen"] == screen]
        sv = visits[visits["screen"] == screen]
        n_p, n_v, n_f = g["participant"].nunique(), len(sv), len(g)
        dwell = float(g["duration_ms"].sum())
        info = [screen, f"{n_p} of {n_people} participants | {n_v} visits | {n_f} fixations | {dwell/1000:.1f} s"]
        xy = g[["ref_x", "ref_y"]].to_numpy()
        if n_f:
            ims = {"heatmap_duration": heatmap(img, xy, g["duration_ms"].to_numpy(), sigma),
                   "heatmap_relative_duration": heatmap(img, xy, relative_weights(g), sigma),
                   "heatmap_count": heatmap(img, xy, np.ones(n_f), sigma),
                   "opacity_map": opacity_map(img, xy, g["duration_ms"].to_numpy(), sigma)}
        else:
            ims = {k: img for k in sheets}
            info[1] = "no confident fixations on this screen"
        for k, im in ims.items():
            sheets[k].append((im, info))
            if n_f:
                single = with_scale(im, "less", "most") if k != "opacity_map" else im
                imwrite(cdir / k / f"{_safe(screen)}.png", _banner(single, info))
        if n_f:
            imwrite(cdir / "gaze_plot" / f"{_safe(screen)}.png", _banner(gaze_plot(img, g, sv), info))
        per_p = g.groupby("participant")["duration_ms"].sum()
        rows.append(dict(
            screen=screen, participants=n_p, visits=n_v, fixations=n_f,
            total_fixation_s=round(dwell / 1000, 2),
            mean_fixation_ms=round(float(g["duration_ms"].mean()), 1) if n_f else np.nan,
            mean_dwell_per_participant_s=round(float(per_p.mean()) / 1000, 2) if n_f else np.nan,
            mean_visit_s=round(float(sv["duration_ms"].mean()) / 1000, 2) if n_v else np.nan,
            share_of_all_fixation_time_pct=round(100 * dwell / max(1.0, float(ok["duration_ms"].sum())), 1),
        ))
    for k, tiles in sheets.items():
        sh = contact_sheet(tiles)
        if sh is not None:
            imwrite(cdir / f"ALL_SCREENS_{k}.png", sh)
    pd.DataFrame(rows).to_csv(out_dir / "metrics_all_recordings.csv", index=False)
    cdir.mkdir(parents=True, exist_ok=True)
    if cfg["viz"].get("auto_aoi", True) or cfg.get("aois"):
        write_auto_aois(ok, visits, shots, cfg, out_dir, imread, _safe)
    if len(visits):
        screen_flow(visits, out_dir)
    if len(ok):
        dwell_chart(ok, shots, out_dir)


def make_all(cfg: dict) -> None:
    out_dir = Path(cfg["output_dir"])
    df = pd.read_csv(out_dir / "mapped_fixations.csv", keep_default_na=False, na_values=[""])
    from .equate import all_grabbed

    hidden = all_grabbed(cfg)                                  # screens made from a participant's own video are only stand-ins for Figma screens
    shots = {p.stem: p for p in Path(cfg["references_dir"]).iterdir() if p.suffix.lower() in IMG_EXT and p.stem not in hidden}
    ok = usable(df, cfg["viz"].get("include_unreviewed", False))
    visits = screen_visits(df, cfg["visits"]["max_gap_ms"])
    viz_dir = out_dir / "viz"
    vcfg = cfg["viz"]
    sigma = vcfg["heatmap_sigma_frac"]
    aois = cfg.get("aois") or {}
    for screen, g in ok.groupby("screen"):
        if screen not in shots:
            continue
        img = imread(shots[screen])
        d = viz_dir / _safe(screen)
        xy = g[["ref_x", "ref_y"]].to_numpy()
        imwrite(d / "heatmap_duration.png", heatmap(img, xy, g["duration_ms"].to_numpy(), sigma))
        imwrite(d / "heatmap_relative_duration.png", heatmap(img, xy, relative_weights(g), sigma))
        imwrite(d / "heatmap_count.png", heatmap(img, xy, np.ones(len(g)), sigma))
        imwrite(d / "opacity_map.png", opacity_map(img, xy, g["duration_ms"].to_numpy(), sigma))
        beeswarm(img, g, d / "beeswarm.png")
        sv = visits[visits["screen"] == screen]
        if vcfg.get("beeswarm_video", True):
            beeswarm_video(img, g, sv, d / "beeswarm.mp4")
        for rec, gr in g.groupby("recording"):
            imwrite(d / "per_participant" / f"heatmap_{_safe(rec)}.png", heatmap(img, gr[["ref_x", "ref_y"]].to_numpy(), gr["duration_ms"].to_numpy(), sigma))
        # scanpath per visit (a scanpath must not join separate visits)
        for _, v in sv.iterrows():
            gv = g[(g["recording"] == v["recording"]) & (g["start_ms"] >= v["start_ms"]) & (g["start_ms"] < v["end_ms"])].sort_values("start_ms")
            if len(gv):
                imwrite(d / "scanpaths" / f"{_safe(v['recording'])}_visit{int(v['visit_id']):02d}.png", scanpath(img, gv))
        if screen in aois:
            stats = {}
            n_vis = max(1, len(sv))
            for a in aois[screen]:
                hit = g[(g["ref_x"] >= a["x"]) & (g["ref_x"] <= a["x"] + a["w"]) & (g["ref_y"] >= a["y"]) & (g["ref_y"] <= a["y"] + a["h"])]
                seen, ttffs = 0, []
                for _, v in sv.iterrows():
                    hv = hit[(hit["recording"] == v["recording"]) & (hit["start_ms"] >= v["start_ms"]) & (hit["start_ms"] < v["end_ms"])]
                    if len(hv):
                        seen += 1
                        ttffs.append(hv["start_ms"].min() - v["start_ms"])
                stats[a["name"]] = dict(pct=100 * seen / n_vis, dwell=float(hit["duration_ms"].sum()),
                                        ttff=float(np.median(ttffs)) if ttffs else np.nan)
            imwrite(d / "aoi_overview.png", aoi_overlay(img, aois[screen], stats))
    _consolidated(ok, visits, shots, cfg, out_dir)
    timelines(df, visits, out_dir)
    write_metrics(df, cfg)
    from .report import write_report

    write_report(cfg)
    print(f"Visualisations in {viz_dir}  |  open {out_dir / 'report.html'}")


def write_metrics(df: pd.DataFrame, cfg: dict) -> None:
    out_dir = Path(cfg["output_dir"])
    ok = usable(df, cfg["viz"].get("include_unreviewed", False))
    m = ok.groupby(["recording", "participant", "screen"]).agg(
        fixation_count=("fix_id", "size"),
        total_fixation_ms=("duration_ms", "sum"),
        mean_fixation_ms=("duration_ms", "mean"),
        first_fixation_at_ms=("start_ms", "min"),
    ).reset_index()
    m.to_csv(out_dir / "metrics_per_screen.csv", index=False)

    summary = df.groupby("recording").agg(
        fixations=("fix_id", "size"),
        mapped=("status", lambda s: int((s == "mapped").sum())),
        offscreen=("status", lambda s: int((s == "offscreen").sum())),
        no_screen=("status", lambda s: int((s == "no_screen").sum())),
        no_geometry=("status", lambda s: int((s == "no_geometry").sum())),
        needs_review=("needs_review", lambda s: int(s.astype(str).str.lower().eq("true").sum())),
    ).reset_index()
    summary["mapped_pct"] = (100 * summary["mapped"] / summary["fixations"]).round(1)
    summary["used_in_visuals"] = summary["recording"].map(ok.groupby("recording").size()).fillna(0).astype(int)
    summary["used_pct"] = (100 * summary["used_in_visuals"] / summary["fixations"]).round(1)
    if "method" in df:
        tr = df[df["method"].astype(str).str.contains("tracked")].groupby("recording").size()
        summary["recovered_by_tracking"] = summary["recording"].map(tr).fillna(0).astype(int)
    summary.to_csv(out_dir / "summary.csv", index=False)

    visits = screen_visits(df, cfg["visits"]["max_gap_ms"])
    visits.to_csv(out_dir / "screen_visits.csv", index=False)
    _aoi_metrics(ok, visits, cfg, out_dir)
    _toi_metrics(ok, cfg, out_dir)


def screen_visits(df: pd.DataFrame, max_gap_ms: float) -> pd.DataFrame:
    """Automatic times of interest: continuous periods where one screen was on the phone.

    A visit continues through short look-aways (no screen) and ends when another screen appears.
    """
    rows = []
    for rec, g in df.sort_values("start_ms").groupby("recording", sort=False):
        cur = None
        for _, r in g.iterrows():
            scr = r["screen"] if isinstance(r["screen"], str) else ""
            if not scr:
                if cur is not None and r["start_ms"] - cur["end_ms"] > max_gap_ms:
                    rows.append(cur)
                    cur = None
                continue
            if cur is not None and (scr != cur["screen"] or r["start_ms"] - cur["end_ms"] > max_gap_ms):
                rows.append(cur)
                cur = None
            if cur is None:
                cur = dict(recording=rec, participant=r["participant"], screen=scr, start_ms=r["start_ms"], end_ms=r["start_ms"], fixations=0)
            cur["end_ms"] = r["start_ms"] + r["duration_ms"]
            cur["fixations"] += 1
        if cur is not None:
            rows.append(cur)
    v = pd.DataFrame(rows, columns=["recording", "participant", "screen", "start_ms", "end_ms", "fixations"])
    v.insert(1, "visit_id", v.groupby("recording").cumcount() + 1 if len(v) else [])
    v["duration_ms"] = v["end_ms"] - v["start_ms"]
    return v


def _aoi_metrics(ok: pd.DataFrame, visits: pd.DataFrame, cfg: dict, out_dir: Path) -> None:
    aois = cfg.get("aois") or {}
    rows = []
    for _, v in visits.iterrows():
        areas = aois.get(v["screen"], [])
        if not areas:
            continue
        g = ok[(ok["recording"] == v["recording"]) & (ok["screen"] == v["screen"])
               & (ok["start_ms"] >= v["start_ms"]) & (ok["start_ms"] < v["end_ms"])]
        for a in areas:
            hit = g[(g["ref_x"] >= a["x"]) & (g["ref_x"] <= a["x"] + a["w"]) & (g["ref_y"] >= a["y"]) & (g["ref_y"] <= a["y"] + a["h"])]
            rows.append(dict(
                recording=v["recording"], participant=v["participant"], screen=v["screen"], visit_id=v["visit_id"],
                aoi=a["name"], visit_start_ms=v["start_ms"], visit_duration_ms=v["duration_ms"],
                visited=len(hit) > 0, fixation_count=len(hit), total_fixation_ms=float(hit["duration_ms"].sum()),
                time_to_first_fixation_ms=(hit["start_ms"].min() - v["start_ms"]) if len(hit) else np.nan,
                first_fixation_duration_ms=float(hit.sort_values("start_ms")["duration_ms"].iloc[0]) if len(hit) else np.nan,
            ))
    if rows:
        d = pd.DataFrame(rows)
        d.to_csv(out_dir / "metrics_aoi_per_visit.csv", index=False)
        s = d.groupby(["recording", "participant", "screen", "aoi"]).agg(
            visits=("visit_id", "nunique"), visits_with_fixation=("visited", "sum"),
            fixation_count=("fixation_count", "sum"), total_fixation_ms=("total_fixation_ms", "sum"),
            ttff_first_visit_ms=("time_to_first_fixation_ms", "first"),
        ).reset_index()
        s.to_csv(out_dir / "metrics_aoi.csv", index=False)


def _toi_metrics(ok: pd.DataFrame, cfg: dict, out_dir: Path) -> None:
    rows = []
    for t in cfg.get("tois") or []:
        recs = t.get("recordings") or ok["recording"].unique().tolist()
        g = ok[ok["recording"].isin(recs) & (ok["start_ms"] >= t["start_ms"]) & (ok["start_ms"] < t["end_ms"])]
        for (rec, part, scr), gr in g.groupby(["recording", "participant", "screen"]):
            rows.append(dict(toi=t["name"], recording=rec, participant=part, screen=scr,
                             fixation_count=len(gr), total_fixation_ms=float(gr["duration_ms"].sum()),
                             first_fixation_after_toi_start_ms=gr["start_ms"].min() - t["start_ms"]))
    if rows:
        pd.DataFrame(rows).to_csv(out_dir / "metrics_toi.csv", index=False)
