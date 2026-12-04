"""One local HTML page with every visual and metric (open output/report.html in a browser)."""
from __future__ import annotations

import html
from pathlib import Path

import pandas as pd

from .viz import _safe

CSS = """
body{font-family:Segoe UI,system-ui,sans-serif;margin:0;background:#f6f7f9;color:#1d2330}
header{background:#1d2330;color:#fff;padding:18px 28px}
header h1{margin:0;font-size:22px} header p{margin:4px 0 0;color:#b8c0cf;font-size:13px}
nav{padding:10px 28px;background:#fff;border-bottom:1px solid #e3e6eb;position:sticky;top:0;font-size:13px}
nav a{margin-right:14px;color:#2b5fd9;text-decoration:none}
.wide img{width:100%;border:1px solid #e3e6eb;border-radius:4px}
.kpis{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:10px}
.kpi{background:#f6f7f9;border:1px solid #e3e6eb;border-radius:8px;padding:10px 16px;min-width:140px}
.kpi b{display:block;font-size:22px} .kpi span{font-size:12px;color:#5a6474}
.chart img{max-width:100%;border:1px solid #e3e6eb;border-radius:4px;margin:6px 0}
main{padding:20px 28px;max-width:1500px}
section{background:#fff;border:1px solid #e3e6eb;border-radius:8px;padding:16px 20px;margin-bottom:22px}
h2{margin:0 0 12px;font-size:18px} h3{font-size:14px;margin:16px 0 8px;color:#4a5568}
table{border-collapse:collapse;font-size:12.5px;margin-bottom:6px}
th,td{border-bottom:1px solid #edf0f3;padding:5px 10px;text-align:right} th{background:#f2f4f7}
td:first-child,th:first-child{text-align:left}
.grid{display:flex;flex-wrap:wrap;gap:14px}
figure{margin:0;width:230px} figure img{width:100%;border:1px solid #e3e6eb;border-radius:4px}
figcaption{font-size:12px;color:#5a6474;margin-top:4px}
.warn{background:#fff6e5;border-color:#f3d28b}
video{width:230px;border:1px solid #e3e6eb;border-radius:4px}
"""


def _table(df: pd.DataFrame, max_rows=200) -> str:
    if df is None or df.empty:
        return "<p><i>none</i></p>"
    df = df.head(max_rows).copy()
    for c in df.columns:
        if df[c].dtype.kind == "f":
            df[c] = df[c].round(1)
    return df.to_html(index=False, border=0, na_rep="")


def _read(p: Path):
    return pd.read_csv(p) if p.exists() else None


def write_report(cfg: dict) -> Path:
    out = Path(cfg["output_dir"])
    viz = out / "viz"
    summary = _read(out / "summary.csv")
    per_screen = _read(out / "metrics_per_screen.csv")
    aoi = _read(out / "metrics_aoi.csv")
    toi = _read(out / "metrics_toi.csv")
    visits = _read(out / "screen_visits.csv")
    review = _read(out / "review.csv")
    open_review = 0
    if review is not None:
        open_review = int(review["correct_screen"].isna().sum()) if "correct_screen" in review else len(review)

    screens = sorted(p.name for p in viz.iterdir() if p.is_dir()) if viz.exists() else []
    parts = [f"<!doctype html><html><head><meta charset='utf-8'><title>Eye-tracking report</title><style>{CSS}</style></head><body>"]
    parts.append("<header><h1>Eye-tracking mapping report</h1><p>Generated locally by eyemap. Fixations mapped automatically onto UI screenshots.</p></header>")
    parts.append("<nav><a href='#overview'>Overview</a><a href='#summary'>Data quality</a><a href='#combined'>All recordings combined</a><a href='#aoi'>Areas of interest</a>" + "".join(f"<a href='#{html.escape(s)}'>{html.escape(s)}</a>" for s in screens) + "<a href='#tables'>Tables</a></nav><main>")

    cons = out / "consolidated"
    mf = out / "mapped_fixations.csv"
    if mf.exists():
        from .viz import usable
        df = pd.read_csv(mf, keep_default_na=False, na_values=[""])
        ok = usable(df, cfg["viz"].get("include_unreviewed", False))
        kp = [(df["recording"].nunique(), "recordings"), (df["participant"].nunique(), "participants"),
              (len(df), "fixations in total"), (f"{100 * len(ok) / max(1, len(df)):.0f}%", "fixations used in visuals"),
              (f"{ok['duration_ms'].sum() / 60000:.1f} min", "of attention mapped onto screens"),
              (ok["screen"].nunique(), "screens with data")]
        parts.append("<section id='overview'><h2>Overview</h2><div class='kpis'>"
                     + "".join(f"<div class='kpi'><b>{v}</b><span>{html.escape(str(k))}</span></div>" for v, k in kp) + "</div><div class='chart'>")
        for name in ("attention_per_screen.png", "timeline.png", "screen_flow.png"):
            if (cons / name).exists():
                r = html.escape((cons / name).relative_to(out).as_posix())
                parts.append(f"<a href='{r}'><img src='{r}'></a><br>")
        parts.append("</div></section>")

    parts.append("<section id='summary'><h2>Data quality</h2>"
                 "<p style='font-size:13px;color:#5a6474'>Run <code>eyemap diagnose config.yaml</code> for an explanation of where fixations went.</p>")
    parts.append(_table(summary))
    if open_review:
        parts.append(f"<p class='warn' style='padding:8px 12px;border:1px solid #f3d28b;border-radius:6px'>"
                     f"{open_review} fixations still need review: open <code>review.csv</code>, fill <code>correct_screen</code>, "
                     f"then run <code>eyemap apply-review config.yaml</code>. Visuals use reviewed + confident fixations only.</p>")
    parts.append("</section>")

    combined = _read(out / "metrics_all_recordings.csv")
    if cons.exists() or combined is not None:
        parts.append("<section id='combined'><h2>All recordings combined</h2>"
                     "<p style='font-size:13px;color:#5a6474'>Every participant and every visit to a screen, pooled into one map per screen. "
                     "Single images per screen are in <code>consolidated/&lt;type&gt;/</code>.</p>")
        parts.append(_table(combined))
        for name, cap in [("heatmap_duration", "Heatmaps by fixation duration"),
                          ("heatmap_relative_duration", "Heatmaps, each participant weighted equally"),
                          ("heatmap_count", "Heatmaps by fixation count"),
                          ("opacity_map", "Opacity maps (what was seen)")]:
            p = cons / f"ALL_SCREENS_{name}.png"
            if p.exists():
                r = html.escape(p.relative_to(out).as_posix())
                parts.append(f"<h3>{cap}</h3><div class='wide'><a href='{r}'><img src='{r}' loading='lazy'></a></div>")
        gp = sorted((cons / "gaze_plot").glob("*.png")) if (cons / "gaze_plot").exists() else []
        if gp:
            parts.append("<h3>Gaze plots (every visit, in order; colour = participant)</h3><div class='grid'>")
            for p in gp:
                r = html.escape(p.relative_to(out).as_posix())
                parts.append(f"<figure><a href='{r}'><img src='{r}' loading='lazy'></a><figcaption>{html.escape(p.stem)}</figcaption></figure>")
            parts.append("</div>")
        parts.append("</section>")

    aoi_all = _read(out / "metrics_aoi_all_recordings.csv")
    ar = sorted((cons / "aoi_ranked").glob("*.png")) if (cons / "aoi_ranked").exists() else []
    if ar or aoi_all is not None:
        parts.append("<section id='aoi'><h2>Areas of interest (all recordings)</h2>"
                     "<p style='font-size:13px;color:#5a6474'>Blocks are detected automatically on each screenshot (cards, buttons, banners) "
                     "unless you defined your own AOIs. Colour and rank = share of the screen's viewing time. "
                     "To rename or adjust them, copy entries from <code>aois_suggested.yaml</code> into <code>aois:</code> in the config "
                     "and run <code>eyemap viz</code>.</p><div class='grid'>")
        for p in ar:
            r = html.escape(p.relative_to(out).as_posix())
            parts.append(f"<figure><a href='{r}'><img src='{r}' loading='lazy'></a><figcaption>{html.escape(p.stem)}</figcaption></figure>")
        parts.append("</div>")
        if aoi_all is not None:
            parts.append("<h3>AOI metrics</h3>" + _table(aoi_all.drop(columns=[c for c in ("x", "y", "w", "h") if c in aoi_all]), 400))
        parts.append("</section>")

    for s in screens:
        d = viz / s
        rel = lambda p: html.escape(p.relative_to(out).as_posix())  # noqa: E731
        parts.append(f"<section id='{html.escape(s)}'><h2>{html.escape(s)}</h2><div class='grid'>")
        for name, cap in [("heatmap_duration.png", "Heatmap: fixation duration"),
                          ("heatmap_relative_duration.png", "Heatmap: relative duration (each participant equal)"),
                          ("heatmap_count.png", "Heatmap: fixation count"),
                          ("opacity_map.png", "Opacity map (what was seen)"),
                          ("beeswarm.png", "Bee swarm (static, colour = participant)"),
                          ("aoi_overview.png", "AOIs: % of visits seen, dwell, median TTFF")]:
            if (d / name).exists():
                parts.append(f"<figure><a href='{rel(d / name)}'><img src='{rel(d / name)}'></a><figcaption>{cap}</figcaption></figure>")
        if (d / "beeswarm.mp4").exists():
            parts.append(f"<figure><video controls src='{rel(d / 'beeswarm.mp4')}'></video><figcaption>Bee swarm (animated, t=0 when screen appears). "
                         f"<a href='{rel(d / 'beeswarm.mp4')}'>open</a></figcaption></figure>")
        parts.append("</div>")
        sp = sorted((d / "scanpaths").glob("*.png")) if (d / "scanpaths").exists() else []
        if sp:
            parts.append("<h3>Scanpaths (one per screen visit)</h3><div class='grid'>")
            for p in sp:
                parts.append(f"<figure><a href='{rel(p)}'><img src='{rel(p)}' loading='lazy'></a><figcaption>{html.escape(p.stem)}</figcaption></figure>")
            parts.append("</div>")
        if per_screen is not None:
            parts.append("<h3>Metrics</h3>" + _table(per_screen[per_screen["screen"].map(_safe) == s]))
        if aoi is not None:
            sub = aoi[aoi["screen"].map(_safe) == s]
            if len(sub):
                parts.append("<h3>AOI metrics</h3>" + _table(sub))
        parts.append("</section>")

    parts.append("<section id='tables'><h2>Screen visits (automatic times of interest)</h2>" + _table(visits, 500))
    if toi is not None:
        parts.append("<h2>Custom times of interest</h2>" + _table(toi))
    parts.append("<p style='font-size:12px;color:#5a6474'>Full data: mapped_fixations.csv, metrics_*.csv, screen_visits.csv in this folder.</p></section>")
    parts.append("</main></body></html>")
    path = out / "report.html"
    path.write_text("\n".join(parts), encoding="utf-8")
    return path
