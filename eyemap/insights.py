"""Study-level insights: auto-detected areas of interest, screen flow, timelines, gaze plots."""
from __future__ import annotations

from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from .references import imwrite  # noqa: E402

PALETTE = [(31, 119, 180), (255, 127, 14), (44, 160, 44), (214, 39, 40), (148, 103, 189), (140, 86, 75),
           (227, 119, 194), (127, 127, 127), (188, 189, 34), (23, 190, 207), (57, 59, 121), (173, 73, 74)]


def _rgb(i):
    return np.array(PALETTE[i % len(PALETTE)]) / 255


def _bgr(i):
    r, g, b = PALETTE[i % len(PALETTE)]
    return (b, g, r)


# ---------------------------------------------------------------- automatic areas of interest

def detect_blocks(img, max_blocks=24):
    """Find UI blocks (cards, buttons, banners, header, nav bar) in a screenshot.

    Edges are merged into blobs at roughly 'card' scale; each blob's bounding box is one AOI."""
    h, w = img.shape[:2]
    s = 390.0 / w  # work at phone-point scale so kernels mean the same for 1x/2x/3x exports
    small = cv2.resize(img, (390, max(1, int(h * s))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 40, 120)
    # colour regions that differ from the page background count too (filled buttons, images)
    bg = np.median(small.reshape(-1, 3), axis=0)
    diff = (np.abs(small.astype(np.int16) - bg).sum(axis=2) > 40).astype(np.uint8) * 255
    m = cv2.bitwise_or(edges, diff)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (15, 7)))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    area = small.shape[0] * small.shape[1]
    rects = []
    for c in cnts:
        x, y, bw, bh = cv2.boundingRect(c)
        a = bw * bh
        if a < 0.004 * area or a > 0.5 * area or bw < 12 or bh < 10:
            continue
        rects.append([x, y, bw, bh])
    rects = _merge_overlaps(rects)
    rects.sort(key=lambda r: -r[2] * r[3])
    rects = sorted(rects[:max_blocks], key=lambda r: (r[1], r[0]))
    return [dict(name=f"block_{k + 1:02d}", x=int(x / s), y=int(y / s), w=int(bw / s), h=int(bh / s))
            for k, (x, y, bw, bh) in enumerate(rects)]


def _merge_overlaps(rects):
    changed = True
    while changed:
        changed = False
        out = []
        while rects:
            a = rects.pop()
            for b in out:
                ix = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
                iy = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
                if ix > 0 and iy > 0 and ix * iy > 0.3 * min(a[2] * a[3], b[2] * b[3]):
                    x0, y0 = min(a[0], b[0]), min(a[1], b[1])
                    b[:] = [x0, y0, max(a[0] + a[2], b[0] + b[2]) - x0, max(a[1] + a[3], b[1] + b[3]) - y0]
                    changed = True
                    break
            else:
                out.append(a)
        rects = out
    return rects


def aoi_stats(g, visits, areas):
    """Per AOI, all recordings pooled."""
    n_people = max(1, g["participant"].nunique()) if len(g) else 1
    total = float(g["duration_ms"].sum()) or 1.0
    rows = []
    for a in areas:
        hit = g[(g["ref_x"] >= a["x"]) & (g["ref_x"] <= a["x"] + a["w"]) & (g["ref_y"] >= a["y"]) & (g["ref_y"] <= a["y"] + a["h"])]
        ttff, seen_visits = [], 0
        for _, v in visits.iterrows():
            hv = hit[(hit["recording"] == v["recording"]) & (hit["start_ms"] >= v["start_ms"]) & (hit["start_ms"] < v["end_ms"])]
            if len(hv):
                seen_visits += 1
                ttff.append(hv["start_ms"].min() - v["start_ms"])
        rows.append(dict(
            aoi=a["name"], x=a["x"], y=a["y"], w=a["w"], h=a["h"],
            participants_who_looked=int(hit["participant"].nunique()),
            participants_pct=round(100 * hit["participant"].nunique() / n_people, 1),
            visits_with_fixation_pct=round(100 * seen_visits / max(1, len(visits)), 1),
            fixations=len(hit), dwell_s=round(float(hit["duration_ms"].sum()) / 1000, 2),
            share_of_screen_dwell_pct=round(100 * float(hit["duration_ms"].sum()) / total, 1),
            median_time_to_first_fixation_s=round(float(np.median(ttff)) / 1000, 2) if ttff else np.nan,
            mean_fixation_ms=round(float(hit["duration_ms"].mean()), 1) if len(hit) else np.nan,
        ))
    return pd.DataFrame(rows)


def aoi_ranked_image(img, stats: pd.DataFrame):
    """AOIs coloured by share of dwell time (red = most looked at), with rank and key numbers."""
    out = img.copy()
    if stats.empty:
        return out
    s = img.shape[1] / 400.0
    mx = max(1e-6, stats["share_of_screen_dwell_pct"].max())
    cmap = plt.get_cmap("RdYlGn_r")
    ranks = stats["share_of_screen_dwell_pct"].rank(ascending=False, method="first").astype(int)
    ov = out.copy()
    for (_, r), rk in zip(stats.iterrows(), ranks):
        c = np.array(cmap(r["share_of_screen_dwell_pct"] / mx)[:3])[::-1] * 255
        cv2.rectangle(ov, (r.x, r.y), (r.x + r.w, r.y + r.h), c.tolist(), -1)
    out = cv2.addWeighted(ov, 0.18, out, 0.82, 0)
    for (_, r), rk in zip(stats.iterrows(), ranks):
        c = (np.array(cmap(r["share_of_screen_dwell_pct"] / mx)[:3])[::-1] * 200).tolist()
        cv2.rectangle(out, (r.x, r.y), (r.x + r.w, r.y + r.h), c, max(1, int(2 * s)))
        txt = [f"#{rk}  {r['share_of_screen_dwell_pct']:.0f}% of time", f"{r['participants_pct']:.0f}% of people"]
        if np.isfinite(r["median_time_to_first_fixation_s"]):
            txt.append(f"first look {r['median_time_to_first_fixation_s']:.1f}s")
        fs, th = 0.4 * s, max(1, int(round(s)))
        sizes = [cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, fs, th)[0] for t in txt]
        lh = max(z[1] for z in sizes) + int(5 * s)
        bw, bh = max(z[0] for z in sizes) + int(8 * s), lh * len(txt) + int(4 * s)
        if bh > r.h + 2 and len(txt) > 1:  # small block: only the headline
            txt = txt[:1]
            bw, bh = sizes[0][0] + int(8 * s), lh + int(4 * s)
        bx = int(min(r.x + 2, img.shape[1] - bw - 2))
        by = int(r.y + 2)
        cv2.rectangle(out, (bx, by), (bx + bw, by + bh), (255, 255, 255), -1)
        cv2.rectangle(out, (bx, by), (bx + bw, by + bh), c, max(1, th))
        for k, t in enumerate(txt):
            cv2.putText(out, t, (bx + int(4 * s), by + lh * (k + 1) - int(1 * s)), cv2.FONT_HERSHEY_SIMPLEX, fs, (20, 20, 20),
                        th + (1 if k == 0 else 0), cv2.LINE_AA)
    return out


def write_auto_aois(ok, visits, shots, cfg, out_dir, imread, safe):
    """For every screen: detected (or your own) AOIs, their pooled metrics and a ranked image."""
    user = cfg.get("aois") or {}
    all_rows, suggested = [], {}
    adir = out_dir / "consolidated" / "aoi_ranked"
    for screen in sorted(shots):
        img = imread(shots[screen])
        areas = user.get(screen)
        source = "config"
        if not areas:
            areas = detect_blocks(img)
            suggested[screen] = areas
            source = "auto"
        g = ok[ok["screen"] == screen]
        st = aoi_stats(g, visits[visits["screen"] == screen], areas)
        if st.empty:
            continue
        st.insert(0, "screen", screen)
        st.insert(1, "aoi_source", source)
        all_rows.append(st)
        imwrite(adir / f"{safe(screen)}.png", aoi_ranked_image(img, st))
    if all_rows:
        pd.concat(all_rows).to_csv(out_dir / "metrics_aoi_all_recordings.csv", index=False)
    if suggested:
        with open(out_dir / "aois_suggested.yaml", "w", encoding="utf-8") as f:
            f.write("# Automatically detected areas of interest. To use your own names or boxes, copy a screen's\n"
                    "# list into the 'aois:' section of config.yaml, rename/adjust, then run: eyemap viz config.yaml\n")
            yaml.safe_dump({"aois": suggested}, f, sort_keys=False)


# ---------------------------------------------------------------- flow, timeline, dwell

def screen_flow(visits: pd.DataFrame, out_dir: Path):
    """Transitions between consecutive screen visits (per recording), as CSV and a matrix image."""
    rows = []
    for rec, v in visits.sort_values("start_ms").groupby("recording"):
        seq = v["screen"].tolist()
        if seq:
            rows.append(dict(recording=rec, from_screen="(start)", to_screen=seq[0]))
        for a, b in zip(seq[:-1], seq[1:]):
            if a != b:
                rows.append(dict(recording=rec, from_screen=a, to_screen=b))
    t = pd.DataFrame(rows, columns=["recording", "from_screen", "to_screen"])
    if t.empty:
        return
    counts = t.groupby(["from_screen", "to_screen"]).agg(transitions=("recording", "size"), participants=("recording", "nunique")).reset_index()
    counts.sort_values("transitions", ascending=False).to_csv(out_dir / "screen_transitions.csv", index=False)
    screens = sorted(set(t["to_screen"]) | (set(t["from_screen"]) - {"(start)"}))
    frm = ["(start)"] + screens
    M = np.zeros((len(frm), len(screens)), int)
    for _, r in counts.iterrows():
        M[frm.index(r["from_screen"]), screens.index(r["to_screen"])] = r["transitions"]
    fig, ax = plt.subplots(figsize=(1.0 + 0.62 * len(screens), 1.0 + 0.5 * len(frm)), dpi=150)
    ax.imshow(M, cmap="Blues", aspect="auto")
    for i in range(len(frm)):
        for j in range(len(screens)):
            if M[i, j]:
                ax.text(j, i, str(M[i, j]), ha="center", va="center", fontsize=8,
                        color="white" if M[i, j] > 0.6 * M.max() else "#1d2330")
    ax.set_xticks(range(len(screens)), screens, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(frm)), frm, fontsize=7)
    ax.set_xlabel("to screen", fontsize=8)
    ax.set_ylabel("from screen", fontsize=8)
    ax.set_title("Screen flow (all recordings)\nnumber of times people went from a screen to the next", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_dir / "consolidated" / "screen_flow.png", bbox_inches="tight")
    plt.close(fig)


def timelines(df: pd.DataFrame, visits: pd.DataFrame, out_dir: Path):
    """Which screen each participant was on over time; grey ticks = fixations that could not be used."""
    recs = sorted(df["recording"].unique(), key=str)
    screens = sorted(visits["screen"].unique()) if len(visits) else []
    col = {s: _rgb(i) for i, s in enumerate(screens)}
    fig, ax = plt.subplots(figsize=(12, 0.9 + 0.42 * len(recs)), dpi=150)
    for y, rec in enumerate(recs):
        v = visits[visits["recording"] == rec]
        for _, r in v.iterrows():
            ax.broken_barh([(r["start_ms"] / 60000, max(r["duration_ms"], 200) / 60000)], (y - 0.35, 0.7),
                           facecolors=col[r["screen"]], edgecolor="white", linewidth=0.3)
        lost = df[(df["recording"] == rec) & (df["status"] != "mapped")]
        if len(lost):
            ax.scatter(lost["start_ms"] / 60000, np.full(len(lost), y + 0.43), marker="|", s=10, color="#9aa3af", linewidths=0.6)
    ax.set_yticks(range(len(recs)), recs, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("minutes into recording", fontsize=8)
    ax.tick_params(axis="x", labelsize=8)
    ax.set_title("Screen timeline per recording (grey ticks: fixations not on a screen / not mapped)", fontsize=9)
    handles = [plt.Rectangle((0, 0), 1, 1, color=col[s]) for s in screens]
    ax.legend(handles, screens, loc="upper center", bbox_to_anchor=(0.5, -0.25 - 1.2 / (0.9 + 0.42 * len(recs))), ncol=min(6, len(screens) or 1), fontsize=7, frameon=False)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_dir / "consolidated" / "timeline.png", bbox_inches="tight")
    plt.close(fig)


def dwell_chart(ok: pd.DataFrame, shots, out_dir: Path):
    """Seconds of attention per screen, split by participant."""
    screens = sorted(shots)
    parts = sorted(ok["participant"].unique(), key=str)
    piv = ok.pivot_table(index="screen", columns="participant", values="duration_ms", aggfunc="sum", fill_value=0).reindex(screens, fill_value=0) / 1000
    fig, ax = plt.subplots(figsize=(9, 0.8 + 0.38 * len(screens)), dpi=150)
    left = np.zeros(len(screens))
    for i, p in enumerate(parts):
        vals = piv[p].to_numpy() if p in piv else np.zeros(len(screens))
        ax.barh(range(len(screens)), vals, left=left, color=_rgb(i), label=str(p), height=0.7)
        left += vals
    for y, tot in enumerate(left):
        n = int((piv.iloc[y] > 0).sum()) if len(piv) else 0
        ax.text(tot, y, f"  {tot:.0f} s  ({n} people)", va="center", fontsize=7, color="#4a5568")
    ax.set_yticks(range(len(screens)), screens, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("seconds of fixation (all recordings)", fontsize=8)
    ax.set_title("Attention per screen", fontsize=9)
    ax.legend(fontsize=6, ncol=2, frameon=False, loc="lower right")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.set_xlim(0, max(1.0, left.max()) * 1.25)
    fig.tight_layout()
    fig.savefig(out_dir / "consolidated" / "attention_per_screen.png", bbox_inches="tight")
    plt.close(fig)


def gaze_plot(img, g, visits):
    """Tobii-style gaze plot: every visit's fixations in order, one colour per participant."""
    out = img.copy()
    s = img.shape[1] / 400.0
    parts = sorted(g["participant"].unique(), key=str)
    pidx = {p: i for i, p in enumerate(parts)}
    for _, v in visits.iterrows():
        f = g[(g["recording"] == v["recording"]) & (g["start_ms"] >= v["start_ms"]) & (g["start_ms"] < v["end_ms"])].sort_values("start_ms")
        if f.empty:
            continue
        c = _bgr(pidx[v["participant"]])
        pts = f[["ref_x", "ref_y"]].to_numpy().astype(int)
        for a, b in zip(pts[:-1], pts[1:]):
            cv2.line(out, tuple(a), tuple(b), c, max(1, int(1.2 * s)), cv2.LINE_AA)
        for n, ((x, y), d) in enumerate(zip(pts, f["duration_ms"]), 1):
            r = int((5 + np.sqrt(max(d, 0)) * 0.45) * s)
            ov = out.copy()
            cv2.circle(ov, (x, y), r, c, -1, cv2.LINE_AA)
            out = cv2.addWeighted(ov, 0.55, out, 0.45, 0)
            cv2.circle(out, (x, y), r, (255, 255, 255), max(1, int(0.8 * s)), cv2.LINE_AA)
            if r > 7 * s:
                cv2.putText(out, str(n), (x - int(r * 0.45), y + int(r * 0.35)), cv2.FONT_HERSHEY_SIMPLEX, 0.32 * s,
                            (255, 255, 255), max(1, int(s)), cv2.LINE_AA)
    # legend
    y = int(12 * s)
    for p in parts:
        cv2.rectangle(out, (int(4 * s), y - int(9 * s)), (int(4 * s) + int(10 * s) + int(7 * s * len(str(p))), y + int(4 * s)), (255, 255, 255), -1)
        cv2.circle(out, (int(9 * s), y - int(3 * s)), int(4 * s), _bgr(pidx[p]), -1, cv2.LINE_AA)
        cv2.putText(out, str(p), (int(16 * s), y), cv2.FONT_HERSHEY_SIMPLEX, 0.33 * s, (20, 20, 20), max(1, int(s)), cv2.LINE_AA)
        y += int(15 * s)
    return out
