"""Synthetic test data: fake app screens (some nearly identical), a scene-camera-like
video of a moving, tilted phone, a Pro Lab-style gaze export, and ground truth.

Lets you check the pipeline end-to-end before using real recordings.
"""
from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import yaml

from .references import imwrite

WORDS = ("offer save points reward balance card shop order deliver track coffee voucher gift price "
         "total profile wallet history help settings bonus fresh daily weekly member gold silver").split()
TITLES = ["Home", "Rewards", "Reward details", "Wallet", "Wallet history", "Profile"]


def _text(img, txt, org, scale=0.55, color=(40, 40, 40), th=1):
    cv2.putText(img, txt, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def make_screens(rng, w=390, h=844):
    def base():
        img = np.full((h, w, 3), 248, np.uint8)
        cv2.rectangle(img, (0, 0), (w, 70), (120, 60, 20), -1)
        _text(img, "RewardApp", (16, 45), 0.9, (255, 255, 255), 2)
        cv2.circle(img, (w - 30, 36), 14, (255, 255, 255), 2)
        cv2.rectangle(img, (0, h - 70), (w, h), (235, 235, 235), -1)
        for i, lab in enumerate(["Home", "Shop", "Wallet", "Me"]):
            cx = int((i + 0.5) * w / 4)
            cv2.rectangle(img, (cx - 12, h - 58), (cx + 12, h - 34), (120, 60, 20), 2)
            _text(img, lab, (cx - 20, h - 14), 0.45)
        return img

    def card(img, y, seed):
        r = np.random.default_rng(seed)
        cv2.rectangle(img, (14, y), (w - 14, y + 118), (255, 255, 255), -1)
        cv2.rectangle(img, (14, y), (w - 14, y + 118), (210, 210, 210), 1)
        thumb = r.integers(0, 255, (3,)).tolist()
        cv2.rectangle(img, (24, y + 10), (124, y + 108), thumb, -1)
        for _ in range(4):
            c = tuple(int(v) for v in r.integers(0, 255, 3))
            cv2.circle(img, (int(r.integers(34, 114)), int(y + r.integers(20, 98))), int(r.integers(6, 22)), c, -1)
        _text(img, " ".join(r.choice(WORDS, 2)).title(), (136, y + 34), 0.6, (20, 20, 20), 2)
        _text(img, " ".join(r.choice(WORDS, 3)), (136, y + 62))
        _text(img, f"{int(r.integers(1, 999))} pts", (136, y + 92), 0.55, (0, 120, 0), 2)

    screens = {}
    card_seeds = rng.integers(0, 10**6, size=(6, 5))
    for k, title in enumerate(TITLES):
        img = base()
        _text(img, title, (16, 115), 1.0, (20, 20, 20), 2)
        seeds = card_seeds[k].copy()
        # near-duplicate pairs: (1,2) and (3,4) share most cards, only title + first card differ
        if k in (2, 4):
            seeds[1:] = card_seeds[k - 1][1:]
        for c in range(5):
            card(img, 140 + c * 128, int(seeds[c]))
        screens[f"{k + 1:02d}_{title.replace(' ', '_').lower()}"] = img
    return screens


def generate(out_dir, duration_s=60, fps=25, seed=1, size=(1280, 720), gaze_overlay=True, participants=2, hard=False):
    """hard=True: closer to real footage - 1080p scene camera, phone small in the frame, motion blur,
    screenshots exported from Figma at 3x."""
    out_dir = Path(out_dir)
    screens = make_screens(np.random.default_rng(1234))
    names = list(screens)
    if hard:
        size = (1920, 1080)
    for n, img in screens.items():
        exp = cv2.resize(img, (img.shape[1] * 3, img.shape[0] * 3), interpolation=cv2.INTER_CUBIC) if hard else img
        imwrite(out_dir / "screens" / f"{n}.png", exp)
    recs, total = [], 0
    for k in range(participants):
        pid = f"P{k + 1:02d}"
        total += _record(out_dir / pid, screens, names, duration_s, fps, seed + k, size, gaze_overlay, pid, hard)
        recs.append({"name": pid, "participant": pid, "video": f"{pid}/scenevideo.mp4", "gaze": f"{pid}/prolab_export.tsv"})
    cfg = {
        "references_dir": "screens",
        "output_dir": "output",
        "recordings": recs,
        "aois": {names[0]: [{"name": "first_card", "x": 14, "y": 140, "w": 362, "h": 118}],
                 names[1]: [{"name": "title", "x": 0, "y": 75, "w": 390, "h": 55}, {"name": "nav_bar", "x": 0, "y": 774, "w": 390, "h": 70}]},
        "tois": [{"name": "first_30s", "start_ms": 0, "end_ms": 30000}],
    }
    with open(out_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    print(f"Synthetic data written to {out_dir} ({participants} participants, {total} fixations, {len(names)} screens)")
    return out_dir


def _record(out_dir, screens, names, duration_s, fps, seed, size, gaze_overlay, pid, hard=False):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    W, H = size
    bg = cv2.GaussianBlur(rng.integers(60, 200, (H, W, 3)).astype(np.uint8), (0, 0), 6)
    for _ in range(25):
        c = tuple(int(v) for v in rng.integers(30, 220, 3))
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        cv2.rectangle(bg, (x, y), (x + int(rng.integers(30, 200)), y + int(rng.integers(30, 200))), c, -1)

    # screen timeline: visit screens, sometimes look away (phone out of view)
    segs, t = [], 0.0
    order = [0, 1, 2, 1, 2, 3, 4, 3, 5, 0, 2, 4]
    i = 0
    while t < duration_s:
        if rng.random() < 0.12:
            d = float(rng.uniform(1.0, 2.0))
            segs.append((t, t + d, None))
        else:
            d = float(rng.uniform(3.5, 7.0))
            segs.append((t, t + d, names[order[i % len(order)]]))
            i += 1
        t += d

    def screen_at(tt):
        for a, b, n in segs:
            if a <= tt < b:
                return n
        return segs[-1][2]

    sw, sh = 390, 844
    src_q = np.float32([[0, 0], [sw, 0], [sw, sh], [0, sh]])

    def pose(tt):
        cx = W / 2 + 90 * np.sin(0.35 * tt) + 20 * np.sin(1.7 * tt)
        cy = H / 2 + 30 * np.sin(0.5 * tt + 1)
        ph = (330 + 50 * np.sin(0.2 * tt)) if hard else (470 + 40 * np.sin(0.2 * tt))
        pw = ph * sw / sh
        ang = np.deg2rad(7 * np.sin(0.45 * tt))
        top = 0.9 + 0.07 * np.sin(0.3 * tt + 2)  # keystone (tilt)
        q = np.float32([[-pw / 2 * top, -ph / 2], [pw / 2 * top, -ph / 2], [pw / 2, ph / 2], [-pw / 2, ph / 2]])
        R = np.float32([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        q = q @ R.T + np.float32([cx, cy])
        return cv2.getPerspectiveTransform(src_q, q.astype(np.float32)), q

    # gaze: fixations on the screen (sometimes just outside it), 50 Hz samples
    rows, truth, t, k = [], [], 0.08, 0
    fix_spans = []
    hz = 50.0
    while t < duration_s - 0.7:
        dur = float(rng.uniform(0.15, 0.6))
        mid = t + dur / 2
        n = screen_at(mid)
        if n is None:
            fx, fy = float(rng.uniform(50, W - 50)), float(rng.uniform(50, H - 50))
            tr = dict(screen="", x=np.nan, y=np.nan)
        else:
            if rng.random() < 0.1:
                rx, ry = float(rng.choice([-40.0, sw + 40.0])), float(rng.uniform(0, sh))
            else:
                rx, ry = float(rng.uniform(15, sw - 15)), float(rng.uniform(15, sh - 15))
            Hm, _ = pose(mid)
            fx, fy = cv2.perspectiveTransform(np.float32([[[rx, ry]]]), Hm)[0, 0].tolist()
            tr = dict(screen=n, x=rx * (3 if hard else 1), y=ry * (3 if hard else 1))
        k += 1
        fix_spans.append((t, t + dur, fx, fy))
        ts = np.arange(np.ceil(t * hz), np.floor((t + dur) * hz) + 1) / hz
        for s in ts:
            rows.append({
                "Recording name": pid, "Recording timestamp [ms]": round(s * 1000, 1),
                "Gaze point X": round(fx + rng.normal(0, 2), 1), "Gaze point Y": round(fy + rng.normal(0, 2), 1),
                "Eye movement type": "Fixation", "Gaze event duration [ms]": round(dur * 1000),
                "Eye movement type index": k, "Fixation point X": round(fx), "Fixation point Y": round(fy),
            })
        truth.append(dict(start_ms=round(ts[0] * 1000, 1) if len(ts) else t * 1000, **tr))
        sac = float(rng.uniform(0.03, 0.07))
        for s in np.arange(np.ceil((t + dur) * hz) + 1, np.floor((t + dur + sac) * hz) + 1) / hz:
            rows.append({"Recording name": pid, "Recording timestamp [ms]": round(s * 1000, 1),
                         "Gaze point X": "", "Gaze point Y": "", "Eye movement type": "Saccade",
                         "Gaze event duration [ms]": round(sac * 1000), "Eye movement type index": k,
                         "Fixation point X": "", "Fixation point Y": ""})
        t += dur + sac
    vid_path = out_dir / "scenevideo.mp4"
    vw = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    n_frames = int(duration_s * fps)
    for f in range(n_frames):
        tt = f / fps
        frame = bg.copy()
        n = screen_at(tt)
        if n is not None:
            Hm, q = pose(tt)
            bezel = q + (q - q.mean(0)) * 0.06
            cv2.fillConvexPoly(frame, bezel.astype(np.int32), (25, 25, 25))
            warped = cv2.warpPerspective(screens[n], Hm, (W, H))
            mask = cv2.warpPerspective(np.full((sh, sw), 255, np.uint8), Hm, (W, H))
            frame[mask > 0] = warped[mask > 0]
        if gaze_overlay:
            for (fa, fb, gx, gy) in fix_spans:
                if fa <= tt <= fb:
                    cv2.circle(frame, (int(gx), int(gy)), 22, (0, 0, 255), 3, cv2.LINE_AA)
                    break
        frame = cv2.convertScaleAbs(frame, alpha=1.12, beta=12)  # screen glare / over-exposure
        frame = cv2.GaussianBlur(frame, (0, 0), 1.1)
        if hard and (0.5 + 0.5 * np.sin(1.3 * tt)) > 0.75:  # head turns: motion blur bursts
            k = np.zeros((9, 9), np.float32)
            k[4, :] = 1 / 9
            frame = cv2.filter2D(frame, -1, k)
        frame = np.clip(frame + rng.normal(0, 4, frame.shape), 0, 255).astype(np.uint8)
        vw.write(frame)
    vw.release()

    pd.DataFrame(rows).to_csv(out_dir / "prolab_export.tsv", sep="\t", index=False)
    pd.DataFrame(truth).to_csv(out_dir / "ground_truth.csv", index=False)
    return len(truth)
