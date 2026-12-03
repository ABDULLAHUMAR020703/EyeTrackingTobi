"""Telling near-identical screens apart ("twin check").

Feature matching says *where* the phone screen is, but two screens that share a header, nav bar and
most cards look almost the same to it. Here we align the video frame to each candidate screenshot and
compare pixels only where the two screenshots actually differ (e.g. title, first card). Normalised
cross-correlation is insensitive to brightness/contrast changes such as screen glare.
"""
from __future__ import annotations

import cv2
import numpy as np


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def _ncc(a, b) -> float:
    a = a.astype(np.float32) - a.mean()
    b = b.astype(np.float32) - b.mean()
    d = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 1e-6 else 0.0


def _screen_width_in_frame(H, w, h) -> float:
    q = cv2.perspectiveTransform(np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2), H).reshape(-1, 2)
    return float((np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2)


def pixel_vote(frame, ref_a, ref_b, cand_a, cand_b, gaze_xy, mask_r, min_px=80):
    """Return (ncc_a, ncc_b) on the pixels where screenshots A and B differ, or None if undecidable."""
    if frame is None or cand_a.H is None or cand_b.H is None or ref_a.image.shape != ref_b.image.shape:
        return None
    h, w = ref_a.image.shape[:2]
    A, B = _gray(ref_a.image), _gray(ref_b.image)
    # match the screenshots' sharpness to how small the phone appears in the video
    factor = w / max(_screen_width_in_frame(cand_a.H, w, h), 1.0)
    if factor > 1.2:
        k = 0.5 * factor
        A, B = cv2.GaussianBlur(A, (0, 0), k), cv2.GaussianBlur(B, (0, 0), k)
    diff = cv2.absdiff(A, B) > 30
    if diff.sum() < min_px:
        return None  # identical screens: nothing to compare
    diff = cv2.dilate(diff.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0

    fg = _gray(frame)
    ones = np.full(fg.shape, 255, np.uint8)
    out = []
    for cand in (cand_a, cand_b):
        Hinv = np.linalg.inv(cand.H)
        warped = cv2.warpPerspective(fg, Hinv, (w, h), flags=cv2.INTER_LINEAR)
        valid = cv2.warpPerspective(ones, Hinv, (w, h), flags=cv2.INTER_NEAREST) > 0
        if mask_r > 0 and np.all(np.isfinite(gaze_xy)):
            # hide the burned-in gaze marker (radius converted from frame px to screenshot px)
            g = np.float32([[gaze_xy], [[gaze_xy[0] + mask_r, gaze_xy[1]]]])
            p = cv2.perspectiveTransform(g, Hinv).reshape(-1, 2)
            r = int(np.linalg.norm(p[1] - p[0])) + 2
            marker = np.zeros((h, w), np.uint8)
            cv2.circle(marker, (int(p[0][0]), int(p[0][1])), r, 1, -1)
            valid &= marker == 0
        out.append((warped, valid))
    m = diff & out[0][1] & out[1][1]
    if m.sum() < min_px:
        return None
    return _ncc(out[0][0][m], A[m]), _ncc(out[1][0][m], B[m])


def twin_check(frame, s, rivals, best_i, refs, gaze_xy, mask_r, decisive=0.1):
    """Decide between chosen screen s and its look-alikes.

    Returns (winner, margin) where winner is s, a rival, or None (undecided).
    """
    diffs = {}
    for r in rivals:
        v = pixel_vote(frame, refs[s], refs[r], best_i[s], best_i[r], gaze_xy, mask_r)
        if v is not None:
            diffs[r] = v[0] - v[1]  # >0: chosen screen fits better
    if not diffs:
        return None, 0.0
    worst = min(diffs, key=diffs.get)
    if diffs[worst] < -decisive:
        return worst, -diffs[worst]
    if all(d > decisive for d in diffs.values()):
        return s, min(diffs.values())
    return None, 0.0
