"""Rescue fixations that feature matching could not map (motion blur, glare, phone far away).

Idea: a nearby fixation was mapped confidently, so we know roughly where the phone was. Starting from
that position, the screenshot is aligned to the blurred frame by direct pixel alignment (ECC), which
works on whole-image brightness patterns and tolerates blur far better than keypoint matching.
Each candidate screen (the screens of the neighbouring fixations and their look-alikes) is tried;
the alignment quality (correlation) decides, and a weak or ambiguous result is never accepted.
"""
from __future__ import annotations

import cv2
import numpy as np

from .matcher import plausible


def _gray(img):
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img


def ecc_align(frame, ref_img, H0, gaze_xy=None, mask_r=0, work_h=360, min_area=2500):
    """Refine homography H0 (screenshot -> frame). Returns (H, correlation) or (None, 0)."""
    h, w = ref_img.shape[:2]
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    try:
        q = cv2.perspectiveTransform(corners, H0).reshape(-1, 2)
    except cv2.error:
        return None, 0.0
    if not np.all(np.isfinite(q)):
        return None, 0.0
    FH, FW = frame.shape[:2]
    qh = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))
    if qh < 40:
        return None, 0.0
    # crop around where the phone was, with room for it to have moved
    pad = 0.35 * qh
    x0, y0 = int(max(0, q[:, 0].min() - pad)), int(max(0, q[:, 1].min() - pad))
    x1, y1 = int(min(FW, q[:, 0].max() + pad)), int(min(FH, q[:, 1].max() + pad))
    if x1 - x0 < 40 or y1 - y0 < 40:
        return None, 0.0
    f = min(1.0, work_h / qh)  # work at a resolution where the screen is ~work_h px tall
    crop = _gray(frame[y0:y1, x0:x1])
    inp = cv2.resize(crop, None, fx=f, fy=f, interpolation=cv2.INTER_AREA) if f < 1 else crop
    mask = None
    if mask_r and gaze_xy is not None and np.all(np.isfinite(gaze_xy)):
        mask = np.full(inp.shape, 255, np.uint8)
        cv2.circle(mask, (int((gaze_xy[0] - x0) * f), int((gaze_xy[1] - y0) * f)), int(mask_r * f) + 2, 0, -1)
    st = (qh * f) / h  # template scale: screenshot at the same resolution as the phone in the crop
    tw, th = max(16, int(w * st)), max(16, int(h * st))
    if tw * th > 2_500_000:
        return None, 0.0
    tmpl = cv2.resize(_gray(ref_img), (tw, th), interpolation=cv2.INTER_AREA)
    A = np.array([[f, 0, -f * x0], [0, f, -f * y0], [0, 0, 1]], np.float64)
    S = np.diag([tw / w, th / h, 1.0])
    W = A @ H0 @ np.linalg.inv(S)
    W = (W / W[2, 2]).astype(np.float32)
    crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 80, 1e-5)
    try:
        # coarse level first (wider reach when the phone moved), then full working resolution
        D = np.diag([0.5, 0.5, 1.0]).astype(np.float32)
        Wc = D @ W @ np.linalg.inv(D)
        tc = cv2.resize(tmpl, (max(8, tw // 2), max(8, th // 2)), interpolation=cv2.INTER_AREA)
        ic = cv2.resize(inp, (max(8, inp.shape[1] // 2), max(8, inp.shape[0] // 2)), interpolation=cv2.INTER_AREA)
        mc = cv2.resize(mask, (ic.shape[1], ic.shape[0]), interpolation=cv2.INTER_NEAREST) if mask is not None else None
        _, Wc = cv2.findTransformECC(tc, ic, Wc.astype(np.float32), cv2.MOTION_HOMOGRAPHY, crit, mc, 5)
        W = (np.linalg.inv(D) @ Wc @ D).astype(np.float32)
        cc, W = cv2.findTransformECC(tmpl, inp, W, cv2.MOTION_HOMOGRAPHY, crit, mask, 5)
    except cv2.error:
        return None, 0.0
    H = np.linalg.inv(A) @ W.astype(np.float64) @ S
    H /= H[2, 2]
    if not plausible(H, w, h, min_area):
        return None, 0.0
    # independent quality score: correlation of the aligned screenshot with the frame, ignoring the
    # gaze marker (ECC's own value is computed on smoothed images and is a little optimistic)
    warped = cv2.warpPerspective(tmpl, W, (inp.shape[1], inp.shape[0]), flags=cv2.INTER_LINEAR)
    valid = cv2.warpPerspective(np.full_like(tmpl, 255), W, (inp.shape[1], inp.shape[0]), flags=cv2.INTER_NEAREST) > 0
    if mask is not None:
        valid &= mask > 0
    if valid.sum() < 0.3 * tw * th * abs(np.linalg.det(W[:2, :2])):  # most of the screen must be in view
        return None, 0.0
    a = cv2.GaussianBlur(inp, (0, 0), 1.5)[valid].astype(np.float32)
    b = cv2.GaussianBlur(warped, (0, 0), 1.5)[valid].astype(np.float32)
    a -= a.mean()
    b -= b.mean()
    den = float(np.sqrt((a * a).sum() * (b * b).sum()))
    return H, (float((a * b).sum() / den) if den > 0 else 0.0)
