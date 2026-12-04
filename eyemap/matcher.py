"""Match one scene-camera frame against the reference screenshots and map the gaze point.

Two matchers share the same geometry/scoring code:
  * SiftMatcher       - OpenCV SIFT + FLANN. Fast on CPU, used for every fixation.
  * LightGlueMatcher  - SuperPoint + LightGlue (deep learning, CPU). Slower but more robust to blur,
                        glare and low resolution. Used only to re-check hard fixations.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .references import Reference, preprocess

_FLANN_INDEX = dict(algorithm=1, trees=5)  # KD-tree for SIFT
_FLANN_SEARCH = dict(checks=48)


@dataclass
class Candidate:
    score: float  # sum of uniqueness weights of RANSAC inliers
    inliers: int
    unique: int  # inliers on features that exist only on this screen
    ref_x: float
    ref_y: float
    inside: bool  # gaze falls inside the screenshot
    method: str = "sift"
    H: np.ndarray | None = None  # screenshot -> frame homography


def _flann(desc):
    m = cv2.FlannBasedMatcher(_FLANN_INDEX, _FLANN_SEARCH)
    m.add([desc])
    m.train()
    return m


def ratio_matches(knn, ref_pts, ratio, same_px, ref_ids=None):
    """Lowe ratio test that tolerates duplicates: the same screenshot spot is described at several
    scales, so a 'second best' at (almost) the same position of the same screen is not a competitor."""
    good = []
    for m in knn:
        if not m:
            continue
        a = m[0]
        rival = None
        for b in m[1:]:
            other_screen = ref_ids is not None and ref_ids[b.trainIdx] != ref_ids[a.trainIdx]
            if ref_pts is None or other_screen or np.hypot(*(ref_pts[b.trainIdx] - ref_pts[a.trainIdx])) > same_px:
                rival = b
                break
        if rival is None or a.distance < ratio * rival.distance:
            good.append(a)
    return good


def _signed_area(q):
    x, y = q[:, 0], q[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def crop_roi(frame, gaze_xy, roi):
    H, W = frame.shape[:2]
    gx, gy = gaze_xy
    if roi > 0 and np.isfinite(gx) and np.isfinite(gy):
        x0 = int(np.clip(gx - roi / 2, 0, max(0, W - roi)))
        y0 = int(np.clip(gy - roi / 2, 0, max(0, H - roi)))
        return frame[y0 : y0 + roi, x0 : x0 + roi], x0, y0
    return frame, 0, 0


def plausible(H, w, h, min_area) -> bool:
    corners = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
    q = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    if not np.all(np.isfinite(q)) or not cv2.isContourConvex(q.astype(np.float32)):
        return False
    a = _signed_area(q)
    if abs(a) < min_area or np.sign(a) != np.sign(_signed_area(corners.reshape(-1, 2))):
        return False  # too small or mirrored
    s = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
    if s.min() < 1 or max(s[0] / s[2], s[2] / s[0], s[1] / s[3], s[3] / s[1]) > 4:
        return False  # extreme perspective -> almost surely a wrong match
    return True


def estimate(src, dst, weights, ref_w, ref_h, gaze_xy, c, method) -> Candidate | None:
    """src: screenshot points, dst: frame points (matched pairs). Returns a Candidate or None."""
    if len(src) < c["min_inliers"]:
        return None
    H, mask = cv2.findHomography(src.astype(np.float32), dst.astype(np.float32), cv2.USAC_MAGSAC, c["ransac_reproj_px"])
    if H is None or mask is None:
        return None
    inl = mask.ravel().astype(bool)
    n_in = int(inl.sum())
    if n_in < c["min_inliers"] or not plausible(H, ref_w, ref_h, c["min_screen_area_px"]):
        return None
    try:
        Hinv = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return None
    p = cv2.perspectiveTransform(np.float32([[gaze_xy]]), Hinv)[0, 0]
    mx, my = c["inside_margin_frac"] * ref_w, c["inside_margin_frac"] * ref_h
    inside = bool(-mx <= p[0] <= ref_w + mx and -my <= p[1] <= ref_h + my)
    w_in = weights[inl]
    return Candidate(float(w_in.sum()), n_in, int((w_in >= 0.999).sum()), float(p[0]), float(p[1]), inside, method, H)


class SiftMatcher:
    def __init__(self, refs: list[Reference], mcfg: dict):
        self.refs = refs
        self.cfg = mcfg
        self.sift = cv2.SIFT_create(nfeatures=mcfg["frame_features"])
        usable = [i for i, r in enumerate(refs) if len(r.desc) >= 2]
        self.ref_flann = {i: _flann(refs[i].desc) for i in usable}
        self.all_ref = np.concatenate([np.full(len(refs[i].desc), i) for i in usable])
        self.global_flann = _flann(np.vstack([refs[i].desc for i in usable]))
        self.all_pts = np.vstack([refs[i].pts for i in usable])
        self.same_px = 0.012 * max(r.w for r in refs)

    def match(self, frame, gaze_xy, extra_refs=()) -> dict[int, Candidate]:
        c = self.cfg
        if frame is None:
            return {}
        crop, x0, y0 = crop_roi(frame, gaze_xy, int(c["roi_size"]))
        mask = None
        r = int(c["mask_gaze_radius"])
        if r > 0 and np.all(np.isfinite(gaze_xy)):
            # hide the gaze marker that Pro Lab may have burned into the video
            mask = np.full(crop.shape[:2], 255, np.uint8)
            cv2.circle(mask, (int(gaze_xy[0] - x0), int(gaze_xy[1] - y0)), r, 0, -1)
        up = float(c.get("frame_upscale", 1.0))
        g = preprocess(crop, c["clahe"])
        if up != 1.0:
            g = cv2.resize(g, None, fx=up, fy=up, interpolation=cv2.INTER_CUBIC)
            mask = cv2.resize(mask, None, fx=up, fy=up, interpolation=cv2.INTER_NEAREST) if mask is not None else None
        kps, desc = self.sift.detectAndCompute(g, mask)
        if desc is None or len(kps) < c["min_inliers"]:
            return {}
        fpts = np.array([k.pt for k in kps], np.float32) / up + np.float32([x0, y0])

        # 1) quick vote over all screens to choose which ones to check properly
        votes = np.zeros(len(self.refs))
        for m in ratio_matches(self.global_flann.knnMatch(desc, k=3), self.all_pts, 0.8, self.same_px, self.all_ref):
            votes[self.all_ref[m.trainIdx]] += 1
        cand_ids = set(np.argsort(-votes)[: c["top_k"]].tolist()) | set(extra_refs)

        # 2) per-screen matching + RANSAC homography
        out = {}
        for ri in cand_ids:
            if ri not in self.ref_flann:
                continue
            ref = self.refs[ri]
            good = ratio_matches(self.ref_flann[ri].knnMatch(desc, k=4), ref.pts, c["ratio"], 0.012 * ref.w)
            if len(good) < c["min_inliers"]:
                continue
            ti = np.array([m.trainIdx for m in good])
            qi = np.array([m.queryIdx for m in good])
            cd = estimate(ref.pts[ti], fpts[qi], ref.weights[ti], ref.w, ref.h, gaze_xy, c, "sift")
            if cd is not None:
                out[ri] = cd
        return out


class LightGlueMatcher:
    """SuperPoint + LightGlue on CPU. Needs: pip install torch lightglue (see README)."""

    def __init__(self, refs: list[Reference], mcfg: dict):
        import torch
        from lightglue import LightGlue, SuperPoint

        torch.set_grad_enabled(False)
        import os

        threads = int(mcfg.get("lightglue_threads") or 0) or max(1, (os.cpu_count() or 4) // 2)
        torch.set_num_threads(threads)
        cv2.setNumThreads(1)  # avoid OpenCV and torch fighting over the same cores
        self.torch = torch
        self.refs = refs
        self.cfg = mcfg
        self.size = int(mcfg["lightglue_resize"])
        self.extractor = SuperPoint(max_num_keypoints=int(mcfg["lightglue_max_keypoints"])).eval()
        # depth/width confidence -1 = no early stopping: full accuracy, slower
        self.lg = LightGlue(features="superpoint", depth_confidence=-1, width_confidence=-1).eval()
        print("  LightGlue: extracting SuperPoint features from screenshots ...")
        self.ref_feats = [self._extract(r.image) for r in refs]
        self.ref_weights = self._uniqueness(mcfg["shared_weight"])

    def _extract(self, img_bgr):
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        t = self.torch.from_numpy(rgb).permute(2, 0, 1).float() / 255.0
        return self.extractor.extract(t, resize=self.size)  # keypoints returned in original pixel coords

    def _pairs(self, f0, f1):
        out = self.lg({"image0": f0, "image1": f1})
        m = out["matches"][0].numpy()
        sc = out["scores"][0].numpy()
        return m, sc

    def _uniqueness(self, shared_weight, min_sim=0.75):
        """Fast: mutual nearest neighbours on SuperPoint descriptors between screenshots."""
        descs = [f["descriptors"][0].numpy() for f in self.ref_feats]
        ws = []
        for i, di in enumerate(descs):
            shared = np.zeros(len(di), bool)
            for j, dj in enumerate(descs):
                if i == j or len(dj) == 0 or len(di) == 0:
                    continue
                sim = di @ dj.T
                nn_ij = sim.argmax(1)
                nn_ji = sim.argmax(0)
                mutual = nn_ji[nn_ij] == np.arange(len(di))
                shared |= mutual & (sim[np.arange(len(di)), nn_ij] > min_sim)
            w = np.ones(len(di), np.float32)
            w[shared] = shared_weight
            ws.append(w)
        return ws

    def match(self, frame, gaze_xy, ref_ids) -> dict[int, Candidate]:
        c = self.cfg
        if frame is None:
            return {}
        crop, x0, y0 = crop_roi(frame, gaze_xy, int(c["roi_size"]))
        f0 = self._extract(crop)
        kp0 = f0["keypoints"][0].numpy() + np.float32([x0, y0])
        r = int(c["mask_gaze_radius"])
        if r > 0 and np.all(np.isfinite(gaze_xy)):
            keep = np.hypot(kp0[:, 0] - gaze_xy[0], kp0[:, 1] - gaze_xy[1]) > r
            if not keep.all():
                idx = self.torch.from_numpy(np.nonzero(keep)[0])
                f0 = {k: (v[:, idx] if v.ndim >= 2 and v.shape[1] == len(keep) else v) for k, v in f0.items()}
                kp0 = kp0[keep]
        if len(kp0) < c["min_inliers"]:
            return {}
        out = {}
        for ri in ref_ids:
            ref = self.refs[ri]
            m, _ = self._pairs(f0, self.ref_feats[ri])
            if len(m) < c["min_inliers"]:
                continue
            kp1 = self.ref_feats[ri]["keypoints"][0].numpy()
            cd = estimate(kp1[m[:, 1]], kp0[m[:, 0]], self.ref_weights[ri][m[:, 1]], ref.w, ref.h, gaze_xy, c, "lightglue")
            if cd is not None:
                out[ri] = cd
        return out


def make_lightglue(refs, mcfg):
    try:
        return LightGlueMatcher(refs, mcfg)
    except ImportError:
        print("NOTE: LightGlue not installed - skipping the deep-learning re-check. See README to enable it.")
        return None
