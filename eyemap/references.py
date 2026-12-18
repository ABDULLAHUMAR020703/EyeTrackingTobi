"""Reference UI screenshots: features plus 'uniqueness' weights for similar screens."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

IMG_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}


def imread(path: Path):
    # np.fromfile + imdecode handles non-ASCII Windows paths
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"Cannot read image {path}")
    return img


def imwrite(path: Path, img, quality: int = 90):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ext = path.suffix.lower() or ".png"
    params = [cv2.IMWRITE_JPEG_QUALITY, quality] if ext in (".jpg", ".jpeg") else []
    ok, buf = cv2.imencode(ext, img, params)
    if not ok:
        raise IOError(f"Cannot encode {path}")
    buf.tofile(str(path))


_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))


def preprocess(img_bgr, use_clahe: bool):
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY) if img_bgr.ndim == 3 else img_bgr
    return _CLAHE.apply(gray) if use_clahe else gray


@dataclass
class Reference:
    name: str
    image: np.ndarray  # full-resolution BGR screenshot
    pts: np.ndarray  # (N, 2) keypoint positions in full-resolution screenshot pixels
    desc: np.ndarray  # (N, 128) float32
    weights: np.ndarray  # (N,) 1.0 = unique to this screen, shared_weight = also on other screens
    lookalikes: set = None  # indices of screens sharing most of this screen's features (same size)

    @property
    def w(self):
        return self.image.shape[1]

    @property
    def h(self):
        return self.image.shape[0]


def load_references(folder: Path, mcfg: dict, exclude=()) -> list[Reference]:
    """exclude: screen names (file stems) to leave out, e.g. screens made from one participant's video that other recordings must not see."""
    folder = Path(folder)
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in IMG_EXT and p.stem not in set(exclude))
    if not files:
        raise FileNotFoundError(f"No screenshots found in {folder}")
    sift = cv2.SIFT_create(nfeatures=mcfg["ref_features"])
    refs = []
    for p in files:
        img = imread(p)
        h, w = img.shape[:2]
        # Size by WIDTH: a long scrolling Figma frame must not be shrunk to a sliver.
        base = min(1.0, mcfg["ref_width"] / w, mcfg.get("ref_max_height", 6000) / h)
        all_pts, all_desc = [], []
        # Several scales: in the scene video the phone is small, so fine detail of a 3x Figma export
        # never shows up there. Features from a smaller copy match what the camera actually sees.
        for f in mcfg.get("ref_scales", [1.0]):
            scale = base * float(f)
            small = cv2.resize(img, (max(8, int(w * scale)), max(8, int(h * scale))), interpolation=cv2.INTER_AREA) if scale < 1 else img
            kps, desc = sift.detectAndCompute(preprocess(small, mcfg["clahe"]), None)
            if desc is None or not len(kps):
                continue
            all_pts.append(np.array([k.pt for k in kps], np.float32).reshape(-1, 2) / min(scale, 1.0))
            all_desc.append(desc.astype(np.float32))
        pts = np.vstack(all_pts) if all_pts else np.zeros((0, 2), np.float32)
        desc = np.vstack(all_desc) if all_desc else np.zeros((0, 128), np.float32)
        if len(desc) < 20:
            print(f"WARNING: screenshot '{p.name}' has very few features ({len(desc)}); it will be hard to match.")
        refs.append(Reference(p.stem, img, pts, desc, np.ones(len(pts), np.float32), set()))
    _compute_uniqueness(refs, mcfg["shared_weight"])
    return refs


def _compute_uniqueness(refs: list[Reference], shared_weight: float, ratio: float = 0.8, lookalike_frac: float = 0.3):
    """Down-weight features that also appear on another screen (shared headers, nav bars...),
    and record look-alike screens (same size, many shared features) for the twin check."""
    for i, ri in enumerate(refs):
        if len(ri.desc) < 2:
            continue
        shared = np.zeros(len(ri.desc), bool)
        for j, rj in enumerate(refs):
            if i == j or len(rj.desc) < 2:
                continue
            from .matcher import ratio_matches

            m = cv2.BFMatcher(cv2.NORM_L2).knnMatch(ri.desc, rj.desc, k=4)
            pair = np.zeros(len(ri.desc), bool)
            for a in ratio_matches(m, rj.pts, ratio, 0.012 * rj.w):
                pair[a.queryIdx] = True
            shared |= pair
            if pair.mean() >= lookalike_frac and ri.image.shape == rj.image.shape:
                ri.lookalikes.add(j)
        ri.weights[shared] = shared_weight
    for r in refs:
        if r.lookalikes:
            print(f"  look-alikes of {r.name}: {', '.join(refs[j].name for j in sorted(r.lookalikes))}")
