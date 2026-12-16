"""Glasses 3 recording folders: scan + fixation detection on a tiny synthetic recording."""
import gzip
import json

import cv2
import numpy as np

from eyemap.g3 import fixations_from_folder, scan


def _make(folder, name="Test Person"):
    (folder / "meta").mkdir(parents=True)
    w, h = 640, 360
    vw = cv2.VideoWriter(str(folder / "scenevideo.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 25, (w, h))
    for _ in range(50):
        vw.write(np.zeros((h, w, 3), np.uint8))
    vw.release()
    (folder / "meta" / "participant").write_text(name)
    # three fixations (0-0.5 s, 0.6-1.1 s, 1.2-1.7 s) joined by 40 ms jumps, 100 Hz, a blink at 0.9 s
    pts = [(0.2, 0.3), (0.7, 0.6), (0.4, 0.8)]
    with gzip.open(folder / "gazedata.gz", "wt") as f:
        for i in range(0, 180):
            t = i / 100
            k = min(int(t // 0.6), 2)
            x, y = pts[k]
            in_jump = (t % 0.6) >= 0.5 and k < 2
            if in_jump:
                a = ((t % 0.6) - 0.5) / 0.1
                x, y = x + a * (pts[k + 1][0] - x), y + a * (pts[k + 1][1] - y)
            data = {} if 0.9 <= t < 0.93 else {"gaze2d": [x, y]}
            f.write(json.dumps({"type": "gaze", "timestamp": t, "data": data}) + "\n")


def test_fixations_and_scan(tmp_path):
    rec = tmp_path / "rec" / "20261029T092304Z"
    _make(rec)
    f = fixations_from_folder(rec)
    assert len(f) == 3
    assert np.allclose(f["x"] / 640, [0.2, 0.7, 0.4], atol=0.01) and np.allclose(f["y"] / 360, [0.3, 0.6, 0.8], atol=0.01)
    assert (f["duration_ms"] > 300).all() and f["start_ms"].is_monotonic_increasing
    recs, overview = scan(tmp_path / "rec")
    assert len(recs) == 1 and recs[0]["name"] == "Test Person" and overview.iloc[0]["valid_gaze_pct"] > 95


def test_scan_skips_a_recording_whose_eyes_were_never_tracked(tmp_path, capsys):
    import pytest

    good, bad = tmp_path / "rec" / "20261029T092304Z", tmp_path / "rec" / "20261028T064254Z"
    _make(good)
    _make(bad, name="Short test")
    with gzip.open(bad / "gazedata.gz", "wt") as f:                       # 622 samples, none with a gaze point
        for i in range(622):
            f.write(json.dumps({"type": "gaze", "timestamp": i / 100, "data": {}}) + "\n")
    recs, overview = scan(tmp_path / "rec")
    assert [r["name"] for r in recs] == ["Test Person"]                   # the good one is still found
    assert "skipping recording folder '20261028T064254Z'" in capsys.readouterr().out
    assert overview["note"].fillna("").str.contains("SKIPPED").sum() == 1
    only_bad = tmp_path / "rec2"
    _make(only_bad / "20261028T064254Z")
    with gzip.open(only_bad / "20261028T064254Z" / "gazedata.gz", "wt") as f:
        f.write(json.dumps({"type": "gaze", "timestamp": 0.0, "data": {}}) + "\n")
    with pytest.raises(ValueError, match="None of the recording folders"):
        scan(only_bad)
