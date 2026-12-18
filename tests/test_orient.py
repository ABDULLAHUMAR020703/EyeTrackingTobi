"""`eyemap orient`: fix grabbed screens that came out sideways, upside down or mirrored."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from eyemap.equate import equate_apply
from eyemap.grab import _order_ok
from eyemap.orient import OrientError, _sha, apply_orientation, orient_apply, orient_page
from eyemap.references import imread, imwrite
from test_equate import SCALE, _answers, _mk_cfg
from test_fix import _find_chrome


def _marked(w=60, h=100):
    """Picture with a distinct colour in every corner, so any turn or mirror is visible."""
    im = np.full((h, w, 3), 128, np.uint8)
    im[:20, :20] = (0, 0, 255)          # top-left red
    im[:20, -20:] = (0, 255, 0)         # top-right green
    im[-20:, -20:] = (255, 0, 0)        # bottom-right blue
    im[-20:, :20] = (0, 255, 255)       # bottom-left yellow
    return im


def _corner_colours(im):
    h, w = im.shape[:2]
    return [tuple(int(v) for v in im[y, x]) for y, x in ((2, 2), (2, w - 3), (h - 3, w - 3), (h - 3, 2))]


def test_clockwise_corner_order_only():
    cw = np.float32([[0, 0], [10, 0], [10, 20], [0, 20]])
    assert _order_ok(cw)
    assert not _order_ok(cw[::-1])                        # the other way round would make a mirror image
    assert not _order_ok(cw[[0, 1, 3, 2]])                # crossing


def test_orientation_semantics():
    im = _marked()
    R, G, B, Y = (0, 0, 255), (0, 255, 0), (255, 0, 0), (0, 255, 255)
    assert _corner_colours(apply_orientation(im, 0, False)) == [R, G, B, Y]
    assert _corner_colours(apply_orientation(im, 0, True)) == [G, R, Y, B]            # mirrored left-right
    assert _corner_colours(apply_orientation(im, 90, False)) == [Y, R, G, B]          # turned clockwise
    assert _corner_colours(apply_orientation(im, 180, False)) == [B, Y, R, G]
    assert _corner_colours(apply_orientation(im, 270, False)) == [G, B, Y, R]
    assert apply_orientation(im, 90, False).shape[:2] == (60, 100)
    assert _corner_colours(apply_orientation(im, 90, True)) == _corner_colours(cv2.rotate(cv2.flip(im, 1), cv2.ROTATE_90_CLOCKWISE))   # mirror first, then turn


def _setup(tmp_path):
    cfg, out = _mk_cfg(tmp_path)
    imwrite(Path(cfg["references_dir"]) / "Home screen - Bob.png", _marked(200, 400))
    (out / "grabs.json").write_text(json.dumps(dict(recording="Bob", grabs=[dict(name="Home screen - Bob"), dict(name="Pay - Bob")])))
    return cfg, out


def _ans(cfg, recording="Bob", **over):
    out = Path(cfg["output_dir"])
    shots = Path(cfg["references_dir"])
    ents = [dict(screen=n, sha=_sha(shots / f"{n}.png"), rotate=0, mirror=False) for n in ("Home screen - Bob", "Pay - Bob")]
    ents[0].update(over)
    p = out / "orient_answers.json"
    p.write_text(json.dumps(dict(version=1, recording=recording, screens=ents)), encoding="utf-8")
    return p


def test_apply_changes_files_keeps_backup_and_refuses_repeat(tmp_path):
    cfg, out = _setup(tmp_path)
    shots = Path(cfg["references_dir"])
    before = imread(shots / "Home screen - Bob.png")
    other = (shots / "Pay - Bob.png").read_bytes()
    _ans(cfg, rotate=90, mirror=True)
    res = orient_apply(cfg, "Bob")
    assert res == dict(changed=1, same=1, dropped=0)
    after = imread(shots / "Home screen - Bob.png")
    assert np.array_equal(after, apply_orientation(before, 90, True)) and after.shape[:2] == (200, 400)
    assert np.array_equal(imread(out / "orient_backup" / "Home screen - Bob.png"), before)      # original kept
    assert (shots / "Pay - Bob.png").read_bytes() == other                                       # untouched
    assert not list(shots.glob("*orient_tmp*"))
    with pytest.raises(OrientError, match="changed since the page was made"):                  # the same answers cannot be applied twice
        orient_apply(cfg, "Bob")
    assert np.array_equal(imread(shots / "Home screen - Bob.png"), after)


def test_apply_validation_changes_nothing(tmp_path):
    cfg, out = _setup(tmp_path)
    shots = Path(cfg["references_dir"])
    snap = {p.name: p.read_bytes() for p in shots.iterdir()}
    with pytest.raises(OrientError, match="not found"):
        orient_apply(cfg, "Bob")
    p = _ans(cfg, rotate=45)
    with pytest.raises(OrientError, match="bad rotation"):
        orient_apply(cfg, "Bob")
    _ans(cfg, sha="0" * 16, rotate=90)
    with pytest.raises(OrientError, match="changed since"):
        orient_apply(cfg, "Bob")
    _ans(cfg, screen="Ghost", rotate=90)
    with pytest.raises(OrientError, match="not in the screens folder"):
        orient_apply(cfg, "Bob")
    _ans(cfg, rotate=90, recording="Ann")
    with pytest.raises(OrientError, match="made for recording"):
        orient_apply(cfg, "Bob")
    p.write_text("{oops")
    with pytest.raises(OrientError, match="not valid JSON"):
        orient_apply(cfg, "Bob")
    assert {q.name: q.read_bytes() for q in shots.iterdir()} == snap and not (out / "orient_backup").exists()


def test_all_right_changes_nothing_and_old_pairings_are_dropped_when_changed(tmp_path):
    cfg, out = _setup(tmp_path)
    _answers(cfg, [SCALE, dict(SCALE, screen="Pay - Bob", figma="Pay")])
    equate_apply(cfg, "Bob")
    _ans(cfg)                                                                                    # nothing to change
    assert orient_apply(cfg, "Bob") == dict(changed=0, same=2, dropped=0)
    assert len(json.loads((out / "equivalents.json").read_text())["equivalents"]) == 2
    _ans(cfg, rotate=180)                                                                        # one screen turned: its pairing is no longer valid
    assert orient_apply(cfg, "Bob") == dict(changed=1, same=1, dropped=1)
    left = json.loads((out / "equivalents.json").read_text())["equivalents"]
    assert [e["screen"] for e in left] == ["Pay - Bob"]


def test_page_content(tmp_path):
    cfg, out = _setup(tmp_path)
    page = orient_page(cfg, "Bob")
    text = page.read_text(encoding="utf-8")
    d = json.loads(re.search(r"const DATA=(\{.*?\});\nconst KEY", text, re.S).group(1))
    assert [i["suggest"] for i in d["items"]] == ["Home screen", "Pay"] and all((out / i["img"]).exists() for i in d["items"])
    assert not re.search(r"(https?|wss?|ftp)://", text)
    with pytest.raises(OrientError, match="Unknown recording"):
        orient_page(cfg, "Nobody")


@pytest.mark.skipif(_find_chrome() is None, reason="no Chrome/Edge found (set EYEMAP_CHROME)")
@pytest.mark.parametrize("rot,mirror", [(0, False), (90, False), (180, False), (270, False), (0, True), (90, True), (180, True), (270, True)])
def test_browser_preview_matches_what_apply_does(tmp_path, rot, mirror):
    """The picture the page shows for a choice must be the picture --apply writes (screenshot compared with the real result)."""
    cfg, out = _setup(tmp_path)
    page = orient_page(cfg, "Bob", ["Home screen - Bob"])
    test = page.with_name("orient_shot.html")
    js = (f"<style>#top,p,.f,.pane+.pane,.hint,button,h3,.lab{{display:none!important}}body{{margin:0}}.card{{border:0;margin:0;padding:0}}"
          f".two{{display:block}}.cell{{border:0!important;background:#fff}}</style>\n<script>window.addEventListener('load',()=>{{const n=DATA.items[0].name;"
          f"st[n].rot={rot};st[n].flip={'true' if mirror else 'false'};draw(DATA.items[0]);}});</script>")
    test.write_text(page.read_text(encoding="utf-8") + js, encoding="utf-8")
    shot = tmp_path / "shot.png"
    cmd = [_find_chrome(), "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={tmp_path / 'profile'}", "--window-size=700,900",
           "--hide-scrollbars", "--force-device-scale-factor=1", "--virtual-time-budget=20000", f"--screenshot={shot}", test.resolve().as_uri()]
    subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    assert shot.exists()
    img = imread(shot)
    want = apply_orientation(imread(Path(cfg["references_dir"]) / "Home screen - Bob.png"), rot, mirror)
    # find the picture on the screenshot: bounding box of the non-white area
    mask = (img < 245).any(axis=2)
    ys, xs = np.where(mask)
    crop = img[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    assert (crop.shape[1] < crop.shape[0]) == (want.shape[1] < want.shape[0]), "wrong shape (tall/wide)"
    small = cv2.resize(crop, (want.shape[1], want.shape[0]), interpolation=cv2.INTER_AREA)
    assert _corner_colours_near(small, want), f"corner colours differ for rot={rot} mirror={mirror}"


def _corner_colours_near(a, b):
    h, w = b.shape[:2]
    pts = [(12, 12), (12, w - 13), (h - 13, w - 13), (h - 13, 12)]
    return all(np.abs(a[y, x].astype(int) - b[y, x].astype(int)).max() < 60 for y, x in pts)
