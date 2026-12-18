"""`eyemap grab` (make reference screens from a recording's own video) and `eyemap run --only`."""
import contextlib
import html as _html
import io
import json
import re
import shutil
import subprocess
from pathlib import Path

import cv2
import numpy as np
import pytest

from eyemap.config import load_config
from eyemap.fix import read_mapped
from eyemap.grab import GrabError, grab_apply, grab_page
from eyemap.matcher import SiftMatcher
from eyemap.pipeline import run
from eyemap.references import imread, load_references
from eyemap.video import FrameSource
from test_fix import _find_chrome, study   # noqa: F401  (fixture + helper)


@pytest.fixture()
def duo(study, tmp_path):
    """Two recordings (same video), own screens folder, own output."""
    root = tmp_path / "Studie é"
    root.mkdir()
    base = study["recordings"][0]
    recs = []
    for n in ("A first", "B second"):
        v = root / f"{n}.mp4"
        shutil.copy2(base["video"], v)
        recs.append(dict(base, name=n, participant=n, video=v))
    shots = root / "screens"
    shutil.copytree(study["references_dir"], shots)
    return dict(study, recordings=recs, references_dir=shots, output_dir=str(root / "output"))


def _doc(rec, grabs, **kw):
    return dict(recording=rec, session="x", video_size=[1280, 720], grabs=grabs, **kw)


GOOD = [[0.3, 0.2], [0.6, 0.2], [0.6, 0.8], [0.3, 0.8]]


def _write(cfg, doc, name="grabs.json"):
    p = Path(cfg["output_dir"]) / name
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(doc), encoding="utf-8")
    return p


# ---------------------------------------------------------------- page

def test_page_has_frames_and_no_external_references(duo):
    page = grab_page(duo, "B second", every=3.0)
    text = page.read_text(encoding="utf-8")
    data = json.loads(re.search(r"const DATA=(\{.*?\});\nconst KEY", text, re.S).group(1))
    assert len(data["frames"]) >= 5 and data["recording"] == "B second" and data["video_size"][0] > 0
    assert all((Path(duo["output_dir"]) / f["img"]).exists() for f in data["frames"])
    assert data["frames"][1]["t_ms"] - data["frames"][0]["t_ms"] == pytest.approx(3000)
    assert not re.search(r"(https?|wss?|ftp)://", text) and "<link" not in text
    assert set(data["existing"]) == {p.stem for p in Path(duo["references_dir"]).iterdir()}


def test_page_errors_are_clear(duo, tmp_path, capsys):
    with pytest.raises(ValueError, match="Unknown recording"):
        grab_page(duo, "nobody")
    with pytest.raises(ValueError, match="greater than 0"):
        grab_page(duo, "B second", every=0)
    cfg = dict(duo, recordings=[dict(r, video=tmp_path / "gone.mp4") for r in duo["recordings"]])
    assert grab_page(cfg, "B second") is None and "Cannot read the video" in capsys.readouterr().out


@pytest.mark.skipif(_find_chrome() is None, reason="no Chrome/Edge found (set EYEMAP_CHROME)")
@pytest.mark.parametrize("size", [(1280, 900), (820, 700)])
def test_real_browser_file_protocol(duo, tmp_path, size):
    page = grab_page(duo, "B second", every=3.0)
    test = page.with_name("grab_selftest.html")
    js = (Path(__file__).parent / "grab_selftest.js").read_text(encoding="utf-8")
    test.write_text(page.read_text(encoding="utf-8") + "\n<script>\n" + js + "\n</script>", encoding="utf-8")
    cmd = [_find_chrome(), "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={tmp_path / 'profile'}",
           f"--window-size={size[0]},{size[1]}", "--virtual-time-budget=30000", "--disable-background-networking",
           "--disable-component-update", "--disable-sync", "--dump-dom", test.resolve().as_uri()]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=180).stdout
    m = re.findall(r'<pre id="__result">(\{.*?)</pre>', out, re.S)
    assert m and m[-1].strip().startswith("{"), "no report; browser output:\n" + out[-1500:]
    rep = json.loads(_html.unescape(m[-1]))
    assert rep["fails"] == [], rep["fails"]
    assert rep["info"]["location"] == "file:"


# ---------------------------------------------------------------- apply: validation is all-or-nothing

@pytest.mark.parametrize("grabs,expect", [
    ([dict(name="ok one", t_ms=1000, corners=GOOD), dict(name="bad/name", t_ms=1000, corners=GOOD)], "cannot contain"),
    ([dict(name="x", t_ms=1000, corners=GOOD), dict(name="X", t_ms=2000, corners=GOOD)], "appears twice"),
    ([dict(name="ok one", t_ms=1000, corners=GOOD), dict(name="CON.", t_ms=1000, corners=GOOD)], "cannot contain"),
    ([dict(name="n", t_ms=1000, corners=[[0.3, 0.2], [1.4, 0.2], [0.6, 0.8], [0.3, 0.8]])], "inside the frame"),
    ([dict(name="n", t_ms=-5, corners=GOOD)], "bad frame time"),
    ([dict(name="n", t_ms=1000, corners=[[0.1, 0.1]])], "malformed"),
    ([dict(name="n", t_ms=1000, corners=[[0.2, 0.2], [0.6, 0.6], [0.6, 0.2], [0.2, 0.6]])], "not in order"),
    ([dict(name="tiny", t_ms=1000, corners=[[0.3, 0.2], [0.35, 0.2], [0.35, 0.25], [0.3, 0.25]])], "too small"),
    ([dict(name="n", t_ms=10 ** 9, corners=GOOD)], "no video frame"),
    ([], "no saved screens"),
])
def test_bad_files_write_nothing(duo, grabs, expect):
    p = _write(duo, _doc("B second", grabs))
    before = sorted(x.name for x in Path(duo["references_dir"]).iterdir())
    with pytest.raises(GrabError, match=expect):
        grab_apply(duo, "B second", p)
    assert sorted(x.name for x in Path(duo["references_dir"]).iterdir()) == before


def test_wrong_recording_missing_file_and_bad_json(duo):
    p = _write(duo, _doc("A first", [dict(name="n", t_ms=1000, corners=GOOD)]))
    with pytest.raises(GrabError, match="made for recording 'A first'"):
        grab_apply(duo, "B second", p)
    with pytest.raises(GrabError, match="not found"):
        grab_apply(duo, "B second", Path(duo["output_dir"]) / "nope.json")
    bad = Path(duo["output_dir"]) / "bad.json"
    bad.parent.mkdir(parents=True, exist_ok=True)
    bad.write_text("{oops", encoding="utf-8")
    with pytest.raises(GrabError, match="not valid JSON"):
        grab_apply(duo, "B second", bad)
    bad.write_text('{"x": 1}', encoding="utf-8")
    with pytest.raises(GrabError, match="no 'grabs' list"):
        grab_apply(duo, "B second", bad)


def test_existing_screen_is_protected_unless_overwrite(duo):
    existing = sorted(p.stem for p in Path(duo["references_dir"]).iterdir())[0]
    p = _write(duo, _doc("B second", [dict(name=existing, t_ms=1000, corners=GOOD)]))
    snap = (Path(duo["references_dir"]) / f"{existing}.png").read_bytes()
    with pytest.raises(GrabError, match="already exists"):
        grab_apply(duo, "B second", p)
    assert (Path(duo["references_dir"]) / f"{existing}.png").read_bytes() == snap
    grab_apply(duo, "B second", p, overwrite=True)
    assert (Path(duo["references_dir"]) / f"{existing}.png").read_bytes() != snap


def test_windows_unfriendly_but_legal_names_and_unicode(duo):
    p = _write(duo, _doc("B second", [dict(name="Home – é, \"ok\"'s (1)".replace('"', ""), t_ms=1500, corners=GOOD)]))
    (out,) = grab_apply(duo, "B second", p)
    assert out.exists() and imread(out).shape[0] >= 120


# ---------------------------------------------------------------- the whole loop

def test_grab_then_run_only_maps_that_recording_and_leaves_the_others_alone(study, duo, capsys):
    full = Path(study["references_dir"])
    m0 = read_mapped(Path(study["output_dir"]) / "mapped_fixations.csv")
    target = m0[m0.status == "mapped"].screen.value_counts().index[0]            # the screen we pretend this participant's phone shows differently
    shutil.rmtree(duo["references_dir"])
    shutil.copytree(full, duo["references_dir"], ignore=lambda d, files: [f"{target}{ext}" for ext in (".png", ".jpg", ".jpeg") if f"{target}{ext}" in files])
    assert target not in {p.stem for p in Path(duo["references_dir"]).iterdir()}

    with contextlib.redirect_stdout(io.StringIO()):
        run(duo)                                                                    # both recordings, without the screen
    before = read_mapped(Path(duo["output_dir"]) / "mapped_fixations.csv")
    on_target = m0[(m0.screen == target) & (m0.confidence >= 0.8)]
    assert len(on_target) >= 3
    row = on_target.iloc[0]
    t_ms = float(row.start_ms + 0.5 * row.duration_ms)
    # where the phone really is in that frame: align the full-resolution screenshot with the frame
    refs = load_references(full, duo["matching"])
    ti = [r.name for r in refs].index(target)
    src = FrameSource(duo["recordings"][1]["video"])
    ((_, frame),) = list(src.frames_at([t_ms]))
    src.close()
    found = SiftMatcher(refs, duo["matching"]).match(frame, (row.gaze_x, row.gaze_y), [ti])
    assert ti in found, "could not align the screen in the synthetic frame"
    H = found[ti].H
    r = refs[ti]
    corners = np.float32([[0, 0], [r.w, 0], [r.w, r.h], [0, r.h]]).reshape(-1, 1, 2)
    quad = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
    Hf, Wf = frame.shape[:2]
    assert quad[:, 0].min() >= -5 and quad[:, 0].max() <= Wf + 5, "alignment mapped the wrong way round"
    quad = np.clip(quad / [Wf, Hf], 0, 1)
    p = _write(duo, _doc("B second", [dict(name=f"{target} (grabbed)", t_ms=t_ms, corners=quad.tolist())]))
    (png,) = grab_apply(duo, "B second", p)
    assert png.name == f"{target} (grabbed).png" and imread(png).shape[0] > 120
    assert "run <config.yaml> --only \"B second\"" in capsys.readouterr().out

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        run(duo, only=["B second"])
    assert "left as they were (--only): A first" in buf.getvalue()
    after = read_mapped(Path(duo["output_dir"]) / "mapped_fixations.csv")
    a0, a1 = before[before.recording == "A first"].reset_index(drop=True), after[after.recording == "A first"].reset_index(drop=True)
    pd_cols = [c for c in a0.columns if c != "review_reason"]
    import pandas as pd
    pd.testing.assert_frame_equal(a0[pd_cols], a1[pd_cols], check_dtype=False)  # untouched
    b = after[after.recording == "B second"]
    ids = set(on_target.fix_id)
    mine = b[b.fix_id.isin(ids)]
    share = (mine.screen == f"{target} (grabbed)").mean()
    was = (before[(before.recording == "B second") & before.fix_id.isin(ids)].screen == f"{target} (grabbed)").mean()
    assert was == 0 and share >= 0.6, f"{share:.0%} of the fixations on that screen map to the grabbed copy"


def test_only_rejects_unknown_names_and_keeps_order(duo, capsys):
    from eyemap.cli import main

    with pytest.raises(ValueError, match="Unknown recording"):
        run(duo, only=["nobody"])
    cfgp = Path(duo["output_dir"]).parent / "config.yaml"
    rec = duo["recordings"][0]
    cfgp.write_text("\n".join(["references_dir: " + Path(duo["references_dir"]).as_posix(), "output_dir: " + Path(duo["output_dir"]).as_posix(),
                               "recordings:", f"- name: {rec['name']}", f"  video: {Path(rec['video']).as_posix()}", f"  gaze: {Path(rec['gaze']).as_posix()}"]) + "\n", encoding="utf-8")
    assert main(["run", str(cfgp), "--only", "nobody"]) == 1
    assert "unknown recording(s) for --only: nobody" in capsys.readouterr().out
    assert main(["grab", str(cfgp), "--recording", "A first", "--every", "4"]) == 0
    assert main(["grab", str(cfgp), "--recording", "A first", "--apply", str(Path(duo["output_dir"]) / "none.json")]) == 1
