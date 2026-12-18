"""`eyemap equate`: pair a participant's own screens with the Figma screens so results only ever show Figma screens."""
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
import pandas as pd
import pytest

from eyemap import equate
from eyemap.equate import EquateError, apply_to_mapped, equate_apply, equate_page
from eyemap.fix import read_mapped, reference_images
from eyemap.grab import grab_apply
from eyemap.matcher import SiftMatcher
from eyemap.pipeline import run
from eyemap.references import imread, imwrite, load_references
from eyemap.refsets import RefSets
from eyemap.video import FrameSource
from test_fix import _find_chrome, study   # noqa: F401  (fixture + helper)
from test_grab import _doc, _write, duo   # noqa: F401  (fixtures + helpers)


def _mk_cfg(tmp_path, names=("Home screen", "Pay"), gsize=(200, 400), fsize=(400, 800)):
    """Tiny config with screens: Figma screens + 'Home screen - Bob' (a different size)."""
    shots = tmp_path / "screens"
    shots.mkdir()
    rng = np.random.default_rng(1)
    for n in names:
        imwrite(shots / f"{n}.png", rng.integers(0, 255, (fsize[1], fsize[0], 3), dtype=np.uint8))
    imwrite(shots / "Home screen - Bob.png", rng.integers(0, 255, (gsize[1], gsize[0], 3), dtype=np.uint8))
    imwrite(shots / "Pay - Bob.png", rng.integers(0, 255, (gsize[1], gsize[0], 3), dtype=np.uint8))
    out = tmp_path / "output"
    out.mkdir()
    return dict(references_dir=shots, output_dir=str(out), recordings=[dict(name="Bob"), dict(name="Ann")]), out


def _answers(cfg, entries, recording="Bob", name="equate_answers.json"):
    p = Path(cfg["output_dir"]) / name
    p.write_text(json.dumps(dict(version=1, recording=recording, equivalents=entries)), encoding="utf-8")
    return p


def _mapped(rows):
    return pd.DataFrame(rows, columns=["recording", "fix_id", "screen", "ref_x", "ref_y", "status", "needs_review", "review_reason"])


SCALE = dict(screen="Home screen - Bob", figma="Home screen", mode="scale", src_size=[200, 400], dst_size=[400, 800])


# ---------------------------------------------------------------- converting positions

def test_scale_conversion_and_idempotence(tmp_path):
    cfg, out = _mk_cfg(tmp_path)
    _answers(cfg, [SCALE])
    m = _mapped([("Bob", 0, "Home screen - Bob", 100, 200, "mapped", False, ""), ("Bob", 1, "Home screen - Bob", np.nan, np.nan, "no_geometry", False, ""),
                 ("Bob", 2, "Pay - Bob", 10, 10, "mapped", False, ""), ("Ann", 0, "Home screen - Bob", 100, 200, "mapped", False, "")])
    m.to_csv(out / "mapped_fixations.csv", index=False)
    res = equate_apply(cfg, "Bob")
    assert res == dict(stored=1, separate=0, moved=2)
    a = pd.read_csv(out / "mapped_fixations.csv", keep_default_na=False, na_values=[""])
    assert (a.loc[0, "screen"], a.loc[0, "ref_x"], a.loc[0, "ref_y"], a.loc[0, "status"]) == ("Home screen", 200, 400, "mapped")
    assert a.loc[1, "screen"] == "Home screen" and np.isnan(a.loc[1, "ref_x"]) and a.loc[1, "status"] == "no_geometry"      # no position: only the name moves
    assert a.loc[2, "screen"] == "Pay - Bob" and a.loc[3, "screen"] == "Home screen - Bob"                                 # other screen / other recording untouched
    assert a.loc[0, "screen_original"] == "Home screen - Bob"
    assert any(p.name.startswith("mapped_fixations.before_equate") for p in out.iterdir())
    snap = (out / "mapped_fixations.csv").read_bytes()
    assert equate_apply(cfg, "Bob")["moved"] == 0 and (out / "mapped_fixations.csv").read_bytes() == snap                 # repeating changes nothing


def test_points_conversion_is_accurate_and_edges_become_offscreen(tmp_path):
    cfg, out = _mk_cfg(tmp_path)
    # truth: Figma = grabbed scaled by (1.7, 1.8) and shifted by (30, -20) (a different layout)
    T = lambda x, y: (1.7 * x + 30, 1.8 * y - 20)
    src = np.array([[10, 20], [190, 30], [180, 380], [20, 370], [100, 200], [60, 300]], float)
    dst = np.array([T(*p) for p in src])
    e = dict(screen="Home screen - Bob", figma="Home screen", mode="points", src=src.tolist(), dst=dst.tolist(), src_size=[200, 400], dst_size=[400, 800])
    _answers(cfg, [e])
    pts = [(50, 50), (150, 250), (100, 399), (199, 5)]
    _mapped([("Bob", i, "Home screen - Bob", x, y, "mapped", False, "") for i, (x, y) in enumerate(pts)]).to_csv(out / "mapped_fixations.csv", index=False)
    equate_apply(cfg, "Bob")
    a = pd.read_csv(out / "mapped_fixations.csv", keep_default_na=False, na_values=[""])
    for i, (x, y) in enumerate(pts):
        tx, ty = T(x, y)
        assert abs(a.loc[i, "ref_x"] - tx) < 0.5 and abs(a.loc[i, "ref_y"] - ty) < 0.5
    assert list(a.status) == ["mapped", "mapped", "mapped", "offscreen"]          # (199, 5) lands at y=-11: above the Figma screen


# ---------------------------------------------------------------- validation: nothing is stored or changed when anything is wrong

def _pts(n=5, off=0.0):
    g = np.array([[10, 20], [190, 30], [180, 380], [20, 370], [100, 200], [60, 300]][:n], float)
    return g.tolist(), (g * 2 + off).tolist()


@pytest.mark.parametrize("patch,expect", [
    (dict(mode="weird"), "unknown mode"),
    (dict(figma="Nope"), "not in the screens folder"),
    (dict(figma="Home screen - Bob"), "cannot be equivalent to itself"),
    (dict(screen="Ghost"), "not in the screens folder"),
    (dict(mode="points", src=[[1, 1], [2, 2], [3, 3]], dst=[[1, 1], [2, 2], [3, 3]]), "at least 4"),
    (dict(mode="points", src=[[10, 10], [50, 50], [90, 90], [130, 130]], dst=[[20, 20], [100, 100], [180, 180], [260, 260]]), "on a line"),
    (dict(mode="points", src=[[10, 10], [20, 10], [10, 20], [20, 20]], dst=[[20, 20], [40, 20], [20, 40], [40, 40]]), "too close together"),
    (dict(mode="points", src=[[10, 20], [190, 30], [180, 380], [999, 370]], dst=[[20, 40], [380, 60], [360, 760], [40, 740]]), "outside its picture"),
    (dict(mode="points", src=[[10, 20], [190, 30], [180, 380], [20, 370]], dst=[[380, 60], [20, 40], [360, 760], [40, 740]]), "implausible"),
    (dict(src_size=[999, 400]), "different size"),
])
def test_bad_entries_change_nothing(tmp_path, patch, expect):
    cfg, out = _mk_cfg(tmp_path)
    e = {**SCALE, **patch}
    _mapped([("Bob", 0, "Home screen - Bob", 100, 200, "mapped", False, "")]).to_csv(out / "mapped_fixations.csv", index=False)
    snap = (out / "mapped_fixations.csv").read_bytes()
    _answers(cfg, [SCALE | dict(screen="Pay - Bob", figma="Pay"), e] if e["screen"] != "Pay - Bob" else [e])
    with pytest.raises(EquateError, match=expect):
        equate_apply(cfg, "Bob")
    assert (out / "mapped_fixations.csv").read_bytes() == snap and not (out / "equivalents.json").exists()


def test_file_level_errors(tmp_path):
    cfg, out = _mk_cfg(tmp_path)
    with pytest.raises(EquateError, match="not found"):
        equate_apply(cfg, "Bob")
    (out / "equate_answers.json").write_text("{oops")
    with pytest.raises(EquateError, match="not valid JSON"):
        equate_apply(cfg, "Bob")
    (out / "equate_answers.json").write_text('{"x":1}')
    with pytest.raises(EquateError, match="no 'equivalents' list"):
        equate_apply(cfg, "Bob")
    _answers(cfg, [SCALE], recording="Ann")
    with pytest.raises(EquateError, match="made for recording 'Ann'"):
        equate_apply(cfg, "Bob")
    _answers(cfg, [SCALE, SCALE])
    with pytest.raises(EquateError, match="appears twice"):
        equate_apply(cfg, "Bob")
    _answers(cfg, [])
    with pytest.raises(EquateError, match="no entries"):
        equate_apply(cfg, "Bob")
    _answers(cfg, [SCALE, dict(screen="Pay - Bob", figma="Home screen - Bob", mode="scale", src_size=[200, 400], dst_size=[200, 400])])
    with pytest.raises(EquateError, match="both as a grabbed screen"):
        equate_apply(cfg, "Bob")


def test_pairings_accumulate_across_recordings_and_replace_per_screen(tmp_path):
    cfg, out = _mk_cfg(tmp_path)
    _answers(cfg, [SCALE])
    equate_apply(cfg, "Bob")
    _answers(cfg, [dict(SCALE, screen="Pay - Bob", figma="Pay")], recording="Ann")
    equate_apply(cfg, "Ann")
    stored = json.loads((out / "equivalents.json").read_text())["equivalents"]
    assert {(e["recording"], e["screen"]) for e in stored} == {("Bob", "Home screen - Bob"), ("Ann", "Pay - Bob")}
    _answers(cfg, [dict(SCALE, figma="Pay")], recording="Bob")                     # re-pairing the same screen replaces, never duplicates
    equate_apply(cfg, "Bob")
    stored = json.loads((out / "equivalents.json").read_text())["equivalents"]
    assert len(stored) == 2 and [e["figma"] for e in stored if e["recording"] == "Bob"] == ["Pay"]


def test_separate_keeps_the_screen_and_changes_nothing(tmp_path):
    cfg, out = _mk_cfg(tmp_path)
    _mapped([("Bob", 0, "Home screen - Bob", 100, 200, "mapped", False, "")]).to_csv(out / "mapped_fixations.csv", index=False)
    _answers(cfg, [dict(screen="Home screen - Bob", figma="", mode="separate")])
    res = equate_apply(cfg, "Bob")
    assert res == dict(stored=0, separate=1, moved=0)
    assert equate.all_grabbed(cfg) == set() and "Home screen - Bob" in reference_images(cfg)       # still a normal screen


def test_stand_ins_are_hidden_from_pickers_and_isolated_per_recording(tmp_path):
    cfg, out = _mk_cfg(tmp_path)
    assert "Home screen - Bob" in reference_images(cfg)
    _answers(cfg, [SCALE])
    equate_apply(cfg, "Bob")
    assert "Home screen - Bob" not in reference_images(cfg) and "Pay - Bob" in reference_images(cfg)
    assert equate.all_grabbed(cfg) == {"Home screen - Bob"} and equate.grabbed_by_recording(cfg) == {"Bob": {"Home screen - Bob"}}


# ---------------------------------------------------------------- the page

def test_page_suggests_and_has_no_external_references(tmp_path):
    cfg, out = _mk_cfg(tmp_path)
    (out / "grabs.json").write_text(json.dumps(dict(recording="Bob", grabs=[dict(name="Home screen - Bob"), dict(name="Pay - Bob")])))
    page = equate_page(cfg, "Bob")
    text = page.read_text(encoding="utf-8")
    d = json.loads(re.search(r"const DATA=(\{.*?\});\nconst KEY", text, re.S).group(1))
    assert [i["suggest"] for i in d["items"]] == ["Home screen", "Pay"] and {f["name"] for f in d["figma"]} == {"Home screen", "Pay"}
    assert all((out / x).exists() for i in d["items"] for x in [i["img"]]) and all((out / f["thumb"]).exists() for f in d["figma"])
    assert (d["items"][0]["w"], d["items"][0]["h"]) == (200, 400) and (d["figma"][0]["w"], d["figma"][0]["h"]) == (400, 800)
    assert not re.search(r"(https?|wss?|ftp)://", text) and "<link" not in text
    with pytest.raises(EquateError, match="Unknown recording"):
        equate_page(cfg, "Nobody")
    with pytest.raises(EquateError, match="not in the screens folder"):
        equate_page(cfg, "Bob", ["Ghost"])
    (out / "grabs.json").write_text(json.dumps(dict(recording="Ann", grabs=[])))
    with pytest.raises(EquateError, match="made for recording 'Ann'"):
        equate_page(cfg, "Bob")


@pytest.mark.skipif(_find_chrome() is None, reason="no Chrome/Edge found (set EYEMAP_CHROME)")
@pytest.mark.parametrize("size", [(1280, 900), (820, 700)])
def test_real_browser_file_protocol(tmp_path, size):
    cfg, out = _mk_cfg(tmp_path)
    (out / "grabs.json").write_text(json.dumps(dict(recording="Bob", grabs=[dict(name="Home screen - Bob"), dict(name="Pay - Bob")])))
    page = equate_page(cfg, "Bob")
    test = page.with_name("equate_selftest.html")
    js = (Path(__file__).parent / "equate_selftest.js").read_text(encoding="utf-8")
    test.write_text(page.read_text(encoding="utf-8") + "\n<script>\n" + js + "\n</script>", encoding="utf-8")
    cmd = [_find_chrome(), "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={tmp_path / 'profile'}",
           f"--window-size={size[0]},{size[1]}", "--virtual-time-budget=30000", "--disable-background-networking",
           "--disable-component-update", "--disable-sync", "--dump-dom", test.resolve().as_uri()]
    o = subprocess.run(cmd, capture_output=True, text=True, timeout=180).stdout
    m = re.findall(r'<pre id="__result">(\{.*?)</pre>', o, re.S)
    assert m and m[-1].strip().startswith("{"), "no report; browser output:\n" + o[-1500:]
    rep = json.loads(_html.unescape(m[-1]))
    assert rep["fails"] == [], rep["fails"]
    assert rep["info"]["location"] == "file:"
    # the file the page produced is accepted by the checker (the 'separate' entry and the scale entry)
    _answers(cfg, rep["info"]["doc"]["equivalents"])
    res = equate_apply(cfg, "Bob")
    assert res["stored"] == 1 and res["separate"] == 1


# ---------------------------------------------------------------- the whole loop on the synthetic study

def test_whole_loop_positions_agree_with_a_direct_match(study, duo, capsys):
    full = Path(study["references_dir"])
    m0 = read_mapped(Path(study["output_dir"]) / "mapped_fixations.csv")
    target = m0[m0.status == "mapped"].screen.value_counts().index[0]
    shutil.rmtree(duo["references_dir"])
    shutil.copytree(full, duo["references_dir"], ignore=lambda d, files: [f"{target}{e}" for e in (".png", ".jpg", ".jpeg") if f"{target}{e}" in files])
    with contextlib.redirect_stdout(io.StringIO()):
        run(duo)                                                                        # both recordings, without the screen
    on_target = m0[(m0.screen == target) & (m0.confidence >= 0.8)]
    row = on_target.iloc[0]
    t_ms = float(row.start_ms + 0.5 * row.duration_ms)
    refs = load_references(full, duo["matching"])
    ti = [r.name for r in refs].index(target)
    src = FrameSource(duo["recordings"][1]["video"])
    ((_, frame),) = list(src.frames_at([t_ms]))
    src.close()
    found = SiftMatcher(refs, duo["matching"]).match(frame, (row.gaze_x, row.gaze_y), [ti])
    r = refs[ti]
    q = cv2.perspectiveTransform(np.float32([[0, 0], [r.w, 0], [r.w, r.h], [0, r.h]]).reshape(-1, 1, 2), found[ti].H).reshape(-1, 2)
    Hf, Wf = frame.shape[:2]
    gname = f"{target} (grabbed)"
    p = _write(duo, _doc("B second", [dict(name=gname, t_ms=t_ms, corners=np.clip(q / [Wf, Hf], 0, 1).tolist())]))
    grab_apply(duo, "B second", p)
    # map only B against its own copy; it lands on the grabbed screen
    with contextlib.redirect_stdout(io.StringIO()):
        run(duo, only=["B second"])
    mid = read_mapped(Path(duo["output_dir"]) / "mapped_fixations.csv")
    assert (mid[mid.recording == "B second"].screen == gname).sum() >= 3
    # the Figma screen is in the user's folder as always (the test removed it only to make the participant's phone "different")
    for ext in (".png", ".jpg", ".jpeg"):
        if (full / f"{target}{ext}").exists():
            shutil.copy2(full / f"{target}{ext}", Path(duo["references_dir"]) / f"{target}{ext}")
    # pair it with the Figma screen (same layout: the grab IS the whole screen, straightened)
    g = imread(Path(duo["references_dir"]) / f"{gname}.png")
    f = imread(full / next(x for x in full.iterdir() if x.stem == target).name)
    (Path(duo["output_dir"]) / "grabs.json").write_text(json.dumps(dict(recording="B second", grabs=[dict(name=gname)])))
    _answers(duo, [dict(screen=gname, figma=target, mode="scale", src_size=[g.shape[1], g.shape[0]], dst_size=[f.shape[1], f.shape[0]])], recording="B second")
    res = equate_apply(duo, "B second")
    assert res["moved"] >= 3
    after = read_mapped(Path(duo["output_dir"]) / "mapped_fixations.csv")
    assert gname not in set(after.screen)                                                # no separate screen anywhere in the results
    b = after[(after.recording == "B second") & (after.screen_original == gname)]
    truth = m0.set_index("fix_id")
    err = [np.hypot(x - truth.loc[i, "ref_x"], y - truth.loc[i, "ref_y"]) / max(f.shape[:2]) for i, x, y in zip(b.fix_id, b.ref_x, b.ref_y)
           if i in truth.index and truth.loc[i, "screen"] == target and np.isfinite(x)]
    assert len(err) >= 3 and np.median(err) < 0.04, f"median position error {np.median(err):.1%} of the screen's long side"
    # a later full run keeps the stand-in out of everyone else's reference set and converts B again
    sets = RefSets(duo)
    assert gname not in {r.name for r in sets.get("A first").refs} and gname in {r.name for r in sets.get("B second").refs}
    with contextlib.redirect_stdout(io.StringIO()):
        again = run(duo, fresh=True)
    assert gname not in set(again.screen) and set(again[again.recording == "A first"].screen) <= set(m0.screen) | {""}
    a_old = again[again.recording == "A first"]
    assert (a_old.screen.fillna("") != "").sum() > 0
    from eyemap.viz import make_all
    with contextlib.redirect_stdout(io.StringIO()):
        make_all(duo)
    assert not any(gname in str(p) for p in (Path(duo["output_dir"]) / "viz").rglob("*"))
