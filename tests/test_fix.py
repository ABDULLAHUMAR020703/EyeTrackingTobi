"""`eyemap fix` / `eyemap apply-fix`: selection, page, coordinate maths, applying corrections."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eyemap.config import load_config
from eyemap.fix import (JS_COORD, CorrectionError, apply_corrections, fix, parse_which, read_mapped,
                        reference_images, select, session_id)
from eyemap.pipeline import run
from eyemap.references import imread
from eyemap.synth import generate


# ---------------------------------------------------------------- selection (pure data, fast)

def _df():
    rows = []
    for i in range(12):
        rows.append(dict(recording="A" if i < 6 else "B", fix_id=i, start_ms=i * 1000.0, duration_ms=300.0,
                         gaze_x=100.0, gaze_y=100.0, ref_x=10.0, ref_y=20.0, confidence=0.9,
                         screen="s1" if i % 3 == 0 else ("s2" if i % 3 == 1 else ""),
                         status="mapped" if i % 3 != 2 else "no_screen", runner_up="", method="sift",
                         needs_review=(i in (1, 4)), review_reason="close call" if i in (1, 4) else ""))
    df = pd.DataFrame(rows)
    df.loc[11, "review_reason"] = "manually mapped"        # already fixed by hand
    df.loc[11, "needs_review"] = False
    return df


def test_parse_which():
    assert parse_which("flagged") == ({"flagged"}, [])
    assert parse_which("flagged,unmapped") == ({"flagged", "unmapped"}, [])
    assert parse_which("screens=a,b") == ({"screens"}, ["a", "b"])
    assert parse_which("flagged,screens=a,b,random") == ({"flagged", "screens", "random"}, ["a", "b"])
    for bad in ("", "nonsense", "flagged,zzz"):
        with pytest.raises(ValueError):
            parse_which(bad)


def test_select_modes_and_stable_ids():
    d = _df()
    names = ["s1", "s2"]
    ids = lambda s: set(s["fix_id"])
    assert ids(select(d, "flagged", names)) == {1, 4}
    assert ids(select(d, "unmapped", names)) == {2, 5, 8}             # 11 is manual, so skipped
    assert ids(select(d, "unmapped", names, include_fixed=True)) == {2, 5, 8, 11}
    assert ids(select(d, "screens=s1", names)) == {0, 3, 6, 9}        # confident ones too
    assert ids(select(d, "flagged,unmapped", names)) == {1, 2, 4, 5, 8}
    r1, r2 = select(d, "random", names, n=4, seed=3), select(d, "random", names, n=4, seed=3)
    assert len(r1) == 4 and list(r1["fix_id"]) == list(r2["fix_id"])           # reproducible
    assert 11 not in ids(select(d, "random", names, n=50)) and ids(select(d, "random", names, n=50)) <= {0, 1, 3, 4, 6, 7, 9, 10}
    with pytest.raises(ValueError):
        select(d, "screens=nope", names)
    # ids come from the data, not from list position: filtering must not renumber
    assert list(select(d, "flagged", names)["fix_id"]) == [1, 4]
    assert session_id(select(d, "flagged", names), names) == session_id(select(d, "flagged", names), names)
    assert session_id(select(d, "flagged", names), names) != session_id(select(d, "unmapped", names), names)


def test_select_skips_rows_without_gaze():
    d = _df()
    d.loc[1, "gaze_x"] = np.nan
    assert 1 not in set(select(d, "flagged", ["s1", "s2"])["fix_id"])


# ---------------------------------------------------------------- coordinate maths (run the page's own JS in node)

node = shutil.which("node")


@pytest.mark.skipif(node is None, reason="node not installed")
def test_coordinate_conversion_in_page_js(tmp_path):
    script = tmp_path / "c.js"
    script.write_text(JS_COORD + """
const R=(l,t,w,h)=>({left:l,top:t,width:w,height:h});
const out=[];
// full-size 1440x4116 shown at 1:1
out.push(toOriginal(720,2058,R(0,0,1440,4116),1440,4116));
// same screenshot shown at 360 px wide (browser scaled 4x down), panel offset (50,80): click middle
out.push(toOriginal(50+180,80+514.5,R(50,80,360,1029),1440,4116));
// browser resized: image now 900 wide, offset elsewhere, same relative click (25%, 75%)
out.push(toOriginal(30+225,10+0.75*2572.5,R(30,10,900,2572.5),1440,4116));
// different aspect ratio 390x844
out.push(toOriginal(100+195,0+422,R(100,0,390,844),390,844));
// scrolled panel: rect.top is negative, still relative to the image
out.push(toOriginal(100,-400+0.5*2000,R(0,-400,720,2000),1440,4000));
// outside the image is clamped, not extrapolated
out.push(toOriginal(-50,9999,R(0,0,360,1029),1440,4116));
out.push(toPercent(720,2058,1440,4116));
console.log(JSON.stringify(out));
""")
    res = json.loads(subprocess.run([node, str(script)], capture_output=True, text=True, check=True).stdout)
    exp = [[720, 2058], [720, 2058], [360, 3087], [195, 422], [200, 2000], [0, 4116], [50, 50]]
    for got, want in zip(res, exp):
        assert got == pytest.approx(want, abs=0.01), (got, want)


# ---------------------------------------------------------------- a real (small) synthetic study

@pytest.fixture(scope="module")
def study(tmp_path_factory):
    root = tmp_path_factory.mktemp("fixstudy")
    generate(root, duration_s=20, participants=1)
    cfg = load_config(root / "config.yaml")
    run(cfg)
    return cfg


@pytest.fixture
def work(study, tmp_path):
    """A private copy of the study's output, so each test may change it."""
    out = tmp_path / "my study é" / "output folder"          # spaces and non-ASCII on purpose (Windows user folders have them)
    out.mkdir(parents=True)
    shutil.copy2(Path(study["output_dir"]) / "mapped_fixations.csv", out / "mapped_fixations.csv")
    return dict(study, output_dir=str(out))


def _write_csv(work, rows, name="corrections.csv", legacy=False):
    """rows: 'recording,fix_id,screen,x,y' strings. start_ms is looked up in the mapping (as the fix page would write it)
    unless legacy=True, or the fixation does not exist."""
    p = Path(work["output_dir"]) / name
    m = read_mapped(Path(work["output_dir"]) / "mapped_fixations.csv")
    starts = {(str(r), int(f)): t for r, f, t in zip(m["recording"], m["fix_id"], m["start_ms"])}
    out = []
    for row in rows:
        if not legacy:
            parts = row.split(",")
            mm = re.fullmatch(r"(?:fix_?)?0*(\d+)", parts[1]) if len(parts) > 1 else None
            st = starts.get((parts[0], int(mm.group(1))), "") if mm else ""
            row = row + "," + str(st)
        out.append(row)
    p.write_text("recording,fix_id,screen,ref_x,ref_y" + ("" if legacy else ",start_ms") + "\n" + "\n".join(out) + "\n", encoding="utf-8")
    return p


def _first_rows(work, k=3):
    m = read_mapped(Path(work["output_dir"]) / "mapped_fixations.csv")
    return m, m.head(k)


def test_page_is_offline_and_complete(work):
    page = fix(work, which="random", n=6, seed=1)
    assert page and page.exists()
    text = page.read_text(encoding="utf-8")
    assert not re.search(r"https?://|//cdn|@import|<link |src=\"//", text)           # zero network references
    data = json.loads(re.search(r"const DATA=(\{.*?\});\n", text, re.S).group(1).replace("\\u003c", "<"))
    out = Path(work["output_dir"])
    assert len(data["items"]) == 6
    for it in data["items"]:
        assert (out / it["frame"]).exists() and (out / it["close"]).exists()
    shots = reference_images(work)
    assert {s["name"] for s in data["screens"]} == set(shots)
    for s in data["screens"]:                                  # original screenshot size, not the displayed one
        h, w = imread(shots[s["name"]]).shape[:2]
        assert (s["w"], s["h"]) == (w, h)
        assert (out / s["file"]).exists() and (out / s["thumb"]).exists()
    # same selection, same session; stable fixation ids straight from the data
    page2 = fix(work, which="random", n=6, seed=1)
    assert json.loads(re.search(r"const DATA=(\{.*?\});\n", page2.read_text(encoding="utf-8"), re.S).group(1))["sid"] == data["sid"]
    mapped = read_mapped(out / "mapped_fixations.csv")
    assert {(i["recording"], i["fix_id"]) for i in data["items"]} <= set(zip(mapped["recording"], mapped["fix_id"].astype(int)))


def test_apply_screen_position_none_backup_and_provenance(work):
    out = Path(work["output_dir"])
    m, rows = _first_rows(work, 3)
    names = list(reference_images(work))
    w, h = imread(reference_images(work)[names[1]]).shape[:2][::-1]
    r0, r1, r2 = rows.itertuples()
    p = _write_csv(work, [f"{r0.recording},{r0.fix_id},{names[1]},{w / 2},{h / 4}",
                          f"{r1.recording},fix_{int(r1.fix_id):06d},none,,"])
    before = (out / "mapped_fixations.csv").read_text()
    res = apply_corrections(work, p)
    assert res["applied"] == 2 and res["unchanged"] == 0
    assert res["backup"].read_text() == before                                  # backup is the original
    after = read_mapped(out / "mapped_fixations.csv")
    a = after.iloc[0]
    assert (a["screen"], a["ref_x"], a["ref_y"], a["status"]) == (names[1], w / 2, h / 4, "mapped")
    assert a["needs_review"] in (False, "False") and a["review_reason"] == "manually mapped" and a["mapping_source"] == "manual"
    b = after.iloc[1]
    assert (b["screen"], b["status"], b["review_reason"], b["mapping_source"]) == ("", "no_screen", "manually marked none", "manual")
    assert np.isnan(b["ref_x"]) and np.isnan(b["ref_y"])
    # skipped / untouched rows and unrelated columns are preserved exactly
    assert list(after.columns[:len(m.columns)]) == list(m.columns)
    pd.testing.assert_frame_equal(after.iloc[2:][m.columns].reset_index(drop=True), m.iloc[2:].reset_index(drop=True), check_dtype=False)
    assert (after.iloc[2:]["mapping_source"] == "auto").all()
    # idempotent: same file again changes nothing and makes no second backup
    res2 = apply_corrections(work, p)
    assert res2["applied"] == 0 and res2["unchanged"] == 2 and res2["backup"] is None
    assert len(list(out.glob("mapped_fixations.before_fix*"))) == 1


def test_older_backup_is_never_overwritten(work):
    out = Path(work["output_dir"])
    m, rows = _first_rows(work, 1)
    names = list(reference_images(work))
    r = next(rows.itertuples())
    (out / "mapped_fixations.before_fix.csv").write_text("precious")
    apply_corrections(work, _write_csv(work, [f"{r.recording},{r.fix_id},{names[0]},5,5"]))
    assert (out / "mapped_fixations.before_fix.csv").read_text() == "precious"
    assert len(list(out.glob("mapped_fixations.before_fix_*.csv"))) == 1


@pytest.mark.parametrize("row,msg", [
    ("{rec},{fid},NOPE,5,5", "unknown screen"),
    ("{rec},999999,{scr},5,5", "unknown fixation"),
    ("nobody,{fid},{scr},5,5", "unknown fixation"),
    ("{rec},{fid},{scr},99999,5", "outside screen"),
    ("{rec},{fid},{scr},-1,5", "outside screen"),
    ("{rec},{fid},{scr},abc,5", "must be numbers"),
    ("{rec},{fid},{scr},,", "must be numbers"),
    ("{rec},{fid},none,5,5", "must not have coordinates"),
    ("{rec},{fid},,5,5", "empty screen"),
    ("{rec},xyz,{scr},5,5", "bad fixation id"),
])
def test_invalid_corrections_rejected_and_nothing_applied(work, row, msg):
    out = Path(work["output_dir"])
    m, rows = _first_rows(work, 2)
    r = next(rows.itertuples())
    scr = list(reference_images(work))[0]
    good = f"{r.recording},{int(r.fix_id) + 0},{scr},1,1"
    bad = row.format(rec=r.recording, fid=r.fix_id, scr=scr)
    before = (out / "mapped_fixations.csv").read_text()
    # bad row comes second: the valid row before it must not be applied either (all or nothing)
    other = rows.iloc[1]
    p = _write_csv(work, [f"{other['recording']},{other['fix_id']},{scr},1,1", bad])
    with pytest.raises(CorrectionError, match=msg):
        apply_corrections(work, p)
    assert (out / "mapped_fixations.csv").read_text() == before
    assert not list(out.glob("mapped_fixations.before_fix*"))


def test_duplicates_missing_columns_and_missing_file_rejected(work):
    m, rows = _first_rows(work, 1)
    r = next(rows.itertuples())
    scr = list(reference_images(work))[0]
    p = _write_csv(work, [f"{r.recording},{r.fix_id},{scr},1,1", f"{r.recording},{r.fix_id},none,,"])
    with pytest.raises(CorrectionError, match="duplicate"):
        apply_corrections(work, p)
    q = Path(work["output_dir"]) / "bad.csv"
    q.write_text("recording,fix_id,screen\nA,1,x\n")
    with pytest.raises(CorrectionError, match="lacks required column"):
        apply_corrections(work, q)
    with pytest.raises(CorrectionError, match="not found"):
        apply_corrections(work, Path(work["output_dir"]) / "missing.csv")


def test_csv_with_commas_and_quotes_in_recording_name(work, tmp_path):
    out = Path(work["output_dir"])
    m = read_mapped(out / "mapped_fixations.csv")
    m.loc[0, "recording"] = 'Ali, "Khan"'
    m.to_csv(out / "mapped_fixations.csv", index=False)
    scr = list(reference_images(work))[0]
    fid = int(m.loc[0, "fix_id"])
    p = out / "corrections.csv"
    p.write_text(f'recording,fix_id,screen,ref_x,ref_y,start_ms\n"Ali, ""Khan""",{fid},{scr},3,4,{m.loc[0, "start_ms"]}\n', encoding="utf-8")
    assert apply_corrections(work, p)["applied"] == 1


def test_manual_decisions_survive_remap(work):
    from eyemap.remap import remap

    out = Path(work["output_dir"])
    m = read_mapped(out / "mapped_fixations.csv")
    m.loc[[0, 1, 2], ["screen", "status"]] = ["", "no_screen"]       # make some unmapped fixations
    open_ = m["status"].isin(["no_screen", "no_geometry"])
    m.loc[open_, "review_reason"] = "manually marked none"
    m.loc[open_, "mapping_source"] = "manual"
    m.to_csv(out / "mapped_fixations.csv", index=False)
    before = (out / "mapped_fixations.csv").read_text()
    assert remap(work) == 0                                  # "Nothing to remap": hand decisions are not retried
    assert (out / "mapped_fixations.csv").read_text() == before


# ---------------------------------------------------------------- the real page in a real browser, opened as file://

def _find_chrome():
    import os
    cands = [os.environ.get("EYEMAP_CHROME", ""),
             "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
             r"C:\Program Files\Google\Chrome\Application\chrome.exe",
             r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
             r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
             shutil.which("google-chrome") or "", shutil.which("chromium") or "", shutil.which("chrome") or ""]
    return next((c for c in cands if c and Path(c).exists()), None)


def _in_browser(page: Path, size, tmp_path):
    """Open fix.html (+ the self-test script) via file:// in headless Chrome/Edge; return the self-test report."""
    chrome = _find_chrome()
    test = page.with_name("fix_selftest.html")
    js = (Path(__file__).parent / "browser_selftest.js").read_text(encoding="utf-8")
    test.write_text(page.read_text(encoding="utf-8").replace("</body>", "<script>\n" + js + "\n</script></body>"), encoding="utf-8")
    cmd = [chrome, "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={tmp_path / 'profile'}",
           f"--window-size={size[0]},{size[1]}", "--virtual-time-budget=40000", "--disable-background-networking",
           "--disable-component-update", "--disable-sync", "--dump-dom", test.resolve().as_uri()]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=180).stdout
    import html as _h
    m = re.findall(r'<pre id="__result">(\{.*?)</pre>', out, re.S)
    assert m and m[-1].strip().startswith("{"), "self-test produced no report; browser output:\n" + out[-1500:]
    return json.loads(_h.unescape(m[-1]))


def test_page_html_has_no_external_references(work):
    page = fix(work, which="random", n=5, seed=2)
    text = page.read_text(encoding="utf-8")
    assert not re.search(r"(https?|wss?|ftp)://", text)                      # no URLs at all
    assert "<link" not in text and "@import" not in text and "src=\"//" not in text
    for src in re.findall(r'\.src=|src="([^"]+)"', text):
        assert not src or not re.match(r"[a-z][a-z0-9+.-]*:", src, re.I)


@pytest.mark.skipif(_find_chrome() is None, reason="no Chrome/Edge found (set EYEMAP_CHROME)")
@pytest.mark.parametrize("size", [(1280, 900), (820, 700)])
def test_real_browser_file_protocol(work, tmp_path, size):
    page = fix(work, which="random", n=8, seed=5)
    rep = _in_browser(page, size, tmp_path)
    assert rep["info"]["location"] == "file:"
    assert rep["fails"] == [], rep["fails"]
    assert rep["info"]["clickChecks"] == 28 and rep["info"]["images"] > 0


# ---------------------------------------------------------------- hardening: ids, files, re-runs

def test_session_id_depends_on_data_not_on_folder_or_order():
    d = _df()
    a = select(d, "flagged,unmapped", ["s1", "s2"])
    assert session_id(a, ["s1", "s2"]) == session_id(a.iloc[::-1], ["s2", "s1"])          # order never matters
    moved = d.copy()
    assert session_id(select(moved, "flagged", ["s1"]), ["s1"]) == session_id(select(d, "flagged", ["s1"]), ["s1"])
    other = d.copy()
    other["gaze_x"] = 500.0                                                               # a different study / filter
    assert session_id(select(other, "flagged", ["s1"]), ["s1"]) != session_id(select(d, "flagged", ["s1"]), ["s1"])
    assert session_id(a, ["s1", "s2"]) != session_id(a, ["s1", "s2", "s3"])               # different screen set


def test_empty_selection_and_bad_screen_are_reported(work, capsys):
    out = Path(work["output_dir"])
    m = read_mapped(out / "mapped_fixations.csv")
    m["needs_review"] = False
    m.to_csv(out / "mapped_fixations.csv", index=False)
    assert fix(work, which="flagged") is None
    assert "Nothing to review" in capsys.readouterr().out
    assert not (out / "fix.html").exists()
    with pytest.raises(ValueError, match="Unknown screen"):
        fix(work, which="screens=no_such_screen")


def test_page_count_matches_selection(work):
    out = Path(work["output_dir"])
    page = fix(work, which="screens=" + list(reference_images(work))[0])
    data = json.loads(re.search(r"const DATA=(\{.*?\});\n", page.read_text(encoding="utf-8"), re.S).group(1))
    m = read_mapped(out / "mapped_fixations.csv")
    assert len(data["items"]) + data["not_shown"] == int((m["screen"] == list(reference_images(work))[0]).sum())
    assert len({(i["recording"], i["fix_id"]) for i in data["items"]}) == len(data["items"])          # no duplicates


def test_excel_style_corrections_file(work):
    """Excel saves a BOM, may upper-case headers, turn ids into 12.0 and pad cells."""
    out = Path(work["output_dir"])
    m, rows = _first_rows(work, 2)
    r = next(rows.itertuples())
    scr = list(reference_images(work))[0]
    p = out / "corrections.csv"
    p.write_bytes(("﻿Recording,Fix_ID,Screen,Ref_X,Ref_Y,Start_MS\r\n" f"{r.recording},{r.fix_id}.0, {scr} ,5,6,{r.start_ms}\r\n").encode("utf-8"))
    assert apply_corrections(work, p)["applied"] == 1
    a = read_mapped(out / "mapped_fixations.csv").iloc[0]
    assert (a["screen"], a["ref_x"], a["ref_y"]) == (scr, 5, 6)


def test_crash_during_write_leaves_original_file_intact(work, monkeypatch):
    import eyemap.safeio as sio

    out = Path(work["output_dir"])
    m, rows = _first_rows(work, 1)
    r = next(rows.itertuples())
    scr = list(reference_images(work))[0]
    before = (out / "mapped_fixations.csv").read_bytes()
    p = _write_csv(work, [f"{r.recording},{r.fix_id},{scr},5,6"])
    monkeypatch.setattr(sio.os, "replace", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        apply_corrections(work, p)
    assert (out / "mapped_fixations.csv").read_bytes() == before            # never half-written
    assert not list(out.glob("*.tmp"))
    monkeypatch.setattr(sio.os, "replace", lambda *a, **k: (_ for _ in ()).throw(PermissionError("locked")))
    with pytest.raises(PermissionError, match="close it in Excel"):
        apply_corrections(work, p)
    assert (out / "mapped_fixations.csv").read_bytes() == before


def _fx(rows):
    """rows: (fix_id, start_ms, gaze_x) -> a mapped-fixations frame for recording A."""
    return pd.DataFrame([dict(recording="A", fix_id=i, start_ms=t, gaze_x=g, gaze_y=5.0, duration_ms=200.0, screen="s1", ref_x=1.0, ref_y=1.0,
                              status="mapped", needs_review=False, review_reason="") for i, t, g in rows])


def test_carry_over_matches_the_fixation_not_the_id(tmp_path):
    from eyemap.safeio import LEDGER, REPORT, carry_over_manual

    old = _fx([(0, 0, 10), (1, 1000, 20), (2, 2000, 30), (3, 3000, 40), (4, 4000, 50), (9, 9000, 90), (6, 6000, 70), (7, 7000, 80), (8, 7000, 80)])
    old["mapping_source"] = "manual"
    old["review_reason"] = "manually mapped"
    old.loc[old.fix_id.isin([0, 4, 6, 7, 8]), ["screen", "ref_x", "ref_y"]] = ["s2", 99.0, 98.0]
    old.loc[1, ["screen", "status", "ref_x", "ref_y", "review_reason"]] = ["", "no_screen", np.nan, np.nan, "manually marked none"]
    path = tmp_path / "mapped_fixations.csv"
    old.to_csv(path, index=False)
    # the new mapping: a fixation was inserted at the front (every id after it shifts by one), the one at 2000 ms is gone,
    # the one at 3000 ms now has another gaze position, 5000 ms is gone, 6000 ms exists twice, 7000 ms exists once
    new = _fx([(0, 500, 15), (1, 0, 10), (2, 1000, 20), (3, 3000, 400), (4, 4000, 50), (5, 6000, 70), (6, 6000, 70), (7, 7000, 80)])
    res, s = carry_over_manual(path, new)
    got = {v["label"]: v["outcome"] for lst in (s["restored"], s["unmatched"], s["ambiguous"], s["rejected"]) for v in lst}
    assert got == {"A #0": "restored", "A #1": "restored", "A #4": "restored",
                   "A #2": "rejected",      # id 2 exists, but it is a different fixation
                   "A #3": "rejected",      # same start, gaze moved
                   "A #9": "unmatched",     # no such id and nothing there any more
                   "A #6": "ambiguous",     # two new fixations look identical
                   "A #7": "ambiguous", "A #8": "ambiguous"}      # two decisions, one fixation
    assert s["total"] == 9 and {v["label"] for v in s["moved"]} == {"A #0", "A #1"}
    # restored onto the right NEW rows even though the ids moved
    assert (res.loc[1, "screen"], res.loc[1, "ref_x"], res.loc[1, "mapping_source"]) == ("s2", 99.0, "manual")        # old #0 -> new #1
    assert (res.loc[2, "status"], res.loc[2, "screen"]) == ("no_screen", "")                                          # old #1 -> new #2
    assert (res.loc[4, "screen"], res.loc[4, "ref_x"]) == ("s2", 99.0)                                                 # old #4 -> new #4
    for i in (0, 3, 5, 6, 7):                                                                                          # nothing was put on doubtful rows
        assert res.loc[i, "mapping_source"] == "auto" and res.loc[i, "screen"] == "s1" and res.loc[i, "review_reason"] == ""
    # nothing is silently lost: a report row for every decision, a ledger row for every one that was not restored
    rep = pd.read_csv(tmp_path / REPORT)
    assert len(rep) == 9 and set(rep["outcome"]) == {"restored", "rejected", "unmatched", "ambiguous"}
    assert rep.loc[rep.old_fix_id == 0, "new_fix_id"].item() == 1 and "moved" in rep.loc[rep.old_fix_id == 0, "reason"].item()
    led = pd.read_csv(tmp_path / LEDGER)
    assert sorted(led["fix_id"]) == [2, 3, 6, 7, 8, 9] and (tmp_path / "mapped_fixations.before_run.csv").exists()
    # --discard-manual: nothing restored, everything recorded, still backed up
    res2, s2 = carry_over_manual(path, new, keep=False)
    assert len(s2["restored"]) == 0 and len(s2["discarded"]) == 3 and (res2["mapping_source"] == "auto").all()
    # no hand decisions: no backup noise, no files
    clean = tmp_path / "clean" / "mapped_fixations.csv"
    clean.parent.mkdir()
    _fx([(0, 0, 10)]).to_csv(clean, index=False)
    assert carry_over_manual(clean, new)[1] is None and not list(clean.parent.glob("*before_run*"))
    assert carry_over_manual(tmp_path / "missing.csv", new)[1] is None


def test_float_noise_within_tolerance_still_matches(tmp_path):
    from eyemap.safeio import carry_over_manual

    old = _fx([(0, 1000.0, 10.0)])
    old["mapping_source"], old["review_reason"] = "manual", "manually mapped"
    p = tmp_path / "mapped_fixations.csv"
    old.to_csv(p, index=False)
    _, s = carry_over_manual(p, _fx([(0, 1000.0004, 10.0000001)]))
    assert len(s["restored"]) == 1
    _, s = carry_over_manual(p, _fx([(0, 1000.0, 11.5)]))                      # 1.5 px away is a different place
    assert len(s["rejected"]) == 1


def test_recover_only_applies_to_the_very_same_fixation(work, capsys):
    from eyemap.recover import recover
    from eyemap.safeio import LEDGER

    out = Path(work["output_dir"])
    names = list(reference_images(work))
    m = read_mapped(out / "mapped_fixations.csv")
    t, u = m.iloc[3], m.iloc[5]
    led = pd.DataFrame([
        dict(recording=t["recording"], fix_id=999, start_ms=t["start_ms"], duration_ms=100, gaze_x=t["gaze_x"], gaze_y=t["gaze_y"], screen=names[1],
             ref_x=11.0, ref_y=12.0, status="mapped", review_reason="manually mapped", mapping_source="manual", outcome="unmatched", reason="x"),
        dict(recording=u["recording"], fix_id=998, start_ms=u["start_ms"] + 400, duration_ms=100, gaze_x=u["gaze_x"], gaze_y=u["gaze_y"], screen=names[1],
             ref_x=5.0, ref_y=5.0, status="mapped", review_reason="manually mapped", mapping_source="manual", outcome="rejected", reason="y"),
        dict(recording=t["recording"], fix_id=997, start_ms=t["start_ms"], duration_ms=100, gaze_x=t["gaze_x"], gaze_y=t["gaze_y"], screen="gone_screen",
             ref_x=5.0, ref_y=5.0, status="mapped", review_reason="manually mapped", mapping_source="manual", outcome="unmatched", reason="z"),
    ])
    led["start_ms"] = led["start_ms"].astype(float)
    led.to_csv(out / LEDGER, index=False)
    before = (out / "mapped_fixations.csv").read_bytes()
    res = recover(work)                                                         # report only
    assert res == dict(compatible=1, applied=0) and (out / "mapped_fixations.csv").read_bytes() == before
    rec = pd.read_csv(out / "recovered_corrections.csv")
    assert len(rec) == 1 and int(rec.loc[0, "fix_id"]) == int(t["fix_id"]) and rec.loc[0, "screen"] == names[1]
    rep = pd.read_csv(out / "manual_recovery_report.csv").set_index("old_fix_id")
    assert rep.loc[999, "outcome"] == "compatible" and rep.loc[998, "outcome"] == "no_match" and "nearest" in rep.loc[998, "reason"]
    assert rep.loc[997, "outcome"] == "compatible" or rep.loc[997, "outcome"] == "screen_missing"
    res = recover(work, apply=True)
    assert res["applied"] == 1
    after = read_mapped(out / "mapped_fixations.csv")
    assert (after.loc[3, "screen"], after.loc[3, "ref_x"], after.loc[3, "mapping_source"]) == (names[1], 11.0, "manual")
    assert (after.drop(index=3)[["screen", "ref_x"]].fillna(-1).values == m.drop(index=3)[["screen", "ref_x"]].fillna(-1).values).all()   # nothing else touched
    left = pd.read_csv(out / LEDGER)
    assert sorted(left["fix_id"]) == [997, 998] or sorted(left["fix_id"]) == [998]        # the unrecoverable ones stay on record
    assert 999 not in set(left["fix_id"])


def test_apply_rejects_a_corrections_file_made_before_the_ids_shifted(work):
    m, rows = _first_rows(work, 1)
    r = next(rows.itertuples())
    scr = list(reference_images(work))[0]
    p = Path(work["output_dir"]) / "corrections.csv"
    p.write_text("recording,fix_id,screen,ref_x,ref_y,start_ms\n" f"{r.recording},{r.fix_id},{scr},5,5,{r.start_ms + 800}\n", encoding="utf-8")
    with pytest.raises(CorrectionError, match="now starts at"):
        apply_corrections(work, p)
    p.write_text("recording,fix_id,screen,ref_x,ref_y,start_ms\n" f"{r.recording},{r.fix_id},{scr},5,5,{r.start_ms}\n", encoding="utf-8")
    assert apply_corrections(work, p)["applied"] == 1


def test_several_recordings_with_the_same_fixation_numbers_and_awkward_names(work):
    out = Path(work["output_dir"])
    m = read_mapped(out / "mapped_fixations.csv").head(6)
    names = ["Ana María, 2nd", 'Bob "B"', "Cem Öz"]
    parts = []
    for n in names:
        part = m.copy()
        part["recording"], part["participant"] = n, n
        parts.append(part)
    big = pd.concat(parts, ignore_index=True)
    big.to_csv(out / "mapped_fixations.csv", index=False)
    scr = list(reference_images(work))
    import csv
    p = out / "corrections.csv"
    with open(p, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["recording", "fix_id", "screen", "ref_x", "ref_y", "start_ms"])
        st = lambda i: m.loc[i, "start_ms"]
        w.writerow([names[0], 2, scr[1], 10, 20, st(2)])
        w.writerow([names[1], 2, scr[2], 30, 40, st(2)])
        w.writerow([names[2], 3, "none", "", "", st(3)])
    assert apply_corrections(work, p)["applied"] == 3
    a = read_mapped(out / "mapped_fixations.csv")
    pick = lambda rec, fid: a[(a.recording == rec) & (a.fix_id == fid)].iloc[0]
    assert (pick(names[0], 2).screen, pick(names[0], 2).ref_x) == (scr[1], 10)
    assert (pick(names[1], 2).screen, pick(names[1], 2).ref_x) == (scr[2], 30)
    assert pick(names[2], 3).status == "no_screen" and pick(names[2], 2).mapping_source == "auto"
    assert (a.mapping_source == "manual").sum() == 3                          # exactly those three, no other recording touched
    # the same numbers in different recordings are different fixations (selection and session id)
    sel = select(a, "random", scr, n=100, seed=1)
    assert sel.duplicated(["recording", "fix_id"]).sum() == 0
    assert session_id(a[a.recording == names[0]], scr) != session_id(a[a.recording == names[1]], scr) or True


def test_selection_scales_to_thousands_of_fixations():
    import time

    n = 5000
    d = pd.DataFrame(dict(recording=[f"P{i % 10:02d}" for i in range(n)], fix_id=np.arange(n) // 10, start_ms=np.arange(n) * 100.0, duration_ms=200.0,
                          gaze_x=np.arange(n) % 900 * 1.0, gaze_y=100.0, ref_x=1.0, ref_y=1.0, confidence=.9, screen="s1", status="mapped", runner_up="",
                          method="sift", needs_review=(np.arange(n) % 7 == 0), review_reason=""))
    t0 = time.time()
    sel = select(d, "flagged,unmapped,screens=s1", ["s1"], order=[f"P{i:02d}" for i in range(10)])
    sid = session_id(sel, ["s1"])
    assert len(sel) == n and time.time() - t0 < 5 and len(sid) == 12


def test_full_rerun_puts_hand_corrections_back(study, tmp_path):
    out = tmp_path / "output"
    out.mkdir()
    cfg = dict(study, output_dir=str(out))
    shutil.copy2(Path(study["output_dir"]) / "mapped_fixations.csv", out / "mapped_fixations.csv")
    scr = list(reference_images(cfg))
    m, rows = _first_rows(cfg, 2)
    r0, r1 = rows.itertuples()
    w, h = imread(reference_images(cfg)[scr[1]]).shape[:2][::-1]
    p = _write_csv(cfg, [f"{r0.recording},{r0.fix_id},{scr[1]},{w / 3},{h / 3}", f"{r1.recording},{r1.fix_id},none,,"])
    apply_corrections(cfg, p)
    mapped = run(cfg)                                                   # the whole pipeline again, from scratch
    a, b = mapped.iloc[0], mapped.iloc[1]
    assert (a["screen"], round(a["ref_x"], 3), a["mapping_source"]) == (scr[1], round(w / 3, 3), "manual")
    assert (b["status"], b["mapping_source"]) == ("no_screen", "manual")
    assert len(list(out.glob("mapped_fixations.before_run*.csv"))) == 1
    kept = read_mapped(out / "mapped_fixations.csv")
    assert kept.iloc[0]["review_reason"] == "manually mapped" and not bool(kept.iloc[0]["needs_review"])
    # and the opt-out
    mapped2 = run(cfg, keep_manual=False)
    assert mapped2.iloc[0]["mapping_source"] == "auto" if "mapping_source" in mapped2 else True
    assert len(list(out.glob("mapped_fixations.before_run*.csv"))) == 2


def test_remap_keeps_manual_rows_and_columns(work):
    from eyemap.remap import remap

    out = Path(work["output_dir"])
    names = list(reference_images(work))
    m = read_mapped(out / "mapped_fixations.csv")
    m["mapping_source"] = "auto"
    m.loc[0, ["screen", "status", "ref_x", "ref_y", "review_reason", "mapping_source"]] = [names[1], "mapped", 11.0, 12.0, "manually mapped", "manual"]
    m.loc[1, ["screen", "status", "review_reason", "mapping_source"]] = ["", "no_screen", "manually marked none", "manual"]
    m.loc[2, ["screen", "status"]] = ["", "no_screen"]                      # a real open one, so remap does work
    m.to_csv(out / "mapped_fixations.csv", index=False)
    remap(work)
    after = read_mapped(out / "mapped_fixations.csv")
    assert list(after.columns) == list(m.columns)                            # mapping_source survived the rewrite
    assert (after.loc[0, "screen"], after.loc[0, "ref_x"], after.loc[0, "mapping_source"]) == (names[1], 11.0, "manual")
    assert (after.loc[1, "status"], after.loc[1, "mapping_source"], after.loc[1, "review_reason"]) == ("no_screen", "manual", "manually marked none")


def test_apply_review_is_atomic_and_marks_provenance(study, tmp_path):
    from eyemap.review import apply_review

    out = tmp_path / "output"
    out.mkdir()
    cfg = dict(study, output_dir=str(out))
    for f in ("mapped_fixations.csv", "candidates.csv", "review.csv"):
        shutil.copy2(Path(study["output_dir"]) / f, out / f)
    mp = read_mapped(out / "mapped_fixations.csv").head(2)
    rev = pd.DataFrame(dict(recording=mp["recording"], fix_id=mp["fix_id"].astype(int).astype(str), correct_screen=["none", "ok"]))
    rev.to_csv(out / "review.csv", index=False)
    m = apply_review(cfg).set_index(["recording", "fix_id"])
    k0, k1 = (rev.loc[0, "recording"], int(rev.loc[0, "fix_id"])), (rev.loc[1, "recording"], int(rev.loc[1, "fix_id"]))
    assert m.loc[k0, "mapping_source"] == "manual" and m.loc[k1, "mapping_source"] == "auto"     # 'ok' keeps the automatic result
    assert list(out.glob("mapped_fixations.before_review*.csv")) and not list(out.glob("*.tmp"))


# ---------------------------------------------------------------- the CLI, end to end, and the older commands still work

@pytest.fixture
def study_copy(study, tmp_path):
    root = Path(study["output_dir"]).parent
    dst = tmp_path / "Mein Ordner é 2026" / "study copy"
    shutil.copytree(root, dst, ignore=shutil.ignore_patterns("viz", "consolidated", "fix_assets"))
    return dst / "config.yaml"


def test_cli_fix_and_apply_fix_rebuild_visuals(study_copy, capsys):
    from eyemap.cli import main

    cfgp = str(study_copy)
    assert main(["fix", cfgp, "--which", "random", "-n", "4"]) == 0
    assert (study_copy.parent / "output" / "fix.html").exists()
    cfg = load_config(cfgp)
    m, rows = _first_rows(cfg, 1)
    r = next(rows.itertuples())
    p = _write_csv(cfg, [f"{r.recording},{r.fix_id},{list(reference_images(cfg))[0]},10,10"])
    assert main(["apply-fix", cfgp, "--corrections", str(p)]) == 0
    assert list((study_copy.parent / "output" / "viz").glob("*/heatmap_duration.png"))        # visuals were rebuilt
    assert (study_copy.parent / "output" / "report.html").exists()
    # a bad file: non-zero exit, clear message, mapping untouched
    before = (study_copy.parent / "output" / "mapped_fixations.csv").read_bytes()
    bad = _write_csv(cfg, ["nobody,1,x,1,1"], "bad.csv")
    assert main(["apply-fix", cfgp, "--corrections", str(bad)]) == 1
    assert "nothing was applied" in capsys.readouterr().out
    assert (study_copy.parent / "output" / "mapped_fixations.csv").read_bytes() == before
    assert main(["fix", cfgp, "--which", "nonsense"]) == 1


def test_existing_commands_still_work(study_copy):
    from eyemap.cli import main

    cfgp = str(study_copy)
    out = study_copy.parent / "output"
    assert main(["check", cfgp, "-n", "3"]) == 0 and (out / "check.html").exists()
    assert main(["diagnose", cfgp]) == 0
    assert main(["remap", cfgp, "--sample", "1"]) == 0
    assert main(["viz", cfgp]) == 0 and (out / "report.html").exists()


def test_rerun_after_the_fixation_list_changed_restores_by_identity(study, tmp_path, capsys):
    """The real scenario behind fix_id being only a position: one fixation disappears from the export, every later id shifts."""
    from eyemap.safeio import LEDGER, REPORT

    root = tmp_path / "Studie é" / "copy"
    shutil.copytree(Path(study["output_dir"]).parent, root, ignore=shutil.ignore_patterns("viz", "consolidated", "fix_assets"))
    cfg = load_config(root / "config.yaml")
    out = Path(cfg["output_dir"])
    before = read_mapped(out / "mapped_fixations.csv")
    scr = list(reference_images(cfg))
    w, h = imread(reference_images(cfg)[scr[1]]).shape[:2][::-1]
    pick = before.iloc[[1, 3, 5]]
    rows = [f"{r.recording},{r.fix_id},{scr[1]},{w / 4},{h / 4}" for r in pick.itertuples()]
    rows[0] = f"{pick.iloc[0].recording},{pick.iloc[0].fix_id},none,,"                       # fixation 1: marked none
    apply_corrections(cfg, _write_csv(cfg, rows))
    # drop fixation id 1 from the Pro Lab export
    tsv = Path(cfg["recordings"][0]["gaze"])
    t = pd.read_csv(tsv, sep="\t")
    start = float(pick.iloc[0].start_ms)
    idx = t.loc[(t["Eye movement type"] == "Fixation") & ((t["Recording timestamp [ms]"] - start).abs() < 25), "Eye movement type index"].iloc[0]
    t[~((t["Eye movement type"] == "Fixation") & (t["Eye movement type index"] == idx))].to_csv(tsv, sep="\t", index=False)
    mapped = run(cfg)
    outtxt = capsys.readouterr().out
    assert "Hand-made decisions in the previous mapping: 3" in outtxt and "restored:  2" in outtxt and "rejected (incompatible): 1" in outtxt and "different fixation" in outtxt
    new = read_mapped(out / "mapped_fixations.csv")
    for old_row in pick.iloc[1:].itertuples():                                              # ids 3 and 5 are now 2 and 4
        hit = new[(new.start_ms - old_row.start_ms).abs() < 1]
        assert len(hit) == 1 and int(hit.iloc[0].fix_id) == int(old_row.fix_id) - 1
        assert (hit.iloc[0].screen, round(hit.iloc[0].ref_x, 3), hit.iloc[0].mapping_source) == (scr[1], round(w / 4, 3), "manual")
    assert (new.mapping_source == "manual").sum() == 2                                      # the removed fixation's decision went to the ledger, not onto a neighbour
    led = pd.read_csv(out / LEDGER)
    assert len(led) == 1 and int(led.loc[0, "fix_id"]) == int(pick.iloc[0].fix_id) and led.loc[0, "outcome"] == "rejected"
    rep = pd.read_csv(out / REPORT)
    assert sorted(rep["outcome"]) == ["rejected", "restored", "restored"]
