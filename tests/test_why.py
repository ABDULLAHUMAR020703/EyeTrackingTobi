"""`eyemap why`: the tap-to-answer page for unmapped frames."""
import json
import re
import shutil
import subprocess
from pathlib import Path

import pandas as pd
import pytest

from eyemap.fix import read_mapped
from eyemap.why import why
from test_fix import _find_chrome, study, work   # noqa: F401  (fixtures + helper)


def _unmap(work, every=2):
    out = Path(work["output_dir"])
    m = read_mapped(out / "mapped_fixations.csv")
    k = m.index[m.fix_id % every == 0]
    m.loc[k, ["screen", "status"]] = ["", "no_screen"]
    m.loc[k, ["ref_x", "ref_y"]] = float("nan")
    m.to_csv(out / "mapped_fixations.csv", index=False)
    return m, k


def _data(page):
    return json.loads(re.search(r"const DATA=(\{.*?\});\n", page.read_text(encoding="utf-8"), re.S).group(1))


def test_page_shows_only_unmapped_frames_and_no_urls(work):
    m, k = _unmap(work)
    page = why(work, n=12)
    d = _data(page)
    want = {(r, int(f)) for r, f in zip(m.loc[k, "recording"], m.loc[k, "fix_id"])}
    got = {(i["recording"], i["fix_id"]) for i in d["items"]}
    assert got and got <= want and len(d["items"]) <= 12 and d["pool"] == len(k)
    assert all((Path(work["output_dir"]) / i["img"]).exists() for i in d["items"])
    text = page.read_text(encoding="utf-8")
    assert not re.search(r"(https?|wss?|ftp)://", text) and "<link" not in text


def test_nothing_unmapped_and_unknown_recording_are_reported(work, capsys):
    assert why(work) is None and "No unmapped fixations" in capsys.readouterr().out      # the synthetic study maps everything
    _unmap(work)
    with pytest.raises(ValueError, match="Unknown recording"):
        why(work, recording="nobody")
    assert why(work, recording=work["recordings"][0]["name"]) is not None


def test_missing_video_is_reported_not_fatal(work, capsys, tmp_path):
    _unmap(work)
    cfg = dict(work, recordings=[dict(r, video=tmp_path / "gone.mp4") for r in work["recordings"]])
    assert why(cfg) is None
    assert "cannot read its video" in capsys.readouterr().out


def test_pick_is_spread_over_recordings(work, tmp_path):
    out = Path(work["output_dir"])
    m = read_mapped(out / "mapped_fixations.csv")
    second = m.copy()
    second["recording"] = "Second é, \"x\""
    pd.concat([m, second]).to_csv(out / "mapped_fixations.csv", index=False)
    cfg = dict(work, recordings=[dict(work["recordings"][0]), dict(work["recordings"][0], name="Second é, \"x\"")])
    m2 = read_mapped(out / "mapped_fixations.csv")
    m2["status"] = "no_screen"
    m2["screen"] = ""
    m2.to_csv(out / "mapped_fixations.csv", index=False)
    d = _data(why(cfg, n=10))
    per = pd.Series([i["recording"] for i in d["items"]]).value_counts()
    assert len(per) == 2 and per.min() >= 4                                    # neither recording crowds out the other


@pytest.mark.skipif(_find_chrome() is None, reason="no Chrome/Edge found (set EYEMAP_CHROME)")
@pytest.mark.parametrize("size", [(1280, 900), (820, 700)])
def test_real_browser_file_protocol(work, tmp_path, size):
    import html as _h
    _unmap(work)
    page = why(work, n=8)
    test = page.with_name("why_selftest.html")
    js = (Path(__file__).parent / "why_selftest.js").read_text(encoding="utf-8")
    test.write_text(page.read_text(encoding="utf-8") + "\n<script>\n" + js + "\n</script>", encoding="utf-8")
    cmd = [_find_chrome(), "--headless=new", "--disable-gpu", "--no-first-run", f"--user-data-dir={tmp_path / 'profile'}",
           f"--window-size={size[0]},{size[1]}", "--virtual-time-budget=30000", "--disable-background-networking",
           "--disable-component-update", "--disable-sync", "--dump-dom", test.resolve().as_uri()]
    out = subprocess.run(cmd, capture_output=True, text=True, timeout=180).stdout
    m = re.findall(r'<pre id="__result">(\{.*?)</pre>', out, re.S)
    assert m and m[-1].strip().startswith("{"), "no report; browser output:\n" + out[-1500:]
    rep = json.loads(_h.unescape(m[-1]))
    assert rep["fails"] == [], rep["fails"]
    assert rep["info"]["location"] == "file:" and rep["info"]["images"] == rep["info"]["items"] >= 4


def test_cli_why(work, tmp_path):
    from eyemap.cli import main

    _unmap(work)
    cfgp = tmp_path / "config.yaml"
    rec = work["recordings"][0]
    cfgp.write_text("\n".join(["references_dir: " + Path(work["references_dir"]).as_posix(), "output_dir: " + Path(work["output_dir"]).as_posix(),
                               "recordings:", f"- name: {rec['name']}", f"  video: {Path(rec['video']).as_posix()}",
                               f"  gaze: {Path(rec['gaze']).as_posix()}"]) + "\n", encoding="utf-8")
    assert main(["why", str(cfgp), "-n", "5"]) == 0 and (Path(work["output_dir"]) / "why.html").exists()
