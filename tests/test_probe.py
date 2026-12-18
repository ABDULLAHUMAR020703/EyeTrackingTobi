"""`eyemap probe`: numbers-only comparison of a badly mapped recording with a good one."""
import shutil
from pathlib import Path

import pandas as pd
import pytest

from eyemap.fix import read_mapped
from eyemap.probe import probe
from test_fix import study, work   # noqa: F401  (fixtures)


@pytest.fixture()
def two(work, tmp_path):
    base = work["recordings"][0]
    v2 = tmp_path / "second é.mp4"
    shutil.copy2(base["video"], v2)
    out = Path(work["output_dir"])
    m = read_mapped(out / "mapped_fixations.csv")
    b = m.copy()
    b["recording"] = "Bad one"
    pd.concat([m, b]).to_csv(out / "mapped_fixations.csv", index=False)
    return dict(work, recordings=[dict(base), dict(base, name="Bad one", video=v2)]), base["name"]


def test_probe_prints_numbers_only_and_compares(two, capsys):
    cfg, good = two
    res = probe(cfg, "Bad one", n=6)
    text = capsys.readouterr().out
    assert set(res) == {"Bad one", good}                                        # the yardstick was picked automatically
    for r in res.values():
        assert r["frames"] > 0 and r["size"] and r["keypoints"] > 0
        assert r["as configured"].endswith(")") and "median inliers" in r["as configured"]
    assert "the problem one" in text and "yardstick" in text
    assert ".mp4" not in text and "\\" not in text.split("Probing")[-1]          # no file names in the table
    assert (Path(cfg["output_dir"]) / "mapped_fixations.csv").exists()           # and nothing else was touched


def test_probe_reports_unknown_names_and_unreadable_video(two, tmp_path, capsys):
    cfg, good = two
    with pytest.raises(ValueError, match="Unknown recording"):
        probe(cfg, "nobody")
    cfg2 = dict(cfg, recordings=[cfg["recordings"][0], dict(cfg["recordings"][1], video=tmp_path / "gone.mp4")])
    res = probe(cfg2, "Bad one", n=4)
    assert "cannot read the video of 'Bad one'" in capsys.readouterr().out and set(res) == {good}


def test_probe_without_results_file(work, tmp_path, capsys):
    cfg = dict(work, output_dir=str(tmp_path / "empty"))
    assert probe(cfg, work["recordings"][0]["name"]) is None
    assert "run 'eyemap run' first" in capsys.readouterr().out
