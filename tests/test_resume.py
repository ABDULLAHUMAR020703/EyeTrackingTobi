"""Resume for `eyemap run`: an interrupted run continues where it stopped, and a saved result is only ever reused when it is still valid."""
import contextlib
import io
import shutil
from pathlib import Path

import pandas as pd
import pytest

import eyemap.pipeline as pl
from eyemap.fix import apply_corrections, read_mapped, reference_images
from eyemap.pipeline import run
from test_fix import _first_rows, _write_csv, study  # noqa: F401  (fixture)


@pytest.fixture()
def three(study, tmp_path):
    root = tmp_path / "Studie é"
    root.mkdir()
    base = study["recordings"][0]
    short = root / "short.tsv"
    t = pd.read_csv(base["gaze"], sep="\t")
    t[t["Recording timestamp [ms]"] <= 6000].to_csv(short, sep="\t", index=False)
    recs = []
    for n in ("A one", "B two", "C three"):
        v = root / f"{n}.mp4"
        shutil.copy2(base["video"], v)
        recs.append(dict(base, name=n, participant=n, video=v, gaze=short))
    shots = root / "screens"
    shutil.copytree(study["references_dir"], shots)
    return dict(study, recordings=recs, references_dir=shots, output_dir=str(root / "output"))


_REAL = pl.process_recording


def _run(cfg, monkeypatch, boom_on=None, **kw):
    calls = []
    real = _REAL                                              # always the original, never an earlier spy

    def spy(rec, *a, **k):
        calls.append(rec["name"])
        if rec["name"] == boom_on:
            raise KeyboardInterrupt                       # the user closes the window / presses Ctrl+C
        return real(rec, *a, **k)

    monkeypatch.setattr(pl, "process_recording", spy)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            out = run(cfg, **kw)
        except KeyboardInterrupt:
            out = None
    return calls, out, buf.getvalue()


def test_interrupted_run_resumes_and_matches_an_uninterrupted_run(three, monkeypatch, tmp_path):
    out = Path(three["output_dir"])
    calls, res, _ = _run(three, monkeypatch, boom_on="C three")
    assert res is None and calls == ["A one", "B two", "C three"]
    assert not (out / "mapped_fixations.csv").exists()                          # nothing half-written
    assert len(list((out / "checkpoints").glob("*.json"))) == 2                 # but the two finished recordings were saved
    calls, resumed, text = _run(three, monkeypatch)
    assert calls == ["C three"]                                                 # only the unfinished one is mapped again
    assert "reused the result saved" in text and text.count("reused the result saved") == 2
    other = dict(three, output_dir=str(tmp_path / "clean output"))
    _, clean, _ = _run(other, monkeypatch, fresh=True)
    # Two plain fresh runs already differ by <1 px in position (random geometry fitting), so: same decisions, positions within 2 px.
    r, c = resumed.reset_index(drop=True), clean.reset_index(drop=True)
    assert len(r) == len(c) and (r["recording"] == c["recording"]).all() and (r["fix_id"] == c["fix_id"]).all()
    for col in ("screen", "status", "needs_review"):
        assert (r[col].fillna("") == c[col].fillna("")).all(), col
    assert ((r["ref_x"] - c["ref_x"]).abs().fillna(0) < 2).all() and ((r["ref_y"] - c["ref_y"]).abs().fillna(0) < 2).all()


def test_finished_run_is_not_recomputed_and_fresh_forces_it(three, monkeypatch):
    _run(three, monkeypatch)
    calls, _, _ = _run(three, monkeypatch)
    assert calls == []
    calls, _, _ = _run(three, monkeypatch, fresh=True)
    assert calls == ["A one", "B two", "C three"]


@pytest.mark.parametrize("change", ["setting", "screen", "video", "gaze", "name", "offset"])
def test_anything_that_could_change_the_result_invalidates_only_that_recording(three, monkeypatch, change):
    _run(three, monkeypatch)
    cfg = dict(three, recordings=[dict(r) for r in three["recordings"]], matching=dict(three["matching"]))
    if change == "setting":
        cfg["matching"]["ref_width"] = cfg["matching"]["ref_width"] + 50
        expect = ["A one", "B two", "C three"]                                  # affects everyone
    elif change == "screen":
        p = reference_images(cfg)
        f = Path(list(p.values())[0])
        f.write_bytes(f.read_bytes() + b"\0")                                   # any byte change in a screenshot
        expect = ["A one", "B two", "C three"]
    elif change == "video":
        v = Path(cfg["recordings"][1]["video"])
        v.write_bytes(v.read_bytes() + b"\0")
        expect = ["B two"]
    elif change == "gaze":
        cfg["recordings"][2]["gaze"] = Path(cfg["recordings"][2]["gaze"]).with_name("other.tsv")
        shutil.copy2(three["recordings"][2]["gaze"], cfg["recordings"][2]["gaze"])
        expect = ["C three"]
    elif change == "name":
        expect = ["A one"]
        cfg["recordings"][0]["participant_filter"] = None
        cfg["recordings"][0]["recording_filter"] = None
        cfg["recordings"][0]["time_offset_ms"] = 0
        cfg["recordings"][0]["name"] = "A renamed"
    else:
        cfg["recordings"][1]["time_offset_ms"] = 40
        expect = ["B two"]
    calls, _, _ = _run(cfg, monkeypatch)
    assert sorted(calls) == sorted(["A renamed" if c == "A one" and change == "name" else c for c in expect])


def test_damaged_or_tampered_checkpoint_is_ignored_with_a_message(three, monkeypatch):
    out = Path(three["output_dir"])
    _run(three, monkeypatch)
    (out / "checkpoints" / "A_one.pkl").write_bytes(b"garbage")
    (out / "checkpoints" / "B_two.json").write_text("{not json")
    (out / "checkpoints" / "C_three.json").unlink()                              # a .pkl without its .json is never trusted
    calls, res, text = _run(three, monkeypatch)
    assert sorted(calls) == ["A one", "B two", "C three"] and len(res) > 0
    assert "checkpoint damaged" in text and "checkpoint unreadable" in text


def test_hand_decisions_survive_a_resumed_run(three, monkeypatch):
    out = Path(three["output_dir"])
    _run(three, monkeypatch)
    m, rows = _first_rows(three, 2)
    scr = list(reference_images(three))
    r = rows.iloc[1]
    apply_corrections(three, _write_csv(three, [f"{r.recording},{r.fix_id},{scr[1]},11,12"]))
    calls, _, text = _run(three, monkeypatch)
    assert calls == []                                                           # everything reused ...
    after = read_mapped(out / "mapped_fixations.csv")
    row = after[(after.recording == r.recording) & (after.fix_id == r.fix_id)].iloc[0]
    assert (row.mapping_source, row.screen, row.ref_x) == ("manual", scr[1], 11.0)    # ... and the hand decision is still there


def test_unreadable_recording_is_still_skipped_and_never_checkpointed(three, monkeypatch, tmp_path):
    cfg = dict(three, recordings=[dict(r) for r in three["recordings"]])
    cfg["recordings"][1]["video"] = tmp_path / "gone.mp4"
    calls, res, text = _run(cfg, monkeypatch)
    assert set(res["recording"]) == {"A one", "C three"} and "skipped" in text
    assert not (Path(cfg["output_dir"]) / "checkpoints" / "B_two.json").exists()
