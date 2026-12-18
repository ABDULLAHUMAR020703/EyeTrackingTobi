"""Final edge-case round: stale corrections, multi-recording studies with missing assets, the recovery lifecycle, identity rules."""
import contextlib
import io
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from eyemap.config import load_config
from eyemap.fix import CorrectionError, apply_corrections, fix, read_mapped, reference_images
from eyemap.pipeline import run
from eyemap.references import imread
from eyemap.safeio import LEDGER, REPORT, carry_over_manual, safe_name
from test_fix import _first_rows, _fx, _write_csv, study, work   # noqa: F401  (fixtures)

FORBIDDEN = set('<>:"/\\|?*')


def _tsv_cut(src: Path, dst: Path, max_ms: float):
    t = pd.read_csv(src, sep="\t")
    t[t["Recording timestamp [ms]"] <= max_ms].to_csv(dst, sep="\t", index=False)


# ------------------------------------------------------------------ 1. stale-correction protection

def test_start_ms_is_mandatory_unless_legacy_is_explicit(work, capsys):
    out = Path(work["output_dir"])
    m, rows = _first_rows(work, 3)
    scr = list(reference_images(work))[0]
    r = next(rows.itertuples())
    legacy = _write_csv(work, [f"{r.recording},{r.fix_id},{scr},5,5"], legacy=True)
    before = (out / "mapped_fixations.csv").read_bytes()
    with pytest.raises(CorrectionError, match="no start_ms.*--allow-legacy"):
        apply_corrections(work, legacy)
    assert (out / "mapped_fixations.csv").read_bytes() == before
    res = apply_corrections(work, legacy, allow_legacy=True)                        # explicit opt-in, with a loud warning
    assert res["applied"] == 1 and res["legacy"] == 1
    assert "WARNING (--allow-legacy)" in capsys.readouterr().out


def test_legacy_mode_still_rejects_rows_that_do_have_a_stale_start(work):
    m, rows = _first_rows(work, 2)
    scr = list(reference_images(work))[0]
    a, b = rows.itertuples()
    p = Path(work["output_dir"]) / "corrections.csv"
    p.write_text("recording,fix_id,screen,ref_x,ref_y,start_ms\n"
                 f"{a.recording},{a.fix_id},{scr},5,5,\n"                           # legacy row: allowed
                 f"{b.recording},{b.fix_id},{scr},5,5,{b.start_ms + 700}\n")        # stale row: still rejected
    with pytest.raises(CorrectionError, match="stale"):
        apply_corrections(work, p, allow_legacy=True)


def test_right_id_wrong_fixation_and_wrong_recording_are_rejected(work):
    m, rows = _first_rows(work, 2)
    scr = list(reference_images(work))[0]
    a, b = rows.itertuples()
    p = Path(work["output_dir"]) / "c.csv"
    # b's start time attached to a's id: the id "looks" right but names another fixation
    p.write_text(f"recording,fix_id,screen,ref_x,ref_y,start_ms\n{a.recording},{a.fix_id},{scr},5,5,{b.start_ms}\n")
    with pytest.raises(CorrectionError, match="stale"):
        apply_corrections(work, p)
    p.write_text(f"recording,fix_id,screen,ref_x,ref_y,start_ms\nSomeoneElse,{a.fix_id},{scr},5,5,{a.start_ms}\n")
    with pytest.raises(CorrectionError, match="unknown fixation"):
        apply_corrections(work, p)


# ------------------------------------------------------------------ 2. multi-recording studies with missing assets

@pytest.fixture(scope="module")
def multi(study, tmp_path_factory):
    """4 mappable recordings (3 participants; Ana has two videos); 3 that cannot be processed (no video, no export, wrong filter)."""
    root = tmp_path_factory.mktemp("multi") / "Studie mit Leerzeichen é"
    root.mkdir()
    base = study["recordings"][0]
    video, tsv = Path(base["video"]), Path(base["gaze"])
    full, short, shorter = root / "full.tsv", root / "short.tsv", root / "shorter.tsv"
    shutil.copy2(tsv, full)
    _tsv_cut(tsv, short, 6000)
    _tsv_cut(tsv, shorter, 10000)

    def rec(name, who, vid, gaze):
        v = root / vid
        if vid.endswith(".mp4") and not vid.startswith("missing"):
            shutil.copy2(video, v)
        return dict(base, name=name, participant=who, video=v, gaze=gaze)

    recs = [rec("Ana María, 2nd", "Ana", "ana2.mp4", full),
            rec('Bob "B"', "Bob", "bob.mp4", short),
            rec("Cem Öz", "Cem", "cem.mp4", full),
            rec("Ana María, 3rd", "Ana", "ana3.mp4", shorter),                 # second video of the same participant
            rec("Dilara no video", "Dilara", "missing_video.mp4", full),
            rec("Eda no export", "Eda", "eda.mp4", root / "does_not_exist.tsv"),
            dict(rec("Fay wrong filter", "Fay", "fay.mp4", full), recording_filter="NoSuchRecording")]
    cfg = dict(study, recordings=recs, output_dir=str(root / "output"))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        mapped = run(cfg)
    return cfg, mapped, buf.getvalue()


def test_run_skips_unusable_recordings_and_finishes_the_rest(multi):
    cfg, mapped, text = multi
    assert set(mapped["recording"]) == {"Ana María, 2nd", 'Bob "B"', "Cem Öz", "Ana María, 3rd"}
    assert "WARNING: recording 'Dilara no video' skipped - video file not found" in text
    assert "WARNING: recording 'Eda no export' skipped - gaze file not found" in text
    assert "WARNING: recording 'Fay wrong filter' skipped - No rows with Recording name == 'NoSuchRecording'" in text
    assert "3 recording(s) were not re-mapped" in text


def test_recordings_never_collide_or_leak(multi):
    cfg, mapped, _ = multi
    counts = mapped.groupby("recording").size().to_dict()
    assert counts['Bob "B"'] < counts["Ana María, 2nd"] and counts["Ana María, 3rd"] < counts["Ana María, 2nd"]      # different counts
    assert counts["Ana María, 2nd"] == counts["Cem Öz"]
    assert not mapped.duplicated(["recording", "fix_id"]).any()
    # same participant, two recordings: kept apart by recording, together by participant
    assert set(mapped.loc[mapped.participant == "Ana", "recording"]) == {"Ana María, 2nd", "Ana María, 3rd"}
    for name, grp in mapped.groupby("recording"):                                    # a recording only holds its own export's fixations
        limit = {'Bob "B"': 6000, "Ana María, 3rd": 10000}.get(name, 1e12)
        assert grp["start_ms"].max() <= limit + 1 and sorted(grp["fix_id"]) == list(range(len(grp)))


def test_output_file_names_are_valid_on_windows(multi):
    cfg, mapped, _ = multi
    out = Path(cfg["output_dir"])
    bad = [str(p.relative_to(out)) for p in out.rglob("*") if FORBIDDEN & set(p.name)]
    assert bad == []
    assert safe_name('Bob "B"') == "Bob_B" and safe_name("Cem Öz") == "Cem_Öz"


def test_duplicate_or_colliding_recording_names_are_refused(study, tmp_path):
    def cfgfile(names):
        d = tmp_path / ("c" + str(len(list(tmp_path.iterdir()))))
        d.mkdir()
        rec = study["recordings"][0]
        lines = ["references_dir: " + Path(study["references_dir"]).as_posix(), "output_dir: " + (d / "o").as_posix(), "recordings:"]
        for n in names:
            lines += [f"- name: {n}", f"  video: {Path(rec['video']).as_posix()}", f"  gaze: {Path(rec['gaze']).as_posix()}"]
        (d / "config.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return d / "config.yaml"

    with pytest.raises(ValueError, match="same name"):
        load_config(cfgfile(["A1", "A1"]))
    with pytest.raises(ValueError, match="same output files"):
        load_config(cfgfile(["'Bob \"B\"'", '"Bob \'B\'"']))             # Bob "B"  vs  Bob 'B'  -> the same file name
    with pytest.raises(ValueError, match="same output files"):
        load_config(cfgfile(["Cem", "CEM"]))                       # Windows file names ignore case
    assert load_config(cfgfile(["Ana 1", "Ana 2"]))


def test_page_reports_what_could_not_be_shown(multi, tmp_path):
    cfg, mapped, _ = multi
    out = tmp_path / "output"
    out.mkdir()
    m = mapped.copy()
    m.loc[m.recording == "Ana María, 3rd", "start_ms"] += 10 ** 7             # beyond the end of the video: no frame can be read
    m.to_csv(out / "mapped_fixations.csv", index=False)
    recs = [dict(r) for r in cfg["recordings"]]
    for r in recs:
        if r["name"] == "Cem Öz":
            r["video"] = tmp_path / "gone.mp4"                              # video deleted since the run
    cfg2 = dict(cfg, output_dir=str(out), recordings=recs)
    page = fix(cfg2, which="screens=" + ",".join(reference_images(cfg2)))
    text = page.read_text(encoding="utf-8")
    import json
    data = json.loads(re.search(r"const DATA=(\{.*?\});\n", text, re.S).group(1))
    n_ana3, n_cem = int((m.recording == "Ana María, 3rd").sum()), int((m.recording == "Cem Öz").sum())
    shown = {i["recording"] for i in data["items"]}
    assert shown == {"Ana María, 2nd", 'Bob "B"'}                          # the valid recordings still work
    assert data["not_shown"] == n_ana3 + n_cem                             # and the rest is accounted for, not lost
    assert any("Cem Öz" in d and "video cannot be read" in d for d in data["not_shown_detail"])
    assert any("Ana María, 3rd" in d and "without a video frame at that time" in d for d in data["not_shown_detail"])
    assert not any(i["recording"] in ("Cem Öz", "Ana María, 3rd") for i in data["items"])        # nothing leaked into the wrong recording


def test_no_usable_frames_and_missing_screens_give_clear_messages(multi, tmp_path, capsys):
    cfg, mapped, _ = multi
    out = tmp_path / "output"
    out.mkdir()
    mapped.to_csv(out / "mapped_fixations.csv", index=False)
    recs = [dict(r, video=tmp_path / "nope.mp4") for r in cfg["recordings"]]
    nov = dict(cfg, output_dir=str(out), recordings=recs)
    assert fix(nov, which="screens=" + list(reference_images(nov))[0]) is None                  # zero readable frames
    assert "Could not read any video frame" in capsys.readouterr().out
    empty = tmp_path / "empty_screens"
    empty.mkdir()
    assert fix(dict(cfg, output_dir=str(out), references_dir=empty), which="flagged") is None
    assert "No screenshots found" in capsys.readouterr().out
    assert fix(dict(cfg, output_dir=str(out), references_dir=tmp_path / "gone"), which="flagged") is None
    assert "Cannot read the screenshots folder" in capsys.readouterr().out
    m2 = mapped.copy()
    m2["needs_review"] = False
    m2.to_csv(out / "mapped_fixations.csv", index=False)
    assert fix(dict(cfg, output_dir=str(out)), which="flagged") is None                          # zero flagged
    assert "Nothing to review" in capsys.readouterr().out


def test_partially_mapped_and_only_unmapped_recordings(multi, tmp_path):
    from eyemap.check import check
    from eyemap.diagnose import diagnose
    from eyemap.viz import make_all

    cfg, mapped, _ = multi
    out = tmp_path / "output"
    out.mkdir()
    m = mapped.copy()
    only = m.recording == "Cem Öz"                                           # a recording with nothing mapped at all
    m.loc[only, ["screen", "status"]] = ["", "no_screen"]
    m.loc[only, ["ref_x", "ref_y"]] = np.nan
    part = (m.recording == "Ana María, 2nd") & (m.fix_id % 2 == 0)           # a recording that is half mapped
    m.loc[part, ["screen", "status"]] = ["", "no_screen"]
    m.loc[part, ["ref_x", "ref_y"]] = np.nan
    m.to_csv(out / "mapped_fixations.csv", index=False)
    for f in ("candidates.csv",):
        shutil.copy2(Path(cfg["output_dir"]) / f, out / f)
    cfg2 = dict(cfg, output_dir=str(out))
    page = fix(cfg2, which="unmapped")
    import json
    data = json.loads(re.search(r"const DATA=(\{.*?\});\n", page.read_text(encoding="utf-8"), re.S).group(1))
    got = {(i["recording"], i["fix_id"]) for i in data["items"]}
    want = {(r, int(f)) for r, f in zip(m.loc[only | part, "recording"], m.loc[only | part, "fix_id"])}
    assert got == want
    diagnose(cfg2)                                                          # none of these may crash on odd data
    check(cfg2, 5)
    make_all(cfg2)
    assert (out / "report.html").exists()


# ------------------------------------------------------------------ 3. the complete recovery lifecycle

def test_recovery_lifecycle(study, tmp_path, monkeypatch, capsys):
    import eyemap.fix as fixmod
    import eyemap.recover as recmod
    from eyemap.recover import recover

    root = tmp_path / "Study copy é"
    shutil.copytree(Path(study["output_dir"]).parent, root, ignore=shutil.ignore_patterns("viz", "consolidated", "fix_assets"))
    cfg = load_config(root / "config.yaml")
    out = Path(cfg["output_dir"])
    tsv = Path(cfg["recordings"][0]["gaze"])
    original = tsv.read_bytes()
    base = read_mapped(out / "mapped_fixations.csv")
    scr = list(reference_images(cfg))
    w, h = imread(reference_images(cfg)[scr[1]]).shape[:2][::-1]
    ids = [1, 3, 5, 7, 9]
    rows = [f"{base.iloc[i].recording},{base.iloc[i].fix_id},{scr[1]},{10 + i},{20 + i}" for i in ids]
    rows[4] = f"{base.iloc[9].recording},{base.iloc[9].fix_id},none,,"
    # 1. apply manual corrections
    apply_corrections(cfg, _write_csv(cfg, rows))
    t0 = pd.read_csv(tsv, sep="\t")
    idx_of = lambda fid: t0.loc[(t0["Eye movement type"] == "Fixation") & ((t0["Recording timestamp [ms]"] - base.iloc[fid].start_ms).abs() < 25),
                                "Eye movement type index"].iloc[0]
    # 2. "change the gaze filter": fixation 1 disappears, fixation 3 appears twice (two identical look-alikes)
    t = t0.copy()
    gone, dup = idx_of(1), idx_of(3)
    t = t[~((t["Eye movement type"] == "Fixation") & (t["Eye movement type index"] == gone))]
    extra = t[(t["Eye movement type"] == "Fixation") & (t["Eye movement type index"] == dup)].copy()
    extra["Eye movement type index"] = int(t0["Eye movement type index"].max()) + 5
    pd.concat([t, extra]).to_csv(tsv, sep="\t", index=False)
    # 3. run again
    run(cfg)
    printed = capsys.readouterr().out
    assert "Hand-made decisions in the previous mapping: 5" in printed and "restored:  3" in printed
    new = read_mapped(out / "mapped_fixations.csv")
    # 4. compatible ones restored (ids shifted), unmatched and ambiguous ones retained and NOT applied
    kept = new[new.mapping_source == "manual"]
    assert len(kept) == 3 and set(kept.start_ms.round()) == {round(base.iloc[i].start_ms) for i in (5, 7, 9)}
    led = pd.read_csv(out / LEDGER)
    assert sorted(led.fix_id) == [1, 3] and set(led.outcome) <= {"rejected", "unmatched", "ambiguous"}
    rep = pd.read_csv(out / REPORT)
    assert "ambiguous" in set(rep.outcome) and (rep.outcome != "restored").sum() == 2
    dup_rows = new[(new.start_ms - base.iloc[3].start_ms).abs() < 1]
    assert len(dup_rows) == 2 and (dup_rows.mapping_source == "auto").all()               # the look-alikes got nothing
    # 5. recover now: nothing compatible, nothing applied, mapping untouched
    snap = (out / "mapped_fixations.csv").read_bytes()
    assert recover(cfg) == dict(compatible=0, applied=0)
    assert recover(cfg, apply=True)["applied"] == 0
    assert (out / "mapped_fixations.csv").read_bytes() == snap and len(pd.read_csv(out / LEDGER)) == 2
    outcomes = pd.read_csv(out / "manual_recovery_report.csv").set_index("old_fix_id").outcome.to_dict()
    assert outcomes[3] == "ambiguous" and outcomes[1] == "no_match"
    assert len(pd.read_csv(out / "recovered_corrections.csv")) == 0
    # 6. the filter is changed back; a full run restores what it can, the two pending decisions are still pending
    tsv.write_bytes(original)
    run(cfg)
    capsys.readouterr()
    assert len(pd.read_csv(out / LEDGER)) == 2
    snap = (out / "mapped_fixations.csv").read_bytes()
    # 7. inspect: both are compatible now (the dry run changes nothing)
    assert recover(cfg) == dict(compatible=2, applied=0)
    rc = pd.read_csv(out / "recovered_corrections.csv")
    assert len(rc) == 2 and rc.start_ms.notna().all() and (out / "mapped_fixations.csv").read_bytes() == snap
    # 8. interrupted recovery: the mapping write fails -> nothing changes, nothing leaves the ledger
    real_fix_atomic = fixmod.atomic_csv
    monkeypatch.setattr(fixmod, "atomic_csv", lambda *a, **k: (_ for _ in ()).throw(OSError("disk full")))
    with pytest.raises(OSError):
        recover(cfg, apply=True)
    monkeypatch.setattr(fixmod, "atomic_csv", real_fix_atomic)
    assert (out / "mapped_fixations.csv").read_bytes() == snap and len(pd.read_csv(out / LEDGER)) == 2
    # 9. interrupted AFTER the mapping was updated (ledger write fails): decisions are in the mapping AND still on the ledger
    real_rec_atomic = recmod.atomic_csv
    def flaky(df, path):
        if Path(path).name == LEDGER:
            raise OSError("killed")
        return real_rec_atomic(df, path)
    monkeypatch.setattr(recmod, "atomic_csv", flaky)
    with pytest.raises(OSError):
        recover(cfg, apply=True)
    monkeypatch.setattr(recmod, "atomic_csv", real_rec_atomic)
    mid = read_mapped(out / "mapped_fixations.csv")
    assert (mid.mapping_source == "manual").sum() == 5 and len(pd.read_csv(out / LEDGER)) == 2
    # 10. run it again: the leftovers are recognised as already done and only now leave the ledger; repeating changes nothing
    snap = (out / "mapped_fixations.csv").read_bytes()
    assert recover(cfg, apply=True)["applied"] == 0
    assert len(pd.read_csv(out / LEDGER)) == 0 and (out / "mapped_fixations.csv").read_bytes() == snap
    assert recover(cfg, apply=True) == dict(compatible=0, applied=0)
    final = read_mapped(out / "mapped_fixations.csv")
    assert (final.mapping_source == "manual").sum() == 5
    pos = lambda i: final[(final.start_ms - base.iloc[i].start_ms).abs() < 1].iloc[0]
    assert (pos(1).screen, pos(1).ref_x) == (scr[1], 11.0) and pos(9).status == "no_screen"


def test_recover_handles_conflicting_ledger_entries(work):
    from eyemap.recover import recover

    out = Path(work["output_dir"])
    names = list(reference_images(work))
    m = read_mapped(out / "mapped_fixations.csv")
    t = m.iloc[4]
    def row(fid, screen, x):
        return dict(recording=t["recording"], fix_id=fid, start_ms=t["start_ms"], duration_ms=100, gaze_x=t["gaze_x"], gaze_y=t["gaze_y"], screen=screen,
                    ref_x=x, ref_y=7.0, status="mapped", review_reason="manually mapped", mapping_source="manual", outcome="ambiguous", reason="c")
    pd.DataFrame([row(500, names[1], 1.0), row(501, names[2], 2.0)]).to_csv(out / LEDGER, index=False)     # two opinions on one fixation
    snap = (out / "mapped_fixations.csv").read_bytes()
    res = recover(work, apply=True)
    assert res == dict(compatible=0, applied=0) and (out / "mapped_fixations.csv").read_bytes() == snap
    assert len(pd.read_csv(out / LEDGER)) == 2                                   # neither was resolved for the user


# ------------------------------------------------------------------ 4. fixation identity rules

def _restore(tmp_path, old_rows, new_rows):
    old = _fx(old_rows)
    old["mapping_source"], old["review_reason"] = "manual", "manually mapped"
    p = tmp_path / "mapped_fixations.csv"
    old.to_csv(p, index=False)
    return carry_over_manual(p, _fx(new_rows))


def test_identity_is_discriminative_but_never_guesses(tmp_path):
    # same start time, different gaze: two different fixations, each decision finds its own
    res, s = _restore(tmp_path, [(0, 1000, 10), (1, 1000, 200)], [(0, 1000, 200), (1, 1000, 10)])
    assert len(s["restored"]) == 2 and res.loc[1, "mapping_source"] == "manual" and res.loc[0, "mapping_source"] == "manual"
    # same start AND gaze twice: ambiguous, nothing restored
    _, s = _restore(tmp_path, [(0, 1000, 10)], [(0, 1000, 10), (1, 1000, 10)])
    assert len(s["ambiguous"]) == 1 and not s["restored"]
    # very close timestamps: within tolerance of two candidates -> ambiguous; clearly apart -> unique
    _, s = _restore(tmp_path, [(0, 1000.0, 10)], [(0, 1000.0, 10), (1, 1000.8, 10)])
    assert len(s["ambiguous"]) == 1
    _, s = _restore(tmp_path, [(0, 1000.0, 10)], [(0, 1000.0, 10), (1, 1002.0, 10)])
    assert len(s["restored"]) == 1
    # tolerance is NOT widened: 1.2 ms or 1.2 px away is a different fixation
    _, s = _restore(tmp_path, [(0, 1000.0, 10)], [(0, 1001.2, 10)])
    assert not s["restored"] and len(s["rejected"]) == 1
    _, s = _restore(tmp_path, [(0, 1000.0, 10.0)], [(0, 1000.0, 11.2)])
    assert not s["restored"]
    # tiny float noise is fine
    _, s = _restore(tmp_path, [(0, 1000.0, 10.0)], [(0, 1000.0000001, 10.0000004)])
    assert len(s["restored"]) == 1
    # ids shifted after filtering, decisions for two different fixations stay on their own fixation
    res, s = _restore(tmp_path, [(0, 1000, 10), (1, 2000, 20)], [(0, 500, 5), (1, 1000, 10), (2, 1500, 15), (3, 2000, 20)])
    assert res.loc[1, "mapping_source"] == "manual" and res.loc[3, "mapping_source"] == "manual" and res.loc[[0, 2], "mapping_source"].eq("auto").all()


def test_real_fixation_generation_has_distinct_identities(study):
    """The identity (recording, start_ms, gaze_x, gaze_y) separates every fixation the actual loader produces."""
    from eyemap.gaze_io import load_fixations

    rec = study["recordings"][0]
    f = load_fixations(rec["gaze"], study["gaze"], rec["recording_filter"], rec["participant_filter"])
    assert not f.duplicated(["start_ms", "x", "y"]).any()
    assert f["start_ms"].diff().dropna().min() > 5                 # consecutive fixations are far apart compared with the 1 ms tolerance


# ------------------------------------------------------------------ 6. every command still works with manual decisions in place

def test_all_commands_with_manual_decisions_present(study, tmp_path):
    from eyemap.cli import main

    root = tmp_path / "Mein Ordner é" / "copy"
    shutil.copytree(Path(study["output_dir"]).parent, root, ignore=shutil.ignore_patterns("viz", "consolidated", "fix_assets"))
    cfgp = str(root / "config.yaml")
    cfg = load_config(cfgp)
    out = Path(cfg["output_dir"])
    scr = list(reference_images(cfg))
    base = read_mapped(out / "mapped_fixations.csv")
    r = base.iloc[2]
    apply_corrections(cfg, _write_csv(cfg, [f"{r.recording},{r.fix_id},{scr[1]},7,8"]))
    manual_before = read_mapped(out / "mapped_fixations.csv").query("mapping_source == 'manual'")
    assert main(["fix", cfgp, "--which", "random", "-n", "3", "--include-fixed"]) == 0
    assert main(["recover", cfgp]) == 0                                            # no ledger: a clear message, not an error
    assert main(["diagnose", cfgp]) == 0 and main(["check", cfgp, "-n", "3"]) == 0 and main(["remap", cfgp, "--sample", "1"]) == 0
    bad = _write_csv(cfg, [f"{r.recording},{r.fix_id},{scr[0]},7,8"], "legacy.csv", legacy=True)
    assert main(["apply-fix", cfgp, "--corrections", str(bad)]) == 1                # strict by default
    assert main(["apply-fix", cfgp, "--corrections", str(bad), "--allow-legacy"]) == 0
    # apply-review on top of manual decisions
    mp = read_mapped(out / "mapped_fixations.csv").head(4)
    pd.DataFrame(dict(recording=mp.recording, fix_id=mp.fix_id.astype(int).astype(str), correct_screen=["ok", "", "", ""])).to_csv(out / "review.csv", index=False)
    assert main(["apply-review", cfgp]) == 0
    after = read_mapped(out / "mapped_fixations.csv")
    row = after[(after.recording == r.recording) & (after.fix_id == r.fix_id)].iloc[0]
    assert row.mapping_source == "manual" and row.screen == scr[0]
    assert main(["run", cfgp, "--no-viz"]) == 0
    again = read_mapped(out / "mapped_fixations.csv")
    row = again[(again.recording == r.recording) & (again.fix_id == r.fix_id)].iloc[0]
    assert row.mapping_source == "manual" and row.screen == scr[0]                   # survives a complete re-run


def test_temporarily_unreadable_recording_keeps_its_previous_results(multi, tmp_path):
    """A drive that is unplugged for one re-run must not wipe that recording's earlier mapping or hand decisions."""
    cfg, _, _ = multi
    out = tmp_path / "output"
    shutil.copytree(cfg["output_dir"], out)
    cfg2 = dict(cfg, output_dir=str(out))
    m = read_mapped(out / "mapped_fixations.csv")
    r = m[m.recording == "Cem Öz"].iloc[3]
    scr = list(reference_images(cfg2))
    apply_corrections(cfg2, _write_csv(cfg2, [f'{r.recording},{r.fix_id},{scr[1]},9,9']))
    recs = [dict(x, video=tmp_path / "unplugged.mp4") if x["name"] == "Cem Öz" else dict(x) for x in cfg["recordings"]]
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        again = run(dict(cfg2, recordings=recs))
    assert "'Cem Öz': its previous mapping was kept as it was" in buf.getvalue()
    before = m[m.recording == "Cem Öz"].reset_index(drop=True)
    after = read_mapped(out / "mapped_fixations.csv")
    cem = after[after.recording == "Cem Öz"].reset_index(drop=True)
    assert len(cem) == len(before) and (cem.mapping_source == "manual").sum() == 1                  # rows and the hand decision are still there
    assert set(after.recording) == set(m.recording)


def test_fix_can_be_limited_to_one_recording(multi, tmp_path):
    from eyemap.fix import select

    cfg, mapped, _ = multi
    m = mapped.copy()
    m["status"] = "no_screen"                                                    # everything unmapped, in four recordings
    every = select(m, "unmapped", list(reference_images(cfg)))
    one = select(m, "unmapped", list(reference_images(cfg)), recording="Cem Öz")
    assert set(every["recording"]) == set(m["recording"]) and len(set(every["recording"])) == 4
    assert set(one["recording"]) == {"Cem Öz"} and len(one) == int((m.recording == "Cem Öz").sum())
    out = tmp_path / "o"
    out.mkdir()
    m.to_csv(out / "mapped_fixations.csv", index=False)
    cfg2 = dict(cfg, output_dir=str(out))
    with pytest.raises(ValueError, match="Unknown recording"):
        fix(cfg2, which="unmapped", recording="nobody")
    page = fix(cfg2, which="unmapped", recording="Cem Öz", limit=10)
    import json
    data = json.loads(re.search(r"const DATA=(\{.*?\});\n", page.read_text(encoding="utf-8"), re.S).group(1))
    assert {i["recording"] for i in data["items"]} == {"Cem Öz"} and len(data["items"]) <= 10
