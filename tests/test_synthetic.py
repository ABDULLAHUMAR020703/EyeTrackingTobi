"""End-to-end check on synthetic data with near-identical screens."""
from eyemap.config import load_config
from eyemap.pipeline import run
from eyemap.synth import generate
from eyemap.validate import compare
from eyemap.viz import make_all


def test_end_to_end(tmp_path):
    generate(tmp_path, duration_s=40, participants=2)
    cfg = load_config(tmp_path / "config.yaml")
    run(cfg)
    make_all(cfg)
    res = compare(tmp_path / "output" / "mapped_fixations.csv", tmp_path / "P01" / "ground_truth.csv", recording="P01")
    assert res["compared"] > 50
    assert res["screen_accuracy"] > 0.9
    assert res["median_error_px"] < 10
    out = tmp_path / "output"
    assert (out / "summary.csv").exists() and (out / "report.html").exists()
    assert list((out / "viz").glob("*/heatmap_duration.png"))
    assert list((out / "viz").glob("*/beeswarm.mp4"))
    for f in ("consolidated/timeline.png", "consolidated/screen_flow.png", "consolidated/attention_per_screen.png",
              "metrics_aoi_all_recordings.csv", "metrics_all_recordings.csv"):
        assert (out / f).exists(), f
    assert list((out / "consolidated" / "gaze_plot").glob("*.png"))
