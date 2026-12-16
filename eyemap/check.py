"""Quick accuracy check: random mapped fixations, video and screenshot side by side, one click each."""
from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd

from .references import IMG_EXT, imread, imwrite
from .review import _thumb
from .video import FrameSource
from .viz import usable

_PAGE = """<!doctype html><meta charset="utf-8"><title>Accuracy check</title>
<style>body{font:15px system-ui,sans-serif;margin:0 20px 40px}#bar{position:sticky;top:0;background:#fff;padding:12px 0;border-bottom:1px solid #ccc;font-size:18px}
.item{margin:22px 0}img{max-width:100%;display:block}button{font-size:15px;padding:6px 18px;margin:6px 8px 0 0;cursor:pointer}
button.on{background:#222;color:#fff}</style>
<div id="bar"></div>
<p>Left: the video, gaze in green. Middle and right: where the fixation was put (red).
<b>Right</b> = same screen, same item. <b>Slightly off</b> = same screen, neighbouring item. <b>Wrong</b> = other screen or far away.</p>
@ITEMS@
<script>
const n=@N@, a={};
function tally(){const v=Object.values(a), c=k=>v.filter(x=>x===k).length;
 document.getElementById('bar').textContent=`Checked ${v.length} of ${n}  |  Right ${c('r')}  |  Slightly off ${c('o')}  |  Wrong ${c('w')}  |  Can't tell ${c('u')}`;}
document.addEventListener('click',e=>{const b=e.target.closest('button');if(!b)return;
 const d=b.parentElement;d.querySelectorAll('button').forEach(x=>x.classList.remove('on'));b.classList.add('on');a[d.dataset.i]=b.dataset.v;tally();});
tally();
</script>"""

_BUTTONS = "".join(f'<button data-v="{v}">{t}</button>' for v, t in
                   [("r", "Right"), ("o", "Slightly off"), ("w", "Wrong"), ("u", "Can't tell")])


def check(cfg: dict, n: int = 20, seed: int = 0) -> Path | None:
    out = Path(cfg["output_dir"])
    mf = out / "mapped_fixations.csv"
    if not mf.exists():
        print(f"No {mf} yet - run 'eyemap run' first.")
        return None
    ok = usable(pd.read_csv(mf, keep_default_na=False, na_values=[""]))
    if not len(ok):
        print("No mapped fixations to check.")
        return None
    # random, spread evenly over the recordings
    ok = ok.sample(frac=1, random_state=seed)
    pick = ok.assign(turn=ok.groupby("recording").cumcount()).sort_values("turn", kind="stable").head(n)
    shots = {p.stem: p for p in Path(cfg["references_dir"]).iterdir() if p.suffix.lower() in IMG_EXT}
    recs = {r["name"]: r for r in cfg["recordings"]}
    items, k = [], 0
    for name, g in pick.groupby("recording", sort=False):
        try:
            src = FrameSource(recs[name]["video"])
        except (IOError, KeyError) as e:
            print(f"  Recording '{name}' skipped: cannot read its video ({e}).")
            continue
        times = (g["start_ms"] + 0.5 * g["duration_ms"]).tolist()
        for j, frame in src.frames_at(times):
            row = g.iloc[j]
            if frame is None or row["screen"] not in shots:
                continue
            H, W = frame.shape[:2]
            half = 300
            x0 = int(np.clip(row["gaze_x"] - half, 0, max(0, W - 2 * half)))
            y0 = int(np.clip(row["gaze_y"] - half, 0, max(0, H - 2 * half)))
            video = _thumb(frame[y0:y0 + 2 * half, x0:x0 + 2 * half], (row["gaze_x"] - x0, row["gaze_y"] - y0), "video", 520, (0, 255, 0))
            ref = imread(shots[row["screen"]])
            pt = (row["ref_x"], row["ref_y"])
            rh, rw = ref.shape[:2]
            top = int(np.clip(pt[1] - rw / 2, 0, max(0, rh - rw)))  # enlarged area around the point
            zoom = _thumb(ref[top:top + rw], (pt[0], pt[1] - top), "close-up", 520)
            k += 1
            imwrite(out / "check" / f"{k:02d}.jpg", np.hstack([video, _thumb(ref, pt, "whole screen", 520), zoom]), 88)
            caption = f"{k}. {name} - {row['screen']} - at {int(times[j] // 60000)}:{int(times[j] // 1000) % 60:02d}"
            items.append(f'<div class="item"><b>{html.escape(caption)}</b><img src="check/{k:02d}.jpg">'
                         f'<div data-i="{k}">{_BUTTONS}</div></div>')
        src.close()
    if not k:
        print("No video frame could be read for the chosen fixations - nothing to check.")
        return None
    page = out / "check.html"
    page.write_text(_PAGE.replace("@N@", str(k)).replace("@ITEMS@", "\n".join(items)), encoding="utf-8")
    print(f"{k} random mapped fixations written. Open: {page}")
    return page
