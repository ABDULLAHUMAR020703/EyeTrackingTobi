"""Say which of a participant's own screens (made with `eyemap grab`) is the same screen as which Figma screen, so that heatmaps,
scan paths and metrics only ever show the Figma screens.

  eyemap equate config.yaml --recording NAME            writes output/equate.html: pair each grabbed screen with its Figma screen
  eyemap equate config.yaml --recording NAME --apply    checks the file you downloaded, stores it as output/equivalents.json and
                                                         converts that recording's dots onto the Figma screens

The pairing is stored once (output/equivalents.json). `eyemap run` and `eyemap remap` then convert automatically, so it survives re-runs.
Positions are converted either by scaling (same layout) or by a perspective transform fitted to matching points you click on both
screens (different layouts). Nothing leaves this computer."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .references import IMG_EXT, imread, imwrite
from .safeio import atomic_csv, backup_file, safe_name

FILE = "equivalents.json"          # what is stored and used by run / remap
ANSWERS_ORIENT = "orient_answers.json"
ANSWERS = "equate_answers.json"    # what the page downloads (kept apart so a new download never overwrites earlier pairings)
MODES = ("scale", "points", "separate")
MAX_SIDE = 1400


class EquateError(ValueError):
    pass


# ----------------------------------------------------------------------------- reading what is stored

def _path(cfg: dict) -> Path:
    return Path(cfg["output_dir"]) / FILE


def entries(cfg: dict) -> list[dict]:
    p = _path(cfg)
    if not p.exists():
        return []
    try:
        doc = json.loads(p.read_text(encoding="utf-8-sig"))
        ents = doc["equivalents"]
        assert isinstance(ents, list)
    except (ValueError, KeyError, AssertionError):
        raise EquateError(f"{p} is damaged (not a file made by 'eyemap equate'). Fix or delete it.")
    return [e for e in ents if isinstance(e, dict)]


def active(cfg: dict) -> list[dict]:
    return [e for e in entries(cfg) if e.get("mode") in ("scale", "points")]


def all_grabbed(cfg: dict) -> set:
    """Screens that only stand in for a Figma screen (never shown as screens of their own)."""
    return {e["screen"] for e in active(cfg)}


def grabbed_by_recording(cfg: dict) -> dict:
    out: dict = {}
    for e in active(cfg):
        out.setdefault(e["recording"], set()).add(e["screen"])
    return out


def _shots(cfg: dict) -> dict:
    return {p.stem: p for p in sorted(Path(cfg["references_dir"]).iterdir()) if p.suffix.lower() in IMG_EXT}


def _transform(e: dict, gsize, fsize):
    """Function (x[], y[]) in the grabbed screen's pixels -> (x[], y[]) in the Figma screen's pixels."""
    gw, gh = gsize
    fw, fh = fsize
    if e["mode"] == "scale":
        return lambda x, y: (np.asarray(x, float) * fw / gw, np.asarray(y, float) * fh / gh)
    H, _ = cv2.findHomography(np.float64(e["src"]), np.float64(e["dst"]), 0)

    def f(x, y):
        pts = np.stack([np.asarray(x, float), np.asarray(y, float)], axis=1).reshape(-1, 1, 2)
        q = cv2.perspectiveTransform(pts, H).reshape(-1, 2)
        return q[:, 0], q[:, 1]
    return f


def _sizes(cfg: dict, e: dict):
    shots = _shots(cfg)
    for k in ("screen", "figma"):
        if e[k] not in shots:
            raise EquateError(f"screen '{e[k]}' is not in the screens folder any more")
    g, f = imread(shots[e["screen"]]), imread(shots[e["figma"]])
    return (g.shape[1], g.shape[0]), (f.shape[1], f.shape[0])


def apply_to_mapped(cfg: dict, mapped: pd.DataFrame):
    """Move every fixation that sits on a grabbed screen onto its Figma screen. Returns (mapped, summary list). Safe to repeat."""
    ents = active(cfg)
    if not ents or not len(mapped):
        return mapped, []
    m = mapped.copy()
    for col in ("ref_x", "ref_y"):                                  # an all-whole-number column loads as integers and cannot take decimals
        m[col] = pd.to_numeric(m[col], errors="coerce").astype(float)
    for col in ("screen", "status"):
        m[col] = m[col].astype(object).where(m[col].notna(), "")
    if "screen_original" not in m.columns:
        m["screen_original"] = ""
    m["screen_original"] = m["screen_original"].astype(object).where(m["screen_original"].notna(), "")
    out = []
    for e in ents:
        mask = (m["recording"].astype(str) == e["recording"]) & (m["screen"] == e["screen"])
        if not mask.any():
            continue
        gs, fs = _sizes(cfg, e)
        for key, want in (("src_size", gs), ("dst_size", fs)):
            if e.get(key) and [int(v) for v in e[key]] != list(want):
                raise EquateError(f"'{e['screen'] if key == 'src_size' else e['figma']}' changed size since you paired it "
                                  f"({e[key][0]}x{e[key][1]} then, {want[0]}x{want[1]} now): pair it again with `eyemap equate`")
        T = _transform(e, gs, fs)
        x, y = m.loc[mask, "ref_x"].astype(float).to_numpy(), m.loc[mask, "ref_y"].astype(float).to_numpy()
        fin = np.isfinite(x) & np.isfinite(y)
        nx, ny = x.copy(), y.copy()
        if fin.any():
            nx[fin], ny[fin] = T(x[fin], y[fin])
        idx = m.index[mask]
        m.loc[idx, "ref_x"], m.loc[idx, "ref_y"] = nx, ny
        inside = fin & (nx >= 0) & (nx <= fs[0]) & (ny >= 0) & (ny <= fs[1])
        st = m.loc[idx, "status"].to_numpy(object).copy()
        for k in range(len(idx)):
            if st[k] in ("mapped", "offscreen") and fin[k]:
                st[k] = "mapped" if inside[k] else "offscreen"
        m.loc[idx, "status"] = st
        m.loc[idx, "screen_original"] = e["screen"]
        m.loc[idx, "screen"] = e["figma"]
        out.append(dict(recording=e["recording"], screen=e["screen"], figma=e["figma"], mode=e["mode"], fixations=int(mask.sum()),
                        outside=int((fin & ~inside).sum())))
    return m, out


def print_summary(rows: list[dict]) -> None:
    for r in rows:
        extra = f" ({r['outside']} fall outside its edges: marked off-screen)" if r["outside"] else ""
        print(f"  '{r['recording']}': {r['fixations']} fixation(s) moved from '{r['screen']}' onto '{r['figma']}' [{r['mode']}]{extra}")


# ----------------------------------------------------------------------------- the page

_PAGE = """<!doctype html><meta charset="utf-8"><title>Which screen is which?</title>
<style>body{font:15px system-ui,sans-serif;margin:0 16px 60px;color:#111}#top{position:sticky;top:0;background:#fff;z-index:5;padding:8px 0;border-bottom:1px solid #ccc}
.card{border:2px solid #ccc;margin:18px 0;padding:10px}.card.ok{border-color:#2a9d3a}.two{display:flex;gap:16px;flex-wrap:wrap;align-items:flex-start}
.pane{flex:1 1 320px;min-width:260px}.lab{font-weight:600;margin-bottom:4px}.box{position:relative;display:inline-block;cursor:default;line-height:0}
.box img{max-width:100%;max-height:68vh;width:auto;height:auto;display:block}.pts .box{cursor:crosshair}
.mk{position:absolute;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;background:#e22;color:#fff;font:bold 12px/22px system-ui;text-align:center;border:2px solid #fff;pointer-events:none}
.th{display:flex;gap:8px;overflow-x:auto;padding:6px 0}.th div{flex:0 0 auto;border:3px solid transparent;cursor:pointer;text-align:center;font-size:12px;max-width:110px;line-height:1.2}
.th img{height:110px;display:block}.th div.sel{border-color:#2a6fdb;background:#eef4ff}.th div.sug span{color:#c60}
button{font-size:15px;padding:5px 12px;margin:4px 6px 4px 0;cursor:pointer}label{margin-right:14px}.chip{font-size:13px;padding:2px 8px;border-radius:10px;background:#eee;margin-left:8px}
.chip.ok{background:#cfe8d2}#warn{background:#fde8e8;border:1px solid #c33;padding:6px 10px;margin:6px 0;display:none}.hint{color:#555}</style>
<div id="top"><div id="prog"></div><div><button id="dl">Download equate_answers.json</button><span id="msg"></span></div><div id="warn"></div></div>
<p>For each screen made from the video (left), choose the <b>same screen in Figma</b> (strip below the pictures). If both are laid out the same
way, keep <b>Same layout</b>. If the layouts differ (other phone shape, items in other places), choose <b>Align with points</b> and click the
<b>same spot on both pictures, alternating: left, right, left, right</b> (at least 4 pairs, spread over the screen, not on one line).
Then press <b>Confirm</b>.</p>
<div id="cards"></div>
<script>
const DATA=@DATA@;
const KEY='eyemap_equate_'+DATA.session,$=id=>document.getElementById(id);
const FIG={};DATA.figma.forEach(f=>FIG[f.name]=f);
let st={},stored=true;
try{st=JSON.parse(localStorage.getItem(KEY)||'{}')||{};}catch(e){stored=false;st={};}
if(!stored){$('warn').style.display='block';$('warn').textContent='This browser blocks saving here: use Download equate_answers.json before closing.';}
DATA.items.forEach(it=>{if(!st[it.name]||typeof st[it.name]!=='object')st[it.name]={figma:it.suggest||'',mode:'scale',src:[],dst:[],done:false};});
function persist(){try{localStorage.setItem(KEY,JSON.stringify(st));}catch(e){$('warn').style.display='block';$('warn').textContent='Could not save in this browser: download before closing.';}}
function say(t,bad){$('msg').textContent=t;$('msg').style.color=bad?'#c22':'#161';}
function valid(it,s){if(s.mode==='separate')return '';if(!s.figma||!FIG[s.figma])return 'Choose the Figma screen first.';
 if(s.mode==='points'){if(s.src.length!==s.dst.length)return 'Every point on the left needs its partner on the right.';if(s.src.length<4)return 'Points mode needs at least 4 pairs ('+s.src.length+' so far).';}return '';}
function mk(box,pts,w,h){box.querySelectorAll('.mk').forEach(n=>n.remove());pts.forEach((p,k)=>{const d=document.createElement('div');d.className='mk';d.textContent=k+1;d.style.left=(100*p[0]/w)+'%';d.style.top=(100*p[1]/h)+'%';box.appendChild(d);});}
const cards={};
DATA.items.forEach((it,n)=>{const s=st[it.name],c=document.createElement('div');c.className='card';
 c.innerHTML='<h3></h3><div class="two"><div class="pane"><div class="lab">Made from the video</div><div class="box" data-side="g"><img></div></div>'+
 '<div class="pane"><div class="lab">Same screen in Figma: <b class="fn"></b></div><div class="box" data-side="f"><img></div></div></div>'+
 '<div class="th"></div><div class="md"><label><input type="radio" value="scale"> Same layout (scale to fit)</label>'+
 '<label><input type="radio" value="points"> Align with points</label><label><input type="radio" value="separate"> No Figma equivalent: keep as a separate screen</label></div>'+
 '<div class="info hint"></div><button class="undo">Undo last point</button><button class="clear">Clear points</button><button class="conf">Confirm</button><span class="err" style="color:#c22"></span>';
 c.querySelector('h3').textContent=(n+1)+'. '+it.name;const chip=document.createElement('span');chip.className='chip';c.querySelector('h3').appendChild(chip);
 c.querySelector('[data-side=g] img').src=it.img;
 const th=c.querySelector('.th');DATA.figma.forEach(f=>{const d=document.createElement('div');d.dataset.n=f.name;const im=document.createElement('img');im.src=f.thumb;d.appendChild(im);
  const t=document.createElement('div');t.textContent=f.name;d.appendChild(t);if(f.name===it.suggest){d.classList.add('sug');const sp=document.createElement('span');sp.textContent='suggested';d.appendChild(sp);}
  d.onclick=()=>{s.figma=f.name;s.src=[];s.dst=[];s.done=false;persist();draw(it);};th.appendChild(d);});
 c.querySelectorAll('input[type=radio]').forEach(r=>{r.name='m'+n;r.onchange=()=>{s.mode=r.value;s.done=false;persist();draw(it);};});
 c.querySelector('.box[data-side=g]').addEventListener('mousedown',e=>pt(it,'g',e));c.querySelector('.box[data-side=f]').addEventListener('mousedown',e=>pt(it,'f',e));
 c.querySelector('.undo').onclick=()=>{if(s.dst.length===s.src.length)s.src.pop();else s.src.pop(); if(s.dst.length>s.src.length)s.dst.length=s.src.length;persist();draw(it);};
 c.querySelector('.clear').onclick=()=>{s.src=[];s.dst=[];s.done=false;persist();draw(it);};
 c.querySelector('.conf').onclick=()=>{const m=valid(it,s);if(m){c.querySelector('.err').textContent=' '+m;return;}c.querySelector('.err').textContent='';s.done=true;persist();draw(it);};
 $('cards').appendChild(c);cards[it.name]=c;draw(it);});
function pt(it,side,e){const s=st[it.name];if(s.mode!=='points'||e.button!==0)return;const box=e.currentTarget,r=box.querySelector('img').getBoundingClientRect();
 const fx=Math.min(1,Math.max(0,(e.clientX-r.left)/r.width)),fy=Math.min(1,Math.max(0,(e.clientY-r.top)/r.height));const f=FIG[s.figma];
 const c=cards[it.name];if(!f){c.querySelector('.err').textContent=' Choose the Figma screen first.';return;}
 if(side==='g'){if(s.src.length>s.dst.length){c.querySelector('.err').textContent=' Now click the same spot on the Figma picture (right).';return;}s.src.push([fx*it.w,fy*it.h]);}
 else{if(s.dst.length>=s.src.length){c.querySelector('.err').textContent=' Click a spot on the left picture first.';return;}s.dst.push([fx*f.w,fy*f.h]);}
 c.querySelector('.err').textContent='';s.done=false;persist();draw(it);e.preventDefault();}
function draw(it){const s=st[it.name],c=cards[it.name],f=FIG[s.figma];
 c.querySelectorAll('input[type=radio]').forEach(r=>r.checked=(r.value===s.mode));
 const fi=c.querySelector('[data-side=f] img'),fp=c.querySelector('[data-side=f]').parentNode;
 if(f){fi.src=f.img;fi.style.display='block';c.querySelector('.fn').textContent=f.name;}else{fi.removeAttribute('src');fi.style.display='none';c.querySelector('.fn').textContent='(choose below)';}
 fp.style.opacity=s.mode==='separate'?.35:1;
 c.querySelectorAll('.th div').forEach(d=>d.classList.toggle('sel',d.dataset.n===s.figma));
 c.classList.toggle('pts',s.mode==='points');mk(c.querySelector('[data-side=g]'),s.src,it.w,it.h);if(f)mk(c.querySelector('[data-side=f]'),s.dst,f.w,f.h);else c.querySelector('[data-side=f]').querySelectorAll('.mk').forEach(n=>n.remove());
 c.querySelector('.info').textContent=s.mode==='points'?('Pairs: '+Math.min(s.src.length,s.dst.length)+(s.src.length>s.dst.length?' (+1 waiting for its partner on the right)':'')+'. Need at least 4.'):(s.mode==='scale'?'The whole left picture is stretched to fit the whole Figma picture.':'This screen stays as it is, as a screen of its own.');
 c.querySelector('.undo').style.display=c.querySelector('.clear').style.display=s.mode==='points'?'':'none';
 const ch=c.querySelector('.chip');ch.textContent=s.done?'confirmed':'not confirmed';ch.className='chip'+(s.done?' ok':'');c.classList.toggle('ok',s.done);prog();}
function prog(){const n=DATA.items.filter(i=>st[i.name].done).length;$('prog').textContent=DATA.recording+':  confirmed '+n+' of '+DATA.items.length;}
function doc(){return {version:1,recording:DATA.recording,session:DATA.session,equivalents:DATA.items.map(it=>{const s=st[it.name],f=FIG[s.figma];
 const e={screen:it.name,figma:s.mode==='separate'?'':s.figma,mode:s.mode,src_size:[it.w,it.h]};if(f)e.dst_size=[f.w,f.h];
 if(s.mode==='points'){e.src=s.src.map(p=>[+p[0].toFixed(2),+p[1].toFixed(2)]);e.dst=s.dst.map(p=>[+p[0].toFixed(2),+p[1].toFixed(2)]);}return e;})};}
$('dl').onclick=()=>{const left=DATA.items.filter(i=>!st[i.name].done).length;if(left)return say(left+' screen(s) are not confirmed yet.',true);
 const u=URL.createObjectURL(new Blob([JSON.stringify(doc(),null,1)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='equate_answers.json';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),2000);
 say('Downloaded. Move equate_answers.json into the output folder, then run the --apply command.');};
window.__eq={st:()=>st,doc,key:KEY};prog();
</script>"""


def _grab_names(cfg: dict, recording: str, screens: list | None) -> list[str]:
    if screens:
        return list(screens)
    p = Path(cfg["output_dir"]) / "grabs.json"
    if not p.exists():
        raise EquateError(f"{p} not found: make the screens with `eyemap grab` first, or list them with --screens NAME ...")
    try:
        doc = json.loads(p.read_text(encoding="utf-8-sig"))
    except ValueError:
        raise EquateError(f"{p} is not valid JSON")
    if doc.get("recording") != recording:
        raise EquateError(f"{p} was made for recording '{doc.get('recording')}', not '{recording}'. Pass the screens with --screens NAME ...")
    return [str(g["name"]) for g in doc.get("grabs", []) if isinstance(g, dict) and "name" in g]


def _small(img: np.ndarray, side: int) -> np.ndarray:
    h, w = img.shape[:2]
    s = min(1.0, side / max(h, w))
    return cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA) if s < 1 else img


def equate_page(cfg: dict, recording: str, screens: list | None = None) -> Path:
    if recording not in {r["name"] for r in cfg["recordings"]}:
        raise EquateError(f"Unknown recording '{recording}'. Available: {', '.join(r['name'] for r in cfg['recordings'])}")
    shots = _shots(cfg)
    names = _grab_names(cfg, recording, screens)
    missing = [n for n in names if n not in shots]
    if missing:
        raise EquateError(f"not in the screens folder: {', '.join(missing)} (run `eyemap grab ... --apply` first)")
    if not names:
        raise EquateError("no grabbed screens to pair")
    taken = all_grabbed(cfg) | set(names)
    figma = [n for n in shots if n not in taken]
    if not figma:
        raise EquateError("there are no other screens in the screens folder to pair with")
    out = Path(cfg["output_dir"])
    assets = out / "equate_assets"
    if assets.exists():
        shutil.rmtree(assets)
    assets.mkdir(parents=True)
    items, figs = [], []
    for i, n in enumerate(names):
        img = imread(shots[n])
        imwrite(assets / f"g{i:02d}.jpg", _small(img, MAX_SIDE), 88)
        low = n.lower()
        sug = next((f for f in sorted(figma, key=len, reverse=True) if low.startswith(f.lower()) and low[len(f):len(f) + 1] in ("", " ", "-", "_", "(")), "")
        items.append(dict(name=n, img=f"equate_assets/g{i:02d}.jpg", w=img.shape[1], h=img.shape[0], suggest=sug))
    for i, n in enumerate(figma):
        img = imread(shots[n])
        imwrite(assets / f"f{i:02d}.jpg", _small(img, MAX_SIDE), 88)
        imwrite(assets / f"t{i:02d}.jpg", _small(img, 220), 80)
        figs.append(dict(name=n, img=f"equate_assets/f{i:02d}.jpg", thumb=f"equate_assets/t{i:02d}.jpg", w=img.shape[1], h=img.shape[0]))
    import hashlib
    sid = hashlib.sha1(json.dumps([recording, [(i["name"], i["w"], i["h"]) for i in items], [(f["name"], f["w"], f["h"]) for f in figs]]).encode()).hexdigest()[:16]
    data = dict(recording=recording, session=sid, items=items, figma=figs)
    page = out / "equate.html"
    page.write_text(_PAGE.replace("@DATA@", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
    print(f"{len(items)} screen(s) to pair with {len(figs)} Figma screen(s). Open: {page}")
    print(f"When every screen is confirmed press 'Download equate_answers.json', move it into {out}, then run:")
    print(f"  eyemap equate <config.yaml> --recording \"{recording}\" --apply")
    return page


# ----------------------------------------------------------------------------- applying

def _check_entry(cfg: dict, recording: str, i: int, e) -> dict:
    where = f"entry #{i}"
    if not isinstance(e, dict):
        raise EquateError(f"{where}: malformed")
    scr, fig, mode = str(e.get("screen", "")), str(e.get("figma", "")), e.get("mode")
    where = f"'{scr}'"
    if mode not in MODES:
        raise EquateError(f"{where}: unknown mode {mode!r}")
    out = dict(recording=recording, screen=scr, figma=fig, mode=mode)
    shots = _shots(cfg)
    if scr not in shots:
        raise EquateError(f"{where}: not in the screens folder")
    if mode == "separate":
        return out
    if fig not in shots or fig == scr:
        raise EquateError(f"{where}: the Figma screen '{fig}' is not in the screens folder" if fig != scr else f"{where}: cannot be equivalent to itself")
    gs, fs = _sizes(cfg, dict(screen=scr, figma=fig))
    for key, want, who in (("src_size", gs, scr), ("dst_size", fs, fig)):
        if e.get(key) and [int(v) for v in e[key]] != list(want):
            raise EquateError(f"{where}: '{who}' has a different size than when the page was made; make the page again")
    out.update(src_size=list(gs), dst_size=list(fs))
    if mode == "points":
        try:
            src, dst = np.array(e["src"], float).reshape(-1, 2), np.array(e["dst"], float).reshape(-1, 2)
        except (KeyError, TypeError, ValueError):
            raise EquateError(f"{where}: the points are missing or malformed")
        if len(src) != len(dst) or len(src) < 4:
            raise EquateError(f"{where}: needs at least 4 matching point pairs (has {min(len(src), len(dst))})")
        if not (np.all(np.isfinite(src)) and np.all(np.isfinite(dst))
                and src.min() >= 0 and (src[:, 0] <= gs[0]).all() and (src[:, 1] <= gs[1]).all()
                and dst.min() >= 0 and (dst[:, 0] <= fs[0]).all() and (dst[:, 1] <= fs[1]).all()):
            raise EquateError(f"{where}: a point lies outside its picture")
        if np.linalg.matrix_rank(src - src.mean(0), tol=1e-6 * max(gs)) < 2 or np.linalg.matrix_rank(dst - dst.mean(0), tol=1e-6 * max(fs)) < 2 \
                or np.ptp(src, axis=0).min() < 0.1 * min(gs) or np.ptp(dst, axis=0).min() < 0.1 * min(fs):
            raise EquateError(f"{where}: the points lie (almost) on a line or too close together; spread them over the screen")
        H, _ = cv2.findHomography(np.float64(src), np.float64(dst), 0)
        if H is None:
            raise EquateError(f"{where}: no consistent alignment could be computed from these points")
        corners = np.float32([[0, 0], [gs[0], 0], [gs[0], gs[1]], [0, gs[1]]]).reshape(-1, 1, 2)
        q = cv2.perspectiveTransform(corners, H).reshape(-1, 2)
        area = 0.5 * abs(sum(q[k, 0] * q[(k + 1) % 4, 1] - q[(k + 1) % 4, 0] * q[k, 1] for k in range(4)))
        def cr(a, b):
            return float(a[0] * b[1] - a[1] * b[0])

        z = [cr(q[(k + 1) % 4] - q[k], q[(k + 2) % 4] - q[(k + 1) % 4]) for k in range(4)]
        convex = all(v > 0 for v in z) or all(v < 0 for v in z)
        if not np.all(np.isfinite(q)) or not convex or not (0.2 <= area / (fs[0] * fs[1]) <= 5):
            raise EquateError(f"{where}: these points give a distorted, implausible alignment; check that each pair marks the same spot and are in the same order")
        out.update(src=src.round(2).tolist(), dst=dst.round(2).tolist())
    return out


def equate_apply(cfg: dict, recording: str, path: Path | None = None) -> dict:
    out_dir = Path(cfg["output_dir"])
    src_file = Path(path) if path else out_dir / ANSWERS
    if not src_file.exists():
        raise EquateError(f"{src_file} not found. Download equate_answers.json from the page and move it into {out_dir} (or pass its path).")
    try:
        doc = json.loads(src_file.read_text(encoding="utf-8-sig"))
    except ValueError as e:
        raise EquateError(f"{src_file} is not valid JSON ({e})")
    if not isinstance(doc, dict) or not isinstance(doc.get("equivalents"), list):
        raise EquateError(f"{src_file} is not a file made by the equate page (no 'equivalents' list)")
    if doc.get("recording") not in (None, recording):
        raise EquateError(f"this file was made for recording '{doc.get('recording')}', not '{recording}'")
    new, seen = [], set()
    for i, e in enumerate(doc["equivalents"], 1):
        c = _check_entry(cfg, recording, i, e)
        if c["screen"] in seen:
            raise EquateError(f"'{c['screen']}' appears twice")
        seen.add(c["screen"])
        new.append(c)
    if not new:
        raise EquateError("the file has no entries")
    figma_names = {c["figma"] for c in new if c["mode"] != "separate"}
    chain = figma_names & {c["screen"] for c in new if c["mode"] != "separate"}
    if chain:
        raise EquateError(f"'{sorted(chain)[0]}' is used both as a grabbed screen and as a Figma screen")
    keep = [e for e in entries(cfg) if not (e.get("recording") == recording and e.get("screen") in seen)]
    other_g = {e["screen"] for e in keep if e.get("mode") in ("scale", "points")}
    if figma_names & other_g:
        raise EquateError(f"'{sorted(figma_names & other_g)[0]}' is itself a grabbed screen of another pairing")
    # all checks passed: store, then convert
    stored = keep + new
    tmp = _path(cfg).with_suffix(".json.tmp")
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp.write_text(json.dumps(dict(version=1, equivalents=stored), indent=1), encoding="utf-8")
    import os
    os.replace(tmp, _path(cfg))
    mf = out_dir / "mapped_fixations.csv"
    summary = []
    if mf.exists():
        mapped = pd.read_csv(mf, keep_default_na=False, na_values=[""])
        moved, summary = apply_to_mapped(cfg, mapped)
        if summary:
            backup = backup_file(mf, "before_equate")
            atomic_csv(moved, mf)
            print(f"Backup: {backup.name}")
    n_sep = sum(c["mode"] == "separate" for c in new)
    print(f"Stored {len(new) - n_sep} pairing(s) in {_path(cfg)}" + (f"; {n_sep} screen(s) kept separate" if n_sep else "") + ".")
    print_summary(summary)
    if not summary:
        print("  (no fixation sits on those screens yet; they will be converted when `eyemap run --only` maps this recording)")
    return dict(stored=len(new) - n_sep, separate=n_sep, moved=sum(r["fixations"] for r in summary))
