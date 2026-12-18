"""`eyemap grab`: make reference screens from a recording's own video, for a participant whose phone looks different from your
Figma screens (other phone, dark mode, text size, app version ...).

  1. `eyemap grab config.yaml --recording NAME`      writes output/grab.html  (offline; frames taken from the video)
  2. In the page: pick a frame where the phone is clear, click the 4 corners of the phone SCREEN, name it, Save. Repeat per screen.
     Download grabs.json and move it into the output folder.
  3. `eyemap grab config.yaml --recording NAME --apply`  cuts each screen out (perspective straightened, like a screenshot) and
     saves it as a PNG in the screens folder. Then `eyemap run config.yaml --only NAME` maps that recording against them.
Everything stays on this computer."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import cv2
import numpy as np

from .references import IMG_EXT, imwrite
from .safeio import safe_name
from .video import FrameSource

BAD_CHARS = set('\\/:*?"<>|')
MIN_SIDE_PX = 120


def _tag(s: str) -> str:
    return hashlib.sha1(s.encode("utf-8")).hexdigest()[:8]


_PAGE = """<!doctype html><meta charset="utf-8"><title>Grab screens</title>
<style>body{font:15px system-ui,sans-serif;margin:0 16px 40px;color:#111}#top{position:sticky;top:0;background:#fff;z-index:5;padding:8px 0;border-bottom:1px solid #ccc}
#stage{position:relative;display:inline-block;margin-top:8px;cursor:crosshair;user-select:none}#frame{display:block;max-width:100%;height:auto}
svg{position:absolute;left:0;top:0;width:100%;height:100%;pointer-events:none}button{font-size:15px;padding:5px 12px;margin:3px 6px 3px 0;cursor:pointer}
input[type=text]{font-size:15px;padding:5px;width:340px}#warn{background:#fde8e8;border:1px solid #c33;padding:6px 10px;margin:6px 0;display:none}
li{margin:3px 0}.m{color:#555}</style>
<div id="top"><div id="info"></div>
<div><button id="prev">&#9664; earlier [Left]</button><input type="range" id="sl" min="0" value="0" style="width:420px"><button id="next">later &#9654; [Right]</button>
<span id="tm"></span></div>
<div>Click the 4 corners of the phone <b>screen</b> in this order: <b>top-left, top-right, bottom-right, bottom-left</b> (drag a corner to adjust).
<button id="reset">Reset corners [Esc]</button></div>
<div>Name: <input type="text" id="nm" list="names" placeholder="e.g. Home screen - @REC@"><datalist id="names"></datalist>
<button id="save">Save this screen</button> <button id="dl">Download grabs.json</button> <span id="msg"></span></div><div id="warn"></div></div>
<div id="stage"><img id="frame" alt="video frame"><svg id="ov"></svg></div>
<h3>Saved screens</h3><ul id="list"></ul>
<script>
const DATA=@DATA@;
const KEY='eyemap_grab_'+DATA.session,$=id=>document.getElementById(id);
let idx=0,pts=[],grabs=[],drag=-1,stored=true;
try{grabs=JSON.parse(localStorage.getItem(KEY)||'[]')||[];}catch(e){stored=false;grabs=[];}
if(!stored){$('warn').style.display='block';$('warn').textContent='This browser blocks saving here: use Download grabs.json before closing.';}
function persist(){try{localStorage.setItem(KEY,JSON.stringify(grabs));}catch(e){$('warn').style.display='block';$('warn').textContent='Could not save in this browser: download grabs.json before closing.';}}
const mmss=ms=>Math.floor(ms/60000)+':'+String(Math.floor(ms/1000)%60).padStart(2,'0');
$('sl').max=DATA.frames.length-1;
DATA.existing.forEach(n=>{const o=document.createElement('option');o.value=n;$('names').appendChild(o);});
function show(i){idx=Math.max(0,Math.min(DATA.frames.length-1,i));pts=[];$('frame').src=DATA.frames[idx].img;$('sl').value=idx;
 $('tm').textContent=' at '+mmss(DATA.frames[idx].t_ms)+'  ('+(idx+1)+' / '+DATA.frames.length+')';draw();}
function draw(){const sv=$('ov');sv.setAttribute('viewBox','0 0 1 1');sv.setAttribute('preserveAspectRatio','none');let h='';
 const c=['#e22','#2a2','#26e','#e90'];
 if(pts.length>1){h+='<polyline fill="rgba(255,0,0,.12)" stroke="#e22" stroke-width="0.003" vector-effect="non-scaling-stroke" points="'+pts.concat(pts.length===4?[pts[0]]:[]).map(p=>p[0]+','+p[1]).join(' ')+'"/>';}
 pts.forEach((p,k)=>{h+='<circle cx="'+p[0]+'" cy="'+p[1]+'" r="0.006" fill="'+c[k]+'" stroke="#fff" stroke-width="0.0015"/>';});
 sv.innerHTML=h;
 $('info').textContent=DATA.recording+'    corners placed: '+pts.length+' of 4    (a frame every '+DATA.every+' s; keys: Left/Right = step, Esc = reset)';}
function ev(e){const r=$('frame').getBoundingClientRect();return [Math.min(1,Math.max(0,(e.clientX-r.left)/r.width)),Math.min(1,Math.max(0,(e.clientY-r.top)/r.height))];}
function near(p){const r=$('frame').getBoundingClientRect();let b=-1,bd=14*14;pts.forEach((q,k)=>{const dx=(q[0]-p[0])*r.width,dy=(q[1]-p[1])*r.height,d=dx*dx+dy*dy;if(d<bd){bd=d;b=k;}});return b;}
$('stage').addEventListener('mousedown',e=>{if(e.button!==0)return;const p=ev(e),k=near(p);if(k>=0){drag=k;}else if(pts.length<4){pts.push(p);draw();}e.preventDefault();});
window.addEventListener('mousemove',e=>{if(drag<0)return;pts[drag]=ev(e);draw();});
window.addEventListener('mouseup',()=>{drag=-1;});
$('reset').onclick=()=>{pts=[];draw();};$('prev').onclick=()=>show(idx-1);$('next').onclick=()=>show(idx+1);$('sl').oninput=e=>show(parseInt(e.target.value,10));
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT'&&e.target.type==='text')return;if(e.ctrlKey||e.metaKey||e.altKey)return;
 if(e.key==='ArrowLeft'){show(idx-1);e.preventDefault();}else if(e.key==='ArrowRight'){show(idx+1);e.preventDefault();}else if(e.key==='Escape'){pts=[];draw();}});
function convexOk(q){let s=0;for(let i=0;i<4;i++){const a=q[i],b=q[(i+1)%4],c=q[(i+2)%4];const z=(b[0]-a[0])*(c[1]-b[1])-(b[1]-a[1])*(c[0]-b[0]);if(z<=0)return false;}return true;}
function renderList(){const ul=$('list');ul.innerHTML='';grabs.forEach((g,k)=>{const li=document.createElement('li');li.textContent=(k+1)+'. '+g.name+'  (frame at '+mmss(g.t_ms)+') ';
 const b=document.createElement('button');b.textContent='delete';b.onclick=()=>{grabs.splice(k,1);persist();renderList();};li.appendChild(b);ul.appendChild(li);});}
function say(t,bad){$('msg').textContent=t;$('msg').style.color=bad?'#c22':'#161';}
$('save').onclick=()=>{const name=$('nm').value.trim();
 if(pts.length!==4)return say('Click all 4 corners first.',true);
 if(!name)return say('Type a name for this screen.',true);
 if([...name].some(c=>'\\\\/:*?"<>|'.includes(c)))return say('The name cannot contain  \\\\ / : * ? " < > |',true);
 if(!convexOk(pts))return say('The corners must go top-left, top-right, bottom-right, bottom-left (clockwise, as you look at the picture), without crossing. Going the other way round gives a mirrored screen.',true);
 if(grabs.some(g=>g.name.toLowerCase()===name.toLowerCase()))return say('You already saved a screen with this name.',true);
 if(DATA.existing.some(n=>n.toLowerCase()===name.toLowerCase()))return say('A screen with this name already exists in your screens folder: choose another name.',true);
 grabs.push({name:name,t_ms:DATA.frames[idx].t_ms,corners:pts.map(p=>[+p[0].toFixed(5),+p[1].toFixed(5)])});persist();renderList();
 say('Saved "'+name+'". Pick the next screen.');$('nm').value='';pts=[];draw();};
$('dl').onclick=()=>{if(!grabs.length)return say('Nothing saved yet.',true);
 const j=JSON.stringify({recording:DATA.recording,session:DATA.session,video_size:DATA.video_size,grabs:grabs},null,1);
 const u=URL.createObjectURL(new Blob([j],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='grabs.json';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),2000);
 say('Downloaded. Move grabs.json into the output folder, then run the --apply command.');};
window.__grab={grabs:()=>grabs,pts:()=>pts,json:()=>JSON.stringify({recording:DATA.recording,session:DATA.session,video_size:DATA.video_size,grabs:grabs}),show:show,key:KEY};
renderList();show(0);
</script>"""


def grab_page(cfg: dict, recording: str, every: float = 2.0) -> Path | None:
    out = Path(cfg["output_dir"])
    recs = {r["name"]: r for r in cfg["recordings"]}
    if recording not in recs:
        raise ValueError(f"Unknown recording '{recording}'. Available: {', '.join(recs)}")
    if every <= 0:
        raise ValueError("--every must be greater than 0")
    try:
        src = FrameSource(recs[recording]["video"])
    except (IOError, OSError) as e:
        print(f"Cannot read the video of '{recording}': {e}")
        return None
    dur_ms = src.n_frames / src.fps * 1000.0
    times = [t for t in np.arange(0.0, dur_ms, every * 1000.0)]
    assets = out / "grab_assets" / safe_name(recording)
    if assets.exists():
        shutil.rmtree(assets)
    assets.mkdir(parents=True)
    frames, size = [], None
    for k, frame in src.frames_at(times):
        if frame is None:
            continue
        H, W = frame.shape[:2]
        size = [W, H]
        sc = min(1.0, 1280 / W)
        small = cv2.resize(frame, (int(W * sc), int(H * sc)), interpolation=cv2.INTER_AREA) if sc < 1 else frame
        name = f"{len(frames):04d}.jpg"
        imwrite(assets / name, small, 72)
        frames.append(dict(t_ms=float(times[k]), img=f"grab_assets/{safe_name(recording)}/{name}"))
    src.close()
    if not frames:
        print("No video frame could be read.")
        return None
    existing = sorted(p.stem for p in Path(cfg["references_dir"]).iterdir() if p.suffix.lower() in IMG_EXT)
    sid = _tag(f"{recording}|{size}|{len(frames)}|{every}")
    data = dict(recording=recording, session=sid, every=every, video_size=size, frames=frames, existing=existing)
    page = out / "grab.html"
    text = _PAGE.replace("@DATA@", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")).replace("@REC@", "".join(c for c in recording if c not in '<>&"\\'))
    page.write_text(text, encoding="utf-8")
    print(f"{len(frames)} frames (one every {every:g} s) written. Open: {page}")
    print("Click the 4 corners of the phone screen on a clear frame, name it, Save. Repeat for each screen you need,")
    print(f"then 'Download grabs.json', move it into {out}, and run:")
    print(f"  eyemap grab <config.yaml> --recording \"{recording}\" --apply")
    return page


class GrabError(ValueError):
    pass


def _validate(cfg: dict, recording: str, doc: dict, overwrite: bool) -> list[dict]:
    errs = []
    if not isinstance(doc, dict) or not isinstance(doc.get("grabs"), list):
        raise GrabError("not a grabs.json file made by the grab page (no 'grabs' list)")
    if doc.get("recording") != recording:
        raise GrabError(f"this file was made for recording '{doc.get('recording')}', not '{recording}'")
    refs = Path(cfg["references_dir"])
    taken = {p.stem.lower() for p in refs.iterdir() if p.suffix.lower() in IMG_EXT}
    seen, good = set(), []
    for i, g in enumerate(doc["grabs"], 1):
        where = f"screen #{i}"
        try:
            name, t, c = str(g["name"]).strip(), float(g["t_ms"]), g["corners"]
            pts = np.array(c, dtype=float).reshape(4, 2)
        except (KeyError, TypeError, ValueError):
            errs.append(f"{where}: malformed entry")
            continue
        where = f"screen '{name}'"
        if not name or any(ch in BAD_CHARS for ch in name) or name in (".", "..") or name != safe_trim(name):
            errs.append(f"{where}: the name is empty or has characters Windows file names cannot contain")
            continue
        if not np.all(np.isfinite(pts)) or pts.min() < 0 or pts.max() > 1:
            errs.append(f"{where}: corners must lie inside the frame")
            continue
        if not np.isfinite(t) or t < 0:
            errs.append(f"{where}: bad frame time")
            continue
        if name.lower() in seen:
            errs.append(f"{where}: the name appears twice in the file")
            continue
        if name.lower() in taken and not overwrite:
            errs.append(f"{where}: a screen with this name already exists (use --overwrite to replace it)")
            continue
        seen.add(name.lower())
        good.append(dict(name=name, t_ms=t, pts=pts))
    if errs:
        raise GrabError(f"{len(errs)} problem(s); nothing was written:\n  " + "\n  ".join(errs))
    if not good:
        raise GrabError("the file has no saved screens")
    return good


def safe_trim(name: str) -> str:
    return name.strip().rstrip(". ")


def _order_ok(p: np.ndarray) -> bool:
    def cross(a, b):
        return float(a[0] * b[1] - a[1] * b[0])

    z = [cross(p[(i + 1) % 4] - p[i], p[(i + 2) % 4] - p[(i + 1) % 4]) for i in range(4)]
    return all(v > 0 for v in z)           # clockwise on the picture; anticlockwise would give a mirror image


def grab_apply(cfg: dict, recording: str, path: Path | None = None, overwrite: bool = False) -> list[Path]:
    out = Path(cfg["output_dir"])
    path = Path(path) if path else out / "grabs.json"
    if not path.exists():
        raise GrabError(f"{path} not found. Download grabs.json from the grab page and move it there (or pass the path).")
    try:
        doc = json.loads(path.read_text(encoding="utf-8-sig"))
    except ValueError as e:
        raise GrabError(f"{path} is not valid JSON ({e})")
    todo = _validate(cfg, recording, doc, overwrite)
    rec = {r["name"]: r for r in cfg["recordings"]}[recording]
    src = FrameSource(rec["video"])
    dur_ms = src.n_frames / src.fps * 1000.0
    crops, problems = {}, []
    for k, frame in src.frames_at([g["t_ms"] for g in todo]):
        g = todo[k]
        if frame is None or g["t_ms"] > dur_ms + 2000.0 / src.fps:        # past the end the reader would silently return the last frame
            problems.append(f"screen '{g['name']}': no video frame at that time")
            continue
        H, W = frame.shape[:2]
        q = (g["pts"] * np.array([W, H])).astype(np.float32)
        if not _order_ok(q):
            problems.append(f"screen '{g['name']}': corners are not in order (top-left, top-right, bottom-right, bottom-left)")
            continue
        w = int(round(max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))))
        h = int(round(max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))))
        if min(w, h) < MIN_SIDE_PX:
            problems.append(f"screen '{g['name']}': only {w} x {h} px in the video - too small to match well; pick a frame where the phone is closer")
            continue
        M = cv2.getPerspectiveTransform(q, np.float32([[0, 0], [w, 0], [w, h], [0, h]]))
        crops[k] = cv2.warpPerspective(frame, M, (w, h), flags=cv2.INTER_CUBIC)
    src.close()
    if problems:
        raise GrabError(f"{len(problems)} problem(s); nothing was written:\n  " + "\n  ".join(problems))
    written = []
    for k, g in enumerate(todo):
        p = Path(cfg["references_dir"]) / f"{g['name']}.png"
        imwrite(p, crops[k])
        written.append(p)
        print(f"  saved {p}  ({crops[k].shape[1]} x {crops[k].shape[0]} px)")
    print(f"{len(written)} screen(s) added. Now map only this recording against them:")
    print(f"  eyemap run <config.yaml> --only \"{recording}\"")
    return written
