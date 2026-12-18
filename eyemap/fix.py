"""Click-to-correct review page: fix the screen AND the position of fixations by hand, fully offline.

`eyemap fix`       writes output/fix.html (+ output/fix_assets/): video frame on the left, the Figma screen with a
                   red dot on the right. You pick the right screen, click/drag the dot, Accept / None / Skip.
                   Everything is a static local file: no server, no network, nothing leaves the laptop.
`eyemap apply-fix` reads the corrections.csv you download from that page and writes it into mapped_fixations.csv
                   (backup first), then the normal visualisations are rebuilt.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .references import IMG_EXT, imread, imwrite
from .safeio import MANUAL, START_TOL_MS, atomic_csv, backup_file
from .video import FrameSource
from .viz import usable

KEYWORDS = ("flagged", "unmapped", "random")
KEY = ["recording", "fix_id"]


class CorrectionError(ValueError):
    """The corrections file has problems; nothing was applied."""


# ----------------------------------------------------------------------------- selection

def parse_which(which: str):
    """'flagged,unmapped' / 'screens=a,b' / 'random' -> (set of modes, list of screen names)."""
    modes, screens, last = set(), [], None
    for tok in (t.strip() for t in str(which).split(",")):
        if not tok:
            continue
        if tok.startswith("screens="):
            if tok[8:]:
                screens.append(tok[8:])
            last = "screens"
        elif tok in KEYWORDS:
            modes.add(tok)
            last = None
        elif last == "screens":          # 'screens=a,b' - the comma-separated continuation
            screens.append(tok)
        else:
            raise ValueError(f"Unknown selection '{tok}'. Use flagged, unmapped, random or screens=NAME,NAME")
    if screens:
        modes.add("screens")
    if not modes:
        raise ValueError("Nothing selected. Use --which flagged | unmapped | random | screens=NAME,NAME")
    return modes, screens


def read_mapped(path: Path) -> pd.DataFrame:
    m = pd.read_csv(path, keep_default_na=False, na_values=[""])
    for col in ("screen", "status", "method", "runner_up", "review_reason"):
        if col in m.columns:
            m[col] = m[col].astype(object).where(m[col].notna(), "").astype(str).astype(object)
    return m


def reference_images(cfg: dict) -> dict:
    from .equate import all_grabbed

    hidden = all_grabbed(cfg)          # stand-in screens made from a participant's video are never offered: always pick the Figma screen
    return {p.stem: p for p in sorted(Path(cfg["references_dir"]).iterdir()) if p.suffix.lower() in IMG_EXT and p.stem not in hidden}


def select(mapped: pd.DataFrame, which: str, screen_names, n: int = 60, seed: int = 0,
           limit: int = 0, include_fixed: bool = False, order=None, recording: str | None = None) -> pd.DataFrame:
    modes, screens = parse_which(which)
    unknown = [s for s in screens if s not in set(screen_names)]
    if unknown:
        raise ValueError(f"Unknown screen(s): {', '.join(unknown)}. Available: {', '.join(sorted(screen_names))}")
    m = mapped if recording is None else mapped[mapped["recording"].astype(str) == recording]
    fixed = m["review_reason"].str.startswith(MANUAL)
    ok = np.isfinite(m["gaze_x"].astype(float)) & np.isfinite(m["gaze_y"].astype(float))
    if not include_fixed:
        ok &= ~fixed
    mask = pd.Series(False, index=m.index)
    if "flagged" in modes:
        mask |= m["needs_review"].astype(str).str.lower().eq("true")
    if "unmapped" in modes:
        mask |= m["status"].isin(["no_screen", "no_geometry"])
    if "screens" in modes:
        mask |= m["screen"].isin(screens)
    sel = m[mask & ok]
    if limit and len(sel) > limit:
        sel = sel.sample(limit, random_state=seed)
    if "random" in modes:
        pool = usable(m)
        pool = pool[pool.index.isin(m.index[ok])]
        pool = pool.sample(min(n, len(pool)), random_state=seed) if len(pool) else pool
        sel = pd.concat([sel, pool.loc[~pool.index.isin(sel.index)]])
    sel = sel.drop_duplicates(KEY)
    rank = {n_: i for i, n_ in enumerate(order or [])}
    sel = sel.assign(_r=sel["recording"].map(lambda r: rank.get(r, 10**6))).sort_values(["_r", "start_ms"], kind="stable")
    return sel.drop(columns="_r")


def session_id(sel: pd.DataFrame, screen_names=()) -> str:
    """Deterministic id of a review session: the same fixations (recording, id, start time, gaze position) and the
    same set of reference screens always give the same id, wherever the folder lives; another study never collides."""
    keys = sorted(f"{r}|{int(f)}|{float(t):.0f}|{float(x):.0f}|{float(y):.0f}"
                  for r, f, t, x, y in zip(sel["recording"], sel["fix_id"], sel["start_ms"], sel["gaze_x"], sel["gaze_y"]))
    blob = "\n".join(keys) + "\n--\n" + "\n".join(sorted(screen_names))
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:12]


# ----------------------------------------------------------------------------- page

# Pure coordinate maths, shared by the page and by the node test.
JS_COORD = """
function clamp(v,a,b){return Math.min(b,Math.max(a,v));}
// browser pixel (client coords) on the displayed image -> pixel of the ORIGINAL screenshot (x right, y down, 0..w / 0..h)
function toOriginal(clientX,clientY,rect,w,h){
  return [clamp((clientX-rect.left)/rect.width*w,0,w), clamp((clientY-rect.top)/rect.height*h,0,h)];
}
// original pixel -> percent of the displayed image (for positioning the marker)
function toPercent(x,y,w,h){return [x/w*100, y/h*100];}
// is a client point on the displayed image?
function inside(x,y,rect){return x>=rect.left&&x<=rect.left+rect.width&&y>=rect.top&&y<=rect.top+rect.height;}
if(typeof module!=='undefined'){module.exports={clamp,toOriginal,toPercent,inside};}
"""

_PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>EyeMap - fix mapping</title>
<style>
*{box-sizing:border-box}body{font:14px system-ui,sans-serif;margin:0;color:#222;background:#f3f4f6}
#top{position:sticky;top:0;z-index:5;background:#fff;border-bottom:1px solid #ccc;padding:8px 14px;display:flex;flex-wrap:wrap;gap:10px 18px;align-items:center}
#prog{flex:1 1 260px;min-width:220px}#bar{height:8px;background:#ddd;border-radius:4px;overflow:hidden;margin-top:4px}#bar i{display:block;height:100%;background:#2a7;width:0}
.pill{display:inline-block;margin-right:12px}.pill b{margin-right:4px}
button{font:inherit;padding:6px 12px;border:1px solid #888;background:#fff;border-radius:5px;cursor:pointer}button:hover{background:#eee}
button.primary{background:#1a7f4b;color:#fff;border-color:#1a7f4b}button.warn{background:#a33;color:#fff;border-color:#a33}
#warn,#note{display:none;padding:8px 14px;font-weight:600}#warn{background:#fde8e8;color:#8a1c1c;border-bottom:1px solid #e0a0a0}#note{background:#fff4d6;color:#6b4e00;border-bottom:1px solid #e6c870}
main{display:grid;grid-template-columns:minmax(300px,1fr) minmax(360px,1.3fr);gap:12px;padding:12px 14px}
@media(max-width:900px){main{grid-template-columns:1fr}}
.panel{background:#fff;border:1px solid #ccc;border-radius:6px;padding:10px;min-width:0}
h3{margin:0 0 6px;font-size:14px}.meta{color:#555;margin:2px 0 8px;font-size:13px}
#vid{width:100%;height:auto;display:block;border:1px solid #bbb;background:#000}
#view{position:relative;max-height:68vh;overflow:auto;border:1px solid #bbb;background:#e8e8e8;cursor:crosshair}
#wrap{position:relative}#ref{display:block;width:100%;height:auto;user-select:none;-webkit-user-drag:none}
#dot{position:absolute;width:24px;height:24px;margin:-12px 0 0 -12px;border-radius:50%;border:3px solid #e11;background:rgba(255,0,0,.25);cursor:move;touch-action:none;display:none;box-shadow:0 0 0 2px #fff,0 0 0 3px #e11}
#dot:after{content:"";position:absolute;left:50%;top:50%;width:4px;height:4px;margin:-2px;background:#e11;border-radius:50%}
#search{width:100%;padding:6px;margin-bottom:6px}#chips{margin-bottom:6px}#chips button{margin-right:6px;padding:3px 9px;font-size:12px}
#thumbs{display:flex;gap:6px;overflow-x:auto;padding-bottom:4px}
.th{flex:0 0 auto;border:3px solid transparent;border-radius:4px;cursor:pointer;text-align:center;font-size:12px;width:96px;background:#fafafa;padding-bottom:2px}
.th img{display:block;height:140px;max-width:100%;object-fit:contain;margin:0 auto}.th span{display:block;line-height:1.15;word-break:break-word}
.th.pipe{border-color:#e90}.th.sel{border-color:#1a7f4b;background:#e6f5ec;font-weight:700}.th.hide{display:none}
#actions{position:sticky;bottom:0;background:#fff;border-top:1px solid #ccc;padding:8px 14px;display:flex;flex-wrap:wrap;gap:8px;align-items:center}
#msg{flex:1 1 100%;color:#a33;font-weight:600;min-height:1em}kbd{background:#eee;color:#222;border:1px solid #aaa;border-radius:3px;padding:0 4px;font-size:12px}
.badge{display:inline-block;padding:1px 9px;border-radius:10px;font-size:12px;color:#fff;background:#777;margin-left:6px}.badge.mapped{background:#1a7f4b}.badge.none{background:#555}.badge.skip{background:#c80}
</style></head><body>
<div id="warn"></div><div id="note"></div>
<div id="top">
 <div id="prog"><b id="pos"></b><span id="state" class="badge"></span><div id="bar"><i id="barfill"></i></div></div>
 <div id="counts"></div>
 <div><button id="exp">Export progress JSON</button> <label class="meta"><input type="checkbox" id="withundo" checked> with undo history</label> <button id="imp">Import progress JSON</button>
 <input type="file" id="impfile" accept=".json,application/json" style="display:none"> <button class="primary" id="csv">Download corrections.csv</button></div>
</div>
<main>
 <section class="panel"><h3>Participant video</h3><div class="meta" id="vmeta"></div>
  <img id="vid" alt="video frame"><div style="margin-top:6px"><button id="tgl">Show full frame</button> <span class="meta" id="gz"></span></div>
  <p class="meta" id="why"></p></section>
 <section class="panel"><h3>Reference screen <span class="meta" id="rmeta"></span></h3>
  <div id="picker"><input id="search" placeholder="Search screens (type a name)..." autocomplete="off"><div id="chips"></div><div id="thumbs"></div></div>
  <div style="margin-bottom:6px"><button id="zo" title="-">Zoom -</button> <button id="zi" title="+">Zoom +</button> <span class="meta" id="zl"></span>
   <span class="meta">Click the screen to place the dot, drag the dot to fine-tune.</span></div>
  <div id="view"><div id="wrap"><img id="ref" alt="reference"><div id="dot"></div></div></div></section>
</main>
<div id="actions">
 <button id="prev" title="Left arrow">&larr; Prev</button><button id="next" title="Right arrow">Next &rarr;</button>
 <button class="primary" id="acc"><kbd>A</kbd> Accept</button><button class="warn" id="non"><kbd>N</kbd> None</button>
 <button id="skp"><kbd>S</kbd> Skip</button><button id="und"><kbd>Z</kbd> Undo</button>
 <span class="meta">Accept = this screen + this dot position. None = no screen / off-screen. Skip = leave unchanged. <kbd>+</kbd>/<kbd>-</kbd> zoom, <kbd>[</kbd>/<kbd>]</kbd> previous/next screen.</span>
 <span id="msg"></span>
</div>
<script>
const DATA=@DATA@;
@COORD@
const ZOOMS=[0.5,0.75,1,1.5,2,3,4];
const S={};DATA.screens.forEach(s=>S[s.name]=s);
const N=DATA.items.length, KEY='eyemap-fix:'+DATA.sid;
const $=id=>document.getElementById(id);
const jk=it=>JSON.stringify([it.recording,it.fix_id]);
const ITEM={};DATA.items.forEach(it=>ITEM[jk(it)]=it);
let st={dec:{},idx:0}, draft={screen:null,x:null,y:null}, zi=2, full=false, undo=[], dirty=false, draftDirty=false, storageOK=true;

function say(t){$('msg').textContent=t||'';}
function showWarn(){const w=$('warn');if(storageOK){w.style.display='none';return;}
  w.style.display='block';w.textContent='This browser is not saving progress automatically (storage is blocked for local files). Use "Export progress JSON" regularly - closing or reloading this page loses unsaved work.';}
function save(){if(!storageOK)return;try{localStorage.setItem(KEY,JSON.stringify(st));}catch(e){storageOK=false;showWarn();}}
function validState(o){if(!o||typeof o!=='object'||typeof o.dec!=='object'||o.dec===null)return null;
  const dec={};for(const k in o.dec){const it=ITEM[k],d=o.dec[k];if(!it||!d)continue;
    if(d.d==='accept'){const sc=S[d.screen];if(sc&&typeof d.x==='number'&&typeof d.y==='number'&&d.x>=0&&d.x<=sc.w&&d.y>=0&&d.y<=sc.h)dec[k]=d;}
    else if(d.d==='none'||d.d==='skip')dec[k]={d:d.d};}
  return {dec:dec,idx:(o.idx>=0&&o.idx<N)?o.idx:0};}
try{localStorage.setItem(KEY+':t','1');localStorage.removeItem(KEY+':t');}catch(e){storageOK=false;}
if(storageOK){try{const j=localStorage.getItem(KEY);if(j){const v=validState(JSON.parse(j));
  if(v)st=v;else{localStorage.setItem(KEY+':unreadable',j);say('Saved progress was unreadable and was ignored (kept under another name).');}}}catch(e){say('Saved progress could not be read.');}}
showWarn();
if(DATA.not_shown){$('note').style.display='block';$('note').textContent=DATA.not_shown+' selected fixation(s) are not shown: '+(DATA.not_shown_detail||[]).join('; ')+'.';}
function mmss(ms){const s=Math.floor(ms/1000);return Math.floor(s/60)+':'+String(s%60).padStart(2,'0');}
function stateOf(it){const d=st.dec[jk(it)];return !d?['Not reviewed','']:d.d==='accept'?['Manually mapped','mapped']:d.d==='none'?['Marked none','none']:['Skipped','skip'];}

function load(i){
  st.idx=clamp(i,0,N-1);const it=DATA.items[st.idx],d=st.dec[jk(it)];say('');
  if(d&&d.d==='accept')draft={screen:d.screen,x:d.x,y:d.y};
  else{const sc=S[it.screen];draft={screen:sc?it.screen:null,x:it.ref_x,y:it.ref_y};
    if(!sc||!(draft.x>=0&&draft.x<=sc.w&&draft.y>=0&&draft.y<=sc.h)){draft.x=null;draft.y=null;}}
  full=false;draftDirty=false;render(true);save();
}
function nav(i){i=clamp(i,0,N-1);if(i===st.idx)return;
  if(draftDirty&&!confirm('You changed the screen or moved the dot but did not press Accept. Discard that change?'))return;load(i);}
function render(scroll){
  const it=DATA.items[st.idx];
  $('pos').textContent='Fixation '+(st.idx+1)+' of '+N+'  -  '+it.recording+', #'+it.fix_id+', at '+mmss(it.start_ms);
  const sv=stateOf(it);$('state').textContent=sv[0];$('state').className='badge '+sv[1];
  let a=0,n=0,s=0;for(const k in st.dec){const v=st.dec[k].d;if(v==='accept')a++;else if(v==='none')n++;else if(v==='skip')s++;}
  const rem=N-a-n-s;
  $('counts').innerHTML='<span class="pill"><b>'+a+'</b>corrected</span><span class="pill"><b>'+n+'</b>none</span><span class="pill"><b>'+s+'</b>skipped</span><span class="pill"><b>'+rem+'</b>remaining</span>';
  $('barfill').style.width=(100*(N-rem)/N)+'%';
  const want=full?it.frame:it.close;if($('vid').getAttribute('src')!==want)$('vid').src=want;$('tgl').textContent=full?'Show close-up':'Show full frame';
  $('vmeta').textContent=it.recording+'  |  fixation '+it.fix_id+'  |  '+mmss(it.start_ms)+'  |  '+Math.round(it.duration_ms)+' ms';
  $('gz').textContent='Gaze (green) at video pixel '+Math.round(it.gaze_x)+', '+Math.round(it.gaze_y);
  let w='Pipeline: '+(it.screen||'no screen')+' ['+it.status+(it.confidence!=null?', confidence '+it.confidence:'')+']'+(it.reason?' - '+it.reason:'');
  if(it.runner_up)w+='  |  runner-up: '+it.runner_up;
  $('why').textContent=w;
  const ch=$('chips');ch.textContent='';
  [['Pipeline choice',it.screen],['Runner-up',it.runner_up]].forEach(c=>{if(c[1]&&S[c[1]]){const b=document.createElement('button');b.textContent=c[0]+': '+c[1];b.onclick=()=>pick(c[1]);ch.appendChild(b);}});
  document.querySelectorAll('.th').forEach(e=>{e.classList.toggle('sel',e.dataset.name===draft.screen);e.classList.toggle('pipe',e.dataset.name===it.screen||e.dataset.name===it.runner_up);});
  const sc=S[draft.screen];
  if(sc){if($('ref').getAttribute('src')!==sc.file)$('ref').src=sc.file;$('rmeta').textContent=sc.name+'  ('+sc.w+' x '+sc.h+' px)';}
  else{$('ref').removeAttribute('src');$('rmeta').textContent='(pick a screen below)';}
  $('wrap').style.width=(ZOOMS[zi]*100)+'%';$('zl').textContent=Math.round(ZOOMS[zi]*100)+'%';
  placeDot(scroll);
}
function placeDot(scroll){
  const sc=S[draft.screen],dot=$('dot');
  if(!sc||draft.x==null||draft.y==null||isNaN(draft.x)){dot.style.display='none';return;}
  const p=toPercent(draft.x,draft.y,sc.w,sc.h);dot.style.display='block';dot.style.left=p[0]+'%';dot.style.top=p[1]+'%';
  if(scroll){const v=$('view'),im=$('ref');
    const go=()=>{v.scrollTop=Math.max(0,im.clientHeight*p[1]/100-v.clientHeight/2);v.scrollLeft=Math.max(0,im.clientWidth*p[0]/100-v.clientWidth/2);};
    if(im.complete&&im.naturalWidth)go();else im.addEventListener('load',go,{once:true});}
}
function setFromEvent(e){
  const sc=S[draft.screen];if(!sc)return;
  const o=toOriginal(e.clientX,e.clientY,$('ref').getBoundingClientRect(),sc.w,sc.h);
  draft.x=Math.round(o[0]*10)/10;draft.y=Math.round(o[1]*10)/10;draftDirty=true;placeDot(false);
}
let dragging=false;
$('dot').addEventListener('pointerdown',e=>{dragging=true;try{$('dot').setPointerCapture(e.pointerId);}catch(x){}e.preventDefault();e.stopPropagation();});
$('dot').addEventListener('pointermove',e=>{if(dragging)setFromEvent(e);});      // dragging past the edge clamps to the edge
$('dot').addEventListener('pointerup',e=>{dragging=false;try{$('dot').releasePointerCapture(e.pointerId);}catch(x){}});
$('dot').addEventListener('pointercancel',()=>{dragging=false;});
$('ref').addEventListener('click',e=>{
  if(!S[draft.screen]){say('Pick a screen first.');return;}
  if(!inside(e.clientX,e.clientY,$('ref').getBoundingClientRect()))return;        // outside the image: ignored
  setFromEvent(e);say('');});
$('ref').addEventListener('dragstart',e=>e.preventDefault());

function pick(name){
  const old=S[draft.screen],nw=S[name];if(!nw)return;
  if(old&&old.name===nw.name)return;
  if(old&&draft.x!=null){draft.x=Math.round(draft.x/old.w*nw.w*10)/10;draft.y=Math.round(draft.y/old.h*nw.h*10)/10;} // keeps the dot at the same relative spot
  draft.screen=name;draftDirty=true;render(true);
}
function cycleScreen(d){const names=DATA.screens.map(s=>s.name);let i=names.indexOf(draft.screen);i=i<0?(d>0?0:names.length-1):(i+d+names.length)%names.length;pick(names[i]);}
const strip=$('thumbs');
DATA.screens.forEach(s=>{const d=document.createElement('div');d.className='th';d.dataset.name=s.name;d.title=s.name;
  const im=document.createElement('img');im.src=s.thumb;im.alt=s.name;const sp=document.createElement('span');sp.textContent=s.name;
  d.appendChild(im);d.appendChild(sp);d.onclick=()=>pick(s.name);strip.appendChild(d);});
$('search').addEventListener('input',e=>{const q=e.target.value.toLowerCase();document.querySelectorAll('.th').forEach(t=>t.classList.toggle('hide',!!q&&!t.dataset.name.toLowerCase().includes(q)));});

function same(a,b){return a&&b&&a.d===b.d&&a.screen===b.screen&&a.x===b.x&&a.y===b.y;}
function decide(kind){
  const it=DATA.items[st.idx],k=jk(it);let rec;
  if(kind==='accept'){
    if(!S[draft.screen]){say('Pick a screen first.');return;}
    if(draft.x==null||draft.y==null||isNaN(draft.x)){say('Click the screen to place the dot first.');return;}
    rec={d:'accept',screen:draft.screen,x:draft.x,y:draft.y};
  }else if(kind==='none')rec={d:'none'};else rec={d:'skip'};
  const prev=st.dec[k];
  if(prev&&prev.d!=='skip'&&!same(prev,rec)&&!confirm('This fixation already has a saved decision ('+stateOf(it)[0]+'). Replace it?'))return;
  undo.push({k:k,prev:prev,idx:st.idx});st.dec[k]=rec;dirty=true;draftDirty=false;save();
  if(st.idx<N-1)load(st.idx+1);else{render(false);say('Last fixation done. Download corrections.csv.');}
}
function doUndo(){const u=undo.pop();if(!u){say('Nothing to undo.');return;}
  if(u.prev)st.dec[u.k]=u.prev;else delete st.dec[u.k];save();draftDirty=false;load(u.idx);say('Undone.');}
function zoomStep(d){const v=$('view'),im=$('ref'),w0=Math.max(1,im.clientWidth),h0=Math.max(1,im.clientHeight);
  const cx=(v.scrollLeft+v.clientWidth/2)/w0,cy=(v.scrollTop+v.clientHeight/2)/h0;
  zi=clamp(zi+d,0,ZOOMS.length-1);render(false);
  v.scrollLeft=cx*im.clientWidth-v.clientWidth/2;v.scrollTop=cy*im.clientHeight-v.clientHeight/2;}
$('acc').onclick=()=>decide('accept');$('non').onclick=()=>decide('none');$('skp').onclick=()=>decide('skip');$('und').onclick=doUndo;
$('prev').onclick=()=>nav(st.idx-1);$('next').onclick=()=>nav(st.idx+1);$('zi').onclick=()=>zoomStep(1);$('zo').onclick=()=>zoomStep(-1);
$('tgl').onclick=()=>{full=!full;render(false);};
document.addEventListener('keydown',e=>{
  const t=e.target&&e.target.tagName;if(t==='INPUT'||t==='TEXTAREA'||t==='SELECT'||e.ctrlKey||e.metaKey||e.altKey||e.repeat)return;
  const k=e.key;
  if(k==='a'||k==='A')decide('accept');else if(k==='n'||k==='N')decide('none');else if(k==='s'||k==='S')decide('skip');
  else if(k==='z'||k==='Z')doUndo();else if(k==='ArrowLeft')nav(st.idx-1);else if(k==='ArrowRight')nav(st.idx+1);
  else if(k==='+'||k==='=')zoomStep(1);else if(k==='-'||k==='_')zoomStep(-1);else if(k==='['||k===']')cycleScreen(k===']'?1:-1);else return;e.preventDefault();});
window.addEventListener('beforeunload',e=>{if(dirty&&!storageOK){e.preventDefault();e.returnValue='';}});

// ---- export / import
function esc(v){v=String(v);return /[",\r\n]/.test(v)?'"'+v.replace(/"/g,'""')+'"':v;}
function download(name,text,type){const a=document.createElement('a');a.href=URL.createObjectURL(new Blob([text],{type:type}));a.download=name;document.body.appendChild(a);a.click();setTimeout(()=>{URL.revokeObjectURL(a.href);a.remove();},1000);}
function decisions(){const out=[];DATA.items.forEach(it=>{const d=st.dec[jk(it)];if(d)out.push({recording:it.recording,fix_id:it.fix_id,start_ms:it.start_ms,decision:d.d,
  state:d.d==='accept'?'manually_mapped':d.d==='none'?'marked_none':'skipped',screen:d.screen==null?null:d.screen,x:d.x==null?null:d.x,y:d.y==null?null:d.y});});return out;}
function csvText(){const rows=['recording,fix_id,screen,ref_x,ref_y,start_ms'];let n=0;
  decisions().forEach(d=>{if(d.decision==='accept'){rows.push([esc(d.recording),d.fix_id,esc(d.screen),d.x,d.y,d.start_ms].join(','));n++;}
    else if(d.decision==='none'){rows.push([esc(d.recording),d.fix_id,'none','','',d.start_ms].join(','));n++;}});
  return {text:rows.join('\n')+'\n',n:n};}
function undoList(){return undo.slice(-200).map(u=>{const it=ITEM[u.k],p=u.prev;return {recording:it.recording,fix_id:it.fix_id,index:u.idx,
  prev:p?{decision:p.d,screen:p.screen==null?null:p.screen,x:p.x==null?null:p.x,y:p.y==null?null:p.y}:null};});}
function jsonText(){const o={tool:'eyemap-fix',version:1,session:DATA.sid,created:new Date().toISOString(),index:st.idx,total:N,decisions:decisions()};
  if($('withundo').checked)o.undo=undoList();return JSON.stringify(o,null,1);}
$('csv').onclick=()=>{const c=csvText();
  if(!c.n){say('Nothing to export yet - Accept or None at least one fixation.');return;}
  download('corrections.csv',c.text,'text/csv');dirty=false;say(c.n+' corrections downloaded. Move the file into the output folder.');};
$('exp').onclick=()=>{download('fix_progress_'+DATA.sid+'.json',jsonText(),'application/json');dirty=false;say('Progress exported.');};
// Validate the WHOLE file first (decisions AND undo history); only if everything is fine, merge it. A bad file changes nothing.
function parseDec(d,r,lab,errs){
  if(d.decision!=='accept'&&d.decision!=='none'&&d.decision!=='skip'){errs.push(r+lab+': unknown decision "'+d.decision+'"');return;}
  if(d.decision==='accept'){const sc=S[d.screen];
    if(!sc){errs.push(r+lab+': reference screen "'+d.screen+'" does not exist');return;}
    if(typeof d.x!=='number'||typeof d.y!=='number'||!isFinite(d.x)||!isFinite(d.y)||d.x<0||d.x>sc.w||d.y<0||d.y>sc.h){errs.push(r+lab+': coordinates ('+d.x+', '+d.y+') are outside screen "'+d.screen+'" ('+sc.w+' x '+sc.h+')');return;}
    return {d:'accept',screen:d.screen,x:d.x,y:d.y};}
  return {d:d.decision};
}
function checkImport(text){
  const errs=[];let o;
  try{o=JSON.parse(text);}catch(x){return {errs:['malformed file: not valid JSON ('+x.message+')']};}
  if(!o||typeof o!=='object'||Array.isArray(o)||o.tool!=='eyemap-fix')return {errs:['malformed file: this is not an EyeMap progress file']};
  if(o.version!==1)return {errs:['malformed file: unsupported version '+o.version]};
  if(o.session!==DATA.sid)return {errs:['incompatible session: the file belongs to review session '+o.session+', this page is '+DATA.sid+' (a different selection of fixations)']};
  if(!Array.isArray(o.decisions))return {errs:['malformed file: no "decisions" list']};
  const dec={},seen={};
  o.decisions.forEach((d,i)=>{const r='row '+(i+1)+': ';
    if(!d||typeof d!=='object'){errs.push(r+'malformed row');return;}
    if(typeof d.recording!=='string'||!Number.isInteger(d.fix_id)){errs.push(r+'malformed row (recording / fix_id missing or wrong type)');return;}
    const it=ITEM[JSON.stringify([d.recording,d.fix_id])],lab=d.recording+' #'+d.fix_id;
    if(!it){errs.push(r+'fixation '+lab+' is not part of this review session');return;}
    const k=jk(it);if(seen[k]){errs.push(r+'duplicate of row '+seen[k]+' ('+lab+')');return;}seen[k]=i+1;
    if(typeof d.start_ms==='number'&&Math.abs(d.start_ms-it.start_ms)>1){errs.push(r+lab+': start time differs from this page ('+d.start_ms+' vs '+it.start_ms+' ms) - not the same fixation');return;}
    const v=parseDec(d,r,lab,errs);if(v)dec[k]=v;});
  let hist=null;
  if(o.undo!==undefined&&o.undo!==null){
    if(!Array.isArray(o.undo)||o.undo.length>1000)errs.push('malformed file: "undo" must be a list of at most 1000 entries');
    else{hist=[];o.undo.forEach((u,i)=>{const r='undo entry '+(i+1)+': ';
      if(!u||typeof u!=='object'||typeof u.recording!=='string'||!Number.isInteger(u.fix_id)){errs.push(r+'malformed entry');return;}
      const it=ITEM[JSON.stringify([u.recording,u.fix_id])],lab=u.recording+' #'+u.fix_id;
      if(!it){errs.push(r+'fixation '+lab+' is not part of this review session');return;}
      if(!Number.isInteger(u.index)||u.index<0||u.index>=N){errs.push(r+lab+': bad position');return;}
      let prev;
      if(u.prev===null)prev=undefined;
      else if(u.prev&&typeof u.prev==='object'){prev=parseDec(u.prev,r,lab,errs);if(!prev)return;}
      else{errs.push(r+lab+': bad previous decision');return;}
      hist.push({k:jk(it),prev:prev,idx:u.index});});}
  }
  return errs.length?{errs:errs}:{dec:dec,hist:hist,index:(o.index>=0&&o.index<N)?o.index:null};
}
function doImport(text){
  const r=checkImport(text);
  if(r.errs){say('Import rejected - nothing was changed. '+r.errs.length+' problem(s): '+r.errs.slice(0,4).join(' | ')+(r.errs.length>4?' | ...':''));return false;}
  Object.assign(st.dec,r.dec);undo=r.hist||[];dirty=true;save();load(r.index==null?st.idx:r.index);   // decisions are kept in st.dec, independent of the undo list
  say('Imported '+Object.keys(r.dec).length+' decisions'+(r.hist?' and '+r.hist.length+' undo steps':'')+' (existing decisions not in the file were kept).');return true;}
$('imp').onclick=()=>$('impfile').click();
$('impfile').addEventListener('change',e=>{const f=e.target.files[0];e.target.value='';if(!f)return;
  const rd=new FileReader();rd.onload=()=>doImport(String(rd.result));rd.onerror=()=>say('Import failed: the file could not be read.');rd.readAsText(f);});
load(st.idx);
</script></body></html>
"""


def _item_json(r, frame_rel, close_rel) -> dict:
    def num(v):
        v = float(v) if v is not None else float("nan")
        return None if not np.isfinite(v) else round(v, 2)

    conf = r.get("confidence")
    return dict(
        recording=str(r["recording"]), fix_id=int(r["fix_id"]),
        start_ms=float(r["start_ms"]), duration_ms=float(r["duration_ms"]),
        gaze_x=float(r["gaze_x"]), gaze_y=float(r["gaze_y"]),
        screen=str(r["screen"]), status=str(r["status"]), confidence=num(conf) if conf is not None else None,
        ref_x=num(r["ref_x"]) if str(r["status"]) in ("mapped", "offscreen") else None,
        ref_y=num(r["ref_y"]) if str(r["status"]) in ("mapped", "offscreen") else None,
        runner_up=str(r.get("runner_up", "")), reason=str(r.get("review_reason", "")),
        frame=frame_rel, close=close_rel,
    )


def _circle(img, p, r=22):
    cv2.circle(img, p, r, (0, 255, 0), 3, cv2.LINE_AA)
    cv2.circle(img, p, 3, (0, 255, 0), -1, cv2.LINE_AA)


def fix(cfg: dict, which: str = "flagged", n: int = 60, seed: int = 0, limit: int = 0, include_fixed: bool = False,
        recording: str | None = None):
    """Write output/fix.html for the chosen fixations. Returns the page path (or None)."""
    out = Path(cfg["output_dir"])
    mf = out / "mapped_fixations.csv"
    if not mf.exists():
        print(f"No {mf} yet - run 'eyemap run' first.")
        return None
    mapped = read_mapped(mf)
    try:
        shots = reference_images(cfg)
    except OSError as e:
        print(f"Cannot read the screenshots folder {cfg['references_dir']}: {e}")
        return None
    if not shots:
        print(f"No screenshots found in {cfg['references_dir']} - the page needs the reference screens.")
        return None
    order = [r["name"] for r in cfg["recordings"]]
    if recording is not None and recording not in order:
        raise ValueError(f"Unknown recording '{recording}'. Available: {', '.join(order)}")
    sel = select(mapped, which, shots.keys(), n, seed, limit, include_fixed, order, recording)
    if not len(sel):
        print("Nothing to review for that selection (manually fixed fixations are skipped unless --include-fixed).")
        return None
    if len(sel) > 400:
        print(f"{len(sel)} fixations selected - this can take a while. Use --limit N for a smaller batch.")

    assets = out / "fix_assets"
    if assets.exists():
        shutil.rmtree(assets)
    screens = []
    for i, (name, path) in enumerate(shots.items()):
        img = imread(path)
        h, w = img.shape[:2]
        disp = img if w <= 1440 else cv2.resize(img, (1440, int(round(h * 1440 / w))), interpolation=cv2.INTER_AREA)
        th = cv2.resize(img, (max(1, int(w * 140 / h)), 140), interpolation=cv2.INTER_AREA) if h > 140 else img
        imwrite(assets / "screens" / f"s{i:03d}.jpg", disp, 90)
        imwrite(assets / "thumbnails" / f"s{i:03d}.jpg", th, 80)
        screens.append(dict(name=name, w=int(w), h=int(h), file=f"fix_assets/screens/s{i:03d}.jpg", thumb=f"fix_assets/thumbnails/s{i:03d}.jpg"))

    recs = {r["name"]: r for r in cfg["recordings"]}
    items, skipped, problems = [], 0, []
    for ri, (rec_name, g) in enumerate(sel.groupby("recording", sort=False)):
        try:
            src = FrameSource(recs[rec_name]["video"])
        except (IOError, KeyError) as e:
            print(f"  Recording '{rec_name}': cannot read its video ({e}); its {len(g)} fixation(s) are not shown.")
            problems.append(f"'{rec_name}': video cannot be read ({len(g)})")
            skipped += len(g)
            continue
        times = (g["start_ms"] + 0.5 * g["duration_ms"]).tolist()
        got = {}
        slack = 2000.0 / src.fps                                  # the reader clamps to the last frame: never show that as if it were the moment
        dur = src.n_frames / src.fps * 1000.0
        for k, frame in src.frames_at(times):
            if frame is None or not (-slack <= times[k] <= dur + slack):
                continue
            row = g.iloc[k]
            gx, gy = float(row["gaze_x"]), float(row["gaze_y"])
            H, W = frame.shape[:2]
            fid = int(row["fix_id"])
            half = 300
            x0 = int(np.clip(gx - half, 0, max(0, W - 2 * half)))
            y0 = int(np.clip(gy - half, 0, max(0, H - 2 * half)))
            close = frame[y0:y0 + 2 * half, x0:x0 + 2 * half].copy()
            _circle(close, (int(gx - x0), int(gy - y0)))
            s = 1.0 if W <= 1280 else 1280.0 / W
            fr = cv2.resize(frame, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA) if s != 1.0 else frame.copy()
            _circle(fr, (int(gx * s), int(gy * s)))
            base = f"r{ri:02d}_{fid:06d}"
            imwrite(assets / "frames" / f"{base}.jpg", fr, 85)
            imwrite(assets / "frames" / f"{base}_close.jpg", close, 88)
            got[k] = _item_json(row, f"fix_assets/frames/{base}.jpg", f"fix_assets/frames/{base}_close.jpg")
        src.close()
        if len(g) - len(got):
            problems.append(f"'{rec_name}': {len(g) - len(got)} without a video frame at that time (past the end of the video, or unreadable)")
        skipped += len(g) - len(got)
        items.extend(got[k] for k in sorted(got))
    if not items:
        print("Could not read any video frame for the selected fixations: " + ("; ".join(problems) or "no video frames") + ".")
        return None

    sid = session_id(sel, shots.keys())
    data = json.dumps(dict(sid=sid, items=items, screens=screens, not_shown=int(skipped), not_shown_detail=problems), separators=(",", ":")).replace("<", "\\u003c")
    page = out / "fix.html"
    page.write_text(_PAGE.replace("@COORD@", JS_COORD).replace("@DATA@", data), encoding="utf-8")
    note = f" ({skipped} of the {len(sel)} selected could not be shown: no video frame)" if skipped else ""
    print(f"{len(items)} fixations to review{note}. Open: {page}\n"
          f"When done press 'Download corrections.csv', move it into {out}, then run:\n"
          f"  eyemap apply-fix <config.yaml> --corrections {out / 'corrections.csv'}")
    return page


# ----------------------------------------------------------------------------- applying

def _fix_id(v) -> int:
    s = str(v).strip()
    s = re.sub(r"^fix[_-]?", "", s, flags=re.I)
    s = re.sub(r"\.0+$", "", s)                       # Excel turns 12 into 12.0
    if not re.fullmatch(r"\d+", s):
        raise ValueError(f"bad fixation id '{v}'")
    return int(s)


def _read_corrections(path: Path) -> pd.DataFrame:
    if not Path(path).is_file():
        raise CorrectionError(f"Corrections file not found: {path}")
    try:
        c = pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")   # Excel adds a BOM
    except Exception as e:  # unreadable / malformed
        raise CorrectionError(f"Cannot read {path}: {e}")
    c.columns = [str(x).strip().lower() for x in c.columns]
    missing = [col for col in ("recording", "fix_id", "screen", "ref_x", "ref_y") if col not in c.columns]
    if missing:
        raise CorrectionError(f"{path} lacks required column(s): {', '.join(missing)}")
    return c


def apply_corrections(cfg: dict, path, allow_legacy: bool = False) -> dict:
    """Write corrections.csv into mapped_fixations.csv. All-or-nothing: any invalid row aborts with the full list.

    Every row must carry the start_ms of its fixation (the fix page and `eyemap recover` always write it): recording, fix_id
    AND start_ms must all agree with the current mapping, otherwise the row is stale and rejected. A file without start_ms is
    only accepted with allow_legacy=True (CLI: --allow-legacy), with a warning: then nothing proves the ids still mean the same
    fixations.
    """
    out = Path(cfg["output_dir"])
    mf = out / "mapped_fixations.csv"
    if not mf.exists():
        raise CorrectionError(f"No {mf} yet - run 'eyemap run' first.")
    corr = _read_corrections(Path(path))
    mapped = read_mapped(mf)
    shots = reference_images(cfg)
    dims: dict = {}

    def size(screen):
        if screen not in dims:
            h, w = imread(shots[screen]).shape[:2]
            dims[screen] = (w, h)
        return dims[screen]

    index: dict = {}
    for i, (rec, fid) in enumerate(zip(mapped["recording"].astype(str), mapped["fix_id"])):
        index.setdefault((rec, int(fid)), []).append(i)

    errors, todo, seen, legacy = [], [], {}, 0
    for line, r in enumerate(corr.itertuples(index=False), start=2):
        rec, screen = str(r.recording).strip(), str(r.screen).strip()
        try:
            fid = _fix_id(r.fix_id)
        except ValueError as e:
            errors.append(f"line {line}: {e}")
            continue
        where = f"line {line} ({rec} #{fid})"
        rows = index.get((rec, fid), [])
        if len(rows) != 1:
            errors.append(f"{where}: {'unknown fixation' if not rows else 'matches more than one fixation'}")
            continue
        if (rec, fid) in seen:
            errors.append(f"{where}: duplicate of line {seen[(rec, fid)]}")
            continue
        seen[(rec, fid)] = line
        st_raw = str(getattr(r, "start_ms", "") or "").strip()
        if not st_raw:
            if not allow_legacy:
                errors.append(f"{where}: no start_ms, so nothing proves fix_id {fid} is still the same fixation (files from the fix page "
                              f"and `eyemap recover` always have it; for an old hand-made file use --allow-legacy)")
                continue
            legacy += 1
        else:                                        # guards against ids that shifted after a re-run
            try:
                st_file = float(st_raw)
            except ValueError:
                errors.append(f"{where}: start_ms '{st_raw}' is not a number")
                continue
            st_map = float(mapped.at[rows[0], "start_ms"])
            if not np.isfinite(st_file) or abs(st_file - st_map) > START_TOL_MS:
                errors.append(f"{where}: stale - the file says this fixation starts at {st_file:.0f} ms but it now starts at {st_map:.0f} ms; "
                              f"the mapping was rebuilt after this file was made (regenerate the fix page, or use `eyemap recover`)")
                continue
        x_raw, y_raw = str(r.ref_x).strip(), str(r.ref_y).strip()
        if screen.lower() == "none":
            if x_raw or y_raw:
                errors.append(f"{where}: 'none' must not have coordinates")
                continue
            todo.append((rows[0], None, None, None))
            continue
        if not screen:
            errors.append(f"{where}: empty screen (use 'none' for no screen)")
            continue
        if screen not in shots:
            errors.append(f"{where}: unknown screen '{screen}'")
            continue
        try:
            x, y = float(x_raw), float(y_raw)
        except ValueError:
            errors.append(f"{where}: coordinates must be numbers (got '{x_raw}', '{y_raw}')")
            continue
        w, h = size(screen)
        if not (np.isfinite(x) and np.isfinite(y) and 0 <= x <= w and 0 <= y <= h):
            errors.append(f"{where}: ({x_raw}, {y_raw}) is outside screen '{screen}' ({w} x {h})")
            continue
        todo.append((rows[0], screen, x, y))
    if errors:
        shown = "\n  ".join(errors[:25]) + (f"\n  ... and {len(errors) - 25} more" if len(errors) > 25 else "")
        raise CorrectionError(f"{len(errors)} invalid correction(s); nothing was applied:\n  {shown}")

    if legacy:
        print(f"WARNING (--allow-legacy): {legacy} correction(s) have no start_ms. They are applied by fix_id alone; if the mapping was "
              f"rebuilt after the file was made they may land on the wrong fixation.")
    if "mapping_source" not in mapped.columns:
        mapped["mapping_source"] = "auto"
    mapped["mapping_source"] = mapped["mapping_source"].fillna("auto").astype(object)
    mapped["needs_review"] = mapped["needs_review"].astype(str).str.lower().eq("true")
    applied = unchanged = 0
    for i, screen, x, y in todo:
        if screen is None:
            new = dict(screen="", ref_x=np.nan, ref_y=np.nan, status="no_screen", review_reason=f"{MANUAL} marked none")
        else:
            new = dict(screen=screen, ref_x=x, ref_y=y, status="mapped", review_reason=f"{MANUAL} mapped")
        new.update(needs_review=False, mapping_source="manual")
        same = all((pd.isna(mapped.at[i, k]) and pd.isna(v)) or (not pd.isna(v) and mapped.at[i, k] == v) for k, v in new.items())
        if same:
            unchanged += 1
            continue
        for k, v in new.items():
            mapped.at[i, k] = v
        applied += 1

    backup = None
    if applied:
        backup = backup_file(mf, "before_fix")
        atomic_csv(mapped, mf)
    res = dict(applied=applied, unchanged=unchanged, rejected=0, backup=backup, legacy=legacy)
    print(f"Corrections: {applied} applied, {unchanged} already in place, 0 rejected."
          + (f" Backup: {backup.name}" if backup else " Nothing changed."))
    return res
