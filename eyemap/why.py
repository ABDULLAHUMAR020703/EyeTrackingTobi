"""`eyemap why`: a tap-to-answer page that shows frames the pipeline could NOT map, so you can say what is going on in each
(no phone in view / phone tiny or blurry / phone clear but not one of your screens / phone clear and it IS one of your screens).
The answers turn "13,000 unmapped" into counts per participant that tell us what to change. Offline, nothing leaves the laptop."""
from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .references import imwrite
from .review import _thumb
from .safeio import safe_name
from .video import FrameSource

ANSWERS = [("nophone", "No phone in view"),
           ("blurry", "Phone there, but tiny / blurry / covered"),
           ("missing", "Phone clear, but this screen is NOT in my screens folder"),
           ("fail", "Phone clear and it IS one of my screens (should have been mapped)"),
           ("unsure", "Can't tell")]

_PAGE = """<!doctype html><meta charset="utf-8"><title>Why unmapped?</title>
<style>body{font:15px system-ui,sans-serif;margin:0 20px 60px;color:#111}
#bar{position:sticky;top:0;background:#fff;padding:10px 0;border-bottom:1px solid #ccc;z-index:5}
#bar .row{margin-top:6px}#warn{background:#fde8e8;border:1px solid #c33;padding:6px 10px;margin:6px 0;display:none}
.item{margin:20px 0;padding:8px;border:2px solid transparent}.item.cur{border-color:#2a6fdb;background:#f4f8ff}
img{max-width:100%;display:block}button{font-size:15px;padding:6px 12px;margin:6px 8px 0 0;cursor:pointer}
button.on{background:#222;color:#fff}.k{opacity:.6;font-size:12px}table{border-collapse:collapse;margin:10px 0}
td,th{border:1px solid #bbb;padding:4px 10px;text-align:right}th:first-child,td:first-child{text-align:left}</style>
<div id="bar"><div id="prog"></div><div class="row"><button id="copy">Copy summary (counts only)</button>
<button id="dl">Download answers (CSV)</button> <span id="msg"></span></div><div id="warn"></div></div>
<p>Each picture: left = the whole video frame, right = close-up around the gaze (green circle). Tap what is going on.
Keys <b>1-5</b> answer the highlighted picture and move to the next.</p>
<div id="items"></div><h3>Summary (counts only, safe to paste)</h3><div id="sum"></div>
<script>
const DATA=@DATA@;
const ANS=@ANS@;
const KEY='eyemap_why_'+DATA.session, $=id=>document.getElementById(id);
let a={}, stored=true;
try{a=JSON.parse(localStorage.getItem(KEY)||'{}')||{};}catch(e){stored=false;a={};}
if(!stored){const w=$('warn');w.style.display='block';w.textContent='This browser blocks saving here: your answers are kept only while this tab stays open. Use "Copy summary" before closing.';}
const idOf=it=>it.recording+'|'+it.fix_id;
function save(){try{localStorage.setItem(KEY,JSON.stringify(a));}catch(e){const w=$('warn');w.style.display='block';w.textContent='Could not save in this browser: copy the summary before closing.';}}
function counts(){const c={};DATA.items.forEach(it=>{const v=a[idOf(it)];if(!v)return;(c[it.recording]=c[it.recording]||{})[v]=(c[it.recording][v]||0)+1;});return c;}
function summary(){const c=counts(),recs=[...new Set(DATA.items.map(i=>i.recording))];
 const lines=['recording\\t'+ANS.map(x=>x[0]).join('\\t')+'\\ttotal'];let tot={};
 recs.forEach(r=>{const row=c[r]||{};let t=0;lines.push(r+'\\t'+ANS.map(x=>{const n=row[x[0]]||0;t+=n;tot[x[0]]=(tot[x[0]]||0)+n;return n;}).join('\\t')+'\\t'+t);});
 let g=0;lines.push('ALL\\t'+ANS.map(x=>{g+=tot[x[0]]||0;return tot[x[0]]||0;}).join('\\t')+'\\t'+g);return lines.join('\\n');}
function csv(){const q=s=>'"'+String(s).replace(/"/g,'""')+'"';
 return ['recording,fix_id,start_ms,answer'].concat(DATA.items.filter(i=>a[idOf(i)]).map(i=>[q(i.recording),i.fix_id,i.start_ms,a[idOf(i)]].join(','))).join('\\r\\n')+'\\r\\n';}
function cur(){return DATA.items.findIndex(i=>!a[idOf(i)]);}
function render(){const done=Object.keys(a).filter(k=>DATA.items.some(i=>idOf(i)===k)).length;
 $('prog').textContent='Answered '+done+' of '+DATA.items.length+(DATA.pool>DATA.items.length?'   (a sample of '+DATA.pool+' unmapped fixations)':'');
 const c=cur();document.querySelectorAll('.item').forEach((el,i)=>{el.classList.toggle('cur',i===c);
  el.querySelectorAll('button').forEach(b=>b.classList.toggle('on',a[el.dataset.id]===b.dataset.v));});
 const c2=counts(),recs=[...new Set(DATA.items.map(i=>i.recording))];
 let h='<table><tr><th>recording</th>'+ANS.map(x=>'<th>'+x[1]+'</th>').join('')+'</tr>';
 recs.forEach(r=>{h+='<tr><td></td>'+ANS.map(x=>'<td>'+((c2[r]||{})[x[0]]||0)+'</td>').join('')+'</tr>';});
 $('sum').innerHTML=h+'</table>';
 document.querySelectorAll('#sum tr').forEach((tr,i)=>{if(i>0)tr.firstChild.textContent=recs[i-1];});}
function answer(id,v,advance){a[id]=v;save();render();if(advance){const c=cur();if(c>=0)document.querySelectorAll('.item')[c].scrollIntoView({block:'start'});}}
const box=$('items');
DATA.items.forEach((it,n)=>{const d=document.createElement('div');d.className='item';d.dataset.id=idOf(it);
 const b=document.createElement('b');b.textContent=(n+1)+'. '+it.recording+' - at '+it.at;d.appendChild(b);
 const im=document.createElement('img');im.src=it.img;d.appendChild(im);const bd=document.createElement('div');
 ANS.forEach((x,k)=>{const bt=document.createElement('button');bt.dataset.v=x[0];bt.textContent=x[1]+' ';const s=document.createElement('span');s.className='k';s.textContent='['+(k+1)+']';bt.appendChild(s);bd.appendChild(bt);});
 d.appendChild(bd);box.appendChild(d);});
box.addEventListener('click',e=>{const bt=e.target.closest('button');if(!bt)return;const el=bt.closest('.item');answer(el.dataset.id,bt.dataset.v,false);});
document.addEventListener('keydown',e=>{if(e.ctrlKey||e.metaKey||e.altKey)return;const k=parseInt(e.key,10);if(!(k>=1&&k<=ANS.length))return;const c=cur();if(c<0)return;answer(idOf(DATA.items[c]),ANS[k-1][0],true);});
$('copy').onclick=()=>{const t=summary();const done=()=>{$('msg').textContent='Copied. Paste it into the chat.';};
 if(navigator.clipboard&&navigator.clipboard.writeText){navigator.clipboard.writeText(t).then(done,()=>{$('msg').textContent='Copy blocked: select the table below and copy it.';});}
 else{$('msg').textContent='Copy blocked: select the table below and copy it.';}};
$('dl').onclick=()=>{const u=URL.createObjectURL(new Blob([csv()],{type:'text/csv'}));const l=document.createElement('a');l.href=u;l.download='why_answers.csv';document.body.appendChild(l);l.click();l.remove();setTimeout(()=>URL.revokeObjectURL(u),2000);};
window.__why={answers:()=>a,csv,summary,answer:(id,v)=>answer(id,v,false),key:KEY};
render();
</script>"""


def _fmt(ms: float) -> str:
    return f"{int(ms // 60000)}:{int(ms // 1000) % 60:02d}"


def why(cfg: dict, n: int = 45, seed: int = 0, recording: str | None = None) -> Path | None:
    out = Path(cfg["output_dir"])
    mf = out / "mapped_fixations.csv"
    if not mf.exists():
        print(f"No {mf} yet - run 'eyemap run' first.")
        return None
    m = pd.read_csv(mf, keep_default_na=False, na_values=[""])
    names = [r["name"] for r in cfg["recordings"]]
    if recording is not None and recording not in names:
        raise ValueError(f"Unknown recording '{recording}'. Available: {', '.join(names)}")
    pool = m[m["status"] == "no_screen"]
    if recording is not None:
        pool = pool[pool["recording"] == recording]
    if not len(pool):
        print("No unmapped fixations" + (f" in '{recording}'" if recording else "") + " - nothing to look at.")
        return None
    pool = pool.sample(frac=1, random_state=seed)                                  # random, spread evenly over recordings
    pick = pool.assign(turn=pool.groupby("recording").cumcount()).sort_values("turn", kind="stable").head(n)
    recs = {r["name"]: r for r in cfg["recordings"]}
    img_dir = out / "why"
    img_dir.mkdir(parents=True, exist_ok=True)
    for old in img_dir.glob("*.jpg"):
        old.unlink()
    items, k, problems = [], 0, []
    for name, g in pick.groupby("recording", sort=False):
        try:
            src = FrameSource(recs[name]["video"])
        except (IOError, OSError, KeyError) as e:
            print(f"  Recording '{name}' skipped: cannot read its video ({e}).")
            problems.append(name)
            continue
        slack = 2000.0 / src.fps
        dur = src.n_frames / src.fps * 1000.0
        times = (g["start_ms"] + 0.5 * g["duration_ms"]).tolist()
        for j, frame in src.frames_at(times):
            if frame is None or not (-slack <= times[j] <= dur + slack):
                continue
            row = g.iloc[j]
            H, W = frame.shape[:2]
            gx, gy = float(row["gaze_x"]), float(row["gaze_y"])
            half = 250
            x0 = int(np.clip(gx - half, 0, max(0, W - 2 * half)))
            y0 = int(np.clip(gy - half, 0, max(0, H - 2 * half)))
            whole = _thumb(frame, (gx, gy), "whole frame", 420, (0, 255, 0))
            close = _thumb(frame[y0:y0 + 2 * half, x0:x0 + 2 * half], (gx - x0, gy - y0), "close-up", 420, (0, 255, 0))
            k += 1
            imwrite(img_dir / f"{k:03d}.jpg", np.hstack([whole, close]), 85)
            items.append(dict(recording=str(name), fix_id=int(row["fix_id"]), start_ms=round(float(row["start_ms"]), 3),
                              at=_fmt(times[j]), img=f"why/{k:03d}.jpg"))
        src.close()
    if not items:
        print("No video frame could be read for the chosen fixations - nothing to show.")
        return None
    sid = hashlib.sha1(json.dumps([[i["recording"], i["fix_id"], i["start_ms"]] for i in items]).encode()).hexdigest()[:16]
    data = dict(items=items, session=sid, pool=int(len(pool)))
    page = out / "why.html"
    text = _PAGE.replace("@DATA@", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")) \
                .replace("@ANS@", json.dumps(ANSWERS, ensure_ascii=False))
    page.write_text(text, encoding="utf-8")
    per = pd.Series([i["recording"] for i in items]).value_counts()
    print(f"{len(items)} unmapped fixations written ({', '.join(f'{r}: {c}' for r, c in per.items())}). Open: {page}")
    print("Tap an answer for each picture (keys 1-5 also work). When done press 'Copy summary' and paste it into the chat: it holds counts only.")
    if problems:
        print(f"Not shown (video unreadable): {', '.join(problems)}")
    return page
