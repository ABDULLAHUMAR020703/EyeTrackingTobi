"""Turn / flip screens made with `eyemap grab` that came out sideways, upside down or mirrored, so they look like the Figma screen.

  eyemap orient config.yaml --recording NAME            writes output/orient.html
  eyemap orient config.yaml --recording NAME --apply    rotates / flips the screen files (originals are kept in output/orient_backup)

After this run `eyemap run config.yaml --only "NAME"` again: positions were worked out on the old picture. Pairings made with `eyemap equate`
for the changed screens are removed (make them again afterwards). Nothing leaves this computer."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
from pathlib import Path

import cv2

from .equate import ANSWERS_ORIENT, EquateError, _grab_names, _shots, _small, entries
from .references import imread, imwrite

FILE = ANSWERS_ORIENT


class OrientError(EquateError):
    pass


def _sha(path: Path) -> str:
    return hashlib.sha1(Path(path).read_bytes()).hexdigest()[:16]


_PAGE = """<!doctype html><meta charset="utf-8"><title>Turn the screens the right way up</title>
<style>body{font:15px system-ui,sans-serif;margin:0 16px 60px;color:#111}#top{position:sticky;top:0;background:#fff;z-index:5;padding:8px 0;border-bottom:1px solid #ccc}
.card{border:2px solid #ccc;margin:18px 0;padding:10px}.card.ok{border-color:#2a9d3a}.two{display:flex;gap:28px;flex-wrap:wrap;align-items:flex-start}
.pane{min-width:200px}.lab{font-weight:600;margin-bottom:6px}.cell{position:relative;background:#eee;border:1px solid #bbb}.cell img{position:absolute;left:50%;top:50%}
button{font-size:15px;padding:6px 12px;margin:4px 6px 4px 0;cursor:pointer}.chip{font-size:13px;padding:2px 8px;border-radius:10px;background:#eee;margin-left:8px}.chip.ok{background:#cfe8d2}
select{font-size:15px;padding:4px}.hint{color:#555;margin-top:4px}.bad{color:#c22}</style>
<div id="top"><div id="prog"></div><button id="dl">Download orient_answers.json</button><span id="msg"></span></div>
<p>Each screen made from the video is on the left, the Figma screen it should look like is on the right (change it in the list if it is the wrong one).
Press the buttons until the <b>left looks exactly like the right</b>: same way up, text reading normally, not mirrored. If it is already right, just press <b>It is right</b>.</p>
<div id="cards"></div>
<script>
const DATA=@DATA@;
const KEY='eyemap_orient_'+DATA.session,$=id=>document.getElementById(id);
let st={};try{st=JSON.parse(localStorage.getItem(KEY)||'{}')||{};}catch(e){st={};}
DATA.items.forEach(it=>{if(!st[it.name]||typeof st[it.name]!=='object')st[it.name]={figma:it.suggest||DATA.figma[0].name,rot:0,flip:false,done:false};});
function persist(){try{localStorage.setItem(KEY,JSON.stringify(st));}catch(e){}}
const FIG={};DATA.figma.forEach(f=>FIG[f.name]=f);const cards={};
const S=300;
function place(cell,img,w,h,rot,flip){const sw=(rot%180)?h:w,sh=(rot%180)?w:h,k=Math.min(S/Math.max(sw,sh),1.0)*(S/Math.max(sw,sh)>1?1:1);
 const sc=S/Math.max(sw,sh);cell.style.width=(sw*sc)+'px';cell.style.height=(sh*sc)+'px';
 img.style.width=(w*sc)+'px';img.style.height=(h*sc)+'px';img.style.transform='translate(-50%,-50%) rotate('+rot+'deg) scaleX('+(flip?-1:1)+')';}
DATA.items.forEach((it,n)=>{const s=st[it.name],c=document.createElement('div');c.className='card';
 c.innerHTML='<h3></h3><div class="two"><div class="pane"><div class="lab">Made from the video</div><div class="cell g"><img></div></div>'+
 '<div class="pane"><div class="lab">Figma: <select></select></div><div class="cell f"><img></div></div></div>'+
 '<div><button class="rl">Turn left &#8630;</button><button class="rr">Turn right &#8631;</button><button class="fl">Mirror (left-right)</button><button class="rs">Reset</button>'+
 '<button class="ok">It is right: confirm</button></div><div class="hint"></div>';
 c.querySelector('h3').textContent=(n+1)+'. '+it.name;const chip=document.createElement('span');chip.className='chip';c.querySelector('h3').appendChild(chip);
 c.querySelector('.g img').src=it.img;const sel=c.querySelector('select');
 DATA.figma.forEach(f=>{const o=document.createElement('option');o.value=f.name;o.textContent=f.name;sel.appendChild(o);});sel.value=s.figma;
 sel.onchange=()=>{s.figma=sel.value;s.done=false;persist();draw(it);};
 c.querySelector('.rl').onclick=()=>{s.rot=(s.rot+270)%360;s.done=false;persist();draw(it);};
 c.querySelector('.rr').onclick=()=>{s.rot=(s.rot+90)%360;s.done=false;persist();draw(it);};
 c.querySelector('.fl').onclick=()=>{s.flip=!s.flip;s.done=false;persist();draw(it);};
 c.querySelector('.rs').onclick=()=>{s.rot=0;s.flip=false;s.done=false;persist();draw(it);};
 c.querySelector('.ok').onclick=()=>{s.done=true;persist();draw(it);};
 $('cards').appendChild(c);cards[it.name]=c;draw(it);});
function draw(it){const s=st[it.name],c=cards[it.name],f=FIG[s.figma];
 place(c.querySelector('.g'),c.querySelector('.g img'),it.w,it.h,s.rot,s.flip);
 const fi=c.querySelector('.f img');fi.src=f.img;place(c.querySelector('.f'),fi,f.w,f.h,0,false);
 const sw=(s.rot%180)?it.h:it.w,sh=(s.rot%180)?it.w:it.h,gp=sw<sh,fp=f.w<f.h;
 const h=c.querySelector('.hint');h.className='hint';
 h.textContent='Now: turned '+s.rot+' degrees'+(s.flip?', mirrored':'')+'.'+((gp!==fp)?' The left is '+(gp?'tall':'wide')+' but the right is '+(fp?'tall':'wide')+': it probably needs turning.':'');
 if(gp!==fp)h.className='hint bad';
 const ch=c.querySelector('.chip');ch.textContent=s.done?'confirmed':'not confirmed';ch.className='chip'+(s.done?' ok':'');c.classList.toggle('ok',s.done);prog();}
function prog(){const n=DATA.items.filter(i=>st[i.name].done).length;$('prog').textContent=DATA.recording+':  confirmed '+n+' of '+DATA.items.length;}
function doc(){return {version:1,recording:DATA.recording,session:DATA.session,screens:DATA.items.map(it=>({screen:it.name,sha:it.sha,rotate:st[it.name].rot,mirror:!!st[it.name].flip}))};}
$('dl').onclick=()=>{const left=DATA.items.filter(i=>!st[i.name].done).length;if(left){$('msg').style.color='#c22';$('msg').textContent=' '+left+' screen(s) are not confirmed yet.';return;}
 const u=URL.createObjectURL(new Blob([JSON.stringify(doc(),null,1)],{type:'application/json'}));const a=document.createElement('a');a.href=u;a.download='orient_answers.json';document.body.appendChild(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),2000);
 $('msg').style.color='#161';$('msg').textContent=' Downloaded. Move orient_answers.json into the output folder, then run the --apply command.';};
window.__or={st:()=>st,doc,key:KEY};prog();
</script>"""


def orient_page(cfg: dict, recording: str, screens: list | None = None) -> Path:
    if recording not in {r["name"] for r in cfg["recordings"]}:
        raise OrientError(f"Unknown recording '{recording}'. Available: {', '.join(r['name'] for r in cfg['recordings'])}")
    shots = _shots(cfg)
    names = _grab_names(cfg, recording, screens)
    missing = [n for n in names if n not in shots]
    if missing:
        raise OrientError(f"not in the screens folder: {', '.join(missing)}")
    if not names:
        raise OrientError("no grabbed screens to turn")
    figma = [n for n in shots if n not in set(names)]
    if not figma:
        raise OrientError("there are no other screens in the screens folder to compare with")
    out = Path(cfg["output_dir"])
    assets = out / "orient_assets"
    if assets.exists():
        shutil.rmtree(assets)
    assets.mkdir(parents=True)
    items, figs = [], []
    for i, n in enumerate(names):
        img = imread(shots[n])
        imwrite(assets / f"g{i:02d}.jpg", _small(img, 900), 88)
        low = n.lower()
        sug = next((f for f in sorted(figma, key=len, reverse=True) if low.startswith(f.lower()) and low[len(f):len(f) + 1] in ("", " ", "-", "_", "(")), "")
        items.append(dict(name=n, img=f"orient_assets/g{i:02d}.jpg", w=img.shape[1], h=img.shape[0], suggest=sug, sha=_sha(shots[n])))
    for i, n in enumerate(figma):
        img = imread(shots[n])
        imwrite(assets / f"f{i:02d}.jpg", _small(img, 900), 85)
        figs.append(dict(name=n, img=f"orient_assets/f{i:02d}.jpg", w=img.shape[1], h=img.shape[0]))
    sid = hashlib.sha1(json.dumps([recording, [(i["name"], i["sha"]) for i in items]]).encode()).hexdigest()[:16]
    data = dict(recording=recording, session=sid, items=items, figma=figs)
    page = out / "orient.html"
    page.write_text(_PAGE.replace("@DATA@", json.dumps(data, ensure_ascii=False).replace("</", "<\\/")), encoding="utf-8")
    print(f"{len(items)} screen(s) to check. Open: {page}")
    print(f"When every screen is confirmed press 'Download orient_answers.json', move it into {out}, then run:")
    print(f"  eyemap orient <config.yaml> --recording \"{recording}\" --apply")
    return page


def apply_orientation(img, rotate: int, mirror: bool):
    """Mirror first (left-right), then turn clockwise by `rotate` degrees: exactly what the page previews."""
    if mirror:
        img = cv2.flip(img, 1)
    code = {0: None, 90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}[rotate]
    return img if code is None else cv2.rotate(img, code)


def orient_apply(cfg: dict, recording: str, path: Path | None = None) -> dict:
    out = Path(cfg["output_dir"])
    src = Path(path) if path else out / FILE
    if not src.exists():
        raise OrientError(f"{src} not found. Download orient_answers.json from the page and move it into {out} (or pass its path).")
    try:
        doc = json.loads(src.read_text(encoding="utf-8-sig"))
    except ValueError as e:
        raise OrientError(f"{src} is not valid JSON ({e})")
    if not isinstance(doc, dict) or not isinstance(doc.get("screens"), list):
        raise OrientError(f"{src} is not a file made by the orient page")
    if doc.get("recording") != recording:
        raise OrientError(f"this file was made for recording '{doc.get('recording')}', not '{recording}'")
    shots = _shots(cfg)
    todo, errs, seen = [], [], set()
    for i, e in enumerate(doc["screens"], 1):
        try:
            name, rot, mir, sha = str(e["screen"]), int(e["rotate"]), bool(e["mirror"]), str(e["sha"])
        except (KeyError, TypeError, ValueError):
            errs.append(f"entry #{i}: malformed")
            continue
        if name in seen:
            errs.append(f"'{name}' appears twice")
        elif name not in shots:
            errs.append(f"'{name}': not in the screens folder")
        elif rot not in (0, 90, 180, 270):
            errs.append(f"'{name}': bad rotation {rot}")
        elif _sha(shots[name]) != sha:
            errs.append(f"'{name}': the picture changed since the page was made (already applied?). Make the page again.")
        else:
            todo.append((name, rot, mir))
        seen.add(name)
    if errs:
        raise OrientError(f"{len(errs)} problem(s); nothing was changed:\n  " + "\n  ".join(errs))
    if not todo:
        raise OrientError("the file has no screens")
    changed = [(n, r, m) for n, r, m in todo if r or m]
    bdir = out / "orient_backup"
    for name, rot, mir in changed:
        p = shots[name]
        bdir.mkdir(parents=True, exist_ok=True)
        b = bdir / p.name
        if not b.exists():                        # keep the very first original, never overwrite it
            shutil.copy2(p, b)
        new = apply_orientation(imread(p), rot, mir)
        tmp = p.with_name(p.stem + ".orient_tmp" + p.suffix)
        imwrite(tmp, new)
        os.replace(tmp, p)
        print(f"  {name}: turned {rot} degrees" + (", mirrored" if mir else "") + f"  ({new.shape[1]} x {new.shape[0]} px)")
    # pairings made on the old picture are no longer valid
    dropped = []
    ef = out / "equivalents.json"
    if changed and ef.exists():
        names = {n for n, _, _ in changed}
        ents = entries(cfg)
        keep = [e for e in ents if not (e.get("recording") == recording and e.get("screen") in names)]
        dropped = [e["screen"] for e in ents if e not in keep]
        if dropped:
            tmp = ef.with_suffix(".json.tmp")
            tmp.write_text(json.dumps(dict(version=1, equivalents=keep), indent=1), encoding="utf-8")
            os.replace(tmp, ef)
    print(f"{len(changed)} screen(s) changed, {len(todo) - len(changed)} already right. Originals are in {bdir}.")
    if dropped:
        print(f"Pairings removed for: {', '.join(dropped)} (make them again with `eyemap equate`).")
    if changed:
        print("Now map this recording again:")
        print(f"  eyemap run <config.yaml> --only \"{recording}\"")
    return dict(changed=len(changed), same=len(todo) - len(changed), dropped=len(dropped))
