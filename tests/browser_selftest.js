// Runs INSIDE the generated fix.html (injected by tests/test_fix_browser.py) in a real browser opened via file://.
// It drives the page's own handlers and writes a JSON report into an element with id __result.
(async () => {
  const R = {fails: [], info: {}};
  const ok = (c, m) => { if (!c) R.fails.push(m); };
  const sleep = ms => new Promise(r => setTimeout(r, ms));
  const near = (a, b, t) => Math.abs(a - b) <= t;
  try {
    window.confirm = () => true;
    R.info.location = location.protocol;
    R.info.storageOK = storageOK;
    R.info.viewport = [innerWidth, innerHeight];
    await sleep(500);

    // 1. everything loaded from local files, nothing external
    const imgs = [...document.images];
    R.info.images = imgs.length;
    ok(imgs.length > 0 && imgs.every(i => i.complete && i.naturalWidth > 0), 'some images did not load: ' + imgs.filter(i => !(i.complete && i.naturalWidth > 0)).map(i => i.getAttribute('src')).join(','));
    // every image is a relative local path (a real "no external request" check is done from outside, see the python test)
    ok(imgs.every(i => !/^[a-z][a-z0-9+.-]*:/i.test(i.getAttribute('src') || '')), 'an image src is not a relative path');

    // 2. click -> original pixel coordinates at every zoom level, corners / centre / quarters
    const im = $('ref');
    pick(DATA.screens[0].name);
    await sleep(300);
    const sc = S[draft.screen];
    const pts = [[0.002, 0.002], [0.998, 0.002], [0.002, 0.998], [0.998, 0.998], [0.5, 0.5], [0.25, 0.25], [0.75, 0.75]];
    let checked = 0;
    for (const z of [0.5, 1, 1.5, 2]) {
      zi = ZOOMS.indexOf(z); render(false); await sleep(100);
      for (const [fx, fy] of pts) {
        const r = im.getBoundingClientRect();
        const cx = Math.round(r.left + fx * r.width), cy = Math.round(r.top + fy * r.height);
        draft.x = draft.y = null;
        im.dispatchEvent(new MouseEvent('click', {clientX: cx, clientY: cy, bubbles: true}));
        const wx = Math.min(sc.w, Math.max(0, (cx - r.left) / r.width * sc.w)), wy = Math.min(sc.h, Math.max(0, (cy - r.top) / r.height * sc.h));
        ok(draft.x != null && near(draft.x, wx, 0.06) && near(draft.y, wy, 0.06), `zoom ${z} (${fx},${fy}): got ${draft.x},${draft.y} want ${wx.toFixed(1)},${wy.toFixed(1)}`);
        // within one browser pixel of the intended fraction of the ORIGINAL image
        ok(near(draft.x, fx * sc.w, sc.w / r.width + 0.1) && near(draft.y, fy * sc.h, sc.h / r.height + 0.1), `zoom ${z} (${fx},${fy}) not at fraction: ${draft.x},${draft.y}`);
        ok(draft.x >= 0 && draft.x <= sc.w && draft.y >= 0 && draft.y <= sc.h, 'coordinate outside the image');
        // the dot is drawn on the same spot
        const d = $('dot').getBoundingClientRect(), r2 = im.getBoundingClientRect();
        ok(near(d.left + d.width / 2, r2.left + draft.x / sc.w * r2.width, 1.5) && near(d.top + d.height / 2, r2.top + draft.y / sc.h * r2.height, 1.5), `zoom ${z}: dot not drawn on the clicked spot`);
        checked++;
      }
    }
    R.info.clickChecks = checked;

    // 3. clicks outside the image are ignored; dragging clamps at the edge, never negative / beyond size
    zi = 2; render(false); await sleep(100);
    draft.x = 100; draft.y = 100;
    const r0 = im.getBoundingClientRect();
    for (const [x, y] of [[r0.left - 6, r0.top + 10], [r0.left + r0.width + 6, r0.top + 10], [r0.left + 10, r0.top - 6], [r0.left + 10, r0.top + r0.height + 6]])
      im.dispatchEvent(new MouseEvent('click', {clientX: Math.round(x), clientY: Math.round(y), bubbles: true}));
    ok(draft.x === 100 && draft.y === 100, 'a click outside the image moved the dot');
    const pe = (t, x, y) => new PointerEvent(t, {clientX: x, clientY: y, pointerId: 1, bubbles: true});
    for (const z of [0.5, 1, 2]) {
      zi = ZOOMS.indexOf(z); render(false); await sleep(100);
      const r = im.getBoundingClientRect(), dot = $('dot'), dr = dot.getBoundingClientRect();
      dot.dispatchEvent(pe('pointerdown', dr.left + 12, dr.top + 12));
      const tx = Math.round(r.left + 0.3 * r.width), ty = Math.round(r.top + 0.6 * r.height);
      dot.dispatchEvent(pe('pointermove', tx, ty));
      ok(near(draft.x, (tx - r.left) / r.width * sc.w, 0.06) && near(draft.y, (ty - r.top) / r.height * sc.h, 0.06), `drag at zoom ${z}: ${draft.x},${draft.y}`);
      dot.dispatchEvent(pe('pointermove', r.left - 500, r.top + r.height + 500));     // far outside -> clamped
      ok(draft.x === 0 && draft.y === sc.h, `drag outside not clamped at zoom ${z}: ${draft.x},${draft.y}`);
      dot.dispatchEvent(pe('pointerup', tx, ty));
      ok(draft.x >= 0 && draft.y <= sc.h, 'negative / too large after drag');
    }

    // 4. saved coordinate does not change with zoom or window resize
    zi = 2; render(false); draft.x = 123.4; draft.y = 234.5;
    for (const z of [0.5, 2, 1]) { zi = ZOOMS.indexOf(z); render(false); await sleep(60); ok(draft.x === 123.4 && draft.y === 234.5, 'zoom changed the coordinate'); }
    const m = document.querySelector('main'); const w0 = m.style.width; m.style.width = '700px'; await sleep(100);
    const r3 = im.getBoundingClientRect(), d3 = $('dot').getBoundingClientRect();
    ok(draft.x === 123.4 && draft.y === 234.5, 'resize changed the coordinate');
    ok(near(d3.left + d3.width / 2, r3.left + 123.4 / sc.w * r3.width, 1.5), 'dot not following the image after resize');
    m.style.width = w0;

    // 5. decisions are saved at once; undo; recovery after "reload"
    const it0 = DATA.items[0]; load(0); st.dec = {}; undo = []; save();
    draft = {screen: sc.name, x: 50, y: 60}; decide('accept');
    ok(JSON.parse(localStorage.getItem(KEY)).dec[jk(it0)].x === 50, 'accept not saved immediately');
    decide('none'); ok(JSON.parse(localStorage.getItem(KEY)).dec[jk(DATA.items[1])].d === 'none', 'none not saved immediately');
    decide('skip'); ok(JSON.parse(localStorage.getItem(KEY)).dec[jk(DATA.items[2])].d === 'skip', 'skip not saved');
    doUndo(); ok(!st.dec[jk(DATA.items[2])], 'undo did not remove the skip');
    load(0); draft = {screen: sc.name, x: 70, y: 80}; decide('accept');   // overwrite an accepted decision
    ok(Object.keys(st.dec).length === 2 && st.dec[jk(it0)].x === 70, 'overwrite created a duplicate or did not update');
    doUndo(); ok(st.dec[jk(it0)].x === 50, 'undo did not restore the previous decision');
    const stored = validState(JSON.parse(localStorage.getItem(KEY)));
    ok(stored && Object.keys(stored.dec).length === 2, 'saved progress did not survive a read-back');

    // 6. export -> import round trip; atomic rejection of bad files
    const exported = jsonText(), before = JSON.stringify(st.dec);
    ok(doImport(exported), 'a valid export was rejected: ' + $('msg').textContent);
    ok(JSON.stringify(st.dec) === before, 'round trip changed the decisions');
    const o = JSON.parse(exported);
    const badFiles = {
      'malformed json': '{not json', 'wrong tool': JSON.stringify({tool: 'x'}),
      'other session': JSON.stringify({...o, session: 'zzz'}),
      'unknown fixation': JSON.stringify({...o, decisions: [...o.decisions, {recording: 'nobody', fix_id: 1, decision: 'none'}]}),
      'bad screen': JSON.stringify({...o, decisions: [{recording: it0.recording, fix_id: it0.fix_id, decision: 'accept', screen: 'nope', x: 1, y: 1}]}),
      'out of bounds': JSON.stringify({...o, decisions: [{recording: it0.recording, fix_id: it0.fix_id, decision: 'accept', screen: sc.name, x: sc.w + 5, y: 1}]}),
      'duplicate': JSON.stringify({...o, decisions: [...o.decisions, ...o.decisions]}),
    };
    // one GOOD row (a skip on another fixation) followed by a bad row must not be half-imported
    const goodThenBad = {...o, decisions: [{recording: DATA.items[3 % N].recording, fix_id: DATA.items[3 % N].fix_id, decision: 'none'}, {recording: 'nobody', fix_id: 9, decision: 'none'}]};
    badFiles['good row then bad row'] = JSON.stringify(goodThenBad);
    const msgs = {};
    for (const [name, text] of Object.entries(badFiles)) {
      const snap = JSON.stringify(st.dec);
      ok(doImport(text) === false, 'accepted: ' + name);
      ok(JSON.stringify(st.dec) === snap, 'bad import changed progress: ' + name);
      msgs[name] = $('msg').textContent;
    }
    R.info.importMessages = msgs;
    ok(/row 3|row 2|row 1/.test(msgs['unknown fixation'] + msgs['bad screen']), 'import errors do not name the row');
    ok(/different review session|incompatible/.test(msgs['other session']), 'session mismatch not explained');

    // 6b. undo history in the progress file: optional, validated, independent of the decisions
    st.dec = {}; undo = []; save(); load(0);
    draft = {screen: sc.name, x: 50, y: 60}; decide('accept'); decide('none');
    const withHist = JSON.parse(jsonText());
    ok(Array.isArray(withHist.undo) && withHist.undo.length === 2, 'undo history not exported');
    $('withundo').checked = false; ok(JSON.parse(jsonText()).undo === undefined, 'undo exported although unchecked'); $('withundo').checked = true;
    st.dec = {}; undo = [];
    ok(doImport(JSON.stringify(withHist)), 'import with history failed: ' + $('msg').textContent);
    ok(undo.length === 2 && Object.keys(st.dec).length === 2, 'history / decisions not restored');
    doUndo(); ok(!st.dec[jk(DATA.items[1])], 'imported undo history did not undo the none decision');
    const sD = JSON.stringify(st.dec), sU = JSON.stringify(undo), mk = u => JSON.stringify({...withHist, undo: u});
    const badHist = {
      'undo not a list': mk('x'),
      'undo unknown fixation': mk([{recording: 'nobody', fix_id: 1, index: 0, prev: null}]),
      'undo bad screen': mk([{recording: it0.recording, fix_id: it0.fix_id, index: 0, prev: {decision: 'accept', screen: 'nope', x: 1, y: 1}}]),
      'undo bad index': mk([{recording: it0.recording, fix_id: it0.fix_id, index: 999, prev: null}]),
      'undo bad prev': mk([{recording: it0.recording, fix_id: it0.fix_id, index: 0, prev: 5}]),
      'decision with another start time': JSON.stringify({...withHist, decisions: withHist.decisions.map(d => ({...d, start_ms: d.start_ms + 500}))}),
    };
    for (const [n, t] of Object.entries(badHist)) {
      ok(doImport(t) === false, 'accepted: ' + n);
      ok(JSON.stringify(st.dec) === sD && JSON.stringify(undo) === sU, 'bad history changed the session: ' + n);
    }
    // an import never removes unrelated valid decisions, and accepted corrections do not depend on the undo list
    st.dec = {}; st.dec[jk(DATA.items[3 % N])] = {d: 'none'}; undo = [];
    const noHist = {...withHist}; delete noHist.undo;
    ok(doImport(JSON.stringify(noHist)) && Object.keys(st.dec).length === 3 && undo.length === 0, 'import dropped an unrelated decision');

    // 7. csv: only accepted + none, escaped, no duplicates
    const c = csvText(); R.info.csv = c.text;
    const lines = c.text.trim().split('\n');
    ok(lines[0] === 'recording,fix_id,screen,ref_x,ref_y,start_ms' && lines.length === 1 + c.n, 'csv header / row count');
    ok(!/skip/.test(c.text), 'skipped fixation leaked into csv');

    // 8. no shortcuts while typing, no auto-repeat
    $('search').focus(); const i0 = st.idx;
    $('search').dispatchEvent(new KeyboardEvent('keydown', {key: 'a', bubbles: true}));
    ok(st.idx === i0, 'shortcut fired while typing in the search box');
    $('search').blur(); document.dispatchEvent(new KeyboardEvent('keydown', {key: 'n', repeat: true, bubbles: true}));
    ok(st.idx === i0, 'auto-repeat key triggered an action');
  } catch (e) { R.fails.push('exception: ' + e.message + ' ' + (e.stack || '').split('\n')[1]); }
  const pre = document.createElement('pre'); pre.id = '__result'; pre.textContent = JSON.stringify(R); document.body.appendChild(pre);
})();
