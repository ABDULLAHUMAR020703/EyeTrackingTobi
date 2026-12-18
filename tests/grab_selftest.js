// Injected into grab.html by tests/test_grab.py and run in a real browser over file://. Report goes into <pre id="__result">.
(function () {
  const fails = [], info = {};
  const chk = (c, m) => { if (!c) fails.push(m); };
  const done = () => { const p = document.createElement('pre'); p.id = '__result'; p.textContent = JSON.stringify({ fails, info }); document.body.appendChild(p); };
  const fr = () => document.getElementById('frame');
  const click = (fx, fy) => { const r = fr().getBoundingClientRect(); const e = (t) => new MouseEvent(t, { bubbles: true, clientX: r.left + fx * r.width, clientY: r.top + fy * r.height, button: 0 });
    document.getElementById('stage').dispatchEvent(e('mousedown')); window.dispatchEvent(e('mouseup')); };
  const drag = (a, b) => { const r = fr().getBoundingClientRect(); const e = (t, f) => new MouseEvent(t, { bubbles: true, clientX: r.left + f[0] * r.width, clientY: r.top + f[1] * r.height, button: 0 });
    document.getElementById('stage').dispatchEvent(e('mousedown', a)); window.dispatchEvent(e('mousemove', b)); window.dispatchEvent(e('mouseup', b)); };
  const msg = () => document.getElementById('msg').textContent;
  const save = (name) => { document.getElementById('nm').value = name; document.getElementById('save').click(); };
  window.addEventListener('load', () => setTimeout(() => {
    try {
      info.location = location.protocol; info.frames = DATA.frames.length;
      chk(fr().complete && fr().naturalWidth > 0, 'first frame loaded');
      // saving with nothing placed is refused
      save('x'); chk(__grab.grabs().length === 0 && /4 corners/.test(msg()), 'refuses without corners: ' + msg());
      // four corners, in order
      [[.3, .2], [.6, .2], [.6, .8], [.3, .8]].forEach(p => click(p[0], p[1]));
      chk(__grab.pts().length === 4, 'four corners placed');
      click(.9, .9); chk(__grab.pts().length === 4, 'a fifth click adds nothing');
      // drag corner 3 slightly
      drag([.6, .8], [.62, .82]); const q = __grab.pts()[2]; chk(Math.abs(q[0] - .62) < .01 && Math.abs(q[1] - .82) < .01, 'corner can be dragged ' + q);
      // invalid names
      save(''); chk(__grab.grabs().length === 0, 'empty name refused');
      save('bad/name'); chk(__grab.grabs().length === 0 && /cannot contain/.test(msg()), 'path characters refused');
      save(DATA.existing[0]); chk(__grab.grabs().length === 0 && /already exists/.test(msg()), 'existing screen name refused: ' + msg());
      // valid save
      save("Home screen - test, é's"); chk(__grab.grabs().length === 1, 'saved: ' + msg());
      chk(__grab.pts().length === 0, 'corners cleared after saving');
      save('again'); chk(__grab.grabs().length === 1, 'cannot save without corners again');
      // crossing corners (bow tie) refused
      [[.2, .2], [.6, .6], [.6, .2], [.2, .6]].forEach(p => click(p[0], p[1]));
      save('bowtie'); chk(__grab.grabs().length === 1 && /without crossing/.test(msg()), 'crossed corners refused: ' + msg());
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })); chk(__grab.pts().length === 0, 'Esc resets corners');
      // duplicate name (case-insensitive)
      [[.3, .2], [.6, .2], [.6, .8], [.3, .8]].forEach(p => click(p[0], p[1]));
      save("HOME SCREEN - TEST, É'S"); chk(__grab.grabs().length === 1, 'duplicate name refused');
      // second frame, keyboard stepping
      document.dispatchEvent(new KeyboardEvent('keydown', { key: 'ArrowRight' }));
      chk(__grab.pts().length === 0, 'changing frame clears corners');
      save('Second'); // no corners: refused
      [[.3, .2], [.6, .2], [.6, .8], [.3, .8]].forEach(p => click(p[0], p[1])); save('Second');
      chk(__grab.grabs().length === 2 && __grab.grabs()[1].t_ms === DATA.frames[1].t_ms, 'second grab uses the second frame time');
      // the exported JSON
      const j = JSON.parse(__grab.json());
      chk(j.recording === DATA.recording && j.grabs.length === 2 && j.grabs[0].corners.length === 4, 'json shape');
      chk(j.grabs[0].name === "Home screen - test, é's", 'name kept exactly');
      chk(JSON.parse(localStorage.getItem(__grab.key)).length === 2, 'saved in localStorage');
      // delete
      document.querySelector('#list button').click(); chk(__grab.grabs().length === 1, 'delete works');
      // names are shown as text, not markup
      chk(!document.querySelector('#info script, #info img, #list script, #list img'), 'no markup injection');
      info.json = j;
    } catch (e) { fails.push('exception: ' + e.message); }
    done();
  }, 500));
})();
