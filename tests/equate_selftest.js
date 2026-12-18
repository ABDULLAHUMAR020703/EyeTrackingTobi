// Injected into equate.html by tests/test_equate.py; runs in a real browser over file://. Report goes into <pre id="__result">.
(function () {
  const fails = [], info = {};
  const chk = (c, m) => { if (!c) fails.push(m); };
  const done = () => { const p = document.createElement('pre'); p.id = '__result'; p.textContent = JSON.stringify({ fails, info }); document.body.appendChild(p); };
  const down = (el, fx, fy) => { const im = el.querySelector('img'), r = im.getBoundingClientRect();
    el.dispatchEvent(new MouseEvent('mousedown', { bubbles: true, clientX: r.left + fx * r.width, clientY: r.top + fy * r.height, button: 0 })); };
  window.addEventListener('load', () => setTimeout(() => {
    try {
      info.location = location.protocol;
      const items = DATA.items, c0 = document.querySelectorAll('.card')[0];
      info.cards = items.length; chk(items.length >= 2, 'cards');
      chk([...document.images].every(i => !i.getAttribute('src') || (i.complete && i.naturalWidth > 0)), 'all pictures load');
      chk(__eq.st()[items[0].name].figma === items[0].suggest && items[0].suggest !== '', 'suggestion preselected: ' + items[0].suggest);
      // download refused until everything is confirmed
      document.getElementById('dl').click(); chk(/not confirmed/.test(document.getElementById('msg').textContent), 'download refused early');
      // confirm card 0 in scale mode
      c0.querySelector('.conf').click(); chk(__eq.st()[items[0].name].done === true, 'confirm scale');
      // card 1: points mode needs 4 pairs
      const c1 = document.querySelectorAll('.card')[1], n1 = items[1].name;
      c1.querySelector('input[value=points]').click(); chk(__eq.st()[n1].mode === 'points', 'mode switch');
      c1.querySelector('.conf').click(); chk(__eq.st()[n1].done === false && /at least 4/.test(c1.querySelector('.err').textContent), 'confirm refused with 0 pairs: ' + c1.querySelector('.err').textContent);
      const g = c1.querySelector('[data-side=g]'), f = c1.querySelector('[data-side=f]');
      down(f, .5, .5); chk(__eq.st()[n1].dst.length === 0 && /left picture first/.test(c1.querySelector('.err').textContent), 'right-first click refused');
      const P = [[.2, .2], [.8, .2], [.8, .8], [.2, .8], [.5, .5]];
      P.forEach((p, k) => { down(g, p[0], p[1]); if (k === 1) { down(g, .5, .9); chk(__eq.st()[n1].src.length === 2, 'second left click before partner refused'); } down(f, p[0] + .05, p[1] - .02); });
      const s1 = __eq.st()[n1]; chk(s1.src.length === 5 && s1.dst.length === 5, 'five pairs');
      chk(Math.abs(s1.src[0][0] - .2 * items[1].w) < 2 && Math.abs(s1.src[0][1] - .2 * items[1].h) < 2, 'left point in original pixels');
      const fig = DATA.figma.find(x => x.name === s1.figma);
      chk(Math.abs(s1.dst[0][0] - .25 * fig.w) < 2 && Math.abs(s1.dst[0][1] - .18 * fig.h) < 2, 'right point in the Figma screen pixels');
      c1.querySelector('.undo').click(); chk(__eq.st()[n1].src.length === 4 && __eq.st()[n1].dst.length === 4, 'undo removes a whole pair');
      chk(c1.querySelectorAll('.mk').length === 8, 'markers drawn: ' + c1.querySelectorAll('.mk').length);
      c1.querySelector('.conf').click(); chk(__eq.st()[n1].done === true, 'confirm points');
      // changing the Figma screen clears points and confirmation
      const other = DATA.figma.find(x => x.name !== s1.figma).name;
      [...c1.querySelectorAll('.th div')].find(d => d.dataset.n === other).click();
      chk(__eq.st()[n1].src.length === 0 && __eq.st()[n1].done === false && __eq.st()[n1].figma === other, 'new figma screen resets');
      // finish: card 1 -> separate
      c1.querySelector('input[value=separate]').click(); c1.querySelector('.conf').click(); chk(__eq.st()[n1].done === true, 'separate confirms');
      for (let k = 2; k < items.length; k++) document.querySelectorAll('.card')[k].querySelector('.conf').click();
      document.getElementById('dl').click(); chk(/Downloaded/.test(document.getElementById('msg').textContent), 'download allowed: ' + document.getElementById('msg').textContent);
      const d = __eq.doc(); info.doc = d;
      chk(d.recording === DATA.recording && d.equivalents.length === items.length, 'doc shape');
      chk(d.equivalents[0].mode === 'scale' && d.equivalents[0].figma === items[0].suggest && d.equivalents[0].src_size[0] === items[0].w, 'scale entry');
      chk(d.equivalents[1].mode === 'separate' && d.equivalents[1].figma === '', 'separate entry has no figma');
      chk(JSON.parse(localStorage.getItem(__eq.key))[items[0].name].done === true, 'saved in localStorage');
      chk(!document.querySelector('.card h3 img, .card h3 script'), 'names are text');
    } catch (e) { fails.push('exception: ' + e.message); }
    done();
  }, 600));
})();
