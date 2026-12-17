// Injected into why.html by tests/test_why.py and run in a real browser over file://. Writes its report into <pre id="__result">.
(function () {
  const fails = [], info = {};
  const chk = (c, m) => { if (!c) fails.push(m); };
  const finish = () => { const p = document.createElement('pre'); p.id = '__result'; p.textContent = JSON.stringify({ fails, info }); document.body.appendChild(p); };
  window.addEventListener('load', () => setTimeout(() => {
    try {
      info.location = location.protocol;
      const items = document.querySelectorAll('.item'), n = items.length;
      info.items = n; chk(n === DATA.items.length && n > 3, 'item count');
      info.images = [...document.images].filter(i => i.complete && i.naturalWidth > 0).length;
      chk(info.images === n, 'images loaded ' + info.images + '/' + n);
      chk(items[0].classList.contains('cur'), 'first item is current');
      // click answer on item 2 (not the current one)
      items[1].querySelector('button[data-v="blurry"]').click();
      chk(__why.answers()[items[1].dataset.id] === 'blurry', 'click stores answer');
      chk(items[1].querySelector('button[data-v="blurry"]').classList.contains('on'), 'button highlighted');
      // keyboard: key 1 answers current (item 0), advances to item 2 (first unanswered)
      document.dispatchEvent(new KeyboardEvent('keydown', { key: '1' }));
      chk(__why.answers()[items[0].dataset.id] === 'nophone', 'key 1 answers current');
      chk(items[2].classList.contains('cur'), 'current moved past already-answered item');
      document.dispatchEvent(new KeyboardEvent('keydown', { key: '4' }));
      chk(__why.answers()[items[2].dataset.id] === 'fail', 'key 4 = fail');
      document.dispatchEvent(new KeyboardEvent('keydown', { key: '9' }));   // not a valid key: nothing happens
      document.dispatchEvent(new KeyboardEvent('keydown', { key: '1', ctrlKey: true }));   // browser shortcut: ignored
      chk(Object.keys(__why.answers()).length === 3, 'invalid / modifier keys ignored');
      // changing an answer
      items[0].querySelector('button[data-v="missing"]').click();
      chk(__why.answers()[items[0].dataset.id] === 'missing', 'answer can be changed');
      // persistence
      chk(JSON.parse(localStorage.getItem(__why.key))[items[0].dataset.id] === 'missing', 'saved in localStorage');
      // summary has counts only: no file paths, no gaze coordinates
      const s = __why.summary(); info.summary = s;
      chk(/^recording\tnophone\tblurry\tmissing\tfail\tunsure\ttotal/.test(s), 'summary header');
      chk(/ALL\t0\t1\t1\t1\t0\t3$/.test(s), 'summary totals: ' + s);
      chk(!/[A-Za-z]:\\|\.mp4|\.jpg|\.csv/.test(s), 'summary contains no file names');
      const c = __why.csv(); chk(/^recording,fix_id,start_ms,answer\r\n/.test(c) && c.trim().split('\r\n').length === 4, 'csv rows');
      chk(document.getElementById('prog').textContent.startsWith('Answered 3 of ' + n), 'progress text: ' + document.getElementById('prog').textContent);
      // names with HTML/quotes are shown as text, not interpreted
      chk(!document.querySelector('.item b img, .item b script'), 'no markup injected via names');
    } catch (e) { fails.push('exception: ' + e.message); }
    finish();
  }, 400));
})();
