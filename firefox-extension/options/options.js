/* options.js — configure where the local backend lives. Persists to
 * storage.local; the panel listens for the change and reconnects live. */
(() => {
  const $ = s => document.querySelector(s);

  function show(msg, ok) {
    const r = $('#result');
    r.textContent = msg;
    r.className = 'result ' + (ok ? 'ok' : 'err');
  }

  async function save() {
    const clean = await OFO.setBaseUrl($('#url').value);
    $('#url').value = clean;
    await OFOI18N.setLang($('#lang').value);
    await OFOI18N.apply(document);
    show(OFOI18N.t('saved') + ' ' + clean, true);
  }

  async function test() {
    const url = String($('#url').value || '').trim().replace(/\/+$/, '') || OFO.DEFAULT_BASE;
    show(OFOI18N.t('testing'), true);
    const d = await OFO.ping(url, 3000);
    if (d) show(OFOI18N.t('connected') + ' - ' + d.count + ' models, ' + Object.keys(d.providers).length + ' providers.', true);
    else show(OFOI18N.t('noAnswer'), false);
  }

  async function reset() {
    await OFO.setBaseUrl(OFO.DEFAULT_BASE);
    $('#url').value = OFO.DEFAULT_BASE;
    show(OFOI18N.t('resetDone'), true);
  }

  $('#save').onclick = save;
  $('#test').onclick = test;
  $('#reset').onclick = reset;
  $('#url').addEventListener('keydown', e => { if (e.key === 'Enter') save(); });

  $('#lang').onchange = async () => { await OFOI18N.setLang($('#lang').value); await OFOI18N.apply(document); };

  (async () => {
    await OFOI18N.apply(document);
    $('#url').value = await OFO.getBaseUrl();
    const o = await OFO.ext.storage.local.get('lang');
    $('#lang').value = (o && o.lang) || 'auto';
  })();
})();
