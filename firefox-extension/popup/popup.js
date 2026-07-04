/* popup.js — compact toolbar launcher. Checks the backend, lets you fire off a
 * goal (then opens the sidebar to watch it stream), and shortcuts to the
 * sidebar / full tab / options. The live timeline lives in the sidebar, not
 * here — popups close on blur, which would kill an SSE stream. */
(() => {
  const $ = s => document.querySelector(s);
  let base = OFO.DEFAULT_BASE;
  let busy = false;

  function setStatus(state, text) {
    $('#sdot').className = 'dot' + (state ? ' on' : state === false ? ' off' : '');
    $('#stext').innerHTML = text;
  }

  async function refresh() {
    const d = await OFO.ping(base);
    if (!d) { setStatus(false, OFOI18N.t('backendOffline')); $('#run').disabled = true; return; }
    busy = !!d.busy;
    $('#run').disabled = false;
    setStatus(true, d.count + ' models · ' + Object.keys(d.providers).length + ' providers' + (busy ? ' · ' + OFOI18N.t('working') : ''));
    const team = d.model_team || {};
    const members = team.members || team.selected_models || [];
    if (members.length) {
      const slow = members.filter(m => /slow|latenc/i.test(m.warning || '')).length;
      const warn = members.filter(m => m.warning).length;
      $('#teamline').textContent = (team.degraded ? OFOI18N.t('degradedTeam') : OFOI18N.t('activeTeam')) +
        ' · ' + (team.healthy_free || 0) + '/' + (team.size || members.length) +
        ' · ' + OFOI18N.t('freeOnlyActive') + ' ' + (team.free_only_active ? 'on' : 'off') +
        ' · ' + OFOI18N.t('advisorPolicy') + ': ' + (team.advisor_mode || '—') +
        ' · ' + warn + ' ' + OFOI18N.t('teamWarnings') + ' · ' + slow + ' ' + OFOI18N.t('slow');
      $('#teamline').title = OFOI18N.t('openForDetails');
      $('#teamline').style.cursor = 'pointer';
      $('#teamline').onclick = async () => { await openSidebar(); window.close(); };
    } else {
      $('#teamline').textContent = OFOI18N.t('noTeam');
      $('#teamline').onclick = null;
      $('#teamline').style.cursor = '';
    }
  }

  async function openSidebar() { try { await OFO.ext.sidebarAction.open(); } catch (_) {} }

  async function run() {
    const g = $('#goal').value.trim();
    if (!g) { $('#goal').focus(); return; }
    await openSidebar();                       // user gesture — must precede the await chain end
    try {
      const d = await OFO.apiPost('/api/run', { goal: g }, base);
      if (!d.ok && d.busy) { setStatus(true, OFOI18N.t('backendBusy')); return; }
      window.close();                          // sidebar streams the run via SSE (history is replayed)
    } catch (_) {
      setStatus(false, OFOI18N.t('startFailed'));
    }
  }

  $('#run').onclick = run;
  $('#tab').onclick = async () => {
    const b = $('#tab'); b.disabled = true; b.textContent = '📄 ' + OFOI18N.t('readTab');
    await openSidebar();                      // user gesture first
    const info = await OFO.grabActiveTab();
    await OFO.ext.storage.local.set({ __pending: { goal: OFO.tabGoal(info), autoRun: false, ts: Date.now() } });
    window.close();
  };
  $('#goal').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); run(); } });
  $('#open').onclick = async () => { await openSidebar(); window.close(); };
  $('#full').onclick = () => { OFO.ext.tabs.create({ url: OFO.ext.runtime.getURL('panel/panel.html') }); window.close(); };
  $('#opts').onclick = () => { OFO.ext.runtime.openOptionsPage(); window.close(); };

  (async () => { await OFOI18N.apply(document); base = await OFO.getBaseUrl(); $('#goal').focus(); refresh(); })();
})();
