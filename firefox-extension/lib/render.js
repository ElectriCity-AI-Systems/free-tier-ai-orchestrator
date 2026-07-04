/* lib/render.js — timeline renderers, ported 1:1 from the web app's inline
 * JavaScript (orchestrator/web.py, INDEX_HTML). The only change vs. the
 * original is that each function takes the timeline element `TL` explicitly,
 * so the same code can drive the sidebar panel and a full tab.
 *
 * Exposes a global `Render`.
 */
const Render = (() => {
  const el = (t, c, h) => {
    const e = document.createElement(t);
    if (c) e.className = c;
    if (h != null) e.innerHTML = h;
    return e;
  };

  const ICON = {
    read_file: '📄', list_dir: '📁', write_file: '✏️', edit_file: '✏️',
    run_bash: '⚡', consult_models: '🧠', master_audio: '🎚️', finish: '✅',
    browser_tabs: '🗂️', browser_find_tab: '🔎', browser_read: '👁️', browser_open: '🌐', browser_fill: '⌨️',
    browser_click: '🖱️', browser_wait: '⏳', browser_eval: '🧩',
    web_search: '🔎', web_extract: '📰', web_crawl: '🕸️'
  };
  const CLS = {
    read_file: 'tb-read', list_dir: 'tb-read', write_file: 'tb-write',
    edit_file: 'tb-write', run_bash: 'tb-bash', consult_models: 'tb-think',
    master_audio: 'tb-audio', finish: 'tb-finish',
    browser_tabs: 'tb-web', browser_find_tab: 'tb-web', browser_read: 'tb-web', browser_open: 'tb-web', browser_fill: 'tb-web',
    browser_click: 'tb-web', browser_wait: 'tb-web', browser_eval: 'tb-web',
    web_search: 'tb-web', web_extract: 'tb-web', web_crawl: 'tb-web'
  };

  const esc = s => (s == null ? '' : String(s)).replace(/[&<>]/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;' }[c]));

  function argText(tool, a) {
    if (!a) return '';
    return a.command || a.prompt || a.path || a.summary || (() => {
      try { return JSON.stringify(a).slice(0, 180); } catch (e) { return ''; }
    })();
  }

  function autoscroll(TL) { TL.scrollTop = TL.scrollHeight; }
  function clearWelcome(TL) { const w = TL.querySelector('#welcome'); if (w) w.remove(); }

  function addStep(TL, ev) {
    clearWelcome(TL);
    const wrap = el('div', 'item');
    const s = el('div', 'step');
    const head = el('div', 'head');
    head.appendChild(el('span', 'num', esc(ev.step)));
    if (ev.model) head.appendChild(el('span', 'model', esc(ev.model)));
    s.appendChild(head);
    if (ev.thought) s.appendChild(el('div', 'thought', esc(ev.thought)));
    const tr = el('div', 'toolrow');
    tr.appendChild(el('span', 'tbadge ' + (CLS[ev.tool] || 'tb-read'), (ICON[ev.tool] || '🔧') + ' ' + esc(ev.tool)));
    const at = argText(ev.tool, ev.args);
    if (at) tr.appendChild(el('span', 'targ', esc(at)));
    s.appendChild(tr);
    wrap.appendChild(s);
    TL.appendChild(wrap);
    autoscroll(TL);
  }

  function addPreview(TL, ev) {
    clearWelcome(TL);
    const w = el('div', 'item');
    const p = el('div', 'preview');
    const pre = el('pre', null, esc((ev.title ? ev.title + '\n' : '') + ev.body));
    p.appendChild(pre);
    w.appendChild(p);
    TL.appendChild(w);
    autoscroll(TL);
  }

  function addObs(TL, ev) {
    const o = el('div', 'obs ' + (ev.ok ? 'ok' : 'err'),
      (ev.ok ? '✓ ' : '✗ ') + esc((ev.output || '').split('\n')[0].slice(0, 260)));
    TL.appendChild(o);
    autoscroll(TL);
  }

  function addNote(TL, ev) {
    const lv = ev.level === 'warn' ? 'warn' : ev.level === 'error' ? 'error' : '';
    TL.appendChild(el('div', 'note ' + lv, esc(ev.text)));
    autoscroll(TL);
  }

  function addFinish(TL, ev) {
    clearWelcome(TL);
    const f = el('div', 'finish');
    const done = (typeof OFOI18N !== 'undefined') ? OFOI18N.t('done') : 'Done';
    f.appendChild(el('div', 't', '✅ ' + done));
    f.appendChild(el('div', 'b', esc(ev.summary)));
    TL.appendChild(f);
    autoscroll(TL);
  }

  return { el, ICON, CLS, esc, argText, autoscroll, clearWelcome, addStep, addPreview, addObs, addNote, addFinish };
})();

if (typeof globalThis !== 'undefined') globalThis.Render = Render;
