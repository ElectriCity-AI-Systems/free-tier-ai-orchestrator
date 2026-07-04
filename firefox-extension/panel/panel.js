/* panel.js — drives the docked sidebar / full-tab UI. Logic ported from the
 * web app (orchestrator/web.py) and pointed at a configurable backend base URL
 * via the shared OFO client. Adds: connection/offline handling, a collapsible
 * stats drawer for narrow widths, goal pre-fill from the context menu, and a
 * "open in full tab" button. */
(() => {
  const $ = s => document.querySelector(s);
  const TL = () => $('#timeline');

  let base = OFO.DEFAULT_BASE;
  let es = null;
  let running = false, started = 0, autoApprove = false;
  let online = null;          // null = unknown, then true/false
  let reconnectDelay = 1000;
  let reconnectTimer = null;

  // ---- run / usage / approval state ------------------------------------- //
  function setRunning(on) {
    running = on;
    $('#send').disabled = on;
    $('#statedot').className = 'dot' + (on ? ' live' : '');
    $('#statetxt').textContent = on ? OFOI18N.t('working') : OFOI18N.t('idle');
    if (on) started = Date.now(); else loadModels();
  }

  function updUsage(ev) {
    $('#u-req').textContent = ev.requests;
    $('#u-cache').textContent = ev.cache_hits;
    $('#u-time').textContent = ev.elapsed + 's';
    const u = [...new Set((ev.models || []).map(m => m.replace('cache:', '')))];
    $('#u-models').textContent = u.length ? u.length : '—';
    $('#u-toks').textContent = ev.tok_s ? (ev.tok_s + ' tok/s') : OFOI18N.t('usageUnavailable');
    $('#u-save').textContent = '~$' + Number(ev.saved_usd || 0).toFixed(4) + ' est.';
    $('#u-adv').textContent = ev.advisor_escalations || 0;
  }

  function showApproval(ev) {
    $('#approve-det').textContent = ev.summary;
    $('#overlay').classList.add('show');
    const done = ok => {
      $('#overlay').classList.remove('show');
      OFO.apiPost('/api/approve', { id: ev.id, approve: ok }, base).catch(() => {});
    };
    $('#approve').onclick = () => done(true);
    $('#deny').onclick = () => done(false);
  }

  const EH = {
    run_start: () => { TL().querySelectorAll('.item,.obs,.note,.finish').forEach(n => n.remove()); setRunning(true); },
    step: ev => Render.addStep(TL(), ev),
    preview: ev => Render.addPreview(TL(), ev),
    observation: ev => Render.addObs(TL(), ev),
    note: ev => Render.addNote(TL(), ev),
    finish: ev => Render.addFinish(TL(), ev),
    usage: updUsage,
    advisor: ev => { $('#u-adv').textContent = String((parseInt($('#u-adv').textContent, 10) || 0) + 1); Render.addNote(TL(), { level: 'note', text: OFOI18N.t('freeAdvisor') + ': ' + (ev.model || '') }); },
    approval: showApproval,
    done: () => setRunning(false),
    approval_done: () => $('#overlay').classList.remove('show'),
    browser_action: ev => runBrowserAction(ev)
  };
  function handle(ev) { setOnline(true); (EH[ev.type] || (() => {}))(ev); }

  // ---- browser control: execute the commands the agent sends over SSE --- //
  function sleep(ms) { return new Promise(r => setTimeout(r, ms)); }

  async function runBrowserAction(ev) {
    let claimed = false;
    try { const c = await OFO.apiPost('/api/browser_claim', { id: ev.id }, base); claimed = !!(c && c.ok); }
    catch (_) { return; }
    if (!claimed) return;                       // another panel is handling it
    let result;
    try { result = await execBrowser(ev.command || {}); }
    catch (e) { result = { ok: false, output: 'browser error: ' + ((e && e.message) || e) }; }
    if (result && result.ok === false && /permission/i.test(String(result.output || ''))) {
      $('#perm').classList.remove('hidden');   // surface the enable button on a permission error
      result = { ok: false, output: 'host access not granted yet — a "Browser-Steuerung aktivieren" button is now shown in the sidebar; ask the user to click it to allow website access, then retry this action.' };
    }
    try { await OFO.apiPost('/api/browser_result', { id: ev.id, result }, base); } catch (_) {}
  }

  async function resolveTabId(cmd) {
    if (cmd.tabId != null) return cmd.tabId;
    const tabs = await OFO.ext.tabs.query({ active: true, currentWindow: true });
    return (tabs && tabs[0]) ? tabs[0].id : null;
  }

  async function execOnTab(tabId, func, args, world) {
    const opts = { target: { tabId }, func, args: args || [] };
    if (world) opts.world = world;
    const res = await OFO.ext.scripting.executeScript(opts);
    return (res && res[0]) ? res[0].result : undefined;
  }

  // Poll until a selector exists (handles SPA hydration / reloads), up to timeout.
  async function waitSelector(tabId, selector, timeout) {
    const deadline = Date.now() + (timeout || 0);
    for (;;) {
      const found = await execOnTab(tabId, (sel) => !!(sel && document.querySelector(sel)), [selector]);
      if (found) return true;
      if (Date.now() >= deadline) return false;
      await sleep(250);
    }
  }

  function waitForLoad(tabId, timeout) {
    return new Promise(resolve => {
      let done = false;
      const finish = () => { if (done) return; done = true; try { OFO.ext.tabs.onUpdated.removeListener(onUpd); } catch (_) {} resolve(); };
      const onUpd = (id, info) => { if (id === tabId && info.status === 'complete') finish(); };
      try { OFO.ext.tabs.onUpdated.addListener(onUpd); } catch (_) {}
      OFO.ext.tabs.get(tabId).then(t => { if (t && t.status === 'complete') finish(); }).catch(() => {});
      setTimeout(finish, timeout || 30000);
    });
  }

  function clampInt(v, lo, hi, fallback) {
    const n = parseInt(v, 10);
    if (!Number.isFinite(n)) return fallback;
    return Math.max(lo, Math.min(hi, n));
  }

  function searchUrl(engine, query) {
    const q = encodeURIComponent(query || '');
    if (engine === 'google') return 'https://www.google.com/search?q=' + q;
    if (engine === 'bing') return 'https://www.bing.com/search?q=' + q;
    return 'https://duckduckgo.com/?q=' + q;
  }

  function httpUrl(raw) {
    const s = String(raw || '').trim();
    if (!s) return '';
    return /^https?:\/\//i.test(s) ? s : 'https://' + s;
  }

  async function navigateForTool(tabId, cmd, url) {
    let id = tabId;
    url = httpUrl(url);
    if (cmd.newtab) {
      const t = await OFO.ext.tabs.create({ url, active: true });
      id = t.id;
    } else {
      await OFO.ext.tabs.update(tabId, { url });
    }
    await waitForLoad(id, 30000);
    await sleep(500);
    return id;
  }

  async function pageSnapshot(tabId, maxChars, maxLinks) {
    return execOnTab(tabId, (chars, linksLimit) => {
      const clean = s => String(s || '').replace(/\s+/g, ' ').trim();
      const abs = raw => {
        try {
          const u = new URL(raw, location.href);
          if (!/^https?:$/.test(u.protocol)) return '';
          u.hash = '';
          return u.href;
        } catch (_) { return ''; }
      };
      const links = [];
      const seen = new Set();
      for (const a of [...document.querySelectorAll('a[href]')]) {
        const href = abs(a.getAttribute('href'));
        if (!href || seen.has(href)) continue;
        seen.add(href);
        links.push({ text: clean(a.innerText || a.getAttribute('aria-label') || a.title).slice(0, 160), href });
        if (links.length >= linksLimit) break;
      }
      return {
        title: document.title || '',
        url: location.href,
        text: (document.body ? document.body.innerText : '').slice(0, chars),
        links
      };
    }, [maxChars || 12000, maxLinks || 120]);
  }

  function tabTerms(query) {
    return String(query || '').toLowerCase().split(/\s+/).map(s => s.trim()).filter(Boolean);
  }

  function tabScore(tab, terms) {
    if (!terms.length) return 1;
    const hay = String((tab.title || '') + ' ' + (tab.url || '')).toLowerCase();
    let score = tab.active ? 2 : 0;
    for (const term of terms) {
      if (hay.includes(term)) score += 3;
      if (String(tab.title || '').toLowerCase().includes(term)) score += 2;
    }
    return score;
  }

  function tabPayload(tab) {
    return {
      id: tab.id,
      url: tab.url,
      title: tab.title,
      active: !!tab.active,
      windowId: tab.windowId,
      status: tab.status
    };
  }

  async function execBrowser(cmd) {
    const op = cmd.op;
    if (op === 'tabs') {
      const tabs = await OFO.ext.tabs.query({});
      const terms = tabTerms(cmd.query || '');
      const limit = clampInt(cmd.limit, 1, 200, 30);
      let rows = tabs.map(t => Object.assign({ score: tabScore(t, terms) }, tabPayload(t)));
      if (terms.length) rows = rows.filter(t => t.score > (t.active ? 2 : 0));
      rows.sort((a, b) => {
        if (cmd.active_first !== false && a.active !== b.active) return a.active ? -1 : 1;
        return (b.score || 0) - (a.score || 0);
      });
      rows = rows.slice(0, limit).map(({ score, ...rest }) => rest);
      return { ok: true, output: { query: cmd.query || '', count: rows.length, tabs: rows } };
    }
    if (op === 'find_tab') {
      const query = String(cmd.query || '').trim();
      if (!query) return { ok: false, output: 'missing tab query' };
      const terms = tabTerms(query);
      const limit = clampInt(cmd.limit, 1, 50, 10);
      const tabs = await OFO.ext.tabs.query({});
      const matches = tabs
        .map(t => Object.assign({ score: tabScore(t, terms) }, tabPayload(t)))
        .filter(t => t.score > (t.active ? 2 : 0))
        .sort((a, b) => (b.score || 0) - (a.score || 0))
        .slice(0, limit);
      if (!matches.length) return { ok: true, output: { query, found: false, matches: [] } };
      const best = matches[0];
      if (cmd.activate) {
        try { await OFO.ext.tabs.update(best.id, { active: true }); } catch (_) {}
        try { if (OFO.ext.windows) await OFO.ext.windows.update(best.windowId, { focused: true }); } catch (_) {}
      }
      return { ok: true, output: { query, found: true, tab: best, matches } };
    }
    const tabId = await resolveTabId(cmd);
    if (tabId == null) return { ok: false, output: 'no active tab to operate' };

    if (op === 'read') {
      const out = await execOnTab(tabId, (what) => {
        const o = { title: document.title, url: location.href };
        if (what === 'html') o.html = document.documentElement.outerHTML.slice(0, 100000);
        else if (what === 'links') o.links = [...document.querySelectorAll('a[href]')].slice(0, 400).map(a => ({ text: (a.innerText || '').trim().slice(0, 120), href: a.href }));
        else if (what !== 'title') o.text = (document.body ? document.body.innerText : '').slice(0, 20000);
        return o;
      }, [cmd.what || 'text']);
      return { ok: true, output: out };
    }
    if (op === 'search') {
      const query = String(cmd.query || '').trim();
      if (!query) return { ok: false, output: 'missing search query' };
      const engine = String(cmd.engine || 'duckduckgo').toLowerCase();
      const limit = clampInt(cmd.limit, 1, 20, 8);
      const id = await navigateForTool(tabId, cmd, searchUrl(engine, query));
      const out = await execOnTab(id, (q, eng, lim) => {
        const clean = s => String(s || '').replace(/\s+/g, ' ').trim();
        const unpack = href => {
          try {
            const u = new URL(href, location.href);
            const host = u.hostname.replace(/^www\./, '');
            const redirected = u.searchParams.get('q') || u.searchParams.get('uddg');
            if ((host.includes('google.') || host.includes('duckduckgo.')) && redirected) {
              return decodeURIComponent(redirected);
            }
            if (!/^https?:$/.test(u.protocol)) return '';
            u.hash = '';
            return u.href;
          } catch (_) { return ''; }
        };
        const noisy = href => {
          try {
            const u = new URL(href);
            const h = u.hostname.replace(/^www\./, '');
            if (h.includes('google.') && (u.pathname === '/search' || u.pathname === '/preferences')) return true;
            if (h.includes('duckduckgo.') && (u.pathname === '/' || u.pathname.startsWith('/settings'))) return true;
            if (h.includes('bing.') && (u.pathname === '/search' || u.pathname.startsWith('/ck/'))) return true;
            return ['accounts.google.com', 'support.google.com', 'policies.google.com'].includes(h);
          } catch (_) { return true; }
        };
        const results = [];
        const seen = new Set();
        for (const a of [...document.querySelectorAll('a[href]')]) {
          const href = unpack(a.href);
          const title = clean(a.innerText || a.getAttribute('aria-label') || a.title);
          if (!href || !title || noisy(href) || seen.has(href)) continue;
          seen.add(href);
          const box = a.closest('article,.result,.g,li.b_algo,div') || a.parentElement;
          const snippet = clean(box ? box.innerText : '').slice(0, 420);
          results.push({ title: title.slice(0, 180), url: href, snippet });
          if (results.length >= lim) break;
        }
        const payload = { query: q, engine: eng, search_url: location.href, results };
        if (!results.length) payload.page_text = (document.body ? document.body.innerText : '').slice(0, 2000);
        return payload;
      }, [query, engine, limit]);
      return { ok: true, output: Object.assign({ tabId: id }, out || {}) };
    }
    if (op === 'extract') {
      let id = tabId;
      if (cmd.url) id = await navigateForTool(tabId, cmd, String(cmd.url));
      const maxChars = clampInt(cmd.max_chars, 1000, 100000, 30000);
      const out = await execOnTab(id, (what, selector, selectors, chars) => {
        const clean = s => String(s || '').replace(/\s+/g, ' ').trim();
        const readEl = el => ({
          text: clean(el.innerText || el.textContent).slice(0, chars),
          href: el.href || null,
          html: what === 'html' ? String(el.outerHTML || '').slice(0, chars) : undefined
        });
        const payload = { title: document.title || '', url: location.href };
        if (selector) {
          payload.selected = [...document.querySelectorAll(selector)].slice(0, 100).map(readEl);
        }
        if (selectors && typeof selectors === 'object' && !Array.isArray(selectors)) {
          payload.fields = {};
          for (const [name, sel] of Object.entries(selectors)) {
            payload.fields[name] = [...document.querySelectorAll(String(sel))].slice(0, 50).map(readEl);
          }
        }
        if (what === 'html') payload.html = document.documentElement.outerHTML.slice(0, chars);
        else if (what === 'links') payload.links = [...document.querySelectorAll('a[href]')].slice(0, 500).map(a => ({ text: clean(a.innerText || a.title).slice(0, 160), href: a.href }));
        else if (what !== 'title') payload.text = (document.body ? document.body.innerText : '').slice(0, chars);
        return payload;
      }, [cmd.what || 'text', cmd.selector || '', cmd.selectors || null, maxChars]);
      return { ok: true, output: Object.assign({ tabId: id }, out || {}) };
    }
    if (op === 'crawl') {
      const maxPages = clampInt(cmd.max_pages, 1, 20, 5);
      const depthLimit = clampInt(cmd.depth, 0, 3, 1);
      const maxChars = clampInt(cmd.max_chars, 1000, 50000, 12000);
      const delay = clampInt(cmd.delay_ms, 0, 5000, 600);
      let seeds = Array.isArray(cmd.urls) ? cmd.urls.map(String).filter(Boolean) : [];
      if (!seeds.length) {
        try {
          const t = await OFO.ext.tabs.get(tabId);
          if (t && t.url) seeds = [t.url];
        } catch (_) {}
      }
      if (!seeds.length) return { ok: false, output: 'web_crawl needs a url/urls or an active page' };

      const norm = raw => {
        try {
          const u = new URL(httpUrl(raw));
          if (!/^https?:$/.test(u.protocol)) return '';
          u.hash = '';
          return u.href;
        } catch (_) { return ''; }
      };
      const sameDomain = cmd.same_domain !== false;
      const seedOrigins = new Set(seeds.map(norm).filter(Boolean).map(u => new URL(u).origin));
      const queue = seeds.map(u => ({ url: norm(u), depth: 0 })).filter(x => x.url);
      const queued = new Set(queue.map(x => x.url));
      const visited = new Set();
      const pages = [];
      let id = tabId;

      if (cmd.newtab && queue[0]) {
        const t = await OFO.ext.tabs.create({ url: queue[0].url, active: true });
        id = t.id;
      }

      while (queue.length && pages.length < maxPages) {
        const item = queue.shift();
        if (!item || visited.has(item.url)) continue;
        queued.delete(item.url);
        await OFO.ext.tabs.update(id, { url: item.url });
        await waitForLoad(id, 30000);
        await sleep(delay);
        const snap = await pageSnapshot(id, maxChars, 160);
        const current = norm((snap && snap.url) || item.url) || item.url;
        visited.add(current);
        const page = {
          url: current,
          title: (snap && snap.title) || '',
          depth: item.depth,
          text: (snap && snap.text) || '',
          links: ((snap && snap.links) || []).slice(0, 40)
        };
        pages.push(page);
        if (item.depth >= depthLimit) continue;
        for (const link of (snap && snap.links) || []) {
          const href = norm(link.href);
          if (!href || visited.has(href) || queued.has(href)) continue;
          if (sameDomain && !seedOrigins.has(new URL(href).origin)) continue;
          queue.push({ url: href, depth: item.depth + 1 });
          queued.add(href);
          if (queue.length > maxPages * 12) break;
        }
      }
      return { ok: true, output: { seeds, pages_crawled: pages.length, pages, queued_remaining: queue.slice(0, 20).map(x => x.url) } };
    }
    if (op === 'open') {
      let id = tabId;
      if (cmd.newtab) { const t = await OFO.ext.tabs.create({ url: cmd.url, active: true }); id = t.id; }
      else { await OFO.ext.tabs.update(tabId, { url: cmd.url }); }
      await waitForLoad(id, 30000);
      await sleep(400);
      const out = await execOnTab(id, () => ({ title: document.title, url: location.href, text: (document.body ? document.body.innerText : '').slice(0, 20000) }), []);
      return { ok: true, output: Object.assign({ tabId: id }, out || {}) };
    }
    if (op === 'fill') {
      await waitSelector(tabId, cmd.selector, 5000);
      const out = await execOnTab(tabId, (sel, val) => {
        const el = document.querySelector(sel);
        if (!el) return { found: false };
        el.focus(); el.value = val;
        el.dispatchEvent(new Event('input', { bubbles: true }));
        el.dispatchEvent(new Event('change', { bubbles: true }));
        return { found: true, value: el.value };
      }, [cmd.selector, cmd.value || '']);
      return { ok: !!(out && out.found), output: (out && out.found) ? ('filled ' + cmd.selector) : ('selector not found after 5s: ' + cmd.selector + ' (page may be reloading or CAPTCHA-protected)') };
    }
    if (op === 'click') {
      await waitSelector(tabId, cmd.selector, 5000);
      const out = await execOnTab(tabId, (sel) => {
        const el = document.querySelector(sel);
        if (!el) return { found: false };
        el.click();
        return { found: true };
      }, [cmd.selector]);
      return { ok: !!(out && out.found), output: (out && out.found) ? ('clicked ' + cmd.selector) : ('selector not found after 5s: ' + cmd.selector + ' (page may be reloading or CAPTCHA-protected)') };
    }
    if (op === 'wait') {
      const deadline = Date.now() + (cmd.timeout_ms || 8000);
      while (Date.now() < deadline) {
        const found = await execOnTab(tabId, (sel) => !!(sel && document.querySelector(sel)), [cmd.selector]);
        if (found) return { ok: true, output: 'found ' + cmd.selector };
        await sleep(300);
      }
      return { ok: false, output: 'timeout waiting for ' + cmd.selector };
    }
    if (op === 'eval') {
      try {
        const out = await execOnTab(tabId, (code) => {
          // Support BOTH a bare expression ("document.title") and code that uses
          // `return`. Runs in the page's MAIN world (real page context).
          // eslint-disable-next-line no-eval
          return /\breturn\b/.test(code) ? (0, eval)('(function(){\n' + code + '\n})()') : (0, eval)(code);
        }, [cmd.code], 'MAIN');
        return { ok: true, output: out === undefined ? null : out };
      } catch (e) {
        const msg = (e && e.message) || String(e);
        const hint = /clon/i.test(msg) ? ' — return plain data (strings/numbers/arrays/objects), not DOM nodes' : '';
        return { ok: false, output: 'eval failed: ' + msg + hint };
      }
    }
    if (op === 'pause') {
      // Human-in-the-loop: show a Continue button and wait for the user (e.g. to
      // solve a CAPTCHA). We never auto-solve CAPTCHAs.
      return await new Promise(resolve => {
        const wrap = Render.el('div', 'item');
        const box = Render.el('div', 'finish');
        box.style.border = '1px solid rgba(247,185,85,.5)';
        box.style.background = 'linear-gradient(135deg,rgba(247,185,85,.16),rgba(110,168,254,.08))';
        box.appendChild(Render.el('div', 't', '⏸ ' + Render.esc(cmd.message || 'Aktion im Tab erforderlich')));
        const b = document.createElement('button');
        b.className = 'btn ok'; b.style.marginTop = '10px';
        b.textContent = cmd.button || 'Weiter ▸';
        box.appendChild(b);
        wrap.appendChild(box); TL().appendChild(wrap); Render.autoscroll(TL());
        b.onclick = () => { b.disabled = true; b.textContent = '✓ weiter'; resolve({ ok: true, output: 'user continued' }); };
      });
    }
    return { ok: false, output: 'unknown browser op: ' + op };
  }

  // ---- compose / send --------------------------------------------------- //
  function autoresize() { const g = $('#goal'); g.style.height = 'auto'; g.style.height = Math.min(g.scrollHeight, 160) + 'px'; }

  function send() {
    const g = $('#goal').value.trim();
    if (!g || running) return;
    $('#goal').value = ''; autoresize();
    OFO.apiPost('/api/run', { goal: g }, base)
      .then(d => { if (!d.ok && !d.busy) Render.addNote(TL(), { level: 'warn', text: OFOI18N.t('couldNotStart') }); })
      .catch(() => { setOnline(false); Render.addNote(TL(), { level: 'error', text: OFOI18N.t('backendOffline') }); });
  }

  // Risk-based approval policy: auto-approve reads, gate writes/exec (default).
  // A model id / warning is never HTML — only class names are toggled here.
  let policy = { reads: true, writes: false, exec: false };
  function renderPolicy(p) {
    policy = Object.assign({ reads: true, writes: false, exec: false }, p || {});
    document.querySelectorAll('#pols .pol').forEach(el => {
      el.className = 'pol' + (policy[el.dataset.k] ? ' on' : '');
    });
  }

  // ---- models / stats sidebar ------------------------------------------- //
  async function loadModels() {
    let d;
    try { d = await OFO.apiGet('/api/models', base); }
    catch (_) { setOnline(false); return; }
    setOnline(true);

    $('#cwd').textContent = d.cwd;
    $('#modelpill').textContent = d.count + ' models · ' + Object.keys(d.providers).length + ' providers';
    renderPolicy(d.approval_policy || {});

    const P = $('#providers'); P.innerHTML = '';
    Object.entries(d.providers).sort((a, b) => b[1] - a[1]).forEach(([k, v]) => {
      const r = Render.el('div', 'prov');
      r.appendChild(Render.el('span', 'pdot'));
      r.appendChild(Render.el('span', null, Render.esc(k)));
      const sp = Render.el('span', 'spacer'); r.appendChild(sp);
      r.appendChild(Render.el('span', 'meta', v + '')); P.appendChild(r);
    });

    const R = $('#routing'); R.innerHTML = '';
    Object.entries(d.routing).forEach(([role, ms]) => {
      const r = Render.el('div', 'route');
      r.appendChild(Render.el('span', 'role', role));
      r.appendChild(Render.el('span', 'm', Render.esc((ms[0] || '—')))); R.appendChild(r);
    });

    renderTeam(d.model_team || {});

    const L = $('#leaderboard'); L.innerHTML = '';
    if (!d.leaderboard.length) L.innerHTML = '<div class="meta">' + Render.esc(OFOI18N.t('noStats')) + '</div>';
    d.leaderboard.forEach(m => {
      const tot = m.ok + m.fail || 1;
      const row = Render.el('div', 'lb-row');
      row.appendChild(Render.el('div', 'mid', Render.esc(m.id)));
      row.appendChild(Render.el('div', 'meta', 'ok ' + m.ok + ' · fail ' + m.fail + (m.latency ? ' · ' + m.latency + 's' : '')));
      const b = Render.el('div', 'bar'); b.appendChild(Render.el('span', null, ''));
      b.firstChild.style.width = Math.round(m.ok / tot * 100) + '%';
      row.appendChild(b); L.appendChild(row);
    });
  }

  // Build the Top-10 free-model team card with DOM + textContent only (never
  // innerHTML for dynamic model data). Slow/demoted markers are derived from the
  // backend `warning` string — this is a read-only view of /api/model-team.
  function renderTeam(team) {
    const T = $('#team');
    T.textContent = '';
    const mk = (tag, cls, text) => {
      const e = document.createElement(tag);
      if (cls) e.className = cls;
      if (text != null) e.textContent = text;
      return e;
    };
    const members = team.members || team.selected_models || [];
    if (!members.length) {
      T.appendChild(mk('div', 'team-status', OFOI18N.t('noTeam')));
      return;
    }
    const isSlow = w => /slow|latenc|despite latency/i.test(w || '');
    const latOf = reason => {
      const m = /(\d+(?:\.\d+)?)s(?![a-z])/i.exec(reason || '');
      return m ? m[1] + 's' : '';
    };

    // Header: free-only status + advisor policy at the top.
    T.appendChild(mk('div', 'team-status',
      (team.degraded ? OFOI18N.t('degradedTeam') : OFOI18N.t('activeTeam')) +
      ' · ' + (team.healthy_free || 0) + '/' + (team.size || members.length) + ' healthy · ' +
      OFOI18N.t('freeOnlyActive') + ': ' + (team.free_only_active ? 'on' : 'off')));
    const policy = team.advisor_policy_note || team.advisor_mode;
    if (policy) T.appendChild(mk('div', 'team-sub', OFOI18N.t('advisorPolicy') + ': ' + policy));
    const slowCount = members.filter(m => isSlow(m.warning)).length;
    if (slowCount) T.appendChild(mk('div', 'team-sub', slowCount + ' · ' + OFOI18N.t('slow')));

    members.slice(0, 10).forEach((m, i) => {
      const row = mk('div', 'team-row');
      const top = mk('div', 'team-toprow');
      top.appendChild(mk('span', 'role', (i + 1) + '. ' + (m.role || '')));
      const w = m.warning || '';
      if (w) {
        let cls = 'team-badge warn', label;
        if (/acceptable for fallback|deep-review/i.test(w)) { cls = 'team-badge soft'; label = OFOI18N.t('slowFallbackOk'); }
        else if (/demoted/i.test(w)) label = OFOI18N.t('demotedLatency');
        else if (isSlow(w)) label = '⚠ ' + OFOI18N.t('slow');
        else label = w;
        const badge = mk('span', cls, label);
        badge.title = w;   // full backend reason on hover (title is text, not HTML)
        top.appendChild(badge);
      }
      row.appendChild(top);

      const tierTxt = m.classification_tier
        ? (OFOI18N.t('classificationTier') + ' ' + m.classification_tier +
           (m.free_classification ? ' (' + m.free_classification + ')' : '')) : '';
      const lat = latOf(m.reason);
      const parts = [m.model || '', m.provider || ''];
      if (tierTxt) parts.push(tierTxt);
      if (m.score != null) parts.push('score ' + m.score);
      if (lat) parts.push(lat);
      row.appendChild(mk('div', 'm', parts.join(' · ')));
      if (m.reason) row.appendChild(mk('div', 'team-reason', OFOI18N.t('reasonSelected') + ': ' + m.reason));
      const fb = (m.fallback_order || m.fallbacks || []).slice(0, 2);
      if (fb.length) row.appendChild(mk('div', 'team-fallback', OFOI18N.t('fallbackOrder') + ': ' + fb.join(', ')));
      T.appendChild(row);
    });
  }

  // ---- connection banner ------------------------------------------------ //
  function setOnline(v) {
    if (online === v) return;
    online = v;
    const c = $('#conn');
    if (v) { c.classList.add('hidden'); c.innerHTML = ''; return; }
    c.classList.remove('hidden');
    c.innerHTML = '<b>' + Render.esc(OFOI18N.t('backendOfflineLong')) + '</b><br><code>ofo --web</code> (<code>' + Render.esc(base) + '</code>).';
    const btn = document.createElement('button');
    btn.className = 'reconnect'; btn.textContent = OFOI18N.t('reconnect');
    btn.onclick = reconnect;
    c.appendChild(document.createElement('br'));
    c.appendChild(btn);
  }

  function reconnect() {
    if (es) { try { es.close(); } catch (_) {} }
    if (reconnectTimer) { clearTimeout(reconnectTimer); reconnectTimer = null; }
    reconnectDelay = 1000;
    loadModels();
    connectEvents();
  }

  function connectEvents() {
    if (es) { try { es.close(); } catch (_) {} }
    es = OFO.openEvents(base, ev => {
      reconnectDelay = 1000;
      handle(ev);
    }, () => {
      setOnline(false);
      if (reconnectTimer) return;
      reconnectTimer = setTimeout(() => {
        reconnectTimer = null;
        reconnectDelay = Math.min(reconnectDelay * 2, 30000);
        connectEvents();
      }, reconnectDelay);
    });
  }

  // Operating web tabs needs host access, which MV3 grants on demand (not at
  // install). Offer a one-click enable instead of failing mid-run.
  async function checkPerm() {
    try {
      const has = await OFO.ext.permissions.contains({ origins: ['*://*/*'] });
      $('#perm').classList.toggle('hidden', !!has);
    } catch (_) { $('#perm').classList.add('hidden'); }
  }
  async function requestPerm() {
    try {
      const granted = await OFO.ext.permissions.request({ origins: ['*://*/*'] });
      $('#perm').classList.toggle('hidden', !!granted);
      if (!granted) Render.addNote(TL(), { level: 'warn', text: 'Website access not granted.' });
    } catch (e) {
      Render.addNote(TL(), { level: 'error', text: 'Permission request failed: ' + ((e && e.message) || e) });
    }
  }

  // ---- context-menu pre-fill (via storage) ------------------------------ //
  function applyPending(p) {
    if (!p || !p.goal) return;
    OFO.ext.storage.local.remove('__pending').catch(() => {});
    $('#goal').value = p.goal; autoresize(); $('#goal').focus();
    if (p.autoRun) send();
  }

  // ---- wiring ----------------------------------------------------------- //
  function bindUI() {
    $('#send').onclick = send;
    $('#goal').addEventListener('keydown', e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); send(); } });
    $('#goal').addEventListener('input', autoresize);
    document.querySelectorAll('#pols .pol').forEach(el => {
      el.onclick = () => {
        policy[el.dataset.k] = !policy[el.dataset.k];
        renderPolicy(policy);
        OFO.apiPost('/api/auto', { policy }, base).catch(() => {});
      };
    });
    $('#statsbtn').onclick = () => $('#aside').classList.toggle('open');
    $('#permbtn').onclick = requestPerm;
    if (OFO.ext.permissions && OFO.ext.permissions.onAdded) OFO.ext.permissions.onAdded.addListener(checkPerm);
    if (OFO.ext.permissions && OFO.ext.permissions.onRemoved) OFO.ext.permissions.onRemoved.addListener(checkPerm);
    $('#expandbtn').onclick = () => OFO.ext.tabs.create({ url: OFO.ext.runtime.getURL('panel/panel.html') });
    $('#tabbtn').onclick = async () => {
      const b = $('#tabbtn'); const label = b.textContent; b.disabled = true; b.textContent = '📄 ' + OFOI18N.t('readTab');
      try {
        const info = await OFO.grabActiveTab();
        $('#goal').value = OFO.tabGoal(info); autoresize(); $('#goal').focus();
      } finally { b.disabled = false; b.textContent = label; }
    };

    const CHIPS = OFOI18N.current() === 'de'
      ? ['Fasse alle Dateien in diesem Ordner zusammen', 'Schreibe ein Python-Skript zum Umbenennen nach Datum', 'Erstelle eine README für dieses Projekt', 'Erkläre diesen Code einfach']
      : ['Summarise every file in this folder', 'Write a Python script that renames files by date', 'Create a README for this project', 'Explain what the code here does, simply'];
    const C = $('#chips');
    CHIPS.forEach(t => {
      const c = Render.el('div', 'chip', Render.esc(t));
      c.onclick = () => { $('#goal').value = t; $('#goal').focus(); autoresize(); };
      C.appendChild(c);
    });

    // live updates: context-menu goal arriving, or backend URL changed in options
    OFO.ext.storage.onChanged.addListener((ch, area) => {
      if (area !== 'local') return;
      if (ch.__pending && ch.__pending.newValue) applyPending(ch.__pending.newValue);
      if (ch.backendUrl && ch.backendUrl.newValue) { base = ch.backendUrl.newValue.replace(/\/+$/, ''); reconnect(); }
      if (ch.lang) { OFOI18N.apply(document).then(() => { setRunning(running); loadModels(); }); }
    });

    // elapsed-time ticker + idle reachability/stats refresh
    setInterval(() => { if (running) $('#u-time').textContent = ((Date.now() - started) / 1000).toFixed(1) + 's'; }, 200);
    setInterval(() => { if (!running) loadModels(); }, 5000);
  }

  async function init() {
    base = await OFO.getBaseUrl();
    await OFOI18N.apply(document);
    bindUI();
    try { const o = await OFO.ext.storage.local.get('__pending'); if (o && o.__pending) applyPending(o.__pending); } catch (_) {}
    reconnect();
    checkPerm();
  }

  init();
})();
