/* lib/api.js — shared client for the local `ofo --web` backend.
 *
 * The Firefox extension is a *companion* to the running Python backend; it
 * never talks to AI providers directly and never holds API keys. Everything
 * goes through the small REST + SSE surface the backend already exposes
 * (see orchestrator/web.py): GET /api/models, GET /api/events,
 * POST /api/run, /api/approve, /api/auto.
 *
 * Loaded as a plain script (not a module) so it can be shared by the popup,
 * panel, options page and the background script. Exposes a global `OFO`.
 */
const OFO = (() => {
  const ext = (typeof browser !== 'undefined') ? browser : chrome;
  const DEFAULT_BASE = 'http://127.0.0.1:8765';
  const DEFAULT_TIMEOUT = 8000;

  async function getBaseUrl() {
    try {
      const o = await ext.storage.local.get('backendUrl');
      const u = (o && o.backendUrl) ? String(o.backendUrl) : DEFAULT_BASE;
      return u.replace(/\/+$/, '');
    } catch (_) {
      return DEFAULT_BASE;
    }
  }

  async function setBaseUrl(url) {
    const clean = String(url || '').trim().replace(/\/+$/, '') || DEFAULT_BASE;
    await ext.storage.local.set({ backendUrl: clean });
    return clean;
  }

  async function fetchWithTimeout(url, options, timeoutMs) {
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs || DEFAULT_TIMEOUT);
    try {
      return await fetch(url, Object.assign({}, options || {}, { signal: ctrl.signal }));
    } finally {
      clearTimeout(timer);
    }
  }

  async function apiGet(path, base, timeoutMs) {
    base = base || await getBaseUrl();
    const r = await fetchWithTimeout(base + path, { method: 'GET' }, timeoutMs);
    if (!r.ok) throw new Error('HTTP ' + r.status);
    return r.json();
  }

  async function apiPost(path, body, base, timeoutMs) {
    base = base || await getBaseUrl();
    const r = await fetchWithTimeout(base + path, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body || {})
    }, timeoutMs);
    if (!r.ok) throw new Error('HTTP ' + r.status);
    return r.json();
  }

  // Subscribe to the live event stream. Returns the EventSource so callers
  // can close it. onEvent receives parsed event objects.
  function openEvents(base, onEvent, onError) {
    const es = new EventSource(base + '/api/events');
    es.onmessage = e => { try { onEvent(JSON.parse(e.data)); } catch (_) { /* keep-alive ping */ } };
    if (onError) es.onerror = onError;
    return es;
  }

  // Lightweight reachability check — resolves to the models payload, or null.
  async function ping(base, timeoutMs) {
    base = base || await getBaseUrl();
    const ctrl = new AbortController();
    const timer = setTimeout(() => ctrl.abort(), timeoutMs || 2500);
    try {
      const r = await fetch(base + '/api/models', { signal: ctrl.signal });
      clearTimeout(timer);
      return r.ok ? await r.json() : null;
    } catch (_) {
      clearTimeout(timer);
      return null;
    }
  }

  async function modelTeam(base) {
    return apiGet('/api/model-team', base, 5000);
  }

  // Read the active tab: { url, title, text }. Reads page content only on demand.
  async function grabActiveTab(maxChars = 10000) {
    let tab;
    try { const tabs = await ext.tabs.query({ active: true, currentWindow: true }); tab = tabs && tabs[0]; }
    catch (_) {}
    if (!tab) return null;
    let text = '';
    try {
      const res = await ext.scripting.executeScript({
        target: { tabId: tab.id },
        func: () => (document.body ? document.body.innerText : '')
      });
      text = (res && res[0] && res[0].result) || '';
    } catch (_) { /* privileged page / no access */ }
    return { url: tab.url || '', title: tab.title || '', text: String(text).slice(0, maxChars) };
  }

  // Turn a tab snapshot into a goal the agent can analyse.
  function tabGoal(info, instruction) {
    const head = instruction || 'Analysiere den Inhalt dieses Browser-Tabs und gib eine strukturierte Einschätzung.';
    const body = (info && info.text) ? info.text : '(kein lesbarer Textinhalt — evtl. eine geschützte Seite)';
    return head + '\n\nTitel: ' + ((info && info.title) || '') + '\nURL: ' + ((info && info.url) || '') +
      '\n\n"""\n' + body + '\n"""';
  }

  return { ext, DEFAULT_BASE, getBaseUrl, setBaseUrl, apiGet, apiPost, openEvents, ping, modelTeam, grabActiveTab, tabGoal };
})();

if (typeof globalThis !== 'undefined') globalThis.OFO = OFO;
