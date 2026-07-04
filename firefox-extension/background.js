/* background.js — the extension's "superpowers" glue (loads after lib/api.js).
 *
 *  - Right-click context menus that turn the selection / current page / current
 *    tab into a goal for the AI team and open the sidebar to act on it.
 *  - A toolbar badge that reflects whether the local backend is reachable.
 *
 * It never talks to providers itself; it only pre-fills a goal and pings the
 * local backend. The actual run streams in the sidebar panel. */
const ext = OFO.ext;

// --------------------------------------------------------------------------- //
// Context menus
// --------------------------------------------------------------------------- //
function buildMenus() {
  ext.contextMenus.removeAll(() => {
    ext.contextMenus.create({ id: 'ofo-parent', title: '🤖 AI Orchestrator', contexts: ['selection', 'page'] });
    ext.contextMenus.create({ id: 'ofo-ask-selection', parentId: 'ofo-parent', title: 'Über Auswahl fragen', contexts: ['selection'] });
    ext.contextMenus.create({ id: 'ofo-search-selection', parentId: 'ofo-parent', title: 'Websuche zur Auswahl', contexts: ['selection'] });
    ext.contextMenus.create({ id: 'ofo-analyze-tab', parentId: 'ofo-parent', title: 'Aktuellen Tab analysieren', contexts: ['page', 'selection'] });
    ext.contextMenus.create({ id: 'ofo-summarize-page', parentId: 'ofo-parent', title: 'Diese Seite zusammenfassen', contexts: ['page'] });
    ext.contextMenus.create({ id: 'ofo-open', parentId: 'ofo-parent', title: 'Sidebar öffnen', contexts: ['page', 'selection'] });
  });
}
ext.runtime.onInstalled.addListener(buildMenus);
if (ext.runtime.onStartup) ext.runtime.onStartup.addListener(buildMenus);

async function openSidebar() { try { await ext.sidebarAction.open(); } catch (_) {} }

// Grab the visible text of a tab (on-demand, only when the user asks).
async function grabPageText(tabId) {
  try {
    const res = await ext.scripting.executeScript({
      target: { tabId },
      func: () => (document.body ? document.body.innerText : '').slice(0, 10000)
    });
    return (res && res[0] && res[0].result) ? res[0].result : '';
  } catch (_) { return ''; }
}

// Pre-fill the composer; the panel applies this on load or via storage.onChanged.
// autoRun stays false on purpose — the agent can touch files/shell, so the user
// reviews the goal and presses Run.
async function queueGoal(goal) {
  try { await ext.storage.local.set({ __pending: { goal, autoRun: false, ts: Date.now() } }); } catch (_) {}
}

ext.contextMenus.onClicked.addListener((info, tab) => {
  openSidebar();                 // call first (sync) to satisfy the user-gesture rule
  handleClick(info, tab);
});

async function handleClick(info, tab) {
  const url = (tab && tab.url) || '';
  if (info.menuItemId === 'ofo-open') return;

  let goal = '';
  if (info.menuItemId === 'ofo-ask-selection') {
    const sel = (info.selectionText || '').slice(0, 10000);
    goal = 'Zu diesem markierten Text von ' + url + ':\n\n"""\n' + sel + '\n"""\n\n';
  } else if (info.menuItemId === 'ofo-search-selection') {
    const sel = (info.selectionText || '').slice(0, 10000);
    goal = 'Recherchiere im Web zu diesem markierten Thema. Nutze bei Bedarf consult_models für die Suchstrategie, dann web_search, web_extract und falls sinnvoll web_crawl. Fasse die wichtigsten belastbaren Quellen mit URLs zusammen.\n\nThema:\n"""\n' + sel + '\n"""';
  } else if (info.menuItemId === 'ofo-summarize-page') {
    const text = await grabPageText(tab && tab.id);
    goal = 'Fasse den Inhalt dieser Seite verständlich zusammen.\nQuelle: ' + url + '\n\n"""\n' + text + '\n"""';
  } else if (info.menuItemId === 'ofo-analyze-tab') {
    const text = await grabPageText(tab && tab.id);
    goal = OFO.tabGoal({ url: url, title: (tab && tab.title) || '', text: text });
  } else {
    return;
  }
  await queueGoal(goal);
}

// --------------------------------------------------------------------------- //
// Toolbar badge: backend reachable?  (clean when online, "!" when down)
// --------------------------------------------------------------------------- //
async function updateBadge() {
  const ok = await OFO.ping(undefined, 2000);
  try {
    if (ok) {
      ext.action.setBadgeText({ text: '' });
      ext.action.setTitle({ title: 'AI Orchestrator — Backend online' });
    } else {
      ext.action.setBadgeBackgroundColor({ color: '#ff6b6b' });
      ext.action.setBadgeText({ text: '!' });
      ext.action.setTitle({ title: 'AI Orchestrator — Backend offline (ofo --web starten)' });
    }
  } catch (_) {}
}
updateBadge();
if (ext.alarms) {
  ext.alarms.create('ofo-ping', { periodInMinutes: 0.5 });
  ext.alarms.onAlarm.addListener(a => { if (a.name === 'ofo-ping') updateBadge(); });
}
