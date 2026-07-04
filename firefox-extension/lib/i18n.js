/* Shared EN/DE UI strings for the Firefox companion. */
const OFOI18N = (() => {
  const ext = (typeof browser !== 'undefined') ? browser : chrome;
  const M = {
    en: {
      idle: 'idle',
      working: 'working...',
      backendCheck: 'checking backend...',
      backendOffline: 'Backend offline - run: ofo --web',
      backendOfflineLong: 'Backend unreachable.',
      reconnect: 'Reconnect',
      run: 'Run >',
      deny: 'Deny',
      approve: 'Approve',
      done: 'Done',
      approveAction: 'Approve this action?',
      liveUsage: 'Live usage',
      requests: 'Requests',
      cacheHits: 'Cache hits',
      elapsed: 'Elapsed',
      tokensSec: 'Tokens/sec',
      usageUnavailable: 'usage unavailable',
      estSavings: 'Est. savings',
      advisorEscalations: 'Advisor escalations',
      modelsUsed: 'Models used',
      providers: 'Providers',
      routing: 'Routing',
      leaderboard: 'Model leaderboard',
      modelTeam: 'Top-10 Free Model Team',
      slow: 'Slow',
      slowFallbackOk: 'slow — acceptable for fallback/deep-review',
      demotedLatency: 'Demoted due to latency',
      freeOnlyActive: 'Free-only active',
      advisorPolicy: 'Advisor policy',
      fallbackOrder: 'Fallback order',
      classificationTier: 'Classification tier',
      reasonSelected: 'Reason selected',
      teamWarnings: 'warnings',
      openForDetails: 'Open the sidebar for full team details',
      activeTeam: 'active free team',
      degradedTeam: 'degraded free team',
      currentModel: 'Current model',
      freeAdvisor: 'Free advisor',
      noTeam: 'No healthy free team available.',
      welcomeTitle: 'Tell the AI team what to do',
      welcomeBody: 'It plans, reads and writes files, runs commands and lets diverse free models collaborate in your backend working folder, with your approval.',
      goalPlaceholder: 'e.g. add a --json flag to cli.py and update the tests...',
      autoApprove: 'Auto-approve',
      autoOn: 'Auto-approve: ON',
      riskReads: 'reads',
      riskWrites: 'writes',
      riskExec: 'exec',
      currentTab: 'Current tab',
      readTab: 'Reading tab...',
      statsTitle: 'Show/hide stats',
      fullTab: 'Open in full tab',
      support: 'Support project',
      enableBrowser: 'Enable browser control.',
      enableBrowserBody: 'Allow website access once so the agent can open, fill and operate your tabs.',
      enable: 'Enable',
      noStats: 'No stats yet - run a task.',
      couldNotStart: 'could not start run',
      sidebar: 'Sidebar',
      fullView: 'Full view',
      askGoal: 'What should the AI team do? (Enter = send)',
      tabAnalyze: 'Analyze current tab',
      options: 'Options',
      backendBusy: 'Backend is already working.',
      startFailed: 'Could not start run - backend offline?',
      settingsTitle: 'AI Orchestrator - Options',
      settingsSub: 'This extension is a companion to the local ofo --web backend.',
      backendUrl: 'Backend URL',
      defaultHint: 'Default: http://127.0.0.1:8765. Start the backend in your project with ofo --web or ./run.sh --web.',
      save: 'Save',
      testConnection: 'Test connection',
      reset: 'Reset',
      language: 'Language',
      autoLanguage: 'Auto',
      saved: 'Saved:',
      testing: 'Testing...',
      connected: 'Connected',
      noAnswer: 'No response. Is the backend running? Start it with: ofo --web',
      resetDone: 'Reset to default.'
    },
    de: {
      idle: 'bereit',
      working: 'arbeitet...',
      backendCheck: 'prüfe Backend...',
      backendOffline: 'Backend offline - starte: ofo --web',
      backendOfflineLong: 'Backend nicht erreichbar.',
      reconnect: 'Erneut verbinden',
      run: 'Run >',
      deny: 'Ablehnen',
      approve: 'Freigeben',
      done: 'Fertig',
      approveAction: 'Diese Aktion freigeben?',
      liveUsage: 'Live-Nutzung',
      requests: 'Requests',
      cacheHits: 'Cache-Treffer',
      elapsed: 'Laufzeit',
      tokensSec: 'Tokens/Sek.',
      usageUnavailable: 'Nutzung unbekannt',
      estSavings: 'Gesch. Ersparnis',
      advisorEscalations: 'Advisor-Eskalationen',
      modelsUsed: 'Genutzte Modelle',
      providers: 'Provider',
      routing: 'Routing',
      leaderboard: 'Modell-Leaderboard',
      modelTeam: 'Top-10 freies Modellteam',
      slow: 'Langsam',
      slowFallbackOk: 'langsam — ok für Fallback/Deep-Review',
      demotedLatency: 'Wegen Latenz herabgestuft',
      freeOnlyActive: 'Nur-frei aktiv',
      advisorPolicy: 'Advisor-Richtlinie',
      fallbackOrder: 'Fallback-Reihenfolge',
      classificationTier: 'Klassifizierungsstufe',
      reasonSelected: 'Auswahlgrund',
      teamWarnings: 'Warnungen',
      openForDetails: 'Sidebar für Team-Details öffnen',
      activeTeam: 'aktives freies Team',
      degradedTeam: 'degradiertes freies Team',
      currentModel: 'Aktuelles Modell',
      freeAdvisor: 'Freier Advisor',
      noTeam: 'Kein gesundes freies Team verfügbar.',
      welcomeTitle: 'Sag dem KI-Team, was es tun soll',
      welcomeBody: 'Es plant, liest und schreibt Dateien, führt Befehle aus und lässt verschiedene freie Modelle in deinem Backend-Arbeitsordner zusammenarbeiten - mit deiner Freigabe.',
      goalPlaceholder: 'z. B. füge cli.py ein --json Flag hinzu und aktualisiere die Tests...',
      autoApprove: 'Auto-Freigabe',
      autoOn: 'Auto-Freigabe: AN',
      riskReads: 'Lesen',
      riskWrites: 'Schreiben',
      riskExec: 'Ausführen',
      currentTab: 'Aktueller Tab',
      readTab: 'Lese Tab...',
      statsTitle: 'Stats ein-/ausblenden',
      fullTab: 'In vollem Tab öffnen',
      support: 'Projekt unterstützen',
      enableBrowser: 'Browser-Steuerung aktivieren.',
      enableBrowserBody: 'Erlaube einmalig Webseiten-Zugriff, damit der Agent Tabs öffnen, ausfüllen und bedienen darf.',
      enable: 'Aktivieren',
      noStats: 'Noch keine Stats - starte eine Aufgabe.',
      couldNotStart: 'Run konnte nicht gestartet werden',
      sidebar: 'Sidebar',
      fullView: 'Voll-Ansicht',
      askGoal: 'Was soll das KI-Team tun? (Enter = senden)',
      tabAnalyze: 'Aktuellen Tab analysieren',
      options: 'Einstellungen',
      backendBusy: 'Backend ist schon beschäftigt.',
      startFailed: 'Konnte Run nicht starten - Backend offline?',
      settingsTitle: 'AI Orchestrator - Einstellungen',
      settingsSub: 'Diese Extension ist ein Companion zum lokalen ofo --web Backend.',
      backendUrl: 'Backend-URL',
      defaultHint: 'Standard: http://127.0.0.1:8765. Starte das Backend im Projekt mit ofo --web oder ./run.sh --web.',
      save: 'Speichern',
      testConnection: 'Verbindung testen',
      reset: 'Zurücksetzen',
      language: 'Sprache',
      autoLanguage: 'Automatisch',
      saved: 'Gespeichert:',
      testing: 'Teste...',
      connected: 'Verbunden',
      noAnswer: 'Keine Antwort. Läuft das Backend? Starte es mit: ofo --web',
      resetDone: 'Auf Standard zurückgesetzt.'
    }
  };
  let lang = 'en';

  function browserLang() {
    return String((navigator && navigator.language) || 'en').toLowerCase().startsWith('de') ? 'de' : 'en';
  }

  async function load() {
    try {
      const o = await ext.storage.local.get('lang');
      const raw = (o && o.lang) || 'auto';
      lang = raw === 'auto' ? browserLang() : (M[raw] ? raw : 'en');
    } catch (_) {
      lang = browserLang();
    }
    return lang;
  }

  function t(key) {
    return (M[lang] && M[lang][key]) || M.en[key] || key;
  }

  async function setLang(value) {
    const raw = M[value] ? value : 'auto';
    await ext.storage.local.set({ lang: raw });
    await load();
    return lang;
  }

  async function apply(root) {
    root = root || document;
    await load();
    if (root.documentElement) root.documentElement.lang = lang;
    root.querySelectorAll('[data-i18n]').forEach(el => { el.textContent = t(el.dataset.i18n); });
    root.querySelectorAll('[data-i18n-html]').forEach(el => { el.innerHTML = t(el.dataset.i18nHtml); });
    root.querySelectorAll('[data-i18n-title]').forEach(el => { el.title = t(el.dataset.i18nTitle); });
    root.querySelectorAll('[data-i18n-placeholder]').forEach(el => { el.placeholder = t(el.dataset.i18nPlaceholder); });
  }

  return { M, load, apply, setLang, t, current: () => lang };
})();

if (typeof globalThis !== 'undefined') globalThis.OFOI18N = OFOI18N;
