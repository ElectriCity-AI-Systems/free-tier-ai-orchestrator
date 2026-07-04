# 🦊 Free-Tier AI Orchestrator — Firefox-Extension

Eine native Firefox-Extension, die als **Companion** an dein lokales
`ofo --web` Backend andockt: dieselbe wunderschöne Live-UI wie die Web-App —
als **angedockte Sidebar**, **Toolbar-Popup** und mit echten Browser-Superkräften
(markierten Text / die aktuelle Seite per Rechtsklick an das KI-Team schicken).

> **Wichtig:** Diese Extension ist *kein* Standalone. Der eigentliche Agent
> (Dateien lesen/schreiben, Shell-Befehle, alle Provider, Leaderboard, Freigaben)
> läuft im Python-Backend — der Browser kann das nicht. Deine API-Keys bleiben
> ausschließlich im Backend und berühren den Browser nie.

---

## Voraussetzung: das Backend läuft

Im Projektordner:

```bash
./run.sh --web          # oder:  python -m orchestrator --web   /   ofo --web
```

Es läuft dann unter `http://127.0.0.1:8765`. Die Extension verbindet sich genau dorthin.

## Installieren (vorerst nur für deinen Firefox)

**Temporär laden** (am einfachsten, hält bis zum nächsten Firefox-Neustart):

1. `about:debugging#/runtime/this-firefox` öffnen
2. **„Temporäres Add-on laden…“** klicken
3. Diese Datei wählen: `firefox-extension/manifest.json`

**Komfortabler mit Live-Reload** (Mozillas `web-ext`, ein einzelnes Dev-Tool, kein Bundler):

```bash
npm install -g web-ext
web-ext run --source-dir firefox-extension      # startet einen Dev-Firefox mit Auto-Reload
web-ext lint --source-dir firefox-extension     # prüft das Manifest/Quellcode
```

## Benutzen

- **Toolbar-Icon 🤖** → Popup: Status, Goal eingeben, „Run ▸“. Das Badge zeigt `!`,
  wenn das Backend offline ist.
- **Sidebar** (`Alt+Shift+O`, oder „⬚ Sidebar“ im Popup): der persistente Live-Arbeitsplatz —
  Schritt-für-Schritt-Timeline, Tool-Badges, Freigabe-Dialoge, Auto-Approve-Toggle,
  Provider/Routing/Leaderboard, geschätzte Ersparnis, tok/s wenn verfügbar,
  Advisor-Eskalationen und das aktive Top-10-Free-Model-Team. In der schmalen
  Sidebar blendest du die Stats per **📊** ein/aus.
- **⤢ Voll-Ansicht**: dieselbe UI in einem ganzen Tab (breites Zwei-Spalten-Layout).
- **Aktuellen Tab analysieren:** Button **„📄 Aktuellen Tab"** in der Sidebar bzw.
  **„📄 Aktuellen Tab analysieren"** im Popup zieht Titel, URL und sichtbaren Text des
  gerade offenen Tabs in die Eingabe — der Agent analysiert ihn dann.
- **Rechtsklick → 🤖 AI Orchestrator**:
  - *Über Auswahl fragen* — schickt den markierten Text als Kontext.
  - *Aktuellen Tab analysieren* / *Diese Seite zusammenfassen* — schickt den Seiteninhalt.
  - Der Text landet vorausgefüllt im Composer der Sidebar; du prüfst und drückst **Run**.

## 🤖 Tabs bedienen lassen (Browser-Automation)

Wenn das Backend läuft **und die Sidebar offen ist**, kann der Agent deine offenen Tabs nicht
nur lesen, sondern **bedienen** — Felder ausfüllen, klicken, navigieren, Ergebnisse auslesen,
auch über viele Durchläufe. Dafür hat er die Tools `web_search`, `web_extract`, `web_crawl`,
`browser_tabs`, `browser_find_tab`, `browser_read`, `browser_open`, `browser_fill`,
`browser_click`, `browser_wait`, `browser_eval`. Er operiert standardmäßig den **aktiven Tab**.
Mit `browser_find_tab` kann er gezielt nach Titel/URL suchen, wenn viele Tabs offen sind
oder die komplette Tab-Liste abgeschnitten würde.

**Web-Recherche:** Der Agent kann jetzt direkt über die Extension suchen und crawlen:

- `web_search` öffnet DuckDuckGo/Google/Bing im Browser und extrahiert Treffer mit URL/Snippet.
- `web_extract` öffnet oder liest eine einzelne Seite, optional mit CSS-Selektoren.
- `web_crawl` crawlt begrenzt von einer Startseite aus (`max_pages`, `depth`, `same_domain`).

Bei komplexen Themen soll der Agent zuerst `consult_models` für Suchstrategie/Quellenkritik
nutzen und dann die Web-Tools zum Sammeln der Belege verwenden.

**Beispiel — ISRC-Suche, viele Release-Namen:** Tab auf `https://isrcsearch.ifpi.org/` öffnen,
Sidebar auf, **beim ersten Mal „🔓 Aktivieren" klicken** (Webseiten-Zugriff erlauben),
**Auto-Approve** an, dann z. B.:

> Suche auf der offenen ISRC-Seite für Artist „pierre stephan" nacheinander diese Release-Namen
> und sammle die gefundenen ISRCs als Tabelle: „OCEAN OF HEAVEN", „…", … (100 Namen).

Die Suche ist URL-parametrisiert
(`?tab="simple"&artistName="pierre stephan"&releaseName="<name>"`), also navigiert der Agent
pro Abfrage dorthin, liest die Treffer und trägt alles zusammen.

**Wichtig:**
- **Erstmalig „Aktivieren" klicken:** MV3 erteilt den Webseiten-Zugriff erst auf Klick
  (die Sidebar zeigt dafür einen Button). Ohne ihn meldet der Agent „host access not granted".
- Die **Sidebar muss offen bleiben** — sie führt die Browser-Befehle im Tab aus.
- Du bleibst Ober-Admin: Navigation, Crawls, Klicks, Formulare und JS-Ausführung laufen über
  denselben Freigabe-Dialog; die Suite agiert nur innerhalb der von dir genehmigten Aktionen.
- Jede *schreibende* Aktion (öffnen/ausfüllen/klicken) fragt um **Freigabe**; für Massenläufe
  den **Auto-Approve**-Schalter in der Sidebar einschalten.
- Viele Abfragen → Schritt-Limit hochsetzen: `./run.sh --web --dream-team --max-steps 500`.
- Sei fair zu fremden Seiten — der Agent macht standardmäßig **eine Abfrage pro Schritt**.
- `browser_eval` führt JS in der Seite aus; bei strenger Seiten-CSP kann das blockiert sein —
  dann weicht der Agent auf die granularen Tools aus. API-Keys bleiben im Backend.

## Einstellungen

Toolbar-Icon → **⚙** (oder `about:addons` → Extension → Einstellungen): Backend-URL
ändern (Standard `http://127.0.0.1:8765`), Sprache auf Auto/EN/DE setzen und
„Verbindung testen“. Änderungen greifen sofort, die Sidebar verbindet sich
automatisch neu.

## Dauerhaft installieren (optional, später)

„Temporäre“ Add-ons verschwinden beim Neustart. Für dauerhaft:

- **Signiertes XPI** (empfohlen, funktioniert im normalen Firefox):
  ```bash
  web-ext sign --source-dir firefox-extension \
    --api-key=<AMO_JWT_ISSUER> --api-secret=<AMO_JWT_SECRET> --channel=unlisted
  ```
  erzeugt ein installierbares `.xpi` (unlisted = ohne öffentliche AMO-Veröffentlichung).
  API-Schlüssel: https://addons.mozilla.org/developers/addon/api/key/
- **Oder** in Firefox Developer Edition / Nightly / ESR: `about:config` →
  `xpinstall.signatures.required = false`, dann das gepackte `.xpi`
  (`web-ext build`) über `about:addons` installieren.

## Hinweis zur lokalen API

Die Extension spricht nur mit deinem lokalen Python-Backend. API-Keys werden nie
in der Extension gespeichert. `orchestrator/web.py` bindet weiter nur an
`127.0.0.1` und erlaubt CORS nur für lokale UI-/`moz-extension://`-Origins;
beliebige Webseiten können keine POST-Aktionen gegen das lokale Backend auslösen.

**Schritt-Limit:** Der Agent bricht jetzt erst nach **200** Tool-Schritten ab (vorher 25 —
`orchestrator/config.py`). Beliebig anpassbar beim Start: `./run.sh --web --max-steps 500`.

**Berechtigungen:** Für die Tab-Analyse liest die Extension den sichtbaren Text des aktiven
Tabs — **nur** wenn du es explizit anstößt — und schickt ihn ausschließlich an dein lokales
Backend. Dafür braucht sie Webseiten-Zugriff (`*://*/*`).

**Free-Model-Team:** Die Sidebar liest `/api/model-team` bzw. `/api/models` und
zeigt Rolle, Modell, Provider, Health, aktuellen Worker, freien Advisor und
degradierte Teamgröße. Wenn weniger als 10 verifizierte kostenlose Modelle gesund
sind, zeigt sie das klar als degradiertes freies Team.

## Dateien

```
firefox-extension/
├── manifest.json          MV3-Manifest (action, sidebar, background, commands)
├── background.js          Kontextmenüs + Status-Badge
├── lib/api.js             API-Client (Base-URL, fetch, EventSource, ping)
├── lib/render.js          Timeline-Renderer (aus web.py portiert)
├── panel/                 Sidebar/Voll-Tab-UI (html, css, js)
├── popup/                 Toolbar-Schnellstart (html, css, js)
├── options/              Einstellungen (Backend-URL)
└── icons/icon.svg         Gradient-Roboter-Icon
```
