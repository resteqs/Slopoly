# Kickoff mit Sebastian Griesbach

## Projektidee und Scope

- **Thema:** RL-Agenten für Brettspiele mit simulierten Persönlichkeiten
- **Gruppe:** 5 Personen, gegenseitige Supervision erwartet
- **Supervisor:** Sebastian Griesbach (hat wenig Zeit, gibt aber Feedback und benotet)

## Technische Empfehlungen

- Markovian-Spiele bevorzugen (z. B. Schach): kein Gedächtnis nötig für optimale Entscheidung
- Multi-Agent-Setting ist komplex: Environment ändert sich ständig aus Agentenperspektive
- **Algorithmus-Empfehlung:** PPO (On-Policy) statt DQN
  - PPO lernt Korrelation Observation → Action, robuster in nicht-stationären Umgebungen
  - DQN muss jeden State einzeln bewerten, schwieriger zu erfüllen
- Nur einen Algorithmus wählen, nicht mehrere vergleichen
  - Kombination mit Persönlichkeiten würde Komplexität zu stark erhöhen

## Persönlichkeiten modellieren

- **Ansatz 1:** verschiedene Reward-Funktionen pro Agent (z. B. aggressiv vs. defensiv)
- **Ansatz 2** (NLP-Hintergrund der Gruppe): kleines LLM (~2B Parameter) per RL fine-tunen
  - **Baseline:** LLM modelliert Persönlichkeit anhand eines Personality-Tests
- Keine Compute-Ressourcen vom Supervisor verfügbar, muss selbst organisiert werden
- Feasibility noch zu prüfen

## Prüfungsleistung

- **Abgabe:** schriftlicher Report + Präsentation
  - **Report:** so kurz wie nötig, alles Relevante rein
  - **Präsentation:** Gruppenleistung, keine Pflicht zur gleichmäßigen Aufteilung
- **Note:** Gruppenleistung, alle bekommen dieselbe Note (außer bei klarem Grund)
- **Anmeldung:** Anmeldung zur Prüfungsleistung erforderlich — Carlo Derramo muss als Prüfer eingetragen sein

## Nächste Schritte

- Konkreten Projektplan ausarbeiten (Spiel, Algorithmus, Scope der Persönlichkeiten)
- Zur Prüfungsleistung anmelden
- Alle 2 Wochen kurzen Zwischenstand per E-Mail an Sebastian
- Nächstes Meeting: 11. November, 11:00 Uhr — Termin an die anderen weiterleiten (Raphael Teller)
