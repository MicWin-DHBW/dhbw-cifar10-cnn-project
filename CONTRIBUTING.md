# Mitwirken

Alle Teammitglieder arbeiten in einer gemeinsamen, thematisch strukturierten Codebasis. Aufgaben, Entscheidungen und offene Fragen werden über GitHub Issues nachvollziehbar gehalten.

## Aufgaben als GitHub Issues

Die folgende Liste ist die Ausgangsbasis für GitHub Issues. Für jedes Arbeitspaket ein Issue mit Kontext, Akzeptanzkriterien und Links zu relevanten Ergebnissen anlegen; den Status anschließend im Issue pflegen.

- [ ] **AP1 – Datensatz und Eingabedaten:** CIFAR-10 beschreiben, Datenformat und Klassen untersuchen, Vorverarbeitung dokumentieren.
- [ ] **AP2 – CNN-Architektur:** Architektur entwerfen, begründen und in einer übersichtlichen Modellbeschreibung festhalten.
- [ ] **AP3 – Schichtweise Funktionsweise:** Aufgabe und Transformation der verwendeten Schichten verständlich erklären.
- [ ] **AP4 – Forward-Pass-Beispiel:** Vorwärtsdurchlauf anhand eines kleinen, nachvollziehbaren Beispiels darstellen.
- [ ] **AP5 – Lernprozess:** Verlustfunktion, Optimierung, Trainingsablauf und relevante Lernkurven erläutern.
- [ ] **AP6 – Implementierung und Validierung:** Modell implementieren, Trainings-/Validierungsablauf prüfen und Ergebnisse reproduzierbar festhalten.
- [ ] **Abschlussdokumentation:** Vorgehen, Entscheidungen, Ergebnisse, Grenzen und Quellen im Bericht zusammenführen.
- [ ] **Präsentation:** Kernergebnisse und Erklärungen für die Projektpräsentation aufbereiten.

## Branching-Konzept

- `main` enthält den integrierten, überprüften Projektstand.
- Für Änderungen einen kurzen, themenbezogenen Branch erstellen, z. B. `feature/cnn-model` oder `docs/cifar10-data`.
- Änderungen über Pull Requests nach `main` integrieren; keine direkten Commits auf `main`.
- Wenn möglich, den zugehörigen GitHub-Issue im Branch- oder Pull-Request-Text referenzieren.

## Commit-Konvention

Commits sollen klein, verständlich und thematisch zusammenhängend sein. Wir verwenden Conventional-Commits-Präfixe:

```text
<typ>: <kurze Beschreibung>
```

Beispiele: `feat: add baseline CNN`, `docs: explain CIFAR-10 preprocessing`, `fix: correct metric calculation`, `test: validate label encoding`.

Geeignete Typen sind `feat`, `fix`, `docs`, `refactor`, `test` und `chore`. Beschreibungen sollen die Änderung knapp und eindeutig benennen.

## Pull-Request-Regeln

- Zweck und Umfang der Änderung beschreiben und zugehörige Issues verlinken.
- Relevante Tests oder manuelle Prüfungen dokumentieren; fehlende Prüfungen begründen.
- Notebooks vor dem Einreichen vollständig ausführen, Ergebnisse prüfen und unnötige Ausgaben entfernen.
- Änderungen an Daten, Parametern, Metriken oder Ergebnissen so dokumentieren, dass sie nachvollziehbar sind.
- Mindestens ein anderes Teammitglied prüft den Pull Request vor dem Merge.
- Keine Zugangsdaten, großen Datensätze, Modellgewichte oder temporären Trainingsdateien einchecken.

## Code-Style

- Python-Code folgt PEP 8: vier Leerzeichen, aussagekräftige Namen und klar abgegrenzte Funktionen.
- Wiederverwendbare Logik gehört nach `src/`; Notebooks dienen der Exploration, Erklärung und Auswertung.
- Datenpfade und wichtige Trainingsparameter sollen konfigurierbar und dokumentiert sein.
- Zufalls-Seeds, Datenaufteilung und relevante Bibliotheksversionen bei Experimenten festhalten.
- Visualisierungen mit Titel, Achsenbeschriftungen und bei Bedarf Legende versehen.
- Kommentare und Dokumentation sollen Entscheidungen oder nicht offensichtliche Zusammenhänge erklären.
