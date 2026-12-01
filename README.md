# DHBW-Projekt: CNN zur CIFAR-10-Bildklassifikation

## Projektbeschreibung

In diesem Gruppenprojekt untersuchen, erklären, implementieren und evaluieren wir ein Convolutional Neural Network (CNN) zur Klassifikation von Bildern aus dem CIFAR-10-Datensatz. Der Schwerpunkt liegt auf einem nachvollziehbaren wissenschaftlichen Vorgehen: von der Aufbereitung der Eingabedaten und der Erklärung der Modellschichten bis zur Validierung und Bewertung der Ergebnisse.

## Projektziele

- CIFAR-10 und die Verarbeitung der Bilddaten fachlich einordnen.
- Aufbau und schichtweise Funktionsweise eines CNN verständlich erklären.
- Einen Forward Pass anhand eines nachvollziehbaren Beispiels dokumentieren.
- Den Lernprozess und eine reproduzierbare CNN-Implementierung untersuchen.
- Das Modell mit geeigneten Metriken und Visualisierungen evaluieren.
- Ergebnisse, Entscheidungen und Quellen wissenschaftlich dokumentieren.

Ein ausführlicher Berichtsentwurf und das zugehörige Trainingsexperiment liegen in [`docs/report/cnn-cifar10.md`](docs/report/cnn-cifar10.md) und [`src/training/run_cifar10_experiment.py`](src/training/run_cifar10_experiment.py).

## Projektstruktur

```text
.
├── docs/                 # Bericht, Abbildungen und projektdokumentationsbezogene Quellen
│   ├── figures/
│   ├── references/
│   └── report/
├── notebooks/            # Explorative und erklärende Jupyter Notebooks
├── presentation/         # Präsentationsmaterial
├── references/           # Zentrale Literatur- und Quellenübersicht
├── results/              # Generierte Ergebnisse
│   ├── metrics/
│   ├── plots/
│   └── predictions/
├── src/                  # Wiederverwendbarer Projektcode
│   ├── data/
│   ├── evaluation/
│   ├── models/
│   ├── training/
│   └── utils/
├── tasks/                # Aufgabenübersicht und Arbeitsplanung
├── .gitignore
├── CONTRIBUTING.md
├── README.md
└── requirements.txt
```

In den Projektordnern erklären jeweilige `README.md`-Platzhalter den vorgesehenen Inhalt. Ergebnisse, Datensätze und Modelle werden nur eingecheckt, wenn Größe, Nutzungsrechte und Reproduzierbarkeit dies erlauben.

## Technologien

- **Python** als Programmiersprache
- **Jupyter Notebook** für explorative Analysen und nachvollziehbare Beispiele
- **TensorFlow/Keras** für CNN-Modellierung und Training
- **NumPy** und **pandas** für Datenverarbeitung
- **Matplotlib** und **seaborn** für Visualisierungen
- **scikit-learn** für ergänzende Evaluationswerkzeuge
- **Git und GitHub** für Versionsverwaltung und Zusammenarbeit

## Setup

Voraussetzung ist eine installierte Python-Version (empfohlen: Python 3.10 oder neuer) und Git.

```bash
git clone https://github.com/MicWin-DHBW/dhbw-cifar10-cnn-project.git
cd dhbw-cifar10-cnn-project

python -m venv .venv
```

Virtuelle Umgebung aktivieren:

```bash
# macOS / Linux
source .venv/bin/activate

# Windows PowerShell
.venv\Scripts\Activate.ps1
```

Abhängigkeiten installieren und Jupyter starten:

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
jupyter notebook
```

TensorFlow/Keras kann CIFAR-10 bei Bedarf über `tensorflow.keras.datasets.cifar10` laden. Die Daten sollten lokal erzeugt oder heruntergeladen und nicht ohne vorherige Prüfung der Größe und Lizenz in Git eingecheckt werden. Für reproduzierbare Experimente sind unter anderem Zufalls-Seeds, Datenaufteilung, Modellkonfiguration, Trainingsparameter und verwendete Bibliotheksversionen festzuhalten.

## Zusammenarbeit und Team

Das Projekt wird gemeinschaftlich bearbeitet; die Repository-Struktur ist nach Themen und Artefakten statt nach Teammitgliedern gegliedert. Teammitglieder, Betreuende und Zuständigkeiten können hier gemeinsam ergänzt werden:

| Name | Beitrag / Kontakt |
| --- | --- |
| *Noch zu ergänzen* | *Noch zu ergänzen* |

Für Branches, Commits, Pull Requests und Code-Style siehe [CONTRIBUTING.md](CONTRIBUTING.md). Die geplanten Arbeitspakete stehen in [`tasks/README.md`](tasks/README.md) und sollen über GitHub Issues nachverfolgt werden.

## Literatur und Quellen

- Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images.* University of Toronto. [CIFAR-10-Datensatzseite](https://www.cs.toronto.edu/~kriz/cifar.html)
- Krizhevsky, A., Sutskever, I. & Hinton, G. E. (2012). *ImageNet Classification with Deep Convolutional Neural Networks.* NeurIPS. [doi:10.1145/3065386](https://doi.org/10.1145/3065386)
- Goodfellow, I., Bengio, Y. & Courville, A. (2016). *Deep Learning.* MIT Press. [Online-Ausgabe](https://www.deeplearningbook.org/)

Weitere Quellen und projektspezifische Literatur werden in [`references/`](references/) sowie bei Bedarf in [`docs/references/`](docs/references/) dokumentiert. Abbildungen und Textübernahmen sind mit Quelle und Lizenz zu kennzeichnen.
