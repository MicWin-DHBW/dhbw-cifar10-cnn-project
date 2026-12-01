# Convolutional Neural Network zur Klassifikation von CIFAR-10

> **Arbeitsstand:** Der Bericht deckt AP1–AP6 und den Schwerpunkt von Team C ab. Das Trainingsskript erzeugt die Abbildungen und Messwerte beim Ausführen; bis dahin bleiben diese Ergebnisse ausdrücklich offen. Das vollständige Experiment liegt in [`src/training/run_cifar10_experiment.py`](../../src/training/run_cifar10_experiment.py).
>
> **R2-Beitrag gemäß eurer Rollenfestlegung:** AP1 (§1), Lernprozess AP5 (§5), didaktische Erläuterungen zu AP3 (§3) sowie die redaktionelle Abstimmung des Dokuments. Die Berechnungen in AP2/AP4 und die experimentelle Auswertung in AP6 müssen mit den dafür zuständigen Gruppenmitgliedern abgestimmt werden.

## 1. Datensatz und Eingabedaten (AP1)

### 1.1 CIFAR-10

CIFAR-10 enthält 60.000 beschriftete RGB-Bilder mit jeweils 32 × 32 Pixeln. Die zehn gleich großen Klassen sind `airplane`, `automobile`, `bird`, `cat`, `deer`, `dog`, `frog`, `horse`, `ship` und `truck`; jede Klasse umfasst 6.000 Bilder. Der offizielle Trainingsanteil enthält 50.000 Bilder, der Testanteil 10.000. Die Daten werden über `tf.keras.datasets.cifar10.load_data()` geladen.

Ein Bild liegt zunächst als Tensor der Form $H \times W \times C = 32 \times 32 \times 3$ vor. $H$ und $W$ bezeichnen Höhe und Breite, $C$ die Farbkanäle Rot, Grün und Blau. Ein Eintrag beschreibt die Intensität eines Farbkanals an einer Pixelposition. Die Kanäle sind eine eigene Dimension, weil sich Farbe aus mehreren ko-lokalisierten Intensitätswerten zusammensetzt; sie sind nicht drei unabhängige Graustufenbilder.

Die Rohpixel sind vorzeichenlose 8-Bit-Ganzzahlen im Bereich $[0,255]$. Das Experiment wandelt sie in `float32` um und skaliert sie durch Division durch 255 auf $[0,1]$. Damit sind Eingabewerte klein und einheitlich skaliert, was die numerische Optimierung erleichtert. Eine Alternative wäre die Standardisierung mit Mittelwert und Standardabweichung je Kanal; sie wird hier nicht verwendet, damit die Vorverarbeitung einfach und direkt nachvollziehbar bleibt.

### 1.2 Trainings-, Validierungs- und Testdaten

Aus den 50.000 offiziellen Trainingsbildern werden mit einem festen Seed pro Klasse 500 Bilder als Validierungsdaten zurückgehalten: 45.000 Trainings- und 5.000 Validierungsbilder. Die geschichtete Aufteilung bewahrt die Klassenbalance. Trainingsdaten aktualisieren die Gewichte; Validierungsdaten beobachten die Generalisierung während des Trainings und unterstützen Entscheidungen wie die Epochenzahl. Die 10.000 offiziellen Testbilder bleiben bis zur abschließenden Bewertung unangetastet. Würden Testwerte zur Wahl von Modell oder Hyperparametern verwendet, wären sie indirekt Teil des Lernprozesses und lieferten keine unabhängige Schätzung der Leistung mehr.

**Abbildung 1.** Ein Beispielbild je CIFAR-10-Klasse. Das Skript erzeugt die Abbildung als `results/plots/cifar10_classes.png`.

![Je ein Trainingsbild pro CIFAR-10-Klasse](../../results/plots/cifar10_classes.png)

## 2. Architekturüberblick (AP2)

Die Tensorreihenfolge ist durchgehend **Höhe × Breite × Kanäle (HWC)**; der Batch wird in den folgenden Shapes weggelassen. Für eine Faltung mit Eingabeseite $n$, Kernel $k$, Padding $p$ und Stride $s$ gilt pro Raumachse:

$$
n_{\mathrm{out}} = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1.
$$

Bei `valid` ist $p=0$. Pooling verwendet dieselbe Größenformel, wobei $k$ durch die Poolgröße ersetzt wird. Trainierbare Parameter umfassen Gewichte und Biases.

**Abbildung 2.** Datenfluss und Tensorformen der vorgegebenen Architektur.

```mermaid
flowchart LR
    I["0 Input<br/>32×32×3"]
    C1["1 Conv2D, 32 × 3×3, valid, ReLU<br/>30×30×32"]
    P1["2 MaxPool 2×2, s=2<br/>15×15×32"]
    C2["3 Conv2D, 64 × 3×3, valid, ReLU<br/>13×13×64"]
    P2["4 MaxPool 2×2, s=2<br/>6×6×64"]
    F["5 Flatten<br/>2304"]
    D1["6 Dense, 64, ReLU<br/>64"]
    D2["7 Dense, 10, Softmax<br/>10"]
    I --> C1 --> P1 --> C2 --> P2 --> F --> D1 --> D2
```

| Nr. | Schicht | Ausgabe-Shape (ohne Batch) | Trainierbare Parameter – Rechenweg |
|---:|---|---:|---:|
| 0 | Input | $32 \times 32 \times 3$ | 0 |
| 1 | Conv2D, 32 Filter, $3\times3$ | $30 \times 30 \times 32$ | $(3\cdot3\cdot3+1)\cdot32=896$ |
| 2 | MaxPool2D, $2\times2$, Stride 2 | $15 \times 15 \times 32$ | 0 |
| 3 | Conv2D, 64 Filter, $3\times3$ | $13 \times 13 \times 64$ | $(3\cdot3\cdot32+1)\cdot64=18.496$ |
| 4 | MaxPool2D, $2\times2$, Stride 2 | $6 \times 6 \times 64$ | 0 |
| 5 | Flatten | $6\cdot6\cdot64=2.304$ | 0 |
| 6 | Dense, 64 | $64$ | $(2.304+1)\cdot64=147.520$ |
| 7 | Dense, 10 | $10$ | $(64+1)\cdot10=650$ |
|  | **Gesamt** |  | **167.562** |

Die erste Faltung ergibt $32-3+1=30$; das erste Pooling halbiert $30$ auf $15$. Die zweite Faltung ergibt $15-3+1=13$. Das zweite Pooling liefert $\lfloor(13-2)/2\rfloor+1=6$; der letzte Randindex bleibt bei validem Pooling ungenutzt. Die Dense-Schicht enthält mit 147.520 Parametern den größten Anteil: Nach Flatten ist jedes der 64 Neuronen mit allen 2.304 Eingabewerten verbunden.

## 3. Schichtweise Funktionsweise (AP3)

Die Aktivierungen sind Bestandteile der jeweiligen Schichten und werden nicht als zusätzliche Architekturblöcke gezählt. Parameterformeln zählen pro Filter beziehungsweise Neuron zusätzlich einen Bias.

### 3.0 Input

**Zweck.** Der Input stellt ein Bild als geordneten Tensor bereit, damit Faltungen gleichzeitig räumliche Nachbarschaften und Farbkanäle verarbeiten können.

**Shape.** $32\times32\times3 \rightarrow 32\times32\times3$. Es gibt keine räumliche Transformation.

**Operation.** Für Pixelposition $(i,j)$ ist $\mathbf{x}_{i,j}=(R_{i,j},G_{i,j},B_{i,j})$. Im Skript werden Rohwerte $x\in\{0,\ldots,255\}$ in Gleitkommazahlen umgewandelt und als $x'=x/255$ skaliert.

**Parameter.** Keine trainierbaren Parameter.

**Hyperparameter.** Die Eingabeform ist 32 × 32 × 3; die Skalierung ist fest auf Division durch 255 gesetzt.

**Veranschaulichung.** Drei übereinanderliegende 32 × 32 Matrizen bilden am selben Pixel die Rot-, Grün- und Blauintensität ab.

**Typische Fehlvorstellung.** Ein Bild ist nicht bloß eine Matrix aus 1.024 Werten: Jedes der 1.024 Pixel besitzt hier drei Farbwerte.

### 3.1 Conv2D – erste Faltung

**Zweck.** Jeder der 32 Filter sucht ein eigenes lokales Muster, etwa eine Kante oder einen Farbkontrast. Lokale Konnektivität beschränkt einen Ausgabewert auf ein 3 × 3 Fenster, während Weight Sharing dieselben Filtergewichte an allen Positionen wiederverwendet.

**Shape.** $32\times32\times3 \rightarrow 30\times30\times32$, denn $(32-3)/1+1=30$; die 32 Filter bestimmen die Ausgabekanäle.

**Operation.** Für Filter $m$ und Position $(i,j)$ berechnet die Faltung (in den üblichen Deep-Learning-Frameworks genauer: Kreuzkorrelation)
$$z_{i,j,m}=b_m+\sum_{u=0}^{2}\sum_{v=0}^{2}\sum_{c=0}^{2}W_{u,v,c,m}x_{i+u,j+v,c},\qquad a_{i,j,m}=\max(0,z_{i,j,m}).$$
Hier sind $W$ die Gewichte, $b_m$ der Bias und $a$ die ReLU-Ausgabe. `valid` fügt keinen Rand auf, daher schrumpft jede Raumseite um zwei.

**Parameter.** Pro Filter $3\cdot3\cdot3$ Gewichte und ein Bias; insgesamt $(27+1)\cdot32=896$.

**Hyperparameter.** 32 Filter, Kernel 3 × 3, Stride 1, `valid`, ReLU. ReLU setzt negative Antworten auf null und lässt positive unverändert; dadurch können nachfolgende gewichtete Schichten stückweise nichtlineare Merkmalskombinationen lernen. Ohne ReLU wären aufeinanderfolgende Faltungen und Dense-Transformationen allein affin; Max-Pooling ist zwar ebenfalls nichtlinear, ersetzt aber diese gezielte punktweise Aktivierung nicht.

**Veranschaulichung.** Ein kleiner verschiebbarer Detektor liest nacheinander über das Bild und erzeugt eine Aktivierungskarte.

**Typische Fehlvorstellung.** Ein Filter ist kein einzelner 3 × 3 Ausschnitt für das ganze Bild: Seine Gewichte werden an jeder Bildposition geteilt angewendet.

### 3.2 MaxPool2D – erstes Pooling

**Zweck.** Max-Pooling verdichtet jede Feature Map lokal und behält pro Fenster die stärkste Aktivierung. Dadurch wird die räumliche Auflösung verringert, während die Kanalzahl gleich bleibt.

**Shape.** $30\times30\times32 \rightarrow 15\times15\times32$. Pro Kanal gilt $(30-2)/2+1=15$.

**Operation.** Für Kanal $c$ gilt $y_{i,j,c}=\max_{0\leq u,v<2}x_{2i+u,2j+v,c}$. Die nicht überlappenden Fenster haben Poolgröße 2 × 2 und Stride 2.

**Parameter.** Keine: Max-Pooling wählt Werte aus, lernt aber weder Gewichte noch Biases.

**Hyperparameter.** Poolgröße 2 × 2 und Stride 2. Größere oder häufigere Reduktion spart Rechenaufwand, kann aber räumliche Details und kleine Merkmale verlieren.

**Veranschaulichung.** Aus jedem 2 × 2 Feld bleibt der höchste Wert wie der stärkste lokale Hinweis erhalten.

**Typische Fehlvorstellung.** Pooling mittelt hier nicht und reduziert auch nicht die Anzahl der Feature-Map-Kanäle; es nimmt jeweils das Maximum pro Kanal.

### 3.3 Conv2D – zweite Faltung

**Zweck.** Die zweite Faltung kombiniert lokale Muster aus den vorherigen 32 Feature Maps zu höherstufigen Merkmalen. Ihre Filter lesen nicht die ursprünglichen RGB-Pixel, sondern alle Eingangskanäle jeder lokalen Position.

**Shape.** $15\times15\times32 \rightarrow 13\times13\times64$, da $(15-3)/1+1=13$ und 64 Filter 64 Ausgabekanäle erzeugen.

**Operation.** $z_{i,j,m}=b_m+\sum_{u=0}^{2}\sum_{v=0}^{2}\sum_{c=0}^{31}W_{u,v,c,m}x_{i+u,j+v,c}$ und $a_{i,j,m}=\max(0,z_{i,j,m})$. Jeder Filter erstreckt sich über die vollständige Eingangstiefe von 32 Kanälen.

**Parameter.** Pro Filter $3\cdot3\cdot32$ Gewichte und ein Bias; insgesamt $(288+1)\cdot64=18.496$.

**Hyperparameter.** 64 Filter, Kernel 3 × 3, Stride 1, `valid`, ReLU. Die höhere Filterzahl bietet mehr unterschiedliche Merkmalsdetektoren.

**Veranschaulichung.** Ein Filter kann beispielsweise eine Kombination aus Kanten- und Farbmustern mehrerer Eingabekarten erkennen.

**Typische Fehlvorstellung.** Die 64 Filter sehen nicht jeweils nur einen der 32 Eingangskanäle; jeder Filter verbindet sich mit allen 32.

### 3.4 MaxPool2D – zweites Pooling

**Zweck.** Das zweite Pooling reduziert die räumliche Ausdehnung der 64 Merkmalskarten weiter. Nach den beiden Faltungen erfasst ein späterer Punkt dadurch indirekt ein größeres Gebiet des ursprünglichen Bildes.

**Shape.** $13\times13\times64 \rightarrow 6\times6\times64$. Die Formel liefert $\lfloor(13-2)/2\rfloor+1=6$.

**Operation.** Je 2 × 2 Fenster und Kanal wird das Maximum gewählt. Bei Stride 2 beginnen die Fenster an Positionen 0, 2, 4, 6, 8 und 10; die letzte Zeile und Spalte der 13 × 13 Eingabe liegen in keinem vollständigen Fenster und entfallen.

**Parameter.** Keine trainierbaren Parameter.

**Hyperparameter.** Poolgröße 2 × 2, Stride 2; durch `valid` wird nicht aufgefüllt. Die Auflösung sinkt, was Rechenlast reduziert, aber genaue Positionen verwischt.

**Veranschaulichung.** Die Karte wird in nicht überlappende 2 × 2 Felder zerlegt; je Feld bleibt der stärkste Kanalwert.

**Typische Fehlvorstellung.** Eine ungerade Eingabeseite wird nicht automatisch gepolstert: Hier wird der nicht in ein vollständiges Fenster passende Rand ausgelassen.

### 3.5 Flatten

**Zweck.** Flatten überführt die räumlichen Merkmalskarten in einen Vektor, den die folgende Dense-Schicht verarbeiten kann. Es ordnet Werte um, berechnet aber selbst keine neue Merkmalskombination.

**Shape.** $6\times6\times64 \rightarrow 6\cdot6\cdot64=2.304$ Werte.

**Operation.** Die Indexstruktur $(i,j,c)$ wird nach einer festen Speicherreihenfolge auf einen eindimensionalen Index abgebildet. Der Wert selbst bleibt erhalten; verloren geht die explizite H-/W-/Kanalstruktur, die eine spätere Faltung für lokale Nachbarschaften nutzen könnte.

**Parameter.** Keine trainierbaren Parameter.

**Hyperparameter.** Keine lernbaren Einstellungen; die Reihenfolge muss beim Vorwärts- und Rückwärtslauf konsistent sein.

**Veranschaulichung.** 64 Karten mit je 36 Einträgen werden zu einer Liste mit 2.304 Einträgen hintereinandergelegt.

**Typische Fehlvorstellung.** Flatten löscht nicht die Zahlenwerte, aber die nachfolgenden Schichten erhalten die räumliche Nachbarschaft nicht mehr als eigene Achsenstruktur.

### 3.6 Dense – verborgene Klassifikationsschicht

**Zweck.** Jedes der 64 Neuronen kombiniert alle 2.304 extrahierten Werte. Die Schicht kann globale Zusammenhänge zwischen Merkmalen lernen, besitzt dafür aber deutlich mehr Parameter als die Faltungen.

**Shape.** $2.304 \rightarrow 64$.

**Operation.** $\mathbf{z}=W\mathbf{x}+\mathbf{b}$ und $\mathbf{a}=\operatorname{ReLU}(\mathbf{z})$, mit $W\in\mathbb{R}^{64\times2304}$ und $\mathbf{b}\in\mathbb{R}^{64}$.

**Parameter.** $2.304\cdot64$ Gewichte plus 64 Biases: $147.520$.

**Hyperparameter.** 64 Neuronen und ReLU. Mehr Neuronen erhöhen die Modellkapazität und können die Anpassungsfähigkeit steigern, zugleich aber Rechenbedarf und Überanpassungsrisiko erhöhen.

**Veranschaulichung.** Jedes Neuron erhält eine gewichtete Summe aus dem vollständigen Merkmalsvektor.

**Typische Fehlvorstellung.** Dense ist nicht lokal verbunden wie Conv2D: Jedes Neuron hat ein eigenes Gewicht für jeden Eingabewert.

### 3.7 Dense – Klassifikation mit Softmax

**Zweck.** Die Ausgabeschicht erstellt für jede CIFAR-10-Klasse einen Logit und wandelt die zehn Werte in eine Wahrscheinlichkeitsverteilung um. Die Klasse mit dem höchsten Wert ist die Vorhersage.

**Shape.** $64 \rightarrow 10$, weil CIFAR-10 genau zehn Klassen besitzt.

**Operation.** Zuerst $\mathbf{z}=W\mathbf{a}+\mathbf{b}$ mit zehn Logits; dann $p_k=\exp(z_k)/\sum_{j=1}^{10}\exp(z_j)$. Softmax liefert nichtnegative Werte mit Summe 1. Die Vorhersage ist $\arg\max_k p_k$.

**Parameter.** $64\cdot10$ Gewichte plus 10 Biases: $650$.

**Hyperparameter.** Zehn Neuronen und Softmax. Die Klassenreihenfolge entspricht der festgelegten CIFAR-10-Klassenliste; bei ganzzahligen Labels wird Sparse Categorical Cross-Entropy verwendet.

**Veranschaulichung.** Zehn Scores werden zu zehn Anteilen eines Ganzen normalisiert.

**Typische Fehlvorstellung.** Ein Softmax-Wert ist keine Garantie für kalibrierte Sicherheit; er ist die vom Modell ausgegebene relative Wahrscheinlichkeit unter den zehn Klassen.

## 4. Forward-Pass im Zahlenbeispiel (AP4)

### 4.1 Handrechnung einer Faltung und Pooling

Wir verwenden einen einzelnen Kanal, Stride 1, kein Padding und den Kern

$$K=\begin{bmatrix}1&0&0\\0&1&0\\0&0&1\end{bmatrix},\qquad b=-3,$$

mit folgendem $6\times6$ Ausschnitt:

$$
X=\begin{bmatrix}
1&0&2&1&0&1\\
0&1&0&2&1&0\\
2&1&1&0&0&1\\
1&0&2&1&1&0\\
0&2&1&0&2&1\\
1&1&0&2&0&1
\end{bmatrix}.
$$

Der Kern multipliziert die drei Diagonalelemente jedes Fensters mit 1; alle anderen Gewichte sind 0. Zum Beispiel liefern die ersten beiden Fenster:

$$
z_{0,0}=1+1+1-3=0,\qquad
z_{0,1}=0+0+0-3=-3.
$$

An allen 16 Positionen ergibt sich vor ReLU:

$$
Z=\begin{bmatrix}
0&-3&1&0\\
0&0&-2&-1\\
0&0&1&-1\\
0&0&-1&1
\end{bmatrix}.
$$

ReLU setzt negative Werte auf 0:

$$
\operatorname{ReLU}(Z)=\begin{bmatrix}
0&0&1&0\\
0&0&0&0\\
0&0&1&0\\
0&0&0&1
\end{bmatrix}.
$$

Max-Pooling mit $2\times2$, Stride 2 nimmt jeweils das Maximum aus einem der vier nicht überlappenden Teilfelder:

$$
\operatorname{Pool}=\begin{bmatrix}
\max\{0,0,0,0\}&\max\{1,0,0,0\}\\
\max\{0,0,0,0\}&\max\{1,0,0,1\}
\end{bmatrix}
=\begin{bmatrix}0&1\\0&1\end{bmatrix}.
$$

### 4.2 Ein echtes CIFAR-10-Bild durch das Netz

Beim Ausführen des Skripts wird ein Testbild ausgewählt und nach der abschließenden Testauswertung durch die trainierte Architektur geleitet. Der Lauf gibt für jede Zwischenstufe die Form und die Aktivierungen aus: $32\times32\times3$ skalierte RGB-Werte, $30\times30\times32$ ReLU-Merkmale, $15\times15\times32$ Poolwerte, $13\times13\times64$ Merkmale, $6\times6\times64$ Poolwerte, 2.304 Flatten-Werte, 64 ReLU-Aktivierungen und schließlich zehn Logits sowie zehn Softmax-Werte. Die konkrete Zahlenfolge hängt von den trainierten Gewichten ab und wird deshalb nicht vor einem tatsächlichen Lauf behauptet. Das Skript speichert außerdem korrekte und falsche Testvorhersagen zur Sichtprüfung.

## 5. Lernprozess (AP5)

Für ein Bild mit Klassenindex $y$ und vorhergesagter Wahrscheinlichkeit $p_y$ minimiert das Modell die Sparse Categorical Cross-Entropy:

$$
\mathcal{L}=-\frac{1}{B}\sum_{i=1}^{B}\log p_{i,y_i},
$$

wobei $B$ die Batchgröße und $y_i$ das ganzzahlige Klassenlabel des Beispiels $i$ ist. Hohe Wahrscheinlichkeit auf der richtigen Klasse verringert den Verlust; eine falsche oder geringe Wahrscheinlichkeit erhöht ihn.

Backpropagation wendet die Kettenregel von der Verlustfunktion rückwärts durch Softmax, Dense-, Flatten-, Pooling- und Faltungsschichten an. Sie berechnet Gradienten der trainierbaren Gewichte und Biases; die Hyperparameter werden dadurch nicht automatisch geändert. Adam nutzt diese Gradienten, um die Parameter schrittweise anzupassen. Eine Epoche ist ein Durchlauf durch alle Trainingsbeispiele; ein Batch ist die Teilmenge, deren Verlustgradient für einen Optimierungsschritt zusammengefasst wird.

Im Experiment sind Optimierer Adam mit Lernrate $0{,}001$, Batchgröße 64 und 15 Epochen festgelegt. Eine zu hohe Lernrate kann Updates instabil machen, eine zu niedrige den Lernfortschritt verlangsamen. Kleinere Batches erzeugen häufig stärker schwankende Gradienten und mehr Updates pro Epoche; größere Batches glätten sie, benötigen aber mehr Speicher. Validierungs-Loss und -Accuracy werden pro Epoche beobachtet. Der Testdatensatz wird nur für die abschließende Evaluation verwendet.

## 6. Implementierung und Validierung (AP6)

### 6.1 Ausführung und Reproduzierbarkeit

Das Skript nutzt TensorFlow/Keras, weil das Repository dieses Framework bereits vorsieht und Keras CIFAR-10 direkt laden kann. Es setzt Seed 42 für Python-/NumPy-/TensorFlow-Zufall, dokumentiert Python- und Bibliotheksversionen sowie die Datenaufteilung und verwendet keine GPU-Annahme.

```bash
python -m pip install -r requirements.txt
python src/training/run_cifar10_experiment.py
```

Beim ersten Start lädt Keras CIFAR-10 gegebenenfalls herunter. Das Training dauert je nach CPU unterschiedlich lange. Das Skript prüft die Gesamtparameterzahl auf 167.562, gibt `model.summary()` aus und protokolliert die Testmetriken. Es erzeugt `results/plots/cifar10_classes.png`, `results/plots/training_curves.png`, `results/plots/test_predictions.png` und `results/metrics/experiment.json`. Der JSON-Bericht hält unter anderem Konfiguration, Versionen, Aufteilungsgrößen und tatsächliche Testmetriken fest.

### 6.2 Ergebnisprotokoll

Die folgenden Werte sind nach dem Ausführen des Skripts aus dessen Ausgabe bzw. `results/metrics/experiment.json` einzutragen. Vor diesem Lauf liegen keine empirischen Ergebnisse vor.

| Messgröße | Ergebnis |
|---|---:|
| Trainings-/Validierungsbilder | 45.000 / 5.000 |
| Epochen / Batchgröße / Lernrate | 15 / 64 / 0,001 |
| Test-Loss | *nach Lauf ergänzen* |
| Test-Accuracy | *nach Lauf ergänzen* |
| Bibliotheksversionen | *im JSON-Artefakt dokumentiert* |

Lernkurven sind gemeinsam zu interpretieren: Sinkender Trainingsverlust bei gleichzeitig steigendem Validierungsverlust ist ein Hinweis auf Überanpassung. Bleiben beide Verluste hoch, kann das Modell unterangepasst sein oder unzureichend optimiert werden. Eine einzelne Test-Accuracy beschreibt die Leistung auf diesem Testsplit, aber nicht die Ursachen einzelner Fehler oder die Güte der Wahrscheinlichkeitskalibrierung.

### 6.3 Abgleich mit der Theorie und Grenzen

Die Modellzusammenfassung und der Parametercheck bestätigen nach dem Lauf, ob die Shapes und 167.562 Parameter der Rechnung entsprechen. Eine Abweichung wäre zuerst auf Datenformat, Padding, Pooling- oder Dense-Konfiguration zu prüfen. Die Lernkurven und Beispiele zeigen anschließend, ob die kompakte Architektur CIFAR-10-Merkmale ausreichend lernt und welche Klassen sie verwechselt.

Das Modell ist ein kleines Baseline-CNN: Es enthält weder Batch-Normalisierung noch Dropout oder Datenaugmentation und nutzt Flatten mit einer voll verbundenen Schicht. Es kann daher gegenüber moderneren oder regularisierten Architekturen eine begrenzte Generalisierung zeigen. Max-Pooling und `valid`-Faltungen reduzieren Auflösung und Randinformation; Softmax-Werte allein belegen keine kalibrierte Unsicherheit. Ergebnisse sind zudem an Seed, Softwareversionen und Hardware gebunden und können trotz Seed zwischen Plattformen leicht variieren.

**Abbildung 3.** Trainings- und Validierungsverläufe für Loss und Accuracy. Erzeugt durch das Skript.

![Trainings- und Validierungskurven](../../results/plots/training_curves.png)

**Abbildung 4.** Beispiele korrekter und falscher Klassifikationen aus der abschließenden Testauswertung. Erzeugt durch das Skript.

![Testvorhersagen](../../results/plots/test_predictions.png)

## 7. Vertiefung: Klassifikation und Trainingsverhalten (Team C)

Die letzte Dense-Schicht bildet die 64 gelernten globalen Merkmale auf zehn Logits ab. Softmax exponentiert diese Werte und normiert sie; deshalb summieren sich die Ausgaben auf 1. Eine größere Logit-Differenz führt zu einer konzentrierteren Verteilung. Für die Entscheidung genügt $\arg\max$; die Wahrscheinlichkeitswerte liefern zusätzlich Information darüber, wie stark die Klassen relativ bewertet werden. Sie sind jedoch ohne Kalibrierungsanalyse nicht automatisch verlässliche Konfidenzen.

Die Lernkurve soll nicht allein anhand der Trainings-Accuracy beurteilt werden. Verbessert sich die Trainingsleistung weiter, während sich Validierungs-Loss oder -Accuracy verschlechtern, passt sich das Netz zunehmend den Trainingsbeispielen an. Weichen beide Kurven kaum voneinander ab und bleiben auf schwachem Niveau, spricht das eher für Unteranpassung. Eine Lücke zwischen Trainings- und Validierungsleistung weist auf begrenzte Generalisierung hin; sie quantifiziert aber nicht, welche Bildmerkmale ursächlich sind. Die finale Testauswertung dient als vom Training und der Modellauswahl getrennte Schätzung und wird genau einmal nach Festlegung der Konfiguration berichtet.

Für die Fehleranalyse zeigt das Skript einige korrekt und falsch klassifizierte Testbilder mit wahrer Klasse, vorhergesagter Klasse und maximaler Softmax-Wahrscheinlichkeit. Verwechslungen zwischen visuell ähnlichen Klassen sind bei kleinen 32 × 32-Bildern plausibel. Das Beispiel macht außerdem eine Grenze sichtbar: Eine hohe maximale Wahrscheinlichkeit kann dennoch einer falschen Klasse zugeordnet sein. Die tatsächliche Interpretation muss nach Ausführung mit den gespeicherten Beispielen und Kennzahlen ergänzt werden.

## Quellen

- Krizhevsky, A. (2009). *Learning Multiple Layers of Features from Tiny Images.* CIFAR-10-Datensatz und Beschreibung: [University of Toronto](https://www.cs.toronto.edu/~kriz/cifar.html).
- Goodfellow, I., Bengio, Y. & Courville, A. (2016). *Deep Learning.* MIT Press, insbesondere Kapitel 6 und 8: [deeplearningbook.org](https://www.deeplearningbook.org/).
- TensorFlow. *CIFAR-10 dataset* und Keras API: [tensorflow.org](https://www.tensorflow.org/api_docs/python/tf/keras/datasets/cifar10).
