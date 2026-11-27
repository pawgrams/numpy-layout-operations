# 🧊 NumPy Layout-Operationen

35 Beispiele für Layout-Operationen auf NumPy-Arrays von 2D bis 6D: Transponieren, Reshape, SwapAxes, MoveAxis, Achsen hinzufügen und entfernen, Slicing. Jeder Schritt erscheint als 3D-Plot zum Durchklicken.

## Grundlegendes

<h3><details><summary>&nbsp;<b>Reminder</b></summary><h6>

```
- Links (äußere Dimension)
- Rechts (innere Dimension)
- Variablennamen hier entsprechend gestaltet
```
```
- _2x3x5 hat den Shape (2, 3, 5)
- Kürzel in den Beispielen: 5F:3D = 5 Features (innerste Dimension), 3 Dimensionen
```

</h6></details></h3>
<h3><details><summary>&nbsp;<b>Anwendungsfälle für Layout-Operationen</b></summary><h6>

```
- Achsenanordnung für korrektes Broadcasting
- Matrixtransposition für lineare Algebra (Zeilen/Spalten-Tausch)
- Shape-Anpassung an API-/Pipeline-Schemata (zB (n_samples, n_features))
- Batch-Reorganisation für Training/Inference
- Flattening: Umwandlung in 1D-Feature-Vektoren für ML/NN-Pipelines
- Parallelisierung durch Datenaufteilung (Verarbeitung auf mehreren Prozessoren)
- Transposition für Visualisierung (Achsenanpassung für Plots)
- Formatkonvertierung für Datenimport/-export (inkl. Checkpoints, Serialisierung)
- Layout-Transformation von Bilddaten
- Speicherlayout-Optimierung (Cache-Lokalität)
- Strukturinspektion zur Mustererkennung (Debugging)
- Anpassung an Library-Konventionen (unterschiedliche Tensor-Layouts)
```

</h6></details></h3>
<h3><details><summary>&nbsp;<b>Infos zu Punkten im Plot</b></summary><h6>

```
- Die farbigen Punkte sind immer die innerste Dimension (Werte)
- Die Wertigkeit der Punkte wird durch die Farbe beschrieben
- gelb=1, violet=0, und alles dazwischen
- Die anderen Dims strukturieren/ordnen die Punkte lediglich anders an
```

</h6></details></h3>
<h3><details><summary>&nbsp;<b>Infos zur visuellen Dimensionalität</b></summary><h6>

```
- Objekt ist flexibel: theoretisch keine Grenze in höhere Dimensionen
- Praktische Grenzen: Platz im Würfel, Fenster und RAM
- Darstellung durch Stapelung im 3D-Würfel, z.B.
```
```
Punkt                     =  0D
Punktreihe                += 1D
Stapel aus Punktreihen    += 1D
Stapel aus Reihen         += 1D
Reihe  aus Flächen        += 1D
Stapel aus Flächen        += 1D
Reihe  aus Blöcken        += 1D
Stapel aus Blöcken        += 1D
...
```

</h6></details></h3>
<h3><details><summary>&nbsp;<b>Beispiel-Arrays</b></summary><h6>

```python
_5x4 = [[1, 2, 3, 4],
        [1, 2, 3, 4],
        [1, 2, 3, 4],
        [1, 2, 3, 4],
        [1, 2, 3, 4]];

_5x4 = np.array(_5x4)

_2x3x5 = np.array([[[1,2,3,4,5]] *3] *2)

_4x2x5x3 = np.array([[[[1, 2, 3]] *5] *2] *4)

_2x4x5x3x4 = np.array([[[[[1,2,3,4]] *3] *5] *4] *2)
```

</h6></details></h3>

---

## Anleitung

<h3><details><summary>&nbsp;<b>✅ Voraussetzungen</b></summary><h6>

```
- Python 3
- numpy
- matplotlib
```
```
pip install numpy matplotlib
```

</h6></details></h3>
<h3><details><summary>&nbsp;<b>1️⃣ STARTEN</b></summary><h6>

```
python _layout_ops.py
```
```
- Beide Dateien liegen im selben Ordner
- Jeder Schritt öffnet einen 3D-Plot im Fenster "tensor3d_viewer"
- Die Konsole nennt zu jedem Schritt Beispielnummer und Shapes
```

</h6></details></h3>
<h3><details><summary>&nbsp;<b>2️⃣ DURCHKLICKEN</b></summary><h6>

```
Button        Wirkung
----------    ------------------------------------------
Weiter >>     Nächster Schritt
<< Zurück     Vorheriger Schritt
Reset View    Ausgangsansicht wiederherstellen
```
```
- Der Plot lässt sich mit der Maus drehen
- Abschnitte einzeln abschalten: im Code `if True:` auf `if False:` setzen (SHOW AN/AUS)
```

</h6></details></h3>

---

## Operationen

<h3><details><summary>&nbsp;<b>Transponieren</b></summary><h6>

```
- Aus Zeilen werden Spalten und aus Spalten werden Zeilen
- Dimensionen werden also invertiert (von innen nach außen)
- In Numpy mit der '.T' Property
```
```python
_4x5 = _5x4.T                                 # (5, 4) → (4, 5)
_5x3x2 = _2x3x5.T                             # (2, 3, 5) → (5, 3, 2)
_3x5x2x4 = _4x2x5x3.T                         # (4, 2, 5, 3) → (3, 5, 2, 4)
_4x3x5x4x2 = _2x4x5x3x4.T                     # (2, 4, 5, 3, 4) → (4, 3, 5, 4, 2)
```

</h6></details></h3>
<h3><details><summary>&nbsp;<b>Transponieren (via .transpose() Methode)</b></summary><h6>

```
- Achsenindizes manuell auf neue Positionen verteilen
- Die Zahlen, die wir in .transpose() angeben, sagen welche Achse wir setzen (alter Index)
- Positionen an die wir diese Zahlen setzen, entscheiden wo die Achse landet (neuer Index)
- Bei .transpose() muss man alle Achsenindizes übergeben
```
```python
_4x5 = _5x4.transpose(1,0)                    # (5, 4) → (4, 5)
_5x2x3 = _2x3x5.transpose(2,0,1)              # (2, 3, 5) → (5, 2, 3)
_2x3x5 = _5x2x3.transpose(1,2,0)              # (5, 2, 3) → (2, 3, 5)
_2x4x3x5 = _4x2x5x3.transpose(1,0,3,2)        # (4, 2, 5, 3) → (2, 4, 3, 5)
_4x3x5x4x2 = _2x4x5x3x4.transpose(4,3,2,1,0)  # (2, 4, 5, 3, 4) → (4, 3, 5, 4, 2)
```

</h6></details></h3>
<h3><details><summary>&nbsp;<b>Reshape</b></summary><h6>

```
- Daten auf weniger Dimensionen herunterbrechen (Flatten)
- oder Daten in Dimensionen splitten (mehr Dimensionen)
- .reshape(-1) -> bedeutet auf nur eine einzige Dimension reduzieren (negativ -> 1 dim bleibt)
- ansonsten müssen wir konkreten shape übergeben in den wir strukturieren wollen
- Als Basis zur Restrukturierung nutzt .reshape() immer das flat object
- Hat den Vorteil, dass wir aus jedem Shape zurück in Original Shape finden können
```
```
‼️ CAUTION: Aufpassen, dass Itemanzahl der inneren Dimension durch Original Features teilbar ist
```
```python
shape = np.shape(_2x3x5)
_30 = _2x3x5.reshape(-1)                      # (2, 3, 5) → (30,)
_6x5 = _30.reshape(6, 5)                      # (30,) → (6, 5)
_5x6 = _6x5.reshape(5, 6)                     # (6, 5) → (5, 6)
_3x10 = _5x6.reshape(3, 10)                   # (5, 6) → (3, 10)
_10x3 = _5x6.reshape(10, 3)                   # (5, 6) → (10, 3)
_2x3x5 = _10x3.reshape(*shape)                # (10, 3) → (2, 3, 5)

# FLATTEN GEHT AUCH SO :-)
_30 = _2x3x5.flatten()                        # (2, 3, 5) → (30,)
```

</h6></details></h3>
<h3><details><summary>&nbsp;<b>SwapAxes</b></summary><h6>

```
- zwei Achsen werden vertauscht
- also wie beim Transponieren, aber nur für zwei Achsen
- Bei 2D also selber Effekt wie bei Transpose
- Bei mehr als 2D aber nur Teil-Inversion
- Mehr als zwei Achsen tauschen geht innerhalb eines Methodenaufrufes nicht
- Reihenfolge der übergebenen Achsenindizes ist egal
- Übergibt man in einem Aufruf zwei Mal selben Achsenindex -> kein error, keine änderung
```
```python
_4x5 = np.swapaxes(_5x4, 0,1)                 # (5, 4) → (4, 5)
_2x5x3 = np.swapaxes(_2x3x5, 1,2)             # (2, 3, 5) → (2, 5, 3)
_2x3x5 = np.swapaxes(_2x5x3, 2,1)             # (2, 5, 3) → (2, 3, 5)
_2x3x5x4x4 = np.swapaxes(_2x4x5x3x4, 1,3)     # (2, 4, 5, 3, 4) → (2, 3, 5, 4, 4)
```

</h6></details></h3>
<h3><details><summary>&nbsp;<b>MoveAxis</b></summary><h6>

```
- Eine Achse auf eine andere Dimension verschieben
- Andere Achsen verschieben sich auf Basis dessen (sofern betroffen)
- Bei 2D selbes Resultat wie nach Transpose
- Ab 3D ist eigentliches Verhalten erst spürbar
- -1 dynamisch als letzter Achsenindex verwendbar (egal wie viele Dimensionen)
- Das Verschieben der übrigen Achsen verhält sich wie .insert() bei Python Listen
```
```
- Erste Achse die wir als Argument übergeben, ist jene, die wir verschieben
- Zweite Achse die wir als Argument übergeben, ist jene auf die wir platzieren
```
```python
# Innerste auf Äußerste Achse verschieben
_5x2x3 = np.moveaxis(_2x3x5, 2,0)             # (2, 3, 5) → (5, 2, 3)
_3x5x2 = np.moveaxis(_5x2x3, 2,0)             # (5, 2, 3) → (3, 5, 2)
_2x3x5 = np.moveaxis(_3x5x2,-1,0)             # (3, 5, 2) → (2, 3, 5)

# Äußerste auf Innerste Achse verschieben
_2x5x3x4 = np.moveaxis(_4x2x5x3, 0,3)         # (4, 2, 5, 3) → (2, 5, 3, 4)
# _2x5x3x4 = np.moveaxis(_4x2x5x3, 0, -1)     # alternativ

_2x3x4x5x4 = np.moveaxis(_2x4x5x3x4, 3,1)     # (2, 4, 5, 3, 4) → (2, 3, 4, 5, 4)
```

</h6></details></h3>
<h3><details><summary>&nbsp;<b>Add & Remove Inner Axis</b></summary><h6>

```
- Erhöht Objekt um eine Dimension, indem ganz innen eine neue Dimension hinzugefügt wird
- Sorgt dafür, dass:
  - statt mehrere Features in einer Dimension liegen
  - jedes Feature einzeln/allein in der inneren Dimension liegt
```
```
Vereinfachtes Beispiel bei einem Vektor: 1D -> 2D  ... Shape(3,) -> Shape(3,1)
- Statt: [feat0,   feat1,   feat2]
- So:   [[feat0], [feat1], [feat2]] ...  ist nun eine Matrix
```
```
- Nutzt man für Shape-Kompatibilität, um broadcasten zu können
- Remember: Hat eine Dimension 1 Item, dann ist sie kompatibel
```
```
Im Plot äußert sich der Effekt visuell, durch:
- die fehlenden Linien zwischen den Features
- Das Wandern aller vorherigen Dimensionen auf die nächst höhere Dimension
```
```
ADD:       my_array[..., None]
..., None  bewirkt, dass alle aktuellen Dimensionen unberührt bleiben
, None     bewirkt, dass ganz innen eine neue Dimension hinzugefügt wird
```
```
REMOVE:    my_array[..., 0]
..., 0     bewirkt, dass alle aktuellen Dimensionen (außer die innerste) unberührt bleiben
, 0        bewirkt, dass die innerste Dimension aufgelöst wird
```
```python
_5x4x1 = _5x4[..., None]                      # (5, 4) → (5, 4, 1)
_5x4 = _5x4x1[..., 0]                         # (5, 4, 1) → (5, 4)
_2x4x5x3x4x1 = _2x4x5x3x4[..., None]          # (2, 4, 5, 3, 4) → (2, 4, 5, 3, 4, 1)
```

</h6></details></h3>
<h3><details><summary>&nbsp;<b>Add & Remove Outer Axis</b></summary><h6>

```
my_array[None, ...]
```
```
- Erhöht Objekt um eine Dimension, indem ganz außen eine neue Dimension hinzugefügt wird
- Sorgt dafür, dass ganzes Object von einer weiteren Dimension ummantelt wird
```
```
Vereinfachtes Beispiel bei einem Vektor: 1D -> 2D  ... Shape(3,) -> Shape(1,3)
- Statt: [feat0,   feat1,   feat2]
- So:   [[feat0,   feat1,   feat2]] ...  ist nun eine Matrix
```
```
Anwendungsfälle, z.B.
- Vorbereitung einer Batch-Dimension für das Training (erwartet Achse bei Index 0 = 1 Item)
- Tensor-Verkettung: Vorbereitung für das Stapeln von Tensoren
- Für Broadcasting wäre Add aber redundant (macht Numpy automatisch)
```
```
Im Plot äußert sich das visuell:
- hier z.T. kaum und der Plot bleibt eher gleich (ab 3D)
- Die transparente Außenhülle zeigt aber geringe Veränderungen
- Mehr Opacity -> zusätzliche "Außenhülle"
```
```python
_1x5x4 = _5x4[None, ...]                      # (5, 4) → (1, 5, 4)
_5x4 = _1x5x4[0, ...]                         # (1, 5, 4) → (5, 4)
_1x2x4x5x3x4 = _2x4x5x3x4[None, ...]          # (2, 4, 5, 3, 4) → (1, 2, 4, 5, 3, 4)
```

</h6></details></h3>
<h3><details><summary>&nbsp;<b>Add & Remove Axis at Index</b></summary><h6>

```
my_array[:, None, ...]      ->  fügt Achse bei Index 1 ein
my_array[:, 0, ...]         ->  Entfernt Achse bei Index 1
my_array[:, None, :]        ->  fügt Achse bei Index 1 ein (aber Shape muss Rank 2 haben)
my_array[:, None, :, :]     ->  fügt Achse bei Index 1 ein (aber Shape muss Rank 3 haben)
```
```
my_array[:, :, None, ...]   ->  fügt Achse bei Index 2 ein
my_array[:, :, 0, ...]      ->  Entfernt Achse bei Index 2
my_array[:, :, None, :]     ->  fügt Achse bei Index 2 ein (aber Shape muss Rank 3 haben)
my_array[:, :, None, :, :]  ->  fügt Achse bei Index 2 ein (aber Shape muss Rank 4 haben)
```
```python
_5x1x4 = _5x4[:,None,...]                     # (5, 4) → (5, 1, 4)
_5x4 = _5x1x4[:,0,...]                        # (5, 1, 4) → (5, 4)
_4x2x1x5x3 = _4x2x5x3[:,:,None,...]           # (4, 2, 5, 3) → (4, 2, 1, 5, 3)
_2x4x5x3x1x4 = _2x4x5x3x4[...,None,:]         # (2, 4, 5, 3, 4) → (2, 4, 5, 3, 1, 4)
```

</h6></details></h3>
<h3><details><summary>&nbsp;<b>Slice & Add Item(s) at Dim</b></summary><h6>

```
- Wir können auch bei spezifischen Dims bestimmte Items entfernen / appenden / inserten
- Dies erreichen wir durch:
  a) Ansteuern der Ziel-Dim (Wie in "Add & Remove Axis at Index")
  b) und dort mit klassischem Python-Slicing Werte entfernen -> startindex:endindex
  c) und Erstellen eines neuen Objektes aus Nullen, aber mit Zielshape
  d) und Ersetzen der Werte bei Ziel-Dim und Zielindizes
  e) und ggf. auch Item Reihenfolge invertieren und mit Schrittweite lesen -> ::-stepwidth
```
```python
# Items in spezifischer Dim entfernen
_5x2 = _5x4[...,0:2]                          # (5, 4) → (5, 2)

# Items in spezifischer Dim hinzufügen (zuerst neues Objekt mit Nullen erstellen)
_5x3 = np.zeros((_5x2.shape[0], 3))           # (5, 3)
_5x3[...,0:2] = _5x2
_5x3[...,2] = 10

# Item in spezifischer Dim entfernen
_2x2x5 = _2x3x5[:,1:,:]                       # (2, 3, 5) → (2, 2, 5)

# Items in spezifischer Dim hinzufügen (zuerst neues Objekt mit Nullen erstellen)
_2x4x5 = np.zeros((2, 4, 5))                  # (2, 4, 5)
_2x4x5[:,2:,:] = _2x2x5
_2x4x5[:,:2,:] = np.array([10, 20])[:, None, None]

# Reverse Item Order at D1                    # Alternativ [...,::-1,:] oder [:,::-1,...]
_2x4x5 = _2x4x5[:,::-1,:]

# Item Schrittweite 2 at D2                   # Alternativ [...,::2] aber nur bei 3D
_2x4x3 = _2x4x5[:,:,::2]                      # (2, 4, 5) → (2, 4, 3)
```

</h6></details></h3>
<h3><details><summary>&nbsp;<b>Fazit zu Syntax [:,:,:,...] bzw. [...,:,:,:]</b></summary><h6>

```
,     Komma bedeutet "Nächste Dimension"
:     Ein Doppelpunkt allein darin bedeutet "Alle Items in dieser Dim lesen"
::    Zwei Doppelpunkte darin bedeuten "Schrittweite und/oder Reverse Read ankündigen"
...   Drei Punkte bedeuten "Überspringe alle Dims die dort nicht explizit angesteuert werden"
```
```
- Folgendes ist z.B. ebenfalls möglich: [:,:,...,:,:] heisst -> außen je zwei Dims explizit ansteuern
- Syntax für Slicing/Reverse/Stepwidth kann auch auf mehrere Dims verwendet werden z.B. [::-1,...,::2]
```

</h6></details></h3>

---

## Abbildungen

<h3><details><summary>&nbsp;<b>Original (2, 3, 5)</b></summary><h6>

![3D-Plot eines NumPy-Arrays mit Shape (2, 3, 5)](assets/01-original-2x3x5.png)

</h6></details></h3>
<h3><details><summary>&nbsp;<b>Transponieren: (2, 3, 5).T → (5, 3, 2)</b></summary><h6>

![3D-Plot nach dem Transponieren mit Shape (5, 3, 2)](assets/02-transpose-5x3x2.png)

</h6></details></h3>
<h3><details><summary>&nbsp;<b>Reshape: (2, 3, 5).reshape(-1) → (30,)</b></summary><h6>

![3D-Plot nach reshape(-1) mit Shape (30,)](assets/03-reshape-flat-30.png)

</h6></details></h3>
<h3><details><summary>&nbsp;<b>MoveAxis: np.moveaxis(_2x3x5, 2,0) → (5, 2, 3)</b></summary><h6>

![3D-Plot nach moveaxis mit Shape (5, 2, 3)](assets/04-moveaxis-5x2x3.png)

</h6></details></h3>
<h3><details><summary>&nbsp;<b>Add Inner Axis: (2, 3, 5)[..., None] → (2, 3, 5, 1)</b></summary><h6>

![3D-Plot mit neuer innerer Achse und Shape (2, 3, 5, 1)](assets/05-inner-axis-2x3x5x1.png)

</h6></details></h3>
<h3><details><summary>&nbsp;<b>5D-Tensor (2, 4, 5, 3, 4)</b></summary><h6>

![3D-Plot eines 5D-Tensors mit Shape (2, 4, 5, 3, 4)](assets/06-5d-tensor-2x4x5x3x4.png)

</h6></details></h3>

---

## Weiteres

<h3><details><summary>&nbsp;<b>Dateien</b></summary><h6>

```
Datei             Aufgabe
--------------    ----------------------------------------------------------
_layout_ops.py    Die 35 Beispiele, gruppiert nach Operation
layout_plot.py    3D-Viewer, dient nur der unterstützenden Visualisierung
```

</h6></details></h3>
