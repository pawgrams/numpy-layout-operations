######################################################################################################
# L A Y O U T   O P E R A T O N E N
######################################################################################################
from layout_plot import _plot
import numpy as np
np.set_printoptions(precision=4, suppress=True, formatter={'float_kind':lambda x: f"{x:.4f}"})
######################################################################################################
# :-)   :-)   :-)   :-)   :-)   :-)   :-)   :-)   :-)   :-)   :-)   :-)   :-)   :-)   :-)   :-)   :-)   
######################################################################################################

# REMINDER: 
    # Links (äußere Dimension)
    # Rechts (innere Dimension)
    # Variablennamen hier entsprechend gestaltet

#------------------------------------------------------------------------------------------
# INFOS ZU PUNKTEN IM PLOT
    # Die farbigen Punkte sind immer die innerste Dimension (Werte)
    # Die Wertigkeit der Punkte wird durch die Farbe beschrieben
    # gelb=1, violet=0, und alles dazwischen
    # Die anderen Dims strukturieren/ordnen die Punkte lediglich anders an
#------------------------------------------------------------------------------------------

# INFOS ZUR VISUELLER DIMENSIONALITÄT
    # Objekt ist flexibel: theoretisch keine Grenze in höhere Dimensionen 
    # Praktische Grenzen: Platz im Würfel, Fenster und RAM
    # Darstellung durch Stapelung im 3D-Würfel, z.B.
        # Punkt                     =  0D
        # Punktreihe                += 1D
        # Stapel aus Punktreihen    += 1D
        # Stapel aus Reihen         += 1D
        # Reihe  aus Flächen        += 1D
        # Stapel aus Flächen        += 1D
        # Reihe  aus Blöcken        += 1D
        # Stapel aus Blöcken        += 1D
        # ...

#------------------------------------------------------------------------------------------

# ANWENDUNGSFÄLLE FÜR LAYOUT-OPERATIONEN
    # Achsenanordnung für korrektes Broadcasting
    # Matrixtransposition für lineare Algebra (Zeilen/Spalten-Tausch)
    # Shape-Anpassung an API-/Pipeline-Schemata (zB (n_samples, n_features))
    # Batch-Reorganisation für Training/Inference
    # Flattening: Umwandlung in 1D-Feature-Vektoren für ML/NN-Pipelines
    # Parallelisierung durch Datenaufteilung (Verarbeitung auf mehreren Prozessoren)
    # Transposition für Visualisierung (Achsenanpassung für Plots)
    # Formatkonvertierung für Datenimport/-export (inkl. Checkpoints, Serialisierung)
    # Layout-Transformation von Bilddaten
    # Speicherlayout-Optimierung (Cache-Lokalität)
    # Strukturinspektion zur Mustererkennung (Debugging)
    # Anpassung an Library-Konventionen (unterschiedliche Tensor-Layouts)

#------------------------------------------------------------------------------------------

_5x4 = [[1, 2, 3, 4],
        [1, 2, 3, 4],
        [1, 2, 3, 4],
        [1, 2, 3, 4],
        [1, 2, 3, 4]]; 

_5x4 = np.array(_5x4)

_2x3x5 = np.array([[[1,2,3,4,5]] *3] *2)

_4x2x5x3 = np.array([[[[1, 2, 3]] *5] *2] *4)

_2x4x5x3x4 = np.array([[[[[1,2,3,4]] *3] *5] *4] *2)

print("-" * 100)

######################################################################################################
print("TRANSPONIEREN")
######################################################################################################
# Aus Zeilen werden Spalten und aus Spalten werden Zeilen
# Dimensionen werden also invertiert (von innen nach außen)
# In Numpy mit der '.T' Property
######################################################################################################

if True: # ===================================================> # SHOW AN/AUS

    # Beispiel 1: Transponieren (4F:2D)
    _5x4 = _5x4;                                                _plot(_5x4, f"Bsp1 (Original):  {np.shape(_5x4)}")
    _4x5  = _5x4.T;                                             _plot(_4x5, f"Bsp1 (Transpose):  {np.shape(_5x4)}.T → {np.shape(_4x5)}")
    _5x4 = _4x5.T;                                              _plot(_5x4, f"Bsp1 (Transpose):  {np.shape(_5x4)}   ← {np.shape(_4x5)}.T")

    # Beispiel 2: Transponieren (5F:3D)
    _2x3x5 = _2x3x5;                                            _plot(_2x3x5, f"Bsp2 (Original):  {np.shape(_2x3x5)}")
    _5x3x2 = _2x3x5.T;                                          _plot(_5x3x2, f"Bsp2 (Transpose):  {np.shape(_2x3x5)}.T → {np.shape(_5x3x2)}")
    _2x3x5 = _5x3x2.T;                                          _plot(_2x3x5, f"Bsp2 (Transpose):  {np.shape(_2x3x5)}   ← {np.shape(_5x3x2)}.T")

    # Beispiel 3: Transponieren (3F:4D)
    _4x2x5x3 = _4x2x5x3;                                        _plot(_4x2x5x3, f"Bsp3 (Original):  {np.shape(_4x2x5x3)}")
    _3x5x2x4 = _4x2x5x3.T;                                      _plot(_3x5x2x4, f"Bsp3 (Transpose):  {np.shape(_4x2x5x3)}.T → {np.shape(_3x5x2x4)}")
    _4x2x5x3 = _3x5x2x4.T;                                      _plot(_4x2x5x3, f"Bsp3 (Transpose):  {np.shape(_4x2x5x3)}   ← {np.shape(_3x5x2x4)}.T")

    # Beispiel 4: Transponieren (4F:5D)
    _2x4x5x3x4 = _2x4x5x3x4;                                    _plot(_2x4x5x3x4, f"Bsp4 (Original):  {np.shape(_2x4x5x3x4)}")
    _4x3x5x4x2 = _2x4x5x3x4.T;                                  _plot(_4x3x5x4x2, f"Bsp4 (Transpose):  {np.shape(_2x4x5x3x4)}.T → {np.shape(_4x3x5x4x2)}")
    _2x4x5x3x4 = _4x3x5x4x2.T;                                  _plot(_2x4x5x3x4, f"Bsp4 (Transpose):  {np.shape(_2x4x5x3x4)}   ← {np.shape(_4x3x5x4x2)}.T")
    
######################################################################################################
print("TRANSPONIEREN (via .transpose() Methode)")
######################################################################################################
# Achsenindizies manuell auf neue Positionen verteilen
# Die Zahlen, die wir in .transpose() angeben, sagen welche Achse wir setzen (alter Index)
# Positionen an die wir diese Zahlen setzen, entscheiden wo die Achse landet (neuer Index)
# bei .transpose() muss man alle achsen indizies übergeben
######################################################################################################
    
if True: # ===================================================> # SHOW AN/AUS

    # Beispiel 5: Transponieren (4F:2D)
    _5x4 = _5x4;                                               _plot(_5x4, f"Bsp5 (Original):  {np.shape(_5x4)}")
    _4x5 = _5x4.transpose(1,0);                                _plot(_4x5, f"Bsp5 (Transpose):  {np.shape(_5x4)}.transpose(1,0) → {np.shape(_4x5)}")
    _5x4 = _4x5.transpose(1,0);                                _plot(_5x4, f"Bsp5 (Transpose):  {np.shape(_5x4)} ← {np.shape(_4x5)}.transpose(1,0)")

    # Beispiel 6: Transponieren (5F:3D)
    _2x3x5 = _2x3x5;                                            _plot(_2x3x5, f"Bsp6 (Original):  {np.shape(_2x3x5)}")
    _5x2x3 = _2x3x5.transpose(2,0,1);                           _plot(_5x2x3, f"Bsp6 (Transpose):  {np.shape(_2x3x5)}.transpose(2,0,1) → {np.shape(_5x2x3)}")
    _2x3x5 = _5x2x3.transpose(1,2,0);                           _plot(_2x3x5, f"Bsp6 (Transpose):  {np.shape(_2x3x5)} ← {np.shape(_5x2x3)}.transpose(1,2,0)")

    # Beispiel 7: Transponieren (3F:4D)
    _4x2x5x3 = _4x2x5x3;                                        _plot(_4x2x5x3, f"Bsp7 (Original):  {np.shape(_4x2x5x3)}")
    _2x4x3x5 = _4x2x5x3.transpose(1,0,3,2);                     _plot(_2x4x3x5, f"Bsp7 (Transpose):  {np.shape(_4x2x5x3)}.transpose(1,0,3,2) → {np.shape(_2x4x3x5)}")
    _4x2x5x3 = _2x4x3x5.transpose(1,0,3,2);                     _plot(_4x2x5x3, f"Bsp7 (Transpose):  {np.shape(_4x2x5x3)} ← {np.shape(_2x4x3x5)}.transpose(1,0,3,2)")
    
    # Beispiel 8: Transponieren (4F:5D)
    _2x4x5x3x4 = _2x4x5x3x4;                                    _plot(_2x4x5x3x4, f"Bsp8 (Original):  {np.shape(_2x4x5x3x4)}")
    _4x3x5x4x2 = _2x4x5x3x4.transpose(4,3,2,1,0);               _plot(_4x3x5x4x2, f"Bsp8 (Transpose):  {np.shape(_2x4x5x3x4)}.transpose(4,3,2,1,0) → {np.shape(_4x3x5x4x2)}")
    _2x4x5x3x4 = _4x3x5x4x2.transpose(4,3,2,1,0);               _plot(_2x4x5x3x4, f"Bsp8 (Transpose):  {np.shape(_2x4x5x3x4)} ← {np.shape(_4x3x5x4x2)}.transpose(4,3,2,1,0)")

    print("-" * 100) 

######################################################################################################
print("RESHAPE")
######################################################################################################
# Daten auf weniger Dimensionen herunterbrechen (Flatten)
# oder Daten in Dimensionen splitten (mehr Dimensionen)
# .reshape(-1) -> bedeutet auf nur eine einzige Dimension reduzieren (negativ -> 1 dim bleibt)
# ansonsten müssen wir konkreten shape übergeben in den wir strukturieren wollen
# Als Basis zur restrukturierung, nutzt .reshape() immer das flat object
# Hat den Vorteil, dass wir aus jedem Shape zurück in Original Shape finden können
# CAUTION: Aufpassen, dass Itemanzahl der Innere Dimension durch Original Features teilbar ist
######################################################################################################

if True: # ===================================================> # SHOW AN/AUS

    # Beispiel 9: Reshape (4F:2D)
    shape = np.shape(_5x4);                                     _plot(_5x4, f"Bsp9 (Original):  {np.shape(_5x4)}") 
    _20 = _5x4.reshape(-1);                                     _plot(_20,  f"Bsp9 (Reshape):  {np.shape(_5x4)}.reshape(-1) → {np.shape(_20)}")
    _5x4 = _20.reshape(*shape);                                 _plot(_5x4, f"Bsp9 (Reshape):  {np.shape(_5x4)} ← {np.shape(_20)}.reshape(5,4)")

    # Beispiel 10: Reshape (5F:3D)
    shape = np.shape(_2x3x5);                                   _plot(_2x3x5, f"Bsp10 (Original):  {np.shape(_2x3x5)}") 
    _30 = _2x3x5.reshape(-1);                                   _plot(_30, f"Bsp10 (Reshape):  {np.shape(_2x3x5)}.reshape(-1) → {np.shape(_30)}")
    _6x5 = _30.reshape(6, 5);                                   _plot(_6x5, f"Bsp10 (Reshape):  {np.shape(_6x5)} ← {np.shape(_30)}.reshape(6,5)")
    _5x6 = _6x5.reshape(5, 6);                                  _plot(_5x6, f"Bsp10 (Reshape):  {np.shape(_6x5)}.reshape(5,6) → {np.shape(_5x6)}")
    _3x10 = _5x6.reshape(3, 10);                                _plot(_3x10, f"Bsp10 (Reshape):  {np.shape(_3x10)} ← {np.shape(_5x6)}.reshape(3,10)")
    _10x3 = _5x6.reshape(10, 3);                                _plot(_10x3, f"Bsp10 (Reshape):  {np.shape(_3x10)}.reshape(10,3) → {np.shape(_10x3)}")
    _2x3x5 = _10x3.reshape(*shape);                             _plot(_2x3x5, f"Bsp10 (Reshape):  {np.shape(_2x3x5)} ← {np.shape(_10x3)}.reshape(2,3,5)")

    # FLATTEN GEHT AUCH SO :-)
    _30 = _2x3x5.flatten();                                     _plot(_30, f"Bsp10 (Reshape):  {np.shape(_2x3x5)}.flatten() → {np.shape(_30)})")                
    _2x3x5 = _30.reshape(*shape);                               _plot(_2x3x5, f"Bsp10 (Reshape):  {np.shape(_2x3x5)} ← {np.shape(_10x3)}.reshape(2,3,5)")

    print("-" * 100)

######################################################################################################
print("SWAPAXES")
######################################################################################################
# zwei Achsen werden vertauscht
# also wie beim Transponieren, aber nur für zwei Achsen
# Bei 2D also selber Effekt wie bei Transpose
# Bei mehr als 2D aber nur Teil-Inversion
# Mehr als zwei Achsen tauschen geht innerhalb eines Methodenaufrufes nicht
# Reihenfolge der übergebenen Achsenindizies ist egal
# Übergibt man in einem Aufruf zwei Mal selben Achsenindex -> kein error, keine änderung
######################################################################################################

if True: # ===================================================> # SHOW AN/AUS
    
    # Beispiel 11: SwapAxes (4F:2D)
    _5x4 = _5x4;                                                _plot(_5x4, f"Bsp11 (Original):  {np.shape(_5x4)}") 
    _4x5 = np.swapaxes(_5x4, 0,1);                              _plot(_4x5, f"Bsp11 (SwapAxes):  {np.shape(_5x4)}.swapaxes(0,1) → {np.shape(_4x5)}")
    _5x4 = np.swapaxes(_4x5, 0,1);                              _plot(_5x4, f"Bsp11 (SwapAxes):  {np.shape(_5x4)} ← {np.shape(_4x5)}.swapaxes(0,1)")

    # Beispiel 12: SwapAxes (5F:3D)
    shape = np.shape(_2x3x5);                                   _plot(_2x3x5, f"Bsp12 (Original):  {np.shape(_2x3x5)}")
    _2x5x3 = np.swapaxes(_2x3x5, 1,2);                          _plot(_2x5x3, f"Bsp12 (SwapAxes):  {np.shape(_2x3x5)}.swapaxes(1,2) → {np.shape(_2x5x3)}")
    _2x3x5 = np.swapaxes(_2x5x3, 2,1);                          _plot(_2x3x5, f"Bsp12 (SwapAxes):  {np.shape(_2x3x5)} ← {np.shape(_2x5x3)}.swapaxes(1,2)")

    # Beispiel 13: SwapAxes (4F:5D)
    shape = np.shape(_2x4x5x3x4);                               _plot(_2x4x5x3x4, f"Bsp13 (Original):  {np.shape(_2x4x5x3x4)}")
    _2x3x5x4x4 = np.swapaxes(_2x4x5x3x4, 1,3);                  _plot(_2x3x5x4x4, f"Bsp13 (SwapAxes):  {np.shape(_2x4x5x3x4)}.swapaxes(1,3) → {np.shape(_2x3x5x4x4)}")
    _2x4x5x3x4 = np.swapaxes(_2x3x5x4x4, 1,3);                  _plot(_2x4x5x3x4, f"Bsp13 (SwapAxes):  {np.shape(_2x4x5x3x4)} ← {np.shape(_2x3x5x4x4)}.swapaxes(1,3)")

    print("-" * 100)


######################################################################################################
print("MOVEAXIS")
######################################################################################################
# Eine Achse auf eine andere Dimension verschieben
# Andere Achsen verschieben sich auf Basis dessen (sofern betroffen):
# Bei 2D selbes Resultat wie nach Transpose
# Ab 3D ist eigentliches Verhalten erst spürbar 
# -1 dynamisch als letzter Achsenindex verwendbar (egal wie viele Dimensionen)
# Das Verschieben der übrigen Achsen verhält sich wie .insert() bei Python Listen 
######################################################################################################

if True: # ===================================================> # SHOW AN/AUS

    # Hinweis:
    # Erste Achse die wir als Argument übergeben, ist jene, die wir verschieben
    # Zweite Achse die wir als Argument übergeben, ist jene auf die wir platzieren

    # Beispiel 14: MoveAxis (5F:3D)                             # Innerste auf Äußerste Achse verschieben
    _2x3x5 = _2x3x5;                                            _plot(_2x3x5, f"Bsp14 (Original):  {np.shape(_2x3x5)}")
    _5x2x3 = np.moveaxis(_2x3x5, 2,0);                          _plot(_5x2x3, f"Bsp14 (MoveAxis):  {np.shape(_2x3x5)}.moveaxis(2,0) → {np.shape(_5x2x3)}")
    _3x5x2 = np.moveaxis(_5x2x3, 2,0);                          _plot(_3x5x2, f"Bsp14 (MoveAxis):  {np.shape(_3x5x2)} ← {np.shape(_5x2x3)}.swapaxes(2,0)")
    _2x3x5 = np.moveaxis(_3x5x2,-1,0);                          _plot(_2x3x5, f"Bsp14 (MoveAxis):  {np.shape(_3x5x2)}.moveaxis(2,0) → {np.shape(_2x3x5)}")

    # Beispiel 15: MoveAxis (3F:4D)                             # Äußerste auf Innerste Achse verschieben
    _4x2x5x3 = _4x2x5x3;                                        _plot(_4x2x5x3, f"Bsp15 (Original):  {np.shape(_4x2x5x3)}")
    _2x5x3x4 = np.moveaxis(_4x2x5x3, 0,3);                      _plot(_2x5x3x4, f"Bsp15 (MoveAxis):  {np.shape(_4x2x5x3)}.moveaxis(0,3) → {np.shape(_2x5x3x4)}")      
    # _2x5x3x4 = np.moveaxis(_4x2x5x3, 0, -1)                   # alternativ
    _5x3x4x2 = np.moveaxis(_2x5x3x4, 0,3);                      _plot(_5x3x4x2, f"Bsp15 (MoveAxis):  {np.shape(_5x3x4x2)} ← {np.shape(_2x5x3x4)}.moveaxis(0,3)")
    _3x4x2x5 = np.moveaxis(_5x3x4x2, 0,3);                      _plot(_3x4x2x5, f"Bsp15 (MoveAxis):  {np.shape(_5x3x4x2)}.moveaxis(0,3) → {np.shape(_3x4x2x5)}")
    _4x2x5x3 = np.moveaxis(_3x4x2x5, 0,3);                      _plot(_4x2x5x3, f"Bsp15 (MoveAxis):  {np.shape(_4x2x5x3)} ← {np.shape(_3x4x2x5)}.moveaxis(0,3)")
    
    # Beispiel 16: MoveAxis (4F:5D)
    _2x4x5x3x4 = _2x4x5x3x4;                                    _plot(_2x4x5x3x4, f"Bsp16 (Original):  {np.shape(_2x4x5x3x4)}")
    _2x3x4x5x4 = np.moveaxis(_2x4x5x3x4, 3,1);                  _plot(_2x3x4x5x4, f"Bsp16 (MoveAxis):  {np.shape(_2x4x5x3x4)}.moveaxis(3,1) → {np.shape(_2x3x4x5x4)}")
    _2x4x5x4x3 = np.moveaxis(_2x3x4x5x4, 1,4);                  _plot(_2x4x5x4x3, f"Bsp16 (MoveAxis):  {np.shape(_2x4x5x4x3)}.moveaxis(3,1) ← {np.shape(_2x3x4x5x4)}.moveaxis(1,4)")


######################################################################################################
print("ADD & REMOVE INNER AXIS")
######################################################################################################
# Erhöht Objekt um eine Dimension, indem ganz innen eine neue Dimension hinzugefügt wird
# Sorgt dafür, dass:
    # statt mehrere Features in einer Dimension liegen
    # jedes Feature einzeln/allein in der innere Dimension liegt
#-----------------------------------------------------------------------------------------------------
# Vereinfachtes Beispiel bei einem Vektor: 1D -> 2D  ... Shape(3,) -> Shape(3,1)
    # Statt: [feat0,   feat1,   feat2]
    # So:   [[feat0], [feat1], [feat2]] ...  ist nun eine Matrix
#-----------------------------------------------------------------------------------------------------
# Nutzt man für Shape-Kompatibilität, um broadcasten zu können
# Remember: Hat eine Dimension 1 Items, dann ist sie kompatibel
#-----------------------------------------------------------------------------------------------------
# Im Plot äußert sich der Effekt visuell, durch: 
    # die fehlenden Linien zwischen den Features
    # Das wandern aller vorherigen Dimensionen auf die nächst höhere Dimension
#-----------------------------------------------------------------------------------------------------
# ADD:       my_array[..., None]
# ..., None  bewirkt, dass alle aktuellen Dimensionen unberührt bleiben
# , None     bewirkt, dass ganz innen eine neue Dimension hinzugefügt wird
#-----------------------------------------------------------------------------------------------------
# REMOVE:    my_array[..., 0]
# ..., 0     bewirkt, dass alle aktuellen Dimensionen (außer die innerste) unberührt bleiben
# , 0        bewirkt, dass die innerste Dimension aufgelöst wird
######################################################################################################

if True: # ===================================================> # SHOW AN/AUS

    # Beispiel 17: Add & Remove Inner Axis (4F:2D-> 3D)         # Neue Innere Achse hinzufügen und danach wieder entfernen
    _5x4 = _5x4;                                                _plot(_5x4, f"Bsp17 (Original):  {np.shape(_5x4)}") 
    _5x4x1 = _5x4[..., None];                                   _plot(_5x4x1, f"Bsp17 (Add Inner Axis):  {np.shape(_5x4)}[..., None] → {np.shape(_5x4x1)}")
    _5x4 = _5x4x1[..., 0];                                      _plot(_5x4, f"Bsp17 (Remove Inner Axis):  {np.shape(_5x4)} ← {np.shape(_5x4x1)}[..., 0]")
    
    # Beispiel 18: Add & Remove Inner Axis (5F:3D-> 4D)          # Neue Innere Achse hinzufügen und danach wieder entfernen
    _2x3x5 = _2x3x5;                                            _plot(_2x3x5, f"Bsp18 (Original):  {np.shape(_2x3x5)}")
    _2x3x5x1 = _2x3x5[..., None];                               _plot(_2x3x5x1, f"Bsp18 (Add Inner Axis):  {np.shape(_2x3x5)}[..., None] → {np.shape(_2x3x5x1)}")
    _2x3x5 = _2x3x5x1[..., 0];                                  _plot(_2x3x5, f"Bsp18 (Remove Inner Axis):  {np.shape(_2x3x5)} ← {np.shape(_2x3x5x1)}[..., 0]")
    
    # Beispiel 19: Add & Remove Inner Axis (3F:4D-> 5D)         # Neue Innere Achse hinzufügen und danach wieder entfernen
    _4x2x5x3 = _4x2x5x3;                                        _plot(_4x2x5x3, f"Bsp19 (Original):  {np.shape(_4x2x5x3)}")
    _4x2x5x3x1 = _4x2x5x3[..., None];                           _plot(_4x2x5x3x1, f"Bsp19 (Add Inner Axis):  {np.shape(_4x2x5x3)}[..., None] → {np.shape(_4x2x5x3x1)}")
    _4x2x5x3 = _4x2x5x3x1[..., 0];                              _plot(_4x2x5x3, f"Bsp19 (Remove Inner Axis):  {np.shape(_4x2x5x3)} ← {np.shape(_4x2x5x3x1)}[..., 0]")
    
    # Beispiel 20: Add & Remove Inner Axis (4F:5D-> 6D)         # Neue Innere Achse hinzufügen und danach wieder entfernen
    _2x4x5x3x4 = _2x4x5x3x4;                                    _plot(_2x4x5x3x4, f"Bsp20 (Original):  {np.shape(_2x4x5x3x4)}")
    _2x4x5x3x4x1 = _2x4x5x3x4[..., None];                       _plot(_2x4x5x3x4x1, f"Bsp20 (Add Inner Axis):  {np.shape(_2x4x5x3x4)}[..., None] → {np.shape(_2x4x5x3x4x1)}")
    _2x4x5x3x4 = _2x4x5x3x4x1[..., 0];                          _plot(_2x4x5x3x4, f"Bsp20 (Remove Inner Axis):  {np.shape(_2x4x5x3x4)} ← {np.shape(_2x4x5x3x4x1)}[..., 0]")
    

######################################################################################################
print("ADD & REMOVE OUTER AXIS")
######################################################################################################
# my_array[None, ...]
#-----------------------------------------------------------------------------------------------------
# Erhöht Objekt um eine Dimension, indem ganz außen eine neue Dimension hinzugefügt wird
# Sorgt dafür, dass ganzes Object von einer weiteren Dimesnion ummantelt wird
#-----------------------------------------------------------------------------------------------------
# Vereinfachtes Beispiel bei einem Vektor: 1D -> 2D  ... Shape(3,) -> Shape(1,3)
    # Statt: [feat0,   feat1,   feat2]
    # So:   [[feat0,   feat1,   feat2]] ...  ist nun eine Matrix
#-----------------------------------------------------------------------------------------------------
# Anwendungsfälle, z.B.
    # - Vorbereitung einer Batch-Dimension für das Training (erwartet Achse bei Index 0 = 1 Item) 
    # - Tensor-Verkettung: Vorbereitung für das Stapeln von Tensoren
    # - Für Broadcasting wäre Add aber redundant (macht Numpy automatisch)
#-----------------------------------------------------------------------------------------------------
# Im Plot äußert sich das visuell: 
    # hier z.T. kaum und der Plot bleibt eher gleich (ab 3D)
    # Die transparente Außenhülle zeigt aber geringe veränderungen
    # Mehr Opacity -> zusätzliche "Außenhülle"
######################################################################################################

if True: # ===================================================> # SHOW AN/AUS

    # Beispiel 21: Add & Remove Outer Axis (4F:2D-> 3D)         # Neue Äußere Achse hinzufügen und danach wieder entfernen
    _5x4 = _5x4;                                                _plot(_5x4, f"Bsp21 (Original):  {np.shape(_5x4)}") 
    _1x5x4 = _5x4[None, ...];                                   _plot(_1x5x4, f"Bsp21 (Add Outer Axis):  {np.shape(_5x4)}[None, ...] → {np.shape(_1x5x4)}")
    _5x4 = _1x5x4[0, ...];                                      _plot(_5x4, f"Bsp21 (Remove Outer Axis):  {np.shape(_5x4)} ← {np.shape(_1x5x4)}[0, ...]")
    
    # Beispiel 22: Add & Remove Outer Axis (5F:3D-> 4D)          # Neue Äußere Achse hinzufügen und danach wieder entfernen
    _2x3x5 = _2x3x5;                                            _plot(_2x3x5, f"Bsp22 (Original):  {np.shape(_2x3x5)}")
    _1x2x3x5 = _2x3x5[None, ...];                               _plot(_1x2x3x5, f"Bsp22 (Add Outer Axis):  {np.shape(_2x3x5)}[None, ...] → {np.shape(_1x2x3x5)}")
    _2x3x5 = _1x2x3x5[0, ...];                                  _plot(_2x3x5, f"Bsp22 (Remove Outer Axis):  {np.shape(_2x3x5)} ← {np.shape(_1x2x3x5)}[0, ...]")
    
    # Beispiel 23: Add & Remove Outer Axis (3F:4D-> 5D)         # Neue Äußere Achse hinzufügen und danach wieder entfernen
    _4x2x5x3 = _4x2x5x3;                                        _plot(_4x2x5x3, f"Bsp23 (Original):  {np.shape(_4x2x5x3)}")
    _1x4x2x5x3 = _4x2x5x3[None, ...];                           _plot(_1x4x2x5x3, f"Bsp23 (Add Outer Axis):  {np.shape(_4x2x5x3)}[None, ...] → {np.shape(_1x4x2x5x3)}")
    _4x2x5x3 = _1x4x2x5x3[0, ...];                              _plot(_4x2x5x3, f"Bsp23 (Remove Outer Axis):  {np.shape(_4x2x5x3)} ← {np.shape(_1x4x2x5x3)}[0, ...]")
    
    # Beispiel 24: Add & Remove Outer Axis (4F:5D-> 6D)         # Neue Äußere Achse hinzufügen und danach wieder entfernen
    _2x4x5x3x4 = _2x4x5x3x4;                                    _plot(_2x4x5x3x4, f"Bsp24 (Original):  {np.shape(_2x4x5x3x4)}")
    _1x2x4x5x3x4 = _2x4x5x3x4[None, ...];                       _plot(_1x2x4x5x3x4, f"Bsp24 (Add Outer Axis):  {np.shape(_2x4x5x3x4)}[None, ...] → {np.shape(_1x2x4x5x3x4)}")
    _2x4x5x3x4 = _1x2x4x5x3x4[0, ...];                          _plot(_2x4x5x3x4, f"Bsp24 (Remove Outer Axis):  {np.shape(_2x4x5x3x4)} ← {np.shape(_1x2x4x5x3x4)}[0, ...]")
    

######################################################################################################
print("ADD & REMOVE AXIS AT INDEX")
######################################################################################################
# Zum Beispiel:
#-----------------------------------------------------------------------------------------------------
# my_array[:, None, ...]      ->  fügt Achse bei Index 1 ein
# my_array[:, 0, ...]         ->  Entfernt Achse bei Index 1
# my_array[:, None, :]        ->  fügt Achse bei Index 1 ein (aber Shape muss Rank 2 haben)
# my_array[:, None, :, :]     ->  fügt Achse bei Index 1 ein (aber Shape muss Rank 3 haben)
#-----------------------------------------------------------------------------------------------------
# my_array[:, :, None, ...]   ->  fügt Achse bei Index 2 ein
# my_array[:, :, 0, ...]      ->  Entfernt Achse bei Index 1
# my_array[:, :, None, :]     ->  fügt Achse bei Index 2 ein (aber Shape muss Rank 3 haben)
# my_array[:, :, None, :, :]  ->  fügt Achse bei Index 2 ein (aber Shape muss Rank 4 haben)
######################################################################################################

if True: # ===================================================> # SHOW AN/AUS

    # Beispiel 25: Add & Remove Axis at Index 1 (4F:2D-> 3D)    # Neue Achse hinzufügen und danach wieder entfernen
    _5x4 = _5x4;                                                _plot(_5x4, f"Bsp25 (Original):  {np.shape(_5x4)}") 
    _5x1x4 = _5x4[:,None,...];                                  _plot(_5x1x4, f"Bsp25 (Add Axis at i=1):  {np.shape(_5x4)}[:,None,...] → {np.shape(_5x1x4)}")
    _5x4 = _5x1x4[:,0,...];                                     _plot(_5x4, f"Bsp25 (Remove Axis at i=1):  {np.shape(_5x4)} ← {np.shape(_5x1x4)}[:,0,...]")
    
    # Beispiel 26: Add & Remove Axis at Index 1 (5F:3D-> 4D)    # Neue Achse hinzufügen und danach wieder entfernen
    _2x3x5 = _2x3x5;                                            _plot(_2x3x5, f"Bsp26 (Original):  {np.shape(_2x3x5)}")
    _2x1x3x5 = _2x3x5[:,None,...];                              _plot(_2x1x3x5, f"Bsp26 (Add Axis at i=1):  {np.shape(_2x3x5)}[:,None,...] → {np.shape(_2x1x3x5)}")
    _2x3x5 = _2x1x3x5[:,0,...];                                 _plot(_2x3x5, f"Bsp26 (Remove Axis at i=1):  {np.shape(_2x3x5)} ← {np.shape(_2x1x3x5)}[:,0,...]")
    
    # Beispiel 27: Add & Remove Axis at Index 2 (3F:4D-> 5D)    # Neue Achse hinzufügen und danach wieder entfernen
    _4x2x5x3 = _4x2x5x3;                                        _plot(_4x2x5x3, f"Bsp27 (Original):  {np.shape(_4x2x5x3)}")
    _4x2x1x5x3 = _4x2x5x3[:,:,None,...];                        _plot(_4x2x1x5x3, f"Bsp27 (Add Axis at i=2):  {np.shape(_4x2x5x3)}[:,:,None,...] → {np.shape(_4x2x1x5x3)}")
    _4x2x5x3 = _4x2x1x5x3[:,:,0,...];                           _plot(_4x2x5x3, f"Bsp27 (Remove Axis at i=2):  {np.shape(_4x2x5x3)} ← {np.shape(_4x2x1x5x3)}[:,:,0,...]")
    
    # Beispiel 28: Add & Remove Axis at Index -2 (4F:5D-> 6D)    # Neue Achse hinzufügen und danach wieder entfernen
    _2x4x5x3x4 = _2x4x5x3x4;                                    _plot(_2x4x5x3x4, f"Bsp28 (Original):  {np.shape(_2x4x5x3x4)}")
    _2x4x5x3x1x4 = _2x4x5x3x4[...,None,:];                      _plot(_2x4x5x3x1x4, f"Bsp28 (Add Axis at i=-2):  {np.shape(_2x4x5x3x4)}[...,None,:] → {np.shape(_2x4x5x3x1x4)}")
    _2x4x5x3x4 = _2x4x5x3x1x4[...,0,:];                         _plot(_2x4x5x3x4, f"Bsp28 (Remove Axis at i=-2):  {np.shape(_2x4x5x3x4)} ← {np.shape(_2x4x5x3x1x4)}[...,0,:]")
    

######################################################################################################
print("SLICE & ADD ITEMS(S) AT DIM")
######################################################################################################
# Wir können auch bei spezifischen Dims bestimmte Items entfernen / appenden / inserten
# Dies erreichen wir durch:
    # a) Ansteuern der Ziel-Dim (Wie in "ADD & REMOVE AXIS AT INDEX")
    # b) und dort mit klassischem Python-Slicing Werte entfernen -> startindex:endindex
    # c) und Erstellen eines neuen Objektes aus Nullen, aber mit Zielshape
    # d) und Ersetzen der Werte bei Ziel-Dim und Zielindizies
    # e) und ggf. auch Item Reihenfolge invertieren und mit Schrittweite lesen -> ::-stepwidth
######################################################################################################

if True: # ===================================================> # SHOW AN/AUS

    # Beispiel 29: Remove last 2 Items at D-1 (4F -> 2F:2D)     # Items in spezifischer Dim entfernen
    _5x4 = _5x4;                                                _plot(_5x4, f"Bsp29 (Original):  {np.shape(_5x4)}") 
    _5x2 = _5x4[...,0:2];                                       _plot(_5x2, f"Bsp29 (Remove 2 Items at D-1):  {np.shape(_5x4)}[...,0:2] → {np.shape(_5x2)}")
    
    # Beispiel 30: Append 1 Item at D-1 (2F -> 3F:2D)           # Items in spezifischer Dim hinzufügen (zuerst neues Objekt mit Nullen erstellen)
    # _5x2.shape[0] --> 5
    _5x3 = np.zeros((_5x2.shape[0], 3));                        _plot(_5x3, f"Bsp30 (New with Zeroes):  {np.shape(_5x3)}") 
    _5x3[...,0:2] = _5x2;                                       _plot(_5x3, f"Bsp30 (Replace by Base Values):  {np.shape(_5x3)} ← {np.shape(_5x3)}[...,0:2] = 5x2")
    _5x3[...,2] = 10;                                           _plot(_5x3, f"Bsp30 (Replace by New Value):  {np.shape(_5x3)}[...,2] = 10 → {np.shape(_5x3)}")
    
    # Beispiel 31: Remove 1st Item at D1                        # Item in spezifischer Dim entfernen
    _2x3x5 = _2x3x5;                                            _plot(_2x3x5, f"Bsp31 (Original):  {np.shape(_2x3x5)}") 
    _2x2x5 = _2x3x5[:,1:,:];                                    _plot(_2x2x5, f"Bsp31 (Remove 1st Item at D1):  {np.shape(_2x3x5)}[:,1:,:] → {np.shape(_2x2x5)}")
    
    # Beispiel 32: Insert 2 Items[0:2] at D1                    # Items in spezifischer Dim hinzufügen (zuerst neues Objekt mit Nullen erstellen)
    _2x4x5 = np.zeros((2, 4, 5));                               _plot(_2x4x5, f"Bsp32 (New with Zeroes):  {np.shape(_2x4x5)}") 
    _2x4x5[:,2:,:] = _2x2x5;                                    _plot(_2x4x5, f"Bsp32 (Replace by Base Values):  {np.shape(_2x4x5)} ← {np.shape(_2x4x5)}[:,2:,:] = 2x2x5")
    print(np.shape(np.array([10, 20])[:, None, None]))
    print(str(np.array([10, 20])[:, None, None]))
    # (2, 1, 1)
    _2x4x5[:,:2,:] = np.array([10, 20])[:, None, None];         _plot(_2x4x5, f"Bsp32 (Replace by New Values):  {np.shape(_2x4x5)}[:,:2,:] = [10, 20] → {np.shape(_2x4x5)}")
    
    # Beispiel 33: Reverse Item Order at D1                     # Alternativ [...,::-1,:] oder [:,::-1,...]
    _2x4x5 = _2x4x5[:,::-1,:];                                  _plot(_2x4x5, f"Bsp33 (Reverse Item Order at D1):  {np.shape(_2x4x5)} ← {np.shape(_2x4x5)} = 2x4x5[:,::-1,:]")

    # Beispiel 34: Item Schrittweite 2 at D2                    # Alternativ [...,::2] aber nur bei 3D
    _2x4x3 = _2x4x5[:,:,::2];                                   _plot(_2x4x3, f"Bsp34 (Stepwith 2 at D2):  {np.shape(_2x4x5)} = 2x4x5[:,:,::2] → {np.shape(_2x4x3)}")

    # Beispiel 35: Item Schrittweite 2 at D1                    # Alternativ [:,::2,...] oder [...,::2,:]
    _2x2x5 = _2x4x3[:,::2,:];                                  _plot(_2x2x5, f"Bsp35 (Stepwith 2 at D1):  {np.shape(_2x2x5)} ← {np.shape(_2x4x3)} = 2x4x3[:,::2,:]")


######################################################################################################
# FAZIT ZU SYNTAX [:,:,:,...]  bzw. [...,:,:,:]
#-----------------------------------------------------------------------------------------------------
# ,     Komma bedeutet "Nächste Dimension"
# :     Ein Doppelpunkt allein darin bedeutet "Alle Items in dieser Dim lesen"
# ::    Zwei Doppelpunkte darin bedeuten "Schrittweite und/oder Reverse Read ankündigen"
# ...   Drei Punkte bedeuten "Überspringe alle Dims die dort nicht explizit angesteuert werden"
#-----------------------------------------------------------------------------------------------------
# Folgendes ist z.B. ebenfalls möglich: [:,:,...,:,:] heisst -> außen je zwei Dims explizit ansteuern
# Syntax für Slicing/Reverse/Stepwith kann auch auf mehrere Dims verwendet werden z.B. [::-1,...,::2]
######################################################################################################

