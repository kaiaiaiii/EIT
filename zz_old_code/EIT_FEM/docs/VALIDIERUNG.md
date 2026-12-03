**Historisches Protokoll v0.1.0:** Die folgenden Zahlen betreffen `configs/reference_v010_legacy.json`, nicht die aktualisierte Referenz von v0.2.0. Aktuelle Phantom-Prüfungen: `VALIDIERUNG_PHANTOME.md`.

# Numerische Prüfung – 7. Oktober 2026

Geprüft wurden die homogene Referenzkonfiguration und die im Paket enthaltenen
Tests. Dies ist eine numerische Verifikation, keine experimentelle Kalibrierung.

## Tests

**11 Tests bestanden**, sowohl unter Python 3.11.16 als auch unter Python 3.12.14.
Verwendete Kernpakete: NumPy 2.3.5, SciPy 1.17.0, Matplotlib 3.10.8,
Gmsh 4.15.2, scikit-fem 12.0.2, pytest 9.1.1; Linux, x86-64.

Die Prüfungen umfassen:

- Einen analytisch lösbaren Quader mit zwei vollflächigen Elektroden:
  R = (L/gamma + z_links + z_rechts)/A. Spannungsdifferenz und inneres
  Potentialfeld stimmen für P1 und P2 sowie reelle und komplexe Parameter
  innerhalb einer relativen Testtoleranz von 2e−12 überein.
- Unabhängigkeit vom gewählten Eichpotential und lineare Stromskalierung,
  einschließlich eines komplexen Stromphasors.
- Physische Kanalzuordnung und zyklischen Übergang von Kanal 15 zu Kanal 0.
- Zugehörigkeit aller Elektrodendreiecke zum äußeren Volumenrand.
- Strombilanz jeder Elektrode, stromlose ungerade Kontakte, Reziprozität,
  positive Wirkleistung und Rotationssymmetrie.
- Komplexe Kontakte und die Phasenreferenz an der Einspeiseelektrode.
- Vollständige NPZ-Speicherung ohne Pickle, AP-Kompatibilität, JSON-Metadaten
  und quadratischen VTU-Export.

## Netzkonvergenz

P2-Lösung; es wurden jeweils alle 16 Strommuster gerechnet. Die Spalte
Spannungsänderung ist die Frobeniusnorm der Änderung der vollständigen komplexen
16×16-Matrix, geteilt durch die Norm der feineren Matrix. Die Kontaktimpedanz
blieb bei 1e−4 Ohm m² und die Leitfähigkeit bei 0,52 S/m.

| Netzskala | Geometrieknoten | Tetraeder | Feld-Freiheitsgrade | Änderung zum vorherigen Netz | Max. Scheitelspannung |
|---:|---:|---:|---:|---:|---:|
| 1,4 | 8 063 | 28 049 | 50 244 | – | 1,99093 V |
| **1,0 (Standard)** | **16 498** | **63 886** | **107 953** | **1,035 %** | **2,00810 V** |
| 0,7 | 34 976 | 150 056 | 240 019 | **0,426 %** | 2,01616 V |

Für die bisherige Auswahl von 208 Messwerten beträgt die letzte Änderung
0,422 %. Die größte einzelne Spannungsänderung zwischen Standard- und feinem
Netz beträgt 9,57 mV. Diese Zahlen dürfen nicht als garantierte absolute
Fehlerschranken interpretiert werden. Sie belegen insbesondere keine Genauigkeit
von 0,43 % gegenüber der realen Messung.

Die Geometrie bleibt bei P2 stückweise linear. Beim Standardnetz liegt die größte
Kontaktflächenabweichung gegenüber der CAD-Fläche bei 0,197 %; die
Volumenabweichung gegenüber dem idealen Zylinder bei 0,0674 %.

## Algebraische und Symmetrieprüfungen des Standardnetzes

| Prüfung | Ergebnis |
|---|---:|
| Relative Residualnorm | 3,52e−13 |
| Größter Elektrodenstromfehler, bezogen auf 5 mA | 1,25e−12 |
| Relative Reziprozitätsabweichung | 1,25e−15 |
| Rotationssymmetrie: relative Streuung der ausgerichteten Spannungszeilen | 0,0298 % |

Die nahezu verschwindenden algebraischen Fehler zeigen, dass das diskrete System
korrekt gelöst wird. Sie sind wesentlich kleiner als die räumlichen
Diskretisierungsfehler.

## Laufzeit und mitgelieferte Ergebnisse

In der Testumgebung benötigten Vernetzung, Assemblierung und Lösung der drei
Netze ungefähr 6,4 s / 15,2 s / 54,9 s bei einem BLAS-Thread. Dateiexport und
Plot-Erstellung kommen hinzu. Die Laufzeit hängt vom Rechner ab; sehr feine
3D-Netze und komplexe Faktorisierungen können erheblich mehr RAM benötigen.

`example_output/reference/` enthält einen ausgeführten Standardlauf.
`example_output/convergence.json` enthält das vollständige Protokoll der drei
oben verglichenen Netze. Die Testläufe nutzen exakt die ausgelieferten
Modellgleichungen und keine analytisch nachträglich korrigierten Spannungen.

Für spätere Phantome oder deutlich andere Kontaktimpedanzen ist eine erneute
Konvergenzprüfung erforderlich. Der noch unbekannte Kontaktwert und die nur
geschätzte Leitfähigkeit können derzeit deutlich größere Abweichungen zum
Experiment verursachen als die hier angegebenen numerischen Restfehler.
