# Modell, Konventionen und Quellen

## Randwertproblem

Das Elektrolytvolumen Ω ist ein Zylinder mit Radius 0,06 m und Höhe 0,02 m.
Im quasistatischen Modell gilt

    div(gamma grad u) = 0,
    gamma = sigma                         (reeller Modus),
    gamma = sigma + i omega epsilon       (komplexer Modus).

Jede Elektrode E_l hat ein räumlich konstantes Metallpotential U_l und eine
spezifische Kontaktimpedanz z_l [Ohm m²]. Auf der Kontaktfläche gilt

    u + z_l gamma ∂u/∂n = U_l,
    integral(E_l) gamma ∂u/∂n dS = I_l.

I_l > 0 bedeutet Stromzufuhr in das Elektrolytvolumen. Der physikalische
Stromdichtevektor ist J = −gamma grad u; der nach außen gerichtete Fluss ist
daher −I_l. Auf der übrigen Wand, am Boden und an der freien Oberfläche gilt
gamma ∂u/∂n = 0. Es gibt keine zusätzliche Elektrode auf Boden oder Oberfläche.

Die schwache Form lautet

    integral(Ω) gamma grad(u)·grad(v) dV
    + sum_l integral(E_l) (u−U_l)(v−V_l)/z_l dS
    = sum_l I_l V_l.

Bei komplexwertiger Formulierung können die Testfunktionen konjugiert gelesen
werden; in der reellen FEM-Basis ergibt sich eine komplex-symmetrische Matrix.
Die Reziprozitätsprüfung verwendet deshalb die Transposition, nicht die
hermitesche Transposition. Positive Realteile von gamma und z sind erforderlich.
z = 0 ist in dieser CEM-Implementierung nicht zulässig.

Nur eine Spannung fixiert die additive Eichfreiheit. Der Solver setzt dafür
U_0 = 0 in allen rechten Seiten. Anschließend wird für Messschritt i das
Potential seiner tatsächlichen Rückleitung subtrahiert. Das ist äquivalent zu
einer jeweils geerdeten Rückleitung; die rechnerische Eichung ist kein
zusätzlicher Stromanschluss. Alle Zeilen der vorgegebenen Strommatrix summieren
sich zu null.

Für unbeschaltete Kontakte gilt I_l = 0. Ihre Metallfläche bleibt im Modell
enthalten: lokale Ströme können ein- und austreten, während ihr Integral null
bleibt. Eine isolierende Randbedingung an ihrer Stelle wäre ein anderes Modell.

## Diskretisierung

Gmsh liefert lineare Tetraeder und Dreiecke, deren Grenzen an den
Elektrodenrändern liegen. scikit-fem assembliert P1- oder P2-Lagrange-Elemente;
Quadraturordnung 4 integriert konstante Materialparameter und die quadratischen
Kontaktbasen hinreichend genau. SciPy/SuperLU faktorisiert die reduzierte Matrix
einmal und löst alle Strommuster zusammen. Das Dreiecksnetz bestimmt die
tatsächlich verwendeten Kontaktflächen; sie stehen im Ergebnisprotokoll.

Die P2-Lösung besitzt zusätzlich zu den geometrischen Eckknoten Freiheitsgrade
auf den Kanten. Diese werden in der NPZ-Datei vollständig erhalten. Die VTU-Datei
enthält VTK-Elementtyp 24 (quadratisches Tetraeder), bei P1 Typ 10. Der PNG-Schnitt
ist eine Übersicht mit polygonweise gemittelten Werten an den Schnittpunkten;
für eine detaillierte Feldauswertung die vollständige FEM-Lösung/VTU verwenden.

## Kreisförmige Elektroden auf der Zylinderwand

Die Kreisflächen einer gebogenen Leiterplatte werden durch den Schnitt der
Zylinderwand mit Hilfskugeln modelliert. Der Kugelmittelpunkt liegt jeweils auf
der Wand, der Kugelradius ist 2,5 mm. Die Kugeln teilen nur die CAD-Oberfläche;
anschließend werden ihre Volumenanteile und inneren Grenzflächen entfernt.
Sie sind weder Einschlüsse noch hineinragende Elektroden.

In abgewickelten Wandkoordinaten s,z lautet die Kontaktgrenze

    [2 R sin(s/(2R))]^2 + (z−z_center)^2 = a^2.

Der ideale abgewickelte Kreis erfüllt s² + (z−z_center)² = a². Bei R = 60 mm
und a = 2,5 mm beträgt der Unterschied der maximalen halben Umfangsbreite
2R asin(a/(2R))−a rund 0,00018 mm, also 0,0072 %. Diese Geometrienäherung ist
kleiner als die Diskretisierungsfehler der mitgelieferten Netze. Die
stückweise ebenen Dreiecke liefern eine weitere, netzabhängige Flächennäherung.

## Annahmen und experimentelle Grenzen

- Die Leitfähigkeit 0,52 S/m ist aus einer Literaturtabelle geschätzt.
- Der Kontaktwert 1e−4 Ohm m² ist ein unkalibrierter Startwert.
- Alle Elektroden liegen bündig an der Wand und sind vollständig benetzt.
- Nummerierung gegen den Uhrzeigersinn ist eine vorläufige Konvention.
- Quelle, Leitungen und Multiplexer sind ideal; kein Serienwiderstand der
  Rückleitung und keine endliche Ausgangsimpedanz der Quelle.
- Spannungsmessung ideal hochohmig, ohne Kabelkapazität, ADC-Rauschen,
  Kanalverstärkungsfehler oder Phasenversatz.
- Kein Meniskus, keine Pegeländerung, keine Löcher/Nebenvolumina und keine
  Temperaturgradienten. Flüssigkeitstemperatur ist nicht automatisch Lufttemperatur.
- Frequenzbereich auf die vereinbarte quasistatische 5-kHz-Anwendung ausgelegt;
  keine Simulation des zeitlichen Umschaltvorgangs oder elektrochemischer Nichtlinearität.

Bei veränderten Kontaktwerten, Geometrien oder späteren Phantomen erneut die
Netzkonvergenz prüfen. Insbesondere gegen null gehende Kontaktimpedanzen
verschärfen lokale Feldgradienten. Eine numerisch kleine Residualnorm allein
belegt keine hinreichende räumliche Auflösung.

## Quellen

1. J. Dardé, S. Staboulis: *Electrode modelling: The effect of contact impedance*.
   ESAIM: Mathematical Modelling and Numerical Analysis 50 (2016), 415–431.
   DOI: [10.1051/m2an/2015049](https://doi.org/10.1051/m2an/2015049).
   CEM, Kontaktimpedanz und Diskretisierungsverhalten.
2. [Gmsh-Dokumentation](https://gmsh.info/doc/texinfo/): Python-API,
   OpenCASCADE, Oberflächen-/Volumenvernetzung. C. Geuzaine und J.-F. Remacle,
   *Gmsh: a three-dimensional finite element mesh generator with built-in pre-
   and post-processing facilities*, IJNME 79(11), 1309–1331 (2009).
3. [scikit-fem API](https://scikit-fem.readthedocs.io/en/stable/api.html):
   Basis, FacetBasis, ElementTetP2, BilinearForm, komplexe Assemblierung.
4. [Yokogawa, FLXA402T, Anhang Tabelle 3](https://web-material3.yokogawa.com/IM12A01G03-01EN.pdf):
   NaCl 0,3 Masse-% bei 25 °C: 5,69 mS/cm = 0,569 S/m. 3 g/L werden für
   die verdünnte Lösung näherungsweise mit 0,3 Masse-% gleichgesetzt.
5. [Analog Devices CN0411, Temperature Compensation](https://www.analog.com/en/resources/reference-designs/circuits-from-the-lab/CN0411.html):
   typischer NaCl-Temperaturkoeffizient 2,14 %/°C. Näherung:
   sigma(21 °C) = 0,569 · [1 + 0,0214 · (21−25)] = 0,5203 S/m.

Geometrie, Strom, Frequenz, Kanalbelegung und Verzicht auf zusätzliche
Messverstärker folgen den Angaben zum aktuellen Versuchsaufbau. Das Manuskript
wird nicht als Bestätigung des noch unbekannten Kontaktwerts verwendet.
