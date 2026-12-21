# Hg1201: DFT und Wannier (Phase B, Projekt notes/projekt_hg1201.md)

Werkzeuge: conda env `dft` (QE 7.6, Wannier90). Pseudopotentiale: PseudoDojo NC SR v0.4, PBE, standard (`pseudo/`).
Struktur: P4/mmm, a = 3,8829 Å, c = 9,5129 Å, z(Ba) = 0,2988, z(O_ap) = 0,2073 (Chmaissem et al. 1993), stöchiometrisch.

| Schritt | Dateien | Ergebnis |
|---|---|---|
| SCF | scf.in/out | 90 Ry, 12×12×5, mv 0,01 Ry; E_F = 10,4058 eV; P = 32 kbar (experimentelle Struktur, nicht relaxiert) |
| Bänder | bands.in, bands.png | Γ–X–M–Γ–Z |
| nscf + Wannier (1 Band, Cu d_{x²−y²}) | w1/ | 10×10×4, 50 Bänder |
| Fensterscan | win_scan.sh, scan_*/, hr_params.jsonl, bands_scan.png | siehe unten |
| Orbitalprojektion | w1/projwfc.* | d_{x²−y²}-Charakter je Band bei Γ, X, M |

## Ergebnis 1 Band (2026-11-21)

Die Orbitalprojektion legt den richtigen Zweig fest:
- Bei M liegt d_{x²−y²} bei +2,11 eV (0,41 d_{x²−y²} + 0,58 O-p).
- Bei Γ liegt es bei −1,88 eV (0,92), bei X bei −0,58 eV (0,58).
- Das Band bei M mit +1,76 eV hat kein d_{x²−y²}-Gewicht.
- Das äußere Fenster [−8, 3] eV (A) folgt bei M diesem falschen Zweig und ist deshalb verworfen.

| Fenster (eV rel. E_F) | t (eV) | t′/t | t″/t | Spread (Å²) |
|---|---|---|---|---|
| B: außen [−3, 3], eingefroren [−0,45, 0,10] | 0,461 | −0,190 | 0,181 | 4,29 |
| C: [−2,5, 2,5] | 0,461 | −0,190 | 0,181 | 4,31 |
| E: [−3, 3], eingefroren [−0,30, 0,05] | 0,464 | −0,186 | 0,179 | 3,97 |
| F: [−3, 4] | 0,461 | −0,191 | 0,181 | 4,28 |
| D: [−2,0, 2,2] (Schulter Γ–X, großer Spread) | 0,441 | −0,231 | 0,173 | 5,41 |
| A: [−8, 3] (falscher Zweig bei M, verworfen) | 0,424 | −0,130 | 0,218 | 4,01 |

Konvention: t = −H(100), t′ = −H(110), t″ = −H(200).

**Stand:** t ≈ 0,46 eV, t′/t ≈ −0,19 (D: −0,23), t″/t ≈ 0,18.

Vergleich mit Hirayama et al. 2018, Tabelle III (Einband Hg1201). Selbst gelesen per pdftotext, Konvention H(R) = ⟨0|H|R⟩:

| | H(100) | H(110) | H(200) | t′/t | t″/t | U(0) |
|---|---|---|---|---|---|---|
| GWA | −0,453 | 0,074 | −0,051 | −0,16 | 0,11 | 4,374 |
| unser PBE (B) | −0,461 | 0,088 | −0,084 | −0,19 | 0,18 | – |
| cGW(-SIC) | −0,461 | 0,119 | −0,072 | −0,26 | 0,16 | 4,374 |

- Unser t′/t liegt zwischen GWA und cGW-SIC.
- Die Korrektur jenseits von DFT verschiebt t′/t von etwa −0,16 nach −0,26. Das ist die eigentliche systematische Unsicherheit.
- Der t′-Scan in Phase D sollte deshalb −0,15 … −0,30 abdecken.
- Die Werte 0,509 / −0,127 / 0,077 eV (aus arXiv:1902.00122, Tabelle I) stammen aus einer späteren Rechnung, nicht aus der Arbeit von 2018.
- Abbruchkriterium B: Die Abweichung ist erklärt, Phase B gilt als bestanden.

## La₂CuO₄ mit derselben PBE-Kette (2026-11-21, Arbeitsverzeichnis la2cuo4/)

Struktur: I4/mmm (tetragonal), a = 3,7817 Å, c = 13,2487 Å, z(La) = 0,3607, z(O_ap) = 0,1824 (Hirayamas Struktur).
- Rechnung: SCF 90 Ry, 10×10×10, E_F = 13,3223 eV; nscf 8×8×8 mit 56 Bändern und `cg`, weil die La-4f-Bänder mit davidson nicht konvergierten.
- Orbitalprojektion (proj_char.py): Bei Γ liegt d_{x²−y²} bei −2,04 eV (0,92), bei M bei +2,03 eV (0,45). Der Zweig stimmt also.
- Bei X (π,0) liegt der Sattelpunkt bei −0,13 eV mit nur 0,35 d_{x²−y²}, aber 0,17 d_{z²}. Bei Hg1201 hat X 0,58 d_{x²−y²}.

### Einband (Fensterscan, la2cuo4/win_scan.sh)

| Fenster | t (eV) | t′/t | t″/t | Spread (Å²) |
|---|---|---|---|---|
| B: [−3, 3], eingefroren [−0,45, 0,10] | 0,454 | −0,059 | 0,083 | 5,36 |
| C: [−2,5, 2,5] | 0,447 | −0,065 | 0,082 | 5,73 |
| E: [−3, 3], eingefroren [−0,30, 0,05] | 0,466 | −0,053 | 0,067 | 4,28 |
| F: [−3, 4] | 0,454 | −0,060 | 0,083 | 5,34 |
| G: [−4, 3] | 0,460 | −0,048 | 0,085 | 5,20 |
| H: [−3, 3], eingefroren [−0,15, 0,05] | 0,467 | −0,056 | 0,069 | 4,13 |
| D: [−2,0, 2,2] (Spread 8,5, verworfen) | 0,399 | −0,192 | −0,025 | 8,49 |

### Zweiband Cu d_{x²−y²} + d_{z²} (w2/, scan2.sh, hr2.py), beide Materialien

| | ΔE = ε_{x²−y²} − ε_{z²} (eV) | t_{xz}(100) (eV) | t′/t des reinen d_{x²−y²} | t (eV) |
|---|---|---|---|---|
| La₂CuO₄ (5 Fenster, außen −3 … −6 eV) | 0,86 … 1,40 | 0,17 … 0,22 | −0,18 … −0,195 | 0,48 |
| Hg1201 (5 Fenster) | 1,84 … 2,21 | 0,08 … 0,10 | −0,15 … −0,21 | 0,43 … 0,47 |

### Deutung

- Das reine d_{x²−y²}-Orbital hat in beiden Materialien praktisch dasselbe t′/t ≈ −0,19.
- Das kleine effektive t′ des Einband-Modells von La₂CuO₄ entsteht, weil d_{z²} nahe liegt (ΔE etwa halb so groß) und stärker koppelt (t_{xz} doppelt so groß). Gemessen an t_{xz}²/ΔE ist die Beimischung bei La etwa achtmal stärker.
- Das ist der Mechanismus von Sakakibara et al., PRL 105, 057003 (2010). Aus dem Gedächtnis: LDA ΔE ≈ 0,9 eV (La) und 2,2 eV (Hg). Das passt zu unseren kleinsten Fenstern.
- Hirayama et al. 2018 (selbst gelesen, Abschnitt IV A) sehen dasselbe. Auf DFT-Ebene hybridisieren die beiden e_g-Bänder stark, und sie nennen die Einband-Beschreibung von La₂CuO₄ „questionable“.
- Ihre |t′/t|-Werte (cGW+SIC):
  - Einband: Hg 0,26, La 0,15;
  - Zweiband: Hg 0,24, La 0,35.

| Einband t′/t | PBE (wir) | GWA (Hirayama) | cGW+SIC (Hirayama) |
|---|---|---|---|
| Hg1201 | −0,19 | −0,16 | −0,26 |
| La₂CuO₄ | −0,06 | −0,195 | −0,15 |

Das effektive t′ von La₂CuO₄ hängt stark vom Verfahren ab, weil es an der Lage von d_{z²} hängt. Die Folgen für Phase D stehen in notes/projekt_hg1201.md.
