# Vorzeichenproblem: attraktives Hubbard-Modell gegen t-J

*Was wir gelernt haben und welche Wege offen sind. Stand 2026-11-20.*

Marken wie im t-J-Tutorial:

| Marke | Bedeutung |
|---|---|
| **[S]** | Standardwissen oder hier bewiesen |
| **[B]** | eigene Herleitung |
| **[N]** | hier numerisch gerechnet |
| **[Lit\*]** | Literatur aus dem Gedächtnis, nicht nachgeprüft |
| **[H]** | Hypothese |

Code und Daten liegen im Projekt `~/tmp/attraktiv-Hubbard-2D`:

| Datei | Inhalt |
|---|---|
| `code/sign_fock.py` | attraktives Hubbard-Modell in der Fockbasis, H gegen \|H\| |
| `code/lieb_W.py` | Lieb-Test auf versteckte Positivität |
| `code/tj_fock.py` | t-J-Modell in derselben Basis, Spiegel-Test |
| `data/sign_fock.*`, `data/lieb_W.*`, `data/tj_reflection.*` | Ergebnisse |

---

## 0. Kurzfassung

1. Ob ein Vorzeichenproblem auftritt, hängt nicht vom Modell allein ab, sondern vom Modell **zusammen mit seiner Darstellung**.
   - Das attraktive Hubbard-Modell hat in der Fockbasis ein starkes Vorzeichenproblem.
   - In DQMC hat es gar keines.
2. Ein **einzelnes** Paar (1↑ + 1↓) kann sich in der Fockbasis beliebig trennen, ohne dass ein Vorzeichen entsteht. Vorzeichen entstehen erst, wenn **gleiche** Spins die Plätze tauschen, oder wenn die ↑- und ↓-Austauschgeschichten verschieden sind (Partnertausch zwischen Paaren).
3. DQMC verlangt nicht, dass jede einzelne Geschichte positiv ist. Es verlangt nur, dass die **Summe aller Geschichten in einem festen Hilfsfeld** positiv ist. Bei U<0 ist diese Summe ein Quadrat, (det)².
4. Man sieht diese versteckte Positivität auch ohne DQMC, nämlich am ED-Grundzustand. Schreibt man ihn als Matrix W über ↑- und ↓-Konfigurationen, dann ist W positiv semidefinit, obwohl die Hälfte seiner Einträge negativ ist (Lieb).
5. Für das dotierte t-J-Modell scheitern beide naheliegenden Zerlegungen, nämlich ↑/↓ und links/rechts mit Spiegelung. Bei halber Füllung funktioniert die Spiegel-Zerlegung exakt (Heisenberg).

---

## 1. Warum DQMC hier kein Vorzeichenproblem hat

**Zerlegung im Dichtekanal [S].** Pro Gitterplatz und Zeitscheibe gilt exakt:

$$
e^{-\Delta\tau U (n_\uparrow-\frac12)(n_\downarrow-\frac12)} = C\sum_{s=\pm1} e^{\lambda s (n_\uparrow+n_\downarrow-1)},\qquad \cosh\lambda = e^{\Delta\tau |U|/2}.
$$

- λ ist **reell, weil U<0** ist. Bei U>0 wäre cosh λ < 1, und λ würde imaginär.
- Das Feld s koppelt an die Gesamtdichte, also für ↑ und ↓ **gleich**.

**Gewicht einer Feldkonfiguration [S].** Hüpfen und μ sind spinunabhängig, also ist B↑(s) = B↓(s) = B(s), und B(s) ist reell. Damit gilt

$$
W(s) = \det[1+B_\uparrow(s)]\cdot\det[1+B_\downarrow(s)] = \big(\det[1+B(s)]\big)^2 \ \ge 0 .
$$

- Das gilt für jede Füllung und jedes μ.
- Eine einzelne Determinante kann durchaus negativ sein. Die Austausch-Vorzeichen sind also nicht weg, sie sind in der Determinante aufsummiert.

**Repulsiv (U>0) [S].**
- Man zerlegt im Spinkanal, e^{λ s (n↑ − n↓)}. Das Feld ist reell, aber ↑ und ↓ spüren es mit entgegengesetztem Vorzeichen.
- Das Gewicht det M(+s) · det M(−s) ist dann kein Quadrat mehr.
- Nur bei halber Füllung auf einem bipartiten Gitter rettet eine Teilchen-Loch-Transformation die Positivität.

**Symmetrie dahinter [Lit\*: Wu & Zhang, PRB 71, 155115 (2005)].**
- Gibt es eine antiunitäre Symmetrie mit T² = −1, die mit dem Einteilchen-Operator für jedes Feld vertauscht, dann folgt eine Kramers-Paarung der Eigenwerte und damit det ≥ 0.
- Der Dichtekanal ist zeitumkehr-gerade und erfüllt das. Der Spinkanal ist zeitumkehr-ungerade und erfüllt es nicht.

**Gegenprobe [S].** Bei Spin-Imbalance n↑ ≠ n↓ ist det↑ ≠ det↓, und das Vorzeichenproblem ist sofort da.
- Entscheidend ist also, dass jedes Fermion einen *Partner im selben Feld* hat, nicht dass das Paar räumlich gebunden ist.
- Das betrifft z. B. polarisierte Fermigase und FFLO.

**Preis.** DQMC kostet O(N³) pro Sweep. Das ist der Aufwand dafür, alle Austauschgeschichten explizit aufzusummieren, statt sie einzeln abzutasten.

---

## 2. Dasselbe Modell im Konfigurationsraum [N]

**Aufbau.** 4×4 mit periodischen Rändern, kanonische Sektoren (N↑, N↓).

- |H| entsteht aus H, indem man alle Nebendiagonalen durch −|H_fi| ersetzt. Das ist dasselbe Modell, nur mit harten Bosonen statt Fermionen für jede Spinsorte. Es entspricht Satz S3 im Tutorial.
- Δ = E₀(H) − E₀(|H|) misst die Frustrationskosten.
- ⟨sign⟩ = Z(H)/Z(|H|) ist das mittlere Vorzeichen eines Weltlinien-Algorithmus in dieser Basis.
- Kontrolle: Bei U=0 reproduziert die Rechnung die freien Fermionen exakt (−8, −12, −16, −20).

**Frustrationskosten Δ:**

| Δ | U=0 | U=−2 | U=−4 | U=−8 | U=−16 | U=−32 |
|---|---|---|---|---|---|---|
| 1+1 | 0 | 0 | 0 | 0 | 0 | 0 |
| 2+2 (n=0,25) | 3,14 | 2,64 | 1,92 | 0,54 | 0,039 | 0,0036 |
| 3+3 (n=0,375) | 5,33 | 4,65 | 3,61 | 1,27 | 0,11 | 0,011 |
| 4+4 (n=0,5) | 6,50 | 5,93 | 4,91 | 2,04 | 0,20 | 0,021 |

**Was die Tabelle zeigt:**

- **1+1: Δ = 0 exakt, für jedes U** (auch U = −2, wo das Paar kaum gebunden ist). Ein Paar kann sich ohne jedes Vorzeichen trennen, weil es keinen Austausch gleicher Spins gibt.
- **Für große |U| fällt Δ ~ t⁴/|U|³ [B].**
  - Ein fest gebundenes Paar hüpft in 2. Ordnung als Einheit. ↑ und ↓ nehmen dabei dieselbe Permutation, also ist das Vorzeichen (±1)(±1) = +1. Das entspricht Stufe A: harte Bosonen ohne Vorzeichen.
  - Frustriert sind erst Prozesse, in denen die ↑-Permutation von der ↓-Permutation abweicht. Das sind **Partnertausche** zwischen zwei Paaren, ein Prozess 4. Ordnung.

**Weltlinien-Vorzeichen bei endlicher Temperatur (2+2):**

| β | U=0 | U=−4 | U=−8 |
|---|---|---|---|
| 1 | 0,51 | 0,62 | 0,90 |
| 2 | 0,03 | 0,08 | 0,64 |
| 4 | 1·10⁻⁴ | 8·10⁻⁴ | 0,16 |
| 10 | ~10⁻¹² | 5·10⁻⁹ | 5·10⁻³ |

DQMC hat in allen unseren Läufen exakt das Vorzeichen 1.

---

## 3. Versteckte Positivität: der Lieb-Test [N]

**Idee [Lit\*: Lieb, PRL 62, 1201 (1989), Spin-Reflexionspositivität].** Man schreibt den Grundzustand als Matrix:

$$
|\psi\rangle=\sum_{\alpha,\beta}W_{\alpha\beta}\,c^\dagger_{\alpha\uparrow}c^\dagger_{\beta\downarrow}|0\rangle
\qquad(\text{alle }\uparrow\text{-Operatoren links}).
$$

Für U ≤ 0 und N↑ = N↓ ist W symmetrisch und **positiv semidefinit**.

**Zusammenhang mit DQMC [B].** Jedes Hilfsfeld liefert φ_s ⊗ φ_s mit Gewicht w_s ≥ 0. Also ist W = Σ_s w_s φ_s φ_sᵀ, und eine solche Summe ist automatisch positiv semidefinit.

**Ergebnis auf 4×4:**

| | Einträge von W negativ | Eigenwerte von W |
|---|---|---|
| U = −1, −4, −8 (2+2, 3+3, 4+4) | 37–48 % | **alle ≥ 0** |
| U = +1, +4, +8 (2+2, 3+3, 4+4) | 38–57 % | die Hälfte des Spektralgewichts negativ, **Spur W = 0** (auf 10⁻¹²) |

**Warum Spur W = 0 bei U>0 [B, N].**
- Der repulsive Grundzustand ist **ungerade unter C4** (Eigenwert −1, d-artig).
- Eine Symmetrie, die auf ↑ und ↓ als dieselbe Permutation mit Vorzeichen wirkt, lässt Spur W unverändert. Bei einem ungeraden Zustand muss die Spur deshalb 0 sein.
- Eine positiv semidefinite Matrix ≠ 0 hat aber eine positive Spur.

Allein aus der Quantenzahl folgt also: Eine vorzeichenfreie ↑/↓-Spiegeldarstellung gibt es hier nicht.

---

## 4. Kann man solche Darstellungen systematisch finden?

### 4.1 Kriterium am Hamiltonian [S/Lit\*]

Man zerlegt die Freiheitsgrade in zwei Hälften und sucht eine **antiunitäre** Abbildung Θ zwischen ihnen mit

$$
H = A + \Theta A\Theta^{-1} - \sum_k B_k\otimes \Theta B_k\Theta^{-1}.
$$

- Dann hat jedes Hilfsfeld-Gewicht die Form ⟨X, X⟩ ≥ 0.
- Praktisch prüft man: Man schreibt die Kopplung zwischen den Hälften als Σ C_kl O_k ⊗ ΘO_lΘ⁻¹. Ist die Koeffizientenmatrix **C negativ semidefinit**, ist die Bedingung erfüllt.
  - Attraktives Hubbard-Modell: C = U < 0, erfüllt.
  - Repulsives Hubbard-Modell: C = U > 0, nicht erfüllt. Nach Teilchen-Loch-Transformation auf ↓ wird daraus −U, und die Bedingung ist bei halber Füllung erfüllt.
- Die Bedingung ist hinreichend, aber nicht notwendig.

### 4.2 Der Haken beim Zustandstest [S]

Darf man Θ frei wählen, wird W **immer** positiv semidefinit: Mit der Singulärwertzerlegung W = UΣV† wählt man Θ so, dass W zu Σ ≥ 0 wird.

Der Test sagt also nur etwas, wenn Θ **vorher** festliegt, **lokal** ist (Produkt über Plätze) und eine Symmetrie von H ist.

### 4.3 Kandidaten für Θ

Ihre Liste ist kurz und durch Symmetrien bestimmt:

- Spinflip ↑↔↓;
- Spiegelung an Bindungsmitten (links/rechts) [Lit\*: Dyson, Lieb, Simon];
- Teilchen-Loch-Transformation auf einer Spinsorte, eventuell mit (−1)^i;
- Aufspalten in Majoranas γ₁, γ₂ [Lit\*: Li, Jiang, Yao 2015/16; Wei et al. 2016; Huffman & Chandrasekharan 2014]. Damit wurde das spinlose t-V-Modell bei halber Füllung vorzeichenfrei;
- Tausch von Orbitalen oder Lagen in Mehrband- und Doppellagen-Modellen.

Historisch war das *Finden* schwer: Zwischen Hirsch (1985) und der Majorana-Lösung lagen rund 30 Jahre. Das *Prüfen* eines Kandidaten ist dagegen billig.

### 4.4 Obstruktionen: wann es nicht geht

- **Quantenzahlen [B].** Eine positive Darstellung erzwingt einen Grundzustand im trivialen Sektor jeder Symmetrie, die die positive „Basis“ nur permutiert. Dazu gehört typischerweise auch ein **eindeutiger** Grundzustand. Beispiel: die Spur-Obstruktion aus Abschnitt 3.
- **Intrinsische Vorzeichenprobleme [Lit\*: Ringel & Kovrizhin 2017; Smith, Golan, Ringel 2020].** Für bestimmte chirale topologische Phasen ist bewiesen, dass *keine* lokale vorzeichenfreie Darstellung existiert.
- **Komplexität [Lit\*: Marvian, Lidar, Hen 2019; Klassen & Terhal 2019].** Ob ein *lokaler* Basiswechsel ein Vorzeichenproblem heilt, ist im Allgemeinen NP-schwer zu entscheiden.
  - Die DQMC-Lösung ist gar kein lokaler Basiswechsel, sondern nichtlokal und übervollständig. Eine lokale Suche hätte sie nicht gefunden.
- **Keine Faustregel.** „Fermionisch“ oder „Fermi-Fläche“ ist kein Hindernis: Freie Fermionen und das BCS-artige U<0-Modell sind beide vorzeichenfrei.

---

## 5. t-J-Modell: Spiegel-Kandidat [N]

**Validierung.** `code/tj_fock.py` reproduziert das Tutorial exakt (4×4, J/t = 0,4):
- E(0) = −7,691393;
- E(1) = −9,013627;
- E(2) = −10,683920, dreifach entartet.

**↑/↓-Zerlegung: strukturell ausgeschlossen [B].**
- Wegen des Verbots der Doppelbesetzung ist W_αα = 0. Damit ist Spur W = 0, und W kann nicht positiv semidefinit sein.
- Die Variante mit Teilchen-Loch-Transformation braucht N↑ + N↓ = N_s, also halbe Füllung.

**Spiegel-Zerlegung.** Die Idee kommt aus dem Bild, dass die Löcher Eigenschaften des AF-Hintergrunds tragen. Im Néel-Bild fehlt einem Loch auf A ein ↑, einem Loch auf B ein ↓. Ein Nachbarpaar besteht damit aus einem „A-Loch“ und einem „B-Loch“, analog zu ↑/↓ beim Hubbard-Modell.

- Θ = Spiegelung x → 3−x an den Bindungsmitten × Spinflip × komplexe Konjugation. Das ist die Symmetrie des Néel-Zustands.
- Die Hälften sind die Spalten {0,1} und {2,3}.
- Die d-Welle ist hier **keine** Obstruktion: d_{x²−y²} ist unter Achsenspiegelung gerade.

**Ergebnis:**

| | Gewicht mit N_L = N_R | M positiv semidefinit? |
|---|---|---|
| 0 Löcher (Heisenberg) | 100 % | **ja, exakt** |
| 2 Löcher, k=0 | 50 % (im ganzen Grundzustandsraum 38–75 %) | **nein**; auch im Block mit einem Loch pro Seite sind 16 % des Spektrums negativ |

**Warum es scheitert:**

1. **Ladungsargument [B].** Θ erhält die Teilchenzahl. Positivität verlangt deshalb N_L = N_R in jeder Komponente, d. h. ein Loch pro Seite. Der Grundzustand hat aber zur Hälfte beide Löcher auf derselben Seite.
   - Das gilt für **jede** Spiegelzerlegung in gleich große Hälften.
   - Eine Teilchen-Loch-Variante geht beim t-J-Modell grundsätzlich nicht: Der Platzraum {0, ↑, ↓} hat keine Teilchen-Loch-Symmetrie.
2. **Echte Indefinitheit [N].** Auch im passenden Block bleiben 16 % negatives Spektralgewicht, mit dem günstigsten Vorzeichen pro Block. Der Block ist exakt symmetrisch, und die Heisenberg-Kontrolle mit derselben Vorzeichenbehandlung ist sauber. Das ist die echte Vorzeichenstruktur der Lochbewegung, also der Phase String.

**Shiba-Abbildung [S].** c_{i↓} → (−1)^i c†_{i↓} bildet das **dotierte repulsive** Hubbard-Modell exakt auf das **attraktive Modell mit Zeeman-Feld** ab.
- Der AF-Hintergrund wird zum Paarkondensat (bzw. zur dazu entarteten Ladungsordnung).
- Die Löcher werden zu überzähligen Fermionen *einer* Spinsorte, also zu Fermionen ohne Partner im selben Feld. Das ist genau die Gegenprobe aus Abschnitt 1.
- Für t-J gilt das als Grenzfall großer U.

**Muster.** Wie beim repulsiven Hubbard-Modell ist die Darstellung bei halber Füllung positiv und dotiert nicht. Die Entartung des Zwei-Loch-Grundzustands passt dazu.

---

## 6. Brainstorm: Darstellungen anderer Art

Sortiert danach, *woher* die Positivität kommen soll.

### A. Anders summieren statt anders zerlegen

Bei DQMC kommt die Positivität daraus, dass Geschichten **zusammengefasst** werden, nicht aus einer Basis. Zwischen „jede Weltlinie einzeln“ und „alle Austausche in einer Determinante“ gibt es Zwischenstufen.

- **Meron-Cluster und Fermion-Bags** [Lit\*: Chandrasekharan & Wiese 1999; Chandrasekharan 2010; Huffman & Chandrasekharan 2014].
  - Man fasst Weltlinien-Konfigurationen in Klassen zusammen, deren Summe ≥ 0 ist. Damit wurden einige Modelle exakt geheilt.
  - *Frage an euch:* Lassen sich Loch-Geschichten so gruppieren, dass sich der Phase String innerhalb jeder Gruppe nicht auslöscht?
- **Übervollständige, nichtorthogonale Basen.** Positivität von e^{−βH} braucht keine Orthonormalbasis. DQMC ist ein Beispiel: dort besteht die „Basis“ aus Paaren identischer Slater-Determinanten.

### B. Valenzbindungs-Basis (passt am besten zum Paarbild) [H]

- **Bekannt [Lit\*: Liang, Doucot, Anderson 1988; Sandvik 2005]:** In der Basis aus Singulett-Bindungen *zwischen A- und B-Untergitter* ist der Heisenberg-Antiferromagnet vorzeichenfrei. Darauf beruht Valenzbindungs-QMC.
- **Lochpaar auf Nachbarplätzen:** Es ist einfach eine *fehlende A-B-Bindung*. Bewegt sich das Paar, bleiben alle Bindungen bipartit.
- **Einzelnes Loch:** Es springt von i nach j. Der Singulett-Partner k von j bindet sich danach an i. Weil i und j benachbart sind, liegen i und k auf demselben Untergitter. Es entsteht also eine **A-A-Bindung**, und man verlässt den vorzeichenfreien Teil der Basis.
- **Vermutung [H]:** In der VB-Sprache ist „das Paar trennt sich“ dasselbe wie „es entstehen Bindungen innerhalb eines Untergitters“. Das wäre eine geometrische Fassung eurer Beobachtung.

### C. Andere Freiheitsgrade (Teilchen zerlegen)

- **Slave-Teilchen.** c = h†f (Holon-Boson und Spinon-Fermion), oder umgekehrt Holon-Fermion mit Schwinger-Bosonen. Im zweiten Fall ist der Spin-Hintergrund bosonisch (Marshall-Vorzeichen), und das ganze Vorzeichen sitzt bei den Löchern.
- **Phase-String-Darstellung** [Lit\*: Weng et al.]. Sie ist exakt und macht aus dem Vorzeichen eine nichtlokale **Phase** (gegenseitiges Chern-Simons-Feld).
  - Das heilt nichts: Aus einem Vorzeichenproblem wird ein Phasenproblem.
  - Dafür ist der Ursprung der Vorzeichen sauber isoliert. Das σ·t-J-Modell im Tutorial ist genau der Schnitt, der diese Phase weglässt.
- **Majoranas oder Superalgebren**, z. B. die su(2|1)-Struktur des t-J-Modells bei J = 2t. Mir ist kein Erfolg in 2D bekannt.

### D. Das Modell ändern und die Physik behalten

- **Zweiband-Spin-Fermion-Modelle** [Lit: Quellen geprüft, Volltext nicht gelesen].
  - Konstruiert sind Fermi-Fläche plus AF-Fluktuationen, mit einer eingebauten antiunitären Symmetrie. Das Modell ist dadurch vorzeichenfrei.
  - Ergebnis: d-Wellen-Supraleitung aus AF-Fluktuationen. Das ist aber das **itinerante** Bild (Metall nahe einem AF-QCP, Paarung durch Spinfluktuationen), nicht das t-J-Bild (Löcher im Mott-AF). Berg et al. sagen selbst, dass die Methode nicht greift, wo die Nähe zum Mott-Isolator wichtig ist (lochdotierte Kuprate).
  - Nicht aus der CuO2-Struktur motiviert, sondern aus Universalität: Kritisches Verhalten hängt nur von den „hot spots“ ab (k und k+Q beide auf der Fermi-Fläche). Die Hot-Spot-Paare werden auf zwei künstliche „Orbitale“ ψx, ψy verteilt (keine O-p_x/p_y-Orbitale), und die Fermi-Fläche wird abseits der hot spots verformt. Die Yukawa-Kopplung λ φ·s ist dann flavor-offdiagonal (σ1); die Matrix kommutiert mit U = i s2 σ3 K, U² = −1, also Kramers-Paare und det ≥ 0, dasselbe Wu–Zhang-Kriterium wie in Abschnitt 1.
  - Quellen:
    - E. Berg, M. A. Metlitski, S. Sachdev, *Sign-problem-free quantum Monte Carlo of the onset of antiferromagnetism in metals*, Science **338**, 1606 (2012), arXiv:1206.0742. Idee und Konstruktion; unkonventionelle Singulett-Supraleitung am kritischen Punkt.
    - Y. Schattner, M. H. Gerlach, S. Trebst, E. Berg, *Competing orders in a nearly antiferromagnetic metal*, PRL **117**, 097002 (2016), arXiv:1512.07257. d-Wellen-Dom bei endlichem T um den magnetischen QCP; das ist die Aussage oben.
    - Folgearbeit: M. H. Gerlach, Y. Schattner, E. Berg, S. Trebst, PRB **95**, 035124 (2017), arXiv:1609.08620 (kritische Eigenschaften, z = 2).
- **Erweitertes Hubbard-Modell mit Nachbaranziehung V < 0** (Nachtrag 2026-11-21; Quellen nur über Websuche, nicht gelesen).
  - Vorzeichenfrei in DQMC ist es nur, wenn die On-site-Anziehung dominiert: |U| ≥ 4|V| bei halber Füllung (arXiv:2207.11555), ältere Zerlegungen U < −8|V|.
  - Grund: Eine direkte Zerlegung von V koppelt ↑ an i mit ↓ an j. Dann sehen die Spinsorten nicht mehr dieselbe Matrix, und det↑·det↓ ist kein Quadrat mehr.
  - Im vorzeichenfreien Bereich findet man s-Welle. Der d-Wellen-Bereich (U > 0, V < 0, nahe n = 1) hat ein Vorzeichenproblem, genau wie Stufe B+ des t-J-Tutorials.
- **Designer-Hamiltonians** [Lit\*: Kaul, J-Q-Modelle] und **eure Stufen A und B**. Man verzichtet auf das exakte Modell und behält die Universalitätsklasse.

### E. Gar nicht abtasten

- **DMRG, PEPS, Tensornetze, ED** haben kein Vorzeichenproblem. Ihre Grenze ist die Verschränkung. Für dotiertes t-J und Hubbard sind sie heute die führenden Methoden (Streifen- und Supraleitungsdebatte).
- **Diagrammatisches Monte Carlo** verschiebt das Vorzeichen in die Konvergenz einer Reihe. Der Aufwand wächst polynomial in der Ordnung statt exponentiell im Volumen.

### F. Mildern statt heilen

- Komplexe Konturen (Lefschetz-Thimbles), komplexe Langevin-Dynamik.
- Optimierte lokale Basiswechsel [Lit\*: Hangleiter, Roth, Nagaj, Eisert 2020; Levy & Clark 2021].
- Fixed-Node und Constrained-Path. Diese sind exakt, wenn die Knotenfläche stimmt (Tutorial Kap. 11).

---

## 7. Skizze: Wie man die VB-Vermutung (6.B) testen könnte [H]

Der Test benutzt das Werkzeug aus dem Tutorial, Ausgeglichenheit nach Harary (Satz S2), aber auf einem anderen Konfigurationsgraphen.

1. **Zustände.** Valenzbindungs-Bedeckungen mit zwei Löchern auf 4×4, jede Bindung orientiert von A nach B. Nicht-bipartite Bindungen brauchen eine feste Orientierungskonvention.
2. **Kanten.** Jeder Term von H (Austausch auf einer Bindung, Sprung eines Elektrons auf ein Loch) bildet einen VB-Zustand auf genau einen VB-Zustand ab, mit einem Koeffizienten.
   - Die Basis ist zwar übervollständig, aber diese „Wirkung“ ist eindeutig. Genau sie tastet ein VB-Projektor-QMC ab.
3. **Prüfen.** Ausgeglichenheit über eine Zyklenbasis, getrennt für
   - (a) den Paar-Teilraum (Löcher benachbart, nur A-B-Bindungen) und
   - (b) den vollen Raum.
4. **Erwartung bei richtiger Vermutung.** (a) ist ausgeglichen. Die frustrierten Zyklen in (b) laufen alle über Zustände mit A-A- oder B-B-Bindungen.
5. **Zum Vergleich.** Der gewichtete Frustrationsindex aus S4 zeigt, ob die Frustration teuer ist oder nur dort liegt, wo der Grundzustand wenig Amplitude hat.

Offene Fragen dabei:
- die Wahl der Orientierungskonvention für nicht-bipartite Bindungen;
- die Fermion-Vorzeichen der Lochsprünge in der VB-Darstellung;
- ob man sich auf nächste-Nachbar-Bindungen beschränkt oder beliebig lange Bindungen zulässt. Letzteres ist nötig, wenn man den vollen Hilbertraum aufspannen will.
