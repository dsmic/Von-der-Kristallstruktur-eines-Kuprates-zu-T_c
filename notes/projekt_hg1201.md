# Projekt: T_c von Hg1201 aus ab initio Parametern, NQS-Steifigkeit und DQMC-Eichung

Stand 21.11.2026. Entschieden: so machen wir es.

Ergebnis wird eine **Abschätzungskette**, keine kontrollierte Rechnung. Ziel ist ein T_c mit ehrlichem Fehlerband
(erwartet etwa Faktor 2) und ein Materialvergleich, der robuster ist als die einzelne Zahl.

## Idee

T_c ≈ c · ρ_s(0)

- ρ_s(0): Phasensteifigkeit des Grundzustands im repulsiven Einband-Modell mit Parametern (t, t′, t″, U) aus ab initio Rechnungen.
- c: Verhältnis T_KT/ρ_s(0). Es wird am attraktiven Hubbard-Modell geeicht, wo DQMC exakt ist.
  - c(7/8) = 0,90 ± 0,04 (T_KT ≈ 0,141, ρ_s(0) ≈ 0,157; Stufe 3 + 3b, 24.11.).
  - c = 0,90 ± 0,05 bei U = −4, n = 0,5 (Stufen 2c/2d, 22.11.: T_KT = 0,121 ± 0,006, ρ_s(0) = 0,135 ± 0,005; 8×8-Grundzustandsreferenz ρ_s0 = 0,135(2); Details in notes/literatur_und_plan.md).
  - Für die d-Welle kommt eine Knoten-Korrektur dazu.
- Konvention: ρ_s = (⟨−k_x⟩ − Λ_T)/4 pro Platz, das KT-Kriterium lautet ρ_s = 2T/π. Siehe `code/smoqy_read.py`.

## Phasen

| Phase | Inhalt | Werkzeug | Dauer (Schätzung) |
|---|---|---|---|
| A | T_KT und ρ_s(T→0) für das attraktive Modell; Faktor c(U, n), auch bei kleinem n | SmoQyDQMC, i9 | läuft |
| B | DFT + Wannier: t, t′, t″ für Hg1201 und La₂CuO₄ | Quantum ESPRESSO 7.6 + Wannier90 (conda env `dft`) | PBE-Teil erledigt 21.11. (hg1201/README.md) |
| C | NQS-Steifigkeit am attraktiven Modell, gegen DQMC geprüft | NetKet, GTX 1070 Ti | ~1 Monat |
| D | U für ein Band (cRPA); ρ_s(0) des repulsiven Modells: Hg1201, La₂CuO₄, t′ = 0 | RESPACK; NetKet | 1–2 Monate |
| E | T_c mit Fehlerbudget; Verhältnis Hg1201/La₂CuO₄ gegen 97 K/38 K | – | kurz |

### B im Detail

1. Struktur Hg1201: P4/mmm, stöchiometrisch (δ = 0).
   - Gitter: a = 3,8829 Å, c = 9,5129 Å.
   - Atomlagen: Hg (0,0,0); Ba (½,½,±0,2988); Cu (0,0,½); O1 (½,0,½), (0,½,½); O2 apikal (0,0,±0,2073).
   - Quelle: Chmaissem et al., Physica C 1993 (Neutronen, 296 K), über den NIST-HTS-Eintrag A00330.
2. Pseudopotentiale: normerhaltend (PseudoDojo), weil RESPACK das in Phase D voraussetzt. Aus dem Gedächtnis, vor Phase D prüfen.
3. Rechnungen: SCF (PBE) → Bänder → nscf auf einem k-Gitter → Wannier90.
   - Einband (Cu d_{x²−y²}) mit Entwirrung.
   - Drei-Band (Cu d_{x²−y²}, O p_x, p_y) als Gegenprobe.
4. Validierung gegen Hirayama et al. 2018, Tabelle III (selbst gelesen):
   - GWA: t = 0,453 eV, t′/t = −0,16;
   - cGW: t = 0,461 eV, t′/t = −0,26, U(0) = 4,37 eV.
   - (0,509/−0,127/0,077 eV stammen aus arXiv:1902.00122, also einer späteren Rechnung.)
   - Pavarini et al. 2001 (LDA-NMTO) geben |t′/t| als Bereich an; bei La₂CuO₄ etwa 0,1.
5. Unsicherheit von t′ bestimmen:
   - Einband- gegen Drei-Band-Route;
   - Abhängigkeit vom Energiefenster;
   - PBE gegen LDA.

### C im Detail

- Messgröße: ρ_s(0) aus der Energiekrümmung E(φ) bei Fluss φ durch den Torus. Dafür braucht man komplexe Amplituden.
- Weil Bias-Auslöschung nötig ist: E(φ) − E(0) korreliert schätzen, also mit derselben Startwellenfunktion und kurzen Nachoptimierungen. Den Schätzer der Paarverschiebung aus dem t-J-Tutorial (Stufe B+) als zweiten Weg prüfen.
- Referenz: DQMC ρ_s bei tiefem T (L = 8 … 16) für das attraktive Modell.
  - Auf L=8 sättigt ρ_s0 ab β = 12,5 bei 0,135(2) (Stufe 2d).
- Reihenfolge in C: 4×4 bei 1/2 gegen ED (NetKet-Lanczos, 3,3·10⁶ Zustände) → 8×4 und 8×8 bei 1/2 gegen DQMC → dasselbe bei 7/8.
- Zielfüllung n = 7/8 (wie δ = 1/8 in D), festgelegt am 22.11.:
  - Gitterleiter 4×4 → 4×8 → 8×8. 6×6 entfällt (31,5 Elektronen).
  - 4×4: ED-Referenz (7↑7↓, 1,3·10⁸ Zustände, matrixfrei mit Translationen), dazu DQMC als Gegenprobe.
  - 4×8: nur DQMC bei T → 0, beide Richtungen (Λ_yy wird schon gemessen, `smoqy_read.py` muss erweitert werden).
  - DQMC-Serie bei n = 7/8:
    - T_KT aus L = 8, 12, 16;
    - Referenzen bei T → 0 auf 4×4, 4×8 und 8×8 (β = 10 … 25+).
  - Erwartung: CDW-Konkurrenz nahe n = 1, deshalb vermutlich kleineres T_KT und ein anderes c als bei n = 0,5.
- DQMC-Warteschlange `code/stage3_queue.sh` gestartet am 22.11. um 12:28 (höchstens 22 Läufe gleichzeitig):
  - 8×4 bei n = 0,5, β = 10 … 25 (Ausgabe in data/stage2d);
  - n = 7/8:
    - T_KT-Scan L = 16 (β = 6,25 … 12,5, 4 Replikas), L = 12 und L = 8 (β = 5 … 12,5);
    - Referenzen bei T → 0: 8×8 (β = 15 … 30), 8×4 und 4×4 (β = 10 … 30).
  - Ausgabe in data/stage3, Protokoll in data/stage3/queue.log.
- Erste Ergebnisse Phase C (23.11.), U = −4, n = 1/2:
  - DQMC 8×4 bei β ≥ 15: ρ_s0,x (lange Richtung) = 0,135(2), ρ_s0,y (kurze) = 0,124(4).
  - ED 4×4, 4↑4↓ (`code/ed_flux.py`, data/ed/ed_flux.jsonl):
    - E₀ = −26,91954; ρ_s0 = 0,1326 aus dem Fit A ≤ 0,15; ⟨−k_x⟩ = 0,550.
    - Ab A ≈ 0,3 kreuzen Niveaus: E(A) wird flach (Paar-Periode A = π/4).
    - μ-Fenster für N = 8: μ zwischen −2,985 und −2,907 (Breite 0,077), Paarlücke 0,70.
    - Folge: DQMC 4×4 ist bei β ≤ 30 noch merklich mit N = 6/10 gemischt. Läufe β = 20, 30 in data/stage3c.
  - NQS 4×4 (`code/nqs_ahm.py`: AGP + Jastrow + MLP; GPU ~/tmp/ahm_nqs; Ergebnisse in data/nqs):
    - E₀ = −26,8714(16), 0,18 % über ED.
    - ΔE(0,1) = 0,040(2) gegen ED 0,0422; ΔE(0,2) = 0,171(2) gegen 0,1666.
    - Daraus ρ_s0 ≈ 0,124 … 0,134 gegen ED 0,1326: innerhalb des 15-%-Kriteriums.
    - Bei A = 0,3 folgt die NQS dem diabatischen (quadratischen) Ast.
  - SBP-Transformer (`code/nqs_sbp.py`, Nachbau von arXiv:2608.12465; d=32, 4 Schichten, 4 Köpfe, P=27 873; MinSR, 2048 Samples; 5,5 s/Schritt):
    - 4×4: E₀ = −26,9180(5), also 6·10⁻⁵ relativ zu ED, Varianz 0,019.
    - ΔE(0,1) = 0,0427(7) gegen ED 0,0422; ΔE(0,2) = 0,1681(9) gegen 0,1666.
    - ρ_s0 = 0,134(3) gegen ED 0,1326, also 1 %.
    - 8×4, 8↑8↓ (7,4 s/Schritt, Varianz 0,08):
      - E₀ = −53,6141(12).
      - ΔE_x(0,1) = 0,0875(17), daraus ρ_x = 0,137(3); mit +2 % Anharmonizitätskorrektur (Gesamttwist φ = 0,8, Form aus der 4×4-ED) 0,140(3). DQMC: 0,135(2).
      - ΔE_y(0,1) = 0,0838(17), daraus ρ_y = 0,132(3). DQMC: 0,124(4).
      - Die Abweichung beträgt +4 % bzw. +6 %, je etwa 1,5σ. Die Anisotropie hat dasselbe Vorzeichen.
    - 7/8 (24.11.), gleiches kleines Modell:
      - 4×4: E₀ = −41,4669(9), 9·10⁻³ über ED, Varianz 0,05.
        - ΔE(0,1) = 0,0506(14) gegen ED 0,0457; ΔE(0,15) = 0,1097(16) gegen 0,0994.
        - Daraus ρ_s0 ≈ 0,160 gegen ED 0,146, also +10 %.
        - Der Fehler der absoluten Energie wächst mit dem Twist: 0,009 / 0,014 / 0,020. Die verdrillten Zustände sind schlechter konvergiert (Varianz 0,08 / 0,11), die Fehler heben sich nicht auf.
      - 8×4 (14↑14↓, Varianz 0,2–0,3):
        - ρ_x = 0,171(8) gegen DQMC 0,147(3), also +16 %;
        - ρ_y = 0,166(4) gegen 0,160(3), also +4 %.
      - Folgerung: Bei 7/8 überschätzt das kleine Modell ρ systematisch, weil die verdrillten Zustände schlechter konvergieren. Gegenmaßnahmen: längere Nachoptimierung (Diagnose-Lauf auf 4×4 läuft), größeres Modell, mehr Samples.
      - 8×8 bei n = 1/2 lief beim ersten Versuch in einen GPU-OOM (10 GB); neu gestartet mit chunk 256 und chunk_size_bwd 128.
      - 24./25.11. (ns = 1024 statt 2048 wegen OOM im SR-Update; 9–11 s/Schritt):
        - 8×8 n = 1/2: E0c −108.0706(25), ΔE(x, 0,07) = 0,0851(36) → ρ_s0 = 0,137(6) inkl. +1 % Anharmonizität; DQMC 0,135(2).
        - 8×8 n = 7/8, A = 0, 1200 Schritte: −166.3824(31) gegen varbench-AFQMC −166.479(5) (Fehler 1,5·10⁻³ pro Platz); nach +400: −166.3949(22).
        - 8×8 n = 7/8, ΔE(x, 0,07) = 0,1012(31) → ρ_s0 = 0,163(5); DQMC 0,157(4), also +4(4) %.
      - 4×4 n = 7/8, Ursachensuche für die +10 % gegen ED: Twist-Zusatzfehler ≈ 0,003–0,005 bei A = 0,1 unabhängig von
        Optimierungslänge, komplexem y (--cy) und Modellgröße (d = 48, 6 Schichten, 89k Parameter: ΔE +8 %). Test mit ns = 6144, lr 0,005 läuft.
    - Technik:
      - Parameter und Jacobi-Matrix in float64, Vorwärtslauf in float32. Mit float32-Parametern wird MinSR NaN; volles float64 ist 4× langsamer.
      - Für Chunking braucht es den Laufzeit-Patch `code/nk_patch.py` (NetKet 3.20.3 / JAX 0.8.0).
- DQMC-Serie n = 7/8 fertig am 23.11. um 20:47 (`code/stage3_ana.py`, data/stage3/stage3.json):
  - Schnittpunkte mit 2T/π (linear zwischen T = 0,160 und 0,135 interpoliert): L = 8: 0,156; L = 12: 0,151; L = 16: 0,1475.
  - Mit dem Ansatz T(L) = T_KT + a/ln²L folgt T_KT ≈ 0,136 ± 0,007. Das T-Gitter ist grob; bei Bedarf T = 0,14 … 0,15 nachrechnen.
  - Nachtrag 24.11. (Stufe 3b, T = 0,150 und 0,140 ergänzt, L = 16 mit 4 Replikas): Schnittpunkte L = 8: 0,157; L = 12: 0,152; L = 16: 0,150.
    - Fit T_KT + a/ln²(L/l0): l0 = 1 → 0,141 (L = 12 liegt exakt auf der Geraden); l0 = 0,5 → 0,138; l0 = 2 → 0,145. Also T_KT = 0,141 ± 0,004.
    - c(7/8) = 0,141/0,157 = 0,90 ± 0,04, gleich c(1/2).
  - ρ_s(0) aus 8×8, β = 15 … 30, beide Richtungen: ≈ 0,157 ± 0,004. Konsistent mit 12×12 und 16×16 bei β = 12,5 (0,145 … 0,156).
  - c(7/8) = 0,87 ± 0,05 (nach 3b: 0,90 ± 0,04). Das entspricht c(1/2) = 0,90 ± 0,05: c ist robust gegen die Füllung.
  - Entgegen der Erwartung sind T_KT und ρ_s bei 7/8 größer als bei 1/2. Eine CDW-Unterdrückung ist bei 7/8 noch nicht sichtbar.
  - T → 0-Referenzen bei 7/8:
    - 8×4: ρ_x ≈ 0,147(3) (lange Richtung), ρ_y ≈ 0,160(3);
    - 4×4: 0,12 … 0,15, verrauscht und vermutlich N-gemischt;
    - 8×8: 0,157(4).
  - Gegenprobe 4×4 bei n = 1/2 gegen ED (0,1326):
    - DQMC β = 20: x 0,129(5), y 0,141(9);
    - DQMC β = 30: x 0,121(6), y 0,130(5).
    - Verträglich innerhalb von etwa 1,5σ, eine N-Mischung ist nicht auflösbar.
- ED 4×4 bei 7/8 (7↑7↓, matrixfreies Lanczos `code/ed_lanczos.py`, data/ed/ed_lanczos.jsonl, 23.11.):
  - E₀ = −41,476276. ΔE(A) = 0,011592 / 0,045686 / 0,099437 bei A = 0,05 / 0,1 / 0,15.
  - Daraus ρ_s0 = a/32 mit a = 4,659 (Fit aus A = 0,05 und 0,1), also ρ_s0 ≈ 0,146.
  - μ-Fenster für N = 14 zwischen −2,146 und −2,073 (Breite 0,073), Paarlücke 0,87.
  - Speicher: höchstens etwa 10 GB pro Lauf (komplex); ein Lauf dauert ~40 min.
- ED 4×4 bei 7/8, für später:
  - Der Nutzer hat 4×4 bei 7/8 im abstoßenden Modell schon einmal matrixfrei gerechnet: https://github.com/dsmic/Hubbard_ansatze/blob/main/hubbard_shell.cpp (nach seiner Erinnerung matrixfrei; noch nicht angesehen).
  - Für Phase C anpassen: U < 0, Fluss als komplexe Hüpfphasen, E₀(φ) bei kleinem φ.

### D im Detail

- U per cRPA (RESPACK) für das Einband-Modell. Erwartet wird ein kleinerer Wert als cGW (Hirayama: U = 4,37 eV, U/t ≈ 8,6). Deshalb ρ_s(0) für U/t aus dem Bereich 6 … 10 rechnen.
- Gitter 8×8, δ = 1/8. Kontrolle auf einem zweiten Gitter (10×10 oder schräg), weil ein Streifen der Periode 8 genau in 8×8 passt.

### Ergebnis B (PBE, 21.11.) und Folgen für D

- Einband-t′/t aus PBE: Hg1201 −0,19, La₂CuO₄ −0,06 (stabil über die Fenster). Der Kontrast hat dieselbe Richtung wie bei Pavarini und Hirayama-cGW, ist aber stärker.
- Ursache, mit dem Zweiband-Modell d_{x²−y²} + d_{z²} geprüft:
  - Das reine d_{x²−y²} hat in beiden Materialien t′/t ≈ −0,19.
  - Bei La liegt d_{z²} näher: ΔE = 0,9 … 1,4 eV gegen 1,8 … 2,2 eV bei Hg.
  - Bei La koppelt d_{z²} stärker: t_{xz} = 0,17 … 0,22 eV gegen 0,08 … 0,10 eV.
  - Das ist der Sakakibara-Mechanismus.
- Das effektive t′ von La hängt stark vom Verfahren ab: PBE −0,06, GWA −0,195, cGW −0,15. Bei Hg: −0,19 / −0,16 / −0,26.
- Folgen für D:
  - (a) Der t′-Scan wird auf −0,05 … −0,30 erweitert. Damit sind beide Materialien auf allen Ebenen abgedeckt, und der Materialvergleich wird zur Frage, wie stark ρ_s(0) von t′ abhängt.
  - (b) Für La₂CuO₄ wird der Wert als Band über die Verfahren angegeben.
  - (c) Das Einband-Modell von La ist fraglich (Hirayama sagen das selbst). Eine Zweiband-NQS-Rechnung (8×8×2 Orbitale) wäre die saubere Probe, ist aber erst nach C realistisch.

## Stand 27.11.: repulsives Modell auf 4×8 (Serien 10–15, GPU-Box ~/tmp/ahm_nqs)

- Energie 4×8 PBC, 14↑14↓, U = 8, t′ = 0: E = −24.415(4) (vier Auswertungen, Sampler-Varianten ohne systematische Verschiebung) gegen varbench-HFDS −24.426(2). varE ≈ 1,0 gegen 0,021 bei HFDS.
- 4×4 U = 8: Grundzustand entartet über K = (0,0), (π,0), (0,π) (ED nach Impulssektoren, code/ed_ksector.py); der 2,9-%-Fehler der SBP dort ist also kein K ≠ 0-Problem.
- APBC-y (geschlossene Schale bei t′ = 0): E = −24.2757(31). Start vom PBC-Optimum bleibt bei −24.03 hängen → getrennte lokale Minima; Twists deshalb immer warm vom A = 0-Optimum mit gleichem Rand.
- Twist-Test t′ = 0 (ρ = ΔE/(2NA²), Kontrolle reproduziert auf 0,002):

| | x (A = 0,2) | y (A = 0,14) |
|---|---|---|
| APBC-y | 0,075 | 0,091 |
| PBC | 0,082 | 0,074 |

  ≈ 0,4 × freies Gas, randunempfindlich in x → Drude-Gewicht eines korrelierten Metalls.
- d-Paarkorrelation P_d(0,d) (y-Richtung, d = 2/3/4): freies Gas APBC-y 0,0145/−0,0019/0; NQS APBC-y |0,0155|/−0,0020(8)/−0,0010(6); PBC 0,0186/0,0025(13)/0,0038(19) → keine Paarung bei t′ = 0.
- Grenzwert-Reihenfolge (D_s: statisch transversal, q → 0) auf 4×8 bei T = 0 nicht umsetzbar: freies Gas mit geschlossener Schale gibt transversal 0,25 gegen 0,34 uniform (Hg-Parameter); erst ab ~16×32 trennt das. Option `--mod T/L` existiert trotzdem.
- Argumentation: (3) P_d entscheidet SC ja/nein, (4) dann ρ_s(0) = D aus dem Twist (sauberer Supraleiter bei T = 0). Endliche Größe grob über ρ_free(∞)/ρ_free(4×8) korrigierbar (Hg-Parameter: 0,259 / 0,34).
- Freie Schalen 4×8 n = 7/8: APBC-y geschlossen für t′ = 0 (Lücke 0,61) und für die Hg-Parameter t′ = −0,19, t″ = +0,18 (Lücke 1,01), offen für t′ = −0,2 ohne t″.
- Neue Code-Optionen nqs_sbp.py: `--tpp`, `--eloc` (E_loc-Ausläufer, Dichte, Korrelationen), `--pair N` (P_d), `--hopr`, `--mod T|L --Am`.
- Läuft: Serie 15, Hg-Parameter auf 4×8 APBC-y (h48a_A0, dann A0c, x0.2, y0.14).

## Stand 28.11.: Hg-Parameter gegen t′ = 0 auf 4×8 APBC-y (Serie 16/17)

- P_d-Messung hatte bei APBC keinen Eichfaktor (Werte komplex) → korrigiert: b+_ij mit e^{iA0·(r_i+r_j)}; zusätzlich G(r) für P̄_d (code/pd_wick.py, Wick-Referenz freies Gas und aus NQS-G).
- Twist (Kontrolle h48a_A0c E = −26.6796(28)): ρ_x = 0,185(2), ρ_y = 0,143(3); freies Gas 0,342/0,290 → 0,54/0,49 (t′ = 0: 0,40/0,41).
- Vertex P_d − P̄_d, r = (0,2),(2,0),(2,2),(0,3),(0,4): t′ = 0 +0,0101/+0,0138/+0,0031/+0,0022/+0,0012; Hg +0,0034/+0,0159/+0,0033/−0,0014/−0,0018 (±0,0005…0,0016).
- → Keine Verstärkung der Paarung durch t′, t″; Kriterium D/Schritt 3 nicht erfüllt. Ohne Paarungssignal im repulsiven Modell trägt die Kette nicht (kein sinnvoller früher Wechsel zum attraktiven Modell).
- Offen: Serie 17 (h48a_dw8, starke d-Saat Δ0 = 0,8 von Null) prüft lokales Minimum ohne Paarung.

## Stand 29.11.: 4×16, Review, DMRG, neue Geometrien

- 4×16 PBC t′ = 0 (Serie 18, p416_s2 nach 1000 Schritten): E = −48,519(7), varbench-HFDS −48,192(3) (varE 0,44, Streifen-Vorgabe), DMRG-Zylinder −48,073 (andere Ränder). Unabhängige Neuauswertung (Review) −48,53(4). Spin-Antiphase bei d ≈ 8 (λ = 8-Hinweis).
- Vertex P_d − P̄_d dort (p416_s1, ns 4096): d = 2/4/6/8: +0,0122(20)/+0,0046(16)/+0,0048(13)/+0,0019(9) — positiv bis d = 8, anders als 4×8.
- NetKet VMC_SR: on_the_fly=None wählt die On-the-fly-NTK, die pro Chunk die Jacobi-Matrix aller Samples bildet (OOM bei ns 4096 auf 4×16). Jetzt on_the_fly=False (dicht, gechunkt): 4×16 ns 4096 = 46 s/Schritt auf der 1070 Ti.
- Review (Opus, 29.11.): kein Code-Fehler (Eichfaktor per ED geprüft, H gegen unabhängige Konstruktion, ρ-Formel = Paiva-Konvention). Wichtig: 4×8-Schluss nicht belastbar (Paarüberlapp bei Lx = 4, systematische Streuung 0,002–0,003 zwischen Zuständen); auf Lx = 4 ist t″_x bei APBC-x exakt null, bei PBC-x doppelt; Twist überschätzt ρ vermutlich um einige %. Experiment: J ≈ 0,04 t, unser D (TDL-skaliert) ≈ 0,14 t → ρ_s ≪ D nötig.
- Serie 19 (läuft): 4×16 APBC-x, Δ0 = 0,8: h416a (t′ = −0,19, effektiv t″ nur in y), dann q416a (t′ = 0); P_d auf der GPU dazwischen.
- DMRG: code/dmrg_cyl.jl (ITensors, gewählt; schneller als TeNPy-Variante code/dmrg_cyl.py), Zylinder periodisch um die Breite, offen in Längsrichtung. Validierung 16×4 t′ = 0 bei χ bis 6000 läuft (data/dmrg/v164_t0.out).
- 1/8 ist die Streifen-Kommensurabilität (ungünstigster Punkt); Hg1201 optimal bei p ≈ 0,16. c ist füllungsrobust (c(7/8) ≈ c(1/2)).
- **Festgelegt (29.11.), nach den laufenden Rechnungen:**
  - GPU-Box (VMC): **6×12 PBC/PBC, 31 + 31 (p = 0,139)**, Hg und t′ = 0; freie Schalen beide geschlossen (Lücke 0,47 / 0,27), Breite 6 ohne Plaketten- und t″-Artefakt.
  - i9 (DMRG): **32×4-Zylinder, 54 + 54 (p = 0,156)**, Hg und t′ = 0, χ bis ~6000; t″_y um den Umfang: t″/2 (Doppelzählung) oder beide Ränder vergleichen.

## Abbruchkriterien

| nach | Kriterium | sonst |
|---|---|---|
| B | Hg1201: t′/t innerhalb von ±0,05 von −0,25 | Wannier-Konstruktion prüfen |
| C | NQS-ρ_s(0) am attraktiven Modell innerhalb von 15 % von DQMC | Schätzer überdenken, D nicht beginnen |
| D | t′ = 0: keine d-Paarkorrelation P_d(r) über dem freien Gas (neu 27.11.; die Twist-Krümmung misst dort Drude-Gewicht ≈ 0,08, nicht ρ_s) | NQS-Ergebnis für t′ ≠ 0 nicht vertrauenswürdig |

## Fehlerbudget (vorläufig)

| Quelle | Größe |
|---|---|
| U/t (Einband, verfahrensabhängig) | ρ_s(0) ändert sich vermutlich um Faktor ~1,5 über U/t = 6 … 10 (in D bestimmen) |
| t′ (Herunterfalten) | ±0,05 → in D als Scan |
| ρ_s(0) auf 8×8 (Größe, Bias) | ~20–30 % |
| c (Übertragung s → d) | Faktor ~2: c_d = 0,893·(1 − b), b = linearer λ⁻²(T)-Abfall pro T_c; YBCO b ≈ 0,5–0,6 (aus dem Gedächtnis) → c_d ≈ 0,36–0,45. Reines BCS unbrauchbar (s ≈ 6, Quasiteilchenstrom-Renormierung fehlt). Hg1201-λ(T) später nachschlagen |
| Einband-Modell selbst (Zhang-Rice, d_z²) | nicht quantifiziert, nur über den Materialvergleich testbar |

Das Verhältnis T_c(Hg1201)/T_c(La₂CuO₄) ist robuster: c und die d-Korrektur kürzen sich weitgehend heraus.

## Literatur (gelesen: nur Abstract bzw. Suchergebnis, außer wo anders vermerkt)

- Pavarini, Dasgupta, Saha-Dasgupta, Jepsen, Andersen, PRL 87, 047003 (2001), cond-mat/0012051
- Hirayama, Yamaji, Misawa, Imada, PRB 98, 134501 (2018), arXiv:1708.07498 (Jahrgang und Seite aus dem Gedächtnis)
- Morée et al., arXiv:2206.01510
- Rende, Viteritti, Georges, arXiv:2608.12465 (NQS, t-t′-U, d-Welle)
- Paramekanti, Randeria, Trivedi, PRB 70, 054504 (2004)
- Qin et al., PRX 10, 031016 (2020) (t′ = 0: keine SC)
- Cui, …, Chan, Nat. Commun. 16, 1845 (2025), arXiv:2306.16561 (gelesen per pdftotext): DMET/CCSD ab initio, 2×2-Impurity, Paarordnung und -lücke, BCS-T_c, keine Phasenfluktuationen
- Chmaissem et al., Physica C 1993 (Struktur Hg1201), NIST HTS A00330

**DMRG-Validierung 16×4 t′=0 (29.11., fertig):** E(χ=6000) = −48.0327 (varbench χ=10⁴ −48.053, extrap. −48.073), 4.9 h.
d-Wellen-Vorzeichen (P_yy,P_xx>0, P_yx<0), aber schwach: P_yy(4)=9e−4 → P_yy(8)=2e−4; Dichte zeigt Streifen λ≈7–8.
**Gestartet:** data/dmrg/run324.sh — 32×4, 54+54, erst Hg (t″_y = t″/2 wegen Faltung), dann t′=t″=0; Messung bei χ=2000,3000,4000,6000.
**30.11.:** h416a_s1 (Hg 4×16) nach 500 it in Schlussauswertung (neval 65536) GPU-OOM (7.2 GB-Alloc; t′,t″ → ~3× mehr connected elements als t′=0), mpack nicht gespeichert → h416a_s2/pdh416a ohne Input. v9: mpack vor der Auswertung speichern, Auswertung in Teilen (--evalpart 16384). runsbp20.sh wiederholt h416a nach sbp19.done (q416a_s2, pdq416a laufen regulär).

**Literatur (30.11., Volltexte via Subagent gelesen, Abbildungen/SM teils nur Zusammenfassung):**
- Chung et al. PRB 102, 041106 (2020), arXiv:2004.03001: 48×4, 1/8; t′=−0.25: halbgefüllte Streifen λ=4, *Plaketten*-d-Welle (P_yy vs P′_yy entgegengesetzt, P_xx,P_yx klein, exp.), K_SC=1.62(5) aus Fit d=10–30; t″_y=−0.25 (t′=0): gewöhnliche d-Welle, K_SC=2.13(5). „negative t′ suppresses rather than enhances the d-wave pairing“; Breite 4 nicht repräsentativ.
- Y.-F. Jiang, Devereaux, H.-C. Jiang PRB 109, 085121 (2024), arXiv:2303.15541: 6-Bein, U=12, δ≤1/8, m≤50000: t′<0 isolierend (SC exponentiell, Wigner-Kristall), t′=0 Streifen K_c≈0.06, t′>0 d-SC K_SC≈1.65, K_c≈1.5.
- Xu, Chung, Qin, Schollwöck, White, Zhang Science 384 (2024), arXiv:2303.08376: U=8, t′=∓0.2, AFQMC (Breite bis 12, TABC, Pinning- und Paarfeld h_d → Δd via Hellmann-Feynman, Extrapolation 1/Ly und h_d→0, Breite 4 ausgeschlossen) + DMRG Breite 4/6. Lochdotiert: SC koexistiert mit teilgefüllten Streifen (Füllung 0.6–0.8; halbgefüllt nur Breite-4-Artefakt), Kuppel; Δd(TDL) ≈ 0.017(3) bei 1/8, 0.016(2) bei 1/5 [SM, nur Zusammenfassung]. Extreme Empfindlichkeit auf Größe/Randbedingungen (elektronendot.: PBC starke Paarung, APBC keine). t′=0: gefüllte Streifen, keine SC.
**30.11. abends, Plan geändert:** Breite 4 nur noch Validierung (Xu et al.: Breite 4 Artefakt; h416a mit APBC-x ohne t″_x). h416a_s2 gestrichen. runsbp22.sh (Box): pd an q416a_s2, h416a_s1, q416a_s1 (gleicher Trainingsstand; s1-vs-s2-Effekt bei t′=0 entscheidet, ob 12×6 s2 braucht), dann 12×6 PBC/PBC 31+31 (p=0.139, Schalen geschlossen: Xu 0.16, t′=0 0.27, Hg 0.47): x126 (t′=−0.2, Xu-Eichpunkt mit SC) → q126 (t′=0, ohne SC) → h126, je s1 + Paarmessung. Idee: 12×6 als an Xu/Qin geeichter Indikator; danach transversale Antwort A_y(x) für ρ_s vs. D. DMRG i9 nur 4-Bein (6-Bein RAM/χ unmöglich). CP-AFQMC (~2 Wo Entwicklung + 4–7 Wo i9) bzw. Cloud-GPU als Option für große Cluster.

### 30.11. spät: Chunk-Profiling 12×6 (runsbp23 ersetzt runsbp22)
- nvidia-smi dmon am 4×16-Lauf (chunk 16): SM 100 %, Speichercontroller ~10 %, 117/180 W → weder Bandbreite noch Rechenleistung voll, vermutlich auslastungs-/latenzbegrenzt (kleine Kernels; nicht profiliert).
- runsbp23: nach h416a_s1 zuerst `--profile` 12×6 Hg mit chunk/chunkbwd 8/128, 16/256, 32/256, 32/512, 64/512 (prof126_*.out, prof126.dmon); schnellste Einstellung → prof126.choice, wird für tr6 (12×6-Training) verwendet; danach Queue wie runsbp22.
- Zweck: (a) Box-Läufe beschleunigen, (b) Abschätzung H100/A100: steigt Zeit/Sample stark mit chunk → große Chunks auf 80 GB lohnen.

### 30.11. spät: Option „abgeschwächtes Ziel“ (nach Ergebnissen erneut vorschlagen!)
SC experimentell voraussetzen → T_c ≈ c·D·t (sauberer SC bei T=0: D_s = D, SWZ aus dem Gedächtnis). Messen: transversale Antwort (--mod T → ρ_s ohne Annahme) und D (korreliert nachtrainierte Twist-Zustände oder −⟨K_x⟩ − paramagnetischer Term; getrennt trainierte Twists zu verrauscht: ΔE(π) ~0,3–0,4 bei 12×6 ≈ Variationsfehler). Ergebnis als Spanne c·ρ_s(T) … c·D; ρ_s direkt gegen gemessenes λ_ab von Hg1201. Haken: Streifen-Isolator → D≈0 (Widerspruch Modell/Material); KT = obere Schranke. Zuerst --mod T/L Signal/Rauschen auf 4×16 prüfen. Aufwand ~3–6 h/Modell Box.

### 1.12. früh: Profiling-Ergebnis, runsbp24
- expect H (12×6 Hg, 4096 Samples): chunk 8 → 115 s, 16 → 92 s, 32 → 58 s, 64 → 54 s (Sättigung ab ~32–64). Box ist bei chunk 16 auslastungsbegrenzt.
- Voller SR-Schritt 12×6: OOM bei allen chunks (JAX nutzt standardmäßig nur 75 % = 6,1 GB; Fehler „INTERNAL: No valid config found!“, kein RESOURCE_EXHAUSTED → alter Fallback hätte nicht gegriffen). 512-MiB-Allokation = NTK 8192² float64.
- runsbp24: XLA_PYTHON_CLIENT_MEM_FRACTION=0.95, Profil voller Schritt erneut (64/256, 64/128, 16/256, 16/128) → prof126m.choice; Fallback bei jedem Fehler; Auswertungen/Paarmessungen mit chunk/pairchunk 64 (Fallback 16).
- Paarmessung 4×16 (pdq416a) langsam: erste Verschiebung erst nach ~80 min (inkl. Eval) → Zeit pro Verschiebung prüfen.

### 1.12. DMRG 32×4 t′=0 fertig, Chung-Benchmark gestartet
- c324_t0: E(6000) = −103,8564, 11,6 h, 66 GB Peak. Gefüllte Streifen λ≈6,2; P_yy nicht konvergiert (K_SC≈2,9, Fits schlecht).
- c324_hg bis χ=6000: K_SC 1,89 (χ=6000) / 1,77 (extrap.), K_CDW 0,30±0,05, λ=3,12 halb gefüllt → CDW dominant, Bild wie Chung t′=−0,25 (4 Beine).
- Gestartet 05:4x: runchung.sh, 32×4 56+56 t′=−0,25 (Chung: 48×4, K_SC=1,62(5)), gleiche χ-Folge → c324_chung.{out,txt,jls}. Zweck: Fit-/Extrapolationskette gegen Literatur kalibrieren.
- Offen (später vorschlagen): Sind gefüllte Streifen (t′=0) wirklich isolierend? G(r) aus c324_t0.jls messen oder Ladungslücke E(N±2). Bisher nur Literatur/HF-Erwartung. Grafik Streifen: data/dmrg/stripes_324.png (code/plot_stripes.py).

### 1.12. vormittags: v11 sparse Paarschätzer
- Ursache langsame Paarmessung: NetKet füllt 4-Fermion-Operatoren auf 10976 Verbindungen/Sample auf (4×16), ~15–23 ≠ 0 → v11 wertet nur ≠0 aus (gemeinsamer Sample-Satz, --paircheck gegen NetKet: rel. 7e-6). pdq416a: 8:50 min statt >6 h; Werte mit v10 innerhalb 0–1,8σ.
- H selbst: 12×6 Hg 745 aufgefüllt vs ~430 echt (t′=0: 249 vs ~145) → Training ~1,3–1,5× möglich über eigenen lokalen Kernel. Nutzer: „erstmal nicht“ (1.12.).
- runsbp25 läuft: pd 4×16 (q s2, h s1, q s1) → Profil 12×6 voller Schritt (mem 0.95) → 12×6 x/q/h s1 + pd.

### 1.12. 4×16-Paarvergleich (v11) und Entscheidung Ansatz
- Vertex V = P_d − P̄_d: t′=0 s1/s2 bleibt bis r=8 bei ~0,007–0,009 (flach), Hg s1 kleiner/verrauscht ((0,4),(0,6) ±0,005), (2,2): t′=0 0,014 vs Hg 0,0066. s1 ≈ s2 → s1 reicht. Gegenläufig zu DMRG 32×4 (dort Hg K_SC≈1,8, t′=0 gefüllte Streifen).
- NQS-Ansatz translationsinvariant (f0, Attention nur von i−j) → Dichte flach (Reihendichten 0,869–0,882); Streifen nur in N(q) sichtbar (v12, runsbp26). Möglicher Bias zu gleichmäßigem gepaartem Zustand (Streifen = Katzenzustand) + dw-Start.
- Nutzer 1.12.: beim jetzigen Ansatz bleiben (gute Energie, vermutlich guter Weg Richtung SC). Bias-Tests (dw 0, symmetriebrechender Ansatz/Pinning) zurückgestellt; N(q) als Kontrolle mitlaufen lassen.
- Entschieden 1.12.: NACH 12×6 Energievergleich NQS vs DMRG bei gleicher Geometrie: NQS-Ansatz für offene Ränder in x erweitern (Zylinder, periodisch in y), Vergleich mit vorhandenen DMRG-Läufen (v164_t0 16×4, c324_* 32×4). DMRG-Torus 4×16 zu teuer (entspricht ~Breite 8).

### 1.12. Josephson-DMRG (code/dmrg_jos.jl, data/dmrg/jos)
- Randpaarfelder (d-Welle, h=0,3) links Phase 0, rechts θ; nur Sz + Parität erhalten, μ setzt Dichte; 8×4, APBC um den Umfang (wie NQS 4×16 phx π). Gleicher Zufallsstart (seed) für alle θ.
- μ-Scans (χ=400): t′=0 μ=1,6 → n=0,848; Hg μ=1,3 → n=0,846. Nahe halber Füllung (μ≥2) fällt |Δ| zur Mitte stark ab (Isolator), bei n≈0,82–0,85 kaum. Achtung: t′=0 μ=1,7/1,8 gleiche N, verschiedene |Δ| → Mehrdeutigkeit bei kleinem χ.
- Läufe θ=0, π/2, π bis χ=1200: jq_mu1.6_th* (t′=0), jh_mu1.3_th* (Hg). Ziel: ΔE(θ) ~ (1−cos θ)? später Lx=12/16 für 1/Lx; Vergleich mit NQS-Twist auf 4×16 (D vs ρ_s).

### Konvention Gittergrößen (ab 1.12.)
Im Text immer Länge × Breite (lang × kurz): 16×4, 12×6, 32×4, 8×4. Richtungen benennen („lange Richtung“, „um den Umfang“) statt x/y, da uneinheitlich: NQS 4×16-Läufe haben Lx=4 (Umfang, --phx π) und Ly=16 (lang); NQS 12×6 Lx=12, Ly=6; DMRG Lx = lang (offen), Ly = Umfang. Dateinamen (q416a, x126, c324 …) bleiben.
- Probeauswertung 1.12. (8×4, h=0.3, APBC, L=7 Bindungen zwischen den Randfeldern; Konvention ρ = ρ_s wie ed_flux/smoqy, da Paarphase = 2A):
  t′=0 μ=1.6 χ=800: ΔE(π/2)=0.0459, ΔE(π)=0.1811, Verhältnis 3.95 (θ²-artig, Volumen-Phasengradient statt Weak Link) → ρ ≈ 0.064–0.065 (untere Schranke, Kontaktterm vergrößert L_eff). χ=400→800: ΔE(π/2) stabil, ΔE(π) +22 %; ⟨N⟩(π) 27.63 vs 27.18 (θ=0) → nicht konvergiert.
  Hg μ=1.3 nur χ=400: ΔE(π/2)=0.0354, ΔE(π)=0.1146 → ρ ≈ 0.04–0.05, ⟨N⟩ stabil 27.12. Bei gleichem χ=400: Hg/t′=0 ≈ 0.77.
  Achtung: bei T=0 liefert auch ein Metall (lückenlose Ladung) ΔE ∝ 1/L; Josephson misst hier die Ladungssteifigkeit, Paarung braucht zusätzlich Spinlücke/K_SC. Unter der SC-Annahme (abgeschwächtes Ziel) unschädlich: sauber, T=0 → D ≈ ρ_s; Josephson-ρ ist damit der gesuchte Wert, nur Streifenisolator (D≈0) würde es verfälschen und wird erkannt.
- dmrg_jos.jl erweitert (alte Version dmrg_jos_v1.jl): Hellmann-Feynman dE/dθ, Elektronenstrom I_e je Schnitt, MPS-Speicherung (tag.jls). Test 5×4 Hg μ=1.3 h=0.3 θ/π=0.15/0.155/0.16, χ=400 (data/dmrg/jos/test):
  I_e/(dE/dθ)_HF = 1.997 (erwartet 2), Strom in den inneren Schnitten konstant (0.05601/0.05602), außen kleiner (Paarquellen in Spalte 1/3).
  Finite Differenz dE/dθ = 0.0296 vs HF 0.0281 (5 %; E nicht konvergiert, letzte Stufe änderte E um 3e-3) → HF/Strom verwenden.
  Phase: Kontaktabfall je Rand ≈0.014π von 0.155π; inneres q ≈ 0.0385π/Spalte → ρ_innen = (dE/dθ)/(Ly q) ≈ 0.058 (5×4, n≈0.855).

## Letzter Schritt: Anpassung der U<0-Kalibrierung an U>0 (beschlossen 1.12.)
- c = T_KT/ρ_s(0) hängt von der Kopplung ab (schwach: lückenbegrenzt, c klein; stark: phasenbegrenzt). U=−4: c≈0.90 bei n=1/2 und 7/8 (nur Füllungs-Robustheit gezeigt).
- U-Scan U=−2, −3, −4, (−6) bei n=7/8 (DQMC, U=−2 vermutlich 16×16, β≈20–30) → Kalibrierkurve c(Δ_pair/ρ_s); dazu BCS-Mittelfeld T=0 und U=0 exakt (D=0.201 bei n=7/8, 0.164 bei 1/2).
  Dient zugleich als Darstellung „D ≈ ρ_s": U=−4, n=7/8: ρ_s=0.157(4), ⟨−k_x⟩/4=0.169 (paramagn. Abzug ~7 %), U=0: D=0.201.
- U>0-Seite: Paarbindungsenergie 2E(N+1)−E(N)−E(N+2) (DMRG/NQS, N±1, N±2; überschneidet sich mit Ladungslücken-Test der Streifen).
- Steifigkeit: In U<0 gilt bei T=0 ρ_s(0) = D, die Kalibrierung lässt sich also direkt auf D (Twist/Josephson) bei U>0 anwenden (= abgeschwächtes Ziel). Am besten denselben Schätzer (NQS-Twist) auf beiden Seiten → Systematik kürzt sich.
- s- vs d-Welle: Knoten-Quasiteilchen senken ρ_s(T) linear (Lee–Wen, aus dem Gedächtnis) → c(d) < c(s) erwartet. Vorerst analytische Korrektur oder Band c(s)…π/2 bzw. als systematischer Fehler nach unten; d-Wellen-Modell ohne Vorzeichenproblem nur falls dominant.
- Josephson 8×4 fertig (χ=1200, 1.12. 15:40), alte Version ohne Strom:
  t′=0 μ=1.6 (n≈0.848): ΔE(π/2)=0.0456 (χ 400/800/1200: 0.0460/0.0459/0.0456 stabil), ΔE(π)=0.1584, Verhältnis 3.47.
  Hg μ=1.3 (n≈0.83, Drift von 0.846 bei χ=400!): ΔE(π/2)=0.0589 (0.0354/0.0618/0.0589: χ=400 war gefangen), ΔE(π)=0.2025, Verhältnis 3.44.
  θ=π unbrauchbar: |Δ| bricht in der Mitte ein (Phasenschlupf), Hg asymmetrisch.
  Phase θ=π/2: Kontaktabfall ≈0.025–0.035π je Rand; Gradient alterniert von Spalte zu Spalte (Hg stark: 0.10/0.02π) → nur gerade Fenster (Spalten 1→5, 2→6).
  ρ_innen = (2ΔE/θ)/(Ly q): t′=0 ≈ 0.073 (beide Fenster gleich), Hg ≈ 0.093–0.103; naiv mit L=7: 0.065 / 0.084. θ⁴-Korrektur aus π-Punkt ~4 % (unsicher wegen Phasenschlupf).
  Größenordnungs-Check: c·ρ·t mit ρ≈0.095 → ~450 K, Faktor ~4–5 zu hoch → Verdacht Proximity durch starke Randfelder auf kurzem System. Nächster Test: h-Abhängigkeit (0.15) und Lx=12/16, θ=π/4, Hg-μ auf n≈0.85 nachstellen.
- Serie 2 gestartet 1.12. ~15:55 (data/dmrg/jos/queue2.sh, j2_*): θ=π/4, Strom+HF, Δ_y jetzt über alle y-Bindungen der Spalte gemittelt; 16×4 und 12×4 h=0.3, 8×4 h=0.3/0.15; t′=0 μ=1.6, Hg μ=1.4 (Ziel n≈0.85); 4 parallel à 3 Threads.
- 12×6 Xu-Punkt (t′=−0.2, 31+31, x126_s1, 500 it, 9.0 h) fertig 1.12.: E = −54.4374(111), E/Platz −0.75608, varE 6.22. N(q) glatt ansteigend in beiden Richtungen (x: 0.065…0.205, y: 0.114…0.208), kein Streifenpeak.
  Paarvertex (pdx126_s1, 16:40 min, paircheck 1.5e-7; pd_wick.py zeigt jetzt V für alle gemessenen r):
  V(2,0)=0.0147(9) V(4,0)=0.0038(6) V(6,0)=0.0026(23) V(0,2)=0.0146(21) V(0,3)=0.0050(12) V(2,2)=0.0074(16) V(3,3)=0.0050(8) V(6,3)=0.0052(8)
  → Plateau ~0.005 bis zur größten Distanz (6,3) bei 6σ; Pairing-Bias-Vorbehalt (dw 0.8) gilt weiter.
- Entscheidung 1.12. (Nutzer): 16×4-Ergebnis (NQS −48.519 < HFDS mit Streifenvorgabe −48.192) als Beleg für den Ansatz; 12×6 bis auf Weiteres vertrauen. DMRG Breite 6 außer Reichweite (χ≳15k ohne SU(2), mehrere 100 GB); Validierung weiter über NQS-Zylinder vs. DMRG Breite 4.
- Plan 2.12. nachmittags (falls nichts Interessanteres, Box frei nach h126 ~15:00): NQS-Zylinder (offen in Längsrichtung) vs. DMRG 16×4 (v164_t0) / 32×4 (c324_*). Ansatz braucht dafür absolute Position in Längsrichtung (f0/Attention nicht mehr nur von i−j). → ZURÜCKGESTELLT (Nutzer 1.12.): Zylinder-Ansatz wäre ein anderer Ansatz, Validierung nicht direkt übertragbar.
- Serie 2, t′=0 fertig (1.12. abends), θ=π/4, h=0.3, χ=1200:
  12×4: dE/dθ(HF)=0.01434, I_e innen 0.0283–0.0296 (I_e/2 ≈ 0.0146, 2 % über HF), Kontakte zusammen 0.013π, q(Spalten 2→9)=0.0239π → ρ_innen ≈ 0.048 (naiv L=11: 0.050). |Δ| Mitte 0.039.
  16×4: dE/dθ=0.00756, Strom NICHT konstant (0.0113→0.0146 entlang x) → nicht konvergiert; q(2→13)=0.0182π → ρ ≈ 0.033 (HF) bzw. 0.027 (Strom). Dichte zeigt gefüllte Streifen (Minima Spalten 4–5, 10–11). |Δ| Mitte 0.025.
  Trend t′=0: ρ 0.073 (8, π/2 alt) → 0.048 (12) → ~0.03 (16): fällt ~∝1/L bzw. exp(−L/10); |Δ|Mitte ∝ x^−1.3 bzw. exp(−x/4.6). Kein L-unabhängiges ρ → bei t′=0 keine Phasensteifigkeit auf diesen Längen sichtbar (passt zu gefüllten Streifen/keine SC laut Literatur). Vorbehalt: 16 unkonvergiert, 8×4 noch mit π/2.
- Isolator-Test t′=0 (Erinnerung 2): code/dmrg_G.jl (G(r), SzSz, nn entlang Bein y=0 aus .jls; Test ok) wartet auf runchung.done, dann c324_t0_G.txt (x0=4..28). Vorab P_yy(r) χ=6000: r=4 1.5e-3, r=8 1.5e-4, r=16 1.5e-5 → je Verdopplung Faktor 10 ≈ r^−3.3 (Potenz, nicht exp; Plateaus mit Streifenperiode). Hinweis: G exp allein unterscheidet Isolator nicht von Luther-Emery (Spinlücke) → G und P zusammen bewerten.

## 2.12. morgens: Ergebnisse
- Josephson Serie 2 komplett (θ=π/4, χ=1200). ρ_innen = (dE/dθ)/(Ly q), q aus geraden Fenstern:
  8×4 t′=0: h0.3 0.074, h0.15 0.065 (schwach h-abhängig). 8×4 Hg: h0.3 0.075, h0.15 0.028 (stark h-abhängig!). Phase Hg alterniert von Spalte zu Spalte auch nach y-Mittelung.
  12×4 Hg: dE/dθ=0.00427, Strom konstant (I/2 4 % unter HF), |Δ| Mitte 0.007–0.01, Phase springt an zwei Stellen (Spalte 4→5: 0.11π, 8→9: 0.06π) → Weak Links, kein gleichmäßiger Gradient; naiv ρ≈0.015.
  16×4 Hg: dE/dθ=0.00047, Strom 40 % neben HF (unkonvergiert), |Δ| Mitte 0.002–0.004; naiv ρ≈0.002.
  → ρ_eff Hg 0.075/0.015/0.002 (L=8/12/16) ~exp(−L/2.5); t′=0 0.074/0.048/0.03. Beides kein L-unabhängiges ρ; h-Abhängigkeit (Hg) zeigt: kein „perfekter Kontakt", Messung von Randphysik dominiert. Vermutlich auch χ=1200 zu klein (siehe Chung).
- Chung-Benchmark c324_chung χ=6000 (E=−97.2309): λ=4.72 (Chung: 4, aus dem Gedächtnis), P_yy r=3..14: Potenz K=3.9 / exp ξ=1.9 vs. Chung K_SC=1.62(5). P_yy(r≥8) wächst noch stark mit χ (r=12: 5e-8→2.3e-6 von χ 2000→6000) → unsere Breite-4-DMRG bei χ≤6000 reproduziert Chung NICHT; K_SC-Werte (Hg 1.8, t′=0 2.9) und Josephson bei χ=1200 entsprechend unzuverlässig (Paarkorrelation auf großen Abständen unterschätzt).
- Isolator-Test t′=0 32×4 (c324_t0_G.txt, 59 min, 14 GB): SzSz bleibt ~2e-3 bis r=22 (keine Spinlücke, AF quasi-langreichweitig); G(r) Hüllkurve 0.024 (r=6) → 0.001 (r=20) (exp ξ≈4.7 oder r^−2.3); nn_conn schnell. Bild: Spin lückenlos, Ladung/Einteilchen schnell abfallend → passt zu ladungs-gapptem Streifen mit AF-Spins; unkonvergiert (χ=6000), daher nur Hinweis.
- NQS 12×6 t′=0 (q126_s1): E=−55.9665(88), E/Platz −0.77731, varE 4.46, 6.5 h. N(q) glatt, kein Peak. V: (2,0) 0.0136(7) (4,0) 0.0049(5) (6,0) 0.0053(7) (0,2) 0.0130(10) (0,3) 0.0041(6) (2,2) 0.0039(9) (3,3) 0.0049(9) (6,3) 0.0051(8) → gleich wie Xu-Punkt (6,3: 0.0052) → NQS-Vertex unterscheidet t′=0 und t′=−0.2 nicht (Literatur: t′=0 keine SC) → Paarungs-Bias-Verdacht verstärkt.
- Chung et al. PRB 102, 041106(R) (2020), arXiv:2004.03001 (ar5iv gelesen): 48×4 (nicht 32×4), PBC um den Umfang, SU(2)+N-DMRG (m nicht im Text), 1/8; t′=−0.25: K_SC=1.62(5) aus Peak-Werten P_yy für d=10–30, λ=4 (halbgefüllt), PLAQUETTE-d-Welle: P_yy und P′_yy (Bindung um 1 in y versetzt) gleich groß, entgegengesetztes Vorzeichen; P_xx, P_yx oszillieren um 0, exp. Zerfall. Halbgefüllte Streifen ↔ Plaquette, gefüllte (λ=8) ↔ gewöhnliche d-Welle. t″_y=−0.25 (gleiche Vorzeichenkonvention wie wir) stellt gewöhnliche d-Welle her (K_SC=2.13). Plaquette nur auf Breite 4 (16×6: gewöhnliche d-Welle dominiert) → Breite-4-Artefakt; t′<0 unterdrückt d-Welle auf Breite 4.
  → Unser „Benchmark-Fehlschlag" teils unfair (32 statt 48 lang, Fit r=3–14 statt Peaks 10–30, U(1) χ=6000 vs SU(2)); Nicht-Konvergenz (P_yy wächst mit χ) bleibt.
- code/jos_bonds.jl: Δ auf allen Bindungen eines gespeicherten Josephson-MPS. 12×4 h=0.3: t′=0 sauber gewöhnliche d-Welle (y- und x-Bindungen gleich groß, glatter Abfall). Hg: y-Bindungen einer Spalte gleiches Vorzeichen, aber x-Bindungs-Paarung entlang x stark moduliert (x=1→2: 0.008, 2→3: 0.04, 3→4: 0.02, 4→5: 0.000, …) → Weak Links genau dort, wo die Phase springt (Lochreiche Spalten 4–5). Hg auf Breite 4 = anomale (plaquette-artige) Paarstruktur, passt nicht zu gewöhnlichen d-Randfeldern → Breite 4 für Hg als Proxy fragwürdig.
- Serie 27 (Box, runsbp27.sh, wartet auf sbp26.done ~15:30): Twist-Steifigkeit 12×6 t′=0 als Methodentest, warm von q126_s1, je 200 It, neval 262144: tq126_A0c, tq126_x0.10, tq126_y0.10, tq126_x0.15. ρ = [E(A)−E(A0c)]/(2·72·A²). Erwartung ΔE≈0.1 bei ρ≈0.07. Danach gleich für Hg (h126_s1), falls Rauschen ok. Hg-Training 81 s/It.
- block2 (conda env dmrg2, pip block2): code/dmrg_b2.py, SU(2) (Default) oder --sz. Exakt-Test 3×3 N=6 U=8 t′=−0.19 t″=0.18: SU2 = SZ = ITensors = −10.24241800. 4×4 N=14: SU2 m=800 −12.16708, m=2000 −12.16744 vs ITensors χ=1500 −12.16575. Benchmark 16×4 t′=0 N=56 (Ref. ITensors χ=6000 −48.0327, varbench χ=1e4 −48.053, extrap −48.073) gestartet 2.12. (data/dmrg/b2/b164_t0, m bis 3000, 4 Threads).
- block2-Problem: zufälliger Start ohne Dichtevorgabe konvergiert extrem langsam (16×4 m=1000 nur −39.5). Fix: occs=N/L gleichmäßig + 12 Sweeps mit Rauschplan in der ersten Stufe. Test 8×4 N=28 t′=0: SU2 m=250 → −23.324 (konvergiert, DE 4e-3) vs ITensors χ=500 −23.288. 16×4-Benchmark neu gestartet (m 250…3000, 6 Sweeps/Stufe).
- 12×6 Hg (h126_s1, 500 It, 11.8 h): E=−58.2628(96), E/Platz −0.80921, varE 5.51. N(q) glatt, kein Peak. Paarvertex (pdh126_s1):
  V(2,0)=0.0108(7) V(4,0)=−0.0008(6) V(6,0)=0.0004(10) V(0,2)=0.0025(9) V(0,3)=−0.0003(8) V(2,2)=0.0004(7) V(3,3)=0.0002(5) V(6,3)=0.0005(4)
  → KEINE langreichweitige d-Paarung bei Hg, während Xu (t′=−0.2, t″=0) und t′=0 beide V(6,3)≈0.005 zeigen. Gleicher d-Wellen-Seed (dw 0.8) → Ansatz erzwingt Paarung nicht (Bias-Verdacht entkräftet). Unterschied Xu↔Hg ist im Wesentlichen t″=+0.18 → t″>0 unterdrückt d-Paarung im NQS? Nur ein Seed.
  Widerspricht 16×4-Hg (V(0,8)=0.0063(16)); 12×6 ist die bessere Geometrie (t″_x auf Lx=4 falsch).
- dmrg_b2.py adaptiv: je Stufe Rausch-Sweeps (erste 8, sonst 2), dann ohne Rauschen bis |ΔE|<tol (Default 1e-4) oder --maxsweeps 20; Ausgabe Sweeps + DW (max discarded weight letzter Sweep) für E(DW→0)-Extrapolation. Laufender b164-Test noch mit fester 6-Sweep-Version (m=250/500 nicht konvergiert: letzte ΔE −0.18/−0.04).
- Serie 28 (Box, runsbp28.sh, wartet auf sbp27.done): Hg-Twist 12×6 warm von h126_s1: th126_A0c, x0.10, y0.10, x0.15 (je ~4.5–5 h). Nutzer 2.12.: Hg-Twist sofort, Seed-Check/t″=0 zurückgestellt.
- block2-Neulauf (2.12. abends geplant): Davidson-Schwelle 1e-6 (erst am Ende 1e-8), alle freien Threads; Scratch bleibt auf der NVMe (kein /dev/shm, Nutzer: RAM-Engpass wegen Josephson chi=3000). Erst Test m=1000: Zeit/Sweep vs ITensors chi=2000 (~5 min/Sweep).
- block2-Benchmark 2.12. (16×4 t′=0, 4 Threads, i9 frei, Julia per SIGSTOP pausiert): Dav-Schwelle 1e-6 + dav_max_iter 4 (--davmax 4): m=1000 E=−47.9099 in 619 s gesamt, ~1 min/Sweep (alter Lauf 1e-10 parallel zu Julia: 22 min/Sweep; 1e-6 ohne Grenze: 3 min/Sweep, E=−47.9092). Besser als ITensors χ=2000 (−47.887, 1531 s). Engpass war Davidson (~20 Iterationen/Platz), nicht I/O. Danach runb2.sh: 16×4 bis m=3000, dann 12×6 t′=0 (N=62) bis m=4000, 12 Threads. Julia-Josephson (PIDs 1618199/1618200) danach mit kill -CONT fortsetzen.
- block2 16×4 t′=0 (12 Threads, davmax 4, 2.12. 21:50–22:58): m=1000 −47.9104, m=2000 −47.9734 (DW 7.2e-5, ≈ ITensors χ=3000), m=3000 −47.9936 (DW 4.1e-5, ~9 min/Sweep, 11.5 GB RSS; ITensors χ=4000 −48.004 noch tiefer). Äquivalenz m→χ schrumpft (≈2.1 → 1.5 → 1.25); evtl. Stufe zu früh beendet (tol 1e-4) oder davmax bremst bei großem m. Lineare DW-Extrapolation der letzten zwei Punkte −48.02 (varbench −48.073) — nicht belastbar. 12×6 gestartet 22:58.
- Serie 27 fertig (3.12. ~05:30), t′=0 12×6, ρ = ΔE/(2·72·A²): A0c −55.9958(43); x0.10 −55.8184(45) → ρ_x 0.123(4); x0.15 −55.6581(47) → ρ_x 0.104(2); y0.10 −55.8991(46) → ρ_y 0.067(4). Nicht quadratisch (4σ): Gesamtfluss L·A = 1.2 bzw. 1.8 rad in Längsrichtung ist groß (Paar-Periode π → bei 1.8 rad jenseits π/2!), plus Trainingsfehler der separat trainierten Zustände. Anisotropie kin_x 0.596 vs kin_y 0.522 schon bei A=0 (Schalenstruktur 12×6). Für lineare Antwort kleineres Gesamt-Φ nötig (z.B. A_x 0.05 → Φ 0.6, A_y 0.10), ΔE dann ~0.04–0.05, Fehler ~15 %.
- Geplant (Nutzer 3.12., bei nächster Gelegenheit): Twist-Validierung repulsiv: ED 4×4 U=8 (code/ed_flux.py) E(A) bei A=0, 0.05, 0.10, 0.15 vs NQS gleiches Gitter. Dazu prüfen, ob die komplexe Freiheit genutzt wird: Asymmetrie g_k ≠ g_{−k} von f0 bzw. Im(W) nach dem Twist-Training (tq126_*.mpack), und v.a. (Nutzer meint Punkt 3) Vergleich mit --cy (komplexes Backflow y) bei gleichem Twist. Korrektur: Abflachung bei A=0.15 NICHT Paar-Periodizität (Ansatz fest auf Q=0), sondern Trainingsqualität oder nichtlineare d-Wellen-Antwort (Yip–Sauls, aus dem Gedächtnis) → zusätzlich A=0.05.
- 3.12. ~09:15: runsbp28.sh durch runsbp28b.sh ersetzt (Nutzer: Validierung sofort nach th126_A0c). Reihenfolge: p44n7_A0.2, A0.3, A0c_cy, A0.2_cy (4×4 U=8 7/7, je ~50 min) → tq126_A0c_cy, tq126_x0.10_cy (wie Serie 27 + --cy, je ~3.7 h) → th126_x0.10/y0.10/x0.15. Vorhanden: p44n7_A0 −11.5276(41), A0c −11.5239(41), A0.1 −11.5170(40) (ΔE 0.007±0.006, auf 4×4 bei A=0.1 kein Signal → größere A). ED 4×4 U=8 7/7 A=0,0.1,0.2,0.3 auf dem i9 (ED_NCV=12, data/ed/ed44n7_U8.out).
- block2 12×6 t′=0 fertig (3.12. 08:10, 5.2 h, 12 Threads, 19 GB RSS): m=3000 −54.1350 (DW 2.45e-4), m=4000 −54.2333 (DW 2.04e-4, ~21 min/Sweep, 7 Sweeps). DW ∝ m^−0.64 → noch nicht linear; lineare DW-Extrapolation der letzten zwei −54.72 (−0.760/Platz), Abstand 0.5 → unbrauchbar. DW 1e-4 bräuchte m≈12000 (~8 h/Sweep, ~170 GB) → konvergierte Energie auf Breite 6 außer Reichweite; m=4000 höchstens für qualitative Korrelationen. Julia-Josephson 3.12. ~08:25 mit kill -CONT fortgesetzt.
- block2 12×6 t′=0 m=4000 Paarkorrelation (code/b2_pair.py, Vorzeichen SU2 gegen SZ auf 4×3 geprüft; data/dmrg/b2/b2_126_pair.txt): Referenz y-Bindung Spalte 2; Summe über 6 y-Bindungen der Zielspalte Y_u: r=1 7.4e-3, r=2 1.4e-3, r=3 −6e-5, r=4 −6e-6, r≥6 ~1e-7 → exponentiell, ξ < 1, Vorzeichen bei r=1 d-artig (Y_u +, X_u −), danach regellos. G(r) ebenfalls schnell klein (|G| ≲ 0.01 ab r=2). Dichte: Streifen, lochreiche Spalten x=1, 5–6, 10 (λ ≈ 4.5), dazu Periode-2-Modulation um den Umfang (bis 0.055), an den beiden Enden mit entgegengesetzter Parität. Vorbehalt: DW 2e-4, stark abgeschnitten; kleines m begünstigt Symmetriebrechung und unterdrückt langreichweitige Korrelationen (32×4: P_yy wuchs stark mit χ). Widerspruch zum NQS 12×6 (Torus): dort keine Streifen in N(q), V(6,3)=0.005. Nicht entscheidbar mit diesen Daten.
- 3.12.: j3_h12_h0.6 um 10:57 per SIGTERM beendet (Ursache unklar, nicht watch3, kein OOM im Journal), nach chi=2000 (E −96.0160); j3_h12_h0.3 chi=2000 −94.5249, rechnet chi=3000 allein weiter. th126_A0c (Hg 12×6 ohne Twist) E −58.2983(47), kin_x 0.603, kin_y 0.462.
- 3.12. ~13:45: ED-Doppelung bemerkt (4×4 7/7 U=8 Twist schon 25.11. in data/ed/ed_lanczos.jsonl: E(A) FÄLLT mit A, Grundzustand entartet → ungeeignet). Neuer Test 4×4 5/5 U=8 (geschlossene Schale): ED E_low −17.51037, −16.41073 (2×), Lücke 1.10, kin_x = kin_y 0.6360 (diamagn. Schranke 0.159). ed_flux.py segfaultet bei komplexem A (ARPACK) → Twist mit ed_lanczos.py (data/ed/lz5_U8_A*.log). Box: runsbp28c.sh (p44n5_A0 1000 it, dann A0c, A0.1, A0.2, A0c_cy, A0.2_cy je 500 it; danach tq126 *_cy und Hg-Twists).

### 2026-12-03 17:30: 4×4 5/5 U=8 twist validation (runsbp28c), NQS vs ED
| run | E NQS | ED | Fehler |
|---|---|---|---|
| A0 (1000 it) | −17.4972(12) | −17.510367 | 0.013 |
| A0c (500 it, warm) | −17.5002(18) | −17.510367 | 0.010 |
| A0.1 | −17.4545(13) | −17.467221 | 0.013 |
| A0.2 | −17.3189(15) | −17.340297 | 0.021 |
| A0c_cy | −17.4981(11) | — | (A=0: cy irrelevant, ok) |
ρ (relativ zu A0c): A=0.1 0.143(7), A=0.2 0.142(2); ED 0.1348 / 0.1329 → NQS ~5–7 % zu hoch, weil Twist-Zustände etwas schlechter trainieren (Fehler wächst 0.010→0.021). Keine künstliche Nichtlinearität im ΔE(A). Ansatz kann Twist (ohne --cy). A0.2_cy läuft.
A0.2_cy: E = −17.3206(18) (ohne cy −17.3189(15), ED −17.3403) → Gewinn 0.002(2), nicht signifikant; ρ(0.2, cy, rel. A0c_cy) = 0.139(2) vs 0.142(2) ohne, ED 0.133. Fazit: --cy bringt auf 4×4 kaum etwas. tq126_A0c_cy läuft seit ~18:10.

## Nebenplan Supraleitungsnachweis (beschlossen 2026-12-03)
Hauptplan bleibt: 12×6 NQS-Twist → D, berichtet als „D unter Annahme SC“. Unabhängig davon SC-Tests:
1. Halbe Flussperiode (Byers–Yang): E(θ), θ = Gesamt-Twist = A·Lx, gepaarter Zustand hat 2. Mulde bei θ=π, Metall nicht.
   NQS braucht dafür Paarimpuls Q=2π/Lx in f0 (Codeumbau). Zuerst ED 4×4 5/5: U=8, U=−4 (Positivkontrolle), U=0 (analytisch). ← BEGONNEN
2. Paar-Dichtematrix / ODLRO (größter Eigenwert von <Δ+_b Δ_b'> vs freie Fermionen) auf vorhandenen 12×6-Zuständen — nach den 12×6-Twists.
3. Transversale Antwort --mod T (q groß auf 12×6, freie Referenz nötig).
4. Paarbindungsenergie (nur ergänzend, Schaleneffekte).
5. Josephson-DMRG Hg vs t'=0 auf 12×4 (Hg läuft).
Literatur: Qin et al. PRX 10, 031016 (2020): DMRG Zylinder + AFQMC auch mit PBC >250 Plätze (Abstract geprüft); Streifen auch periodisch (Zheng 2017, aus dem Gedächtnis).
### 2026-12-03 19:45: Nebenplan 1, ED 4×4 5/5 E(θ) (data/ed/ed_lanczos.jsonl, plots/flux_44n5.png)
E(θ)−E(0) bei θ/π = 0.51 / 0.64 / 0.76 / 0.89 / 1.0:
U=−4: 0.723 / 0.960 / 0.771 / 0.631 / 0.592 → Maximum bei θ≈0.64π, zweite Mulde bei π (gepaart, Positivkontrolle ok).
U=8:  0.631 / 0.907 / 1.011 / 1.062 / 1.183 → monoton bis π, keine Mulde (wie U=0: 0.947/1.469/1.579/1.668/1.858).
Test trennt auf 4×4. U=8 bei n=0.625 ungepaart (keine Überraschung). Nächster Schritt: Paarimpuls Q in nqs_sbp.py (f0), NQS-Test gegen U=−4-ED.
### 2026-12-03 abends: Nebenplan, Korrekturen
- Byers–Yang im NQS braucht KEINEN Umbau: nqs_sbp.py hat schon --phx/--phy (Offset, Vielfache von π) mit Paarimpuls Q = 2·phx/Lx (--noQ schaltet ab). θ=π mit Q: --phx 3.141592653589793.
- --mod T mit dem jetzigen Ansatz unbrauchbar: Amplituden exakt translationsinvariant (f0(i−j), W(i−j), Attention ohne absolute Positionen) → keine Beimischung von Impuls-q-Zuständen → paramagnetischer Term Λ_T(q)=0 → gemessen würde nur die diamagnetische Schranke ⟨−K⟩/4, auch für ein Metall (falscher Meißner). Abhilfe wäre f_ij = f0(i−j) + e^{iq·r_j} f+(i−j) + e^{−iq·r_j} f−(i−j) (Paarimpulse 0, ±q; deckt bei U=0 alle Teilchen-Loch-Anregungen mit q ab) + ED mit moduliertem A zur Validierung. Plus Grundproblem großes q (4×8 frei: transversal 0,25 vs uniform 0,34). → Priorität niedrig.
- Byers–Yang bei d-Welle: Doppler-Energie bei θ=π ~ ħv_F·π/L (12×6: ~0.3–0.5 t) > Δ_d (~0.1–0.2 t, aus dem Gedächtnis) → L ≲ ξ, Knotenbereich besetzt um wie Metall (2π-Anteil ∝ 1/L, Loder 2008/Vakaryuk 2008 aus dem Gedächtnis). Mulde bei π kann trotz SC fehlen → nur relativ auswerten (Hg vs t'=0 vs U=0), kein Ausschlusskriterium.
- 3.12. 22:42: j3_h12_h0.3 (Hg 12×4, θ=π/4, h=0.3) χ=3000 fertig (früher als erwartet): E −94.5722 (χ 1200/2000: −94.4411/−94.5249), N=41.42. dE/dθ 0.00412 (χ=1200: 0.00427, −4 %), I_e innen 0.0083 = 2·dE/dθ ✓. |Δ_y| Rand 0.096 → Mitte 0.004–0.009, Phasensprünge an x=4|5 und 8|9 (Weak Links wie bei χ=1200). → χ-konvergiert auf ~5 %; Bild unverändert: Hg auf Breite 4 Josephson-Strom 3.5× kleiner als t′=0 (0.029, χ=1200, aber N=40.79 vs 41.42). watch3 beendet sich selbst. i9 frei bis auf Sektor-ED.
### 2026-12-03 spät: zweite Größe für Skalierung
Schalenschluss beide Modelle (t'=0 und Hg), p 0.08–0.22: 18×6 nur 45/45 (Lücke 0.06) oder p=0.093; 24×6 nur 65/65 p=0.097 (Hg-Lücke 0.04) → beide ungeeignet.
Gewählt: 16×8 APBC um den Umfang (y), 54/54, p=0.156, Lücken 0.28/0.25, Seitenverhältnis 2:1 wie 12×6. (Alternative 24×8 APBC-xy 80/80 p=0.167.)
Box: runsbp29.sh wartet auf sbp28.done, dann h168_test (Hg, A=0, 20 it, --phy π, ns 4096), chunk 32 → 16 → 8 bei OOM. Zweck: Speicher/Zeit pro Iteration.
Queue 28c: 12×6-Läufe ~2.9 h (200 it) → Hg-Twists fertig ~Fr. Mittag (nicht Sa.).
### 2026-12-03 Nacht: Byers–Yang sektoraufgelöst (code/ed_lanczos_k.py, data/ed/ed_flux_k.jsonl, plots/flux_k_44n5.png)
4×4 5/5, alle T_x-Sektoren m=0..3, θ/π = 0..1.75 (Symmetrie E_m(2π−θ)=E_{2−m}(θ) erfüllt, |[T,H]v| ~1e-15).
Paar-Zweig (Sektor m=3) bei θ=π, relativ zu E_0(0): U=−4 0.592 (m=0-Zweig dort 1.206 → eigener tiefer Zweig, 0.61 darunter; Krümmung 0.200 vs 0.186 = Kopie des θ=0-Zweigs ✓).
U=8: 1.183 ≈ m=0 bei π (1.186) → kein eigener Zweig, nur Kreuzung; Krümmung 0.116 vs 0.164. U=0: 1.858 = m=0 bei π (Spitze).
Kriterium: δ = E_m0(π) − E_m3(π): U=0 0, U=8 0.003, U=−4 0.61. Für NQS: δ = E(θ=π, --noQ) − E(θ=π, mit Q).
- 3.12. Nacht: Josephson beendet (Breite 4 = abgeschlossene Validierung, j3_h12_h0.3.jls 3 GB behalten). G(r)-Isolatortest 32×4 t′=0 war schon am 1.12. erledigt (s.o.), nicht erneut gerechnet. i9 frei.
- Box runsbp30.sh (wartet auf sbp29.done): Byers–Yang 4×4 5/5 NQS, θ=π mit Q (±π) und --noQ, U=−4 (1000 it, kalt) und U=8 (500 it, init p44n5_A0); Referenzen ED im Skriptkopf. ~5.5 h → fertig ~Fr. Abend.
### 2026-12-04 13:00: 12×6 Twist mit komplexem y
t′=0: A0c_cy −55.9703(44) (0.026 über A0c ohne cy = Trainingsstreuung), x0.10_cy −55.8625(44) (0.044 unter ohne cy, ~10σ).
ρ_x(t′=0) aus tiefsten Energien: (−55.8625+55.9958)/1.44 = 0.093(4) (ohne cy 0.123; cy-intern 0.075). Hg ohne cy: x0.10 −58.0831(46) → ρ_x 0.149(5) = diamagnetische Schranke kin_x/4 = 0.151 → Twist-Zustand eingefroren, nicht vertrauenswürdig.
Umgestellt: runsbp28c gestoppt (th126_x0.15 gestrichen), runsbp28d.sh: th126_A0c_cy, th126_x0.10_cy (je ~4.5 h), dann sbp28.done → 29 → 30.
Ansatz mit --cy: f0, W, y komplex (y_im = Dense(LayerNorm-Ausgabe), Rumpf reell, reicht); λ reell (Dämpfung). Verbleibende Einschränkung: Translationsinvarianz/fester Paarimpuls Q.
Hauptunsicherheit: Trainingsstreuung ~0.03 bei A=0 (≈20 % von ΔE(0.1)) → später zwei Seeds pro Punkt.
- 4.12. Entscheidung (Nutzer): erst Hg (12×6 cy), dann 16×8 probieren; zweiter t′=0-Seed 12×6 vorerst nicht.
- 4.12.: Endauswertung kin_x/kin_y jetzt mit ParticleNumberAndSpinConserving-Operator (vorher generischer FermionOperator2nd, 16× pro Lauf, NetKet-Warnung). 4×4-CPU-Test: identische Werte (1e-9). Auf Box ab th126_A0c_cy (Backup nqs_sbp.py.bak_1204).
- 4.12.: Operator-Produkte * → @ (Deprecation), VMC_SR mode="complex" explizit. 4×4-CPU-Test inkl. --pair: E/kin/Paar gleich bis ~1e-7 (float32-Summationsreihenfolge). Verbleibend nur JAX ComplexWarning im Gradienten (Realteil für reelle Parameter = gewollt).
- th126_y0.10 (ohne cy): E −58.1182(47) → ρ_y = 0.1801/1.44 = 0.125(5) > diamagnetische Schranke kin_y/4 = 0.115 → getwisteter Zustand schlechter als eingefrorener A0c-Zustand (frozen E ≈ −58.132) → reiner Trainingsfehler; bestätigt: ohne cy für Hg unbrauchbar. th126_A0c_cy läuft seit 14:32 (mit kin-Fix, noch ohne @/mode-Cleanup).

### 4.12. 20:40 th126_A0c_cy fertig
E = −58.3023(45) (ohne cy: −58.2983(47), konsistent), kin_x 0.5999, kin_y 0.4614, R̂ 1.04. Eval 1.4 h (Operator-Fix spart wenig, H mit t″ dominiert). Referenz für ρ_x(cy): min(E A=0) = −58.3023. th126_x0.10_cy läuft seit 20:40, json ~Sa 02:45.

### 5.12. 02:50 th126_x0.10_cy fertig
E = −58.0930(47), kin_x 0.5956, kin_y 0.4621, R̂ 1.04. ρ_x(cy) = (−58.0930 + 58.3023)/1.44 = **0.145(5)**; Schranke kin_x/4 = 0.150 (A0c_cy). Ohne cy 0.152 → cy bringt nur 0.010 in E (t′=0: 0.044). Paramagnetischer Anteil ~0.005 (t′=0 ~0.05) – verdächtig.
Training nicht konvergiert: Mittel über 50 it −58.008/−58.026/−58.044/−58.067 (fällt weiter ~0.02/50 it) → ρ_x zu hoch. Fortsetzung eingereiht: runsbp31.sh (wartet auf sbp30.done): th126_x0.10_cy2 (+200 it), dann th126_A0c_cy2 (+200 it). ETA ~Sa 17:30 / Sa 23:30.

### 5.12. 16×8-Test (h168_test_c32, APBC-y, 54+54, Hg)
Passt mit chunk 32/128 (GPU ~7.95/8 GB, Host-RSS 2.4 GB). ~270 s/it (12×6: 87 s, ×3.1); Eval 262144 Samples ~5.5 h; P = 42433.
Hochrechnung Hg 16×8: A=0 kalt ~1000 it ≈ 3 Tage, Twist + A=0-Fortsetzung je ~1.5 Tage → ~1 Woche Box. Option: Transfer der Trunk-Gewichte von 12×6 (f0/W neu).
Entscheidung (User): erst 12×6-Hg (ρ_x an der Schranke?) klären, dann 16×8.

### 5.12. Byers–Yang 4×4 NQS (Zwischenstand) + Entartungsbefund
U=−4, θ=π: +π_Q −32.1393(9), −π_Q −32.1387(5) (ED m=3 −32.1413), noQ −31.4505(31) (ED m=0 −31.5277) → δ_NQS 0.689 vs ED 0.614. Beide Vorzeichen landen in m=3.
ED-Lücken im Sektor bei θ=π: U=−4 m3 0.42 (NQS-Fehler 0.002), m0 0.05 (0.077); U=8 m3 0.017 (Fehler ~0.16 bei it 400), dazu m0=m2 nur 0.003 über m3. Fehler korreliert mit Lücke im Sektor → wie 7/7-Entartung. U=8-Test auf 4×4 damit nicht trennscharf; U=−4 bestanden.
Freie Schale 12×6 31/31: Lücke θ=0 Hg 0.47 / t′=0 0.27, bei θ=π/2 und θ=π beide 0 (offen). Byers–Yang auf 12×6 hat dasselbe Problem; der Q-Zweig ist nur durch eine Paarlücke geschützt (bei U=−4 4×4 gesehen).

### 5.12. Einordnung: Rückrechnung von T_c = 100 K
- Kette: k_B·100 K = 8.6 meV → ρ = 8.6/(0.90·461) ≈ **0.021**.
- Experiment (λ_ab ≈ 150–200 nm, d ≈ 0.95 nm, aus dem Gedächtnis): J = ħ²d/(4μ₀e²λ²) ≈ 230 K ≈ 20 meV ≈ **0.043 t** (0.03–0.05 t). Unser ρ (ΔE = 2NρA², Elektronenphase A, Paarphase 2A) ist genau diese Phasensteifigkeit. Experimentell T_c/J ≈ 0.4 < c = 0.9 (d-Welle: Knotenquasiteilchen bauen ρ_s(T) stärker ab).
- Gutzwiller grob (aus dem Gedächtnis): g_t = 2p/(1+p) ≈ 0.25 × D_frei ~0.18 → ~0.045, passt zum Experiment.
- Unsere 12×6-Werte: t′=0 0.093 (Faktor 2 über J_exp, 4.5 über 0.021), Hg 0.145 (Schranke 0.150). Hg bräuchte ~70–85 % paramagnetische Kompensation statt 3 % → Hg-Twist ist Ansatzproblem.
- Mögliche Ursachen für zu hohes ρ: (1) Twistlauf schlechter konvergiert als A=0 → ΔE zu groß (cy senkte t′=0 von 0.123 auf 0.093); (2) Endliche Größe 12×6; (3) D ≠ ρ_s, wenn nicht gepaart (t′=0 laut Xu et al. keine SC → misst metallisches D); (4) Einbandmodell ohne Unordnung/Zwischenlagen/Phononen, λ enthält Unordnung; (5) c = 0.9 aus s-Welle (für den Vergleich mit J_exp irrelevant).
- **Konsequenz:** Twist-ρ auf 12×6 ist realistisch eine obere Schranke für ρ_s, kein Schätzwert (t′=0: T_c = 0.9·0.093·0.461 eV ≈ 450 K). Für eine Zahl nötig: konvergierter Twist (runsbp31), Größenskalierung (16×8), Paarungsnachweis (D ≈ ρ_s nur bei SC; Nebenplan Paarvertex/ODLRO).

### 5.12. 10:20 Byers–Yang 4×4 5/5 NQS komplett (runsbp30)
| | NQS | ED (Sektor) | Fehler |
|---|---|---|---|
| U=−4 +π Q | −32.1393(9) | −32.1413 (m3) | 0.002 |
| U=−4 −π Q | −32.1387(5) | −32.1413 (m3) | 0.003 |
| U=−4 +π noQ | −31.4505(31) | −31.5277 (m0) | 0.077 |
| U=8 +π Q | −16.1712(26) | −16.3273 (m3) | 0.156 |
| U=8 −π Q | −16.1210(29) | −16.3273 (m3) | 0.206 |
| U=8 +π noQ | −15.8483(41) | −16.3243 (m0) | 0.476 |
δ_NQS: U=−4 0.689 (ED 0.614), **U=8 0.323 (ED 0.003) → falsch positiv.**
Ursache (strukturell): Paaransatz f(i−j) mit Paarimpuls Q stellt Slater-Determinanten nur dar, wenn die Besetzung S die Bedingung Q−S = S erfüllt. Bei θ=π (A=π/Lx, Gittermomente, Energien ε(k+A)) sind die entarteten Partner k ↔ −2A−k, d.h. nur Q = −2A passt zur verschobenen Fermi-See; Q=0 (noQ, Sektor m0) kann den m0-Grundzustand nicht einmal bei U=0 darstellen. δ_NQS > 0 also per Konstruktion, unabhängig von SC. Byers–Yang (Nebenplan 1) mit diesem Ansatz nicht trennscharf → für 12×6 ausgesetzt; bräuchte Ansatz für beliebige m0-Zustände (z.B. nicht translationsinvarianter f_ij + Impulsprojektion oder Slater-Backflow). Weiter mit Nebenplan 2 (Paarvertex/ODLRO).
runsbp31 (th126_x0.10_cy2) gestartet ~10:20.
- 5.12. ~11:00: runsbp31 abgebrochen (15 min verloren) und mit abklingender Lernrate neu gestartet. nqs_sbp.py neu: --decay N --decayfac f (konstante lr, dann letzte N it geometrisch lr→lr·f; optax.join_schedules); md5 b051f496…, Backup nqs_sbp.py.bak_1205 (lokal + Box). runsbp31: --iters 200 --decay 100 (100 it 0.02, 100 it 0.02→0.002). th126_x0.10_cy2 ~17:30, th126_A0c_cy2 ~23:30. Getestet 4×4 CPU.
- **Korrektur 5.12. (Byers–Yang-Ursache):** Das Argument "noQ kann m0 bei θ=π strukturell nicht darstellen" ist falsch. Im Hopping-Eich-Bild ist die fortgesetzte θ=0-Fermi-See S0 (symmetrisch, Q=0 passt) bei U=0 und θ=π genau entartet mit der umzentrierten See (Q=2a0) → beide darstellbar. Der falsch positive Wert δ_NQS = 0.32 bei U=8 bleibt empirisch; Ursache offen. Kandidat: Der noQ-Zweig ist der maximal stromtragende Zustand (unrelaxiert), der Q-Zweig eine Eichkopie des θ=0-Zustands (stromfrei) → gleiche Schwäche wie beim Hg-Twist an der Schranke? Test: 4×4 U=0, θ=π, noQ vs Q (exakt entartet) auf CPU.
- **Korrektur der Korrektur (5.12. nachgerechnet):** 4×4 5/5 U=0 θ=π (A=π/4): fortgesetzte See S0 gibt −20.485, die umzentrierte See −22.142 (= ED m0 = m3, +1.858 über −24). S0 ist also NICHT entartet mit dem Grundzustand. Die Schale der umzentrierten See ist offen (2 bei −3.414, dann 4 bei −1.414 für 3 Plätze); der m0-Grundzustand entsteht durch verschiedene ↑/↓-Auswahl aus dem Quartett, mit S↓ ≠ −S↑ → mit Q=0 (blanker Paarteil) nicht darstellbar. Das ursprüngliche Strukturargument stimmt (für den Paarteil; Backflow kann teilweise ausgleichen). Test läuft: 4×4 U=0 θ=π noQ vs Q auf CPU (Ziel −22.142 für beide).

### 5.12. 13:45 KORREKTUR diamagnetische Schranke (Hg)
`kin_x` in nqs_sbp.py = −⟨K_x⟩/N nur nn-Bindungen. Echte Schranke = −Σ_b D_b²⟨h_b⟩/(4N) mit t (D²=1), t′ (1), t″ (4). Neu berechnet (code/phase_resp.py, --phaseresp --prfeat 0, 2048 Samples th126_A0c_cy, i9): **ρ_frozen,x = 0.206(2)** (statt 0.150); E_hop −58.307 ✓.
Frei (12×6, 31/31): voll/nn = 0.307/0.218 = 1.41 (x), 0.232/0.153 = 1.52 (y); NQS-Verhältnis 1.37 passt. y-Schranke Hg ≈ 0.115·1.5 ≈ 0.17.
→ Hg ρ_x(cy) = 0.145 liegt 30 % unter der Schranke (t′=0: 36 %) – NICHT eingefroren. th126_y0.10 (0.125 < ~0.17) war KEIN Trainingsfehler. ρ_x ohne cy 0.152 ebenfalls unter der Schranke. Frühere Aussagen "Hg an der Schranke / Ansatzproblem" zurückgenommen. t′=0-Schranke (nur nn) bleibt korrekt.
Neue Werkzeuge: code/phase_resp.py (Phase-Linear-Response: 2-/3-Körper-Features 4×4: 20–25 % der ED-Relaxation; CNN code/phase_fit.py ~44 %), code/linresp.py (Tangentialraum/lineare Methode, --linresp; Prototyp n=2048: 10 %, zu wenig Samples; n=16384 läuft).

### 5.12. Lineare Methode (Tangentialraum) auf 4×4 5/5 U=8 (p44n5_A0c_cy, i9)
code/linresp.py (--linresp; --lrproj k = projizierte Version für die Box, validiert: identisch zur vollen bei gleichem k; --lrdir = E2 entlang fester Richtung; --lrfeat = zusätzlich reine Phasenrichtungen).
Bester ρ (Testsatz): n=2048 0.1559, 16384 0.1522, 49152 0.1510 (k≈700) – sättigt; frozen 0.158, ED 0.135, Twist-Training 0.139–0.143, CNN-Phase 0.149. Keine negativen Krümmungen im gut bestimmten Unterraum (μ_min ≈ 1.8, Lücke 1.1).
Parameterverschiebung der echten Twistläufe (A0.1, A0.2 ab A0) als Richtung: fast nur Drift, linear kaum Relaxation.
Deutung: Tangentialraum der Determinante (ohne Jastrow) stellt die additive Phase iΦ(x) schlecht dar; Kandidat: komplexer Jastrow-Faktor exp(J(x)). Gegenprobe (NQS + 86 Phasenfeatures, 16k) läuft.
Größenordnung: Relaxationsenergie bei A=0.1 (ED) nur 0.008 < Energiefehler ψ0 (0.013), ~ Trainingsdrift (0.003).

### 2026-12-05 16:48 — th126_x0.10_cy2 (Fortsetzung mit abklingender LR, 200 it, decay 100)
- Endauswertung E = −58.2062(41), kin_x 0.5938 (vorher x0.10_cy: −58.0930(47)) → 0.113 tiefer.
- Trainings-Minimum (−58.303) wird NICHT verwendet (rauschdominiert, nach unten verzerrt); nur Endauswertung zählt.
- ρ_x erst mit th126_A0c_cy2 (gleiche Behandlung) bestimmbar; mit altem A0c_cy (−58.3023) wäre ρ_x = 0.067 — nicht aussagekräftig, da A0 vermutlich ebenfalls tiefer wird.

### 5.12. ~20:30 Mott-Relaxationstest vorgezogen (Nutzer)
Begründung: Schranke zählt virtuelles Doublon-Holon-Hüpfen mit; bei Halbfüllung U=8 (Mott) ist D≈0 bei endlicher Schranke → 100 % Relaxation, trennscharf für die Physik, die bei Hg dominiert (4×4 5/5 n=0.625 hatte nur 16 % Relaxation, NQS davon ~65 %). Lineare Methode auf 4×4 = obere Schranke/Kontrolle, kein Ersatz (sättigt bei ~30 % der Relaxation).
- ED i9: 4×4 8/8 U=8 A=0, 0.1, 0.2 (ed_lanczos, dim 1.66e8, PIDs 311830-2) → data/ed/lz8_U8_A*.json/log.
- Box runsbp32.sh (PID 1354695, wartet auf sbp31.done): p44n8_A0 (1000 it, decay 300), A0c/A0.1/A0.2 (500 it, decay 200, init A0), alle --cy. ~3 h.
- A0c_cy2 Zwischenstand: it 100 −58.296 → it 150 −58.360 (Abfall 0.065, x-Lauf im gleichen Abschnitt 0.058).
- 21:00 ED 4×4 8/8 U=8 fertig: E0(A=0) −8.468875 (E1 −8.284915), A=0.1 −8.475149, A=0.2 −8.493258 → ρ_ED = −0.0196 / −0.0190 (E fällt mit A; endliches |D| mit gitter-/paritätsabhängigem Vorzeichen, Mott-Gap auf 4×4 nicht groß). NQS muss >100 % Relaxation schaffen (Schranke aus kin_x, erwartet ~0.1).
- 22:00 Pfadtest (Nutzeridee: Kaltstart im Twist, dann A=0): Box runsbp33.sh (PID 1364551, wartet auf sbp32.done), 4×4 5/5: p44n5r_A0.2 (kalt, 1000 it, decay 300) → p44n5r_A0c (500 it); Vorwärts fair mit decay: p44n5f_A0c, p44n5f_A0.2 (500 it von p44n5_A0); alle --cy. Übereinstimmung beider Richtungen = verlässlich; je A tiefste Energie verwendbar (Variationsprinzip). 12×6 t′=0 analog ~25 h, erst nach 4×4.
- Parameterabstände 4×4 5/5 (euklidisch): A0c−A0 1.14 (Drift), A0.1−A0 1.87, A0.2−A0 2.79 → Twist-Anteil 1.48/2.55 (≈ sublinear). evaldir-Läufe ld01/ld02/ld12/ldctl auf i9 (--lrbase neu in nqs_sbp.py, Backup .bak_1205b).
- 22:15 evaldir 4×4 5/5 (ψ0 = p44n5_A0c, 16k): E2 entlang (θ_A−θ0)/A mit optimaler Schrittweite: ρ* = 0.1592 (A0.1), 0.1593 (A0.2), 0.1594 (θ0.2−θ0.1); frozen 0.1594, Training 0.142, ED 0.135. Linearisiert |δψ|² 0.02–0.15 und Energiekosten bei A=0 0.2–1.3 (real sind die Zustände nur ~0.01–0.02 über ED) → gerade Linie im Parameterraum unbrauchbar, Netz erreicht den stromtragenden Zustand nichtlinear (Reorganisation). Drift-Kontrolle: b·c≈0, |δψ|² 0.001. Fazit: Tangentialmethode kann Trainingsergebnis prinzipiell nicht erreichen → als ρ-Werkzeug beiseitegelegt (bleibt obere Schranke); 12×6-linresp-Test gestrichen. Pfadtest (Kaltstart im Twist) dadurch wichtiger.
- 22:30 Nutzer: 4×4 5/5-Pfadtest gestrichen (A=0 evtl. stark entartet → Nichtlinearität ab A=0 sagt nichts über Linearität ab Twist-Zustand; 12×6 braucht man ohnehin). runsbp33 gekillt (wartete nur). Box runsbp34.sh (PID 1365461, wartet auf sbp32.done): rq126_x0.10 kalt im Twist (500 it, --cy) → rq126_A0c, rq126_x0.10c (200 it decay 100); fair vorwärts fq126_A0c, fq126_x0.10 (200 it decay von q126_s1). Danach evaldir/linresp am rq126_A0c in Richtung rq126_x0.10c. Zeitplan: sbp32 ~2:30, Kaltstart ~So 15:00, rückwärts-Paar ~Mo 02:00, vorwärts ~Mo 13:00.
- 22:49 th126_A0c_cy2: E = −58.4231(43), kin_x 0.5969 (vorher −58.3023). ρ_x(decay) = (−58.2062 + 58.4231)/1.44 = 0.151(4) (vorher 0.145(5)) → Abklingphase senkt beide Energien um ~0.12, ρ unverändert. Schranke 0.206 → 27 % Relaxation. Plot plots/train_hg_decay.png (code/plot_train_hg_decay.py).

### 6.12. 02:19 Mott-Test 4×4 8/8 U=8 (runsbp32) — BESTANDEN bei ΔE, schlecht bei E
| run | E NQS | ED | Fehler |
|---|---|---|---|
| A0 (1000 it) | −8.2062(31) | −8.468875 | 0.263 (3.1 %) |
| A0c | −8.2053(32) | −8.468875 | 0.264 |
| A0.1 | −8.2153(32) | −8.475149 | 0.260 |
| A0.2 | −8.2269(31) | −8.493258 | 0.266 |
ρ_NQS = −0.031(14) (A=0.1), −0.017(4) (A=0.2); ρ_ED = −0.0196 / −0.0190; Schranke kin_x/4 = 0.117. → NQS schafft >100 % Relaxation inkl. Vorzeichen, obwohl die absolute Energie 3 % daneben liegt (Fehler A-unabhängig). Die Mott-Relaxation ist also KEIN fehlender Mechanismus des Ansatzes. Hohes Hg-ρ damit eher nicht durch fehlende Doublon-Holon-Relaxation erklärt.

### 6.12. 09:27 Pfadtest 12×6 t′=0: Kaltstart im Twist rq126_x0.10 (500 it, cy, ohne decay)
E = −55.8984(41), kin_x 0.5659. Vorwärts tq126_x0.10_cy (q126_s1 + 200 it): −55.8625(44) → Kaltstart im Twist 0.036 TIEFER (~6σ), trotz kürzerem Pfad.
Vorläufig ρ_x gegen tq126_A0c_cy (−55.9703): 0.050(4); gegen q126_s1 (−55.9665): 0.047(7); bisher vorwärts cy 0.075(4), ohne cy 0.093. → Training in den Twist war unvollständig; ρ sinkt um ~1/3. Fair erst mit rq126_A0c/rq126_x0.10c vs fq126_* (decay).
- 6.12. nqs_sbp.py: Checkpoint/Resume. Nach jedem --every-Block wird tag.ckpt geschrieben (atomar über .tmp): variables, Optimizer-Zustand (inkl. Zähler der lr-Kurve), SPRING-Momentum, bisherige Historie. --resume setzt dort fort (Burn-in 64). Getestet i9 4×4 (Abbruch bei it 20, Resume → 30, 40; Zähler 40, hist vollständig). Noch NICHT auf der Box (NetKet 3.20.3) getestet/deployt. Für vast.ai/5090 vorgesehen.

### 6.12. 16:15 Pfadtest 12×6 t′=0, Rückwärts-Paar fertig (je 200 it decay 100 von rq126_x0.10)
| run | E | kin_x |
|---|---|---|
| rq126_A0c | −56.1528(38) | 0.5645 |
| rq126_x0.10c | −56.0420(37) | 0.5617 |
ρ_x(rückwärts) = 0.1108/1.44 = **0.077(4)**; vorwärts (tq126_*_cy, q126_s1-Linie, ohne decay) 0.075(4). → Richtungsunabhängig. Die vorläufige 0.050 von heute früh war ein Artefakt ungleicher Pfade (A=0-Referenz aus anderer Linie).
Auffällig: Die Rückwärts-Linie liegt bei BEIDEN A ~0.18 tiefer als die q126_s1-Linie (−56.153 vs −55.970). Linie/Tal wichtiger als Richtung; ρ trotzdem gleich → Fehler heben sich in ΔE weg. Schranke kin_x/4 = 0.141 → Relaxation ~45 %. fq126_* (q126_s1 + 200 it decay) laufen, ~22:00.
- Plan 16×8 Hg (5090, vast.ai): Rückwärtsschema (Kaltstart im Twist, dann decay-Fortsetzungen bei A=0 und A). Fairer Vergleich gleicher Pfad (500 kalt, ohne decay): q126_s1 −55.967 → erwartet E(0.1) ≈ −55.856, rq126_x0.10 −55.898 → Kaltstart im Twist ~0.04 besser (1 Seed). Der 0.18-Vorsprung der rq-Fortsetzungen ist größtenteils decay → fq126 klärt.
- 6.12. ~18:30 evaldir 12×6 t′=0 (8192 Samples, i9): optimale Schrittweite entlang der Verbindung der trainierten Zustände.
  | Ausgangszustand → Richtung | frozen | ρ* | Gewinn | lin. |δψ|² | A²·cMc |
  |---|---|---|---|---|---|
  | rq126_A0c → rq126_x0.10c | 0.1400 | 0.1363 | 0.0037 | 0.25 | 0.74 |
  | rq126_x0.10c (H(A=0.1)) → rq126_A0c | 0.1407 | 0.1360 | 0.0047 | 0.34 | 1.28 |
  | tq126_A0c_cy → tq126_x0.10_cy | 0.1480 | 0.1473 | 0.0006 | 1.31 | 4.37 |
  Twist-Training 0.077/0.075. Rückwärtslinie: Zustände 4–5× „näher“, Richtung trägt 6–8× mehr, aber nur 6–7 % der Relaxation. Auch vom Twist-Zustand aus gleich. → Verbindung in beiden Richtungen stark nichtlinear; Tangentialmethode endgültig beiseitegelegt.
- 6.12. ~19:30 Box runsbp35.sh (PID 1523235, wartet auf sbp34.done): volle projizierte Tangentialmethode (run_proj, neval 8192, k≤3000; Fallback 4096/2000) an rq126_A0c (A=0) und rq126_x0.10c (H(A=0.1)). Code auf Box als nqs_sbp2.py + linresp.py + phase_resp.py (nqs_sbp.py dort unverändert b051f496 für laufende Serie); auf Box-CPU getestet (Training, Resume, linresp). Frage: Krümmung im einzelnen Tal steif (~0.13) oder weich (~0.08)? (Einhüllenden-Bild: viele fast entartete Minima.)
- 6.12. ~20:00 Resume maschinenübergreifend getestet (Box-ckpt mitten in decay auf i9 fortgesetzt, ok). Falle: ckpt = pickle mit numpy-2-Arrays → auf Zielrechner numpy ≥ 2 (Box: numpy 2.3.3, jax 0.8.0, flax 0.10.6, optax 0.2.6, NetKet 3.20.3).
- Box runsbp36.sh (PID 1526090, wartet auf sbp35.done): Hg 16×8 54+54, APBC y, --cy, Rückwärtsschema mit A=0.075 (Gesamtphase 1.2 wie 12×6): rh168_x0.075 kalt im Twist 500 it (neval 16384) → rh168_A0c, rh168_x0.075c (200 it decay 100, neval 262144). ckpt alle 10 it; bei Fehler Retry mit kleineren Chunks + --resume. Umzug auf 5090: stoppen, ckpt + init-mpack kopieren, gleicher Befehl mit --resume. Box-Zeit grob: 500×274 s ≈ 38 h + 2×(15 h + 5.5 h Eval) ≈ 80 h.
- 6.12. ~21:30 fq126_A0c (q126_s1 + 200 it decay): E = −56.1659(37), kin_x 0.5760 — sogar 0.013 tiefer als rq126_A0c (−56.1528). → Der 0.18-Vorsprung der rq-Linie war vollständig die Abklingphase; Kaltstart im Twist bei A=0 kein Vorteil. fq126_x0.10 läuft. Zusammenfassung 12×6 + T_c: notes/zusammenfassung_12x6.md.

## 7.12.2026 Zwischenstand
- fq126_x0.10 (vorwärts, decay, 200 it): E = −56.0491(38). Fairer Vorwärts-ρ = (−56.0491+56.1659)/1.44 = **0.081(4)**; rückwärts 0.077(4). Pfadunabhängig.
  Kaltstart im Twist bringt keinen Energievorteil: bei A=0.1 ist vorwärts −56.0491 vs rückwärts −56.0420, bei A=0 −56.1659 vs −56.1528.
- runsbp35 (lrp126r0/rx, run_proj) auf der Box: GPU-OOM (8 GB), auch der Fallback. Neu gestartet auf i9-CPU (data/nqs/phaseresp/run_lrp.sh, JAX_PLATFORMS=cpu).
- rh168_x0.075 (16×8 Hg, kalt im Twist): it 200/500, E = −105.40, 269 s/it; ckpt alle 10 it.
- 5090 (vast, Instanz 64587578): Kontrolle th126_A0c_cy2 → −58.4111(43) vs Box −58.4231(43) (2σ; kin_x/kin_y auf 0.1 %), Eval 19 min vs ~70 min.
  16×8 s/it: chunk 32/128 59 s, 128/512 32 s, 256/1024 28 s (Box 269 s → 9.7×). Produktion rh168_* auf der 5090 ab Box-ckpt it 210 (+10 it Test 256/1024) = it 220,
  Skript /workspace/ahm/prod.sh (Ende: i9 pull.sh holt + md5 → 'pulled' → destroy, sonst nach 3 h stop). Box-runsbp36 bei it 220 gestoppt (PID-kill).
- lrp126r0 (run_proj bei rq126_A0c, i9-CPU, 8192 Samples, 2 h, 51 GB RAM): frozen 0.1416; stabil (k≤111, μ>0): ρ train 0.136 / test 0.145 (~4 % Relaxation).
  Große k: train → 0.069 (k=3000), test explodiert, bis 164 negative μ → Rauschüberanpassung. Hüllkurven-Frage damit nicht entscheidbar.
- lrp126rx (run_proj bei rq126_x0.10c, H(A=0.1), i9-CPU): frozen 0.1414; schon bei k=100 2 negative μ; ρ train 0.134/test 0.160.
  Große k wie lrp126r0: train → 0.07, test unbrauchbar. Gleiches Bild: Tangentialraum mit 8192 Samples rauschbegrenzt, erfasst nur ~5 %.

## 7.12.2026 abends: Hg 16×8 fertig (5090, ~7 h, Instanz danach selbst gelöscht)
| Run | E (262144) | kin_x | kin_y |
|---|---|---|---|
| rh168_A0c | −107.3410(58) | 0.4915 | 0.5862 |
| rh168_x0.075c | −107.2306(59) | 0.4902 | 0.5862 |
| rh168_x0.075 (Kaltphase, 16384) | −106.546(26) | 0.4946 | 0.5760 |
ρ_x(16×8, Hg) = 0.110/1.44 = **0.077(6)** (12×6: 0.151(4)). kin_x < kin_y um 16 % (12×6 umgekehrt) → Anisotropie/Streifen? ρ_y auf 16×8 fehlt.
Daten: data/nqs/rh168/final/.
- U=0-Check Anisotropie: kin_y/kin_x(U=0) = 1.28 auf 16×8 (APBC y), 0.70 auf 12×6 (PBC) — gleiche Richtung wie NQS (1.19 / 0.77) → Schaleneffekt, nicht Streifen.
  Folge: ρ_x(12×6) in starker, ρ_x(16×8) in schwacher Richtung gemessen; Halbierung teilweise Schaleneffekt. ρ_y(16×8) zurückgestellt (User).
- Korrelationen an rh168_A0c (Box, nqs_sbp3 = +2D N(q)/S(q), fix c-shadowing bei --eloc+--pair; data/nqs/rh168/cr168_A0c.out), 4096 Samples:
  N(q) glatt, kein Streifenpeak; S(q) breites Max. um (π,π), (π±π/4,π) 1.682(48) vs (π,π) 1.634(50) (1σ); AF kurzreichweitig. docc 0.040.
  P_d x: r=2 0.032, 3 0.010, 4 0.0038(30), 5 0.0029(12), 6 0.0028(14), 7 0.0045(9), 8 0.0044(7); y: 2 0.039, 3 0.0092, 4 0.0067(13).
  Unkorrelierter Anteil aus G(r) (grob, Wick) bei r≥4: ≤ 4e-4 → Plateau ~0.004 (≈ |Δ|² ; |Δ|≈0.06). Vorbehalt: Ansatz mit Paarteil kann Paarung bevorzugen.
- Strom ⟨∂H/∂A_x⟩ (nqs_sbp4 = +--current, Hellmann-Feynman; U=0-Test 4×4 exakt 3.09705): rh168_x0.075c J = +3.91(7) → ρ_slope = J/(4NA) = **0.102(2)**
  (32768 Samples, Box); Kontrolle rh168_A0c J = −0.09(14) ≈ 0. U=0: umgeordneter Zweig hätte ρ_slope = −0.158 → Hypothese A (Umordnung) widerlegt, adiabatischer Zweig.
  ρ_slope 0.102 vs ρ_fd 0.077(6) (4σ): Kandidaten Trainingsqualität der Partner (E(A0c) ~0.036 zu hoch) oder HF-Bias durch Restgradient → A-Scan.
- Plan A-Scan (5090): vorwärts von rh168_A0c, A = 0.025/0.05/0.075 (x), 200 it decay 100, Eval 65536 + --current. σ_J(32768) = 0.069.

## 8.12.2026: A-Scan Hg 16×8 (5090, Instanz 122.117.118.68, nach Abholen + md5 selbst gelöscht)
Alle vorwärts von rh168_A0c, 200 it decay 100, Eval 65536, Strom (nqs_sbp4 --current). Daten: data/nqs/rh168/ascan/final/, Plot plots/EvsA_168.png.
| Run | A | E | J = ⟨∂H/∂A⟩ | ρ_slope = J/(4NA) |
|---|---|---|---|---|
| fh168_A0 | 0 | −107.4326(115) | 0.009(52) | – |
| fh168_x0.025 | 0.025 x | −107.4249(117) | 1.302(54) | 0.1017(42) |
| fh168_x0.05 | 0.05 x | −107.3669(112) | 2.588(53) | 0.1011(21) |
| fh168_x0.075 | 0.075 x | −107.3200(116) | 3.873(52) | 0.1009(14) |
| fh168_y0.05 | 0.05 y | −107.3518(112) | 3.410(62) | **0.1332(24)** |
- ρ_x = **0.101(1)**, konstant über A → quadratisch, adiabatisch (Hypothese B). 0.077 aus ΔE (rh168) war Trainingsversatz der Partner.
- Vorwärts-A0 liegt 0.09 unter rh168_A0c (Nachtraining). ΔE innerhalb der Vorwärtslinie: 0.008/0.066/0.113(16) vs 0.016/0.065/0.145 → LSQ ρ 0.082(~10), von A=0.075 dominiert (2σ).
  y: ΔE 0.081(16) vs 0.085. Fazit: Strom ist der robuste Schätzer, ΔE nur grobe Kontrolle (Trainingsschwankung wenige 0.01 pro Zustand).
- Schalenkorrektur: f_x = 0.101/0.249 = 0.41, f_y = 0.133/0.299 = 0.45 (Vorhersage ρ_y 0.12 → 10 % zu niedrig). ρ_y/ρ_x = 1.32 (U=0: 1.20).
  12×6: f = 0.49. TL-Schätzung ρ ≈ 0.43 × 0.257 ≈ **0.11** (Streuung f 0.41–0.49 → 0.105–0.125).

## 8.12.2026 abends: c_d aus effektivem Modell (Quasiteilchen + KT), Δ0 aus ARPES
Literatur gelesen: Eckl/Scalapino/Arrigoni/Hanke PRB 66, 140510 (2002, XY-Phasen + BCS); Mayr/Alvarez/Sen/Dagotto PRL 94, 217001 (2005,
SPA Phase+Amplitude, 12×12, T*≈Tc für V≲3, T*>Tc stark gekoppelt); Zhong/Li/Han PRB 84, 024522 (2011, SPA 28×28, D_s fermionisch).
ARPES Hg1201 (Vishik et al. PRB 89, 195141, 2014): Δ0 = 39 meV nahe optimal → 0.085 t → 0.20 t_eff (t_eff = f t, f = 0.43).
- Modell: BdG mit t_eff, t'/t, t''/t, n = 0.86, d-Welle Δ_k = 2Db(cos kx − cos ky), Δ0 = 4Db; ρ(0) = 0.254 t_eff (= f ρ0 ✓ NQS).
  Knoten: v_F = 2.26 eVÅ (ARPES niedrige Energie ~1.5–2, aus dem Gedächtnis), v_F/v_Δ = 22.
- code/kt_rg_qp.py: KT-RG mit nacktem ρ_b(T) aus thermischen Quasiteilchen (Lücke eingefroren), Kernenergie so kalibriert, dass XY 0.893 gibt.
  | Δ0/t_eff | c_d | 2Δ0/Tc |
  |---|---|---|
  | 0.12 | 0.225 | 4.2 |
  | **0.20 (ARPES)** | **0.30** (Kernenergie ×0.6: 0.26) | 5.2 (6.1) |
  | 0.32 | 0.39 | 6.6 |
  Ohne Phasenfluktuationen (Schnitt ρ_MF(T) = 2T/π): c = 0.38. → T_c = 0.30 × 0.11 × 5350 K ≈ 175 K (0.26: 155 K); Exp. 97 K, 2Δ0/Tc exp 9.3.
- code/dwave_phase_mc.py (Phasen-MC, SPA, travelling cluster Lc=10, Helizitätsmodul fermionisch): Test 16×16, T=0.08: Phasen auf Gitterskala
  sofort ungeordnet (cos 0.04) — Einzelplatz-Phasensprung kostet nur Kondensationsenergie ~N(0)Δ0², nicht ρ; Phase lebt erst auf Skala ξ0 ≈ 4a.
  Braucht grobkörnige Phase (Blöcke ~ξ0) oder Amplitude+V (SPA nach Han); nicht produktiv gestartet.

## 9.12.2026: Block-MC fertig, Richtung-3-Test auf 4×4, Gesamttext
- Block-MC (runblock1, data/dwmc/*.json): KT-Schnitt ρ(T) = 2T/π bei T_KT/t_eff = 0.0821 (24, b3), 0.0753 (32, b4), 0.0753 (48, b4) → c_d = 0.0753/0.254 = **0.30**, deckungsgleich mit KT-RG (0.301).
- Richtung 3 (nqs_sbp_qp.py, neu: --rollback, --qp64 auch für gerades N): 4×4 7+6 und 7+7 bei U=8 unbrauchbar (A=0: 0.17–0.36 daneben; A=0.3: 0.5–0.75), Entartung wie bekannt.
  ED 8+6 A=0.3 −12.044 > 7+7 −12.219 (kein Triplett). Neuer Test auf geschlossener Schale 5+5: 5+4 (K=(1,0),(0,0)) und 6+5 (K=(2,0),(1,1)), nachtrainiert von p44n5_A0c_cy (runqp6.sh); ED 5+4, 6+5 auf i9.
- Gesamttext: notes/weg_hg1201_tc.md/.pdf.
- 9.12. λ_ab nachgelesen: μSR (Panagopoulos cond-mat/9903117) 194 nm (δ=0.10, p≈0.075), 148 nm (δ=0.37, p≈0.22); 17O-NMR (Mounce arXiv:1304.6415) 176(6) nm, Tc=74 K. Optimal interpoliert λ≈155 nm (148–165) → J = ħ²d/(4μ0e²λ²) ≈ 250 K = 0.046 t (0.041–0.051), T_c/J ≈ 0.39. Unser ρ 0.11 = 2.4× J.
- Gegenprobe: kt_rg_qp.py mit J_exp statt ρ_NQS (Δ0 = 39 meV → Δ0/t_eff 0.42/0.47/0.52, --Db 0.105/0.117/0.13): c_d 0.44/0.48/0.49, 2Δ0/Tc 7.7/8.1/8.7 → T_c ≈ 105–120 K. Effektives Modell mit gemessenem J und Δ0 trifft das Experiment auf 10–25 % → der Faktor 1.8 der Kette liegt in ρ, nicht in c_d.
- Neue Übersichten: notes/laeufe_index.md (code/make_run_index.py), laeufe_namen.md, offene_fragen.md.
- 9.12. ED 4×4 U=8 A=0: 5+4 E0 = −17.001902 (E1 −16.198252), 6+5 E0 = −16.204372 (E1 −15.575353); 5+5 −17.51037. Also E(5+5)−E(5+4) = −0.50847, E(6+5)−E(5+5) = +1.30600.
- Weitere Übersichten: notes/code_uebersicht.md, entscheidungen.md, betrieb.md.
- 9.12. Richtung 3, 4×4 U=8 von p44n5_A0c_cy (−17.4981, ED −17.51037), d32/4/4 cy, 300 it, lr 0.01:
  | Zustand | NQS | ED | Fehler |
  |---|---|---|---|
  | 5+4 K=(1,0) (qp64, ns 4096) | −16.9862(15) | −17.00190 | 0.016 |
  | 5+4 K=(0,0) (ns 2048) | −16.1748(16) | (angeregt) | |
  | 6+5 K=(2,0) | −16.1827(21) | −16.20437 | 0.022 |
  | 6+5 K=(1,1) | −16.1813(24) | | |
  Differenzen: E(N)−E(N−1) NQS −0.5119 / ED −0.5085 (0.003); E(N+1)−E(N) 1.3154 / 1.3060 (0.009); E(N+1)+E(N−1)−2E(N) 0.827 / 0.814 (0.013).
  ns 2048 + complex64: 4.4 s/it, kein NaN → --qp64 und ns 4096 bei U=8 unnötig (Kosten ~ns² durch NTK-SR, nicht FP64).
- 9.12. 4×4 7+7 Diagnose (code/ed_ksym.py, nqs_sbp.py --symdump, code/nqs_sym_ana.py; data/nqs/sym/): Symmetrie-Eigenwerte, Konvention Singulett F = −1.
  5+5: ED (U=0 und 8) C4 = Mx = Md = +1, F = −1; NQS p44n5_A0c_cy identisch, Fidelity mit ED 0.9989.
  7+7: NQS p44n7_A0 (−11.528): C4 +0.03(2), Mx +0.09(2), Md +0.99, F +0.94 → überwiegend ungerader Spin, Drehsektoren gemischt. ED K=0-Grundzustand (Symmetrie) und tiefster S≥1-Zustand (8+6, K=0) laufen.
- 9.12. 4×4 7+7 Diagnose, Ergebnis:
  - ED K=0: Grundzustand −11.868836 ist **B1-Singulett** (C4 −1, Mx +1, Md −1, F −1). Erster angeregter K=0-Zustand −11.678277 = tiefster S≥1-Zustand (8+6, K=0). Lücke 0.19.
  - Saat (Fermi, dw 0): A1-Singulett (C4 +0.98, F −0.98) → falscher Punktgruppensektor. Training (p44n7_A0, −11.528) wandert in einen Zustand mit F +0.94, C4 ≈ 0 — liegt sogar über dem tiefsten Triplett.
  - --spinproj ab p44n7_A0 (s77_ft, 500 it): −11.4475 (schlechter; Start fast reines Triplett).
  - d-Wellen-Saat dw 0.8: C4 ≈ 0, F −0.15 (gemischt): g_k hat großes s-Gewicht bei k=0 (+0.02-Verschiebung am Knoten) und +1 an den Knotenpunkten (π/2,π/2) der offenen Schale.
  - Deutung (Moden zählen, nicht bewiesen): 7 Paare = k=0 + Quartett (π/2,0)… (2 Paare) + 2 Paare aus 4 Schalen-Paarmoden {(π,0),(0,π),(π/2,π/2),(π/2,−π/2)}. Ein einziges Paarprodukt erzeugt die B1-Kombination nur zusammen mit A1-artigen Termen → offene Schale ist kein Einzel-Paarprodukt-Zustand; Backflow muss es leisten. 5+5 (geschlossen): AGP bei U=0 exakt, A1, klappt.
  - Für die Produktion unkritisch(er): Schalen geschlossen, Gitter rechteckig (keine C4). F an 12×6/16×8 noch messen.
  - Box runsym2.sh: s77_dw (dw 0.8, 1000 it), dann s77_dwp (+ --spinproj).
- 9.12. abends, 4×4 7+7 Ergebnis d-Saat (ED −11.868836, B1-Singulett):
  | Lauf | E | C4 | Mx | Md | F | Fidelity ED |
  |---|---|---|---|---|---|---|
  | s77_dw (dw 0.8) | −11.530(5) | −0.07 | +0.99 | −0.19 | +0.72 | 0.04 |
  | s77_dwp (dw 0.8 + spinproj) | −11.657(5) | −0.46 | +0.98 | −0.47 | −1.00 | **0.74** |
  - Zwei getrennte Probleme: (1) ohne Projektion wandert der Zustand in ungeraden Spin (F > 0; Sampler erhält nur Sz, Transformer bricht Spinsymmetrie); (2) Darstellbarkeit der offenen Schale.
  - Schalenmodell (code/shell_agp_44.py, 2↑2↓ in 6-facher Schale, 1. Ordnung U): reines Paarprodukt erreicht im B1-Sektor höchstens Fidelity 0.50 (0.75 gepaartes Gewicht × 2/3 Produktform), A1 0.72. NQS mit Projektion 0.74 > 0.50 → Backflow hilft, aber unvollständig; E fiel bei it 1000 noch (Fortsetzung s77_dwpc, i9, runs77c.sh).
  - Produktionsgitter bei A=0 geschlossen (code/shell_check.py): 16×8 APBC-y 54+54 Lücke 0.25, 12×6 Hg 0.47. 16×8 x-Twist: freie Kreuzung bei A≈0.067, Strom aber adiabatisch (s.o.).
  - Test der Grenzlinie „eine gepaarte U=0-Konfiguration“: 4×4 6+6 (1↑1↓ in der Schale; bei K=0 jeder Zustand ein Paarzustand). ED (global + K=0 mit Vektor) und NQS s66_A0 laufen auf dem i9. Vorbehalt: in 1. Ordnung entartet in allen K.
- 9.12. abends, 4×4 6+6 U=8:
  - ED: Grundzustand −14.925310 bei K=0 (global bestätigt, ed_lanczos), **A1**, F +1 (gerader Spin; Singulett-Vorzeichen (−1)^(N↑N↓) = +1). Nächster K=0-Zustand −14.884073 (Lücke 0.041).
  - NQS s66_A0 (Fermi-Saat, i9-CPU, 1000 it): −14.8317(50), varE 0.80; Symmetrie C4 −0.93, Mx −0.86, Md +0.93, F +0.96 → **B2** (d_xy), Fidelity mit A1-ED 0.03.
  - Schalenmodell: 1↑1↓ bei K=0 ist immer ein Paarzustand → Darstellbarkeit kein Hindernis; Verdacht Sektorwahl (fast entartete Sektoren). ed_ksym.py um --irrep erweitert; ED 6+6 in B2 (mit Vektor), B1, A2 läuft.
  - ED 6+6 K=0 nach Sektoren (ed_ksym --irrep): A1 −14.925310, **B2 −14.884073**, B1 −14.862808, A2 −13.650071 → drei fast entartete Ein-Paar-Sektoren (A1/B1/B2 innerhalb 0.06), A2 weit oben.
  - s66_A0 (B2) gegen ED-B2: ΔE = 0.052, **Fidelity 0.926** → Darstellbarkeit im Sektor gut (5+5: 0.9989/0.012; 7+7 mit Projektion: 0.74/0.21), aber Optimierung wählt einen fast entarteten falschen Sektor.
- 9.12. spät: Frage „dürfen wir mit geschlossenen Schalen ins große Limit?“ → Tests a–c angehängt (Bericht im Chat, Notiz ansatz_grenzen.md):
  - b) Energie t′=0 gegen LeBlanc et al. PRX 5, 041041 (2015), Tab. IV/V, U=8: n=0.875 AFQMC −0.766(1), DMRG −0.759(4), FN −0.749(2); n=0.8 FN −0.877(1), DMET −0.88(3).
    Linear auf n=0.861: −0.781 (DMRG) … −0.787 (AFQMC); E(n) konvex → wahrer Wert eher tiefer. NQS fq126_A0c (12×6 PBC): −0.7801/Platz,
    U=0-Größenkorrektur +0.003 → −0.777. → 0.5–1.3 % über TL, zwischen DMRG und FN. Energie entscheidet Streifen vs homogen nicht (nahezu entartet).
  - c) Strukturfaktoren/Spinparität aus Samples: th126sd (Box), fh168sd (i9 nach s77c).
  - a) 12×6 APBC-x 30+30 gegen PBC 31+31, ρ aus Strom bei A=0.05 (Box runtest1.sh nach qp9.done). Später: 16×8 PBC 53+53 (n 0.828) auf 5090 → 2×2 aus Größe × Dichte.
- 10.12. nachts:
  - s77_dwpc (Fortsetzung s77_dwp, +1000 it, i9): −11.695(6), C4 −0.62, Md −0.63, F −1, Fidelity 0.765 (vorher 0.74/−11.657). Langsam, Lücke 0.17 zu ED.
  - **fh168_A0 (16×8 Produktion) Symmetrie** (fh168sd, 16384 Samples): Mx +0.87, **F +0.74** (Singulett-Vorzeichen +1 bei 54·54 gerade) → ≈13 % ungerader Spin beigemischt, Spiegelsymmetrie zu ≈6 % gebrochen.
  - Strukturfaktoren fh168 (code/struct_fac.py): S(q) breites Maximum bei q = (π ± 3π/8, π) [0.43; (π,π) 0.39], inkommensurabel nur entlang x; in y kommensurabel. N(q): kein Streifen-Ladungspeak (qy=0 monoton, Maximum bei großen q). → kurzreichweitige inkommensurable Spinkorrelationen (δ ≈ 3/16 ≈ Dotierung 0.156), keine Ladungsstreifen. Passt zur Anisotropie kin_x < kin_y. Größenvergleich mit th126sd ausstehend.
  - QP 12×6 (Referenz th126_A0c_cy2 −58.4231): rem13 k=(1,3) −60.0628(40), rem12 k=(1,2) −60.0110(40), add31 k=(3,1) −56.3805(44); add22 läuft.
- 10.12. 6 Uhr, **QP 12×6 fertig** (Box gesichert). ε = E(N)−E(N−1) bzw. E(N+1)−E(N), E(N) = −58.4231(43):
  | Zustand | k (12×6-Einheiten) | ε_frei | g_d = cos kx − cos ky | ε_NQS |
  |---|---|---|---|---|
  | rem12 | (1,2) | −1.061 | 1.366 | 1.5879 |
  | rem13 | (1,3) | −0.930 | 1.866 | 1.6397 |
  | add31 | (3,1) | −0.460 | −0.500 | 2.0426 |
  | add22 | (2,2) | +0.170 | 1.000 | 2.3447 |
  - BCS-Fit ε = μ ± sqrt((Z(ε_frei − μ0))² + (Δ0 g_d/2)²), 4 Punkte / 4 Parameter: μ 1.989, Z 0.59, μ0 −0.414, **Δ0 = 0.185(19) t** (nur Statistik).
    Ohne Lücke (3 Parameter): Residuen ±0.015 (≈ 2.5σ) → Lücke bevorzugt. Hartree-Versatz bei +↑/−↓ null (kein trivialer U/N-Sprung).
  - Vorbehalt: systematische Trainingsfehler der QP-Zustände (4×4: 0.016–0.022 absolut) > Statistik → Δ0 unsicher um ~±0.1; exakt bestimmter Fit; 12×6 endlich.
  - Δ0 = 0.185 t ≈ 85 meV; ARPES Hg1201 antinodal aus dem Gedächtnis ~40–50 meV (≈0.1 t) → Faktor ~2 zu groß, gleiche Richtung wie ρ (2.4× zu groß). Nicht überinterpretieren.
- 10.12. Folge für c_d: NQS-Δ0 = 0.185 t = 0.43 t_eff (f = 0.43). kt_rg_qp.py --Db 0.1075 → c_d = 0.445, 2Δ0/Tc 7.75; --Db 0.16 (Δ0 0.64 t_eff, obere Spanne) → 0.53.
  Konsistente Kette (ρ und Δ0 beide aus NQS): T_c = 0.445 × 0.11 × 5350 K ≈ 260 K (Spanne Δ0 ±0.1 t: 175–310 K). Die bisherige c_d = 0.30 (ARPES-Δ0 in zu großem t_eff) hatte den ρ-Fehler teilweise kompensiert.
  NQS überschätzt beide Paarskalen ähnlich: ρ 2.4×, Δ0 2.2× → c_d ≈ T_c/J(exp) 0.39–0.45 bleibt modellintern stabil.
  → Damit ist c_d erstmals ohne experimentelle Eingabe bestimmt (bisher: 0.9 = XY/voll gegappt, oder ARPES-Δ0). Eingaben nur NQS-ρ, NQS-Δ0, Bandform; Annahmen α = 1, starre Bandskalierung t_eff, eingefrorene Lücke. Übereinstimmung c_d 0.445 mit T_c/J_exp 0.39 (0.36–0.45) ist ein echter Test, aber begünstigt durch Fehlerkürzung in Δ0/t_eff.
- 10.12. QP-Serie 2 geplant (runqp10.sh, Box, startet nach test1.done, ~3 h/Zustand, ~18 h): Triplett bei fast gleichem ε_frei
  rem21 (−1.45, g 0, Knoten), rem03 (−1.48, g 2), rem60 (−1.48, g −2), rem50 (−1.466, g −1.87) → Differenzen messen Δ direkt, kaum abhängig von Z, μ0
  (erwartet bei Δ0 = 0.185: E(rem03) − E(rem21) ≈ +0.026); add41 = Zwilling von add22 (ε +0.17, |g| 1) → direkte Schätzung des systematischen Fehlers;
  add23 (+0.44, g 1.5) Teilchenseite antinodal. Fit dann überbestimmt (10 Punkte, 4 Parameter).
  i9 (CPU) für 12×6-QP unbrauchbar: Testlauf nach 25 min noch vor Iteration 1 (Box ~55 s/Iteration) → alles auf der Box.

## 10.12.2026: Lokaler Ansatz für L → ∞ (Stufen a–c)
- Idee: alle L-abhängigen Parameter (attn, W, f0 je Verschiebung) größenunabhängig machen → Gewichte übertragbar, ρ(L), Δ(L) extrapolieren.
- Gelernte Gewichte vs. Abstand (th126_A0c_cy2, fh168_A0): attn fällt bis r≈3 um ~10×, gleiches Profil auf beiden Gittern, aber flacher Rest ~0.05; W-Hülle exp(−λr), λ 0.38/0.44; f0 langreichweitig (Paarschwanz).
- Stufe a (4×4, i9): hart abschneiden zerstört den Zustand (R=1.5: −7.14 statt −17.498). attn-Rest wirkt als Untergrund: attn außen = Mittelwert, W voll → −17.05. Neues code/nqs_sbp_loc.py: --local R, --attnbg, --wbg (je ein konstanter Untergrund außerhalb des Fensters). 12×6-Läufe mit hartem Abschneiden abgebrochen (uninformativ).
- Stufe b 4×4: R=2 + Untergründe, 60 it nachtrainiert: −17.4893(23) (voll −17.4981, ED −17.5104) → Verlust 0.009.
- vast.ai RTX 3070 Laptop (0.077 $/h, Instanz 65085528): Kontrolle th126_A0c_cy2 −58.4080(102) vs Box −58.4231(43) (1.4σ), 13 min (Box ~20). runloc3.sh: R3b, c0, c1, R2b, R4b; runloc4.sh: loc168_c1r (16×8 nachtrainiert, ckpt alle 10 it); i9 sync_loc.sh holt alle 20 min ab, am Ende md5 + pulled → Instanz löscht sich.
- R3b (12×6, R=3 + Untergründe) startet bei E −30.4 (voll −58.42): auf 12×6 tragen die Fernanteile viel mehr als auf 4×4; it 20: −54.5. 3070: 26 s/it (Box ~36).
  → Umbau (mit Nutzer abgesprochen): runloc3/runloc4 beendet, runloc5.sh: R3b fertig → R3c (+200 it) → c0, c1 (aus R3c) → c1r (16×8, 100 it, ckpt) → R4c, R2c (je 320 it). ~13.5 h; i9 sync_loc5.sh (alle 20 min, Ende md5 + pulled).
- R3c (R=3, 320 it): −57.830(12), varE 8.3 (voll −58.423(4), 4.6) → stagniert, Defizit 0.59 (1 %) = echter Fensterverlust; auf 12×6 fehlt v. a. |dx| ≥ 4 und Diagonalen.
  Deutung: lokaler Ansatz = projiziertes BCS (f0 trägt ODLRO) + lokale Ankleidung; das 1 % misst nicht-paarende langreichweitige Korrelationen (AF/Streifen).
  → ρ-Vergleich lokal vs. voll (mit Nutzer abgesprochen, ersetzt R2c): runloc6b.sh nach loc5.done: loc126_R3x0.05 (aus R3c, A=0.05, 200 it decay 100, --current; Partner th126_x0.05 Box), dann R4c.
  runloc5 überspringt R4c/R2c über Platzhalter-json (in runloc6b gelöscht; lokal v3070/loc126_R2c.json danach löschen). i9 sync_loc6.sh (Ende loc6.done).
- 16×8-Übertragung (Ref. fh168_A0 −107.4326(115)): c0 (volles Netz auf R=3 abgeschnitten) −53.90(20) = 50 % wie auf 12×6 (Abschneiden, kein Übertragungstest);
  c1 (R3c-Netz + f0 von fh168_A0) +58.5 → unbrauchbar: fremdes f0 passt nicht zum lokalen W/y. c1r nachtrainiert: it 50 −91.7 (~148 s/it).
  R3c hat λ = 1.09 gelernt (voll 0.38); f0 von R3c ist kein BCS-Seed (Restabweichung nach Fit 99.9 %), f0 von fh168 keine saubere Paarfunktion.
  → sauberer Test (mit Nutzer abgesprochen): code/transfer_loc.py bildet R3c auf 16×8 APBC-y ab: f0 nächstes Bild (|dx|≤6, |dy|≤3, sonst 0),
  Eichphase e^{iπ dy/8} auf f0 und W-Fenster (uniforme Eichung). loc168_c2 (mit Phase), loc168_c2n (ohne), nur Auswertung.
  runloc7.sh (ersetzt runloc6b, PID-Kill): nach loc5.done c2, c2n, dann R3x0.05, R4c, loc7.done; i9 sync_loc7.sh.
- c2 +85.06(29) varE 870, c2n +79.29(32) → Übertragung scheitert trotz eigenem f0. Ursache: attn_bg wirkt auf jede Fernklasse, Attention ist eine
  unnormierte Summe → Hintergrundfeld ∝ Zahl der Fernklassen (R=3: 12×6 44, 16×8 99), |attn_bg| 0.04–0.08 je Klasse ≈ Fensterbeitrag.
  Der lokale Ansatz mit --attnbg ist damit NICHT größenunabhängig (Konstruktionsfehler; künftig Hintergrund als Mittelwert, ∝ 1/nfar).
  c1r: Training fertig (it 100 −100.42 MC-Mittel), Schlussauswertung OOM (evalpart 16384 auf 16×8, chunkunabhängig 8.3 GB) → loc168_c1re.
  → runloc8.sh (runloc7 per kill -9, R3x0.05-Python läuft weiter): nach R3x0.05 loc168_c3 (= c2 mit attn_bg × 44/99, transfer_loc.py --bgscale),
  loc168_c1re (Auswertung c1r.mpack), dann R4c, loc8.done; i9 sync_loc8.sh.
- Ergebnisse 10.12. abends (3070):
  loc126_R3x0.05 (lokal R=3): E −57.8252(115), ρ_slope = 0.1610(28) vs. voll th126_x0.05 (Box) 0.1461(28) → lokal 10 % HÖHER (Δ 0.015(4), 3.7σ).
  Richtung wie erwartet: fehlende konkurrierende langreichweitige Korrelationen erhöhen ρ; Effekt klein gegen NQS/Exp. 2.4×. (Test a nebenbei: APBC-x tx126_x0.05 0.1212(26) → 17 % Randbedingungsabhängigkeit auf 12×6.)
  loc168_c3 (c2 + attn_bg × 44/99): −63.64(14), varE 213 → Normierung hilft massiv (+85 → −64), Übertragung aber weiter unbrauchbar (59 %).
  Restverdacht: f0 jenseits 12×6-Bereich = 0 (37/128 Klassen, u. a. dy = 4) und Fenster R=3 deckt auf 12×6 ganz y ab (Endlichkeit gelernt).
  loc168_c1re (Auswertung c1r): −100.608(44), varE 28.7 → Defizit 6.8 t = 0.053 t/Platz (12×6: 0.0082) → nach 100 it klar untertrainiert.
  → mit Nutzer abgesprochen (Budget aufgeladen): runloc9.sh (runloc8 per kill -9, R4c-Python läuft weiter): nach R4c loc168_c1r2
  (c1r +150 it, lr 0.02 decay 75, Auswertung 32768/8192) → Frage: nähert sich das Defizit/Platz auf 16×8 dem von 12×6 (0.0082)? Ende ~06:00 UTC; i9 sync_loc9.sh.
- loc126_R4c (R=4, 320 it aus th126_A0c_cy2): −58.160(10), varE 5.9 → Defizit 0.26 (0.45 %) vs. R3c 0.59; R4c fiel am Ende noch (it 240 −57.90 → 320 −58.15),
  also obere Schranke. Defizit halbiert sich von R=3 auf R=4; Vorsicht: auf 12×6 deckt R=4 42/72 Klassen ab (fast voll), nicht rein lokal.
- loc168_c1r2 (c1r +150 it, lr 0.02 decay 75): −98.950(35), varE 38.8 → SCHLECHTER als c1re −100.608(44). Neustart mit voller lr 0.02 nach
  abgeklungener lr destabilisiert (it 40 −81, it 70 −68), nur teilweise erholt. Fehler in der Planung: Fortsetzung hätte kleine lr (≈0.005) gebraucht.
  Größenkonsistenz des lokalen Ansatzes auf 16×8 damit weiter offen (bestes: c1re, 0.053 t/Platz Defizit).
- 3070-Instanz: sync_loc9 pulled_ok (md5 ok) 11.12. ~06:00 UTC, Instanz hat sich gelöscht (ssh refused). Alle Daten in data/nqs/loc/v3070.
- → mit Nutzer: Box runloc10.sh (nach qp10.done): loc168_c1r3 = c1r +150 it mit lr 0.005 decay 75 (statt 0.02), ~215 s/it → ~9 h.
- 11.12. **QP-Serie 2 fertig** (code/qp_fit126.py), ε (E0 = −58.4231):
  rem21 (−1.45, g 0) 1.3866(60) | rem03 (−1.48, g 2) 1.3676(61) | rem60 (−1.48, g −2) 1.5338(60) | rem50 (−1.466, g −1.87) 1.5470(59) | add41 (0.17, g −1) 2.4057(61) | add23 (0.44, g 1.5) 2.4439(62)
  - **x↔y-Paare nicht entartet:** rem03 (0,π) vs rem60 (π,0): Δε 0.166(9); add22 vs add41 ((π/3,2π/3) vs (2π/3,π/3)): 0.061(9) → starke Anisotropie auf 12×6 (Rechteckcluster, kin_x ≠ kin_y, inkommensurabel nur in x).
  - C4-BCS-Fit 10 Punkte: Δ0 0.183, χ²/dof 1348/6 → Modell falsch. Mit nematischem Term η·g in der Dispersion: η = −0.048(1), Δ0 → 0, χ² 175/5 (rem21 +9.5σ).
  - Mit 0.02 systematischem Fehler (4×4-Erfahrung): χ²-Profil nematisch D 0: 14.5, 0.10: 16.5, 0.15: 20.1, 0.20: 27.3, 0.25: 40 → **Δ0 ≲ 0.12 t (Δχ² = 4)**, 0.185 um ~3σ disfavorisiert.
    Direkttest rem03 − rem21 (E) +0.019(9) passte zu Δ0 0.185 (+0.026), Partner rem60 −0.147 → Zufall des einen Paars.
  - **Folge:** Δ0 = 0.185 t (4-Punkt-Fit, exakt bestimmt) war von der Anisotropie verfälscht. Neu: Δ0 ≲ 0.12 t ≈ 55 meV (kompatibel mit ARPES ~0.1 t aus dem Gedächtnis),
    Δ0/t_eff ≲ 0.28 → c_d ≲ 0.36 (kt_rg_qp-Tabelle interpoliert) → T_c ≲ 0.36·0.11·5350 K ≈ 210 K (statt 260 K). Untere Grenze für Δ0 aus QP nicht bestimmbar.
    Ehrlich: Lücke auf 12×6 aus QP-Energien nicht nachweisbar; Anisotropie η ist vermutlich Clusterartefakt, aber nötig für jeden brauchbaren Fit.
- 11.12. **Plan Δ aus 12×12 APBC/APBC (C4), 64+64 (n 0.889), 5090** (mit Nutzer abgesprochen). Grund: bisherige Antiknoten-Zustände weit von der Fermifläche
  (Lückenbeitrag 2. Ordnung ~0.01 < Trainingsfehler); auf 12×12 APBC liegen add (1.5,4.5) ε −0.380 g 1.41 und Knoten (2.5,2.5) ε −0.361 g 0 fast gleich →
  add_AN − add_N ≈ +0.024 (Δ 0.1) / +0.078 (Δ 0.2); C4-Partner (4.5,1.5) exakt entartet → Trainingsfehler direkt.
  - V2: **Fehler im QP-Code gefunden und behoben**: Impuls des ungepaarten Orbitals enthielt +a0 → bei APBC nicht periodisch. Test 6×6 APBC/APBC U=0, --nobf,
    exaktes f0: GS −50.86563 exakt, add/rem exakt (varE ~1e-9) erst nach Fix. Konvention jetzt: qK = physikalisches k + 1/2 (Einheiten 2π/L). 12×6-PBC-QP unberührt.
  - V1: code/transfer_full.py (volles SBP auf anderes Gitter, nächstes Bild + Eichphasen; Identität 16×8 exakt) → g1212_trs (f0 Seed), g1212_trf (f0 übertragen).
  - V3: data/nqs/q1212/: setup.sh, env.sh, job1212.sh (M1 Startvergleich, M2 GS 500 it + autom. +200, M3 5 QP), sync_q1212.sh (i9, md5 → pulled → destroy).
    Probelauf 4×4 auf i9 komplett durchgelaufen. Geschätzt 13–15 h, ~6–7 $ (Puffer 9 $, Max-Laufzeit 18 h).
- 11.12. 5090-Instanz 1 (65263236): Internet ~0.2 MB/s → unbrauchbar, Nutzer mietet neu. Instanz 2 (65265258, 107.206.71.138:43669, ~60 MB/s): setup ok
  (jax 0.8.0 CUDA, netket 3.20.3), job1212.sh gestartet ~11:30 UTC, i9 sync_q1212.sh. Lehre: bei Miete auf „Inet Down“ ≥ 500 Mbps achten.
- 11.12. Übertragbarkeit: c1r3 (auf 16×8 voll trainiert) liefert keinen übertragbaren Zustand. Neuer Test loc168_f0c3: transfer_loc-Zustand c3 (−63.6),
  nur f0 nachtrainiert (nqs_sbp_loc.py --f0only, 256 Parameter), Box runloc11.sh nach c1r3. Nahe c1r3 → Korrelationsteil übertragbar.
- 12.12. Box-Ergebnisse (vbox/, md5 ok, Box danach aus): c1r3 −102.863(28) varE 25.5 (Defizit zu fh168_A0 0.036 t/Platz vs 0.008 auf 12×6, noch fallend).
  f0c3 (nur f0, 80 it, 239 s/it – kaum schneller als voll): −63.6 → −100.159(50), varE 67.6. Hauptversagen der direkten Übertragung war f0;
  der Korrelationsteil überträgt sich nur teilweise (Varianz 2.7× c1r3). Lokaler Ansatz für 16×8 nicht brauchbar → voller Ansatz bleibt maßgeblich.
- 12.12. 12×12 APBC/APBC 64+64 (5090, data/nqs/q1212/v5090, md5 ok; Selbstzerstörung brach an [y/N]-Abfrage ab → per ssh von innen mit `echo y |` zerstört, job1212.sh korrigiert).
  GS g1212_A0 (500 it) −109.013(13) → g1212_A0b (+200 it lr 0.005) −109.169(13) varE 10.05 (−0.758/Platz; noch ~0.05/50 it fallend).
  QP (200 it je, ε gegen A0b), code/qp_fit1212.py:
  | Zustand | k (2π/12) | ε_f | g | ε |
  |---|---|---|---|---|
  | addN | (2.5,2.5) | −0.361 | 0 | 1.885(15) |
  | addAN | (1.5,4.5) | −0.380 | 1.41 | 2.305(15) |
  | addANp | (4.5,1.5) | −0.380 | −1.41 | 2.326(15) |
  | addAN2 | (1.5,5.5) | −0.313 | 1.67 | 2.417(15) |
  | remT | (1.5,3.5) | −0.724 | 0.97 | 1.554(15) |
  addAN − addN = +0.420(21) bei praktisch gleichem ε_f; C4-Partner 0.020(21) → keine Anisotropie, Trainingsfehler ~0.02.
  BCS-Fit: Δ0 = 0.65 t (Profil Δχ²≈4: ~0.5–0.7 t), μ0 auf dem Knotenniveau, χ² 0.7/1; ohne Lücke χ² 212/2.
  Δ0 = 0.65 t = 1.5 t_eff → kt_rg_qp c_d = 0.69 (0.67–0.71), 2Δ0/Tc = 19 (exp 9.3) → unplausibel als SC-Lücke.
  Deutung: antinodale Einteilchenlücke = Pseudolücke (+ SC), nicht Δ_SC; für c_d zählt die knotennahe Steigung v_Δ, die hier nicht gemessen ist
  (nur ein Punkt exakt auf dem Knoten). Ergebnis daher nicht in c_d/T_c übernommen; Messung von v_Δ bräuchte knotennahe k mit kleinem g.
- 12.12. Vorbereitung zweite 5090-Serie (data/nqs/q1212b/, jobQ2.sh A|B|AB, sync_q1212b.sh):
  Allgemeine Twists gehen im Ansatz nicht (Paarimpuls 2a0 muss auf dem k-Gitter liegen → nur 0/π; nqs_sbp_qp bricht ab). Scan 0/π-RB:
  14×14 PBC-x/APBC-y 84+84 (n 0.857, Schalenlücke 0.116) hat K1 qK 2,4 (g 0.62, letzte besetzt), K2 qK 3,3 (g 0.21, erste leer),
  AN qK 5,2 (g 1.41, gleiches ε_f wie K2). 2E_k = ε_add − ε_rem (μ-frei; ungepaartes Orbital bei K in N±1).
  A: APBC 12×12 GS-Auffrischung im QP-Protokoll (Trainingslängen-Bias in 2E_k) + remN/remAN/remAN2/addT.
  B: 14×14 Startvergleich (transfer_full von g1212_A0b mit/ohne f0), GS 400 (+200) it, Auffrischung, add+rem bei K2/AN/K1.
  Tests i9: 6×6 U=0 PBC/APBC exakt (GS, add nicht-niedrigst, rem tiefer: 1e-7), Trockenlauf des Ablaufs für A/B/AB.
  Entscheidung 12.12.: 14×14 (B) zu teuer → nur A, schlank: g1212_A0c, remN, remAN, addT (~5.3 h, ≈3 $); remAN2 gestrichen.
  Start: setup.sh, dann `nohup bash jobQ2.sh A > job_stdout.log 2>&1 &`; i9: sync_q1212b.sh HOST PORT.

**12.12., 09:45 UTC:** Die zweite Serie läuft weiter mit jobQ3.sh (data/nqs/q1212b/). Von jobQ2 wurde nur die bash beendet, A0c rechnete weiter. remN, remAN und addT laufen jetzt mit neval 65536 statt 262144: statistischer Fehler ~0.014 pro Zustand, kleiner als die Trainingssystematik (~0.03–0.07). Das spart ~35 min pro Lauf, das erwartete Ende ist ~13:30 UTC. Zwischenstand A0c nach 200 it: E = −109.09 (Training), schlechter als A0b (−109.17). Der Neustart mit dem QP-Protokoll kostet also ~0.07.

**12.12. Gemeinsames Training auf mehreren Clustern (code/nqs_sbp_joint.py):** Ziel ist Physik, nicht Zeitersparnis. Ein Zustand mit geteilten Parametern soll die Aufteilung zwischen f0 und Backflow festlegen und größenspezifische Darstellungen bestrafen; f∞(r) wird damit physikalisch deutbar. Zwei Messgrößen: das Defizit gegenüber getrennt trainierten Zuständen und die Vorhersage auf einem dritten Gitter ohne Training.
- Tests (data/nqs/joint/test, i9 CPU), alle bestanden:
  - 4×4 APBC-x by44u8_pi_Q: Energie identisch mit nqs_sbp.py (−16.1695755 / −16.1695753, gleiche Samples).
  - Export 8×4 aus dem gemeinsamen Zustand: identisch in nqs_sbp.py.
  - Trainingsverlauf 5×5: identisch. Bei geradem L weicht er leicht ab, weil die Randklassen doppelt parametrisiert sind und minSR die Lösung minimaler Norm wählt. Harmlos.
  - Zwei Cluster 4×4 + 8×4 trainieren stabil.
- Geplantes Paar mit derselben Schalenstruktur (Suche: Faktor 1–3 pro Richtung, beide Schalen geschlossen): 10×5 AP 22+22 → 10×10 AP 44+44 (n = 0.88; freie Lücken 1.29 / 0.10). Große Variante: 14×7 AA 42+42 → 14×14 AP 84+84.
- 12.12., 11:13 UTC: Die 5090 wird verlängert (mit Nutzer abgesprochen; die Instanz ist günstig und eine neue aufzusetzen kostet Zeit). jobQ4.sh ersetzt jobQ3, dessen bash beendet wurde; remAN rechnete weiter. Ablauf: remAN → addT → j105_1010 (gemeinsam 10×5 + 10×10, 400 it vom d-Saat-Start) → g1010_A0 (10×10 einzeln). Chunks für 10×10: zuerst 512/2048, Rückfall auf 256/1024 und 128/512. Erwartetes Ende ~16:00 UTC, danach Abholen und Selbstzerstörung wie gehabt. Die 10×5-Referenz g105_A0 rechnet der Box (runjoint1.sh), fertig ~13:15 UTC.

**12.12., 13:10 UTC: Zweite QP-Serie ausgewertet (code/qp_fit1212b.py, Bezug g1212_A0c −109.1211(68), gleiches 200-it-Protokoll).** remN −110.9659(130), remAN −110.6679(134), addT −106.8660(134). Daraus Paare aus add + rem bei gleichem k:

| k | ef | \|g\| | 2E | Mittelpunkt (E₊−E₋)/2 |
|---|---|---|---|---|
| N (5π/12, 5π/12) | −0.361 | 0 | −0.008(20) | 1.841(7) |
| AN (π/4, 3π/4) | −0.380 | 1.41 | 0.710(20) | 1.902(8) |
| T (π/4, 7π/12) | −0.724 | 0.97 | 0.653(20) | 1.929(8) |

- Der Knoten hat keine Lücke. AN liegt fast auf der Fermifläche (ef ≈ mu0), also ist E_AN ≈ Δ_AN.
- BCS-Fit über alle 8 Punkte, mit 0.02 Systematik: **Δ0 = 0.534(17)**, Z = 0.52(10), mu0 = −0.361, μ = 1.895, χ² 18.4/4. Die Residuen kommen vor allem von addN/remN (+2.6σ/+2.0σ). Der alte Wert Δ0 = 0.65 gegen A0b war verzerrt.
- Mittelpunkte: N liegt 0.06–0.09 unter AN/T (statistisch 6–8σ, mit Systematik ~3σ). In BCS sind sie gleich. Ein Term c·ef erklärt das nicht (c = −0.13(6), χ² 13.1/3), weil N und AN fast dasselbe ef haben. Die Verschiebung hängt also an der Lage auf der Fermifläche (knotennah gegen antiknotennah), nicht an ξ. Deutung offen: Teilchen-Loch-asymmetrische Pseudolücke oder ein Trainingsartefakt.
- Δ0 = 0.53 t ≈ 250 meV ist deutlich größer als die experimentelle antiknotale Lücke von Hg1201 (~40–60 meV, aus dem Gedächtnis). Darum wird es nicht als SC-Lücke in c_d übernommen; c_d bleibt beim bisherigen Weg.

**12.12., 14:30 UTC: Joint j105_1010 fertig** (5090, 400 it, 11.6 s/it, 42579 Parameter, Fenster 11×11). Endauswertung mit neval 65536:
- 10×5: −39.5159(73), −0.79032 pro Platz, varE 3.24. Einzellauf g105_A0 (Box, gleiche Einstellungen): −39.4326(73), −0.78865 pro Platz, varE 3.19. **Joint liegt 0.083(10) tiefer**, kein Defizit durch die geteilten Parameter.
- 10×10: −77.4371(117), −0.77437 pro Platz, varE 8.09. Die Einzelreferenz g1010_A0 läuft seit 14:31 UTC.
- Deutung: Auf 10×5 kann der Joint-Zustand nicht mehr darstellen als der Einzelzustand, weil die Bildsumme jede Clusterparametrisierung erreicht. Der Vorsprung kommt also aus der Optimierung: Die 10×10-Daten regularisieren, oder der Einzellauf ist nach 400 it noch nicht konvergiert. Ein Seed-Effekt ist nicht ausgeschlossen.

**12.12. Paarfunktion des Joint-Zustands im k-Raum** (Skripte im Scratchpad: feff_joint.py = nqs_sbp_joint.py mit sow von f; feff_k.py, feff_fit.py, feff_cmp.py)
- f0 allein ist nicht BCS-artig: φ(k) streut stark zwischen symmetrieäquivalenten k und zeigt kein d-Wellen-Vorzeichen.
- Effektive Paarfunktion f_eff(r) = f0 + ⟨W·y↑y↓⟩, gemittelt über besetzte Paare, aus 4096 Samples (10×5) bzw. 2048 (10×10). Der mittlere Backflow ist 3–4× größer als f0. Seine Schwankung von Konfiguration zu Konfiguration ist nur ~15 % des Mittelwerts, der Zustand ist also nahe an einem projizierten BCS mit φ_eff.
- φ_eff ist symmetrisch (Streuung 8 %). In der Schale um die Fermifläche folgt das Vorzeichen dem von cos kx − cos ky bei 89 % der k-Punkte, die d-Welle ist sichtbar. Für die unbesetzten k kommt ein fast k-unabhängiger Anteil von ~0.6–0.8 hinzu, im Ortsraum ein Beitrag am Ort selbst.
- Der BCS-Fit mit Konstante bleibt schlecht (gewichteter Rest ~0.5): Die Phasen der tief besetzten k driften, Fermifläche und Band sind nicht eindeutig.
- **10×5 gegen 10×10 auf den 50 gemeinsamen k:** φ_eff stimmt bis auf 13 % überein (Faktor 1.01, keine Phase). Die effektive Paarfunktion ist also über die Größen hinweg konsistent, obwohl die Aufteilung zwischen f0 und Backflow beliebig ist.
- Im Ortsraum ist f_eff langreichweitig und oszilliert mit k_F: entlang x 2.05, 1.05, 0.43, 1.01, 0.77, 0.39. Für 20×10 braucht man deshalb Interpolation in k, Nullsetzen im Ortsraum reicht nicht.

**12.12., 15:27 UTC: g1010_A0 fertig** (nqs_sbp.py einzeln, 400 it): −77.1480(134), −0.77148 pro Platz, varE 10.38. **Joint 10×10 liegt 0.289(18) tiefer**, varE 8.09 gegen 10.38. Das gemeinsame Training hilft der Optimierung, beim großen Cluster mehr als beim kleinen (10×5: 0.083). Die 5090 wurde abgeholt (md5 ok) und hat sich um ~15:50 UTC selbst zerstört.

**12.12. Zentrierter Backflow (`--center` in nqs_sbp_joint.py):** Die Merkmale y↑ und y↓ werden vor dem Backflow pro Konfiguration über die besetzten Plätze zentriert. Damit kann kein konstanter Kanal mehr eine f0-artige mittlere Paarfunktion erzeugen, und die soll in f0 landen. Test c105: 10×5 einzeln auf der Box, gleiche Einstellungen wie g105_A0 (runcenter.sh). Prüfen: Energie gegen g105_A0 und |⟨Backflow⟩| gegen |f0|.

**12.12. Falten ohne Doppeltraining (data/nqs/joint/fold/runfold1.sh, i9):** g1010_A0, nur auf 10×10 trainiert, auf 10×5 gefaltet (Bildsumme = Teilmenge der k-Punkte) und ohne Training ausgewertet (16384 Samples): **−39.140(21)**, −0.7828 pro Platz, varE 5.77, R̂ 1.08. Zum Vergleich: direkt trainiert (g105_A0) −39.433, varE 3.19; Joint −39.516. Der gefaltete Einzelzustand liegt also 0.29 (0.6 %) über dem direkt trainierten, nie auf 10×5 trainiert. Das gemeinsame Training holt diesen Rückstand ganz auf.
- c105 (`--center`, Start mit d-Saat) ist instabil: it 100 −15.9, it 150 −33.4 gegen −39.2 bei g105_A0. Die Lernrate 0.02 ist vermutlich zu groß, und das Joint-Skript hat kein Rollback. Vorschlag: Start von g105_A0 mit ⟨Backflow⟩ in f0, kleinere Lernrate.

**12.12. Abend: f0 vom Backflow trennen, gescheitert, mit physikalischem Grund.**
- `--center` (Merkmale über die besetzten Plätze zentriert), Start g105_A0 mit dem weggefallenen Mittel in f0: E = −2.9 (c105s0). Dabei fallen auch die in δy linearen Kreuzterme weg.
- `--nomean` (nur W·ȳ↑ȳ↓ abgezogen, ⟨W·ȳ↑ȳ↓⟩ in f0, deckt 99.7 % des mittleren Backflows): E = **+1.5** (n105s0), also so schlecht wie ein unkorrelierter BCS-Zustand bei U = 8.
- Deutung: In g105_A0 ist f0 fast null (rms 6.5× kleiner als der Backflow). Die Paarfunktion ist im Wesentlichen W·ȳ↑(x)ȳ↓(x), mit konfigurationsabhängigem ȳ. Die Determinante enthält diesen Faktor in der Potenz N, als globaler Jastrow/Gutzwiller-artiger Faktor. Ersetzt man ihn durch den Mittelwert, geht die ganze Korrelation verloren. Die Aufteilung zwischen f0 und Backflow ist also **nicht** beliebig: Der „f0-artige“ Backflow trägt die Korrelation. Die früher notierte Aussage „Aufteilung beliebig“ gilt nur für den Mittelwert, nicht für die Schwankung.
- Faltung: Eine APBC-Richtung lässt sich nur um ungerade Faktoren falten (Twist π/2 hat keine (k, −k)-Paare; nqs_sbp.py prüft das). 12×12 → 6×6/12×6 geht also nicht; runfold2 und die Referenzen g66/g126 wurden abgebrochen.

**12.12. Plan nach 10×15 (vom Nutzer festgelegt): Prüfen, ob die Paarung vom Ansatz kommt, auf der ganzen 10×L-Reihe (10×5, 10×10, 10×15, ...).** Der Ansatz ist eine Paardeterminante (AGP) mit d-Saat und harter Translationsinvarianz, also zur Paarung voreingestellt. Streifen kann er nicht spontan ausbilden.
1. P_d(r) bei großem r messen (nqs_sbp.py --pairchunk): Plateau heißt ODLRO.
2. Gegenprobe mit Slater-Backflow ohne Paarung, gleicher Transformer: Energievergleich.
3. Streifen zulassen (ortsabhängige Tabellen oder gebrochener Start). Kommensurabel sind in x nur λ = 5 oder 10, in y je nach Ly λ = 5 (Ly = 5, 10, 15) oder 10 (Ly = 10).
Dazu klären, wie ρ_s(0) bestimmt wurde (Twist-Krümmung = Drude-Gewicht, unterscheidet Supraleiter und Metall nicht von selbst).

**12.12. Auffalten, Startwerte ohne Training (Box, rununfold1/runfine2):**
- g105_A0 (nur 10×5) → 10×10, mit Nullen aufgefüllt: −44.32(12), −0.443 pro Platz, unbrauchbar (Referenz −77.15/−77.44).
- Joint-10×10 → 10×15 APBC-x 66+66, mit Nullen: **−107.59(6)**, −0.7172 pro Platz, varE 38. Vorhersage (Schalenkorrektur α = 0.315): −0.7780 pro Platz = −116.7.
- Dasselbe mit `--pad edge` (|ry| = 6, 7 = Kopie von |ry| = 5): **+42.4**, katastrophal. Vermutung: Die lineare Attention summiert die zusätzlichen Gewichte auf, die Merkmale geraten aus ihrem gelernten Bereich. Nullen auffüllen bleibt der Standard.
- Feintraining f1015 (50 it, lr 0.005 → 0.001) läuft vom mit Nullen aufgefüllten Start.
- Strukturfaktoren N(q), S(q) für Joint-10×5/10×10, fh168_A0, g1212_A0b laufen auf dem i9 (data/nqs/stripes/runsq1.sh).

**12.12. GB10 (DGX Spark, vast, unterbrechbar, ~0.03 $/h) getestet:** aarch64, CUDA-13-Treiber, JAX 0.8.0 läuft mit jax[cuda13] (cuda12 übersetzt PTX nach). gpubench: FP32 12 TFLOPS, **FP64 0.086 TFLOPS** (Box 0.27), Bandbreite 238 GB/s (Box 202). 10×15-Training (ns 2048, Chunk 512/2048): **237 s/it** gegen 196 s/it auf der Box (Chunk 64). Kompilieren und Einlaufen dauern ~11 min (Box ~2 min), ein ARM-Kern unter Volllast. Für unseren Code nicht interessant. Die Instanz wurde einmal unterbrochen.

**13.12. t1015 fertig (Box, 200 it, lr 0.02 → 0.002):** −115.909(20), **−0.77273 pro Platz**, varE 12.28 (0.082 pro Platz), R_hat 1.13. Vorhersage aus der Joint-Kalibrierung −0.7780 verfehlt. Vergleich mit einheitlichen varE aus den Trainingsauswertungen (die geclippten Werte der sq-Läufe sind nicht vergleichbar): 10×5 joint −0.79032/0.065, 10×5 einzeln −0.78865/0.064, 10×10 joint −0.77437/0.081, 10×10 einzeln (400 it) −0.77148/0.104. Der Joint-Vorteil wächst mit der Größe (0.0017, 0.0029 pro Platz). Kalibriert man mit den einzeln trainierten Zuständen: α = 0.339, E_TL = −0.7712, Vorhersage für einzeln trainiertes 10×15 −0.7754; gemessen 0.003 darüber (200 statt 400 it). Schalenkorrektur weder widerlegt noch scharf bestätigt. Nutzer: nicht weiter trainieren.
- sq_t1015 (Box, 8192 Samples): S(q) max bei (π, π±0.2π) bzw. (π, π±0.07π), gleich im Fehler; qy = π liegt bei Ly = 15 nicht auf dem Gitter, die Verschiebung ist erzwungen. N(q) flach, kein Peak bei kleinem q. Ladungskorrelation nach ~2, Spin nach ~3 Plätzen abgeklungen. Keine Streifensignatur.
- Faltung t1015 → 10×5 (data/nqs/joint/fold/runfold3.sh) wartet auf die i9-Strukturfaktoren.

**13.12. ED-Benchmark bei Hg-Parametern (data/nqs/ed44):** Clustersuche (Scratchpad edchains.py, rechteckig ≤ 20 Plätze, n 0.82–0.92, geschlossene Schale mit t′, t″): 3×3 AP/AP 4+4 (→ 9×9, 15×3), **4×4 P/P 7+7 (n = 0.875, freie Lücke 2.20; t′, t″ heben die Entartung von t′ = 0 auf)**, 6×3 P/P 8+8 (1.9e9 Zustände), 5×4 AP/P 9+9 (zu groß). Neuer ED-Code `code/ed_lanczos_tt.py` (t, t′, t″, Twists, Hamiltonian wie nqs_sbp.py; geprüft gegen 4×4 5+4 t′ = 0 und U = 0).
- **ED 4×4 7+7 U = 8: E0 = −14.428966, E1 − E0 = 0.854.**
- **NQS p44n7_hg** (Box, d32/l4/h4, cy, dw 0.8, 500 it, 5.5 s/it): −14.4054(23), Fehler 0.0235 = 0.16 % = 0.0015 pro Platz, varE 0.174 (0.011 pro Platz), V-Score N·varE/E² = 0.013.
- Zum Vergleich V-Score der großen Cluster: 10×10 joint 0.135, 10×15 0.137, also zehnmal größer. Die Genauigkeit vom 4×4 überträgt sich nicht auf die großen Cluster.

**13.12. Faltung t1015 → 10×5** (auf der vast PRO 4000): −39.301(18), varE 4.44. Zwischen direkt trainiert (−39.433) und der Faltung des einzeln trainierten 10×10 (−39.140); joint 10×5 −39.516.

**13.12. Kette bei n = 0.889 (AP/AP), Start bei ED (data/nqs/ed33):** ED 3×3 4+4: E0 = −4.602082, Lücke 0.348. Gemeinsames Training 3×3 + 9×9 (j33_99, Protokoll wie j105_1010, aber ns 1024 pro Cluster wegen OOM im SR auf der 1070; ab it 320 auf der vast PRO 4000 fortgesetzt): 3×3 −4.5822(30) (0.43 % über ED, varE 0.593, V-Score 0.25); **9×9 −61.0165(134) = −0.75329 pro Platz, varE 10.59 (0.131 pro Platz), V-Score 0.23.** Zum Vergleich V-Score 10×10 joint 0.135, 12×12 g1212_A0b 0.121. Mit der Schalenkorrektur wäre der 9×9 etwa 0.010 pro Platz tiefer als der 12×12 (−0.758) zu erwarten, also ~−0.768; gemessen 0.015 darüber. Vermutung: Der 3×3 (neun Bilder pro Platz, extrem grobes k-Gitter) zwingt die gemeinsame Tabelle in einen Kompromiss, der den 9×9 verschlechtert, anders als 10×5/10×10 mit zwei Bildern. Weiter auf der PRO 4000 (job4k2.sh): t1212c (12×12 aus dem 9×9), t139 (13×9), t229 (22×9); Vergleich t1212c mit g1212_A0b zeigt, ob der schlechtere Start nach 200 it noch eine Rolle spielt.
- vast RTX PRO 4000 Blackwell: 554 GB/s, 10×15 61 s/it (Box 196), 12×12 55 s/it (5090 ~20 s/it bei ns 2048), Chunkgröße egal. Box aus.

**13.12. GPU-Vergleich (3080 Ti vast, 12 GB):** gpubench FP32 24,7 TFLOPS, 821 GB/s; 10×15 62 s/it (Chunk 64/128, Chunk 256 OOM) = PRO 4000 (22,8 TFLOPS, 554 GB/s, 61 s/it). Box 1070 Ti: 7,0 TFLOPS, 202 GB/s, 196 s/it. **Tempo folgt dem gemessenen FP32-matmul (±10 %), nicht der Bandbreite** (frühere Aussage korrigiert). vast-TFLOPS (1070 Ti 7,4, 3080 Ti 35, 4000 45, 5090 107) überschätzen Ampere/Blackwell um 1,4–2×. t229 von der 4000 auf die 3080 Ti verlegt (v3080/job3080.sh, Platzhalter t229.json auf der 4000).

**13.12. Strukturfaktoren (data/nqs/stripes/sq_*.out), alle mit neval-Auswertung:**

| Zustand | Cluster, n | S(q) Maximum | S_max/N | N(q) | Spin-Korrelation große d |
|---|---|---|---|---|---|
| j105 (joint) | 10×5, 0.88 | (π±0.2π, π±0.2π…) 1.46, Gitter erzwingt (Ly=5 ungerade) | – | flach, max 0.285 bei (π,π) | – |
| j1010 (joint) | 10×10, 0.88 | (π,π) 2.21(8), Nachbarn 1.96 | 0.022 | flach, max 0.277 | d=5: −0.006 |
| g1212_A0b | 12×12, 0.889 | (π,π) 2.97(12), Nachbarn 2.43 | 0.021 | flach, max 0.267 | d=6: +0.006 |
| t1015 | 10×15, 0.88 | (π, π±0.07π…), Gitter erzwingt | – | flach | – |
| fh168 | 16×8 PA, 0.844 | Plateau qx=0.625π…0.875π (1.66–1.71), (π,π) 1.60(5) | – | flach | – |

Keine Ladungsordnung (N(q) ohne Peak bei kleinem q, Korrelationsloch nur NN −0.026). Bei n≈0.88 kommensurabler AF-Peak, Korrelationslänge wenige Gitterplätze (S_max/N 10×10→12×12 etwa konstant 0.02, aber Korrelationen bei d≥3 ≲0.01 → kein belastbarer Ordnungsparameter). Bei 16×8 (x=0.156) flaches Plateau, (π,π) 2σ unter den Seiten (5,4)/(11,4) → schwacher Hinweis auf Inkommensurabilität δ≈3/16 (Yamada δ≈x), auf anisotropem Cluster, nicht signifikant.

**13.12. Kette ab 3×3-ED (j33_99 → größere Cluster), PRO 4000:** t1212c −105.807(28) = −0.7348/Site, V 0.30 (Einzeltraining g1212_A0b −0.7581, V 0.12); t139 −87.731(20) = −0.7498/Site, V 0.18. Beide nach 200 it noch fallend (t1212c it 100/150/200: −104.09/−105.46/−105.83; Abflachen durch lr-Decay). Die aus dem 9×9 (−0.7533, V 0.23) entfaltete Tabelle ist kein guter Start; die Kette ab ED liefert mit diesem Protokoll keine konkurrenzfähigen Zustände. t229 (22×9, 3080 Ti, ~118 s/it) bei it 100 abgebrochen (−146.37 = −0.739/Site, gleiches Bild), Daten in data/nqs/ed33/v3080, Instanz zerstört.

**13.12. 6×3-Sterntest (AP/AP, Stern (±π/2,±π/3) halb gefüllt bei 8+8) – ED (ed_lanczos_nb) gegen NQS (Box):**
ED E0: 8+8 −12.230499, 9+8 −9.844440, 8+7 −13.289630 → E_qp = 0.6635. NQS p63_hg/q63_98_K21/q63_87_K50: −12.0517(59)/−9.6649(67)/−13.0552(58) → E_qp = 0.692(7) (+0.028; Energien selbst +0.18…+0.23, 1.5 %).
E_qp(U=0) = 0 (Stern halb gefüllt) → 0.66 ist Ladeenergie des kleinen Clusters, nicht Δ_k. Sternmethode für v_Δ in dieser Form unbrauchbar (Ladeenergie ≫ Δ_k ~ 0.02–0.05, NQS-Fehler ~ Signal); zurückgestellt.
**Gegenprobe ohne Paarung:** nqs_sbp.py `--slater` (det Φ↑ · det Φ↓, Φ_im = e^{ik_m r_i}(1 + Σ_a y_ia B_ma), gleicher Transformer, Jastrow-Readout; `--slk` wählt offene Schale). U=0-Tests: 4×4 PBC 7+7 −29.83996(57) (frei −29.84), 6×3 AP/AP 8+8 mit --slk "2,0;5,1" −24.78471(62) (frei −24.78461).

**13.12. P_d(r) (ODLRO-Test, Plan 12.12 Punkt 1) auf den Strukturfaktor-Zuständen** (Box, 8192 Paar-Samples, data/nqs/stripes/pd_*.json; P̄_d aus NQS-G(r) mit code/pd_wick.py, bei r ≥ 4 ≤ 5e-4):
10×5 x r=4/5: 0.0022(9)/0.0018(9); 10×10 x r=4/5: 0.0083(9)/0.0063(11), y r=4/5: 0.0093(28)/0.0092(23); 12×12 x r=4/5/6: 0.0059(9)/0.0058(7)/0.0078(29), y r=5/6: 0.0048(13)/0.0053(6); 10×15 x r=4/5: 0.0060(9)/0.0064(9), y r=5/6/7: 0.0065(7)/0.0052(6)/0.0060(7); 16×8 (rh168_A0c, n 0.844) x r=5–8: 0.003–0.0045.
→ Flaches Plateau ab r≈4, isotrop, 12×12 ≈ 10×15 ≈ 0.0055 (|Δ| ≈ 0.075): ODLRO-Verhalten der NQS-Zustände. Ob vom Ansatz: Slater-Gegenprobe (läuft, vast 4080).
Slater-Gegenprobe Punkt 1 (vast 4080, gleiches Protokoll wie SBP-Referenzen): 4×4 PBC 7+7 s44n7_hg −14.3994(41) varE 0.554 (SBP −14.4054(23) 0.174, ED −14.4290); 6×3 AP/AP 8+8 s63_hg −12.0340(64) varE 1.241 (SBP −12.0517(59) 0.954, ED −12.2305). SBP leicht besser (ΔE 0.006/0.018, kleinere Varianz), kein großer Unterschied; 6×3 für beide schwer (1.5 %).

**14.12., 00:30: Slater-Gegenprobe Punkt 2, 10×10 AP-x 44+44 (n 0.88, geschlossene freie Schale), vast 4080, gleiches Protokoll (300 it, lr 0.02, decay 100, ns 2048), beide von Null** (data/nqs/slater/v):

| Zustand | E (neval 32768) | varE | P_d Plateau r=4,5 (x,y gemittelt) |
|---|---|---|---|
| Slater s1010, 300 it | −76.723(17) | 8.97 | **−0.0002(5)** |
| SBP b1010, 300 it | −76.196(20) | 12.12 | 0.0038(5) |
| SBP g1010_A0, 400 it (12.12.) | −77.148(13) | 10.38 | – |
| SBP j105_1010 joint (12.12.) | −77.437(12) | 8.09 | 0.0084(10) (pd_j1010) |

- Der Slater-Zustand hat **kein** Plateau: P_d(r≥4) ist mit 0 verträglich (Einzelwerte −0.0007…+0.0005, σ ≈ 0.001), NN-Bereich r=2 normal (0.023/0.028). Gleicher Transformer und gleicher Schätzer → das Plateau der SBP-Zustände ist **kein Artefakt von Backflow oder Messung**; es kommt mit der Paarfunktion.
- Gleiches Protokoll: Slater optimiert schneller (bei 300 it 0.53 tiefer als b1010, SBP aber noch deutlich fallend). Gegen die besser konvergierten SBP-Zustände liegt Slater 0.43 (g1010_A0) bzw. 0.71 (joint) höher, d. h. 0.004–0.007 t pro Platz. Das ist die Größenordnung typischer d-Wellen-Kondensationsenergien in VMC (aus dem Gedächtnis ~0.002–0.01 t/Platz).
- Innerhalb SBP wächst das Plateau mit besserer Energie (b1010 0.0038 bei −76.20 → j1010 0.0084 bei −77.44).
- Offen: Slater bei it 300 noch fallend (it 200 → 300: −0.30). s1010c (+200 it, lr 0.005) läuft als Konvergenztest; erst wenn Slater deutlich über −77.15 bleibt, ist das variationelle Argument belastbar.
- **Bedeutung:** Bisher sprechen die Daten dafür, dass der ODLRO-Zustand bei Hg-Parametern und n = 0.88 variationell bevorzugt ist (ΔE ≈ 0.005 t/Platz), und nicht nur vom Ansatz erzwungen. Für T_c heißt das: ρ_s(0) aus SBP beschreibt einen supraleitenden Grundzustand, keinen Artefakt-Zustand. Vorbehalt: Ein Normalzustand mit stärkeren AF/Streifen-Korrelationen, den keiner der beiden Ansätze gut darstellt, ist nicht ausgeschlossen. Eine Energiedifferenz von 0.5 % erlaubt keine Aussage über die Größe von Δ oder ρ_s, nur über die Existenz.

**14.12., 06:00: Slater-Gegenprobe abgeschlossen (12×12 und Konvergenztest 10×10), vast 4080.**

| Cluster | Slater | SBP (Paar-Ansatz) | ΔE pro Platz | P_d Plateau Slater | P_d Plateau SBP |
|---|---|---|---|---|---|
| 10×10 AP-x 44+44 | s1010c (300+200 it) −76.829(16), varE 7.59 | g1010_A0 −77.148(13), varE 10.38; joint −77.437(12), varE 8.09 | 0.0032 / 0.0061 | −0.0002(5) (s1010) | 0.0084(10) (j1010) |
| 12×12 AP/AP 64+64 | s1212 (500 it, ns 2048) −107.465(21), varE 12.97 | g1212_A0 (500 it, ns 4096) −109.013(14); A0b −109.169(13), varE 10.0 | 0.0108 / 0.0118 | 0.0005(3) (r=4–6, x,y) | 0.0055 |

- s1010c: Slater fällt mit 200 weiteren it (lr 0.005) nur noch um 0.11 → praktisch konvergiert, bleibt 0.32 über g1010_A0 und 0.61 über dem joint-Zustand. Auffällig: Slater-Varianz 7.6 kleiner als g1010_A0 (10.4), nahe joint (8.1). Energie und Varianz verschiedener Ansatzfamilien lassen sich nicht gemeinsam extrapolieren; die kleine Varianz deutet auf einen gut dargestellten Konkurrenz-Zustand (Normalzustand mit AF-Korrelationen) knapp oberhalb.
- 12×12: Slater bei gleicher Iterationszahl deutlich zurück (it 300: −106.94 gegen g1212_A0 −108.48; it 500: −107.45 gegen −109.03), am Ende noch fallend (~0.4/100 it); Vorbehalt ns 2048 statt 4096. Der Abstand von 1.6–1.7 (0.011 t/Platz) ist zu groß, um nur aus der Optimierung zu stammen.
- P_d 12×12 Slater: r=4,5,6 in x und y 0.0002…0.0008, einzeln je ±0.0008, Mittel 0.0005(3), d. h. ≥ 10× unter dem SBP-Plateau, im Rahmen des unkorrelierten Anteils P̄_d (≤5e-4).

**Gesamtbewertung Gegenprobe:**
1. Das ODLRO-Plateau ist kein Mess- oder Backflow-Artefakt: Derselbe Transformer ohne Paarfunktion liefert auf beiden Clustern kein Plateau.
2. Der Paar-Zustand ist auf allen vier Clustern variationell tiefer (4×4 0.0004, 6×3 0.001, 10×10 0.003–0.006, 12×12 0.011 t/Platz); der Vorsprung wächst mit der Clustergröße. Das spricht für eine echte Kondensationsenergie im thermodynamischen Limes und gegen einen Effekt der kleinen Cluster.
3. Damit ist ein d-Wellen-supraleitender Grundzustand für die Hg-Parameter (U=8, t′=−0.19, t″=0.18) bei n ≈ 0.88 im Rahmen dieser Ansätze bevorzugt. Für die T_c-Kette heißt das: ρ_s(0) aus SBP ist die Steifigkeit eines echten SC-Zustands, die Kette steht auf diesem Glied.
4. Grenzen: (a) variationell, kein Beweis — ein Streifen- oder AF-Zustand, den beide Ansätze schlecht darstellen, kann tiefer liegen; die kleine Slater-Varianz auf 10×10 zeigt, dass ein Konkurrent nahe liegt. (b) Der Ansatz kann die Größe des Plateaus (und damit ρ_s) überschätzen; die Gegenprobe prüft die Existenz, nicht den Betrag. (c) ΔE ~ 0.003–0.01 t/Platz ist etwa das 1–3-fache der Kondensationsenergien aus der Literatur (aus dem Gedächtnis); der Anstieg mit L muss bei 16×8 oder größer bestätigt werden.

**14.12., 07:00: Gutachten Struktur → T_c** (Review-Agent, notes/review_struktur_tc.md, Abb. notes/abb/review/). Widerspricht der Gesamtbewertung der Gegenprobe oben in Punkt 3: Die Energieabstände Slater–SBP (3–11 milli-t/Platz) liegen beim 10–50-fachen einer plausiblen Kondensationsenergie und messen eher die Ausdruckskraft der Ansätze. Den Paarprodukt-Bias schließt die Gegenprobe nicht aus: b1010 zeigt ein Plateau, obwohl er über dem Slater-Zustand liegt. Weitere Kernpunkte: Engpass ist ρ, nicht c; die Negativkontrolle t′=0 gibt mit derselben Kette ebenfalls 130–210 K; das Plateau Δ ≈ 0.037 liegt über den Literaturwerten im Limes (≈ 0.02). Empfehlungen dort, Abschnitt 5.

**14.12., Lesart der Gegenprobe (mit Nutzer abgestimmt, ersetzt Punkte 2–3 der Gesamtbewertung vom 14.12., 06:00):** Unser Ansatz zeigt ODLRO, und unter den getesteten Familien (SBP, Slater) ist der ODLRO-Zustand der tiefere. Ob er der Grundzustand ist, wissen wir nicht; er liegt energetisch nahe dran (Varianzabschätzung ~1 %, ~10 milli-t/Platz über der exakten Energie). In diesem Fenster liegen nach Literatur homogen-supraleitende und gestreifte Zustände wenige milli-t auseinander. Die Energieabstände Slater–SBP (3–12 milli-t/Platz) messen die Ausdruckskraft der Ansätze, nicht die Kondensationsenergie (< 1 milli-t). Rahmung des Projekts (Entscheidung 14.12.): Tutorial, Material ist supraleitend → ρ_s = D als Annahme.
Ergänzung: P_d am 12×6-Hg-ρ-Zustand th126_A0c_cy2 (i9, data/nqs/review_calc/pd_th126.out): kein Plateau ((4,0) −0.0009(6), (6,0) 0.0020(10), (6,3) 0.0005(4)), bei ρ = 0.146 (f = 0.48) → ρ hängt nicht am Plateau (Gutachten 2.2 bestätigt).

**14.12., Korrektur zur 12×12-Gegenprobe:** g1212_A0 startete nicht von Null, sondern vom besten von drei Starts (job1212.sh, M1: g1212_trf = fh168_A0 auf 12×12 übertragen inkl. Paarfunktion, E(it 0) −72.2 gegen +198.8 für die frische Saat) und mit ns 4096; s1212 von Null mit ns 2048. Der 12×12-Abstand von 0.012 t/Platz ist deshalb **nicht** fair. Faire Vergleiche (beide von Null, gleiches ns): 4×4 0.0004, 6×3 0.0010, 10×10 0.0032 t/Platz (SBP g1010_A0 kreuzt Slater erst bei it ≈ 320 und fällt am Ende noch; Slater ab it ≈ 80 auf Plateau, s1010c +200 it nur −0.0011/Platz). Trend mit der Größe vorhanden, aber flacher als zuvor notiert. Abbildungen: notes/abb/slater/train1010.png, train1212.png.
**14.12., Präzisierung (mit Nutzer):** Die Korrektur oben war zu stark. Bei it 500 sind SBP g1212_A0 und Slater s1212 ähnlich weit konvergiert (Abfall it 400→500: 0.0027 bzw. 0.0026 t/Platz); der Startpunkt zählt dann nur über einen möglichen Becken-Effekt, Größenordnung ≤ 0.003 t/Platz (vgl. joint gegen einzeln auf 10×10). Abstand 12×12 damit ≈ 0.008–0.011 t/Platz, Trend mit der Größe (4×4 0.0004, 6×3 0.001, 10×10 0.003, 12×12 ~0.01) bleibt. Symmetrische Ergänzung geplant: s1212 +200 it lr 0.005 (wie g1212_A0b).

**14.12. Erweitertes Hubbard-Modell `--V` (nqs_sbp.py, ed_lanczos_nb.py):** Σ_<ij> V n_i n_j auf den Schalen (1,0)/(1,1)/(2,0)/(2,1), gleiche Bindungskonvention wie die Hüpfterme. Operator gegen ED (NetKet-exakt vs. numba-ED) auf 4×4 3+3 und 3×3 4+4 mit Twist: Abweichung ≤ 4e-13. Ansatztest (i9, data/nqs/review_calc/v44_*, 500 it, gleiches Protokoll) mit dem ab initio Satz Schmid 2023 (U/t 7.35, t′ −0.20, t″ 0.08, V1–3 = 1.84/1.10/0.83), 4×4 PBC 5+5: mit V 26.0583(33) gegen ED 26.040931 (0.0011/Platz, varE 0.18); ohne V −17.0616(33) gegen −17.089666 (0.0018/Platz, varE 0.24). Der Ansatz kommt mit V_n mindestens so gut zurecht.
**14.12. Transversale Antwort (Idee 6 des Gutachtens) bei T = 0 nicht trennscharf:** freie Fermionen (Hg-Dispersion, notes/abb/review/calc/transverse_*.py): bei q = 2π/L behält ein Metall auf 12×6 57 %, auf 24×24 48 % seines Drude-Gewichts als transversale „Steifigkeit“; erst bei L ≳ 48 oder T > Niveauabstand verschwindet sie. d-Wellen-BdG auf 12×6 liegt im selben Bereich (52 %). → `--mod T` trennt auf unseren Clustern nicht zwischen Metall und Supraleiter.
**14.12. Modellpunkt m_hg (3080 Ti, 12×6 APBC-x 30+30, Kaltstart im Twist A = 0.05, 500 it):** ρ = 0.1235(36) gegen 0.1212(26) aus der langen Kette (tx126, ~1100 it); E −61.363(13) gegen −61.589(8) (0.003/Platz höher). 500 it reichen für ρ.

**14.12. Exakte Steifigkeit mit V_n (ED, 4×4 PBC 5+5, ab initio Satz Schmid 2023: t′ −0.20, t″ 0.08; code/ed_lanczos_tt.py mit V-Option, data/ed/vflux/out.jsonl; Punkte teils auf den vast-Instanzen per nice auf der CPU gerechnet, GPU-Jobs unverändert schnell):** ρ aus E(A), Sekanten bei A = 0.025/0.05/0.1 innerhalb 0.3 %:
U 7.35 + V_n (1.84/1.10/0.83): 0.1448; ohne V_n: U 7.35 0.1396, 6.35 0.1455, 5.35 0.1521, 4.35 0.1592.
→ V_n erhöht ρ um ~4 % und wirkt wie U* ≈ U − 0.9 (Bild nach Schüler et al. 2013); dρ/dU ≈ −4 %/t auf 4×4. Vorbehalt kleiner Cluster mit großer Schalenlücke (0.88); 12×6-Punkte m_ai0/m_aiV (Box) und U-Scan m_u6/m_u10 (3080 Ti) folgen.

**14.12. 8×8-Gegenprobe (vast RTX 3080, data/nqs/slater88/v) und Symmetriesektoren (data/nqs/sym88, Box):** 8×8 AP/AP 28+28 (n 0.875, Schalenlücke 0.25), beide von Null, 800 it, ns 2048: SBP b88 −50.6995(127), varE 4.83; Slater s88 −49.385(11), varE 3.84 → ΔE = 0.021 t/Platz (Slater ab it ≈ 300 auf Plateau). Kein monotoner Größentrend: 4×4 0.0004, 6×3 0.001, 8×8 0.021, 10×10 0.003, 12×12 ~0.01 t/Platz; große Abstände auf den C4-symmetrischen AP/AP-Clustern.
Symmetrie (--symdump, nqs_sym_ana.py; in der uniformen Eichung ist bei AP/AP nur die Diagonalspiegelung Md exakte Symmetrie): Slater ⟨Md⟩ = +0.998(1), ⟨F⟩ = +0.997(2); SBP ⟨Md⟩ = +0.48(2) (≈ 74 % gerade, 26 % ungerade), ⟨F⟩ = +0.974(5).
Neue Option `--mdproj ±1` (nqs_sbp.py, Projektion ψ(x) ± σ(x) ψ(Md x)): SBP b88 E₊ = −50.790(24), varE 4.34; E₋ = −50.371(28), varE 6.18; Kontrolle 0.74 E₊ + 0.26 E₋ = −50.68 ≈ −50.700 ✓. → Der tiefere Sektor ist der gerade, derselbe wie beim Slater-Zustand. Der Abstand SBP–Slater (projiziert 1.41 = 0.022 t/Platz) ist damit kein Symmetrieeffekt, sondern Ausdruckskraft (bzw. Slater hängt fest). Die Projektion senkt die SBP-Energie um 0.09 (0.0014/Platz) und die Varianz von 4.8 auf 4.3 (vgl. Rende/Viteritti: Symmetrieprojektion fester Teil des Protokolls).
**14.12. Warum der Abstand Slater–SBP clusterabhängig ist (Indiz):** Slater ist pro Platz auf 8×8 und 10×10 fast gleich (−0.7716 / −0.7683), SBP gewinnt auf 8×8 viel mehr (−0.7922 / −0.7715). Freie Niveaus innerhalb ±0.3 t um E_F pro Platz: 10×10 AP-x 0.08 (Schalen 4/4), 12×12 AP/AP 0.19 (8/8), 8×8 AP/AP 0.19 (8/4); ΔE 0.003 / ~0.010 / 0.021. → Lesart: Der Abstand misst vor allem den Paarungsgewinn durch kohärente Paarstreuung in die Schalen nahe E_F (vom Paarprodukt direkt, von Slater-Jastrow kaum darstellbar); auf kleinen, hoch entarteten Clustern stark überhöht, im Limes → Kondensationsenergie. Energieabstände zwischen Ansätzen auf endlichen Clustern sind daher keine Kondensationsenergien (Tutorial-Punkt).

**14.12. 12×12 Nachtraining Slater (s1212c, +200 it lr 0.005, wie SBP g1212_A0b):** E = −107.516(19), varE 10.9 (vorher −107.465). SBP A0b −109.169(13), varE 10.0. Abstand nach gleichem Nachtraining 1.653 = 0.0115 t/Platz (vorher 0.0108); SBP gewinnt beim Nachtraining 0.0011, Slater 0.0004 t/Platz. → 12×12-Abstand ist kein Konvergenzartefakt, Trend 8×8/12×12 (Schalen) bleibt.

**14.12. Ansatzunabhängigkeit von ρ und Spinprojektion (Box, 12×6 PBC 31+31, A = 0.05):** Slater s126 ρ = 0.1453(38) (E −58.279, 0.0011 t/Platz über SBP), SBP th126 ρ = 0.1461(28), SBP spinprojiziert ρ = 0.1455(38) (E −58.377, Gewinn 0.0002 t/Platz). → ρ hängt weder vom Paaransatz noch von der Spinprojektion ab. Passt zu „ρ entkoppelt von Paarung“ (th126 ohne Plateau): ρ misst das Drude-Gewicht D, die Annahme ρ_s = D trägt das Tutorial (Realmaterial supraleitend).
**14.12. Modellsensitivität 12×6 APBC-x 30+30 (vast 3080 Ti, je 500 it kalt, A = 0.05):** ρ: Hg (U 8, t″ 0.18) 0.1235(36); t″ 0.08 0.1033(32) (−16 %); t′ = t″ = 0 0.1027(33) (−17 %); U 6 0.1564(27) (+27 %); U 10 0.1022(38) (−17 %). → dρ/dU ≈ −0.0136/t ≈ −11 %/t (ED 4×4 nur −4 %/t). Folgen für T_c ∝ ρ: U/t-Unsicherheit (8 vs 7.35 vs 8.6) ±~10 %, t″ (0.18 vs 0.08 Schmid) −16 %. V_n wirkt wie U* ≈ U − 0.9 (ED) → hier grob +10 %. Größter Modellhebel ist U und t″, nicht c.
P_d (pd_m_*, Plateau r = 4…6 in x): Hg 0.0024/0.0022/−0.0015(20) kein klares Plateau; t″ 0.08 ~0.0014; U 6 ~0; U 10 ~0.0005–0.0014; **t′ = 0 deutlich: 0.0085/0.0075/0.0062(9)**. Achtung: 500 it kalt reicht für ρ (m_hg vs lange Kette), für P_d nicht geprüft. Dass t′ = 0 am stärksten paart, widerspricht DMRG/AFQMC (t′ = 0: Streifen, kein SC; aus dem Gedächtnis) und ist vermutlich Folge des translationsinvarianten Ansatzes (Streifen unterdrückt → uniforme d-Welle bevorzugt). Für das Tutorial unschädlich, da P_d nicht in T_c eingeht; als Grenze der Methode notieren (Negativkontrolle t′ = 0 nicht reproduzierbar mit diesem Ansatz).
**14.12. 14×14-Startenergie SBP-Transfer (g1212b → 14×14 87+87):** E = +66.7(4), varE 1195, deutlich schlechter als Slater-Transfer (−104.9, varE 303). SBP-Transfer auf 14×14 ist kein guter Start (Füllungsänderung 64→87 Paare); falls 14×14 je kommt: Slater-Start bzw. längeres SBP-Training einplanen.

**15.12. V_n und Paarung 10×10 (Schmid-Satz U 7.35, t′ −0.20, t″ 0.08, APBC-x 44+44, je 500 it ab j1010, vast 3080 Ti / RTX 3080):** a10_0 (ohne V) E −77.383, varE 6.7; a10_V (V 1.84/1.10/0.83) E 490.87, varE 6.3. P_d Fernbereich r = 4…5: ohne V x 0.0105/0.0107, y 0.0068/0.0083; mit V x 0.0040/0.0043, y 0.0039/0.0043. → V_n halbiert etwa das Plateau, Paarkorrelation bleibt endlich. ρ mit V auf 12×6 folgt (m_aiV, Box).
**15.12. cRPA begonnen (hg1201/crpa/):** conda env `crpa` (QE 6.6, Wannier90 3.1, OpenMPI), RESPACK 20240804 selbst gebaut (hg1201/crpa/respack). RESPACK-Wannier Hg1201 (8×8×4, 110 Bänder, Fenster B relativ zu E_F 10.3437): t 0.4603 eV, t′/t −0.194, t″/t 0.184 = Wannier90 (0.461/−0.190/0.181). Validierung am La₂CuO₄-Beispiel von RESPACK läuft (lco_test), danach Hg cRPA auf dem i9 (run_i9.sh, Ecut_for_eps 3 Ry). RESPACK hat keinen GPU-Code. OPENBLAS_NUM_THREADS=1 setzen (sonst Warnflut/Hänger mit OpenMP).
**15.12. cRPA-Validierung La₂CuO₄ (RESPACK-Beispiel, 6×6×6, 65 Bänder, Ecut_for_eps 3 Ry; hg1201/crpa/lco_test, Auslesen mit hg1201/crpa/uvread.py):** t 0.471 eV, t′/t −0.068 (unsere PBE-Kette −0.059), U = W(0) = 3.89 eV (U/t 8.3, nackt 13.3 eV), V₁ 0.64, V₂ 0.36, V₃ 0.32, V₄ 0.27 eV. Größenordnung passt zu publizierten Einband-cRPA-Werten für La₂CuO₄ (U ≈ 3–4 eV, aus dem Gedächtnis). Laufzeit chiqw ~2 h 15 min auf 12 MPI. Hg1201-cRPA läuft auf dem i9 (run_i9b.sh, 16 MPI; i9 hat nur 16 MPI-Slots).
**15.12. Eigenes cRPA Hg1201 (RESPACK, PBE, 8×8×4, 110 Bänder, Ecut_for_eps 3 Ry, Fenster B; hg1201/crpa/hg_k8 = chiqw, wtest_0.6 = Wannier + Integrale):** Erster Lauf mit Start-Gauß 0.2 bohr lieferte ein schlecht lokalisiertes Orbital (Spread 125 statt 15.4 bohr², nacktes U nur 5.5 eV) → Startbreite 0.6 bohr: Spread 15.40 bohr² = Wannier90 (4.29 Å²). Abschirmung (dir-eps) hängt nur vom Unterraum ab (Ω_I identisch) und wurde weiterverwendet. Achtung: RESPACK folgt dem Symlink dir-eps und hat die neuen Integrale nach hg_k8/dir-intW/J geschrieben (alte, falsche überschrieben), Kopie in wtest_0.6.
Ergebnis (eV / in t = 0.4603): U 4.05 / **8.80** (nackt 13.47); V₁ 0.652 / **1.42**; V₂ 0.394 / **0.86**; V₃ 0.310 / **0.67**; V₄ 0.259 / **0.56**; J(1,0) 0.045 eV. Hopping t′/t −0.194, t″/t 0.184. Vergleich: MACE 1 Band (Ohgoe 2020) U 3.85, V₁–V₄ 0.83/0.46/0.32/0.27 eV; cGW-SIC U 4.37 eV; Schmid (AB-Orbital) U 4.00, V 1.00/0.60/0.45 eV. Unsere eV-Werte liegen nah an MACE 1 Band, V₁ etwas kleiner. Konvergenz (Ecut_for_eps, Bänderzahl, k) noch offen; mehr Abschirmung senkt U und V typischerweise.
**15.12. V_n-Effekt auf ρ, Schmid-Satz 12×6 APBC-x 30+30 (Box, 500 it kalt, A = 0.05):** m_ai0 (ohne V) ρ = 0.1105(32); m_aiV (V 1.84/1.10/0.83) ρ = 0.1317(28) → **V_n hebt ρ um +19 %** (ED 4×4: +4 %). P_d r = 4…6 in x: ohne V 0.0037/0.0012/0.0002, mit V 0.0019/0.0005/0.0001 (kein Plateau in beiden, wie Hg-Punkt auf 12×6). Gestartet: m_ownV (eigene cRPA-Parameter U 8.8, t′ −0.194, t″ 0.184, V 1.42/0.86/0.67/0.56) und m_own0 (ohne V) auf der Box (runown_box.sh); cRPA-Konvergenz auf dem i9 (hg1201/crpa/conv.sh: 150 Bänder; Ecut_for_eps 4 Ry).
**15.12. Spektralgewicht gegen Experiment (Summenregel, Comanac et al., Nat. Phys. 4, 287 (2008), arXiv:0712.2392, Fig. 3 selbst abgelesen):** K_band unseres Modells (freies Band, Σ n_k ∂²ε/∂k_x², 12×6 Hg) = 0.957 t = 0.44 eV (Comanac: ≈ 0.4 eV ✓); in ρ-Einheiten K_band/4 = 0.239 t. Modell: kin_x (nur NN-Anteil, = K(∞)-Näherung inkl. Hubbard-Band) / frei: 0.72 (U 8), 0.82 (U 6), 0.66 (U 10), Schmid ohne/mit V 0.75/0.81; **D/K_band = ρ/0.239 ≈ 0.46 (TDL 0.11) – 0.52 (12×6)**. Experiment (in Einheiten K_band): K(0.8 eV) bei x ≈ 0.15 (LSCO u. a., Fig. 3) **0.25–0.30**; Hg1201 Drude 300 K 0.27, suprafluid 0.17–0.19; DMFT (U = 0.85 U_c2 ≈ 3.7 eV, x = 0.13) K(0.8 eV) 0.33. → Schon das kohärente D des Modells allein ist ~1.7× größer als das gesamte gemessene Spektralgewicht unter 0.8 eV (Drude + MIR). Der Faktor ρ/J sitzt also im niederenergetischen Gewicht, unabhängig von Drude-Lorentz-Zerlegung und Temperatur. K(∞) des Modells ist nicht direkt mit Messungen vergleichbar (enthält Hubbard-Band bei ω ~ U).
**15.12. t′=0-Kontrolle auf streifenkommensurablem 16×8 (P-x/AP-y, δ = 1/8, 56+56, U 8, t″ 0, Start fh168_A0, 500 it, 2× vast RTX 3090; data/nqs/s168/v0 = Instanz ssh9 (c2), v2 = ssh3 (c0); Instanzen nach 70/30 it getauscht):**

| | c0 (t′ = 0) | c2 (t′ = −0.2) |
|---|---|---|
| E/Platz, varE, V | −0.75286(11), 6.24, 0.008 | −0.7385, 9.1 |
| S(q)-Maximum | (π±π/8, π) 3.22(7) > (π,π) 2.58 → Spinperiode 16 (gefüllte Streifen λ=8) | (π±π/4, π) 4.75(17) > (π,π) 2.07 → Spinperiode 8 (halbgefüllte Streifen λ=4) |
| N(q) | glatt, kein Ladungspeak | glatt, kein Ladungspeak |
| P_d x, r = 4…8 | 0.0065–0.0078 | 0.0031–0.0048 |
| ρ (A = 0.05, 150 it Nachlauf) | 0.0838(31) | 0.0657(33) |
| D_frei | 0.205 | 0.213 |
| ρ/D_frei | 0.41 | 0.31 |

Lesart: Die Spinperioden treffen die Literatur (t′=0 gefüllte λ=8, t′≈−0.2 halbgefüllte λ≈4) für beide Modelle; Ladungsmodulation bildet der Ansatz nicht aus; Paarung bei t′=0 stärker als bei t′=−0.2 (gegen den Konsens) → Negativkontrolle in der Paarung nicht bestanden, im Spinsektor bestanden. ρ/D_frei auf 16×8 (Messrichtung x = Modulationsrichtung) 0.31–0.41, Hg 16×8 (fh168, ρ_x 0.077/D_frei 0.249) ebenfalls 0.31; 12×6 überall ~0.5. Experiment 0.2–0.3. → Die Überschätzung von ρ hängt stark an der Geometrie (Streifenkorrelationen möglich oder nicht); ρ_y (entlang der Streifen) fehlt.
Varbench 16×16 PBC (square_256_P_112_8): VAFQMC −0.7587 (V 0.001), FN-Streifen −0.7544, FN-BCS −0.7499, VMC-Streifen −0.7489 (V 0.010), VMC-BCS −0.7439 (V 0.018). 16×16 g1616 ab c0-Übertrag (Start +73, Kaltstart +276): lr 0.02 instabil → ab it 130 lr 0.01; it 220 −189.37 (−0.7397); 5090 35.7 s/it, ab it 220 auf 3090 (ssh9:22341) fortgesetzt.
**15.12. GPU-Vergleich 16×16 (g1616, identischer Lauf, ns 2048, chunk 128/512):** 5090 (500 W, vast 0.51 $/h) 35.7 s/it; 3090 (350 W, 0.11 $/h) 92.2 s/it → Faktor 2.6 (FP32-matmul 60.2/24.7 = 2.4); Kosten/it 3090 0.28 ct gegen 5090 0.51 ct. 16×8 t′=0: 3090 18.2 s/it (225-W-3090 21.4), t′=−0.2 28.6/33.4 → 16×8→16×16 Faktor ~4.8. Günstige 5090 auf vast: zwei von drei mit unbrauchbarem PyPI-Download (21/66 kB/s), Upload ok → Wheelhouse-Offline-Setup vorbereiten.
**15.12. cRPA-Konvergenz Hg1201 (i9, conv.sh):** Bänder 110 → 150 (Ecut 3): U 4.05 → 4.03 eV, V₁–V₄ 0.649/0.393/0.309/0.257 → Bänder konvergiert (< 1 %). Ecut_for_eps 3 → 4 Ry (110 Bänder): U 4.05 → **3.59 eV (7.79 t)**, V₁ 0.652 → 0.613 (1.33 t), V₂ 0.386, V₃ 0.301, V₄ 0.265 → **U in Ecut nicht konvergiert (−11 %)**, V_n kaum betroffen. Laufzeit chiqw Ecut 4 nur 4.0 h (Ecut 3: 3.5 h). Gestartet conv2.sh: Ecut 6 und 5 mit 150 Bändern (je ~6–8 h) → Extrapolation in Ecut.
**15.12. Eigenes cRPA-Modell 12×6 (Box, APBC-x 30+30, 500 it, A = 0.05; U 8.8, t′ −0.194, t″ 0.184):** m_ownV (V 1.42/0.86/0.67/0.56) **ρ = 0.1256(35)**, E 339.19, varE 4.84; m_own0 (ohne V) **ρ = 0.1152(37)**, varE 6.36 → V_n +9 % (Schmid-Satz +19 %). Vergleich m_hg (U 8, Literatur-Hopping) 0.1235. P_d r = 5,6 im Rauschen (wie alle 12×6). Nachlauf m_ownV78 mit Ecut-4-Werten (U 7.79, V 1.33/0.84/0.65/0.58) auf der Box gestartet 15.12. ~19:45 (~5.5 h).
**16.12. m_ownV78 (12×6, eigenes cRPA Ecut 4: U 7.79, V 1.33/0.84/0.65/0.58):** **ρ = 0.1393(33)**, varE 4.53; P_d r = 5,6 im Rauschen. Gegen m_ownV (U 8.8, Ecut 3) 0.1256 → ρ steigt um 11 % bei −1 t in U (dρ/dU ≈ −0.014 pro t). Box danach aus.
**16.12. Literatur VAFQMC (nur Abstracts + Teile Volltext gelesen):** Sorella, arXiv:2101.07045 (PRB 2022?): VAFQMC bei U = 8, Hauptcluster 16×16; Streifen bei 1/8 (Spin- und Translationssymmetrie gebrochen, gefüllt), d-Wellen-SC nur bei gebrochener U(1) um δ ≈ 0.2; Kosten: ~3·10⁵ Samples pro Optimierungsschritt, Vorzeichen ≈ 0.3, Supercomputer (Marconi, HOKUSAI), ∝ Ns³ pro HS-Schritt. Shang & Yang, arXiv:2611.16430 (Nov 2026, MR-nVAFQMC, 16×4 bis 32×32, U = 8): t′ = 0 gefüllte Streifen λ_c 8 / λ_s 16; t′ = −0.2 halbgefüllte Wände λ_c 4 / λ_s 8 mit > 5× stärkerer lokaler NN-d-Paarung; Paarkorrelation ab einer Streifenperiode nicht aufgelöst, keine 2D-ODLRO bis 32×32 („schwache SC nicht ausgeschlossen“). Keine der Arbeiten bestimmt eine Steifigkeit/Drude-Gewicht. Unsere 16×8-Spinperioden (16 / 8) stimmen mit Shang & Yang überein; deren Ladungsordnung und t′-Trend der Paarung sehen wir nicht (wir messen P_d auf langen Abständen, sie lokal).
**16.12. cRPA Ecut-Konvergenz abgeschlossen (conv2.sh, 150 Bänder):** U(Ecut_for_eps 3/4/5/6 Ry) = 4.03 / 3.59 (110 B.) / 3.25 / 3.04 eV; V₁ 0.649/0.613/0.610/0.618, V₂ 0.393/0.386/0.386/0.389, V₃ 0.309/0.301/0.301/0.303, V₄ 0.257/0.265/0.262/0.263 → **V_n konvergiert (ab Ecut 4 < 2 %), U nicht.** Extrapolation U gegen Ecut^(−3/2) (Punkte 4–6, Residuen < 0.005): U∞ = 2.38 eV = **5.2 t**; gegen 1/Ecut: 1.93 eV = 4.2 t → **U∞ ≈ 1.9–2.4 eV = 4.2–5.2 t** (vorher Ecut 3: 8.8 t). Laufzeit chiqw Ecut 5/6: 5.6/7.3 h. Lesart: Ecut 3 lag zufällig bei MACE (3.85 eV); konvergiertes einfaches 1-Band-cRPA liegt deutlich darunter, wie (aus dem Gedächtnis) aus der Literatur bekannt (einfaches cRPA überschirmt im 1-Band-Modell; MACE korrigiert u. a. dies). Für das Tutorial: U ist das schwächste Glied; einfaches cRPA 4–5 t, MACE ~8.4 t, Wahl U = 8 stützt sich auf MACE. ρ bei U ≈ 5 wäre größer (U 6: 0.156 auf 12×6) → Überschätzung gegen Experiment würde wachsen.
**16.12. 16×16 PBC t′=0 (g1616, varbench square_256_P_112_8), 800 it, 3090:** Endauswertung 32768 Samples **E = −192.072(23) = −0.75028(9) pro Platz, varE 16.07, V-Score 0.0106**. Varbench: VAFQMC −0.7587 (V 0.001), FN-Streifen −0.7544, FN-BCS −0.7499, VMC-Streifen −0.7489 (V 0.010), VMC-BCS −0.7439 (V 0.018) → **unter beiden VMC-Einträgen, gleichauf mit FN-BCS, 0.0084 pro Platz über VAFQMC**; V-Score wie VMC-Streifen. kin_x 0.568, kin_y 0.523 (x/y-Anisotropie 8 %, Erbe des 16×8-Starts oder Streifenneigung). S(q): Maxima (π±π/8, π) 3.80 und (π, π±π/8) 3.58 → inkommensurabel, Spinperiode 16 in beiden Richtungen (fast C4); N(q) glatt, Maximum bei (π,π), **keine Ladungsordnung**. Doppelbesetzung 0.043. **P_d: r = 3…8 in x 0.0087/0.0087/0.0088/0.0078/0.0071/0.0077, (4,4) 0.0088, (8,8) 0.0083 (±0.0005–0.0009) → klares Plateau ~0.008**, gegen VAFQMC (Shang & Yang 2026: keine aufgelöste ODLRO bei 1/8, gefüllte Streifen mit Ladungsordnung). Twist x_g1616 (A = 0.05) läuft, fertig ~12:40.
**16.12. VAFQMC selbst (Ordner vafqmc/, eigener JAX-Code nach Sorella 2021 / hafqmc):** kontinuierliche HS-Felder, freie e^{−T_l} je Schicht/Spin, Kopplung pro Platz, HMC über (Bra, Ket), Quotientenschätzer mit Vorzeichen, float64, CPU i9. 4×4 5+5: U = 0 exakt; U = 8 reine Projektion τ 0.5/1/2: −17.47/−17.52/−17.48 (±0.02) gegen ED −17.510, ⟨s⟩ 0.999/0.96/0.84, τ = 3: ⟨s⟩ 0.001. Optimierung braucht große Batches (512 Chains, lr 3e-3: wird schlechter); 4096 Chains, lr 5e-4, τ = 0.2, L = 2: −17.230 → −17.464(14) in 200 it (1.8 s/it). Varianz von E_L viel größer als beim NQS (32768 Samples für ±0.02 auf 4×4). ED 4×4 5+5 U = 4: −19.5809. Läuft: 4×8 14+14 U = 8 (varbench HFDS −24.426, NQS −24.415), run84.sh.

### 16.12. VAFQMC-Test 4×8 PBC 14+14 U=8 (Ref. HFDS −24.426(2), NQS −24.415(4))
- Reine Projektion (ψ_T = freie FS, dτ=0.125): τ 0.5 → −23.964(20), ⟨s⟩ 0.97; τ 1.0 → −22.17(5), ⟨s⟩ 0.59; τ 1.5 → −25.33(13), ⟨s⟩ 0.21.
  τ 1.0 schlechter als 0.5 und τ 1.5 7σ *unter* dem exakten Wert → Fehlerbalken/Sampling nicht vertrauenswürdig.
  Verdacht: HMC kann Knotenflächen von |w| nicht kreuzen (Ketten in Vorzeichendomänen gefangen) + schwere Schwänze von E_L ~ 1/O;
  Jackknife lief über Runden statt über Ketten (unterschätzt Ketten-zu-Ketten-Varianz). Gepatcht: Blocks über Ketten, Samples gespeichert, Anteil Ketten mit konstantem Vorzeichen.
- Optimierung τ 0.5, L 4, 300 it, lr 5e-4, 4096 Ketten (45 min CPU): −23.96 → −24.117(40), rel. Fehler 1.3 % (NQS 0.05 %).
- Diagnose läuft (diag84.sh): 4×4 5+5 τ 2.5 gegen ED −17.510, 4×8 τ 1.0/1.5 mit neuem Seed, 32 Runden.

### 16.12. 16×16 Twist x_g1616 (A = 0.05, 150 it, ab g1616)
- 3090-Host (ssh9:22341) nach 2. Reboot unerreichbar bei it ~140; fortgesetzt vom lokalen Checkpoint it 130 auf 5090 (180.189.55.43:10455, 36 s/it, 64 TFLOPS). 4070S mit 50–370 kB/s Netz verworfen.
- Fehler gefunden: `--resume` lud den Checkpoint in Variable `c` und überschrieb den Fermion-Vernichter `c` → Absturz in der Stromauswertung (nur resume + --current; keine falschen Zahlen). Behoben (ckd).
- **E(A) = −191.975(23), varE 16.43, kin_x 0.566, kin_y 0.527; Strom: ρ_slope = 0.0898(20); aus ΔE = 0.097(33): ρ = 0.076(26). D_frei(16×16, n=7/8, t′=0) = 0.201 → ρ/D_frei = 0.45 (Strom).**
- Vorbehalt: Trainingsenergie im Twist fiel bis it 150 (−191.61 bei it 50 → −191.94/−192.01 bei 140–150) → nicht konvergiert; x2_g1616 (+150 it, lr 0.005) läuft auf der 5090.
- Vergleich ρ/D_frei: 16×8 t′=0 0.41, 16×8 t′=−0.2 0.31, Hg 16×8 0.31, 12×6 ≈ 0.5.

### 16.12. Box m_ownV50 (12×6, eigenes cRPA, U = 5.0, V 1.34/0.85/0.66/0.57)
- **ρ = 0.1934(19)**, E 312.898(7), varE 1.83, kin_x 0.684 / kin_y 0.703. Reihe U 8.8 / 7.8 / 5.0: ρ 0.126 / 0.139 / 0.193 (V=0, U 8.8: 0.115).
- P_d auf 12×6 bei r = 5, 6 in allen vier Läufen (V0, U 8.8/7.8/5.0) ≈ 0 (±0.0006): 12×6 zu klein für ein Plateau, P_d unterscheidet die Modelle hier nicht; kurzreichweitig (r = 2, 3) wächst P_d mit kleinerem U.
- Vorbehalt: ρ aus dem Twist auf endlichem Cluster enthält auch Drude-Gewicht; bei kleinerem U metallischer → ρ wächst, ohne dass das SC-Steifigkeit sein muss.
- Box-nqs_sbp.py: gleicher resume-Fehler (Variable c) gepatcht. N(q)/S(q) für m_ownV50 und m_ownV läuft (runsq_own.sh, CDW-Check, 4V1 > U).

### 16.12. VAFQMC Diagnose (Fortsetzung)
- Geglättete Leitfunktion g = √(O² + ε²B²) gescheitert: |O|/B typ. 10⁻³ (4×4) bis 10⁻⁵ (4×8) → Ketten wandern zu großer Norm, ⟨s⟩ 0.001–0.004, HMC-Akzeptanz 2–3 % bei langem τ. Verworfen.
- **Diskrete Ising-Felder + Metropolis (vafqmc_ising.py, Sherman-Morrison):** 4×4 5+5 U=8 (ED −17.510): τ 1.0 −17.489(13) ⟨s⟩ 0.94; τ 2.0 −17.489(17) 0.76; τ 2.5 −17.460(18) 0.68 → variationell, Rest ~0.02 (vermutlich Trotter dτ = 0.125).
- 4×8 14+14: freie FS **offene Schale** (14. Elektron in 5-fach entartetem Niveau ε = 0) → Startzustand hängt vom Seed des 1e-3-Rauschens ab; Seeds 3/5 bei τ 0.5: −23.871(15) / −24.002(12) (kein Sampling-Fehler, kein Drift über die Runden). Reine Projektion auf 4×8 daher nicht eindeutig; nur Optimierung vergleichen.
- 4×8 Ising: τ 1.0 ⟨s⟩ 0.25, τ 1.5 0.03; mit AF-Startzustand (af 0.5) τ 1.0: −24.139(45), ⟨s⟩ 0.35. **Optimierung τ 0.5, L 4, 300 it: −24.158(14)** (HFDS −24.426, rel. 1.1 %; NQS −24.415).
- Box N(q)/S(q) 12×6 eigenes cRPA: U 5.0 N(π,π) 0.71 (U 8.8: 0.39), breite Maxima, Dichtekarte ohne Schachbrettmuster → kurzreichweitige Schachbrett-Ladungskorrelationen verstärkt (V1), keine erkennbare CDW auf 12×6. S(q)-Max 1.06 (U 8.8: 1.38).
- APBC-x in hopping (--apbcx, gegen analytisches Spektrum geprüft); 12×6 Hg 30+30 APBC-x ist geschlossene Schale. Läuft (run126.sh, 4 parallel): reine Projektion τ 0.5/1.0, Optimierung τ 0.5 gegen NQS tx126_A0 −61.6043(78); 4×8 Optimierung +500 it.
- **x2_g1616 (+150 it, lr 0.005, 5090):** E(A) = −192.118(22) < E(0) = −192.072(23) (g1616 schlechter konvergiert) → ρ aus ΔE unbrauchbar; **Strom ρ_slope = 0.0880(20)** (nach 150 it 0.0898) → ρ/D_frei = 0.44. kin_x 0.562, kin_y 0.532. Instanz nach pulled_ok zerstört (ssh refused).
- Lehre: Strom-Schätzer robust gegen weiteres Training, Energiedifferenz nicht (verlangt gleich gut konvergierte E(0) und E(A)).

### 16.12. (Abend) VAFQMC: Twist, Parallelisierung, GPU, Sorella im Detail
- **Komplexer Twist** (Peierls A, komplexe T/φ als Re/Im-Parameter, Bra konjugiert, Strom ⟨dH/dA⟩ als gemischter Schätzer). Checks: U=0 E_L und J_L exakt, freie Fermionen ρ aus ΔE = Strom = 0.187. **4×4 5+5 U=8 gegen ED** (ρ_ED aus Fit 0.134 bei A 0.1, 0.130 bei 0.2): reine Projektion τ 1/2: ρ 0.1400(5)/0.1383(8) bzw. 0.1364(4)/0.1332(10) → 3–4 % über ED, konvergiert mit τ. NQS dort 0.133–0.139.
- **Parallel (vafqmc_par.py):** XLA-Host-Geräte + shard_map; Benchmark 4×8: 1 Gerät 2.45 s, 16 Geräte 0.92 s pro Sweep+Gradient (4096 Ketten); mehr Ketten pro Gerät senken den Durchsatz (Cache). Mehrere Sweeps pro Iteration mit summierten Gradienten.
- **SR (Parameterraum, Woodbury) scheitert** bei unserem Ansatz (11–20k Parameter, volle T pro Schicht): isotrope Regularisierung läuft bergauf, Diagonal-Shift stagniert. **Adam mit großen Batches** (16–32k Samples/it) funktioniert.
- **GPU (1070 Ti) schlägt die i9 auch in float64** (6300 gegen 4450 Samples/s): Overhead-, nicht FLOP-limitiert. float32: bei τ 0.5 genau (3×), bei τ 1 ohne Stabilisierung kaputt (E_L-Abweichung bis 130, Vorzeichen kippen). jnp.linalg.qr auf GPU extrem langsam (12–40×). **CholeskyQR2 alle 2 Schichten:** float32 bis τ 2 genau (max |ΔE_L| ~1e-3, keine Vorzeichenwechsel), 1.6× schneller als float64 ohne QR.
- Vorzeichen-Strafterm (hafqmc-artig) eingebaut; 4×8 τ 1 hält ⟨s⟩ ~0.3, Energie nicht besser als τ 0.5 → abgebrochen. Warme Starts (φ oder wiederholte Schichten aus τ 0.5) verbessern das Vorzeichen nicht (wiederholte Schichten: viel schlechter).
- **4×8 τ 0.5, 600 it Adam: E = −24.377(44)** (HFDS −24.426, NQS −24.415), ⟨s⟩ 0.79 → 0.52.
- **Sorella (PDF selbst gelesen, Abschn. I–VI):** ψ_τ = exp[−τ/2 (H_MF(α)+V)] ψ_MF → **sein τ = 2 × unser τ**; max τt 1.3/1.73/2.6 bei U 8/6/4 „ohne Vorzeichenproblem“ = unser 0.65 → wir sind im selben Bereich, kein Fehler bei uns. Genauigkeit aus **Extrapolation E(T_eff) = E0 + a T³ + b T⁴ (2D), T_eff = 1/τ**, plus TABC (16×16 Twists). Ansatz mit **wenigen Parametern**: gleiches H_MF(α) (t, t′, μ, Δ_AF, Δ_d bzw. Streifen 8W+1) in allen Schichten, ungleichmäßige Schritte h_i = Δτ γ^(i−1), n = max{[(τU/0.4−1)/5],1} Schichten (U=8, τ 1.3: 5), λ einheitlich; SR mit Rate ~6, ε 0.01; uniformer Zustand = d-Wellen-BCS großkanonisch.
- Plan (User ok): (2) τ-Extrapolation 4×8 jetzt (τ 0.25/0.375 i9, 0.5/0.625 Box), (1) Sorella-Ansatz mit wenigen Parametern + SR, (3) BCS-Startzustand (Nambu).
- **Geplant (User, 16.12.):** eigenes Tutorial notes/vafqmc_tutorial.md, sobald klar ist, was funktioniert: Erfahrungen sammeln (τ-Konvention, Vorzeichen, Sampling HMC vs. Ising-Metropolis, Fehlerbalken über Ketten, offene Schalen, SR vs. Adam, Parameterzahl, GPU/float32/CholeskyQR, Twist/Strom) und die erfolgreichen Ansätze erklären.

### 16.12. (spät) 4×8 τ-Serien, alter gegen neuen Ansatz (HFDS −24.426, NQS −24.415; Auswertung je 2.6e6 Samples)
| τ (unser, = Sorella/2) | alt: volle T, L = 8τ, Adam 400 it | ⟨s⟩ | neu: Sorella-Ansatz n Schichten, φ frei, SR 150 it | n | ⟨s⟩ |
|---|---|---|---|---|---|
| 0.25 | −24.314(5) | 0.91 | −24.064(3) | 1 | 0.99 |
| 0.375 | −24.338(5) | 0.82 | −24.265(4) | 2 | 0.91 |
| 0.5 | **−24.368(6)** | 0.65 | −24.323(4) | 3 | 0.81 |
| 0.625 | −24.360(10) | 0.53 | −24.252(4) | 4 | 0.73 |
- Neuer Ansatz überall schlechter (weniger Schichten, 150 statt 400 it, Lernkurve bei τ 0.5 nicht konvergiert, Parameter zittern: KL-Grenze greift jede Iteration; Vorzeichen fällt linear 0.95 → 0.80). Beide Serien nicht monoton bei τ 0.625 → Optimierung begrenzt, Extrapolation in 1/τ nicht belastbar.
- φ_MF über eigh bei offener Schale (4×8 14+14): |g| ~ 1e4 (1/Lücke), Optimierung stand still → φ frei (--phifree, 904 Parameter).
- Stand: bestes VAFQMC 0.24 % über HFDS, NQS 0.05 % → für eine ρ-Korrektur ist VAFQMC auf 4×8 noch nicht genauer als NQS.

### 16.12. (Nacht) Punkt 5: BCS/Nambu-VAFQMC (vafqmc_nambu.py, vafqmc_par.py --nambu)
- Teilchen-Loch-Transformation c_idn = d_i^+: BCS-Zustand + Paarung + HS-Kopplung = eine Slater-Determinante in 2N Nambu-Orbitalen; HS-Faktor exp(λs(n_up+n_d)) mal Skalar exp(−λs); Sweep mit Rang-2-Woodbury-Updates (Zeilen i, N+i). Großkanonisch: Ziel ⟨H − μN⟩, Ausgabe ⟨H⟩, ⟨N⟩.
- **Validiert bei Δ = 0** (4×4 5+5 U=8, τ 0.6, verrauschte T): E_L gleich bis 1e-10, log|w| bis auf feldunabhängige Konstante (det E), ⟨N⟩ = 10 exakt; Sweep: Akzeptanz 0.662 gegen 0.666, E −17.09(10) gegen −17.13(6).
- **Optimierung mit d-Welle (Δ0 0.1, μ −1) auf 4×4 instabil:** Ω fällt bis it 10 (−7.08), springt dann auf +2.4 mit ⟨N⟩ 14.03, Akzeptanz 0.59 → 0.36. Ursache vermutlich: φ aus eigh(H_BdG) mit d-Wellen-Knoten → Niveaus kreuzen die Nambu-Fermi-Kante, die besetzte Menge springt (gleiches Problem wie offene Schale). Nötig: festes Symmetriebruch-Feld/φ frei, und μ-Scan (Sorella: Interpolation in μ für feste Dotierung). Noch offen.

### 17.12. Punkte 1–3 auf 4×8 (runmf48c, Box): Sorella-Ansatz, φ = Mean-Field-Orbitale mit Bruchfeld 0.3 (12 Parameter), n = 8τ Schichten, SR 400 it, lr/(1+it/200), Mittel über letzte 50 it
| τ | E | ⟨s⟩ | zum Vergleich φ frei, n kleiner, 150 it | volle T |
|---|---|---|---|---|
| 0.375 (n 3) | −24.195(4) | 0.87 | −24.265(4) | −24.338(5) |
| 0.5 (n 4) | −24.231(6) | 0.78 | −24.323(4) | **−24.368(6)** |
| 0.625 (n 5) | −24.269(7) | 0.61 | −24.252(4) | −24.360(10) |
- Schlechter als φ frei (außer τ 0.625) und auch beim Vorzeichen nicht besser: das feste Bruchfeld kostet Energie, mehr Schichten bringen kaum etwas. Einziger Vorteil: monoton in τ. Theta stabil (c ≈ 1.1–1.3, Δ_AF0 ≈ 0.19). Volle T bleibt mit Abstand am besten.
- Schluss: auf der offenen Schale 4×8 ist der Ansatz mit wenigen Parametern nicht konkurrenzfähig; der eigentliche Test ist die geschlossene Schale 12×6 (runmf126, läuft).

### 17.12. Punkt 4: 12×6 Hg APBC-x 30+30 (geschlossene Schale, Lücke 0.36), Sorella-Ansatz 12 Parameter, τ 0.5 (n 4), SR 300 it, Mittel letzte 50 it (runmf126, Box, f32+CholeskyQR2)
- **E = −62.045(36)** (6.6e5 Samples), ⟨s⟩ 0.45; **float64-Nachauswertung derselben Parameter (i9): −62.115(74)** → kein float32-Artefakt.
- **NQS tx126_A0 −61.6043(78) liegt 0.7 % (12σ) höher** → auf 12×6 ist VAFQMC mit 12 Parametern variationell klar besser als unser NQS (auf 4×8 offene Schale umgekehrt). Gleiches Modell geprüft: Freie-Fermionen-Energie beider Codes −118.1531.
- Vorzeichen fällt während der Optimierung 0.95 → 0.45, Energie fällt weiter (pro it ±0.2), nicht voll konvergiert.
- **Twist A = 0.05 (mc126x_t0.5, Warmstart von A=0, 100 it SR, Mittel letzte 30):** E = −61.987(31), ⟨s⟩ 0.38; **Strom ⟨dH/dA⟩ = 1.604(7) → ρ_slope = 0.1114(5)** gegen NQS tx126_x0.05 0.1212(26) → **VAFQMC 8 % (3.7σ) niedriger**. ΔE(A) = 0.058(48) (erwartet ~0.04) nicht belastbar.
- Bedeutung: der variationell bessere Zustand (E 0.7 % tiefer) liefert ein 8 % kleineres ρ → Hinweis, dass NQS-ρ auf 12×6 um ~8 % zu hoch liegt (Richtung T_c nach unten). Noch offen: τ-Abhängigkeit (τ 0.375 läuft, τ > 0.5 wegen Vorzeichen 0.4 teuer), Konvergenz in den Iterationen; auf 4×4 lag VAFQMC-ρ 3–4 % über ED (konvergierte mit τ von oben).

### 17.12. Punkt 5: BCS/Nambu auf 4×4 APBC-x (keine k-Punkte auf den d-Knoten → BdG-Lücke endlich), U 8, τ 0.5, n 3, SR 200 it (i9, runnb44.sh)
| μ | ⟨N⟩ | ⟨H⟩ | Δ_d (BCS / Propagator) |
|---|---|---|---|
| +0.5 | 12.0016(4) | −15.564(15) | ~0.02 / −0.03 |
| −0.5 | 6.870(6) | −14.394(13) | 0.005 / −0.007 |
| −1.5 | 4.0943(5) | −12.677(14) | ~0 (|g| ~ 400, unruhig) |
- Kanonischer Vergleich 6+6 (gleicher Ansatz ohne Paarung, cb44): **E = −15.624(15)** → BCS bei N ≈ 12 nicht besser (2.8σ schlechter). Optimierung jetzt stabil (keine Sektorsprünge), aber die Paarung geht gegen null; ⟨N⟩ rastet auf geschlossene Schalen (4, 12) ein. Auf diesem Cluster bringt BCS nichts; Test auf 12×6 wäre ~4× teurer (2N-Nambu-Matrizen). Zurückgestellt.
- **τ 0.375 (n 3), gleiches Protokoll:** A=0 E = −62.066(23), ⟨s⟩ 0.45; Twist E = −62.069(29), **ρ_slope = 0.1111(6)**. → E und ρ bei τ 0.375 und 0.5 gleich innerhalb der Fehler: **ρ_VAFQMC = 0.111 robust, 8 % unter NQS 0.1212(26)**. E(A) ≈ E(0) zeigt, dass die A=0-Läufe noch nicht voll konvergiert sind (Twist hatte 100 it mehr), ρ aus dem Strom davon unberührt.

### 17.12. Streifen-Check der VAFQMC-Zustände 12×6 Hg (--corr: N(q), S(q), n_i, Sz_i per Wick, gemischter Schätzer; Summenregeln auf 4×4 exakt geprüft)
- n_i flach (0.830–0.836), Sz_i ≈ 0 (±0.007). **N(q) glatt**, Maximum 0.317 bei (π,π), kein Peak bei Streifen-Ladungsvektoren (z. B. (2π/3,0): 0.195) → keine Ladungsordnung.
- **S(q) bei q_y = π:** 0.348 bei q_x = π ± π/3, 0.309 bei (π,π) (Fehler < 0.001); ebenso 0.345 bei (π, π ± π/3) → **schwach inkommensurabel, vierzählig (x und y gleich), nicht unidirektional**. Lage = Yamada-Position π ± 2πδ (δ = 1/6). Freie Fermionen: S(q) dort ein flaches Plateau 0.181 von 2π/3 bis 4π/3 → Korrelationen verstärken die Plateauränder (×1.9) mehr als (π,π) (×1.7).
- τ 0.375 und 0.5 identisch. Deutung: inkommensurable Spinfluktuationen, keine Streifen. Einschränkung: homogener Ansatz mit 3–4 Schichten aus Néel-Start kann Streifen kaum aufbauen (Fehlen ist kein starkes Argument).

### 17.12. Energievarianz für VAFQMC (--h2) und Streifenansatz (--stripe)
- **⟨H²⟩ per Wick** (gemischter Schätzer, Spins faktorisieren; ⟨AB⟩ = tr(aG)tr(bG) + tr(a(1−G)bG)). Exakt geprüft: Feldpaare gegen Fock-Raum (2×4, 3×2 mit Twist, 4×2 APBC-x t′/t″) 1e-16; volle Feldsumme 2×2 Var exakt gleich; MC 4×2 Var 1.629(20) gegen exakt 1.6162 (test_h2.py, test_h2_mc.py). V-Score nach varbench: DOF = Teilchenzahl, E∞ = U N↑N↓/N → NQS 12×6: 60·3.85/161.6² = 0.0089.
- varbench: VAFQMC-Varianzen von Sorella selbst eingetragen (Feb. 2022), Methode nirgends beschrieben (nicht im arXiv-Paper), Datenlink SISSA-intern. Lokaler Klon varbench/.
- **12×6 τ 0.375 (i9, f64, 1.5e5 Samples): Var = 0.66 ± 0.79** (V = 0.0015 ± 0.0018). Keine dominanten Ausreißer (größtes Sample 0.1 %), aber lokale (H−E)²-Werte ~60 heben sich weg → für ±0.1 etwa 1e7 Samples (~4 h Box). Schon jetzt: Var < 2.2 (2σ) < NQS 3.85.
- **Streifenansatz (Sorella):** Spaltenprofile Periode P für AF-Feld m_c und Potential v_c, getrennt für H_MF und φ_MF (4P + 5 + n + 1 Parameter); Start m_c = 0.5 sin(2πc/P), v_c = 0.5 cos(4πc/P) (platzzentrierte Streifen). Dazu APBC-y (--apbcy): 8×6 20+20 ist nur mit APBC-x+y geschlossene Schale (Lücke 0.217).
- Box runstripe.sh: 8×6 APBC-xy homogen gegen P = 8 (λ 4, ρ_l 2/3); 12×6 APBC-x P = 6 in x und in y (λ 3, halbgefüllt), P = 12 in x (λ 6, gefüllt).
- **8×6 APBC-xy 20+20 (Box, 300 it SR, τ 0.5 n 4, 6.6e5 Samples):** homogen **−41.578(18)** (⟨s⟩ 0.59) gegen Streifen P = 8 **−40.904(14)** (⟨s⟩ 0.71) → **homogen 0.67 (0.014/Platz) tiefer**. Der homogene Zustand ist ein Néel-Zustand mit statischem Moment (Sz ±0.163, S(π,π) = 1.50, n flach); der Streifenzustand hat seine Ladungsmodulation weitgehend verloren (n 0.826–0.843), S(q) Doppelpeak bei (π ± π/4, π) 0.435. Auf 8×6 sind λ = 4-Streifen in diesem Ansatz klar ungünstig (Vorbehalt: Optimierung mit 37 Parametern, gleiche Lernrate).
- **12×6 Streifen (Box, 300 it, 6.6e5 Samples) gegen homogen −62.045(36):** λ 3 in x **−62.039(21)** (Modulation aufgelöst: n 0.830–0.836, |Sz| ≤ 0.045), λ 3 in y **−62.008(18)** (schwache Restmodulation n 0.823–0.840). Kein Streifengewinn; der Optimierer kehrt zum (nahezu) homogenen Zustand zurück.
- **NQS 8×6 APBC-xy 20+20 (vast 3090, Kaltstart 600 it):** E = −41.3418(86), Var 4.57 (V = 0.016); Twist A = 0.05: **ρ = 0.1031(32)**. VAFQMC homogen −41.578(18) → 0.24 (0.57 %) tiefer als NQS.
- **VAFQMC 16×8 Hg APBC-y 54+54 homogen (3090, 300 it, 12.6 s/it):** **E = −107.569(47)** gegen NQS fh168_A0 −107.4326(115) → 0.14 (0.13 %, 2.8σ) tiefer; ⟨s⟩ 0.37. Zustand mit statischem AF-Moment (Sz ±0.092, S(π,π) = 1.30, n flach 0.841–0.846), keine Inkommensurabilität. **float32-Test (512 Ketten, gleiche Felder):** 0 Vorzeichenwechsel, max |ΔE_L| 1.7e-3 bei |E_L| ~108, Var der Stichprobe identisch.
- **12×6 Streifen λ 6 (s126_st12x):** Optimierung kaputt (|g| ~1e6 ab Mitte, Schritte ~1e-9: Lücke von φ_MF kollabiert, eigh-Gradient) → −60.754(15), verworfen.
- **VAFQMC-Twist 8×6 (s86x_hom, A = 0.05 x, 100 it ab s86_hom):** E = −41.531(15), **ρ = 0.0786(5)** gegen **NQS 0.1031(32)** → VAFQMC **24 % niedriger**. Der VAFQMC-8×6-Zustand hat statisches Néel-Moment Sz ±0.163; auf 12×6 (Moment ≈ 0) lag VAFQMC nur 8 % unter NQS. Verdacht: der symmetriegebrochene AF-Ansatz (φ_MF mit AF-Feld, 4 Schichten stellen die Spinsymmetrie nicht her) drückt ρ; NQS-Korrelationen auf 16×8 zeigen dagegen inkommensurable Fluktuationen ohne Moment (S(q) abseits (π,π) beider Methoden gleich auf 0.01; VAFQMC Néel-Peak 1.30 bei (π,π), NQS Plateau 0.43 bei π ± 3π/8; N(q) gleich). → ρ-Korrektur aus VAFQMC hängt an der AF-Ordnung des Ansatzes, noch nicht verwendbar.
- Box-Geschwindigkeitstest 16×8 mit chunk 256: OOM auf der 1070 Ti (8 GB, O_stats 4.7 GB) → mit chunk 64 neu gestartet.
- **Geschwindigkeit VAFQMC 16×8 (gleiche Einstellungen, τ 0.5 n 4, 2048 Ketten × 4):** Box 1070 Ti 43.1 s/it (chunk 64, chunk 256 OOM), vast 3090 12.6 s/it → **3090 3.4× schneller** (= TFLOPS-Verhältnis 25/7). Box 12×6 → 16×8: 13.2 → 43.1 s/it (×3.3 statt N²N_e-Faktor 5.7: bei 12×6 teils Overhead).
- **VAFQMC 16×8 Streifen P = 8 in x (v168_st8x, 3090):** **E = −106.469(16)** gegen homogen −107.569(47) → Streifen **1.10 höher (8.6 milli-t/Platz)**, ⟨s⟩ 0.90. Streifen bleiben erhalten (n 0.819–0.873, Sz ±0.24, S(π ± π/4, π) = 1.59, Ladungsprofil sv/sv0 mit Periode 4); c bleibt ~1.0 (homogen 1.2), Parameter driften kaum. float32-Test: 0 Flips, max ΔE_L 1.1e-4. Vorbehalt: statische Streifen ≠ NQS-Muster (inkommensurable Fluktuationen ohne Ordnung); Optimierung des Streifenansatzes evtl. unvollständig.
- v168x_hom (Twist): ⟨s⟩ fällt auf ~0.19 (it 80), Fehler pro it ±0.5.
- **16×8 Twist-Artefakt:** v168x_hom (A = 0.05 x) ergab **ρ_x = −0.138(2)**, E(A) −107.696 < E(0). Ursache: φ_MF = „niedrigste m Orbitale von H0(A)“ springt bei kleiner MF-Lücke (gelernte Parameter: AF-Feld in φ → 0.03, Lücke 0.145) auf einen umgeordneten Ast (Strom von φ bei A 0.025/0.05: −10.1/−8.1 statt +3.2/+6.4). 12×6 und 8×6 sauber (+1.72/+3.44, +0.69/+1.37, Auswahl = niedrigste). Auch der y-Twist und Streifen-Twists betroffen (abgebrochen).
- **Fix (vafqmc_mf.py):** bei A ≠ 0 werden die m Orbitale mit größtem Gewicht im A = 0-Fermisee gewählt (uniforme Peierls-Eichung; Gradient durch eigh, Auswahl stop_gradient); Diagnose phi_diag (min. Überlapp). 16×8: Überlapp 0.9999, Strom von φ +6.37 (frei 6.38). Streifen-MF: Überlapp nur 0.5–0.96 (Fermikante fast entartet) → Streifen-Twists nicht sinnvoll, gestrichen.
- 3090 neu (job3090c.sh): v168xa_hom, v168ya_hom (Twist x/y adiabatisch), v168h2_hom (Varianz), dann Selbstzerstörung.
- **3090 verlängert (User, 18 h Guthaben):** job3090d.sh = 16×8 Rest (v168ya_hom, v168h2_hom), dann **16×16 t′=0 PBC 112+112 U=8 Streifen P=16 (λ 8)**, τ 0.5 n 4, 300 it SR mit --kl_decay, --nsub 4..8 (vorzeichenadaptiv), chunk 64 (Fallback 32), --corr; Referenz varbench Sorella −194.215(7), NQS g1616 −192.072(23). Schätzung ~105 s/it → ~10–15 h. pkl alle 10 it = Checkpoint (lokaler Sync alle 10 min). i9-Probelauf: MF-Lücke 0.35, E nach 2 it ≈ −191.
- **8×6 spinsymmetrisch (--af_off, s86_noaf/s86x_noaf, Box):** E = **−41.514(34)** (AF-Ansatz −41.578(18), NQS −41.342(9)), kein Moment (|Sz| ≤ 0.004), S(π,π) 0.49; Twist: **ρ = 0.1199(13)** (AF 0.0786(5), NQS 0.1031(32)). → AF-Ordnung im Ansatz drückt ρ um 35 %; die beiden VAFQMC-Zustände liegen energetisch nur 0.06 (1.7σ) auseinander, ρ streut aber 0.079–0.120 → **ρ hängt empfindlich an den magnetischen Korrelationen; Energie entscheidet das auf diesem Niveau nicht**. Spinsymmetrisch liegt VAFQMC-ρ 16 % ÜBER NQS (12×6: 8 % darunter).
- **Paarkorrelationen VAFQMC (pr_*, 3.3e5 Samples, ohne Abzug des unkorrelierten Teils):** 16×8 homogen P_d(x): 0.021, 0.0032, 0.0006, 0.0003, 0.0004, 0.0008, 0.0009 (r = 2…8); Streifen ähnlich (0.0004–0.0006 bei r ≥ 5); 12×6: 0.025, 0.0049, 0.0018, ~0 bei r ≥ 5; 8×6 noaf (3,0) 0.0064. **NQS 16×8 Plateau ~0.004 (r 5–8) ist 5–8× größer.** VAFQMC-Ansatz ohne Paarungsterm (4 Schichten ab Slater) baut kaum Fernordnung auf, hat aber tiefere Energie → Paarplateau ist ansatzabhängig (passt zu Review-Punkt 3/4).
- **16×8 ρ_x VAFQMC (v168xa_hom, adiabatische φ-Auswahl, AF-Zustand mit Moment ±0.09):** E(A) = −107.515(63), **ρ_x = 0.1099(8)** gegen NQS fh168 ρ_x = 0.1011(21) (ρ_y NQS 0.1332(24)) → VAFQMC 9 % höher. ⟨s⟩ 0.245.
- **Geschwindigkeit fusionierter Gradient auf der 3090 (komplexer Twist, 16×8, gleiche Einstellungen):** alt 27.8 s/it (xa), fusioniert ~11.9 s/it (ya, it 20–40) → 2.3×.
- **TF32-Test (3090, 16×8, gleiche 512 Ketten, check_f32.py):** Matmul 256×256 batched TF32 1.4× (1.5–1.7× größer); Genauigkeit: E_L-Abweichung Median 6e-3 / max 6.2 (FP32: 1e-5 / 1.7e-3), Gewichte 3.6 % / 14 % (FP32 2e-5), Varianz unbrauchbar, E-Stichprobe um 0.06 verschoben → TF32 nicht verwendbar. Entscheidung (User): alles bleibt FP32 highest.
- **17.12. ~19:45: vast 3090 weg** (ssh refused, auch Direkt-IP). Lokal gesichert: alles bis v168xa_hom (final) und v168ya_hom bis it 100 (Endauswertung fehlt; ⟨s⟩ im y-Twist zuletzt 0.10–0.11, |g| 30–60 → unruhig). Nicht gelaufen: v168h2_hom, 16×16.
- **vast RTX 3080 20 GB (ssh1:16049, 210 W, gpubench 17–21 TFLOPS, 679 GB/s), job3080b.sh:** ρ_y 16×8 aus v168ya_hom (it 100, nur Auswertung): **ρ_y = 0.1310(19)** gegen NQS 0.1332(24) → gleich; zusammen mit ρ_x 0.1099(8) (NQS 0.1011(21)) reproduziert VAFQMC die Anisotropie ρ_y > ρ_x.
- **16×16 t′=0 PBC Streifen P=16 (v1616_st16), fusionierter Gradient: 24.8 s/it** (Burn-in 200 Sweeps 706 s); it 20: E ≈ −193.19 (NQS −192.07, Sorella −194.215), ⟨s⟩ 0.95.

- 17.12. ~22:35: 16x16 t'=0 (v1616_st16, 3080) learned state is a **stripe**: staggered profile sm0 changes sign over the 16 columns (+0.54 -> -0.60), two AF domain walls -> charge period 8 (consistent with the literature, lambda=8 at n=1/8). E per iteration ~ -194.0...-194.25 at it 200-210 (Sorella -194.215(7)). Adiabatic phi overlap under twist A=0.025 (checkpoint it ~210): >= 0.997 in x and y, selected = lowest orbitals -> twist ok. Takeover job3080c.sh: after v1616_st16 v1616xa / v1616ya (A=0.025, 100 it from v1616_st16 + eval -> rho_x across / rho_y along the stripes), then v168h2_hom. Local sync waits for job3080c.done.

- 18.12. 3080 results (instance destroyed after md5 pull, ~05:50):
  - v1616_st16 (16x16 t'=0 U=8 112+112 PBC, stripe P=16 ansatz): **E = -194.056(24)**, <s>=0.84; Sorella -194.215(7) (+0.08 %), NQS -192.072(23). S(q) peaks (pi, pi +- 2pi/16) = 4.72 -> incommensurate, spin period 16 / charge period 8 (learned: two AF domain walls). N(q) charge modulation weak.
  - v1616xa (twist A=0.025 x = across the stripes, 100 it): E=-194.089(22), <s>=0.77, overlap 0.996 ok; **rho_x = 0.0191(1)** (same formula as 16x8 Hg 0.11) -> ~6x smaller; consistent with t'=0 stripe without SC (Qin et al. PRX 2020), single point.
  - v1616ya (twist y = along the stripes): **invalid**. Between it 60 and 70 E jumped +2, |g| 1e4-6e4, sign 0.80 -> 0.57, parameters practically frozen afterwards (trust region). **Cause (checked 18.12.): orbital selection switched** - alpha0 drifted (-0.29/-0.11 -> -0.47/-0.21), phi_diag of the final parameters overlap 0.85, selection != lowest orbitals (start 0.998, xa final 0.997). Not a sampling problem (first guess wrong). Rescue: eval-only with the it-60 theta from the log (4 digits); future: freeze the phi parameters in twist runs or abort on phi_diag change. Final E=-192.71 (+1.35 above E(0)) -> rho_y=0.0175 not usable. Redo if needed: from v1616_st16.pkl, possibly with gradient clipping/outlier cut.
  - v168h2_hom: Var = 1.31(78), V-score 0.0017(10) (DOF 108) - too noisy (60 %), would need more samples.
  - Twist cost: complex x2.0 (burn-in) ... x2.4 (iterations/eval), plan with that.

### 18.12. rho without a twist: --rho_a (vafqmc_rho.py, build.dA in vafqmc_mf.py)
- Argument: real parameters, E(A) = E(-A) -> theta(A) = theta0 + O(A^2) -> retraining under the twist does not contribute to the slope. rho_a = d<J>_A/dA|_{A=0} / 4N at fixed theta0 = Re<s (l' J_L + J_L')>/Re<s> / 4N (J_L, l' purely imaginary at A=0 -> <J>_0 = 0). One jvp in A per measurement, sampling real at A=0, rho_x and rho_y in one run, no twist sign penalty, no adiabatic phi selection. dphi via first-order perturbation theory (occupied-unoccupied pairs, gauge invariant).
- test_rho.py (8x6 Hg APBC-xy, homogeneous and stripe P=4, x and y, f64): dT vs FD 3e-12, phi projector 1e-9..1e-10, X per sample vs FD of the full twisted code 1e-6..1e-9 relative, Im X = 0 exactly.
- Statistical check 8x6 Hg s86_hom (i9 f64, 51200 samples each): **rho_a_x = 0.0798(19)**, eval-only twist A=0.05 with the same theta0: 0.0768(20), retrained twist s86x_hom: 0.0786(5) -> consistent. rho_a_y = 0.0937(28). Same error per sample as the twist current; CPU time for x+y 233 s vs 272 s for one twisted direction.
- 16x16 test of the theta(A) argument (4080, job4080b): eval-only twists x/y with unretrained v1616_st16 parameters, running.
- v1616_hom (homogeneous AF start, 4080) stopped: canonical homogeneous phi at 112/spin 16x16 PBC is an open shell (gap 0 for every C4-symmetric phi incl. t'0, t''0; weak charge modulations only give gaps 0.005-0.05). Sorella's uniform state is grand-canonical BCS.
- **16x16 t'=0 rho_y (box, eval-only it-60 parameters of v1616ya from the log, 327680 samples):** E=-194.070(31), <s>=0.80, phi selection 0.9986; **rho_y = 0.0174(1)** (along the stripes) vs rho_x = 0.0191(1) (across). Note: the broken v1616ya final also gave 0.0175 -> rho_y insensitive to the orbital-switch damage, the energy was not.
- Box Hg sign test: 108+108 APBC-xy was open with the AF field (gap 0) -> restarted as 107+107 PBC (gap free 0.144 / AF0.3 0.082, n=0.836), runhg1616b.sh.
- **16x16 t'=0, identical theta0 = v1616_st16 (4080, 655360 samples each):**
  | method | rho_x | rho_y | E | <s> | time |
  |---|---|---|---|---|---|
  | --rho_a (A=0) | **0.0183(1)** | **0.0193(2)** | -194.052(23) | 0.839 | 50 min x+y (incl. 11 min burn) |
  | eval-only twist A=0.025 | 0.0178(1) | - | -194.060(24) | 0.836 | 52 min one direction |
  | retrained 100 it at A=0.025 | 0.0191(1) | 0.0174(1) (it-60 params) | -194.089 | 0.77 | ~3 h |
  - rho_a vs eval-only twist (same theta): finite A 3 % lower (3.5 sigma); 8x6 same direction (0.0768(20) vs 0.0798(19)). Interpretation: corrections O(Phi^2) with Phi = A L = 0.4 rad on both clusters (not A^2 ~ 6e-4) -> twist values with A L = 0.4 are systematically ~3 % low; rho_a gives the A -> 0 limit directly.
  - Retrained values additionally contain further convergence (E -0.03, sign 0.84 -> 0.77 from training, not from the twist: eval-only twist <s> 0.836 = A=0): rho depends on the convergence of the A=0 state at the 5-10 % level. rho_y > rho_x at theta0 (along > across the stripes); the earlier order rho_y < rho_x came from retraining/finite A.
- **Box 16x16 Hg 107+107 PBC test (hg1616_hom2):** from it ~55 (of the continuation) gradient blow-up |g| 1e5..5e6, steps ~1e-7, parameters frozen; cause: learned phi parameters (t'0 -0.196, t''0 0.187, D0 0.287) sit on a phi_MF level crossing (gap 0.0003; at D0 0.30 0.015, 0.35 0.075). Up to then E/N -0.847...-0.852, <s> 0.97 -> 0.60 (not converged). New option --phi_gap X (reject steps with phi gap < X), committed. Restart runhg1616e.sh: hg1616_hom3 from hg1616_hom.pkl (240 it, --phi_gap 0.03) + --rho_a/--corr, then stripe starts P=16 (m0 0.8 v0 0.2) and P=8 (m0 0.5 v0 0.2) with the same guard (stripe default 0.5/0.5 at 107 = open shell).

### 18.12. 16x16 Hg (t'=-0.19 t''=0.18) 107+107 PBC, test format (512 chains x 4, --phi_gap 0.03, eval 163840 samples, --rho_a)
| state | E | E/N | <s> | rho_x | rho_y | phi gap end | rejections | where |
|---|---|---|---|---|---|---|---|---|
| homogeneous, start branch (hg1616_hom3) | -217.172(75) | -0.84833 | 0.567 | 0.1017(7) | 0.1017(8) | 0.064 | 3 | box |
| homogeneous, other branch D0 0.25 (hg1616_D25) | **-217.638(111)** | -0.85015 | 0.365 | 0.1225(10) | 0.1246(16) | 0.143 | 1 | 3060 |
| stripe P=16 lambda 8 (hg1616_st16) | -216.594(55) | -0.84607 | 0.777 | 0.0605(3) | 0.0820(3) | 0.038 | 41 | 5070 |
| stripe P=8 lambda 4 | running | | | | | | | 3060 |
- Other branch 0.47(13) lower than the start branch (3.5 sigma): the optimizer pushing into the level crossing (both sides) was physical - the other occupation is better. rho differs by 20 % between the two homogeneous branches -> rho depends on the phi branch.
- Stripe P=16 higher by 0.58 / 1.04 (like 16x8 Hg: stripes higher), anisotropic rho (x across 0.061, y along 0.082), many phi_gap rejections.
- Sign: the lower the energy, the worse the sign (stripe 0.78, start branch 0.57, other branch 0.37).
- Caveat: test format, convergence limited; all three runs pushed against crossings.
- Card benchmarks (perf review): full iteration 5070 6.4 s vs 3060 13.7 s (2.1x; price 12 vs 5 cent -> about equal per work); chunk 64 vs 16 -10 % on the 3060.

### 18.12. --rho_a series of the existing Hg VAFQMC states (5070, 655360 samples each, A=0, fixed theta)
| state | phi gap | E | rho_a_x | rho_a_y | twist (retrained, A L = 0.4..0.8) |
|---|---|---|---|---|---|
| 8x6 s86_hom | 0.526 | -41.545(14) | 0.0780(10) | 0.0927(9) | rho_x 0.0786(5) |
| 8x6 s86_noaf | 0.231 | -41.503(25) | 0.1208(11) | 0.1006(16) | rho_x 0.1199 |
| 12x6 mc126 tau 0.5 | 0.362 | -62.077(23) | 0.1120(7) | 0.1156(9) | rho_x 0.1114(5) |
| 12x6 mc126 tau 0.375 | 0.397 | -62.068(28) | 0.1117(6) | 0.1161(13) | rho_x 0.1111(6) |
| 16x8 v168_hom | **0.0115** | -107.541(43) | **0.0623(17)** | **0.0902(20)** | rho_x 0.1099(8), rho_y 0.1310(19) |
- Healthy phi gap: rho_a = twist within 0.5-1 % -> no systematic ~3 % finite-A effect on 8x6/12x6 (the 16x16 t'=0 difference 0.0183 vs 0.0178 stays unexplained; the Phi^2 hypothesis is not confirmed).
- 16x8 v168_hom sits 0.0115 from a phi level crossing (trained without --phi_gap): rho_a 40 % below the retrained twist values. Near-degenerate phi -> response dominated by the crossing, branch-dependent (cf. 16x16: 20 % between branches); the retrained twist states probably moved to another branch. 16x8 needs a redo with --phi_gap on both branches.
- **Stripe P=8 (hg1616_st8, 3060, chunk 64):** E = -217.249(65), <s> 0.71, rho_x 0.0798(6), rho_y 0.0972(8), phi gap 0.062, 8 rejections -> level with the homogeneous start branch, 0.39(13) above the homogeneous other branch. Other phi branch of P=8 at t''0 + 0.05 (gap 0.092, overlap 103/107) queued on the 3060 after the 16x8 redo (next_st8B.sh).
- 16x8 branches: v168_hom learned alpha0 (-0.178, 0.161, D0 0.099) next to a crossing at D0 ~0.09; branch A (AF phi) D0 0.15-0.35 gap 0.07-0.11, branch B (paramagnetic phi) D0 0 gap 0.082. Redo running on the 3060 (next_168.sh).
- Branch check of the small clusters queued on the 5070 after the long 16x16 eval (next_branchB.sh): other occupation (one shell of 4 orbitals per spin) for 8x6 hom (-0.288,0.278,0.25) gap 0.052, 8x6 noaf (-0.233,0.269) gap 0.116, 12x6 tau 0.5 (-0.104,-0.049,0) gap 0.061; original format 2048 x 4, 240 it, phi_gap 0.03, rho_a 655k. Reason: on 16x16 the better branch was not at a crossing (gap 0.143) and had 20 % higher rho -> a large gap does not guarantee the best basin; the size series needs consistent branches.

### 18.12. evening: branch checks done
| state | branch A (old / start) | branch B (other occupation) | <s> B |
|---|---|---|---|
| 8x6 hom | -41.545(14), rho 0.0780/0.0927 | **-41.585(22)**, rho 0.0778/0.0849 | 0.38 (A 0.59) |
| 8x6 noaf | **-41.503(25)**, rho 0.1208/0.1006 | -40.605(122), rho 0.115/0.082 | 0.09 |
| 12x6 tau 0.5 | **-62.077(23)**, rho 0.1120/0.1156 | -57.14(31) (unstable, |g| 238) | 0.04 |
| 16x8 | old v168_hom at crossing -107.541(43), rho 0.062/0.090 (artifact) | A (AF phi) -107.411(84) rho 0.1089/0.1388 <s> 0.32; B (para phi) -107.474(238) rho 0.117/0.127 <s> 0.13 (test format) | |
| 16x16 hom | start branch -217.172(75), rho 0.1017 | **production other branch -217.656(65), rho 0.1204(9)/0.1211(9)**, <s> 0.29 | |
- 16x8 away from the crossing: rho_x 0.11-0.12, rho_y 0.13-0.14 = old twist values / NQS (0.101/0.133) -> VAFQMC-NQS agreement on 16x8 stands; the low rho_a of v168_hom was a crossing artifact.
- Pattern: the other occupation is equal or lower in E on 8x6 hom / 16x16 but always has a worse sign; on 8x6 noaf / 12x6 it is clearly worse (sign collapse).
- **Final 16x16 Hg (107+107 PBC, n 0.836): E = -217.656(65), rho = 0.121(1) stat**, systematic branch dependence ~20 % (start branch 0.102).
- 5070 destroyed after md5 pull (user).

### 18.12. transverse stiffness --rho_q (D vs rho_s, Scalapino-White-Zhang criterion)
- A_dir(r_perp) = A cos(2 pi m r_perp / L_perp): bond weights cos(...) at the bond midpoint in hop_derivs/build.dA (vafqmc_rho.mod_matrix), normalisation 4N<cos^2>; m=0 = --rho_a.
- Validation U=0 (ansatz exact): 8x6 x: 0.2734 / 0.1743 / 0.1045 (m 0/1/2), y: 0.2043 / -0.5393 / -0.7326 = independent free 2nd-order perturbation theory (code/free_transverse.py) exactly, zero variance.
- Free gas rho_T(q_min)/D (Hg, our fillings): 8x6 0.64 (x), 12x6 0.24, 16x8 0.48 (x) / 0.71 (y), 16x16 0.41; in the thermodynamic limit metal -> 0, SC -> 1. Shell gaps make the finite metal look partly superconducting -> the interacting ratio must be compared with the free one.
- Note: NQS (translation invariant) cannot do this (only the diamagnetic bound).

### 18.12. evening: pair correlations of the new states vs free gas (same estimator at U=0, exact)
| r | free 16x16 | VAFQMC 16x16 prod (x/y) | free 16x8 (x) | VAFQMC 16x8 A (x) | B (x) |
|---|---|---|---|---|---|
| 2 | 0.0493 | 0.0273/0.0276 | 0.0517 | 0.0252 | 0.0237 |
| 3 | 0.0162 | 0.0049/0.0048 | 0.0191 | 0.0054 | 0.0052 |
| 4 | 0.0030 | 0.0004/0.0002 | 0.0040 | 0.0005 | 0.0007 |
| 6 | 0.0010 | 0.0000/0.0001 | 0.0009 | 0.0000 | 0.0002 |
| 8 | 0.0022 | 0.0007/0.0005 | 0.0031 | 0.0007 | 0.0006 |
- VAFQMC P_d is below the free Fermi gas at all distances (r = 8: about 1/3-1/4): no pairing enhancement, correlations (AF) suppress d-wave pairs. Finite-size free gas already has P_d(8) = 0.002-0.003 (no uncorrelated part subtracted).
- Re-reading: the NQS plateau 0.004 on 16x8 Hg is only ~1.3x the free 16x8 value 0.0031 -> weak evidence for SC in NQS too.
- Stripe P=8 other branch (hg1616_st8B): E = -217.292(99), <s> 0.38, rho 0.107/0.113 -> 0.36 above the best homogeneous state.

### 18.12. late evening: transverse stiffness --rho_q (interacting vs free ratio rho_T(q_min)/D)
| state | D_x | rho_T,x | ratio x (free) | D_y | rho_T,y | ratio y (free) |
|---|---|---|---|---|---|---|
| 16x16 prod (3060) | 0.1211(12) | 0.0518(34) | **0.43** (0.41) | 0.1205(18) | 0.0443(44) | **0.37** (0.41) |
| 16x8 A (box) | 0.1109(10) | 0.0520(28) | **0.47** (0.48) | 0.1363(12) | 0.1008(18) | **0.74** (0.71) |
| 16x8 B (box) | 0.1066(38) | 0.0538(61) | **0.50** (0.48) | 0.1271(45) | 0.0877(87) | **0.69** (0.71) |
| 16x8 A, m=2 | | 0.0252(19) | 0.23 (0.26) | | 0.0941(17) | 0.69 (0.68) |
- **The interacting ratio equals the free-gas ratio in all cases (within 1 sigma, incl. m=2 and the x/y anisotropy).** The transverse response is that of a (renormalised) metal on a finite cluster: no Meissner enhancement beyond the finite-size shell effect. Together with P_d below the free gas: the stiffness rho ~0.12 of the VAFQMC states is a Drude weight D; no superfluid fraction detectable. Caveat: VAFQMC phi has no pairing channel (could underestimate pairing); NQS cannot do the transverse test (translation invariant).
- Box results copied to data/nqs/box1218/; 3060 secured (watcher pulled_ok).

### 18.12. night: BCS (Nambu) VAFQMC made usable (way 1)
- vafqmc_fast: Nambu variants (dense_of_n, propagate_E_n, eloc H - mu N with mu as a non-variational leaf + N_L); fused gradient for --nambu identical to the original path (4x4, 3 iterations E/|step|/|g|/kl identical), ~2x faster.
- mu feedback --n_target/--mu_gain (mu updated per iteration without recompiling, <N> and <H> printed); BdG gap guard (build.phi_gap for Nambu); f32 fix in the Nambu sweep (eye dtype).
- New generic options: --phi_occ (reject steps that change the occupied phi subspace, overlap < m - 0.5: catches jumps over a crossing that --phi_gap misses), --freeze key:idx, --set key:idx=val.
- First test 12x6 Hg APBC-x (nb126, box, 8 s/it): mu feedback reached <N> = 60.0 (mu ~1.6) by it ~100; <H> -61.3...-62.2 at <N> = 60 (canonical -62.077(23)); BCS Delta0 0.10 -> 0.02, propagator Delta -> 0, AF0 sign flip; at it 135 jump to <N> 54 (shell locking once the pairing is gone; phi_gap only checks endpoints) -> final eval (navg incl. jump) <H> = -61.891(45) at <N> 60.05.
- Running (box): Delta0 frozen 0 / 0.05 / 0.1 / 0.2, rest free, guards on (runnbscan.sh) -> is pairing energetically wanted on 12x6?

### Handoff 18.12. ~22:45 (i9 reboot)
- Box 192.168.2.4: runnbscan.sh (Delta0 scan 0/0.05/0.1/0.2, outputs ~/tmp/vafqmc/nbs_d*.out), done ~0:00, then powers off itself after 30 min idle. Results stay on the box -> wake with ~/tmp/3D-Bosons/wakegpu and read nbs_d*.out (grand canonical line: <H> at <N>; correct with E(60) ~ <H> - mu (<N> - 60)).
- No vast instances running (3060, 5070 destroyed after md5 pull).
- Next: evaluate the Delta scan (E(Delta0) at N=60 vs canonical -62.077(23)); if pairing is wanted: free run with --phi_occ, then --rho_q and --pair on the BCS state; if not: report "12x6 Hg does not want d-wave pairing in VAFQMC" and decide about 16x16.
- All code copied to code/ and committed; data/nqs/{v3060b,v5070,box1218} hold the results of today.
- **Nambu estimator exact with pairing (test_nambu_exact.py, Fock space, Jordan-Wigner, f64):** BCS state Delta0 0.3 + propagator d-wave field 0.25, random fields, 2x2 U 4 and 3x2 U 6: E_L(H - mu N), N_L and log-weight differences between configurations agree to 1e-14 (so far only Delta = 0 had been checked). Together with fused = original (4x4) the BCS energies are trustworthy.

### 19.12. ~00:00: Delta0 scan 12x6 Hg (BCS-state gap frozen, rest free incl. propagator d-field; mu feedback; 512 x 4, 150 it, eval 163840)
| Delta0 | <H> | <N> | mu_final | E(60) = <H> - mu (<N>-60) | <s> | Var(N) of the BCS state | GC penalty 1/2 (dmu/dN) Var, dmu/dN 0.04-0.08 |
|---|---|---|---|---|---|---|---|
| 0 | -62.012(36) | 60.000 | 1.60 | **-62.012(36)** | 0.65 | 0 | 0 |
| 0.05 | -61.626(49) | 60.018 | 1.42 | -61.652(49) (+0.36) | 0.56 | 9.4 | 0.19-0.38 |
| 0.1 | -61.851(43) | 59.762 | 1.19 | -61.569(43) (+0.44) | 0.49 | 8.1 | 0.16-0.32 |
| 0.2 | -61.116(59) | 59.921 | 1.35 | -61.010(59) (+1.00) | 0.41 | 10.0 | 0.20-0.40 |
- Delta0 = 0 reproduces the canonical -62.077(23) (0.065(43), shorter test format); no guard rejections in any run; propagator d-field grows with Delta0 (-0.04...-0.08), t'0 drifts positive in all paired runs.
- The grand-canonical penalty (Var(N) 8-10 already at Delta0 = 0.05) is as large as the energy cost for Delta0 <= 0.1 -> pairing could be neutral or favourable after number projection; Delta0 = 0.2 costs +1.0, clearly more than the penalty. Caveats: Var(N) of the unpropagated BCS state, dmu/dN only estimated (factor 2).
- Decision (user): implement way 2 (number projection P_N = 1/N_q sum_q exp(i phi_q (N - N0)), one-body diag phases in Nambu space, reweighting, fused-gradient rw factors, Fock-space validation).
- Files: data/nqs/box1219/ (nb126, nbs_d*). Box powered off, i9 to sleep afterwards.

### 19.12. positive control 1a: attractive Hubbard 4x4 PBC 5+5, U = -4 (data/attr44, i9 f64, 200 it, eval 102400)
- Code: attractive U in Nambu VAFQMC (charge-channel HS via a_d = sign(U) a; s-wave pairing), --pair_s (on-site pair correlations, Nambu Wick, conventions of arXiv:2610.06319); exact Fock tests (E, N, weights, <Delta^2>, projected and unprojected) 1e-13..1e-17; sweep detailed balance vs exact config sum (2x2) ok.
| state | <H> (N = 10) | <Delta^2> | P(0,0) | P(2,2) |
|---|---|---|---|---|
| A: no pairing (Delta0 = 0) | -32.491(7) | 0.02640(3) | 0.1723 | 0.0343 |
| **C: BCS projected N0 = 10** | **-32.635(8)** | **0.03683(4)** | 0.1791 | 0.0434 |
| reference ED / PQMC | -32.7336 (ED) | 0.036333 (ED) | 0.18382 | 0.04511 |
| free gas | | 0.015625 | | |
- Projected BCS reproduces <Delta^2> to 1.4 %, P(L/2) to ~4 %, E to 0.3 % (rest = short ansatz tau 0.5, n 4); unpaired ansatz misses pairing (-27 % in <Delta^2>). Grand-canonical BCS (B) lost the pairing (Delta0 -> 0) even here, was blocked by the guards and the mu feedback ran away -> GC-BCS is not a pairing detector on small closed-shell clusters; projection is required. --phi_occ is too strict for gapped BCS states (big Delta0 steps through 0 look like occupation jumps).
- Reweighting sign of the projection 0.68 (4x4).
- **Calibration of the transverse test on the attractive 4x4 (U = -4, 5+5, q_min = pi/2):** Nambu dA (up block dK, d block -dK^T, pairing block fixed = Meissner) + make_rho_local_n (projected/unprojected); FD check 1e-10 (unprojected), projected 1e-6..1e-4 (roundoff-limited, error falls with larger FD step).
| state | D (rho_a) | rho_T(q_min) | rho_T / D |
|---|---|---|---|
| free gas (U = 0), independent check | 0.1875 | -0.0625 | -0.33 |
| A: no pairing (U = -4) | 0.1695(2) | -0.0356(3) | -0.21 |
| **C: projected BCS (U = -4)** | 0.1644(2) | **+0.0226(1)** | **+0.14** |
- A real condensate shifts rho_T/D far away from the free value (+0.47) and changes its sign; the unpaired correlated state stays close to free (+0.12). Large q_min on 4x4 (q xi ~ 1-3) keeps the SC ratio well below 1. -> The Hg result "rho_T/D = free ratio within 1 sigma" (16x16 0.43/0.37 vs 0.41; 16x8 0.47/0.74 vs 0.48/0.71) means: no superfluid fraction visible with these ansaetze. Caveat: Hg was measured with the canonical (unpaired) ansatz; a projected BCS check on Hg follows (nbp scan).
- **Projected optimisation: step size was the problem (19.12. afternoon).** 8x8 attractive with lr 0.3 / maxstep 1 drifted to a mean-field-like BCS state (c 1.0 -> 0.57, propagator t 0.98 -> 0.54, Delta_prop -> 0.36; E -166.05 at it 1 -> -165.037(8), <Delta^2> 0.050 (+25 %), P(4,4) 0.0466 (+33 %)). Weighted projected SR metric (--nproj: O = d log|w_proj|/dtheta, weights |w_proj|/|w_sampled|; implemented) alone does not help (4x4: |step| ~10, E -32.569); flat metric directions. **maxstep 0.05, lr 0.1** fixes it: 4x4 projected BCS **E = -32.738(10)** (exact -32.7336, 0.4 sigma), **<Delta^2> 0.03660(7)** (ED 0.036333, +0.7 %), **P(2,2) 0.04505** (PQMC 0.04511), P(0) 0.18351 (0.18382). Use maxstep 0.05 for all projected runs.
- **Correction transverse calibration:** converged near-exact SC state rho_T/D = -0.0079/0.1575 = **-0.05** (not +0.14; that came from the over-paired unconverged state). Free -0.33, unpaired correlated -0.21 -> SC shift vs free +0.28, unpaired +0.12 (errors 0.002). Hg shift 0.00 +- 0.06 -> a superfluid weight of attractive-model strength would be visible, a ~10x weaker one not; q differs (4x4 pi/2 vs 16x16 pi/8).
- **Positive control 1b: attractive 8x8 PBC 28+28 (n 7/8), U = -4, projected BCS (N0 56, Nq 12), maxstep 0.05, lr 0.1, 150 it (box, ~1 h):** **E = -166.348(15)** (varbench/AFQMC -166.479(5), +0.08 %), **<Delta^2> = 0.04234** (ref 0.039943, +6 %), **P(4,4) = 0.03820** (ref 0.035082, +9 %), P(0) 0.1862; reweighting sign 0.20. First run with lr 0.3 / maxstep 1: E -165.037, <Delta^2> 0.050, P(4,4) 0.0466. -> Positive control passed: long-range pairing clearly detected; residual = short ansatz (tau 0.5, n 4) slightly over-pairing on 8x8. Data: data/attr88/.
- **Fused gradient for the number-projected Nambu path (vafqmc_fast.make_eloc_E_n_proj, local_proj):** sampling with the unprojected |w|, rw = |w_proj|/|w_unproj| inside the per-sample function (stop-gradient on the sampling weight), gA/gB from d Re(E s rw), d Re(s rw); SR metric from O = d log|w_proj| weighted by rw. Identical to the original projected path (4x4 attractive, 3 iterations E/|step|/|g|/kl identical). Box 12x6 Hg projected (Nq 10, 512 x 4): **11.4 s/it vs 32 s/it (2.8x)**.
- **d-wave P_d for Nambu states (vafqmc_nambu.pd_from_M, eloc.pair for GC and projected; same convention as the canonical --pair):** exact in Fock space (4x4.. 4x2, U = +-4, with pairing, projected) 1e-15. --pair now works with --nambu (GC and --nproj).
- Ready for the Roth et al. test (12x12, U = 4, t' = 0, delta = 1/6): projected d-wave BCS with fused gradient, P_d, rho_a/rho_q, maxstep 0.05.

### 19.12. evening: Hg projected Delta0 scan (box) and Roth et al. test (vast 3080, data/nqs/v3080c)
- **Hg 12x6 APBC-x 30+30, U 8, t' -0.19, t'' 0.18, projected BCS (N0 60, Nq 10), Delta0 fixed (--freeze alpha0:4), eval 163840:** <H>(N=60) = -61.918(67) (Delta0 0, sign 0.49), -61.916(56) (0.05, 0.28), -61.884(99) (0.1, 0.15), -61.397(134) (0.2, 0.08); canonical unpaired -62.012(36). -> pairing up to Delta0 0.1 energetically neutral, 0.2 clearly worse; no energy gain from d-wave pairing on Hg 12x6.
- **Roth test (12x12 PBC, U 4, t' 0, 60+60, open shell 57 + 3/4 of a 4-fold shell; Roth: "periodic boundary conditions", HFPS NQS, variational):** projected d-wave BCS (N0 120, Nq 16), maxstep 0.05, lr 0.1, 150 it, 28 s/it on the 3080. R1 (Delta0 start 0.2): **E/N = -1.07811(21)** (81920 samples, sector weight 0.32) vs Roth SC -1.0751(1) (best start Delta0 0.5; 0.2 start: -1.0737(1)), stripe -1.0700(2) -> 0.003/site (14 sigma) BELOW Roth's best variational energy.
- **f32 check (vafqmc/check_f32_nambu.py, R1 params, 64 identical configs, box 1070):** |E_L(f32) - E_L(f64)| median 1e-5 (of 154), log w 3e-5, no phase flips; reweighted estimator differs by 3e-5 total = 2e-7/site -> f32 bias negligible.
- **R1 stiffness:** rho_a (D) 0.1523(1)/0.1522(1), rho_T(q = 2pi/12) 0.0053(1)/0.0052(0) (x/y) -> rho_T/D = +0.035. Free gas 12x12 PBC 60/spin (plane waves, shell 3/4 occupied; closed-shell APBC-xy cross-check 0.2003/0.0006): D 0.1999, rho_T -0.0121, **ratio -0.060** -> shift +0.095 (4x4 attractive: SC +0.28, unpaired +0.12). Not conclusive alone; unpaired calibration run (Delta0 0.02 fixed, propagator Delta 0, mu0 on the shell, t'0 t''0 fixed) queued as roth_free.
- **OOM fix:** the eval estimators (--pair, --pair_s, --corr, --h2) vmapped over all chains x Nq phases (512 x 16 x 288^2 complex64 = 5.06 GiB per buffer) -> "INTERNAL: No valid config found!" on the 3080; now chunked with --chunk (cvmap), identical results (4x4 test chunk 1 vs 64 bitwise). Eval timing 12x12 projected: ~20 s per measurement (512 samples) for --rho_a --rho_q 1 at chunk 4.
- **Roth filled stripe (box 1070, data/nqs/box_roth; canonical VAFQMC --stripe 12 = spin period 12 / charge period 6, Roth: lambda_c(s) = 1(2)/delta, init U0 3 Delta0 0):** 4.8 s/it, <s> = 1.000. Branch A (rst12, start m0 0.5 v0 0.2, 300 it): **E/N = -1.07756(21)**, sm0 profile changes sign once over 12 columns (2 AF domain walls), S(q) max at (pi +- 2pi/12, pi) 0.473 vs (pi,pi) 0.346, Sz_i +-0.069, n_i 0.821..0.846, no visible N(q) peak; ended at the phi_gap guard (gap 0.032). phi scan: crossing at t'0 ~0.37 / t''0 ~0.07 -> branch B (gap 0.073, 3 of 60 orbitals swapped, same subspace from both sides). Branch B (rst12B, from rst12 with t'0 0.40, 300 it, 112 guard rejections): **E/N = -1.07801(21)**, weaker stripe (Sz +-0.041, S(q) peak 0.404). P_d(6,0)/(0,6): A 7.4e-4/1.1e-4, B 6.9e-4/1.4e-4; free gas 12x12 2.0e-4 (our P_d includes the disconnected G.G part; Roth subtracts the normal part).
- **Roth comparison (E/N):** VAFQMC projected d-BCS -1.07811(21), stripe B -1.07801(21), stripe A -1.07756(21); Roth HFPS SC -1.0751(1), stripe -1.0700(2). Both our states 0.003 (SC) / 0.008 (stripe) below Roth; **SC and stripe degenerate within 0.0001(3)** (Roth: SC lower by 0.005). Both stripe branches push into phi level crossings (the fixed-occupation Slater wants fractional occupation; BCS provides it naturally).
- **R2 (Delta0 start 0.5), split evals (81920 samples each):** pair eval E/N -1.078300(25), rho eval -1.078015(22); R1 pair -1.078208(17), rho -1.078108(21) -> SC average **E/N = -1.07816(11)**. R2 D 0.1539, rho_T 0.0055, ratio 0.036. P_d(r = 4/5/6, x = y): R1 2.37/2.19/2.16e-3, R2 2.45/2.27/2.24e-3 (free ensemble 3.9/1.9/2.0e-4). Pair eval chunk 32 vs 8: ~11 vs 13 min measurement.
- **Unpaired calibration roth_free (Delta0 = 0.02 fixed d-wave, propagator Delta 0, mu0 -0.26795 on the shell, t'0 t''0 fixed; 150 it):** E/N -1.076691(24) (rho eval) / -1.076823(24) (pair eval), sign 0.32; D 0.1600/0.1599, rho_T 0.0058/0.0059 -> **ratio 0.036 (= SC)**; **P_d plateau (0,6) 4.4e-3 (2x the trained SC)**.
- **Consequence: on 12x12 at 60+60 the open shell (3 pairs in 4 states) is coherently paired by an arbitrarily small Delta0 -> projected shell-pair state with a large finite-size P_d plateau and the same rho_T/D shift as the trained SC.** The free-gas ensemble average (mixed state) was the wrong reference. Neither the P_d plateau nor the transverse test distinguishes SC from this shell effect here. Robust: trained pairing lowers E by 0.0014(1)/site (~0.20(5) total) vs the frozen shell-paired state; even the frozen state is below Roth's SC (-1.0751) -> Roth's NQS is not converged. Hg (P_d below free, no pairing gain) is unaffected: a shell effect would raise P_d. SC tests need closed shells / no degenerate Fermi shell, or a size series.

### 20.12. night: closed-shell test 12x12 APBC-x 58+58 (U 4, t' 0; vast 3080 data/nqs/v3080d, box data/nqs/box_cs)
- Closed shells 12x12 t' 0: PBC none for 56..68/spin; APBC-x 58 (gap 0.068, n 0.806) and 62 (0.096, n 0.861); APBC-xy 60 (gap 0.52, insulator-like, rho_T/D 0.003). Hg hopping: APBC-x 58 closed (gap 0.036), 62 open. Free gas APBC-x 58: x (twist along the APBC direction) D 0.1869 rho_T -0.0533 (ratio -0.285); y D 0.2073 rho_T +0.0112 (+0.054). Free P_d closed shell (0,6) 1.7e-3 (finite-size Friedel part; P_d at r <= 6 on 12x12 is no SC indicator without subtracting G.G).
- mu0 must be chosen for <N>(BCS start) = N0 (gap midpoint -0.448 gives <N> 122 at Delta0 0.2, sector weight 0.002): Delta0 0.2 -> mu0 -0.52322, 0.02 -> -0.45892 (62: -0.42053 / -0.37521).
- **Canonical reference cs_can (sign-free, <s> 0.995, 300 it, 1.9 s/it on the 3080): E/N = -1.09464(17) / -1.09488(19)**; rho_a_x 0.1420, rho_T_x -0.0425 (ratio -0.30, free -0.285); rho_a_y 0.1557, rho_T_y +0.0074 (+0.048, free +0.054) -> free-like metal in both directions. P_d (0,6) 1.34e-3, (6,0) 2e-5. Final params: t 1.64, c 1.38.
- **Projected Nambu runs fail on the closed shell:** cs_sc (Delta0 start 0.2) and cs_free (Delta0 0.02 fixed): <s> -> 0.000-0.005. v1: propagator mu drifts freely (near-gauge for the projected state, shifts the sampled N distribution); v2 (alpha:4 frozen + --sign_target 0.1): cs_free again <s> 0 once propagator t -> 1.9, c -> 1.4. The canonical optimum converted 1:1 into the Nambu ansatz (code/can2nambu.py, Delta0 0.02): <H> -157.87(8) vs canonical -157.65(3), **<s> = 0.002** -> the unprojected-weight sampling + reweighting breaks down for strong propagators; projected runs stay at E/N ~ -1.0897 (far above canonical). cs_sc: Delta0 0.2 -> 0.15 (it 60, <s> 0.16 early) -> 0.038 (it 80).
- **Key observation (open-shell Roth runs re-read): R1 and R2 trained Delta0 from 0.2 / 0.5 down to 0.019 / 0.020 (propagator Delta -0.016)** = the value frozen in roth_free. The "SC" states were shell-paired states from the start; the 0.0014/site gain over roth_free comes from the stronger propagator (t 1.04 -> 1.28..1.38, c 1.08 -> 1.20..1.25; roth_free had mu0 frozen on the shell), not from pairing. -> No evidence for bulk d-wave pairing at U 4, t' 0, delta ~1/6 in our VAFQMC; Roth's 12x12 signal (open shell, p(k) peaked on the shell, fitted Delta ~0.01) is consistent with the same shell effect.
- Open technical issue: number-projected sampling should use |w_proj| (Nq x cost) instead of reweighting from |w_unproj| when <s> << 1/Nq.

### 20./21.12.: closed-shell Roth result, twist tool, Xu test (U 8, t' -0.2, delta 1/8) on 12×12 and 16×8
- **Code (all exact-tested, commits 3812959 … e4c52fe):** projected sampling (`--psample`, per-q delayed Green's-function updates `--kdelay`; exact vs enumeration 0.1 sigma); propagator-mu gauge centring `--mu_center` with aliasing-edge warning (Nq 8 at U 8 locked onto N0+16 -> E/N -0.49; use Nq 16); 2D twist + pair winding in the Nambu ansatz (`--tsx/--tsy/--wind`, uniform gauge, co-moving P_d; Fock tests 1e-10…1e-15); vertex part `P_d - P_d[GG]` from the measured G(r); stiffness d<J>/dA around a twisted base (persistent-current term; U=0 test vs FD 2e-7); stripe profiles in the Nambu ansatz (`--nambu --stripe`, E_L = canonical stripe 1e-14); can2nambu.py (twist, stripes), mu_twists.py.
- **Positive control (attractive 8×8, U -4, a88b, fixed params):** E(theta_x) for pair winding n=0/1: two mirror parabolas crossing at theta = pi/2 (-165.61/-165.60) -> h/2e; curvature rho_s ≈ 0.14 vs adiabatic rho_a 0.164.
- **Roth model, closed shell 12×12 APBC-x 58+58 (box, data/nqs/box_ps):** canonical E/N -1.09476(17)/-1.09488(19); projected BCS from the canonical optimum with pairing free (c2n_sc) -1.09519(30)/-1.09472(20), Delta0 0.020 -> 0.008, rho_T,x -0.029 (canonical -0.043, free -0.053) -> **no pairing gain**. Fresh BCS start (bcs_sc) stuck at E/N -0.969 (discarded).
- **Xu point, 12×12 (3060, data/nqs/v3060t):** canonical PBC 63+63 E/N -0.7345(8) (Rende Pfaffian NQS -0.74425: VAFQMC L=4, tau 0.5 is 1.3 % high at U 8). Projected d-BCS (Nq 16, mu centring, trained at twist (0.222,0.062)) vs normal (Delta 0, mu0 in each twist gap), 10 twists in the irreducible wedge: **dE/N = -0.0066(8)** (all 10 negative, -0.003…-0.013), **P_d^vert plateau (|r| >= 4) BCS 0.00307(6), normal 0.00005**; BCS sign 0.04–0.08 (normal 0.34–0.43). Twist-averaged E/N normal -0.7359, BCS -0.7425.
- **Xu point, 16×8 (3090, data/nqs/v3090x):** canonical APBC-y 56+56 E/N -0.7308(14). Same protocol (BCS evals with burn-in centring, 160 meas.): **dE/N = -0.0027(20)**, **plateau BCS 0.00118(12)** (normal 0.00013) ≈ Xu's 4 Delta_d^2 = 0.0012 (0.8–1.6e-3; Delta_ij = our b_ij -> P_d(inf) = 4 Delta_d^2). BCS sign 0.03–0.05: intrinsic to the projected paired state at U 8 (psample 0.056, Delta_prop=0 0.044, no correlation with the free gap of the twist); un-centred evals 0.011.
- **Stripes (canonical):** 16×8 APBC-y: spin period 16 (filled) E/N -0.73516(33), **spin period 8 (half-filled, charge period 4) -0.74711(43)** = 0.016 below homogeneous, ~0.010 below the homogeneous BCS -> on 16×8 the relevant competition is stripe vs stripe+pairing (test ysb running). 12×12: x-stripes leave ±k_y degenerate with 63 (odd) per spin (phi gap 0, all steps rejected) -> rerun with theta_y = 2pi·0.13 (xs12t, + homogeneous xht at the same twist).
- **Throughput:** two jobs on one 3090 give 1.05× total (eval 0.62, training 0.43) -> run sequentially. 3060 is power-capped (130 W, 1687 of 2160 MHz); memory controller 50–95 %.
- **Open:** stripe+BCS 16×8 (ysb vs ysn), 12×12 stripe at twist, twist-averaged rho of paired vs unpaired (both sizes, running), BCS retrain with adaptive batches (sign/quality), third size 16×12 only if sign allows.
- **21.12. afternoon:** stripe stiffness (lokal, x across / y along): 16×8 homogeneous 0.070/0.069, filled stripe 0.008/0.010, half-filled stripe -0.003/0.026; 12×12 at twist (0,0.13): homogeneous 0.072/0.072, stripe 0.013/0.021, stripe+pairing 0.018/0.024 (E/N -0.74190(49)). **Transverse test 12×12 (TITAN Xp ×2, 10 twists): paired rho_T = +0.0153(20)/+0.0139(23), unpaired -0.0033(9)/-0.0031(7) (free -0.006/-0.003)** -> superfluid weight tied to pairing visible on 12×12 (homogeneous BCS). Overview: notes/ergebnisse_xu_punkt.md (+PDF). Hardware: TITAN Xp ≈ 3060 per card; 3090 ≈ 1.6× 3060.
- **21.12. production state:** all VAFQMC runs up to 21.12.2026 used code commit `490668c` (tag `vafqmc-produktion-2026-12`, code identical to `275b45d`); later commits b9bd64e/4a69186 change only docstrings/help texts, plus an assert for --nambu --apbcy.
- **21.12. cleanup:** backups `nqs_sbp.py.bak_1205/_1205b/_1207`, `nqs_sbp_v6.py.bak` removed from code/ (still in commit de48629: `git show de48629:code/nqs_sbp.py.bak_1205`); job scripts copied to `code/runs/<dir>/`, vast tools to `code/vast/`, Hg1201 DFT/Wannier/cRPA inputs versioned in `hg1201/`, environment files `code/environment*.yml`.
- **21.12. commit hashes:** all hashes in this journal up to the move to GitHub refer to the archived local history (`../ahm-git-archiv`, see `betrieb.md`, „Sicherung und Versionen“).
- **21.12. sign vs gap (code/gap_sign.py, existing evals, no new runs):** per-twist <s> vs free single-particle gap at the Fermi level (0…0.076) and vs number of levels within ±0.1: no significant correlation in any series (12×12 BCS/normal, 16×8 BCS/normal; Spearman |r| ≤ 0.45, all p ≥ 0.07). <s> is set by the state type: normal 0.32–0.39, BCS 0.04–0.07 (factor 6–8), and decreases with the BCS gap Δ0 (12×6 scan: 0.65/0.56/0.49/0.41 for Δ0 0/0.05/0.1/0.2; Roth closed shell canonical 0.995 vs BCS 0.48). Propagator pairing is not the cause (16×8 Δ_prop = 0: 0.044 vs 0.035).
- **21.12. sign vs number variance (code/dn2_sign.py, no new runs):** Var N of the bare BCS state phi_MF separates paired (Var 4–15) from unpaired (0) states and thus the factor 6–8 in <s>, but does not order the paired states: per twist (same parameters) Spearman −0.72 on 12×12, +0.77 on 16×8 (10 distinct twists each, opposite signs) -> no consistent law. The 12×6 Δ0 scan was grand canonical **without projection** and <s> still fell 0.65 -> 0.41 -> the sign loss comes from the pairing in the state itself, not only from cancellation in the number projection. On 16×8 the bare BCS state is centred 6–12 particles below N0 (the propagator-μ centring corrects the sampled state); a better variable would be the N distribution of the propagated, sampled state.
- **21.12. (user):** sign-vs-gap question postponed (was a quick check whether a simple law exists; it does not).
- **22.12. stiffness of stripe + pairing (box 1070 Ti, ~4 h for 4 evaluations, data/nqs/box_ysb, code/runs/box/run_ysb_rho.sh, run_xsb_rhoT.sh):** 16×8 P=8 paired: rho_a 0.0010(4)/0.0295(5), rho_T 0.0006(7)/0.0292(7); unpaired: rho_a -0.0025(2)/0.0261(5) (reproduces ys8r), rho_T -0.0011(3)/0.0272(5). 12×12 P=12: rho_T paired -0.0011(5)/0.0046(8), unpaired -0.0039(7)/0.0057(5). -> pairing changes rho_T by <= 0.003 (homogeneous +0.018): no clear Meissner part on the stripes; along the stripes rho_T > 0 already without pairing -> only the paired - unpaired difference is meaningful. One twist, one q. xsr (<s> 0.034) had run without --mu_center; with it 0.35.
- 22.12.: stiffness table in ergebnisse_xu_punkt.md corrected (homogeneous BCS 12×12 0.061/0.060 over 10 twists; 0.058 was an intermediate value).
- **22.12. q damping of rho_T (mean field, code/bdg_rhoT_q.py, bdg_rhoT_protocol.py):** clean d-wave BdG state (T = 0, fully superfluid, tp -0.2, n 0.875): K_T(q)/K_dia at q = 2pi/12, /24, /48, /96: 0.26/0.43/0.61/0.76 for D0 0.059, 0.10/0.23/0.39/0.56 for D0 0.024; formula = real-space FD to 1e-6 at zero twist. In the exact VAFQMC protocol (same twist for both spins -> pair momentum, trained alpha0, 10 twists): 0.22(1) for D0 0.059, positive at 10/10 twists; normal -0.04, 0/10 (a first version gave 0.01: wrong orientation of the pair winding in the check script, not in the production code: there winding +1 has the largest gap, verified). Measured 0.24(3), 10/10 / -0.05 -> the visible 25 % do not mean that only 25 % is superfluid; compatible with full superfluidity, not a proof (0.46 expected if the effective D0/t were 0.156). Elongated cell of equal area (code/bdg_rhoT_elongated.py): at the 4 PBC/APBC points 12×12 0.25 -> 24×6 0.44 (24×12 0.43), 18×8 0.36 -> test of the q dependence at unchanged N.
- **22.12. NQS tutorial (notes/tutorial_nqs.md/.pdf, code/fig_nqs.py):** 4×4 5+5 U 8 example on the i9 CPU (code/runs/i9/run_tut44.sh, data/nqs/tut44; d 16, 2 layers, 2 heads, 600 it): E −17.4936(14) (ED −17.5104), --slater −17.4887(13) with the smaller variance (0.105 vs 0.136); current rho 0.1408(14) / 0.1379(7) at A 0.1 / 0.2 vs ED slope 0.134 / 0.130. nqs_sbp.py: --help grouped, help text for every option, header rewritten; parser (67 options) and code after it unchanged, short run old = new. SPRING was never used in the run scripts (docs corrected: plain MinSR).
- **22.12. sign test 24×6 (box, data/nqs/box_elong):** paired state xb transferred without training, 63+63: <s> 0.078–0.087 at the 4 PBC/APBC points (12×12: 0.068–0.101) -> rho_T measurement at q = 2pi/24 vs 2pi/12 started 12:35 (run_elong_rho.sh, 8 evaluations).
- **22.12. correction, factor c in ergebnisse_xu_punkt.md section 3:** T_c had been estimated with c 0.9 (s wave, fully gapped); for d wave our own values are c_d 0.3–0.5 (experiment T_c/J 0.39). Corrected: homogeneous paired 0.061 -> 100–160 K, stripe + pairing 0.021 -> 35–55 K (not ~100 K); required stiffness = experimental J 0.036 (74 K) / 0.046 (97 K), not 0.016 / 0.021. Experiment lies between the two states.
- **22.12. c_d is not a constant (kt_rg_qp.py, Delta0 = 39 meV fixed, t_eff = rho/0.254):** rho 0.12 / 0.061 / 0.021 / 0.015 -> c_d 0.28 / 0.41 / 0.62 / 0.68 -> T_c ~180 / 130 / 70 / 55 K; controls with measured J 0.036 / 0.046: c_d 0.52 / 0.46 -> 99 / 114 K (exp. 74 / 97: model 15–35 % high; rho(0) now from T -> 0, the finite difference at T = 0 had an outlier at Db 0.1168: c_d 0.482 instead of 0.463). Replaces the fixed band 0.3–0.5 of the previous entry for the small stiffness of the stripes.
- **22.12. positive control of the q damping from stage 2 DQMC (U −4, n 0.5, T 0.1):** transverse q_min estimator / uniform = 0.71 / 0.72 / 0.76 / 0.88 for L 8/10/12/16 in a proven superconductor.
- **22.12. DQMC tutorial (notes/tutorial_dqmc.md/.pdf, code/fig_dqmc.py):** example 4×2 vs ED (code/tut_dqmc_runs.sh, tut_dqmc_compare.py, data/tut_dqmc; 4 runs ~1 min; all 12 extrapolated values within 1.3 sigma).
- **22.12. structure tutorial (notes/tutorial_struktur.md/.pdf, code/fig_struktur.py) and hg1201/run_chain.sh:** whole chain from the versioned inputs in an empty directory, 986 s: t 0.4614 eV, t'/t −0.1899, t''/t 0.1810, spread 4.2938, E_F 10.4058 eV = November values. t, t', t'' alone reproduce the Wannier band within 0.16 eV (band width 4 eV). README/announcement corrected: cRPA is done (U not converged), U = 8 is a choice.
- **22.12. overall text rewritten (notes/weg_hg1201_tc.md/.pdf, code/fig_kette.py):** short version, chain, result T_c(rho) with the two Xu-point states bracketing the measured stiffness, mechanisms, dead ends, confidence per link, checks (appendix A).
- **22.12. new stiffness tutorial (notes/tutorial_steifigkeit.md, replaces tutorial_steifigkeit_hg1201.md of 8.12.; code/tut_steifigkeit.py, fig_steifigkeit.py):** mean field, same band: uniform stiffness metal 0.193 / superconductor 0.191 / 0.186, transverse at wavelength 240: 0.000 / 0.170 / 0.179.
- **22.12. d-wave factor (notes/tutorial_dwelle.md; code/kt_rg_qp.py now standalone with --rho/--gap, fig_dwelle.py):** self-consistent t_eff: c_d 0.611 / 0.508 / 0.458 / 0.405 / 0.283 for rho 0.0211 / 0.036 / 0.046 / 0.0603 / 0.12 -> 69 / 98 / 113 / 130 / 182 K. Range for gap 30–50 meV and vortex core energy x0.6–1.5: stripe 54–80 K, homogeneous 110–146 K; Xu band instead of Hg band −3 %.
- **22.12. literature list (notes/literatur.md/.bib/.pdf):** 115 papers + software, metadata from Crossref/arXiv.
- **22.12. box queue changed (user):** after the running 12×12 evaluation only 24×6, current along y (new option --rho_dir), every point twice (code/runs/box/run_elong_rho3.sh). First 24×6 block (-0.5,-0.5): rho_a_y 0.080(18), rho_T_y 0.020(12) at <s> 0.080 -> single-block error too large, hence the doubled statistics.
- **22.12. review of the tutorials (subagent, 25 findings), corrected in all texts:** (1) the energy gain of pairing at the Xu point (-0.0066(8)) was not a fair comparison: the paired state xb had 150 more iterations with all parameters than the normal state xn; the texts now rest on the transverse response and the plateau. Control running (code/runs/v3060d/job3060d.sh: normal state trained 150 iterations from xc and from xb without pairing, PBC and 10 twists). (2) Hg on 12×6: only strong pairing is excluded, weak pairing undecided. (3) Gaps now quoted as the maximum gap (VAFQMC parameter Delta0 = a quarter of it). (4) The 74 K sample (arXiv:1304.6415) is only called "moderately underdoped" by its authors; p ~ 0.11 is our estimate from the T_c parabola. (5) Stripe energies pooled over all evaluations: normal -0.7408(3), paired -0.7416(3). (6) vafqmc_par.py: VAFQMC_QR=2 is now the default for --f32 / --nambu (without it float32 Nambu runs are silently wrong: 4×4 <N> 9.982(1), E 1 % too low; all production runs had it set).
- **22.12. new introduction (notes/grundbegriffe.md/.pdf, code/fig_grundbegriffe.py):** material, Hubbard model with a two-site example, orders of magnitude, gap, stiffness, twist, methods, how to read the numbers, reading order, glossary, symbols; linked from all tutorials. PDFs are now built with `-f markdown-implicit_figures` (figures stay next to their captions; code/build_notes.sh).
- **22.12. figures for the Xu-point results (code/fig_xu.py, plotted numbers in code/ref/xu_fig.json):** stripe map 12×12 / 16×8 (holes per stripe and unit length 0.75 / 0.50), pair plateau (homogeneous 2.6 times Xu et al.; the unpaired stripe already has 0.0006), transverse response at the 10 twists. notes/ergebnisse_xu_punkt.md starts with a plain summary; production state moved to the end.
- **22.12. d-wave tutorial: how T_c is read off (fig/dwelle_sprung.png; flow() in code/kt_rg_qp.py):** stiffness with vortices for rho 0.046 t, gap 39 meV: 113 K at 2T/pi (0.29 rho(0); quasiparticles only 0.51), without vortices 150 K. fig/dwelle.png now shows the renormalised curves; the block-phase Monte Carlo crosses 2T/pi at the same point. Figure data moved to code/ref/dwelle_fig.json.
- **22.12. stiffness tutorial:** figure uniform vs transversely modulated field (code/fig_feld.py -> fig/steifigkeit_feld.png), origin of the factor 2, table of names (D / rho_a / rho_s0, rho_T, rho_s, frozen bound), rule of thumb for the visible fraction.
- **22.12. structure tutorial:** crystal -> plane -> model figure, hopping elements against distance (4th term 19 meV, next plane 7.8 meV) and Fermi lines for t / t,t' / t,t',t'' (code/fig_kristall.py, no DFT output needed); short explanations of DFT, Gamma/X/M, screening.
- **22.12. small examples to follow by hand (code/tut_klein.py, seconds, numpy/scipy only):** NQS tutorial 2.4 two sites with one parameter (local energies, variance zero at g = 0.236, training steps); VAFQMC tutorial 2.1-2.3 projection on eight sites (tau 0.5: > 99.9 % of the gain), one-site check of the auxiliary field, one layer with free step lengths 99.3 % against 10 % with equal steps; 4x4 CPU example in section 5: -17.504(7) / -17.510(6), exact -17.5104.
- **22.12. control for the pairing gain:** xcB (parameters of the paired state without pairing) could not be trained: its staggered field 0.151 closes the phi_MF gap, all 150 steps rejected. Replacement xcC (phi parameters of xc) queued on v3060d.
- **22.12. examples and figures without raw data:** code/ref/ now holds the plotted numbers of all tutorial figures and seven trained states (code/ref/params, input for --init), ~0.1 MB, collected by code/make_ref.py, described with evaluation commands in code/ref/README.md. All fig_*.py, tut_*.py run in a copy that contains only the public files; tut_dqmc_compare.py falls back to the stored DQMC results.
- **22.12. second look of the reviewer (on 81f3bfc):** 21 of 25 errors settled; rest and eight further small ones corrected (Drude weight vs stiffness in grundbegriffe, scope of the P_d recipe, one twist against ten, shell variables and line breaks of the commands). DQMC tutorial 3: vortices with energy/entropy estimate and figure (code/fig_wirbel.py); shell tutorial: introduction with noble gases, reading guide, Roth case moved to section 7. Control run extended: local and transverse stiffness of xcA at the 4 twists of xnr_*.
- **22.12. texts streamlined:** ergebnisse_xu_punkt.md sections 2-3 rewritten (shorter, one wording: homogen/Streifen, gepaart/ungepaart); the duplicate Xu tables in tutorial_vafqmc.md section 9 replaced by one table per observable plus link; the explanation why only a quarter of the stiffness is visible now stands only in tutorial_steifigkeit.md section 4 (24(3) % measured, 22(1) % mean field), other texts link there. Energies follow after the control run.
- **22.12. sign test 24x8 queued on v3060c** (next_sign248.sh; paired state, 84+84, points (0,0) and (-0.5,-0.5), energy and P_d): mean field expects a visible fraction of 0.44 as on 24x6, with an unpaired background of only +0.02..+0.06 at all four points (24x6: -0.22..+0.18). Estimated <s> 0.034.
- **22.12. outside look (subagent, fresh context) on combining NQS and VAFQMC / the sign problem** (report summary; scripts in private/): direct products (network x VAFQMC amplitude, mixed estimators) do not help, the sign moves into the field sum of the amplitude. Three levers on <s>: penalty in the training (`--sign_target`), correlated field weights p(x) = exp(K sum x_i x_j) (new: `--jfield`), softer particle-number projection. Our projected "<s>" also contains the fraction of the weight in the sector N0, so 1/<s>^2 overestimates the cost (measured on 12x12: paired/unpaired energy error ratio 3.2, cost x10, not x36).
- **22.12. `--jfield m` (code/vafqmc.py field_lw/field_flip):** positive nearest-neighbour (m = 2: + diagonal) coupling of the Ising fields per layer; one wave function, everything stays variational. Tests: code/test_jfield.py (2x2, Fock space = enumeration to 1e-8; sweeps of both ansaetze within 2.5 sigma), both gradient paths equal to 1e-11, without the option bit-identical to before. GPU tests queued on the box: code/runs/box/run_sign.sh (xcK, xcS, xcKS; sg_*; gc_*).
- **22.12. fair energy comparison at the Xu point, 12x12, 10 twists (control run v3060d, xcA = unpaired state with the same 150 extra iterations as the paired one):** paired - xcA = **-0.0041(6)** (all three evaluations of xb per twist pooled; -0.0048(8) with the first ones only), negative at 10/10 twists; xcA - xn = -0.0019(4). Means: paired -0.7416(4), xcA -0.7375(4) (<s> 0.18), xn -0.7356(1) (<s> 0.39). PBC: xc -0.7350(5), xcA -0.7379(11), xcB -0.7388(11) (untrained, closed gap). The old value -0.0066 is withdrawn. Second start xcC follows. Homogeneous paired and striped paired (-0.7416(3)) are now level. Texts updated.
- **22.12. literature check at the source (Chen et al., arXiv:2610.30321v3, Tables S4, S5):** 12x12 PBC, U 8, t' -0.2, 1/8: NN-GPEPS -0.745833(22) (variational, projected), BCS backflow (Rende et al.) -0.74425(1); long-distance pairing Delta_SC^2 = 1.075(51)e-3 / 1.272(71)e-3 (D = 1/4 sum over 4 bonds of the singlet, vertex part), i.e. 4.3e-3 / 5.1e-3 in our P_d convention (4 Delta_d^2), against our homogeneous paired state 3.07e-3 (twist average). The earlier remark that our ansatz overestimates the pairing is withdrawn: Xu et al. quote the thermodynamic limit. 24x24: striped branch lowest, nearly uniform paired branch 1.6e-3 above.
- **22.12. parts of the projected average sign (code/diag_sign_parts.py, xb at twist (0.222, 0.062), 4800 samples):** <s> 0.068(4) = mean weight of the sector N0 0.454(3) x sign of the projected ensemble 0.151(9); n_eff/n 0.745(14) from the spread of the weights; sign without projection 0.190(8), P(N0) 0.36(2). Effective cost 1/(0.151^2 * 0.745) = 59 against 6.7 unpaired (0.386): x9, measured from the error bars x10. Dropping the projection would gain only a factor ~2 in cost. vafqmc_par.py prints both parts (s_proj in the training log).
- **22.12. the small sign comes from the training, not from the pairing:** at twist (0.222, 0.062) the equally long trained unpaired state xcA has <s> 0.159, the paired state 0.151(9) for the projected ensemble (0.190(8) without projection); the short-trained unpaired state 0.387. Tests with a sign penalty and correlated fields run on the box (run_sign.sh).
- **22.12. result 24x6 at the Xu point (12 blocks: 3 at each of the four PBC/APBC points; box a, c, vast b):** paired rho_T(q = 2pi/24) = **+0.0263(28)**, rho_a 0.0647(23), visible fraction **0.41(5)** (0.06 from the scatter between the boundaries); unpaired, 10 twists: rho_T -0.0005(29), rho_a 0.0665(23). Mean field for a fully superfluid state 0.44; 12x12: 0.24(3) against 0.22(1). Reading fixed beforehand: ~0.44 fits full superfluidity, ~0.25 speaks against, 0.30-0.40 undecided; the value is just outside the undecided range and ~3 sigma above 0.25.
- **22.12. sign test 24x8 (paired, 84+84, PBC, 20480 samples):** <s> 0.047 = sign of the projected ensemble 0.131 x weight of N0 0.356 (12x12: 0.151 x 0.454); E/N -0.7428(50); P_d plateau ~0.004. The energy error per site at equal samples equals that of 24x6, so a stiffness measurement there costs only about 2-3 times as much as on 24x6.
- **22.12. 24x8 stiffness started on v3060c (next_rho248.sh, user agreed):** rounds of 120 batches over the four PBC/APBC points (intermediate result after every round), after round 1 the unpaired state at 5 twists, 4 rounds in total. Reading fixed beforehand (as 24x6): visible fraction ~0.44 fits full superfluidity, ~0.25 speaks against, 0.30-0.40 undecided; the unpaired state must be compatible with 0.
- **23.12. sign tests on the box, result (code/runs/box/run_sign.sh, data/nqs/box_sign):** unpaired, PBC, 150 steps from xc (-0.7350(5), <s> 0.479): penalty -0.7358(5), 0.370; correlated fields -0.7349(8), 0.328 (|K| <= 0.02); both -0.7358(7), 0.326; plain training xcA -0.7379(11), 0.215. All lie on the same trade-off between energy and ln<s> as stopping earlier; criterion (clearly higher sign at <= 0.001 worse energy) not met. Paired, 60 steps with penalty: sign of the projected ensemble 0.101 (before 0.151), E/N -0.7380(29): worse. **Without number projection** (same paired parameters, <N> = 125.98): <s> 0.200, E/N -0.7411(11) against -0.7405(17) projected, plateau 0.0029 against 0.0032: same physics, about 2-3 times fewer samples for the same error. Box switched off 03:32.
- **23.12. pairing gain at the Xu point depends on the unpaired partner (12x12, 10 twists, three evaluations of xb pooled):** xcA (same 150 extra steps) -0.7375(4) -> gain 0.0041(6), 10/10 twists; **xcB (parameters of xb, Delta and Delta0 removed, untrained since the staggered field closes the gap) -0.7390(6) -> 0.0026(7), 9/10 twists**; xcC (propagator parameters of xb, phi_MF of xc, 150 steps, <s> 0.04) -0.7381(24) -> 0.0035(22), 7/10; short trained xn -0.7356(6) -> 0.0059(7). The variationally fair number is the one against the lowest unpaired state: **0.0026(7)**; texts changed from 0.0041(6). Local stiffness at the same 4 twists: xcA 0.0631(9), paired 0.0581(12) (-8(3) %), xn 0.0666(3): part of the earlier difference was training. New figure xu_energie_rho.png (energy against local stiffness with the measured band).
- **23.12. stiffness without number projection, 24x6 finished (box, gc_rho.sh, 8 blocks):** rho_T +0.0265(21), rho_a 0.0626(11) against +0.0263(28), 0.0647(23) projected (12 blocks); same samples needed per error reduced to about a third. Proof and size of the remaining difference in the private note; exact for the weighted mean over N at the PBC/APBC points, difference to fixed N <~ 0.001 (estimated without fluctuating fields).
- **23.12. outliers (weights ~ 0, real w at PBC/APBC):** estimators ~ 1/w, tail P(>X) ~ X^-2, one 24x8 block unusable. New options of vafqmc_par.py: --flipavg (partner average), **--phase phi** (sample |<U^+ e^{i phi N} U>|, reweight; zeros need real and imaginary part to vanish; variance gain on the same 24x8 samples >= 3.7 for the stiffnesses, review), --sectors K (fixed-N and unprojected results from the same samples, code/test_sectors.py), --dump. Rule for blocks (both methods): rho_T error > 3 x median is left out; bias <= 0.0005 (simulated by the reviewer); quote both values.
- **23.12. review (private):** no error in theory or code of the day. Corrected in the texts: the -8 % of the local stiffness may come from the staggered field (0.151 against 0.075; mean field: -7 % from the field, +3 % from pairing); the visible fractions prove at least about half, not all, superfluid (44 % holds for the gap 0.059 of the ansatz only); a paired ansatz must show a Meissner response, for the model only the energy counts; geometric mean of rho_x, rho_y for T_c (16x8 stripe 0.005 instead of 0.015).
- **23.12. 16x16 (reviewer, box, transferred parameters, APBC/APBC):** half-filled stripe unpaired E/N -0.7444(5), <s> 0.75, rho -0.0023(3) / 0.0226(8): as soft as on 16x8, not in the measured range. Homogeneous paired (PBC) <s> 0.108(10). Chen et al. (2610.30321, Table S4): 16x16 PBC -0.74643(1), half-filled stripe with pairing. Stage 1 (next_s16.sh) and two 12x12 controls (xsbn: xsb without pairing; xb_013: homogeneous paired at the stripe twist) queued on v3060d.
- **23.12. result 24x8 at the Xu point, final:** projected 10 blocks rho_T +0.0254(41), rho_a 0.0658(21); unprojected 7 blocks (one outlier block left out) +0.0267(28), 0.0653(14). Combined with fixed weights per method: **rho_T +0.0262(23), rho_a 0.0655(12), visible fraction 0.400(36)** (0.388(66) with the outlier block); 24x6 combined +0.0264(17), 0.0631(10), **0.418(27)**. Unpaired 24x8 (5 twists) +0.0024(22). Mean field for the gap of the ansatz 0.44. Reading fixed beforehand: 24x6 fits ~0.44, 24x8 sits at the border of the undecided range (0.30-0.40); both 6 and 4 sigma above 0.25; no trend with the width. Errors of rho_T per block at the same boundary: 0.0399 / 0.0078 / 0.0092 plain, 0.0056 / 0.0075 / 0.0049 with --phase 0.25.
- **23.12. comparison with experiments on charge and spin order (sources in literatur.md):** Hg1201 has short-range charge order only (xi 5-8 a, q 0.26-0.29, T_c 55-88 K), none at T_c = 94 K; spin excitations commensurate with a 27 meV gap, no stripe pattern (T_c = 71 K); NMR (Lee et al.) reads the data as static charge and spin waves. Overall text section 7: near optimal doping the homogeneous paired state (0.061 against 0.046; T_c ~110 K calibrated with the model value at the measured stiffness, against 97 K) needs no stripes; underdoped the same state weakened by short-range charge order (interpretation, not calculated). Caveats: Xu point is not Hg1201 (Hg parameters 0.12), doping 0.125 against ~0.16.
- **23.12. assessment of the Hg runs (private, no simulations; van Hove points, nodal crossings and the doping estimate recomputed):** t'' = 0.18 with t' = -0.19 reproduces the nodal Fermi crossing of ARPES (0.378 against 0.374(6) pi/a), the Xu point does not (0.434; van Hove point at doping 0.17 instead of 0.52). Gutzwiller factor x free band from 0.061 at 1/8: 0.055 / 0.073 at 0.11 / 0.16, i.e. a constant excess of 1.5-1.7 over the measured stiffness: rule of thumb from a single calculated point, mentioned in section 7 of the overall text as one of two possible explanations next to short-range charge order; the suspicion that our states are too coherent (and the DMFT comparison) is not adopted. Doping and t'' give 1.7 of the factor 2 between Xu (0.061) and Hg (0.12). AF effect on 8x6: -23 % on average (x -35 %, y -8 %). Independent plaquette cluster DMFT (Wang et al. 2611.39040): rho ~0.055 at t' -0.3, t'' 0.2.
- **23.12. exact check of rho near the relevant doping started:** 4x4, 7+7 (1/8), U 8, periodic, Hg hoppings (closed shell, gap 2.2, E0 -14.4289660) and Xu hoppings (gap 0.8): ED at theta 0 / 0.2 / 0.4 (i9, data/ed/hg44), VAFQMC (i9, data/nqs/i9_hg44; hop_derivs extended for t'' on length 4), NQS (box, code/runs/box/run_hg44.sh). Criterion: 5-15 % too high expected; >= 40 % would mean that the rho values are dominated by the ansatz.
- **24.12. exact check of rho, result (4x4, 7+7, doping 1/8, U 8; ED data/ed/hg44, VAFQMC data/nqs/i9_hg44, unpaired, trained at PBC):** Xu hoppings, five boundaries (PBC, (.222,.062), (.333,.125), (.4,.3), (.15,.35)): exact 0.0588 / 0.0551 / 0.0468 / 0.0153 / 0.0452, mean **0.0442**; VAFQMC tau 0.25 / **0.5 (our standard)** / 1.0: 0.0798 / **0.0774 (+75 %)** / 0.0515 (+16 %). Hg hoppings, three boundaries (PBC, (.25,.167), (.4,.3)): exact 0.1999 / 0.0712 / 0.0049, mean 0.0920; VAFQMC 0.1365 / **0.1281 (+39 %)** / 0.1005 (+9 %). The energy error at tau 0.5 is only 0.3 % (PBC). NQS at A = 0.1 (exact slope 0.0563 / 0.1975): Xu 0.0846(18) (+50 %), Hg 0.2048(16) (+4 %): the agreement of NQS and VAFQMC was no proof of correctness. Between tau 0.25 and 0.5 rho hardly changes, it falls only beyond.
- **24.12. rho against tau on larger cells (unpaired; v3060d tx*, box_tau):** 12x12 PBC Xu 0.0745(5) / 0.0765(3) / 0.074(2) at tau 0.25 / 0.375 / 0.5, Hg (1/8) 0.089(1) / 0.092(1) / 0.084(3); 8x8 APBC Xu 0.0580(3) / 0.0530(3) / 0.0516(4). tau >= 0.625 has no sign (<s> 0.03, Hg 0.002 at 0.75): the reading fixed beforehand (0.25 -> 0.75) could not be applied. Flat up to 0.5 proves little (same on 4x4). Ratio to free electrons: exact 4x4 0.28, VAFQMC 4x4 0.42, 12x12 0.33-0.38: the error on large cells need not be the same.
- **24.12. bound from static current fluctuations (code/ed_current_bound.py; rho <= [K - 2 <J^2>^2 / <J(H-E0)J>] / 4N):** 5+5 within 5-7 % of the exact value, 7+7 Xu 0.0917 against 0.0588 (our 0.0896 would not have been detected), second Lanczos step 0.0743 (would have been).
- **24.12. controls and 16x16 (v3060d):** stripe 12x12 with the pairing removed (xsbn) -0.74180(23) against paired -0.74159(28): **no pairing gain on the stripe** (-0.0002(4) instead of 0.0008(4)). Homogeneous paired at the stripe twist (xb_013) -0.7435(12). 16x16 APBC/APBC, transferred parameters: stripe period 8 unpaired -0.7438(2), paired -0.7434(4) (plateau ~0.0006 against 0.0000-0.0001), homogeneous paired -0.744(3) corrected to N = 224 (plateau ~0.004, <s> 0.10), filled stripe -0.7384(2), homogeneous unpaired -0.7358(13) (xcA).
- **24.12. retraining at every twist (4x4; i9 r* in data/nqs/i9_hg44, tau 1.0 repeated on the box, data/nqs/box_v44):** mean rho Xu tau 0.25 / 0.5 / 1.0: 0.0693 / 0.0719 / 0.0559 (exact 0.0442; transferred 0.0799 / 0.0774 / 0.0514), Hg 0.1236 / 0.1195 / 0.1056 (exact 0.0920; transferred 0.1365 / 0.1281 / 0.1005). Energy error down by 30-45 %, rho error by 17-30 % at tau <= 0.5, no gain at tau 1. Box, tau 1: Xu 0.056, Hg 0.106. Scatter between two trainings up to 0.007.
- **24.12. exact current spectrum (4x4, 7+7, PBC; data/ed/hg44/cur_*.txt):** share of Lambda below 2 / 3 / 4 t: Xu 32 / 50 / 62 %, Hg 0 / 11 / 20 % (prediction before the run: Xu ~40 % below 2-3 t, Hg about half). Supports "the ansatz misses the low excitations". Chapter 11 of tutorial_steifigkeit.md.
- **25./26.12. cluster DMFT, own code (cdmft*.py; tutorial_cluster_dmft.md; numbers in code/ref/cdmft.json, raw data in data/cdmft and data/nqs/v3060f/run):** 2x2 plaquette in Nambu form, exact diagonalisation, 16 bath orbitals on the i9 (676k states), 24 on a 12 GB GPU (150M states). rho = D_s/4 for A -> 0. Reproduces Wang et al. (arXiv:2611.39040) within ~10 % with their bath fit (equal weights, cutoff 7.5 t, beta 100 pi) and their finite A = 0.01; near the nodes the A -> 0 value is larger than at A = 0.01 (t' -0.3, t'' 0.2: 0.074 against 0.060 at doping 0.16).
- **26.12. pitfalls of this code:** loop on a 12-16 k grid is too coarse (use 64); the stiffness needs the adaptive grid at the nodes; a loose tolerance hides that the pairing is dying; with our own fit weights the pairing of t' -0.3 vanishes at doping 0.16, with equal weights it does not.
- **26.12. cellular DMFT against DCA:** same solver, same bath, 16 orbitals, doping 0.125: t' 0 0.040 / 0.064, Xu 0.034 / 0.063, Hg 0.054 / 0.080, t' -0.3 0.065 / 0.082; doping 0.16: 0.055 / 0.072, 0.043 / 0.066, 0.065 / 0.086, 0.074 / 0.090. 24 orbitals: Hg 0.051 / 0.076, Xu 0.028 / 0.060, t' 0 0.033 (our fit) / 0.060. Both pass the same checks (Mott insulator 0; U -4, n 0.875: 0.161 / 0.156 against DQMC 0.157(4)). So 2x2 fixes rho only within a factor of 1.2 to 2. First reading "the open edges are to blame" withdrawn: Isidori and Capone (2009) find the cellular scheme better for T_c on 2x2; nobody has compared the stiffness.
- **26.12. measured stiffness of Hg1201 and new calibration:** rho/t 0.032 / 0.038 / 0.042 / 0.051 / 0.049 / 0.048 at p 0.09 / 0.15 / 0.16 / 0.185 / 0.20 / 0.23 (Panagopoulos 2003, digitised). The earlier 0.046 was interpolated and is replaced by 0.042 in all texts, figures and scripts. T_c = c rho recalibrated on it.
- **26.12. response factor published (tutorial_feldfaktor.md):** state sees g times the field, g from samples without field; exact 4x4 mean over boundaries, short projection: Xu 0.0685 -> 0.0567(7) (exact 0.0442), Hg 0.1219 -> 0.1074(5) (0.0920); long projection 0.0479(28) / 0.0981(24). Sign-free tests 8x8: attractive 0.165 / 0.159(2) / 0.164(11) at times 0.42 / 1 / 2 (DQMC 0.157(4)), half filled 0.030 / 0.009(5) / -0.001(5) (exact ~0). 12x12 with the factor: Xu paired 0.058(1), Hg unpaired 0.095(2), t' 0 0.071(1), t' -0.3 t'' 0.2 0.102(2).
- **26.12. fair pairing comparison (12x12, tau 0.35):** paired states at boundaries without residual supercurrent, unpaired averaged over twists: gain Xu 0.0029(11), Hg 0.0036(26). Pair amplitude per bond 0.025 for both.
- **27.12. projection series, paired state, t' = t'' = 0, 8x8, 56 electrons (runs/box/run_proj8.sh, proj8_ana.py, data/nqs/box_pb8):** one factor 0.0685(3) / 0.0680(7) / 0.0637(19) / 0.054(8) at effective times 0.42 / 0.53 / 0.64 / 0.74, without factor 0.0787 / 0.0731 / 0.0704 / 0.0657(9). Extrapolated (b 1.5 ... 5) 0.059(4) ... 0.065(2). By the rule fixed beforehand (<= 0.045 / >= 0.055) the projection time does not explain the gap to cellular DMFT (0.033-0.040); the value agrees with DCA (0.060-0.064).
