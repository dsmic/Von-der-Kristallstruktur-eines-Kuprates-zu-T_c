# Inhaltsverzeichnis der Notizen

Stand 26.12.2026. Einstieg in alles Geschriebene des Projekts „T_c von Hg1201“. Erst die Tabelle „Ich will …“, dann die Liste der Dateien.

## Ich will …

| … | Lies zuerst | Dann |
|---|---|---|
| neu einsteigen: Material, Modell, Fachwörter, Lesereihenfolge | `grundbegriffe.md` (+ PDF) | `weg_hg1201_tc.md` |
| verstehen, wo das Projekt steht | `weg_hg1201_tc.md` (Kurzfassung, Abschnitte 6–10) | `offene_fragen.md` |
| eine neue NQS-Rechnung aufsetzen | `tutorial_nqs.md`, `betrieb.md` (Box/5090, Speicher, Fallstricke) | `code_uebersicht.md` (Optionen, Konventionen), `laeufe_index.md` (ähnlicher Lauf als Vorlage: Befehl, Init, Laufzeit) |
| einen Startzustand (`--init`) finden | `laeufe_index.md` (Spalten Gitter/Modell/E) | `laeufe_namen.md` (Speicherort) |
| eine VAFQMC-Rechnung aufsetzen oder einen VAFQMC-Zustand finden | `tutorial_vafqmc.md`, `laeufe_vafqmc.md` | `betrieb.md` (vast für VAFQMC), `vafqmc_par.py --help` |
| eine Referenz für einen Test | `weg_hg1201_tc.md`, Anhang A „Was wir gegen was geprüft haben“ | ED-Werte: `data/ed/ed_lanczos.jsonl`; DQMC: `literatur_und_plan.md` |
| wissen, ob etwas schon versucht wurde | `entscheidungen.md`, `offene_fragen.md` (Abschnitt „Geklärt“) | Logbuch `projekt_hg1201.md` am Datum |
| wissen, ob der NQS-Ansatz für eine neue Füllung/ein neues Gitter taugt | `ansatz_grenzen.md` (Regel Abschnitt 4; Check: `code/shell_check.py`) | `betrieb.md` |
| wissen, warum etwas so gemacht wird | `entscheidungen.md` | Logbuch am Datum |
| einen alten Commit-Hash (vor dem GitHub-Umzug) nachschlagen | `betrieb.md`, Abschnitt „Sicherung und Versionen“ | Archiv `../ahm-git-archiv` |
| einen Lauf-Namen entschlüsseln | `laeufe_namen.md` | `laeufe_index.md` |
| die Steifigkeitsmessung im Detail | `tutorial_steifigkeit.md` (+ PDF) | `zusammenfassung_12x6.md` (12×6-Stand 6.12.) |
| eine Konvention nachschlagen ($A$, $\rho$, Ränder, Schranke) | `code_uebersicht.md`, Abschnitt Konventionen | `tutorial_steifigkeit.md` |
| die DQMC-Eichung von $c$ (attraktives Modell) | `tutorial_dqmc.md` (+ PDF) | `literatur_und_plan.md`; Logbuch, Phase A/C |
| Modellparameter $t$, $t'$, $t''$, $U$ | `tutorial_struktur.md` | `hg1201/README.md` (DFT-Rechnung) |
| Literatur, Zitate, Software | `literatur.md` (Liste mit DOI, dazu `literatur.bib`), `literatur_und_plan.md` | Logbuch „Literatur“; PDFs in `pdfs/` |
| nach einer Rechnung den Überblick aktualisieren | Logbuch-Eintrag; neue Entscheidung in `entscheidungen.md`; offene Frage verschieben | Box sichern: `rsync -a 192.168.2.4:tmp/ahm_nqs/ data/nqs/box/`; Index: `python code/make_run_index.py data/nqs/box`; `git commit` (Code und Notizen) |

## Dateien

**Gesamtbild**

- `weg_hg1201_tc.md` / `.pdf`: **Gesamttext**: von der Kristallstruktur zu $T_c$, Ergebnis, Mechanismen, Umwege, Vertrauen je Glied, Prüfungen (Anhang A).
- `grundbegriffe.md` / `.pdf`: **Einstieg**: Kuprate, Hubbard-Modell, Größenordnungen, Supraleitung, Twist, Methoden im Überblick, Lesereihenfolge, Glossar und Symbole.
- `tutorial_struktur.md` / `.pdf`: DFT, Wannier-Funktionen, cRPA: von der Kristallstruktur zu $t$, $t'$, $t''$ und $U$; die ganze Kette in 17 min nachrechenbar.
- `tutorial_dwelle.md` / `.pdf`: von der Steifigkeit zu $T_c$ bei d-Wellen-Paarung, Faktor $c_d$, Unsicherheiten; ein Aufruf mit eigener Steifigkeit und Lücke.
- `tutorial_dqmc.md` / `.pdf`: DQMC am attraktiven Modell, KT-Übergang, zwei Steifigkeits-Schätzer, Faktor $c$ für s- und d-Welle, Beispiel 4×2 gegen ED.
- `tutorial_cluster_dmft.md` / `.pdf`: Cluster-DMFT von Grund auf: Bad, exakte Lösung, Selbstkonsistenz, Steifigkeit eines d-Wellen-Supraleiters im unendlichen Kristall; zwei kurze Beispiele, Vergleich mit Wang et al., Cellular DMFT gegen DCA.
- `tutorial_nqs.md` / `.pdf`: neuronale Quantenzustände: Methode, unser Ansatz, Beispiel 4×4 zum Nachrechnen, Messgrößen, Grenzen, Vergleich mit VAFQMC.
- `tutorial_steifigkeit.md` / `.pdf`: was Steifigkeit ist, Drude-Gewicht gegen superfluid, vier Schätzer, warum ein Teil unsichtbar bleibt, Beispiel in Sekunden, alle Ergebnisse.
- `tutorial_feldfaktor.md` / `.pdf`: bessere Steifigkeiten aus VAFQMC ohne neues Training: ein Faktor auf dem Feld, Beweise, Rauschen, exakte Tests und Grenzen; dazu die Größe der gelernten Paarung.
- `tutorial_vafqmc.md` / `.pdf`: VAFQMC von Grund auf, Ansätze (kanonisch, BCS mit Projektion, Streifen), Arbeitsablauf, Twists, Messgrößen, Fallstricke, Xu-Punkt.
- `tutorial_schaleneffekt.md` / `.pdf`: Schaleneffekt auf endlichen Clustern, geschlossene Schalen, Größe eines echten Signals.
- `zusammenfassung_12x6.md`: Stand der 12×6-Rechnungen am 6.12. (teilweise überholt durch 16×8).

**Überblick behalten**

- `offene_fragen.md`: offene Fragen nach Gewicht, mit Stand und entscheidendem Test; erledigte unter „Geklärt“.
- `ansatz_grenzen.md`: Grenzen des SBP-Ansatzes (Spin, Sektorwahl, offene Schalen), 4×4-ED-Vergleiche, Regel, Produktionscheck.
- `entscheidungen.md`: alle Entscheidungen mit Datum und Grund.
- `laeufe_index.md`: alle NQS-Läufe mit Parametern, Startzustand, Ergebnis, Ort (automatisch erzeugt).
- `laeufe_vafqmc.md`: alle VAFQMC-Läufe ab 12.12. nach Verzeichnis, mit Ergebnis und Status (gültig/ungültig), von Hand gepflegt.
- `laeufe_namen.md`: Namensschema der Läufe, Speicherorte aller Daten (NQS, ED, DQMC, DMRG, Block-MC).
- `code_uebersicht.md`: Programme, Versionen von `nqs_sbp.py`, Konventionen.
- `betrieb.md`: Rechner, Starten und Überwachen, vast.ai-Ablauf, Fallstricke, Laufzeiten.

**Protokolle**

- `projekt_hg1201.md`: Logbuch des Hg-Projekts seit 21.11. (chronologisch, vollständig, roh).
- `literatur_und_plan.md`: Literaturcheck, Codewahl, DQMC-Validierung (Stufen 0–3) und Eichung von $c$.

**Nebenprojekte**

- `vorzeichen_wege.md`: Vorzeichenproblem attraktives Hubbard gegen t-J (20.11.).
- `../sign_basis/results.md`: Vorzeichen-Basis-Studie $\Delta(B)$.
- `../INFO.md`: Projektinfo, Arbeitsweise, Motivation.
