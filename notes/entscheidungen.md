# Entscheidungen

Stand 9.12.2026. Chronologisch; „(N)“ = vom Nutzer entschieden oder ausdrücklich bestätigt. Details und Begründung im Logbuch `projekt_hg1201.md` am
jeweiligen Datum. Neue Entscheidungen unten anhängen; überholte nicht löschen, sondern mit „→ überholt (Datum)“ markieren.

| Datum | Entscheidung | Grund |
|---|---|---|
| 19.11. (N) | DQMC mit SmoQyDQMC (Julia), alles andere in Python/NetKet | NetKet kann kein endliches $T$; SmoQy für $U<0$ vorzeichenfrei |
| 19.11. (N) | GPU-Box nur für NQS, nicht für DQMC | FP64 auf der 1070 Ti zu langsam |
| 21.11. (N) | Kette $T_c=c\,\rho_s(0)\,t$, Phasen A–E; Ziel: $T_c$ mit ehrlichem Fehlerband | Abschätzungskette statt kontrollierter Rechnung |
| 21.11. (N) | Stufe 2c: tiefere $T$ statt L=20 | Rechenzeit |
| 22.11. | Zielfüllung $n=7/8$ in Phase C, Gitterleiter 4×4 → 4×8 → 8×8; 6×6 entfällt | 6×6 hätte 31,5 Elektronen |
| 23.11. | SBP-Transformer statt AGP+Jastrow+MLP | 4×4: Energie $6\cdot10^{-5}$ statt $2\cdot10^{-3}$, $\rho$ 1 % |
| 27.11. | Abbruchkriterium D: bei $t'=0$ kein $P_d$ über freiem Gas, sonst NQS für $t'\ne0$ nicht vertrauenswürdig | Twist misst sonst Drude-Gewicht |
| 29.11. | DMRG mit ITensors (nicht TeNPy) | schneller |
| 29.11. | Box: 12×6 PBC 31+31 (Hg und $t'=0$); i9: DMRG 32×4 | geschlossene Schalen, Breite 6 ohne Artefakte |
| 30.11. | Breite 4 nur noch zur Validierung | Xu et al.: Breite 4 ist ein Artefakt |
| 1.12. (N) | beim jetzigen Ansatz bleiben; Bias-Tests (dw 0, Pinning) zurückgestellt; $N(q)$ als Kontrolle mitlaufen | gute Energien |
| 1.12. (N) | 16×4-Ergebnis (NQS unter HFDS) als Beleg für den Ansatz; 12×6 vertrauen | DMRG Breite 6 außer Reichweite |
| 1.12. (N) | NQS-Zylinder gegen DMRG zurückgestellt | wäre ein anderer Ansatz, Validierung nicht übertragbar |
| 1.12. | Eichung $U<0$ auf $U>0$ mit demselben Schätzer (Twist); Ergebnis als „$D$ unter Annahme SC“ berichten | Systematik kürzt sich |
| 2.12. (N) | Hg-Twist sofort; Seed-Check und $t''=0$ zurückgestellt | |
| 3.12. (N) | Twist-Validierung repulsiv auf 4×4 5+5 (geschlossene Schale) statt 7+7 | 7+7 entartet |
| 3.12. | Nebenplan Supraleitungsnachweis (Byers–Yang, ODLRO, `--mod T`, Paarbindung, Josephson); Hauptplan bleibt | |
| 3.12. | zweite Größe 16×8 APBC-y, 54+54 | geschlossene Schale, Seitenverhältnis 2:1 wie 12×6 |
| 4.12. (N) | erst Hg 12×6 mit `--cy`, dann 16×8; zweiter $t'=0$-Seed nicht | |
| 5.12. | Byers–Yang für 12×6 ausgesetzt | auf 4×4 $U=8$ falsch positiv |
| 5.12. (N) | Mott-Test vorgezogen; 4×4-Pfadtest gestrichen | |
| 6.12. (N) | 16×8 Hg auf gemieteter vast.ai-5090, Rückwärtsschema; Sicherheitsplan (Selbstlöschung, Höchstdauer, begrenztes Guthaben) | Box bräuchte ~1 Woche |
| 7.12. (N) | $\rho_y$ auf 16×8 zurückgestellt → am 8.12. doch gemessen (A-Scan) | |
| 8.12. | Strom (Hellmann–Feynman) als Hauptschätzer, $\Delta E$ nur Kontrolle | Trainingsversätze in $\Delta E$ |
| 8.12. (N) | Richtung 1 (effektives Modell mit ARPES-$\Delta_0$) vor Richtung 3 (NQS-Quasiteilchen) | Richtung 3 ist schwieriger |
| 8.12. (N) | Richtung 3 zuerst auf 12×6 (nach Validierung auf 4×4) | |
| 9.12. (N) | 4×4-Tests nur mit geschlossener Schale 5+5 | 7+7 und 7+6 entartet, 0,3–0,75 daneben |
| 9.12. (N) | zweiter Seed für den 16×8-A-Scan nur, wenn ohnehin eine 5090 läuft | teuer, Fortsetzungsrauschen schon klein |
| 9.12. (N) | Box-Daten auf dem i9 sichern (`data/nqs/box/`); lokales git für `code/` und `notes/` | 87 Läufe lagen nur auf der Box; Versionen nur über md5 nachvollziehbar |
| 9.12. (N) | Gesamttext `weg_hg1201_tc.md` und Übersichten (Index, Namen, offene Fragen, Code, Entscheidungen, Betrieb) | Überblick behalten |
| 14.12. | Abbruchkriterium D (27.11.) ist formal nicht erfüllt ($P_d$-Plateau auch bei $t'=0$); seit 1.12. faktisch ausgesetzt. Ergebnis wird als „$T_c$ des homogenen d-Wellen-Zweigs“ (obere Abschätzung) berichtet | Gutachten 14.12. |
| 14.12. | V-Score ab jetzt nach varbench: $V=N_e\,{\rm Var}E/(E-E_\infty)^2$, $E_\infty=U N_\uparrow N_\downarrow/N_s$ (alte Werte ~10× zu groß) | Gutachten 14.12. |
| 14.12. (N) | Große Gegenprobe (gleich starker Gegenansatz, varianzaufgelöst) zurückgestellt, Slater-Ergebnis vorerst nur Indiz; alles andere hat Vorrang | Aufwand muss später gut begründet sein |
| 14.12. (N) | Rahmung: Tutorial Struktur → $T_c$ unter der Annahme, dass das reale Kuprat supraleitet (experimentell gesichert) → $\rho_s=D$ als Annahme; die Kette schätzt $T_c$, sie sagt nicht, *ob* ein Material supraleitet (Negativkontrolle $t'=0$ als Grenze nennen). ODLRO-Nachweis ist keine Voraussetzung mehr | Ziel ist ein Tutorial; Gutachten 14.12. |
| 14.12. (N) | Eigenes cRPA (U und V_n aus derselben DFT+Wannier-Rechnung) wird gemacht, wegen des Tutorials (geschlossene Kette ohne Literaturparameter). QE-Version frei wählbar: getestete Kombination RESPACK + QE 6.6 in eigener conda-Umgebung `crpa`; Prüfung am La₂CuO₄-Beispiel von RESPACK | Nutzer: „wir machen es schon wegen des Tutorials“ |
| 19.12. (N) | Roth-Modell (U 4, t′ 0, 12×12) als Testfall gewählt, um überhaupt ein SC-Signal zu finden | Hg-Parameter zeigten keine Paarung; Roth meldete SC |
| 20.12. | Roth-„SC“ ist ein Schaleneffekt (offene Schale 60+60); auf der geschlossenen Schale 58+58 kein Paarungsgewinn → kein SC-Beleg | `tutorial_schaleneffekt.md` |
| 20.12. (N) | Hg-Parameter zurückgestellt, bis ein SC-Signal und seine Steifigkeit sauber messbar sind | ohne Referenzfall keine Trennung Drude/superfluid |
| 20.12. (N) | Projiziertes Sampling (`--psample`) mit verzögerten Updates implementiert | Umgewichtung bricht bei ⟨s⟩ ≪ 1/N_q zusammen |
| 20.12. (N) | Twist-Werkzeug (2D-Twist, Paarwindung, mitbewegtes P_d) und Nachrechnen des Xu-Punkts (U 8, t′ −0.2, δ 1/8) | einziger Literaturfall mit belastbarem SC auf Tori |
| 20.12. | Standard projizierter Läufe: N_q 16 bei U 8, `--mu_center 0.1` auch in Auswertungen, maxstep 0.05, lr 0.1 | N_q 8 aliasiert auf N0+16; ohne Zentrierung ⟨s⟩ → 0 |
| 21.12. | Ein Job pro GPU, nacheinander | parallel 1,05× Durchsatz |
| 21.12. (N) | Dotierungsstudie zurückgestellt | erst Drude/superfluid am Xu-Punkt klären |
| 21.12. (N) | VAFQMC ist das Hauptwerkzeug; als Nächstes Tutorials zu den anderen Werkzeugen | Leistungsfähigkeit (Energien, Twist, transversaler Test) |
| 21.12. (N) | Produktionsstand festgehalten: Git-Tag `vafqmc-produktion-2026-12` (Commit `490668c`; Archiv-Historie, s. `betrieb.md`) | Rückfallpunkt vor den Kommentar-/Hilfetext-Änderungen |
| 21.12. (N) | Sprache bleibt: Notizen Deutsch, Code Englisch. Ein künftiges README sagt, dass KI einen großen Teil gemacht hat und dass die Sprache bei Weiterarbeit mit KI kein Hindernis ist | Arbeitsweise; Veröffentlichung erst später bereinigen (IPs, Pfade, INFO.md, frischer Export) |
| 21.12. (N) | Aufräumen: Backups entfernt, Job-Skripte (`code/runs/`), vast-Werkzeuge (`code/vast/`), Hg1201-DFT-Eingaben und Umgebungsdateien versioniert | Nachvollziehbarkeit der Zahlen in den Notizen |
| 22.12. (N) | Hg-Parameter bleiben zurückgestellt. Ziel ist, in ihrer Nähe Mechanismen zu zeigen, die zu einem vernünftigen $T_c$ führen können (Streifen, AF-Ordnung, Paarung) | keine Vorhersage für Hg1201; am Xu-Punkt rahmen homogen gepaart ($\rho$ 0,061) und Streifen mit Paarung (0,021) das Experiment (0,036) ein, s. `ergebnisse_xu_punkt.md` Abschnitt 3 |
| 22.12. (N) | Gesamttext `weg_hg1201_tc.md` neu geschrieben, je Glied ein eigenes Tutorial (Struktur, VAFQMC, NQS, DQMC) | alte Fassung (Stand 9.12.) endete bei $\rho\approx0{,}11$, 175 K; steht in Commit `6d115ed` |

- 16.12.2026: 16×16 keine faire A=0-Fortsetzung. E(0) aus Twist + Strom hochgerechnet: E(A) − 2NρA² = −192.231(22) = −0.75090/Platz (x2_g1616) gegen g1616 direkt −0.75028; Abstand zu varbench-VAFQMC −0.7587: 1.0 %. Genauer brauchen wir es nicht (User). ρ immer aus dem Strom.
