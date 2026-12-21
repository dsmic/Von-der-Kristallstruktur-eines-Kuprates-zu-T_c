# Index der NQS-Läufe

Automatisch erzeugt mit `code/make_run_index.py` aus den Ergebnis-JSONs (Box `~/tmp/ahm_nqs` bzw. Sicherung `data/nqs/box`, lokal `data/nqs`) und den Startskripten.
Spalten: Netz = d/Schichten/Köpfe; it = Trainingsschritte dieses Laufs; init = Startzustand (– = kalt);
E(dE) mit dE in Einheiten der 4. Nachkommastelle; Skript = Startskript (Programm). „?“ = Befehl nicht automatisch gefunden
(z. B. in Schleifen erzeugte Namen oder interaktiv gestartet). Bedeutung der Kürzel und Gruppen: `notes/laeufe_namen.md`.
VAFQMC-Läufe stehen nicht hier, sondern im handgepflegten `notes/laeufe_vafqmc.md`.


## b44n7

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| b44n7_A0 | 4×4 | 7+7 | -4 | t'=0 | 0 | 48/6/6 | 1200 | – |  | -41.4679(9) | 0.0528 | Box, data/nqs/box | runsbp6.sh (nqs_sbp.py) |
| b44n7_A0.1 | 4×4 | 7+7 | -4 | t'=0 | 0.1 x | 48/6/6 | 1200 | – |  | -41.4187(9) | 0.0564 | Box, data/nqs/box | runsbp6.sh (nqs_sbp.py) |

## by44m4

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| by44m4_mpi_Q | 4×4 | 5+5 | -4 | t'=0 APBC-x | 0 | 32/4/4 | 1000 | – |  | -32.1387(5) | 0.0139 | Box, data/nqs/box | runsbp30.sh (nqs_sbp.py) |
| by44m4_pi_Q | 4×4 | 5+5 | -4 | t'=0 APBC-x | 0 | 32/4/4 | 1000 | – |  | -32.1393(9) | 0.055 | Box, data/nqs/box | runsbp30.sh (nqs_sbp.py) |
| by44m4_pi_noQ | 4×4 | 5+5 | -4 | t'=0 APBC-x | 0 | 32/4/4 | 1000 | – | noQ | -31.4505(31) | 0.633 | Box, data/nqs/box | runsbp30.sh (nqs_sbp.py) |

## by44u8

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| by44u8_mpi_Q | 4×4 | 5+5 | 8 | t'=0 APBC-x | 0 | 32/4/4 | 500 | p44n5_A0.mpack |  | -16.1210(29) | 0.533 | Box, data/nqs/box | runsbp30.sh (nqs_sbp.py) |
| by44u8_pi_Q | 4×4 | 5+5 | 8 | t'=0 APBC-x | 0 | 32/4/4 | 500 | p44n5_A0.mpack |  | -16.1712(26) | 0.423 | Box, data/nqs/box | runsbp30.sh (nqs_sbp.py) |
| by44u8_pi_noQ | 4×4 | 5+5 | 8 | t'=0 APBC-x | 0 | 32/4/4 | 500 | p44n5_A0.mpack | noQ | -15.8483(41) | 1.08 | Box, data/nqs/box | runsbp30.sh (nqs_sbp.py) |

## c44n7

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| c44n7_A0 | 4×4 | 7+7 | -4 | t'=0 | 0 | 32/4/4 | 600 | s44n7_A0c2.mpack | cy | -41.4701(10) | 0.0626 | Box, data/nqs/box | runsbp4.sh (nqs_sbp.py) |
| c44n7_A0.1 | 4×4 | 7+7 | -4 | t'=0 | 0.1 x | 32/4/4 | 600 | s44n7_A0.1b.mpack | cy | -41.4203(10) | 0.0683 | Box, data/nqs/box | runsbp4.sh (nqs_sbp.py) |
| c44n7_A0.15 | 4×4 | 7+7 | -4 | t'=0 | 0.15 x | 32/4/4 | 600 | s44n7_A0.15.mpack | cy | -41.3590(11) | 0.0743 | Box, data/nqs/box | runsbp4.sh (nqs_sbp.py) |

## cj168

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cj168_A0c | 16×8 | 54+54 | 8 | Hg APBC-y | 0 | 32/4/4 | 0 | rh168_A0c.mpack | cy, current, dw 0.8 | -107.3242(332) | 8.39 | Box, data/nqs/box | runsbp38.sh (nqs_sbp4.py) |
| cj168_x0.075c | 16×8 | 54+54 | 8 | Hg APBC-y | 0.075 x | 32/4/4 | 0 | rh168_x0.075c.mpack | cy, current, dw 0.8 | -107.2398(172) | 9.14 | Box, data/nqs/box | runsbp38.sh (nqs_sbp4.py) |

## cr168

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| cr168_A0c | 16×8 | 54+54 | 8 | Hg APBC-y | 0 | 32/4/4 | 0 | rh168_A0c.mpack | cy, dw 0.8 | -107.3242(332) | 8.39 | Box, data/nqs/box | runsbp37b.sh (nqs_sbp3.py) |

## ctest

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ctest | 4×4 | 4+4 | -4 | t'=0 | 0 | None/None/None | 5 | – |  | -26.5636(286) | 1.65 | Box, data/nqs/box | ? (?) |

## e66

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e66 | 6×6 | 12+12 | 0 | Hg APBC-x/APBC-y | 0 | 8/1/1 | 0 | – |  | -50.8656(0) | 3.45e-09 | data/nqs/q1212/v2test | ? (?) |

## fh168

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fh168_A0 | 16×8 | 54+54 | 8 | Hg APBC-y | 0 | 32/4/4 | 200 | rh168_A0c.mpack | cy, current, decay 100, dw 0.8 | -107.4326(115) | 7.88 | data/nqs/rh168/ascan/final, data/nqs/rh168/ascan/live | prod_extra.sh (nqs_sbp4.py) |
| fh168_x0.025 | 16×8 | 54+54 | 8 | Hg APBC-y | 0.025 x | 32/4/4 | 200 | rh168_A0c.mpack | cy, current, decay 100, dw 0.8 | -107.4249(117) | 8.34 | data/nqs/rh168/ascan/final, data/nqs/rh168/ascan/live | prod2.sh (nqs_sbp4.py) |
| fh168_x0.05 | 16×8 | 54+54 | 8 | Hg APBC-y | 0.05 x | 32/4/4 | 200 | rh168_A0c.mpack | cy, current, decay 100, dw 0.8 | -107.3669(112) | 7.73 | data/nqs/rh168/ascan/final, data/nqs/rh168/ascan/live | prod2.sh (nqs_sbp4.py) |
| fh168_x0.075 | 16×8 | 54+54 | 8 | Hg APBC-y | 0.075 x | 32/4/4 | 200 | rh168_A0c.mpack | cy, current, decay 100, dw 0.8 | -107.3200(116) | 8.31 | data/nqs/rh168/ascan/final, data/nqs/rh168/ascan/live | prod2.sh (nqs_sbp4.py) |
| fh168_y0.05 | 16×8 | 54+54 | 8 | Hg APBC-y | 0.05 y | 32/4/4 | 200 | rh168_A0c.mpack | cy, current, decay 100, dw 0.8 | -107.3518(112) | 7.76 | data/nqs/rh168/ascan/final | prod_y.sh (nqs_sbp4.py) |

## fq126

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| fq126_A0c | 12×6 | 31+31 | 8 | t'=0 | 0 | 32/4/4 | 200 | q126_s1.mpack | cy, decay 100, dw 0.8 | -56.1659(37) | 3.28 | Box, data/nqs/box | runsbp34.sh (nqs_sbp.py) |
| fq126_x0.10 | 12×6 | 31+31 | 8 | t'=0 | 0.1 x | 32/4/4 | 200 | q126_s1.mpack | cy, decay 100, dw 0.8 | -56.0491(38) | 3.39 | Box, data/nqs/box | runsbp34.sh (nqs_sbp.py) |

## g1212

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g1212_A0 | 12×12 | 64+64 | 8 | Hg APBC-x/APBC-y | 0 | 32/4/4 | 500 | – | cy, lr 0.02, decay 100, dw 0.8 | -109.0134(135) | 10.3 | data/nqs/q1212/v5090 | job1212.sh (nqs_sbp.py) |
| g1212_A0b | 12×12 | 64+64 | 8 | Hg APBC-x/APBC-y | 0 | 32/4/4 | 200 | g1212_A0.mpack | cy, lr 0.005, decay 100, dw 0.8 | -109.1694(128) | 10 | data/nqs/q1212/v5090 | job1212.sh (nqs_sbp.py) |
| g1212_m1_seed | 12×12 | 64+64 | 8 | Hg APBC-x/APBC-y | 0 | 32/4/4 | 0 | – | cy, dw 0.8 | 198.7838(4162) | 996 | data/nqs/q1212/v5090 | job1212.sh (nqs_sbp.py) |
| g1212_m1_trf | 12×12 | 64+64 | 8 | Hg APBC-x/APBC-y | 0 | 32/4/4 | 0 | – | cy, dw 0.8 | -72.2387(1896) | 197 | data/nqs/q1212/v5090 | job1212.sh (nqs_sbp.py) |
| g1212_m1_trs | 12×12 | 64+64 | 8 | Hg APBC-x/APBC-y | 0 | 32/4/4 | 0 | – | cy, dw 0.8 | -64.3392(2097) | 235 | data/nqs/q1212/v5090 | job1212.sh (nqs_sbp.py) |

## g66

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g66 | 6×6 | 12+12 | 0 | Hg APBC-x/APBC-y | 0 | 8/1/1 | 150 | – |  | NaN | nan | data/nqs/q1212/v2test | ? (?) |

## g66b

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g66b | 6×6 | 12+12 | 0 | Hg APBC-x/APBC-y | 0 | 8/1/1 | 30 | – |  | -50.4690(113) | 0.39 | data/nqs/q1212/v2test | ? (?) |

## g66c

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| g66c | 6×6 | 12+12 | 0 | Hg | 0 | 8/1/1 | 10 | – |  | -51.2265(108) | 0.394 | data/nqs/q1212/v2test | ? (?) |

## h126

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| h126_s1 | 12×6 | 31+31 | 8 | Hg | 0 | 32/4/4 | 500 | – | dw 0.8 | -58.2628(96) | 5.51 | Box, data/nqs/box, data/nqs/pd126 | runsbp26.sh (nqs_sbp.py) |

## h168

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| h168_test_c32 | 16×8 | 54+54 | 8 | Hg APBC-y | 0 | 32/4/4 | 20 | – | dw 0.8 | -86.0433(757) | 85.1 | Box, data/nqs/box | ? (?) |

## h416a

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| h416a_s1 | 4×16 | 28+28 | 8 | Hg APBC-x | 0 | 32/4/4 | 500 | – | dw 0.8 | -47.7382(95) | 5.28 | Box, data/nqs/box | runsbp23.sh (nqs_sbp.py) |

## h48a

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| h48a_A0 | 4×8 | 14+14 | 8 | Hg APBC-y | 0 | 32/4/4 | 3000 | q48a_A0c.mpack | dw 0.2 | -26.6758(25) | 0.773 | Box, data/nqs, data/nqs/box | runsbp15.sh (nqs_sbp.py) |
| h48a_A0c | 4×8 | 14+14 | 8 | Hg APBC-y | 0 | 32/4/4 | 1000 | h48a_A0.mpack | dw 0.2 | -26.6796(28) | 0.884 | Box, data/nqs, data/nqs/box | runsbp16.sh (nqs_sbp.py) |
| h48a_dw8 | 4×8 | 14+14 | 8 | Hg APBC-y | 0 | 32/4/4 | 3000 | – | dw 0.8 | -26.6612(27) | 0.939 | Box, data/nqs, data/nqs/box | runsbp17.sh (nqs_sbp.py) |
| h48a_x0.2 | 4×8 | 14+14 | 8 | Hg APBC-y | 0.2 x | 32/4/4 | 1000 | h48a_A0.mpack | dw 0.2 | -26.2071(34) | 1.39 | Box, data/nqs, data/nqs/box | runsbp16.sh (nqs_sbp.py) |
| h48a_y0.14 | 4×8 | 14+14 | 8 | Hg APBC-y | 0.14 y | 32/4/4 | 1000 | h48a_A0.mpack | dw 0.2 | -26.5002(30) | 1.12 | Box, data/nqs, data/nqs/box | runsbp16.sh (nqs_sbp.py) |

## loc126

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loc126_R3b | 12×6 | 31+31 | 8 | Hg | 0 | 32/4/4 | 120 | th126_A0c_cy2.mpack | cy, lr 0.02, decay 60, dw 0.8 | -57.3135(124) | 9.16 | data/nqs/loc/v3070 | runloc5.sh (nqs_sbp_loc.py) |
| loc126_R3c | 12×6 | 31+31 | 8 | Hg | 0 | 32/4/4 | 200 | loc126_R3b.mpack | cy, lr 0.02, decay 100, dw 0.8 | -57.8304(118) | 8.33 | data/nqs/loc/v3070 | runloc5.sh (nqs_sbp_loc.py) |
| loc126_R3x0.05 | 12×6 | 31+31 | 8 | Hg | 0.05 x | 32/4/4 | 200 | loc126_R3c.mpack | cy, current, lr 0.02, decay 100, dw 0.8 | -57.8252(115) | 7.78 | data/nqs/loc/v3070 | runloc8.sh (nqs_sbp_loc.py) |
| loc126_R4c | 12×6 | 31+31 | 8 | Hg | 0 | 32/4/4 | 320 | th126_A0c_cy2.mpack | cy, lr 0.02, decay 100, dw 0.8 | -58.1598(100) | 5.92 | data/nqs/loc/v3070 | runloc9.sh (nqs_sbp_loc.py) |
| loc126_ctrl | 12×6 | 31+31 | 8 | Hg | 0 | 32/4/4 | 0 | th126_A0c_cy2.mpack | cy, dw 0.8 | -58.4080(102) | 6.69 | data/nqs/loc/v3070 | runloc3.sh (nqs_sbp.py) |

## loc168

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| loc168_c0 | 16×8 | 54+54 | 8 | Hg APBC-y | 0 | 32/4/4 | 0 | – | dw 0.8 | -53.9018(2000) | 309 | data/nqs/loc/v3070 | ? (?) |
| loc168_c1 | 16×8 | 54+54 | 8 | Hg APBC-y | 0 | 32/4/4 | 0 | – | dw 0.8 | 58.4756(2794) | 791 | data/nqs/loc/v3070 | ? (?) |
| loc168_c1r2 | 16×8 | 54+54 | 8 | Hg APBC-y | 0 | 32/4/4 | 150 | loc168_c1r.mpack | cy, lr 0.02, decay 75, dw 0.8 | -98.9498(352) | 38.8 | data/nqs/loc/v3070 | runloc9.sh (nqs_sbp_loc.py) |
| loc168_c1r3 | 16×8 | 54+54 | 8 | Hg APBC-y | 0 | 32/4/4 | 150 | loc168_c1r.mpack | cy, lr 0.005, decay 75, dw 0.8 | -102.8633(284) | 25.5 | data/nqs/loc/vbox | runloc10.sh (nqs_sbp_loc.py) |
| loc168_c1re | 16×8 | 54+54 | 8 | Hg APBC-y | 0 | 32/4/4 | 0 | – | dw 0.8 | -100.6085(437) | 28.7 | data/nqs/loc/v3070 | ? (?) |
| loc168_c2 | 16×8 | 54+54 | 8 | Hg APBC-y | 0 | 32/4/4 | 0 | – | dw 0.8 | 85.0584(2877) | 870 | data/nqs/loc/v3070 | ? (?) |
| loc168_c2n | 16×8 | 54+54 | 8 | Hg APBC-y | 0 | 32/4/4 | 0 | – | dw 0.8 | 79.2884(3194) | 898 | data/nqs/loc/v3070 | ? (?) |
| loc168_c3 | 16×8 | 54+54 | 8 | Hg APBC-y | 0 | 32/4/4 | 0 | – | dw 0.8 | -63.6352(1415) | 213 | data/nqs/loc/v3070 | ? (?) |
| loc168_f0c3 | 16×8 | 54+54 | 8 | Hg APBC-y | 0 | 32/4/4 | 80 | loc168_c3_init.mpack | cy, lr 0.03, decay 30, dw 0.8 | -100.1595(503) | 67.6 | data/nqs/loc/vbox | runloc11.sh (nqs_sbp_loc.py) |

## n44n7

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| n44n7_A0 | 4×4 | 7+7 | -4 | t'=0 | 0 | 32/4/4 | 400 | s44n7_A0c2.mpack | lr 0.005 | -41.4694(6) | 0.0504 | Box, data/nqs/box | runsbp8.sh (nqs_sbp.py) |
| n44n7_A0.1 | 4×4 | 7+7 | -4 | t'=0 | 0.1 x | 32/4/4 | 400 | s44n7_A0.1b.mpack | lr 0.005 | -41.4191(7) | 0.0618 | Box, data/nqs/box | runsbp8.sh (nqs_sbp.py) |

## p416

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p416_s1 | 4×16 | 28+28 | 8 | t'=0 | 0 | 32/4/4 | 500 | – | dw 0.2 | -48.5121(77) | 2.88 | Box, data/nqs/box | runsbp18.sh (nqs_sbp.py) |
| p416_s2 | 4×16 | 28+28 | 8 | t'=0 | 0 | 32/4/4 | 500 | p416_s1.mpack | dw 0.2 | -48.5188(69) | 2.5 | Box, data/nqs/box | runsbp18.sh (nqs_sbp.py) |

## p44n5

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p44n5_A0 | 4×4 | 5+5 | 8 | t'=0 | 0 | 32/4/4 | 1000 | – |  | -17.4972(12) | 0.0914 | Box, data/nqs/box | runsbp28c.sh (nqs_sbp.py) |
| p44n5_A0.1 | 4×4 | 5+5 | 8 | t'=0 | 0.1 x | 32/4/4 | 500 | p44n5_A0.mpack |  | -17.4545(13) | 0.106 | Box, data/nqs/box | runsbp28c.sh (nqs_sbp.py) |
| p44n5_A0.2 | 4×4 | 5+5 | 8 | t'=0 | 0.2 x | 32/4/4 | 500 | p44n5_A0.mpack |  | -17.3189(15) | 0.141 | Box, data/nqs/box | runsbp28c.sh (nqs_sbp.py) |
| p44n5_A0.2_cy | 4×4 | 5+5 | 8 | t'=0 | 0.2 x | 32/4/4 | 500 | p44n5_A0.mpack | cy | -17.3206(18) | 0.215 | Box, data/nqs/box | runsbp28c.sh (nqs_sbp.py) |
| p44n5_A0c | 4×4 | 5+5 | 8 | t'=0 | 0 | 32/4/4 | 500 | p44n5_A0.mpack |  | -17.5002(18) | 0.22 | Box, data/nqs/box | runsbp28c.sh (nqs_sbp.py) |
| p44n5_A0c_cy | 4×4 | 5+5 | 8 | t'=0 | 0 | 32/4/4 | 500 | p44n5_A0.mpack | cy | -17.4981(11) | 0.0793 | Box, data/nqs/box | runsbp28c.sh (nqs_sbp.py) |

## p44n7

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p44n7_A0 | 4×4 | 7+7 | 8 | t'=0 | 0 | 32/4/4 | 1500 | – |  | -11.5276(41) | 1.03 | Box, data/nqs/box | runsbp9.sh (nqs_sbp.py) |
| p44n7_A0.1 | 4×4 | 7+7 | 8 | t'=0 | 0.1 x | 32/4/4 | 500 | p44n7_A0.mpack |  | -11.5170(40) | 1.04 | Box, data/nqs/box | runsbp9.sh (nqs_sbp.py) |
| p44n7_A0.2 | 4×4 | 7+7 | 8 | t'=0 | 0.2 x | 32/4/4 | 500 | p44n7_A0.mpack |  | -11.4982(47) | 1.35 | Box, data/nqs/box | runsbp28b.sh (nqs_sbp.py) |
| p44n7_A0.3 | 4×4 | 7+7 | 8 | t'=0 | 0.3 x | 32/4/4 | 500 | p44n7_A0.mpack |  | -11.5026(53) | 1.82 | Box, data/nqs/box | runsbp28b.sh (nqs_sbp.py) |
| p44n7_A0c | 4×4 | 7+7 | 8 | t'=0 | 0 | 32/4/4 | 500 | p44n7_A0.mpack |  | -11.5239(41) | 0.98 | Box, data/nqs/box | runsbp9.sh (nqs_sbp.py) |

## p44n8

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| p44n8_A0 | 4×4 | 8+8 | 8 | t'=0 | 0 | 32/4/4 | 1000 | – | cy, decay 300 | -8.2062(31) | 0.562 | Box, data/nqs/box | runsbp32.sh (nqs_sbp.py) |
| p44n8_A0.1 | 4×4 | 8+8 | 8 | t'=0 | 0.1 x | 32/4/4 | 500 | p44n8_A0.mpack | cy, decay 200 | -8.2153(32) | 0.597 | Box, data/nqs/box | runsbp32.sh (nqs_sbp.py) |
| p44n8_A0.2 | 4×4 | 8+8 | 8 | t'=0 | 0.2 x | 32/4/4 | 500 | p44n8_A0.mpack | cy, decay 200 | -8.2269(31) | 0.612 | Box, data/nqs/box | runsbp32.sh (nqs_sbp.py) |
| p44n8_A0c | 4×4 | 8+8 | 8 | t'=0 | 0 | 32/4/4 | 500 | p44n8_A0.mpack | cy, decay 200 | -8.2053(32) | 0.598 | Box, data/nqs/box | runsbp32.sh (nqs_sbp.py) |

## pd416

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pd416_2 | 4×16 | 28+28 | 8 | t'=0 | 0 | 32/4/4 | 0 | ${MP:-p416_s1}:-p416_s1 | dw 0.2 | -48.4573(574) | 3.29 | data/nqs/diag | runpd416.sh (nqs_sbp.py) |
| pd416_4 | 4×16 | 28+28 | 8 | t'=0 | 0 | 32/4/4 | 0 | ${MP:-p416_s1}:-p416_s1 | dw 0.2 | -48.4573(574) | 3.29 | data/nqs/diag | runpd416.sh (nqs_sbp.py) |
| pd416_6 | 4×16 | 28+28 | 8 | t'=0 | 0 | 32/4/4 | 0 | ${MP:-p416_s1}:-p416_s1 | dw 0.2 | -48.4573(574) | 3.29 | data/nqs/diag | runpd416.sh (nqs_sbp.py) |
| pd416_8 | 4×16 | 28+28 | 8 | t'=0 | 0 | 32/4/4 | 0 | ${MP:-p416_s1}:-p416_s1 | dw 0.2 | -48.4573(574) | 3.29 | data/nqs/diag | runpd416.sh (nqs_sbp.py) |
| pd416_G | 4×16 | 28+28 | 8 | t'=0 | 0 | 32/4/4 | 0 | ${MP:-p416_s1}:-p416_s1 | dw 0.2 | -48.4573(574) | 3.29 | data/nqs/diag | runpd416.sh (nqs_sbp.py) |

## pdA2

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pdA2 | 4×8 | 14+14 | 8 | t'=0 APBC-y | 0 | 32/4/4 | 0 | q48a_A0c.mpack | dw 0.2 | -24.2732(109) | 0.932 | data/nqs/diag | runpd2.sh (nqs_sbp.py) |

## pdD

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pdD | 4×8 | 14+14 | 8 | Hg APBC-y | 0 | 32/4/4 | 0 | – | dw 0.8 | -26.6872(94) | 0.833 | data/nqs/diag | cycle1718.sh (nqs_sbp.py) |

## pdH

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pdH | 4×8 | 14+14 | 8 | Hg APBC-y | 0 | 32/4/4 | 0 | – | dw 0.2 | -26.6725(119) | 1.11 | data/nqs/diag | cycle16.sh (nqs_sbp.py) |

## pdH2

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pdH2 | 4×8 | 14+14 | 8 | Hg APBC-y | 0 | 32/4/4 | 0 | h48a_A0.mpack | dw 0.2 | -26.6725(119) | 1.11 | data/nqs/diag | runpd2.sh (nqs_sbp.py) |

## pdh126

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pdh126_s1 | 12×6 | 31+31 | 8 | Hg | 0 | 32/4/4 | 0 | h126_s1.mpack | dw 0.8 | -58.2736(183) | 4.71 | Box, data/nqs/box, data/nqs/pd126 | runsbp26.sh (nqs_sbp.py) |

## pdh416a

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pdh416a_s1 | 4×16 | 28+28 | 8 | Hg APBC-x | 0 | 32/4/4 | 0 | h416a_s1.mpack | dw 0.8 | -47.7183(183) | 5.37 | Box, data/nqs/pd416, data/nqs/box | runsbp25.sh (nqs_sbp.py) |

## pdq126

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pdq126_s1 | 12×6 | 31+31 | 8 | t'=0 | 0 | 32/4/4 | 0 | q126_s1.mpack | dw 0.8 | -55.9642(174) | 4.24 | Box, data/nqs/box, data/nqs/pd126 | runsbp26.sh (nqs_sbp.py) |

## pdq416a

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pdq416a | 4×16 | 28+28 | 8 | t'=0 APBC-x | 0 | 32/4/4 | 0 | q416a_s2.mpack | dw 0.8 | -48.0192(161) | 3.52 | Box, data/nqs/pd416, data/nqs/box | runsbp25.sh (nqs_sbp.py) |
| pdq416a_s1 | 4×16 | 28+28 | 8 | t'=0 APBC-x | 0 | 32/4/4 | 0 | q416a_s1.mpack | dw 0.8 | -47.9435(170) | 3.91 | Box, data/nqs/pd416, data/nqs/box | runsbp25.sh (nqs_sbp.py) |

## pdx126

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| pdx126_s1 | 12×6 | 31+31 | 8 | t'=-0.2 | 0 | 32/4/4 | 0 | x126_s1.mpack | dw 0.8 | -54.4700(241) | 6.57 | Box, data/nqs/box, data/nqs/pd126 | runsbp26.sh (nqs_sbp.py) |

## q1212

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q1212_addAN | 12×12 | 65+64 | 8 | Hg APBC-x/APBC-y | 0 | 32/4/4 | 200 | g1212_A0.mpack | cy, lr 0.02, decay 100, qK 2,5, rollback 5, dw 0.8 | -106.8640(69) | 11.5 | data/nqs/q1212/v5090 | job1212.sh (nqs_sbp_qp.py) |
| q1212_addAN2 | 12×12 | 65+64 | 8 | Hg APBC-x/APBC-y | 0 | 32/4/4 | 200 | g1212_A0.mpack | cy, lr 0.02, decay 100, qK 2,6, rollback 5, dw 0.8 | -106.7525(69) | 11.5 | data/nqs/q1212/v5090 | job1212.sh (nqs_sbp_qp.py) |
| q1212_addANp | 12×12 | 65+64 | 8 | Hg APBC-x/APBC-y | 0 | 32/4/4 | 200 | g1212_A0.mpack | cy, lr 0.02, decay 100, qK 5,2, rollback 5, dw 0.8 | -106.8438(68) | 11.1 | data/nqs/q1212/v5090 | job1212.sh (nqs_sbp_qp.py) |
| q1212_addN | 12×12 | 65+64 | 8 | Hg APBC-x/APBC-y | 0 | 32/4/4 | 200 | g1212_A0.mpack | cy, lr 0.02, decay 100, qK 3,3, rollback 5, dw 0.8 | -107.2841(68) | 10.8 | data/nqs/q1212/v5090 | job1212.sh (nqs_sbp_qp.py) |
| q1212_remT | 12×12 | 64+63 | 8 | Hg APBC-x/APBC-y | 0 | 32/4/4 | 200 | g1212_A0.mpack | cy, lr 0.02, decay 100, qK 2,4, rollback 5, dw 0.8 | -110.7235(67) | 10.7 | data/nqs/q1212/v5090 | job1212.sh (nqs_sbp_qp.py) |

## q126

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q126_s1 | 12×6 | 31+31 | 8 | t'=0 | 0 | 32/4/4 | 500 | – | dw 0.8 | -55.9665(88) | 4.46 | Box, data/nqs/box, data/nqs/hist, data/nqs/pd126 | runsbp26.sh (nqs_sbp.py) |

## q126h

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q126h_add22 | 12×6 | 32+31 | 8 | Hg | 0 | 32/4/4 | 200 | th126_A0c_cy2.mpack | cy, lr 0.02, decay 100, qK 2,2, rollback 5, dw 0.8 | -56.0784(44) | 4.65 | Box, data/nqs/box | runqp9b.sh (nqs_sbp_qp.py) |
| q126h_add23 | 12×6 | 32+31 | 8 | Hg | 0 | 32/4/4 | 200 | th126_A0c_cy2.mpack | cy, lr 0.02, decay 100, qK 2,3, rollback 5, dw 0.8 | -55.9793(44) | 4.81 | Box, data/nqs/box | runqp10.sh (nqs_sbp_qp.py) |
| q126h_add31 | 12×6 | 32+31 | 8 | Hg | 0 | 32/4/4 | 200 | th126_A0c_cy2.mpack | cy, lr 0.02, decay 100, qK 3,1, rollback 5, dw 0.8 | -56.3805(44) | 4.85 | Box, data/nqs/box | runqp9b.sh (nqs_sbp_qp.py) |
| q126h_add41 | 12×6 | 32+31 | 8 | Hg | 0 | 32/4/4 | 200 | th126_A0c_cy2.mpack | cy, lr 0.02, decay 100, qK 4,1, rollback 5, dw 0.8 | -56.0175(44) | 4.7 | Box, data/nqs/box | runqp10.sh (nqs_sbp_qp.py) |
| q126h_rem03 | 12×6 | 31+30 | 8 | Hg | 0 | 32/4/4 | 200 | th126_A0c_cy2.mpack | cy, lr 0.02, decay 100, qK 0,3, rollback 5, dw 0.8 | -59.7907(43) | 4.65 | Box, data/nqs/box | runqp10.sh (nqs_sbp_qp.py) |
| q126h_rem12 | 12×6 | 31+30 | 8 | Hg | 0 | 32/4/4 | 200 | th126_A0c_cy2.mpack | cy, lr 0.02, decay 100, qK 11,4, rollback 5, dw 0.8 | -60.0110(40) | 3.89 | Box, data/nqs/box | runqp9b.sh (nqs_sbp_qp.py) |
| q126h_rem13 | 12×6 | 31+30 | 8 | Hg | 0 | 32/4/4 | 200 | th126_A0c_cy2.mpack | cy, lr 0.02, decay 100, qK 11,3, rollback 5, dw 0.8 | -60.0628(40) | 4.1 | Box, data/nqs/box | runqp9b.sh (nqs_sbp_qp.py) |
| q126h_rem21 | 12×6 | 31+30 | 8 | Hg | 0 | 32/4/4 | 200 | th126_A0c_cy2.mpack | cy, lr 0.02, decay 100, qK 10,5, rollback 5, dw 0.8 | -59.8098(41) | 4.23 | Box, data/nqs/box | runqp10.sh (nqs_sbp_qp.py) |
| q126h_rem50 | 12×6 | 31+30 | 8 | Hg | 0 | 32/4/4 | 200 | th126_A0c_cy2.mpack | cy, lr 0.02, decay 100, qK 7,0, rollback 5, dw 0.8 | -59.9702(41) | 4.19 | Box, data/nqs/box | runqp10.sh (nqs_sbp_qp.py) |
| q126h_rem60 | 12×6 | 31+30 | 8 | Hg | 0 | 32/4/4 | 200 | th126_A0c_cy2.mpack | cy, lr 0.02, decay 100, qK 6,0, rollback 5, dw 0.8 | -59.9569(41) | 4.23 | Box, data/nqs/box | runqp10.sh (nqs_sbp_qp.py) |

## q416a

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q416a_s1 | 4×16 | 28+28 | 8 | t'=0 APBC-x | 0 | 32/4/4 | 500 | – | dw 0.8 | -47.9537(85) | 3.71 | Box, data/nqs/box | runsbp19b.sh (nqs_sbp.py) |
| q416a_s2 | 4×16 | 28+28 | 8 | t'=0 APBC-x | 0 | 32/4/4 | 500 | q416a_s1.mpack | dw 0.8 | -48.0180(78) | 3.26 | Box, data/nqs/box | runsbp19b.sh (nqs_sbp.py) |

## q48a

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q48a_A0 | 4×8 | 14+14 | 8 | t'=0 APBC-y | 0 | 32/4/4 | 4000 | – | dw 0.2 | -24.2757(31) | 1.2 | Box, data/nqs/box | runsbp10.sh (nqs_sbp.py) |
| q48a_A0c | 4×8 | 14+14 | 8 | t'=0 APBC-y | 0 | 32/4/4 | 1000 | q48a_A0.mpack | dw 0.2 | -24.2775(30) | 1.15 | Box, data/nqs/box | runsbp12.sh (nqs_sbp.py) |
| q48a_x0.2 | 4×8 | 14+14 | 8 | t'=0 APBC-y | 0.2 x | 32/4/4 | 1000 | q48a_A0.mpack | dw 0.2 | -24.0867(33) | 1.41 | Box, data/nqs/box | runsbp12.sh (nqs_sbp.py) |
| q48a_y0.14 | 4×8 | 14+14 | 8 | t'=0 APBC-y | 0.14 y | 32/4/4 | 1000 | q48a_A0.mpack | dw 0.2 | -24.1638(31) | 1.18 | Box, data/nqs/box | runsbp12.sh (nqs_sbp.py) |

## q48p

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q48p_A0 | 4×8 | 14+14 | 8 | t'=0 | 0 | 32/4/4 | 4000 | – | dw 0.2 | -24.4232(31) | 1.08 | Box, data/nqs/box | runsbp10.sh (nqs_sbp.py) |
| q48p_A0c | 4×8 | 14+14 | 8 | t'=0 | 0 | 32/4/4 | 1000 | q48p_A0.mpack | dw 0.2 | -24.4132(28) | 0.946 | Box, data/nqs/box | runsbp13.sh (nqs_sbp.py) |
| q48p_x0.2 | 4×8 | 14+14 | 8 | t'=0 | 0.2 x | 32/4/4 | 1000 | q48p_A0.mpack | dw 0.2 | -24.2043(32) | 1.17 | Box, data/nqs/box | runsbp13.sh (nqs_sbp.py) |
| q48p_y0.14 | 4×8 | 14+14 | 8 | t'=0 | 0.14 y | 32/4/4 | 1000 | q48p_A0.mpack | dw 0.2 | -24.3205(30) | 1.01 | Box, data/nqs/box | runsbp13.sh (nqs_sbp.py) |

## q5

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| q5_54_K00 | 4×4 | 5+4 | 8 | t'=0 | 0 | 32/4/4 | 300 | p44n5_A0c_cy.mpack | cy, lr 0.01, decay 100, qK 0,0, rollback 5 | -16.1748(16) | 0.0805 | Box, data/nqs/box | runqp8.sh (nqs_sbp_qp.py) |
| q5_54_K10 | 4×4 | 5+4 | 8 | t'=0 | 0 | 32/4/4 | 300 | p44n5_A0c_cy.mpack | cy, qp64, lr 0.01, decay 100, qK 1,0, rollback 5 | -16.9862(15) | 0.0767 | Box, data/nqs/box | runqp6.sh (nqs_sbp_qp.py) |
| q5_65_K11 | 4×4 | 6+5 | 8 | t'=0 | 0 | 32/4/4 | 300 | p44n5_A0c_cy.mpack | cy, lr 0.01, decay 100, qK 1,1, rollback 5 | -16.1813(24) | 0.185 | Box, data/nqs/box | runqp8.sh (nqs_sbp_qp.py) |
| q5_65_K20 | 4×4 | 6+5 | 8 | t'=0 | 0 | 32/4/4 | 300 | p44n5_A0c_cy.mpack | cy, lr 0.01, decay 100, qK 2,0, rollback 5 | -16.1827(21) | 0.129 | Box, data/nqs/box | runqp8.sh (nqs_sbp_qp.py) |

## qa44

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qa44_76_K02_s | 4×4 | 7+6 | 8 | t'=0 | 0.3 x | 16/2/2 | 800 | – | cy, qp64, lr 0.01, decay 250, qK 0,2, dw 0.8 | -12.9621(58) | 1.02 | Box, data/nqs/box | runqp4.sh (nqs_sbp_qp.py) |
| qa44_76_K11_s | 4×4 | 7+6 | 8 | t'=0 | 0.3 x | 16/2/2 | 800 | – | cy, qp64, lr 0.01, decay 250, qK 1,1, dw 0.8 | -13.3228(45) | 0.642 | Box, data/nqs/box | runqp4.sh (nqs_sbp_qp.py) |
| qa44_76_K20_s | 4×4 | 7+6 | 8 | t'=0 | 0.3 x | 16/2/2 | 800 | – | cy, qp64, lr 0.01, decay 250, qK 2,0, dw 0.8 | NaN | nan | Box, data/nqs/box | runqp4.sh (nqs_sbp_qp.py) |
| qa44_77_s | 4×4 | 7+7 | 8 | t'=0 | 0.3 x | 16/2/2 | 800 | – | cy, qp64, lr 0.01, decay 250, qK 0,0, dw 0.8 | -11.4714(95) | 2.66 | Box, data/nqs/box | runqp4.sh (nqs_sbp_qp.py) |

## qp0

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qp0_N | 12×6 | 31+31 | 0 | Hg | 0 | 8/1/1 | 300 | – | nobf | -120.0737(0) | 8.42e-07 | Box, data/nqs/box | runqp0.sh (nqs_sbp_qp.py) |
| qp0_add31 | 12×6 | 32+31 | 0 | Hg | 0 | 8/1/1 | 300 | – | nobf, qK 3,1 | NaN | nan | Box, data/nqs/box | runqp0.sh (nqs_sbp_qp.py) |
| qp0_rem113 | 12×6 | 31+30 | 0 | Hg | 0 | 8/1/1 | 300 | – | nobf, qK 11,3 | NaN | nan | Box, data/nqs/box | runqp0.sh (nqs_sbp_qp.py) |
| qp0_rem113b | 12×6 | 31+30 | 0 | Hg | 0 | 8/1/1 | 150 | – |  | -119.1435(0) | 2.03e-05 | Box, data/nqs/box | ? (?) |

## qp44

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qp44_76_K00 | 4×4 | 7+6 | 8 | t'=0 | 0 | 16/2/2 | 400 | – | cy, qp64, decay 150, qK 0,0, dw 0.8 | -8.3994(282) | 15 | Box, data/nqs/box | runqp1.sh (nqs_sbp_qp.py) |
| qp44_76_K10 | 4×4 | 7+6 | 8 | t'=0 | 0 | 16/2/2 | 400 | – | cy, qp64, decay 150, qK 1,0, dw 0.8 | -12.0386(85) | 1.99 | Box, data/nqs/box | runqp1.sh (nqs_sbp_qp.py) |
| qp44_76_K11 | 4×4 | 7+6 | 8 | t'=0 | 0 | 16/2/2 | 400 | – | cy, qp64, decay 150, qK 1,1, dw 0.8 | -13.2191(48) | 0.704 | Box, data/nqs/box | runqp1.sh (nqs_sbp_qp.py) |
| qp44_76_K20 | 4×4 | 7+6 | 8 | t'=0 | 0 | 16/2/2 | 400 | – | cy, qp64, decay 150, qK 2,0, dw 0.8 | -12.9968(52) | 0.795 | Box, data/nqs/box | runqp1.sh (nqs_sbp_qp.py) |
| qp44_76_K21 | 4×4 | 7+6 | 8 | t'=0 | 0 | 16/2/2 | 400 | – | cy, qp64, decay 150, qK 2,1, dw 0.8 | -12.2692(62) | 1.17 | Box, data/nqs/box | runqp1.sh (nqs_sbp_qp.py) |
| qp44_76_K22 | 4×4 | 7+6 | 8 | t'=0 | 0 | 16/2/2 | 400 | – | cy, qp64, decay 150, qK 2,2, dw 0.8 | -11.0653(94) | 2.57 | Box, data/nqs/box | runqp1.sh (nqs_sbp_qp.py) |
| qp44_77_s | 4×4 | 7+7 | 8 | t'=0 | 0 | 16/2/2 | 400 | – | cy, qp64, decay 150, qK 0,0, dw 0.8 | NaN | nan | Box, data/nqs/box | runqp2.sh (nqs_sbp_qp.py) |

## qpdbg

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qpdbg | 12×6 | 32+31 | 0 | Hg | 0 | 8/1/1 | 60 | – |  | NaN | nan | Box, data/nqs/box | ? (?) |

## qpdbg2

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| qpdbg2 | 12×6 | 32+31 | 0 | Hg | 0 | 8/1/1 | 150 | – |  | -120.5336(1) | 0.000167 | Box, data/nqs/box | ? (?) |

## r44

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| r44_A0 | 4×4 | 4+4 | -4 | t'=0 | 0 | None/None/None | 1500 | – |  | -26.8714(16) | 0.304 | Box, data/nqs, data/nqs/box | run44.sh (nqs_ahm.py) |
| r44_A0.1 | 4×4 | 4+4 | -4 | t'=0 | 0.1 x | None/None/None | 500 | r44_A0.mpack |  | -26.8316(16) | 0.32 | Box, data/nqs, data/nqs/box | run44.sh (nqs_ahm.py) |
| r44_A0.15 | 4×4 | 4+4 | -4 | t'=0 | 0.15 x | None/None/None | 500 | r44_A0.mpack |  | -26.7771(15) | 0.31 | Box, data/nqs/box | run84.sh (nqs_ahm.py) |
| r44_A0.2 | 4×4 | 4+4 | -4 | t'=0 | 0.2 x | None/None/None | 500 | r44_A0.mpack |  | -26.7004(15) | 0.321 | Box, data/nqs, data/nqs/box | run44.sh (nqs_ahm.py) |
| r44_A0.3 | 4×4 | 4+4 | -4 | t'=0 | 0.3 x | None/None/None | 500 | r44_A0.mpack |  | -26.4884(17) | 0.344 | Box, data/nqs, data/nqs/box | run44.sh (nqs_ahm.py) |
| r44_A0c | 4×4 | 4+4 | -4 | t'=0 | 0 | None/None/None | 500 | r44_A0.mpack |  | -26.8763(15) | 0.279 | Box, data/nqs/box | run84.sh (nqs_ahm.py) |

## rh168

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rh168_A0c | 16×8 | 54+54 | 8 | Hg APBC-y | 0 | 32/4/4 | 200 | rh168_x0.075.mpack | cy, decay 100, dw 0.8 | -107.3410(58) | 8.31 | data/nqs/rh168/final, data/nqs/rh168/live | runsbp36.sh (nqs_sbp2.py) |
| rh168_x0.075 | 16×8 | 54+54 | 8 | Hg APBC-y | 0.075 x | 32/4/4 | 500 | – | cy, dw 0.8 | -106.5465(259) | 10.6 | data/nqs/rh168/final, data/nqs/rh168/live | runsbp36.sh (nqs_sbp2.py) |
| rh168_x0.075c | 16×8 | 54+54 | 8 | Hg APBC-y | 0.075 x | 32/4/4 | 200 | rh168_x0.075.mpack | cy, decay 100, dw 0.8 | -107.2306(59) | 8.49 | data/nqs/rh168/final | runsbp36.sh (nqs_sbp2.py) |

## rq126

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rq126_A0c | 12×6 | 31+31 | 8 | t'=0 | 0 | 32/4/4 | 200 | – | dw 0.8 | -56.1528(38) | 3.32 | Box, data/nqs/box | runsbp35.sh (nqs_sbp2.py) |
| rq126_x0.10 | 12×6 | 31+31 | 8 | t'=0 | 0.1 x | 32/4/4 | 500 | – | cy, dw 0.8 | -55.8984(41) | 3.94 | Box, data/nqs/box | runsbp34.sh (nqs_sbp.py) |
| rq126_x0.10c | 12×6 | 31+31 | 8 | t'=0 | 0.1 x | 32/4/4 | 200 | – | dw 0.8 | -56.0420(37) | 3.31 | Box, data/nqs/box | runsbp35.sh (nqs_sbp2.py) |

## s44

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s44_A0 | 4×4 | 4+4 | -4 | t'=0 | 0 | 32/4/4 | 400 | – |  | -26.9175(5) | 0.0191 | Box, data/nqs, data/nqs/box | runsbp.sh (nqs_sbp.py) |
| s44_A0.1 | 4×4 | 4+4 | -4 | t'=0 | 0.1 x | 32/4/4 | 200 | s44_A0.mpack |  | -26.8753(5) | 0.016 | Box, data/nqs, data/nqs/box | runsbp.sh (nqs_sbp.py) |
| s44_A0.2 | 4×4 | 4+4 | -4 | t'=0 | 0.2 x | 32/4/4 | 200 | s44_A0.mpack |  | -26.7499(7) | 0.0303 | Box, data/nqs, data/nqs/box | runsbp.sh (nqs_sbp.py) |
| s44_A0c | 4×4 | 4+4 | -4 | t'=0 | 0 | 32/4/4 | 200 | s44_A0.mpack |  | -26.9180(5) | 0.0194 | Box, data/nqs, data/nqs/box | runsbp.sh (nqs_sbp.py) |

## s44n7

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s44n7_A0 | 4×4 | 7+7 | -4 | t'=0 | 0 | 32/4/4 | 400 | – |  | -41.4610(11) | 0.0777 | Box, data/nqs, data/nqs/box | runsbp2.sh (nqs_sbp.py) |
| s44n7_A0.1 | 4×4 | 7+7 | -4 | t'=0 | 0.1 x | 32/4/4 | 200 | s44n7_A0.mpack |  | -41.4163(11) | 0.0771 | Box, data/nqs, data/nqs/box | runsbp2.sh (nqs_sbp.py) |
| s44n7_A0.15 | 4×4 | 7+7 | -4 | t'=0 | 0.15 x | 32/4/4 | 200 | s44n7_A0.mpack |  | -41.3571(14) | 0.112 | Box, data/nqs, data/nqs/box | runsbp2.sh (nqs_sbp.py) |
| s44n7_A0.1b | 4×4 | 7+7 | -4 | t'=0 | 0.1 x | 32/4/4 | 600 | s44n7_A0.1.mpack |  | -41.4196(10) | 0.0698 | Box, data/nqs/box | runsbp3.sh (nqs_sbp.py) |
| s44n7_A0c | 4×4 | 7+7 | -4 | t'=0 | 0 | 32/4/4 | 200 | s44n7_A0.mpack |  | -41.4669(9) | 0.0519 | Box, data/nqs, data/nqs/box | runsbp2.sh (nqs_sbp.py) |
| s44n7_A0c2 | 4×4 | 7+7 | -4 | t'=0 | 0 | 32/4/4 | 600 | s44n7_A0c.mpack |  | -41.4685(9) | 0.0512 | Box, data/nqs/box | runsbp3.sh (nqs_sbp.py) |

## s66

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s66_A0 | 4×4 | 6+6 | 8 | t'=0 | 0 | 32/4/4 | 1000 | – | decay 300 | -14.8317(50) | 0.802 | data/nqs/i9 | runs66.sh (nqs_sbp.py) |

## s77

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s77_dw | 4×4 | 7+7 | 8 | t'=0 | 0 | 32/4/4 | 1000 | – | decay 300, dw 0.8 | -11.5300(55) | 0.907 | Box, data/nqs/box | runsym2.sh (nqs_sbp.py) |
| s77_dwp | 4×4 | 7+7 | 8 | t'=0 | 0 | 32/4/4 | 1000 | – | decay 300, dw 0.8 | -11.6573(54) | 0.913 | Box, data/nqs/box | runsym2.sh (nqs_sbp.py) |
| s77_dwpc | 4×4 | 7+7 | 8 | t'=0 | 0 | 32/4/4 | 1000 | s77_dwp.mpack | decay 300, dw 0.8 | -11.6954(59) | 1.11 | data/nqs/i9 | runs77c.sh (nqs_sbp.py) |
| s77_ft | 4×4 | 7+7 | 8 | t'=0 | 0 | 32/4/4 | 500 | p44n7_A0.mpack | lr 0.01, decay 150 | -11.4475(73) | 1.69 | Box, data/nqs/box | runsym1.sh (nqs_sbp.py) |

## s84

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s84_A0 | 8×4 | 8+8 | -4 | t'=0 | 0 | 32/4/4 | 800 | – |  | -53.6118(12) | 0.0805 | Box, data/nqs, data/nqs/box | runsbp.sh (nqs_sbp.py) |
| s84_A0c | 8×4 | 8+8 | -4 | t'=0 | 0 | 32/4/4 | 300 | s84_A0.mpack |  | -53.6141(12) | 0.08 | Box, data/nqs, data/nqs/box | runsbp.sh (nqs_sbp.py) |
| s84_x0.1 | 8×4 | 8+8 | -4 | t'=0 | 0.1 x | 32/4/4 | 300 | s84_A0.mpack |  | -53.5265(11) | 0.0773 | Box, data/nqs, data/nqs/box | runsbp.sh (nqs_sbp.py) |
| s84_y0.1 | 8×4 | 8+8 | -4 | t'=0 | 0.1 y | 32/4/4 | 300 | s84_A0.mpack |  | -53.5302(12) | 0.0835 | Box, data/nqs, data/nqs/box | runsbp.sh (nqs_sbp.py) |

## s84n7

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s84n7_A0 | 8×4 | 14+14 | -4 | t'=0 | 0 | 32/4/4 | 800 | – |  | -83.4125(21) | 0.226 | Box, data/nqs, data/nqs/box | runsbp2.sh (nqs_sbp.py) |
| s84n7_A0c | 8×4 | 14+14 | -4 | t'=0 | 0 | 32/4/4 | 300 | s84n7_A0.mpack |  | -83.4170(17) | 0.201 | Box, data/nqs, data/nqs/box | runsbp2.sh (nqs_sbp.py) |
| s84n7_x0.07 | 8×4 | 14+14 | -4 | t'=0 | 0.07 x | 32/4/4 | 300 | s84n7_A0.mpack |  | -83.3638(19) | 0.198 | Box, data/nqs, data/nqs/box | runsbp2.sh (nqs_sbp.py) |
| s84n7_y0.1 | 8×4 | 14+14 | -4 | t'=0 | 0.1 y | 32/4/4 | 300 | s84n7_A0.mpack |  | -83.3115(22) | 0.299 | Box, data/nqs, data/nqs/box | runsbp2.sh (nqs_sbp.py) |

## s88

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s88_A0 | 8×8 | 16+16 | -4 | t'=0 | 0 | 32/4/4 | 800 | – |  | -108.0652(27) | 0.431 | Box, data/nqs/box | runsbp5.sh (nqs_sbp.py) |
| s88_A0c | 8×8 | 16+16 | -4 | t'=0 | 0 | 32/4/4 | 300 | s88_A0.mpack |  | -108.0706(25) | 0.409 | Box, data/nqs/box | runsbp5.sh (nqs_sbp.py) |
| s88_x0.07 | 8×8 | 16+16 | -4 | t'=0 | 0.07 x | 32/4/4 | 300 | s88_A0.mpack |  | -107.9855(26) | 0.438 | Box, data/nqs/box | runsbp5.sh (nqs_sbp.py) |

## s88n7

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s88n7_A0 | 8×8 | 28+28 | -4 | t'=0 | 0 | 32/4/4 | 1200 | – |  | -166.3824(31) | 0.596 | Box, data/nqs/box | runsbp6.sh (nqs_sbp.py) |
| s88n7_A0c | 8×8 | 28+28 | -4 | t'=0 | 0 | 32/4/4 | 400 | s88n7_A0.mpack |  | -166.3949(22) | 0.54 | Box, data/nqs/box | runsbp7.sh (nqs_sbp.py) |
| s88n7_x0.07 | 8×8 | 28+28 | -4 | t'=0 | 0.07 x | 32/4/4 | 400 | s88n7_A0.mpack |  | -166.2937(22) | 0.563 | Box, data/nqs/box | runsbp7.sh (nqs_sbp.py) |

## sq

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| sq_h416a_s1 | 4×16 | 28+28 | 8 | Hg APBC-x | 0 | 32/4/4 | 0 | h416a_s1.mpack | dw 0.8 | -47.7183(183) | 5.37 | Box, data/nqs/box | runsbp26.sh (nqs_sbp.py) |
| sq_q416a_s1 | 4×16 | 28+28 | 8 | t'=0 APBC-x | 0 | 32/4/4 | 0 | q416a_s1.mpack | dw 0.8 | -47.9435(170) | 3.91 | Box, data/nqs/box | runsbp26.sh (nqs_sbp.py) |
| sq_q416a_s2 | 4×16 | 28+28 | 8 | t'=0 APBC-x | 0 | 32/4/4 | 0 | q416a_s2.mpack | dw 0.8 | -48.0192(161) | 3.52 | Box, data/nqs/box | runsbp26.sh (nqs_sbp.py) |

## stest

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| stest | 4×4 | 4+4 | -4 | t'=0 | 0 | 16/2/2 | 100 | – |  | -26.9166(29) | 0.0341 | Box, data/nqs/box | ? (?) |

## t

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t_12_11_0_1 | 6×6 | 12+11 | 0 | Hg APBC-x/APBC-y | 0 | 8/1/1 | 0 | – |  | -46.9985(370) | 4.27 | data/nqs/q1212/v2test | ? (?) |
| t_12_11_1_2 | 6×6 | 12+11 | 0 | Hg APBC-x/APBC-y | 0 | 8/1/1 | 0 | – |  | -45.9446(371) | 4.41 | data/nqs/q1212/v2test | ? (?) |
| t_13_12_0_2 | 6×6 | 13+12 | 0 | Hg APBC-x/APBC-y | 0 | 8/1/1 | 0 | – |  | -50.9986(258) | 1.77 | data/nqs/q1212/v2test | ? (?) |
| t_13_12_1_3 | 6×6 | 13+12 | 0 | Hg APBC-x/APBC-y | 0 | 8/1/1 | 0 | – |  | -50.1166(296) | 2.47 | data/nqs/q1212/v2test | ? (?) |

## t1

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t1 | 4×4 | 4+4 | -4 | t'=0 | 0 | 32/4/4 | 40 | – |  | NaN | nan | Box, data/nqs/box | ? (?) |

## t2

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t2 | 4×4 | 4+4 | -4 | t'=0 | 0 | 32/4/4 | 60 | – |  | -26.9212(30) | 0.0341 | Box, data/nqs/box | ? (?) |

## t44

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t44_loc | 4×4 | 5+5 | 8 | t'=0 | 0 | 32/4/4 | 0 | – |  | -7.1409(784) | 70.6 | data/nqs/loc | ? (?) |
| t44_loc2 | 4×4 | 5+5 | 8 | t'=0 | 0 | 32/4/4 | 0 | – |  | -8.4541(805) | 70.7 | data/nqs/loc | ? (?) |
| t44_trunc | 4×4 | 5+5 | 8 | t'=0 | 0 | 32/4/4 | 0 | – |  | -7.1409(784) | 70.6 | data/nqs/loc | ? (?) |

## t44b

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t44b_15bgw | 4×4 | 5+5 | 8 | t'=0 | 0 | 32/4/4 | 60 | p44n5_A0c_cy.mpack | cy, lr 0.01, decay 30 | -17.4703(33) | 0.359 | data/nqs/loc | runloc2.sh (nqs_sbp_loc.py) |
| t44b_2bgw | 4×4 | 5+5 | 8 | t'=0 | 0 | 32/4/4 | 60 | p44n5_A0c_cy.mpack | cy, lr 0.01, decay 30 | -17.4893(23) | 0.183 | data/nqs/loc | runloc2.sh (nqs_sbp_loc.py) |

## t44e

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t44e_A0 | 4×4 | 5+5 | 8 | t'=0 | 0 | 32/4/4 | 0 | – |  | -11.4736(560) | 40 | data/nqs/loc | ? (?) |
| t44e_W0 | 4×4 | 5+5 | 8 | t'=0 | 0 | 32/4/4 | 0 | – |  | -11.2887(598) | 48.9 | data/nqs/loc | ? (?) |
| t44e_m | 4×4 | 5+5 | 8 | t'=0 | 0 | 32/4/4 | 0 | – |  | -12.8413(528) | 37 | data/nqs/loc | ? (?) |
| t44e_mA | 4×4 | 5+5 | 8 | t'=0 | 0 | 32/4/4 | 0 | – |  | -17.0541(165) | 4.55 | data/nqs/loc | ? (?) |

## t44l

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| t44l_15bg | 4×4 | 5+5 | 8 | t'=0 | 0 | 32/4/4 | 0 | – |  | -11.0535(681) | 52.3 | data/nqs/loc | ? (?) |
| t44l_15bgw | 4×4 | 5+5 | 8 | t'=0 | 0 | 32/4/4 | 0 | – |  | -12.8413(528) | 37 | data/nqs/loc | ? (?) |
| t44l_2bg | 4×4 | 5+5 | 8 | t'=0 | 0 | 32/4/4 | 0 | – |  | -15.5641(405) | 21.2 | data/nqs/loc | ? (?) |
| t44l_2bgw | 4×4 | 5+5 | 8 | t'=0 | 0 | 32/4/4 | 0 | – |  | -16.5986(273) | 9.16 | data/nqs/loc | ? (?) |

## test

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| test | 4×4 | 4+4 | -4 | t'=0 | 0 | None/None/None | 20 | – |  | -26.8619(111) | 0.497 | Box, data/nqs/box | ? (?) |

## th126

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| th126_A0c | 12×6 | 31+31 | 8 | Hg | 0 | 32/4/4 | 200 | h126_s1.mpack | dw 0.8 | -58.2983(47) | 5.31 | Box, data/nqs/box | runsbp28b.sh (nqs_sbp.py) |
| th126_A0c_cy | 12×6 | 31+31 | 8 | Hg | 0 | 32/4/4 | 200 | h126_s1.mpack | cy, dw 0.8 | -58.3023(45) | 4.85 | Box, data/nqs/box, data/nqs/hist | runsbp28d.sh (nqs_sbp.py) |
| th126_A0c_cy2 | 12×6 | 31+31 | 8 | Hg | 0 | 32/4/4 | 200 | th126_A0c_cy.mpack | cy, decay 100, dw 0.8 | -58.4231(43) | 4.62 | Box, data/nqs/box, data/nqs/hist | runsbp31.sh (nqs_sbp.py) |
| th126_x0.05 | 12×6 | 31+31 | 8 | Hg | 0.05 x | 32/4/4 | 200 | th126_A0c_cy2.mpack | cy, current, decay 100, dw 0.8 | -58.3621(78) | 3.78 | Box, data/nqs/box | runtest1.sh (nqs_sbp.py) |
| th126_x0.10 | 12×6 | 31+31 | 8 | Hg | 0.1 x | 32/4/4 | 200 | h126_s1.mpack | dw 0.8 | -58.0831(46) | 5.05 | Box, data/nqs/box, data/nqs/hist | runsbp28c.sh (nqs_sbp.py) |
| th126_x0.10_cy | 12×6 | 31+31 | 8 | Hg | 0.1 x | 32/4/4 | 200 | h126_s1.mpack | cy, dw 0.8 | -58.0930(47) | 5.06 | Box, data/nqs/box, data/nqs/hist | runsbp28d.sh (nqs_sbp.py) |
| th126_x0.10_cy2 | 12×6 | 31+31 | 8 | Hg | 0.1 x | 32/4/4 | 200 | th126_x0.10_cy.mpack | cy, decay 100, dw 0.8 | -58.2062(41) | 4.15 | Box, data/nqs/box, data/nqs/hist | runsbp31.sh (nqs_sbp.py) |
| th126_y0.10 | 12×6 | 31+31 | 8 | Hg | 0.1 y | 32/4/4 | 200 | h126_s1.mpack | dw 0.8 | -58.1182(47) | 5.16 | Box, data/nqs/box | runsbp28c.sh (nqs_sbp.py) |

## tq126

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tq126_A0c | 12×6 | 31+31 | 8 | t'=0 | 0 | 32/4/4 | 200 | --chunk | dw 0.8 | -55.9958(43) | 4.22 | Box, data/nqs/box, data/nqs/hist | runsbp27.sh (nqs_sbp.py) |
| tq126_A0c_cy | 12×6 | 31+31 | 8 | t'=0 | 0 | 32/4/4 | 200 | q126_s1.mpack | cy, dw 0.8 | -55.9703(44) | 4.46 | Box, data/nqs/box, data/nqs/hist | runsbp28c.sh (nqs_sbp.py) |
| tq126_x0.10 | 12×6 | 31+31 | 8 | t'=0 | 0.1 x | 32/4/4 | 200 | --chunk | dw 0.8 | -55.8184(45) | 4.65 | Box, data/nqs/box, data/nqs/hist | runsbp27.sh (nqs_sbp.py) |
| tq126_x0.10_cy | 12×6 | 31+31 | 8 | t'=0 | 0.1 x | 32/4/4 | 200 | q126_s1.mpack | cy, dw 0.8 | -55.8625(44) | 4.54 | Box, data/nqs/box, data/nqs/hist | runsbp28c.sh (nqs_sbp.py) |
| tq126_x0.15 | 12×6 | 31+31 | 8 | t'=0 | 0.15 x | 32/4/4 | 200 | --chunk | dw 0.8 | -55.6581(47) | 4.87 | Box, data/nqs/box, data/nqs/hist | runsbp27.sh (nqs_sbp.py) |
| tq126_y0.10 | 12×6 | 31+31 | 8 | t'=0 | 0.1 y | 32/4/4 | 200 | --chunk | dw 0.8 | -55.8991(46) | 4.72 | Box, data/nqs/box, data/nqs/hist | runsbp27.sh (nqs_sbp.py) |

## tx126

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| tx126_A0 | 12×6 | 30+30 | 8 | Hg APBC-x | 0 | 32/4/4 | 400 | th126_A0c_cy2.mpack | cy, current, decay 150, dw 0.8 | -61.6043(78) | 3.85 | Box, data/nqs/box | runtest1.sh (nqs_sbp.py) |
| tx126_x0.05 | 12×6 | 30+30 | 8 | Hg APBC-x | 0.05 x | 32/4/4 | 200 | tx126_A0.mpack | cy, current, decay 100, dw 0.8 | -61.5893(76) | 3.53 | Box, data/nqs/box | runtest1.sh (nqs_sbp.py) |

## u

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| u_12_11_1_2 | 6×6 | 12+11 | 0 | Hg APBC-x/APBC-y | 0 | 8/1/1 | 0 | – |  | -49.3136(0) | 2.66e-09 | data/nqs/q1212/v2test | ? (?) |
| u_12_11_2_1 | 6×6 | 12+11 | 0 | Hg APBC-x/APBC-y | 0 | 8/1/1 | 0 | – |  | -49.3136(0) | 2.63e-09 | data/nqs/q1212/v2test | ? (?) |
| u_13_12_1_3 | 6×6 | 13+12 | 0 | Hg APBC-x/APBC-y | 0 | 8/1/1 | 0 | – |  | -51.7956(0) | 3.58e-09 | data/nqs/q1212/v2test | ? (?) |
| u_13_12_3_1 | 6×6 | 13+12 | 0 | Hg APBC-x/APBC-y | 0 | 8/1/1 | 0 | – |  | -51.7956(0) | 3.66e-09 | data/nqs/q1212/v2test | ? (?) |

## val126

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| val126 | 12×6 | 31+31 | 8 | Hg | 0 | 32/4/4 | 0 | – | dw 0.8 | -58.4111(43) | 4.68 | data/nqs/rh168/final | ? (?) |

## x126

| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| x126_s1 | 12×6 | 31+31 | 8 | t'=-0.2 | 0 | 32/4/4 | 500 | – | dw 0.8 | -54.4374(111) | 6.22 | Box, data/nqs/box, data/nqs/pd126 | runsbp26.sh (nqs_sbp.py) |
| t1015 | 10×15 | 66+66 | 8 | Hg | 0 | 32/4/4 | 200 | u1010_10x15.mpack | cy, dw 0.8, APBC-x, lr 0.02 decay 100 | -115.9092(199) | 12.28 | Box, data/nqs/joint/fold | runfull1015.sh (nqs_sbp.py) |
| p44n7_hg | 4×4 | 7+7 | 8 | Hg | 0 | 32/4/4 | 500 | – | cy, dw 0.8, PBC; ED −14.428966 | -14.4054(23) | 0.174 | Box, data/nqs/ed44 | run44box.sh (nqs_sbp.py) |
| j33_99 | 3×3 + 9×9 joint | 4+4 / 36+36 | 8 | Hg AP/AP | 0 | 32/4/4 | 400+320 | – | cy, dw 0.8, ns 1024/Cluster; ED 3×3 −4.602082 | 3×3 −4.5822(30), 9×9 −61.0165(134) | 0.593 / 10.59 | Box + vast PRO 4000, data/nqs/ed33 | runj99.sh, run99_4k.sh (nqs_sbp_joint.py) |
| t1212c | 12×12 | 64+64 | 8 | Hg AP/AP | 0 | 32/4/4 | 200 | u99_12x12 (j33_99 9×9 entfaltet) | cy, dw 0.8, lr 0.02 decay 100 | -105.807(28) | 23.62 | vast PRO 4000, data/nqs/ed33/v4000 | job4k2.sh (nqs_sbp.py) |
| t139 | 13×9 | 52+52 | 8 | Hg AP/AP | 0 | 32/4/4 | 200 | u99_13x9 (j33_99 9×9 entfaltet) | cy, dw 0.8, lr 0.02 decay 100 | -87.7305(198) | 11.64 | vast PRO 4000, data/nqs/ed33/v4000 | job4k2.sh (nqs_sbp.py) |
| p63_hg | 6×3 | 8+8 | 8 | Hg AP/AP | 0 | 32/4/4 | 500 | – | cy, dw 0.8; ED −12.230498508 | -12.0517(59) | 0.954 | Box, data/nqs/ed63 | runq63.sh (nqs_sbp.py) |
| q63_98_K21 | 6×3 | 9+8 | 8 | Hg AP/AP | 0 | 32/4/4 | 300 | p63_hg | qK 2,1, lr 0.01 | -9.6649(67) | 1.263 | Box, data/nqs/ed63 | runq63.sh (nqs_sbp_qp.py) |
| q63_87_K50 | 6×3 | 8+7 | 8 | Hg AP/AP | 0 | 32/4/4 | 300 | p63_hg | qK 5,0, lr 0.01 | -13.0552(58) | 1.033 | Box, data/nqs/ed63 | runq63.sh (nqs_sbp_qp.py) |
| s44n7_hg | 4×4 | 7+7 | 8 | Hg PBC | 0 | 32/4/4 | 500 | – | slater, cy, lr 0.02 decay 200; ED −14.428966 | -14.3994(41) | 0.554 | vast 4080, data/nqs/slater/v | vjob.sh (nqs_sbp.py --slater) |
| s63_hg | 6×3 | 8+8 | 8 | Hg AP/AP | 0 | 32/4/4 | 500 | – | slater, slk 2,0;5,1, cy; ED −12.230499 | -12.0340(64) | 1.241 | vast 4080, data/nqs/slater/v | vjob.sh (nqs_sbp.py --slater) |
| s1010 | 10×10 | 44+44 | 8 | Hg APBC-x | 0 | 32/4/4 | 300 | – | slater, cy, lr 0.02 decay 100, ns 2048 | -76.7229(173) | 8.97 | vast 4080, data/nqs/slater/v | vjob.sh (nqs_sbp.py --slater) |
| b1010 | 10×10 | 44+44 | 8 | Hg APBC-x | 0 | 32/4/4 | 300 | – | cy, dw 0.8, lr 0.02 decay 100, ns 2048 (Vergleich zu s1010) | -76.1960(200) | 12.12 | vast 4080, data/nqs/slater/v | vjob.sh (nqs_sbp.py) |
| pd_s1010 | 10×10 | 44+44 | 8 | Hg APBC-x | 0 | 32/4/4 | 0 | s1010 | slater, P_d 8192 Paare | -76.7646(443) | 7.18 | vast 4080, data/nqs/slater/v | pjob.sh (nqs_sbp.py --pair) |
| pd_b1010 | 10×10 | 44+44 | 8 | Hg APBC-x | 0 | 32/4/4 | 0 | b1010 | P_d 8192 Paare | -76.1152(586) | 12.58 | vast 4080, data/nqs/slater/v | pjob.sh (nqs_sbp.py --pair) |
| s1212 | 12×12 | 64+64 | 8 | Hg APBC-x/APBC-y | 0 | 32/4/4 | 500 | – | slater, cy, lr 0.02 decay 100, ns 2048 | -107.4654(206) | 12.97 | vast 4080, data/nqs/slater/v | s12job2.sh (nqs_sbp.py --slater) |
| pd_s1212 | 12×12 | 64+64 | 8 | Hg APBC-x/APBC-y | 0 | 32/4/4 | 0 | s1212 | slater, P_d 8192 Paare | -107.4158(546) | 11.01 | vast 4080, data/nqs/slater/v | s12job2.sh (nqs_sbp.py --pair) |
| s1212c | 12×12 | 64+64 | 8 | Hg APBC-x/APBC-y | 0 | 32/4/4 | 200 | s1212.mpack | slater, cy, lr 0.005 decay 100 (Gegenstück zu g1212_A0b) | -107.5161(193) | 10.90 | vast RTX 3080, data/nqs/slater88/v | job88b.sh (nqs_sbp.py --slater) |
| s1010c | 10×10 | 44+44 | 8 | Hg APBC-x | 0 | 32/4/4 | 200 | s1010 | slater, cy, lr 0.005 decay 100, ns 2048 | -76.8291(159) | 7.59 | vast 4080, data/nqs/slater/v | s12job2.sh (nqs_sbp.py --slater) |

## Modellsensitivität 12×6 (Review Punkt 3) und Box-Auswertungen 14.12.

| Lauf | Cluster | N | U | RB | A | d/L/H | it | Start | Optionen | E | varE | Ort | Skript |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| m_hg | 12×6 | 30+30 | 8 | APBC-x | 0.05 x | 32/4/4 | 500 | – | cy, dw 0.8, current, tp -0.19, tpp 0.18; ρ = 0.1235(36) | -61.3629(134) | 5.31 | vast 3080 Ti, data/nqs/modell126/v | mjob.sh |
| pd_m_hg | 12×6 | 30+30 | 8 | APBC-x | 0 | 32/4/4 | 0 | m_hg | P_d | – | – | vast 3080 Ti, data/nqs/modell126/v | mjob.sh (--pair) |
| m_tpp08 | 12×6 | 30+30 | 8 | APBC-x | 0.05 x | 32/4/4 | 500 | – | cy, dw 0.8, current, tp -0.19, tpp 0.08; ρ = 0.1033(32) | -58.7705(131) | 5.28 | vast 3080 Ti, data/nqs/modell126/v | mjob.sh |
| pd_m_tpp08 | 12×6 | 30+30 | 8 | APBC-x | 0 | 32/4/4 | 0 | m_tpp08 | P_d | – | – | vast 3080 Ti, data/nqs/modell126/v | mjob.sh (--pair) |
| m_t0 | 12×6 | 30+30 | 8 | APBC-x | 0.05 x | 32/4/4 | 500 | – | cy, dw 0.8, current, tp 0.0, tpp 0.0; ρ = 0.1027(33) | -58.9443(113) | 3.86 | vast 3080 Ti, data/nqs/modell126/v | mjob.sh |
| pd_m_t0 | 12×6 | 30+30 | 8 | APBC-x | 0 | 32/4/4 | 0 | m_t0 | P_d | – | – | vast 3080 Ti, data/nqs/modell126/v | mjob.sh (--pair) |
| m_u6 | 12×6 | 30+30 | 6 | APBC-x | 0.05 x | 32/4/4 | 500 | – | cy, dw 0.8, current, tp -0.19, tpp 0.18; ρ = 0.1564(27) | -68.6607(113) | 4.17 | vast 3080 Ti, data/nqs/modell126/v | mjob.sh |
| pd_m_u6 | 12×6 | 30+30 | 6 | APBC-x | 0 | 32/4/4 | 0 | m_u6 | P_d | – | – | vast 3080 Ti, data/nqs/modell126/v | mjob.sh (--pair) |
| m_u10 | 12×6 | 30+30 | 10 | APBC-x | 0.05 x | 32/4/4 | 500 | – | cy, dw 0.8, current, tp -0.19, tpp 0.18; ρ = 0.1022(38) | -56.5450(154) | 7.21 | vast 3080 Ti, data/nqs/modell126/v | mjob.sh |
| pd_m_u10 | 12×6 | 30+30 | 10 | APBC-x | 0 | 32/4/4 | 0 | m_u10 | P_d | – | – | vast 3080 Ti, data/nqs/modell126/v | mjob.sh (--pair) |
| s126_x0.05 | 12×6 | 31+31 | 8 | Hg | 0.05 x | 32/4/4 | 500 | – | slater, cy, current; ρ = 0.1453(38) | -58.2794(120) | 4.39 | Box | runslt126_box.sh |
| sp_th126_x0.05 | 12×6 | 31+31 | 8 | Hg | 0.05 x | 32/4/4 | 0 | th126_x0.05 | spinproj, current; ρ = 0.1455(38) | -58.3774(108) | 3.67 | Box | evbox.sh (nqs_sbp_md.py) |
| ev_g_1414 | 14×14 | 87+87 | 8 | Hg AP/AP | 0 | 32/4/4 | 0 | g1212b_to1414 | Startenergie SBP-Transfer | 66.70(38) | 1195 | Box, data/nqs/v1414 | evbox.sh |
| a10_0 | 10×10 | 44+44 | 7.35 | APBC-x | 0 | 32/4/4 | 500 | j1010.mpack | Schmid-Satz ohne V, tp −0.20 tpp 0.08, cy dw 0.8 | -77.383(15) | 6.68 | vast 3080 Ti, data/nqs/modell126/v | tk_ti.sh |
| pd_a10_0 | 10×10 | 44+44 | 7.35 | APBC-x | 0 | 32/4/4 | 0 | a10_0 | P_d | – | – | vast 3080 Ti, data/nqs/modell126/v | tk_ti.sh |
| a10_V | 10×10 | 44+44 | 7.35 | APBC-x | 0 | 32/4/4 | 500 | j1010.mpack | Schmid-Satz mit V 1.84/1.10/0.83 | 490.87 | 6.25 | vast RTX 3080, data/nqs/slater88/v | tk_3080.sh |
| pd_a10_V | 10×10 | 44+44 | 7.35 | APBC-x | 0 | 32/4/4 | 0 | a10_V | P_d | – | – | vast RTX 3080, data/nqs/slater88/v | tk_3080.sh |
| m_ownV | 12×6 | 30+30 | 8.8 | APBC-x | 0.05 x | 32/4/4 | 500 | – | cy, dw 0.8, current, tp -0.194, tpp 0.184, V 1.42/0.86/0.67/0.56 (eigenes cRPA Ecut 3); ρ = 0.1256(35) | 339.1895(126) | 4.84 | Box 1070 Ti, ~/tmp/ahm_nqs | runown_box.sh |
| m_own0 | 12×6 | 30+30 | 8.8 | APBC-x | 0.05 x | 32/4/4 | 500 | – | wie m_ownV ohne V; ρ = 0.1152(37) | -59.3056(142) | 6.36 | Box 1070 Ti, ~/tmp/ahm_nqs | runown_box.sh |
| m_ownV78 | 12×6 | 30+30 | 7.79 | APBC-x | 0.05 x | 32/4/4 | 500 | – | wie m_ownV, cRPA Ecut 4: V 1.33/0.84/0.65/0.58; ρ = 0.1393(33) | 327.1053(122) | 4.53 | Box 1070 Ti, ~/tmp/ahm_nqs | runown78_box.sh |
| m_ownV50 | 12×6 | 30+30 | 5.0 | APBC-x | 0.05 x | 32/4/4 | 500 | – | wie m_ownV, U aus Ecut-Extrapolation (einfaches cRPA 4.2–5.2 t), V Ecut 6: 1.34/0.85/0.66/0.57; ρ = 0.1934(19); P_d(r≥5) ≈ 0 wie V=0 | 312.8979(75) | 1.83 | Box 1070 Ti, ~/tmp/ahm_nqs | runown50_box.sh |

