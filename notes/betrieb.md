# Betriebshandbuch: Rechner, Starten, Fallstricke

Stand 9.12.2026; VAFQMC-Betrieb auf vast ergänzt 21.12.2026.

## Rechner

| Rechner | Hardware | Wofür | Arbeitsverzeichnis |
|---|---|---|---|
| i9 (lokal) | 24 Threads, 123 GB RAM | DQMC, ED, DMRG, effektives Modell, Auswertung | `~/tmp/attraktiv-Hubbard-2D` |
| GPU-Box 192.168.2.4 | i7-4790K, GTX 1070 Ti (8 GB), 16 GB RAM | NQS (JAX/NetKet), kleinere VAFQMC-Läufe | nur unter `~/tmp`, Projekt `~/tmp/ahm_nqs` |
| vast.ai RTX 5090 (gemietet) | 32 GB GPU | große NQS-Läufe (16×8), ~10× schneller als die Box | `/workspace/ahm` |
| vast.ai 3060/3080/3090/TITAN Xp (gemietet, ab 17.12.) | 12–24 GB GPU | VAFQMC-Produktion | `/workspace/ahm` |

**Python:** immer das conda-Env `NetKet` (i9: `~/anaconda3/envs/NetKet/bin/python`). Auf der Box muss ein Skript selbst aktivieren:
`source ~/anaconda3/etc/profile.d/conda.sh; conda activate NetKet` (sonst „python: Befehl nicht gefunden“).

## GPU-Box

- **Aufwecken:** `~/tmp/3D-Bosons/wakegpu` (Wake-on-LAN). Schläft sie, meldet ssh „No route to host“.
- **Ausschalten:** `ssh 192.168.2.4 'sudo -n /usr/bin/systemctl poweroff'`. Nur, wenn sie länger nicht gebraucht wird; zwischen
  aufeinanderfolgenden Läufen anlassen. Ein Neustart ist Ausschalten, ein paar Minuten warten, Aufwecken.
- **Speicher:** JAX nimmt standardmäßig 75 % der GPU (6,1 GB). Für große Läufe `export XLA_PYTHON_CLIENT_MEM_FRACTION=0.95`.
  GPU-OOM zeigt sich oft als `INTERNAL: No valid config found!` oder `cuSolver internal error` statt `RESOURCE_EXHAUSTED`.
- **Nur ein JAX-Prozess gleichzeitig** (zwei parallele Läufe scheitern am cuSolver-Handle).
- **Geschwindigkeit (s/Iteration):**

  | Gitter | Netz | Box | 5090 |
  |---|---|---|---|
  | 4×4 | d16/2/2, complex128 | 3,6 | |
  | 4×4 | d32/4/4, complex128 | 17 | |
  | 12×6 Hg | d32/4/4 | 47–87 | |
  | 16×8 Hg | d32/4/4 | 269 | 28 |

  Die Endauswertung mit 262 144 Samples dauert auf 12×6 etwa 1,4 h, auf 16×8 etwa 5,5 h (Box).

## vast.ai 5090

Ablauf wie am 7./8.12.:

1. Der Nutzer mietet die Instanz im Browser (On-Demand, ~0,47 $/h) und gibt die SSH-Zeile. Der öffentliche Schlüssel des i9 steht im vast-Konto.
2. CUDA-12.8-Vorlage; dieselben Paketversionen wie auf der Box (numpy 2.3, jax 0.8.0, flax 0.10.6, optax 0.2.6, NetKet 3.20.3), sonst
   lassen sich Checkpoints nicht laden. `JAX_DEFAULT_MATMUL_PRECISION=highest` (sonst TF32).
3. Erst ein Kontrolllauf gegen einen bekannten Box-Zustand (z. B. Neuauswertung von `th126_A0c_cy2.mpack`).
4. Produktionsskript endet mit: warten auf die Markierungsdatei `pulled` (setzt das Abholskript des i9 nach rsync + md5-Prüfung), dann
   `vastai destroy instance $CONTAINER_ID`; sonst nach 3 h nur stoppen (Daten bleiben).
5. Sicherheitsnetz: maximale Laufzeit in vast eingestellt, Guthaben nur für den Lauf plus Reserve.
6. **Nie** vom i9 aus mit dem API-Schlüssel des Nutzers Instanzen löschen, außer ausdrücklich vereinbart.
7. Die Uhr der 5090 läuft in UTC.

Skripte und Daten: `data/nqs/rh168/` (`prod*.sh`, `pull*.sh`, `sync*.sh`).

## vast.ai für VAFQMC (17.–21.12.)

1. Der Nutzer mietet günstige Karten und gibt die SSH-Zeile. **Vor dem ersten Start `nvidia-smi`:** Karten können schon belegt sein
   (21.12. vorgekommen).
2. Nach `/workspace/ahm` kopieren: `vafqmc*.py`, `gpubench.py` und aus `code/vast/` `vast_setup.sh`, `env.sh`, `idle20.sh`. `vast_setup.sh` baut ein venv mit den Box-Versionen und wählt das JAX-Paket nach der CUDA-Version des Images;
   Ergebnis `setup.done` oder `setup.failed`. **Pascal-Karten (TITAN Xp, GTX 10xx): `JAXPKG="jax[cuda12]==0.8.0"` setzen**, die
   CUDA-13-Pakete unterstützen Pascal nicht.
3. Umgebung: `env.sh` (`JAX_DEFAULT_MATMUL_PRECISION=highest`, Speicheranteil 0,95); im Job zusätzlich
   `JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false VAFQMC_QR=2`, Treiber mit `--ndev 1 --f32`.
4. **Warteschlange:** `idle20.sh` arbeitet `next.sh`-Dateien nacheinander ab (jede beginnt mit `rm -f pulled`). Neue Arbeit = ein neues
   `next.sh` hinlegen; das laufende `next_running.sh` nie ändern.
5. **Abholen:** auf dem i9 im Hintergrund `code/vast/watch_v.sh HOST PORT data/nqs/<dir>`: rsync alle 5 min; ist die Instanz leer,
   letzte Kopie mit md5-Prüfung, dann `pulled`. `idle20.sh` zerstört die Instanz nach 20 min Leerlauf (ohne `pulled` nur Stopp).
   Danach im Chat melden, dass die Instanz frei ist.
6. **Ein Job pro Karte:** zwei parallele Jobs auf einer 3090 brachten zusammen nur 1,05× Durchsatz.
7. **Gemessen** (12×12, projiziert, $N_q$ 16, s/Iteration): 3060 49 (Leistung auf 130 W begrenzt), 3090 31 (225 W), TITAN Xp ≈ 3060
   je Karte (150 W). Kanonische Läufe sind viel billiger (12×12 U 4 auf der Box: 4,8 s/it; 3080: 1,9 s/it).
8. Meldet vast „machine offline“, prüfen, ob der Job weiterläuft (`job.log`, `nvidia-smi`, Zeitstempel der `.out`).

Daten je Instanz unter `data/nqs/v<Karte><Buchstabe>/run/`, die Job-Skripte zusätzlich versioniert in `code/runs/<dir>/`;
Übersicht: `notes/laeufe_vafqmc.md`. Python-Umgebung: `code/environment.yml`.

## Läufe starten und überwachen

- **Warteschlangen** als eigene Skripte `runXYZ.sh`, die auf eine Markierungsdatei `XYZ.done` des Vorgängers warten. Laufende Skripte
  nie ändern; stattdessen ein neues Skript anlegen.
- **Alte `.done`-Markierungen** vor dem Start löschen. Ein Skript, das gleich am Anfang scheitert (z. B. ohne conda), schreibt trotzdem
  sein `.done`, und ein Wartender läuft sofort durch.
- **Beenden** nur über die PID (`ps -eo pid,args`), nie mit `pkill`/`pgrep -f`-Mustern: Die passen auch auf die eigene ssh-Kommandozeile.
- **Checkpoint:** `nqs_sbp.py` schreibt nach jedem `--every`-Block `tag.ckpt`; mit `--resume` und gleichem Befehl weitermachen.
- **NaN:** `--qp64` (Determinante in complex128) und `--rollback N` (`nqs_sbp_qp.py`). Bleibt es, den SR-Diagonal-Shift `--shift` erhöhen.
- **Auswertung:** nur die Endauswertung mit eigenen Samples zählt (json-Datei), nie das Trainingsminimum.
- **RAM auf dem i9** im Blick behalten: komplexe ED 4×4 7+7 ~10 GB, Tangentialmethode bis 51 GB, Block-MC 22 Prozesse parallel.

## Sicherung und Versionen

- Box-Verzeichnis nach jeder Serie sichern: `rsync -a 192.168.2.4:tmp/ahm_nqs/ data/nqs/box/` (33 MB am 9.12.).
- Code und Notizen sind seit 9.12. ein git-Repository, seit 21.12. öffentlich auf GitHub (`git@github.com:dsmic/Von-der-Kristallstruktur-eines-Kuprates-zu-T_c.git`, Zweig `main`; Projektwurzel; `.gitignore` lässt nur `code/`, `notes/`, `README.md`, `LICENSE` und die Eingaben in `hg1201/` zu, `INFO.md` bleibt lokal, Daten bleiben draußen). Nach jeder Code-Änderung oder Serie committen; der Commit-Hash ersetzt künftig Dateikopien wie `nqs_sbp4.py`.
- **Versionsgeschichte:** Die lokale Historie bis zum Umzug nach GitHub (9.–21.12.2026, rund 200 Commits, Tag `vafqmc-produktion-2026-12`)
  ist archiviert: als Git-Verzeichnis `../ahm-git-archiv` und als Bundle `../ahm-historie-2026-12-21.bundle` (beides neben dem Projektordner,
  nicht öffentlich). **Alle Commit-Hashes in den Notizen vor dem Umzug (z. B. `490668c`, `de48629`) beziehen sich auf dieses Archiv.**
  Der erste Commit des öffentlichen Repositorys entspricht dem letzten Archiv-Commit; dessen Hash steht in der Commit-Nachricht.
  Nachschlagen: `git --git-dir=../ahm-git-archiv show 490668c:code/vafqmc_par.py`; Produktionsstand auspacken:
  `mkdir /tmp/prod && git --git-dir=../ahm-git-archiv archive vafqmc-produktion-2026-12 code | tar -x -C /tmp/prod`;
  oder das Bundle klonen: `git clone ../ahm-historie-2026-12-21.bundle ahm-historie`.

## ED-Kosten (i9, `ed_lanczos.py`)

| Sektor 4×4 | Zustände | Zeit |
|---|---|---|
| 5+4 / 6+5 | $8{,}0\cdot10^6$ / $3{,}5\cdot10^7$ | 14 s / 75 s |
| 5+5 | $1{,}9\cdot10^7$ | ~1,5–6 min |
| 7+6 | $9{,}2\cdot10^7$ | ~1,7 h ($A=0$), ~16 min ($A=0{,}3$) |
| 7+7 | $1{,}3\cdot10^8$ | 20 min – 2 h |
