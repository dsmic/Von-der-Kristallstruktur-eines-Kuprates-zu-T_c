"""Build notes/laeufe_index.md: one row per NQS run (JSON result), with the training command recovered from the run scripts.
Usage: python code/make_run_index.py BOXCOPY_DIR   (BOXCOPY_DIR = rsync copy of the GPU box ~/tmp/ahm_nqs/*.json *.sh)
Local sources: data/nqs/**/*.json and data/nqs/**/*.sh. Box JSONs that also exist locally are marked with both locations.
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
box = sys.argv[1]

runs = {}   # tag -> dict(json data, locations)
for path, loc in [(p, "Box") for p in glob.glob(os.path.join(box, "*.json"))] + \
                 [(p, os.path.relpath(os.path.dirname(p), ROOT)) for p in glob.glob(os.path.join(ROOT, "data/nqs/**/*.json"), recursive=True)]:
    tag = os.path.basename(path)[:-5]
    try:
        d = json.load(open(path))
    except Exception:
        continue
    if not isinstance(d, dict) or "E" not in d:
        continue
    r = runs.setdefault(tag, {"d": d, "loc": []})
    if loc not in r["loc"]:
        r["loc"].append(loc)
    if "final" in loc:   # prefer the final copies
        r["d"] = d

# commands from the run scripts (simple variable and one-line function expansion)
cmds = defaultdict(list)
scripts = glob.glob(os.path.join(box, "*.sh")) + glob.glob(os.path.join(ROOT, "data/nqs/**/*.sh"), recursive=True)
def sub(t, var):
    t = re.sub(r"\$\{(\w+)/,/\}", lambda k: var.get(k[1], k[0]).replace(",", "", 1), t)
    return re.sub(r"\$\{?(\w+)\}?", lambda k: var.get(k[1], k[0]), t)


def call(body, a, var):
    """expand a shell function body for arguments a: $1.., local x=$k assignments, shift, "$@" """
    loc = dict(var)
    for k, v in enumerate(a, 1):
        loc[str(k)] = v
    for m in re.finditer(r"(?<![\w$])(\w+)=(\S+?)\s*;", body):
        loc[m[1]] = sub(m[2], loc)
    ns = sum(int(m[1] or 1) for m in re.finditer(r"\bshift(?:\s+(\d+))?", body))
    body = body.replace('"$@"', " ".join(a[ns:])).replace("$@", " ".join(a[ns:]))
    return sub(body, loc)


for sp in sorted(scripts):
    var, fun, raw = {}, {}, open(sp, errors="replace").read().split("\n")
    lines, j = [], 0
    while j < len(raw):   # join multi-line for loops into one line
        ln = raw[j].split(" #")[0].strip(); j += 1
        k = j
        while k < len(raw) and raw[k].strip() != "done" and not raw[k].strip().startswith("for "):
            k += 1
        if re.match(r"^for \w+ in [^;]+; do$", ln) and k < len(raw) and raw[k].strip() == "done":
            body = []
            while j < len(raw) and raw[j].strip() != "done":
                body.append(raw[j].split(" #")[0].strip()); j += 1
            j += 1
            ln = ln + " " + "; ".join(b for b in body if b) + "; done"
        lines.append(ln)
    i = 0
    while i < len(lines):
        line = lines[i].split(" #")[0].strip(); i += 1
        m = re.match(r'^(?:export\s+)?(\w+)="(.*)"\s*$', line) or re.match(r"^(\w+)='(.*)'\s*$", line)
        if m:
            var[m[1]] = sub(m[2], var)
            continue
        for m in re.finditer(r"(?:^|;\s*)(\w+)=([^\s;\"']+)(?=;|$)", line):   # unquoted tag=x; R=y
            var[m[1]] = sub(m[2], var)
        m = re.match(r"^(\w+)\(\)\s*\{(.*)$", line)
        if m:
            body = m[2]
            while not body.rstrip().endswith("}") and i < len(lines):
                body += "; " + lines[i].strip(); i += 1
            fun[m[1]] = body.rstrip().rstrip("}")
            continue
        m = re.match(r"^for (\w+) in ([^;]+); do (.*?);? done", line)
        variants = [(line, var)]
        if m:
            variants = [(m[3], {**var, m[1]: v}) for v in m[2].split()]
        for ln, vv in variants:
            for part in re.split(r"\|\||&&|;|(?<!\$)\{|\}(?!\w)", sub(ln, vv)):
                toks = part.split()
                if not toks:
                    continue
                if toks[0] in fun:
                    exp = call(fun[toks[0]], sub(part, vv).split()[1:], vv)
                else:
                    exp = sub(part, vv)
                if "nqs_" not in exp:
                    continue
                for tg in set(re.findall(r"[\w.\-]+", exp)):
                    cmds[tg].append((os.path.basename(sp), exp))


def opt(c, name, flag=False):
    if flag:
        return re.search(r"(?<!\S)--" + name + r"(?!\S)", c) is not None
    m = re.findall(r"--" + name + r"[ =](\S+)", c)
    return m[-1] if m else None


rows = []
for tag, r in runs.items():
    d = r["d"]
    cl = [c for c in cmds.get(tag, []) if re.search(r"(?<![\w.\-])" + re.escape(tag) + r"(?![\w.\-])", c[1])]
    sc, c = cl[-1] if cl else ("?", "")
    prog = (re.findall(r"(nqs_\w+\.py)", c) or ["?"])[0]
    tp = d.get("tp", 0) or 0
    tpp = d.get("tpp", 0) or 0
    model = "Hg" if abs(tp + 0.19) < 1e-6 and abs(tpp - 0.18) < 1e-6 else (f"t'={tp:g}" + (f",t''={tpp:g}" if tpp else "") if tp or tpp else "t'=0")
    bc = []
    if d.get("phx"):
        bc.append("APBC-x")
    if d.get("phy"):
        bc.append("APBC-y")
    extra = []
    for f in ["cy", "qp64", "current", "noQ", "nobf"]:
        if opt(c, f, True):
            extra.append(f)
    for f in ["lr", "decay", "qK", "hopr", "shift", "rollback"]:
        v = opt(c, f)
        if v is not None:
            extra.append(f"{f} {v}")
    if d.get("dw"):
        extra.append(f"dw {d['dw']:g}")
    if d.get("mod"):
        extra.append(f"mod {d['mod']} {d.get('Am', 0):g}")
    E = d.get("E")
    Es = "NaN" if E is None or E != E else f"{E:.4f}({1e4 * d.get('dE', 0):.0f})"
    A = d.get("A", 0)
    rows.append(dict(
        tag=tag, grp=re.split(r"[_.]", tag)[0], L=f"{d['Lx']}×{d['Ly']}", N=f"{d['Nup']}+{d['Ndn']}", U=f"{d['U']:g}",
        model=model + (" " + "/".join(bc) if bc else ""), A=(f"{A:g} {d.get('dir', 'x')}" if A else "0"),
        net=f"{d.get('d')}/{d.get('layers')}/{d.get('heads')}", it=str(d.get("iters", "")),
        init=os.path.basename(opt(c, "init") or "–"), extra=", ".join(extra), E=Es,
        var=f"{d.get('varE', float('nan')):.3g}", loc=", ".join(r["loc"]), src=f"{sc} ({prog})"))

rows.sort(key=lambda x: (x["grp"], x["tag"]))
out = ["# Index der NQS-Läufe", "",
       "Automatisch erzeugt mit `code/make_run_index.py` aus den Ergebnis-JSONs (Box `~/tmp/ahm_nqs` bzw. Sicherung `data/nqs/box`, lokal `data/nqs`) und den Startskripten.",
       "Spalten: Netz = d/Schichten/Köpfe; it = Trainingsschritte dieses Laufs; init = Startzustand (– = kalt);",
       "E(dE) mit dE in Einheiten der 4. Nachkommastelle; Skript = Startskript (Programm). „?“ = Befehl nicht automatisch gefunden",
       "(z. B. in Schleifen erzeugte Namen oder interaktiv gestartet). Bedeutung der Kürzel und Gruppen: `notes/laeufe_namen.md`.",
       "VAFQMC-Läufe stehen nicht hier, sondern im handgepflegten `notes/laeufe_vafqmc.md`.", ""]
cur = None
hdr = "| Lauf | Gitter | N | U | Modell | A | Netz | it | init | Optionen | E(dE) | varE | Ort | Skript |"
for x in rows:
    if x["grp"] != cur:
        cur = x["grp"]
        out += ["", f"## {cur}", "", hdr, "|" + "---|" * 14]
    out.append("| " + " | ".join(x[k] for k in ["tag", "L", "N", "U", "model", "A", "net", "it", "init", "extra", "E", "var", "loc", "src"]) + " |")
open(os.path.join(ROOT, "notes/laeufe_index.md"), "w").write("\n".join(out) + "\n")
print(len(rows), "runs;", sum(1 for x in rows if x["src"].startswith("?")), "without command")
