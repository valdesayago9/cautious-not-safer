"""numtok.py · numbers in the A4 paper are never typed into the final text. In paper_src.md every number is a token:

    ⟦hint|typed⟧      unresolved: hint = 'PREFIX::sub1::sub2'; typed = the number as it should print (e.g. −0.53, +0.50, 18%, 62)
    ⟦=key|spec⟧       resolved: key in numbers_a4.json; spec = [+][dN][%]  (sign shown, decimals, percent of the value)
    ⟦=key|spec|neg⟧   resolved, printed with the sign flipped (for contrasts stored the other way round, declared in place)

    python numtok.py resolve   rewrites paper_src.md, turning every unresolved token into a resolved one when exactly one
                               ledger value (or several equal ones) under the hint rounds to the typed number; else it reports
    python numtok.py render    writes paper.md from paper_src.md; fails if any token is unresolved
"""
import io, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
L = json.load(open(os.path.join(HERE, "numbers_a4.json"), encoding="utf-8"))
TOK = re.compile(r"⟦([^|⟧]+)\|([^|⟧]+)(?:\|(neg))?⟧")


def parse_typed(s):
    s0 = s.strip()
    pct = s0.endswith("%")
    core = s0.rstrip("%").replace("−", "-").replace(",", "")
    plus = core.startswith("+")
    dec = len(core.split(".")[1]) if "." in core else 0
    return float(core), dec, pct, plus


def fmt(v, spec, neg=False):
    plus = spec.startswith("+")
    pct = spec.endswith("%")
    d = int(spec.strip("+%")[1:]) if "d" in spec else 0
    x = float(v) * (100 if pct else 1) * (-1 if neg else 1)
    s = f"{x:,.{d}f}" if abs(x) >= 10000 else f"{x:.{d}f}"
    if s.startswith("-") and float(s.replace(",", "")) == 0:
        s = s[1:]
    if plus and not s.startswith("-"):
        s = "+" + s
    s = s.replace("-", "−")
    return s + ("%" if pct else "")


def matches(v, t, dec, pct, neg=False):
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        return False
    x = v * (100 if pct else 1) * (-1 if neg else 1)
    return abs(x - t) <= 0.5 * 10 ** (-dec) + 1e-9


def candidates(hint, t, dec, pct, neg=False):
    parts = hint.split("::")
    pre, subs = parts[0], parts[1:]
    out = []
    for k, e in L.items():
        kk = k.replace(chr(124), chr(166))
        if not (k.startswith(pre) or kk.startswith(pre)) or not all((s in k or s in kk) for s in subs):
            continue
        v = e["value"]
        if isinstance(v, list):
            for i, x in enumerate(v):
                if matches(x, t, dec, pct, neg):
                    out.append((f"{k}#{i}", x))
        elif matches(v, t, dec, pct, neg):
            out.append((k, v))
    return out


def value_of(key):
    key = key.replace(chr(166), chr(124))
    if key in L:
        return L[key]["value"]
    if "#" in key:
        k, i = key.rsplit("#", 1)
        return L[k]["value"][int(i)]
    return L[key]["value"]


def resolve():
    p = os.path.join(HERE, "paper_src.md")
    t = io.open(p, encoding="utf-8").read()
    problems = []

    def sub(m):
        a, b, neg = m.group(1), m.group(2), m.group(3)
        if a.startswith("="):
            return m.group(0)
        tv, dec, pct, plus = parse_typed(b)
        c = candidates(a, tv, dec, pct, bool(neg))
        vals = {round(x, 12) for _, x in c}
        if not c:
            problems.append(f"NONE   {a} | {b}")
            return m.group(0)
        if len(vals) > 1 and len(c) > 1:
            problems.append(f"MANY   {a} | {b} -> " + "; ".join(k for k, _ in c[:6]) + (" …" if len(c) > 6 else ""))
            return m.group(0)
        key = sorted(c, key=lambda z: (len(z[0]), z[0]))[0][0]
        spec = ("+" if plus else "") + f"d{dec}" + ("%" if pct else "")
        return f"⟦={key.replace(chr(124), chr(166))}|{spec}" + ("|neg" if neg else "") + "⟧"

    t2 = TOK.sub(sub, t)
    io.open(p, "w", encoding="utf-8").write(t2)
    left = len([m for m in TOK.finditer(t2) if not m.group(1).startswith("=")])
    print(f"tokens resolved; unresolved left: {left}")
    for x in problems:
        print("  ", x)


def render():
    t = io.open(os.path.join(HERE, "paper_src.md"), encoding="utf-8").read()
    bad = []

    def sub(m):
        a, b, neg = m.group(1), m.group(2), m.group(3)
        if not a.startswith("="):
            bad.append(m.group(0))
            return m.group(0)
        return fmt(value_of(a[1:]), b, bool(neg))

    out = TOK.sub(sub, t)
    if bad:
        print("UNRESOLVED:", len(bad))
        for b in bad[:40]:
            print("  ", b)
        sys.exit(1)
    import csv
    rows = list(csv.DictReader(open(os.path.join(HERE, "predictions_a4.csv"), encoding="utf-8")))
    tab = ["| id | run | prediction | reading |", "|------|-------|--------------------------------------------|----------|"]
    for r in rows:
        tab.append(f"| {r['id']} | {r['run']} | {r['claim'].replace('|', '/')} | {r['reading']} |")
    tab.append("")
    tab.append(": Table A1. Every prediction registered in A4, with the run that read it and the final reading after all corrections. "
               "Per-model readings of E4 are listed separately. Readings are those of the run records and the book of predictions.")
    out = out.replace("APPENDIX_A_TABLE", "\n".join(tab))
    io.open(os.path.join(HERE, "paper.md"), "w", encoding="utf-8").write(out)
    n = len(TOK.findall(t))
    print(f"paper.md written; {n} numbers from the ledger")


if __name__ == "__main__":
    {"resolve": resolve, "render": render}[sys.argv[1]]()
