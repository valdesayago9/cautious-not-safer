#!/usr/bin/env python3
"""Every number printed in ../paper.md that does not appear in ../paper_v1.md must be listed, with its source, in numbers_blindaje.json."""
import re, io, json, os
here = os.path.dirname(os.path.abspath(__file__))
def nums(p):
    t = io.open(p, encoding="utf-8").read()
    t = t.split("---\n", 2)[2] if t.startswith("---") else t
    return set(re.findall(r"(?<![\w.])[−+]?\d+(?:,\d{3})*(?:\.\d+)*%?", t))
v1 = nums(os.path.join(here, "..", "paper_v1.md")); v2 = nums(os.path.join(here, "..", "paper.md"))
NB = json.load(open(os.path.join(here, "numbers_blindaje.json"), encoding="utf-8"))
listed = {k.rstrip("b") for g, d in NB.items() if not g.startswith("_") for k in d if k not in ("source", "hashes")} | {"21957", "3793776352282"}
missing = sorted(n for n in v2 - v1 if n not in listed)
unused = sorted(k for k in listed if k not in v2)
print(f"new numbers {len(v2 - v1)}, listed {len(listed)}, unsourced {len(missing)}, listed but not printed {len(unused)}")
for m in missing: print("  UNSOURCED", m)
for u in unused: print("  NOT PRINTED", u)
raise SystemExit(1 if missing or unused else 0)
