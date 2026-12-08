#!/usr/bin/env python3
"""Style gates from the programme's writing guide: sentence length, markers, banned shapes."""
import re, statistics, sys, io
t = io.open("paper.md", encoding="utf-8").read()
t = t.split("---\n", 2)[2]                      # drop YAML front matter
t = t.split("# References")[0].split("# Appendix A")[0]
t = "\n\n".join(par for par in t.split("\n\n") if not par.strip().startswith("**Figure"))
body = []
for ln in t.split("\n"):
    if ln.startswith(("#", "|", ">", "!", "**Figure")): continue
    if ln.strip().startswith(("```", "$$")): continue
    body.append(ln)
prose = " ".join(body)
prose = re.sub(r"`[^`]*`", "CODE", prose)
prose = re.sub(r"\$[^$]*\$", "MATH", prose)
prose = re.sub(r"\[[^\]]*\]\([^)]*\)", "LINK", prose)
prose = re.sub(r"\*\*[^*]{1,40}\.\*\*", "", prose)
prose = prose.replace("**", "")
prose = re.sub(r"\s+", " ", prose)
# protect decimals and abbreviations before splitting
prot = re.sub(r"(?<=\d)\.(?=\d)", "@", prose)
prot = re.sub(r"\b(arXiv|vs|e\.g|i\.e|No|al)\.", r"\1@", prot)
prot = re.sub(r"(^|\s)\*\*[^*]+\.\*\*", " ", " " + t) if False else prot
sents = [x.strip() for x in re.split(r"(?<=[.!?])\s+(?=[A-Z\"(*κη]|d′|c_|\d)", prot) if len(x.strip()) > 1]
lens = [len(s.split()) for s in sents]
print(f"sentences {len(sents)}  mean {statistics.mean(lens):.2f}  sd {statistics.pstdev(lens):.2f}"
      f"  min {min(lens)}  max {max(lens)}")
MARK = ["delve", "intricate", "underscore", "pivotal", "realm", "showcase", "meticulous",
        "testament", "landscape", "tapestry", "commendable", "moreover", "furthermore",
        "additionally", "in conclusion", "crucial", "seamless", "leverage", "paradigm",
        "nuanced", "holistic"]
low = prose.lower()
hits = [m for m in MARK if re.search(r"\b" + m + r"\b", low)]
print("marker words:", hits or "none")
em = re.findall(r"\S*\s—\s\S*|\S*—\S*", t)
print("em dashes:", em or "none")
nxby = re.findall(r"\bnot\s+[\w ,]{1,40}\bbut\s+\w+", low)
print('"not X but Y":', nxby or "none")
longs = [s for s in sents if len(s.split()) > 45]
print("sentences over 45 words:", len(longs))
for s in longs: print("   ", s[:140])
