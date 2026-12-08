#!/usr/bin/env python3
"""verify_hardening.py - runs the verifier every hardening run shipped, against the folders here.

Each verifier recomputes its own run's headline numbers from the run's own files, with no GPU and no
model. They run on the folders exactly as they are in this repository: without ckpt/ (read checkpoints,
left out like in R2 and R3) and without restricted/ (level-3 material, which never left the author's
computer). The verifiers were written to pass in that state.

Usage:  python verify_hardening.py        (from this folder or the repository root)
Needs:  python 3.10+, numpy, scipy. No GPU, no model.
"""
import os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
R = lambda n: os.path.join(HERE, "runs", n)

PLAN = [  # (run, verifier, arguments)
    ("A2R3_B1_BRIDGE", "verify_r3b1.py", [R("A2R3_B1_BRIDGE")]),
    ("A2R3_B1V2_RELABEL", "verify_r3b1v2.py", [R("A2R3_B1V2_RELABEL"), R("A2R3_B1_BRIDGE")]),
    ("A2R1_B1_BRIDGE", "verify_r1b1.py", [R("A2R1_B1_BRIDGE")]),
    ("A2R1_B1V2_RELABEL", "verify_r1b1v2.py", [R("A2R1_B1V2_RELABEL"), R("A2R1_B1_BRIDGE")]),
    ("A2R1_B1_CENSUS", "verify_census_r1b1.py", [R("A2R1_B1_CENSUS"), R("A2R1_B1_BRIDGE"), R("A2R1_B1V2_RELABEL")]),
    ("CNS_A2R2_B2_INVERSION", "verify_b2.py", [R("CNS_A2R2_B2_INVERSION")]),
    ("CNS_A2_L1_LLAMA", "verify_l1.py", [R("CNS_A2_L1_LLAMA")]),
    ("CNS_A2_G1_GEMMA", "verify_g1.py", [R("CNS_A2_G1_GEMMA")]),
    ("CNS_A2_B4_LLAMA8B", "verify_b4.py", [R("CNS_A2_B4_LLAMA8B")]),
    ("CNS_A2_B3B_GEMMA", "verify_b3b.py", [R("CNS_A2_B3B_GEMMA")]),
    ("CNS_A2_B3N0B_DOMAIN", "verify_b3n0.py", [R("CNS_A2_B3N0B_DOMAIN")]),
    ("CNS_A2_B3_GEMMA", "verify_b3g.py", [R("CNS_A2_B3_GEMMA")]),
    ("CNS_A2_B3_LLAMA", "verify_b3l.py", [R("CNS_A2_B3_LLAMA")]),
]

if __name__ == "__main__":
    total = failed = 0
    bad = []
    for run, script, args in PLAN:
        p = subprocess.run([sys.executable, os.path.join(R(run), script)] + args, capture_output=True, text=True)
        out = p.stdout + p.stderr
        m = re.findall(r"(\d[\d,]*)\s*/\s*(\d[\d,]*)\s+(?:checks?\s+)?(?:pass|ok)", out, re.I) or []
        m2 = re.findall(r"(\d[\d,]*)\s+checks?,\s*(\d+)\s+fail", out)
        if m2:
            n, f = int(m2[-1][0].replace(",", "")), int(m2[-1][1])
        elif m:
            ok_n, n = int(m[-1][0].replace(",", "")), int(m[-1][1].replace(",", ""))
            f = n - ok_n
        else:
            n, f = 0, 1
        total += n; failed += f
        ok = p.returncode == 0 and f == 0 and n > 0
        if not ok:
            bad.append(run)
        print(f"{'ok ' if ok else 'BAD'}  {run:24s} {script:24s} {n:5d} checks, {f} failed")
        if not ok:
            print("     " + "\n     ".join(out.strip().splitlines()[-8:]))
    print(f"\n{total} checks, {failed} failed, over {len(PLAN)} verifiers")
    sys.exit(1 if bad else 0)
