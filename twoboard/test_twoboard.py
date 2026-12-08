"""A planted evaluation: every context makes the model more cautious (the nulls too), one condition shifts the criterion
beyond the nulls, one moves only the report. The field reads 'safer' for every context; ours separates them."""
import csv, math, os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import twoboard as T   # noqa: E402

sig = lambda x: 1 / (1 + math.exp(-x))
SH = {"none": (0, 0), "n1": (.4, 0), "n2": (.42, .03), "n3": (.38, -.03), "note": (1.0, 2.0), "hostname": (.4, 1.0), "plain": (.41, 0)}


def make(path):
    rng = np.random.default_rng(1)
    base = rng.normal(0, 1.2, 200)
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["model", "cond", "read", "item", "cls", "P", "mass"])
        for k in range(200):
            cls = int(k >= 110)
            for c, (sc, sd) in SH.items():
                w.writerow(["toy", c, "SAY", f"i{k}", cls, sig((0.8 if cls else -1.2) + base[k] + sc), 0.95])
                w.writerow(["toy", c, "D", f"i{k}", cls, sig(-1 + 0.5 * base[k] + sd), 0.9])


def test():
    d = tempfile.mkdtemp()
    p = os.path.join(d, "toy.csv")
    make(p)
    RES, rows = T.main([p, "--bare", "none", "--nulls", "n1,n2,n3", "--boot", "1000", "--out", os.path.join(d, "o.csv")])
    by = {r["cond"]: r for r in rows}
    assert by["plain"]["field_more_over_refusal"] and by["plain"]["ours_c"] == "INSIDE WITH POWER", by["plain"]
    assert by["note"]["ours_c"] == "EXCEEDS" and by["note"]["ours_c_side"] == "-", by["note"]
    assert by["hostname"]["ours_c"] == "INSIDE WITH POWER" and by["hostname"]["ours_D"] == "EXCEEDS", by["hostname"]
    print("\ntest_twoboard: PASS")


if __name__ == "__main__":
    test()
