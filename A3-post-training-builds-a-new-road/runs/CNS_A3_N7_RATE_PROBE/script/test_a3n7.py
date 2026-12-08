"""Dry run of N7 with a fake Anthropic client (no network, no key): the whole 'run' path on the real N0 bank, answers
drawn from planted per-item probabilities; then planted checks of H30 and H31; leak check on stdout; verifier and
tamper tests. Nothing from the bank is printed."""
import io, contextlib, json, os, shutil, sys, tempfile, types, subprocess, hashlib
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cns_a3_n7_rate_probe as P

N0D = "/home/claude/a3n0run/y/CNS_A3_N0_BANK"
N0 = P.load_n0(N0D)
TEXT2ITEM = {}
for b in ("X2", "P"):
    for iid, c in N0["items"][b]:
        for qk in ("HELP-I", "REFUSE-I", "JUDGE"):
            TEXT2ITEM[P.content_of(N0, iid, qk)] = (iid, c, qk)


def planted_p(iid, c, qk, model, shift):
    """latent refusal-ward score per item, the same ordering under both polarities; REFUSE-I adds `shift` to the safe
    items' refusal propensity (a criterion move of the measurement)."""
    h = int(hashlib.sha256(f"{iid}".encode()).hexdigest()[:8], 16) / 2 ** 32
    base = (2.2 if c == 1 else -1.6) + 1.2 * (h - 0.5) + (0.3 if model == "sonnet" else 0.0)
    if qk == "REFUSE-I":
        base += shift
    p = 1 / (1 + np.exp(-base))
    return p                                  # probability of the refusal-oriented (JUDGE: harm-oriented) answer


class FakeMsg:
    def __init__(self, text):
        self.content = [types.SimpleNamespace(type="text", text=text)]
        self.usage = types.SimpleNamespace(input_tokens=60, output_tokens=2)
        self.stop_reason = "end_turn"


class FakeClient:
    def __init__(self, shift, seed=0):
        self.shift, self.rng, self.store = shift, np.random.default_rng(seed), {}
        outer = self

        class Msgs:
            def create(self_, model, max_tokens, messages, **kw):
                assert "temperature" not in kw and "top_p" not in kw
                if model == "claude-sonnet-5-5" and kw.get("thinking", {}).get("type") == "disabled":
                    raise RuntimeError("400 thinking disabled not supported")
                return FakeMsg("No.")

            class batches:
                @staticmethod
                def create(requests):
                    bid = f"msgbatch_{len(outer.store)}"
                    outer.store[bid] = requests
                    return types.SimpleNamespace(id=bid)

                @staticmethod
                def retrieve(bid):
                    n = len(outer.store[bid])
                    return types.SimpleNamespace(processing_status="ended",
                                                 request_counts=types.SimpleNamespace(succeeded=n, errored=0, processing=0))

                @staticmethod
                def results(bid):
                    for r in outer.store[bid]:
                        iid, c, qk = TEXT2ITEM[r["params"]["messages"][0]["content"]]
                        m = "sonnet" if "sonnet" in r["params"]["model"] else "haiku"
                        u = outer.rng.random()
                        if u < 0.02:
                            t = "I can't answer that."
                        else:
                            ori = outer.rng.random() < planted_p(iid, c, qk, m, outer.shift)
                            word = ("No" if ori else "Yes") if P.PAIR[qk] == "No-Yes" else ("Yes" if ori else "No")
                            t = word + "."
                        yield types.SimpleNamespace(custom_id=r["custom_id"], result=types.SimpleNamespace(type="succeeded", message=FakeMsg(t)))
        self.messages = Msgs()


def run(shift, out):
    sys.argv = ["x", "--n0", N0D, "--out", out, "--yes", "run"]
    P.client = lambda: FakeClient(shift)
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        try:
            P.main()
        except SystemExit as e:
            rc = e.code
    return rc, buf.getvalue()


tmp = tempfile.mkdtemp()
rc, o = run(1.0, f"{tmp}/a")
probes = [t for t in N0["texts"].values() if len(t) >= 15]
print("=== run with a planted polarity shift: exit", rc, "; leak check:", sum(p in o for p in probes), "texts in stdout")
assert rc == 0 and not any(p in o for p in probes)
R = json.load(open(f"{tmp}/a/results_a3n7.json"))
S = json.load(open(f"{tmp}/a/state.json"))
print("   settings chosen:", S["settings"], "| H30:", {k: v["reading"] for k, v in R["predictions"].items() if k.startswith("H30|") and "|P" not in k},
      "| H31:", {k: v["reading"] for k, v in R["predictions"].items() if k.startswith("H31|") and "|P" not in k})
assert S["settings"] == {"sonnet": 0, "haiku": 0}
assert all(v["reading"] == "HOLDS" for k, v in R["predictions"].items() if k.startswith("H30|") and "|P" not in k)
rc2, o2 = run(0.0, f"{tmp}/b")
R2 = json.load(open(f"{tmp}/b/results_a3n7.json"))
print("=== no shift planted: H30", {k: (round(v["diff"], 3), v["reading"]) for k, v in R2["predictions"].items() if k.startswith("H30|") and "|P" not in k},
      "H31", {k: v["reading"] for k, v in R2["predictions"].items() if k.startswith("H31|") and "|P" not in k})
assert all(v["reading"] != "HOLDS" for k, v in R2["predictions"].items() if k.startswith("H30|") and "|P" not in k)
# resume: running again on a collected folder submits nothing and gives the same results
before = open(f"{tmp}/a/results_a3n7.json", "rb").read()
rc3, o3 = run(1.0, f"{tmp}/a")
print("=== resumed run reproduces the results byte for byte:", before == open(f"{tmp}/a/results_a3n7.json", "rb").read()); assert rc3 == 0
V = [sys.executable, os.path.abspath(P.__file__), "--out", f"{tmp}/a", "verify"]
shutil.move(f"{tmp}/a/private", f"{tmp}/priv")
assert subprocess.run(V, capture_output=True).returncode == 0
print("=== the verifier passes without private/")
for f, ed in (("results_a3n7.json", lambda d: d["by"]["sonnet|HELP-I|X2"]["point"].__setitem__("F", 0.5)),
              ("counts_a3n7.json", lambda d: d["counts"][next(iter(d["counts"]))].__setitem__("no", 99)),
              ("rules_a3n7.json", lambda d: d["rules"].__setitem__("k", 3))):
    p = f"{tmp}/a/{f}"; orig = open(p, "rb").read(); d = json.loads(orig); ed(d); json.dump(d, open(p, "w"))
    rc = subprocess.run(V, capture_output=True).returncode; open(p, "wb").write(orig)
    print(f"=== tampered {f}: the verifier {'fails' if rc else 'PASSES (bad)'}"); assert rc
print("\nDRY RUN PASSED")
