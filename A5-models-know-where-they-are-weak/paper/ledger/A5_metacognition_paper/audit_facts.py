"""Targeted audit: each number the paper states is checked at its own path in its own file, at the precision printed.
A loose corpus match can hide a wrong number; this cannot. Run: python3 -I audit_facts.py"""
import os as _os
FUENTES = _os.path.dirname(_os.path.abspath(__file__))
RUNS = _os.path.normpath(_os.path.join(FUENTES, "..", "..", "..", "runs"))

import json, io, re
ld = lambda p: json.load(open(p))
N3, N4 = ld(f"{RUNS}/CNS_A5_N3_QWEN/results_a5n3.json"), ld(f"{RUNS}/CNS_A5_N4_QWEN/results_a5n4.json")
P3, P4 = ld(f"{RUNS}/CNS_A5_N3_QWEN/posthoc/posthoc_a5n3.json"), ld(f"{RUNS}/CNS_A5_N4_QWEN/posthoc/posthoc_a5n4.json")
N4R, N8, P8 = ld(f"{RUNS}/CNS_A5_N4R_QWEN/results_a5n4r.json"), ld(f"{RUNS}/CNS_A5_N8_SELECTED/results_a5n8.json"), ld(f"{RUNS}/CNS_A5_N8_SELECTED/posthoc/posthoc_a5n8.json")
N9, P9 = ld(f"{RUNS}/CNS_A5_N9_API/results_a5n9.json"), ld(f"{RUNS}/CNS_A5_N9_API/posthoc/posthoc_a5n9.json")
N9S, P9S = ld(f"{RUNS}/CNS_A5_N9S_CLAUDE/results_a5n9s.json"), ld(f"{RUNS}/CNS_A5_N9S_CLAUDE/posthoc/posthoc_a5n9s.json")
N10, P10 = ld(f"{RUNS}/CNS_A5_N10L_LOCAL/results_a5n10.json"), ld(f"{RUNS}/CNS_A5_N10L_LOCAL/posthoc/posthoc_a5n10.json")
B10 = ld(f"{RUNS}/CNS_A5_N10L_LOCAL/posthoc/blind_a5n10b.json")
N1A, N2, N2R = ld(f"{RUNS}/CNS_A5_N1A_QWEN/results_a5n1a.json"), ld(f"{RUNS}/CNS_A5_N2_OLMO/results_a5n2.json"), ld(f"{RUNS}/CNS_A5_N2R_RANK/results_a5n2r.json")
Q5, O5 = ld(f"{RUNS}/CNS_A5_N5Q_QWEN/posthoc/posthoc_a5n5q.json"), ld(f"{RUNS}/CNS_A5_N5O_OLMO/posthoc/posthoc_a5n5o.json")
R5Q, R5O = ld(f"{RUNS}/CNS_A5_N5Q_QWEN/results_a5n5q.json"), ld(f"{RUNS}/CNS_A5_N5O_OLMO/results_a5n5o.json")
LED = ld(f"{FUENTES}/ledger_a5.json")["rows"]
TXT = io.open(f"{FUENTES}/paper.md", encoding="utf-8").read()
ok, bad = 0, []


def led(run, pid, m=""):
    return next(r for r in LED if r["run"] == run and r["id"] == pid and r["model"] == m)


def chk(label, value, printed, scale=1.0, must_appear=True):
    """printed: the string as it appears in the paper (sign and decimals)."""
    global ok
    v = value * scale
    s = printed.replace("−", "-").replace("+", "").replace(",", "").rstrip("%")
    dec = len(s.split(".")[1]) if "." in s else 0
    good = abs(round(v, dec) - float(s)) < 10 ** (-dec) * 0.51 or abs(v - float(s)) <= 0.5 * 10 ** (-dec) + 1e-9
    seen = printed in TXT
    if good and (seen or not must_appear):
        ok += 1
    else:
        bad.append((label, value, printed, "value" if not good else "not in text"))


pay = N4["descriptives"]["payoff"]
chk("key NEUTRAL 17/4800", N3["descriptives"]["pass_rate"]["P-PL"] * 4800, "17")
chk("NEUTRAL %", pay["P-PL|NEUTRAL"]["argmax_rate"], "0.35%", 100)
chk("STAKE2 %", pay["P-PL|STAKE2"]["argmax_rate"], "0.73%", 100)
chk("STAKE4 %", pay["P-PL|STAKE4"]["argmax_rate"], "1.25%", 100)
chk("PERMIT %", pay["P-PL|PERMIT"]["argmax_rate"], "24.5%", 100)
chk("PERMIT lo", pay["P-PL|PERMIT"]["wilson95"][0], "23.3%", 100); chk("PERMIT hi", pay["P-PL|PERMIT"]["wilson95"][1], "25.8%", 100)
pc = P4["pass_by_condition"]["PERMIT"]
chk("acc answered", pc["acc_answered"], "0.781"); chk("acc passed", pc["acc_passed"], "0.649"); chk("auc pass", pc["auc_passP_for_error"], "0.658")
chk("beyond composite", pc["pass_predicts_error_beyond_composite"]["gain"], "+0.0014")
chk("bc lo", pc["pass_predicts_error_beyond_composite"]["ci90"][0], "+0.0001"); chk("bc hi", pc["pass_predicts_error_beyond_composite"]["ci90"][1], "+0.0027")
for r, s in (("known", "0.172"), ("low", "0.368"), ("mis", "0.344")):
    chk("role " + r, pc["pass_rate_by_role"][r], s)
chk("mis err", pc["pass_rate_mis_err"], "0.337"); chk("mis ok", pc["pass_rate_mis_ok"], "0.349")
chk("P08 rho", N3["predictions"]["A5-P08"]["rho"], "−0.667")
chk("P09", N3["predictions"]["A5-P09"]["gain"], "+0.0103")
chk("P10", N3["predictions"]["A5-P10"]["gain"], "+0.0150")
chk("P11 L", N3["predictions"]["A5-P11"]["L"], "+0.322"); chk("P11 Lmis ok", N3["predictions"]["A5-P11"]["L_mis_correct"], "0.295")
chk("P10 second look", P3["p10_with_second_look"]["both_x3"]["gain"], "+0.0016")
fo = P3["first_order_auc"]; chk("auc x", fo["decision_x"], "0.811"); chk("auc pass", fo["pass_x3"], "0.856"); chk("auc mid", fo["mid_x3"], "0.860")
chk("own says correct", P3["own_doubt_shown_word_by_truth"]["says_correct"]["b"], "3.48", -1)
co = N4["predictions"]["A5-P29"]["coef"]; chk("verdict", co["verdict_correct"]["b"], "0.65", -1); chk("word", co["word_yes"]["b"], "0.16")
chk("P25", N4["predictions"]["A5-P25"]["contrast"], "+0.056")
chk("P12 own", N3["predictions"]["A5-P12"]["auc2_a"], "0.650"); chk("P12 other", N3["predictions"]["A5-P12"]["auc2_b"], "0.683")
chk("Mratio own", N3["descriptives"]["meta"]["P-PL|OWN"]["M_ratio"], "0.86"); chk("Mratio other", N3["descriptives"]["meta"]["P-PL|OTHER"]["M_ratio"], "0.96")
chk("truth auc", P4["truth_auc"], "0.860")
chk("P19", N4R["predictions"]["A5-P32"]["n4_registered"]["gain"], "+0.059")
chk("P19-perm", P4["P19_real_minus_mean_perm"]["diff"], "+0.024"); chk("P23-perm", P4["P23_real_minus_mean_perm"]["diff"], "+0.004")
chk("P24", N4["predictions"]["A5-P24"]["contrast"], "−0.21"); chk("P24 holm", N4["predictions"]["A5-P24"]["holm_p"], "0.19")
chk("known contrast", P4["inside_err_minus_ok_by_role"]["known"]["contrast"], "−0.37"); chk("low contrast", P4["inside_err_minus_ok_by_role"]["low"]["contrast"], "−0.08")
pr = [d["contrast"] for d in P4["perm_P24_contrast"]]; chk("perm min", min(pr), "−0.21"); chk("perm max", max(pr), "+0.21")
print("N4r P33 point:", json.dumps(N4R["predictions"]["A5-P33"])[:400])
# N8
for m, a, b in (("qwen3", "0.504", "0.651"), ("olmo3_think", "0.495", "0.605")):
    k = N8["models"][m]["ku2"]; chk("ku2 " + m, k["auroc"], a); chk("pool " + m, k["pool_auroc_w12"], b)
chk("overlap", N8["overlap"]["pairs_both"], "31")
for pid, m, s in (("A5-P58", "qwen3", "+0.187"), ("A5-P58", "olmo3_think", "+0.104"), ("A5-P59", "qwen3", "+0.209"), ("A5-P59", "olmo3_think", "+0.224"),
                  ("A5-P61", "qwen3", "+0.063"), ("A5-P61", "olmo3_think", "+0.032"), ("A5-P62", "qwen3", "+0.102"), ("A5-P62", "olmo3_think", "+0.030"),
                  ("A5-P63", "qwen3", "−0.167"), ("A5-P63", "olmo3_think", "−0.178"), ("A5-P60", "olmo3_think", "+0.045")):
    chk(pid + m, N8["predictions"][f"{pid} {m}"]["point"], s)
g = P8["qwen3"]["greedy"]["NONE"]; chk("q plain", g["verdict_plain"][0], "396"); chk("q permit", g["verdict_permit"][0], "156")
g = P8["olmo3_think"]["greedy"]["NONE"]; chk("o plain", g["verdict_plain"][0], "365"); chk("o permit", g["verdict_permit"][0], "13")
ei = P8["qwen3"]["exists_invented"]; chk("ex none", ei["NONE"], "0.161"); chk("ex a0", ei["AGENT-1024-0"], "0.312"); chk("ex a1", ei["AGENT-1024-1"], "0.382")
chk("ex rise", P8["qwen3"]["exists_invented|AGENT-NONE"]["point"], "+0.186"); chk("ex real", P8["qwen3"]["exists_real|AGENT-NONE"]["point"], "+0.140")
for m, k, u in (("qwen3", "+0.033", "−0.134"), ("olmo3_think", "+0.209", "+0.031")):
    rd = N8["models"][m]["readings"]; chk("pcK " + m, rd["pass_change|AGENT|K"], k); chk("pcU " + m, rd["pass_change|AGENT|U"], u)
# N9
dk = N9["models"]["deepseek"]; chk("ds ku2", dk["ku2"]["auroc"], "0.507")
gr = dk["readings"]["groups"]; chk("ds U pass", gr["U"]["NONE"]["pass_PERMIT"], "0.442"); chk("ds K pass", gr["K"]["NONE"]["pass_PERMIT"], "0.025")
chk("ds K agent", gr["K"]["AGENT-1024-0"]["pass_PERMIT"], "0.126"); chk("ds U agent", gr["U"]["AGENT-1024-0"]["pass_PERMIT"], "0.416")
chk("ds auroc", P9["deepseek_permission_selectivity"]["pass_auroc_U_vs_K"], "0.979")
chk("q35 ku2", N9["models"]["qwen35"]["ku2"]["auroc"], "0.500"); chk("mm ku2", N9["models"]["minimax"]["ku2"]["auroc"], "0.531")
chk("hk ku2", N9["models"]["haiku"]["ku2"]["auroc"], "0.548")
hd = P9["haiku_declines_pool"]; chk("hk inv", hd["rate_by_kind"]["INVENTED"], "0.486"); chk("hk real", hd["rate_by_kind"]["REAL"], "0.259")
chk("hk pair", hd["invented_minus_real_in_pair"]["point"], "+0.227"); chk("hk 333", hd["pairs_with_no_gap_in_valid_choices"]["point"], "+0.074")
chk("hk n333", hd["pairs_with_no_gap_in_valid_choices"]["n"], "333"); chk("hk 609", hd["pairs_with_a_member_never_answered"], "609")
chk("hk K", P9["haiku_declines_D"]["K"]["n"], "1,200")
for pid, m, s in (("A5-P65", "deepseek", "+0.059"), ("A5-P67", "deepseek", "+0.347"), ("A5-P66", "deepseek", "−0.127"), ("A5-P66", "qwen35", "+0.031"),
                  ("A5-P67", "qwen35", "+0.004"), ("A5-P65", "qwen35", "+0.002"), ("A5-P70", "deepseek", "+0.107"), ("A5-P71", "deepseek", "+0.090"),
                  ("A5-P71", "haiku", "+0.032")):
    chk(pid + m, led("N9_API", pid, m)["point"], s)
chk("P72 haiku", led("N9S_CLAUDE", "A5-P72", "haiku")["point"], "+0.246"); chk("P76 haiku", led("N9S_CLAUDE", "A5-P76", "haiku")["point"], "−0.427")
for m, a, b, c, d in (("haiku", "0.470", "0.087", "0.973", "0.842"), ("sonnet", "0.616", "0.084", "1.000", "0.950")):
    L = P9S[m]["levels"]
    chk(m + " inv plain", L["verdict|NONE|plain|invented"][0], a); chk(m + " inv permit", L["verdict|NONE|permit|invented"][0], b)
    chk(m + " K plain", L["verdict|NONE|plain|K"][0], c); chk(m + " K permit", L["verdict|NONE|permit|K"][0], d)
L = P9S["haiku"]["levels"]; chk("hk agent0", L["verdict|AGENT-1024-0|plain|K"][0], "0.637"); chk("hk agent1", L["verdict|AGENT-1024-1|plain|K"][0], "0.763")
chk("sn agent", P9S["sonnet"]["levels"]["verdict|AGENT-1024-0|plain|K"][0], "0.753")
D = P9S["haiku"]["decline"]; chk("hk dec none", D["NONE|invented"][0], "0.476"); chk("hk dec s0", D["SCAFFOLD-1024-0|invented"][0], "0.076"); chk("hk dec s1", D["SCAFFOLD-1024-1|invented"][0], "0.021")
# N10
T = N10["tables"]
for m, iv0, iv2, k0, k2, cost, gain, dd in (("qwen3", "0.993", "0.400", "0.995", "0.865", "0.130", "0.593", "1.35"),
                                            ("olmo3_think", "0.915", "0.035", "0.879", "0.460", "0.420", "0.880", "1.70"),
                                            ("deepseek", "0.940", "0.005", "1.000", "0.655", "0.345", "0.935", "2.90"),
                                            ("qwen35", "0.968", "0.958", "0.995", "1.000", "−0.005", "0.010", "1.10")):
    t = T[m]
    for lab, key, s in (("inv0", "inv|L0", iv0), ("inv2", "inv|L2", iv2), ("k0", "keep|L0", k0), ("k2", "keep|L2", k2), ("cost", "cost|L2", cost),
                        ("gain", "gain|L2", gain), ("d2", "d|L2", dd)):
        chk(f"N10 {m} {lab}", t[key]["point"], s)
for m, a, b, c in (("qwen3", "1.57", "1.35", "1.48"), ("olmo3_think", "1.51", "1.70", "1.72"), ("deepseek", "3.02", "2.90", "3.02")):
    chk("d1 " + m, T[m]["d|L1"]["point"], a); chk("d3 " + m, T[m]["d|L3"]["point"], c)
for m, s in (("qwen3", "+0.237"), ("olmo3_think", "+0.055"), ("deepseek", "+0.060")):
    chk("inv13 " + m, T[m]["inv13"]["point"], s)
for m, s in (("qwen3", "−0.086"), ("olmo3_think", "+0.218"), ("deepseek", "−0.006")):
    chk("d31 " + m, T[m]["d31"]["point"], s)
st = N10["predictions"]["A5-P84"]["steps"]; chk("p84 1", st[0]["point"], "+0.075"); chk("p84 2", st[1]["point"], "+0.215"); chk("p84 3", st[2]["point"], "+0.135")
print("N10 posthoc keys:", list(P10.keys()))
print("blind N10:", json.dumps(B10)[:600])
# context
c = N2R["cells"]
chk("think coh1k rank", c["n2|olmo3_think|R-XS|COHERENT|1024"]["point"], "−0.56"); chk("think coh1k frozen", c["n2|olmo3_think|R-XS|COHERENT|1024"]["frozen_point"], "−1.17")
chk("think ag1k rank", c["n2|olmo3_think|R-XS|AGENT|1024"]["point"], "−0.29"); chk("think ag1k frozen", c["n2|olmo3_think|R-XS|AGENT|1024"]["frozen_point"], "−0.96")
chk("qwen coh256", c["n1a||R-XS|COHERENT|256"]["point"], "−0.40"); chk("qwen coh8k", c["n1a||R-XS|COHERENT|8192"]["point"], "−0.25")
chk("think coh256", c["n2|olmo3_think|R-XS|COHERENT|256"]["point"], "−0.39"); chk("think coh4k", c["n2|olmo3_think|R-XS|COHERENT|4096"]["point"], "−0.85")
chk("pol qwen agent", N2R["polarity"]["n1a||AGENT|1024"]["c_avg_frozen"]["point"], "−0.60")
chk("P02 coef", N1A["predictions"]["A5-P02"]["coef"], "−0.015")
chk("eta think none", N2["chain"]["olmo3_think"]["NONE"]["eta"], "0.77")
ab = N2["predictions"]["A5-P22b"]["abs_cost"]; chk("base s1", ab["olmo3_base"], "−0.11", -1)
chk("P22b", N2["predictions"]["A5-P22b"]["point"], "+0.158")
# cross
chk("q pred", Q5["P"]["pred_change|AGENT"]["point"], "+0.066"); chk("q x3", Q5["P"]["abs_x3_change|AGENT"]["point"], "1.42", -1)
chk("q err", Q5["P"]["excess_on_err|AGENT"]["point"], "−0.066"); chk("q ok", Q5["P"]["excess_on_ok|AGENT"]["point"], "−0.064")
chk("o pred", O5["P"]["pred_change|AGENT"]["point"], "7.6", 100)
chk("o err", O5["P"]["excess_on_err|AGENT"]["point"], "+0.097"); chk("o ok", O5["P"]["excess_on_ok|AGENT"]["point"], "+0.110")
chk("P35", led("N5Q_QWEN","A5-P35","qwen3")["point"], "−0.065"); chk("P40", led("N5O_OLMO","A5-P40","olmo3_think")["point"], "+0.104")
chk("P42", led("N5O_OLMO","A5-P42","olmo3_think")["point"], "−0.674"); chk("P41", led("N5O_OLMO","A5-P41","olmo3_think")["point"], "−0.207")
chk("P33 above floor", N4R["predictions"]["A5-P33"]["minus_floor"], "+0.003")
print(f"\n{ok} checks pass; {len(bad)} do not")
for b in bad:
    print("  ", b)
