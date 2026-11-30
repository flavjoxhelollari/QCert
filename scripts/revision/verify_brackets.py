"""Interval-arithmetic check of the four expected-device lower bounds of the confirmed attacks.
Usage: python verify_brackets.py REPO_DIR EXTRAS_DIR RESULTS_ROOT A6_CSV"""
import sys
REPO, EXTRAS, ROOT, A6 = sys.argv[1:5]
sys.argv = ["verify_local_rigorous.py", REPO, EXTRAS, ROOT, "unused.csv"]
src = open(f"{EXTRAS}/verify_local_rigorous.py").read().split("a5 = pd.read_csv(A5)")[0]
exec(src)
import json
d = P.hw / "ibm_marrakesh_20260929" / "final_validation"
plan = pd.read_csv(d / "final_batch_plan.csv"); clean = pd.read_csv(d / "final_clean_margin_confirmation.csv")
res = pd.read_csv(d / "final_validation_results.csv")
hs = pd.read_csv(d / "fashion_highshot_confirmation" / "fashion_highshot_confirmation.csv")
ok_all = True
for _, r in pd.read_csv(A6).iterrows():
    task, seed, pt = r.task, int(r.seed), int(r.point)
    m = R.load_model(P, task, seed)
    Wphi = [[F(v) for v in q] for q in m.front.weight.detach().double().numpy()]
    bphi = [F(v) for v in m.front.bias.detach().double().numpy()]
    W = [[F(v) for v in q] for q in m.head.weight.detach().double().numpy()]
    x = [F(v) for v in json.loads(plan[(plan.task == task) & (plan.seed == seed) & (plan.point == pt)].x_clean.iloc[0])]
    if task == "mnist_3v8":
        mp, Nc = float(clean[(clean.task == task) & (clean.seed == seed) & (clean.point == pt)].m_pre.iloc[0]), 8192
    else:
        mp, Nc = float(hs.clean_margin.iloc[0]), int(hs.shots.iloc[0])
    y = int(res[(res.task == task) & (res.seed == seed) & (res.point == pt)].label.iloc[0]); j = 1 - y
    c = iv.sqrt(sum(ivF(W[y][i] - W[j][i]) ** 2 for i in range(4)))
    s = iv.sqrt(2 * 4 * iv.log(iv.mpf(2 * 4) / (iv.mpf(5) / 1000)) / Nc)      # s(q,N,1;0.005)
    num = lo((ivF(F(mp)) - iv.mpf(1e-12)) / c - s)                          # 1e-12 slack on the archived margin
    for name, local in (("lower_global", False), ("lower_local", True)):
        rep = F(r[name]); rv = largest_certified(num, Fr(4), Wphi, bphi, x, rep, local)
        tight = not certified(num, Fr(4), Wphi, bphi, x, rep * Fr(1001, 1000), local)
        ok_all &= (rv == rep)
        print(f"{task:14s} {name:13s} reported {float(rep):.6f}  certified {rv == rep}  +0.1% fails {tight}")
sys.exit(0 if ok_all else 1)
