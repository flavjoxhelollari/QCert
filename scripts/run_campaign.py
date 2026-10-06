"""Reviewer follow-up hardware campaign: second backend, more seeds/tasks, multi-window drift.

Every arm reuses the paper's Stage 1/2 protocol (``qtcert.hardware.HardwareRun``) on the frozen
E1 checkpoints in --root; nothing is retrained.  As in ``run_hardware.py``, no QPU job is sent
without ``--submit`` and recorded jobs are never resubmitted, so every command can be re-run.

    export QISKIT_IBM_TOKEN=...
    R=results/run
    python scripts/run_campaign.py --root $R budget                       # circuits/shots per arm

    # A. device generality: same protocol on a second processor
    python scripts/run_campaign.py --root $R --arm cross_backend --backend ibm_fez --tag fez_xb plan
    python scripts/run_campaign.py --root $R --arm cross_backend --backend ibm_fez --tag fez_xb submit --stage 1 --submit
    python scripts/run_campaign.py --root $R --arm cross_backend --backend ibm_fez --tag fez_xb fetch --stage 1
    python scripts/run_campaign.py --root $R --arm cross_backend --backend ibm_fez --tag fez_xb prepare-stage2
    python scripts/run_campaign.py --root $R --arm cross_backend --backend ibm_fez --tag fez_xb submit --stage 2 --submit
    python scripts/run_campaign.py --root $R --arm cross_backend --backend ibm_fez --tag fez_xb fetch --stage 2
    python scripts/run_campaign.py --root $R --arm cross_backend --backend ibm_fez --tag fez_xb analyze

    # B. statistical power: 4 tasks x 10 seeds on ibm_marrakesh (same commands, --arm scale)
    # C. drift: Stage 1 only, one tag per calibration window (>= 24 h apart)
    python scripts/run_campaign.py --root $R --arm drift --tag marrakesh_drift_w1 plan
    python scripts/run_campaign.py --root $R --arm drift --tag marrakesh_drift_w1 submit --stage 1 --submit
    python scripts/run_campaign.py --root $R --arm drift --tag marrakesh_drift_w1 fetch --stage 1
    python scripts/run_campaign.py --root $R --arm drift --tag marrakesh_drift_w1 prepare-stage2   # certificates only
    # ...repeat with _w2, _w3 on later days

    # Report: tables/CSVs + paper/generated/*.tex
    python scripts/run_campaign.py --root $R report \
        --runs ibm_marrakesh:ibm_marrakesh_20260929 ibm_fez:fez_xb ibm_marrakesh:marrakesh_scale \
        --drift marrakesh_drift_w1 marrakesh_drift_w2 marrakesh_drift_w3
"""
import argparse
import json
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", category=DeprecationWarning)

import pandas as pd

from qtcert import campaign
from qtcert.config import SuiteConfig
from qtcert.experiments import Suite

REPO = Path(__file__).resolve().parents[1]


def fake_name(backend: str) -> str:
    """ibm_fez -> FakeFez (qiskit-ibm-runtime fake backend: stored calibration + Aer noise model)."""
    return backend if backend.startswith("Fake") else "Fake" + backend.removeprefix("ibm_").title()


def _hw(a, suite):
    from qtcert.hardware import HardwareRun
    arm = campaign.ARMS[a.arm]
    arm = campaign.Arm(arm.name, tuple(a.tasks or arm.tasks), tuple(a.seeds or arm.seeds), arm.note)
    campaign.configure(suite.cfg, arm, a.shots)
    backend = fake_name(a.backend) if a.local_fake else a.backend
    return HardwareRun(suite, backend, tag=a.tag, local_fake=a.local_fake, instance=a.instance)


def _report(a, suite):
    store = suite.store
    out = Path(a.root) / "campaign"
    out.mkdir(parents=True, exist_ok=True)
    gen = REPO / "paper" / "generated"
    gen.mkdir(parents=True, exist_ok=True)

    rows = []
    for spec in a.runs:
        backend, tag = spec.split(":", 1)
        d = ("hardware", tag)
        if not store.exists(*d, "hardware_acr_corrected.csv"):
            print(f"skip {tag}: run 'analyze' first")
            continue
        acr = store.load_csv(*d, "hardware_acr_corrected.csv")
        vbs = store.load_csv(*d, "stage2_validation_by_seed.csv") \
            if store.exists(*d, "stage2_validation_by_seed.csv") else None
        rows.append(campaign.summarize_run(tag, backend, acr, vbs))
    if rows:
        S = pd.concat(rows, ignore_index=True)
        S.to_csv(out / "campaign_summary.csv", index=False)
        cols = ["backend", "task", "acr_sim", "acr_online_general", "retention_general",
                "stress_violations", "stress_queries"]
        (gen / "campaign_table.tex").write_text(campaign.latex_rows(S, cols) + "\n")
        print(S[[c for c in cols if c in S]].round(4).to_string(index=False))

    if a.drift:
        q = suite.cfg.main_q
        windows, certs = {}, {}
        for tag in a.drift:
            windows[tag] = store.gather(f"hardware/{tag}/stage1_results")
            if store.exists("hardware", tag, "stage1_certificates.csv"):
                certs[tag] = store.load_csv("hardware", tag, "stage1_certificates.csv")
        D = campaign.drift_test(windows, q, suite.cfg.hw_shots, a.delta)
        D.to_csv(out / "drift_points.csv", index=False)
        n_exc, n = int(D["exceeds"].sum()), len(D)
        agree = campaign.label_agreement(certs) if len(certs) >= 2 else None
        if agree is not None:
            agree.to_csv(out / "drift_label_agreement.csv", index=False)
            print(agree.round(4).to_string(index=False))
        macros = {"DriftWindows": len(a.drift), "DriftComparisons": n, "DriftExceed": n_exc,
                  "DriftPad": f"{D['pad'].iloc[0]:.3f}",
                  "DriftMaxShift": f"{D['max_abs_shift'].max():.3f}"}
        if agree is not None:
            macros["DriftLabelAgree"] = f"{100 * agree['label_agreement'].mean():.1f}"
        (gen / "campaign_macros.tex").write_text(
            "".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
        print(json.dumps(macros, indent=1))
        print(f"drift: {n_exc}/{n} point comparisons exceed the simultaneous finite-shot pad")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--arm", choices=sorted(campaign.ARMS), default="cross_backend")
    ap.add_argument("--backend", default="ibm_marrakesh")
    ap.add_argument("--tag", default=None)
    ap.add_argument("--instance", default=None)
    ap.add_argument("--shots", type=int, default=None, help="override hw_shots (paper: 4096)")
    ap.add_argument("--tasks", nargs="*", default=None, help="override the arm's tasks (budget control)")
    ap.add_argument("--seeds", nargs="*", type=int, default=None, help="override the arm's seeds")
    ap.add_argument("--local-fake", action="store_true")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("budget")
    sub.add_parser("plan")
    p = sub.add_parser("submit")
    p.add_argument("--stage", type=int, choices=(1, 2), required=True)
    p.add_argument("--submit", action="store_true")
    p = sub.add_parser("fetch")
    p.add_argument("--stage", type=int, choices=(1, 2), required=True)
    sub.add_parser("prepare-stage2")
    sub.add_parser("analyze")
    p = sub.add_parser("report")
    p.add_argument("--runs", nargs="*", default=[], help="backend:tag pairs with analyzed runs")
    p.add_argument("--drift", nargs="*", default=[], help="tags of the drift windows, in time order")
    p.add_argument("--delta", type=float, default=0.01)
    a = ap.parse_args()

    suite = Suite(SuiteConfig(root=a.root))
    c = suite.cfg
    if a.cmd == "budget":
        for arm in campaign.ARMS.values():
            b = campaign.circuit_budget(len(arm.tasks) * len(arm.seeds), c.n_anchors,
                                        c.hw_val_points, a.shots or c.hw_shots)
            print(f"{arm.name:14s} {b['models']:3d} models  {b['circuits']:5d} stage-1 circuits  "
                  f"{b['shots_total'] / 1e6:6.2f} M shots  ({arm.note})")
        return
    if a.cmd == "report":
        return _report(a, suite)

    hw = _hw(a, suite)
    print("arm:", a.arm, "| tag:", hw.tag, "| tasks:", c.hw_tasks, "| seeds:", c.hw_seeds)
    if a.cmd == "plan":
        print(hw.plan().groupby(["task", "seed", "role"]).size().unstack(fill_value=0))
    elif a.cmd == "submit":
        out = hw.submit(dry_run=not a.submit, stage=a.stage)
        print(f"{len(out)} stage-{a.stage} model jobs", "submitted/recorded" if a.submit else "would be submitted")
    elif a.cmd == "fetch":
        print("pending:", hw.fetch(stage=a.stage))
    elif a.cmd == "prepare-stage2":
        cert, plan2 = hw.prepare_validation()
        print(f"{len(cert)} hardware-derived certificates; {len(plan2)} stage-2 stress circuits")
    elif a.cmd == "analyze":
        cert, by_seed, query_cp = hw.analyze()
        print(by_seed.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
