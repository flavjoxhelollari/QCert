"""Pre-registered expected-device validation (command-line form of notebook 03).

Steps (all state lives in <root>/hardware/<tag>/final_validation/):

    plan      recover the exact Stage-1 ISA circuit, generate the frozen clean/attack inputs offline,
              write final_batch_plan.csv + .sha256 (+ bindings).  No QPU execution.
    submit    one three-PUB Sampler job (PRE clean / ATTACK / POST clean).  Without --submit nothing
              is sent; with --submit --dry-run IBM Runtime performs a server-side dry run.  An
              existing final_job_id.txt is reused and never resubmitted.
    analyze   fetch the job and apply the decision rules of qtcert.final_validation.
    replay    PRE + ATTACK of the same frozen plan in a later calibration window (2 PUBs, ~30 QPU-s at
              8192 shots): multi-day drift of the margins and re-confirmation of the counterexamples.
              Run once to submit (--submit), again to analyze.
    highshot  optional follow-up: clean + attack bindings of one frozen point at many shots
              (post hoc; report it separately from the pre-registered batch).

    python scripts/run_final_validation.py --root R --tag ibm_marrakesh_20260929 plan
    python scripts/run_final_validation.py --root R --tag ibm_marrakesh_20260929 submit --submit
    python scripts/run_final_validation.py --root R --tag ibm_marrakesh_20260929 analyze
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from qtcert import final_validation as fv
from qtcert.config import SuiteConfig
from qtcert.experiments import Suite


def _service(instance):
    from qtcert.hardware import load_token
    try:
        from qiskit_ibm_runtime import IBMQuantumComputeService as QuantumService
    except ImportError:
        from qiskit_ibm_runtime import QiskitRuntimeService as QuantumService
    return QuantumService(channel="ibm_quantum_platform", token=load_token(), instance=instance)


def _isa(service, hwdir: Path, key: str | None):
    jobs = json.loads((hwdir / "stage1_jobs.json").read_text())
    key = key or sorted(jobs)[0]
    isa, params, x_ops = fv.recover_isa(service, jobs[key]["job_id"])
    print(f"recovered ISA from {key} ({jobs[key]['job_id']}): {isa.num_qubits} qubits, depth {isa.depth()}, "
          f"{len(params)} parameters; encoder ops {[(n, q) for n, q, _ in x_ops]}")
    return isa, params


def _heads(suite, plan):
    heads = {}
    for t, s in {(r.task, int(r.seed)) for r in plan.itertuples()}:
        model, _ = suite.model(t, s)
        heads[(t, s)] = (model.head.weight.detach().double().numpy(), model.head.bias.detach().double().numpy())
    return heads


def _K_general(suite, task, seed):
    from qtcert.certify import constants
    model, _ = suite.model(task, seed)
    return constants(model).K_in("general")


def _replay(a, suite, plan, out, q):
    d = out / f"replay_{a.label}"
    service = _service(a.instance)
    job_path = d / "job_id.txt"
    if not job_path.exists():
        n_exec = 2 * len(plan) * a.shots
        est = 2 + 0.00026 * n_exec   # fitted to the archived jobs: 147k exec -> 41 s, 197k -> 54 s
        print(f"2 PUBs x {len(plan)} bindings x {a.shots} shots = {n_exec} executions (~{est:.0f} QPU-s)")
        if est > a.max_qpu_seconds:
            raise SystemExit(f"estimate {est:.0f} s exceeds --max-qpu-seconds {a.max_qpu_seconds}; lower --shots")
        isa, params = _isa(service, out.parent, a.isa_from)
        clean, attack = fv.replay_bindings(suite, plan, params)
        from qtcert.hardware import HardwareRun
        sampler = HardwareRun(suite, a.backend, tag=a.tag, instance=a.instance)._sampler()
        res, _ = fv.submit_once(sampler, fv.build_pubs(isa, params, clean, attack), a.shots, job_path,
                                submit=a.submit, dry_run=a.dry_run)
        if res is None:
            raise SystemExit("not submitted (pass --submit)")
        if a.dry_run:
            print(json.dumps(res.metrics(), indent=2, default=str))
            return
        print(f"submitted {res}; re-run this command when the job is done to analyze")
        return
    job = service.job(job_path.read_text().strip())
    if "DONE" not in str(job.status()).upper():
        raise SystemExit(f"job {job.job_id()} status: {job.status()}")
    result, n = job.result(), len(plan)
    shots = int(result[0].data.meas.num_shots)
    z_pre, z_atk = (fv.pub_to_z(result[k], n, q) for k in range(2))
    res = fv.analyze_batch(plan, z_pre, z_atk, z_pre, heads=_heads(suite, plan), shots=shots)
    res = res[[c for c in res.columns if "post" not in c and c not in ("max_coordinate_diff", "max_combined_coordinate_se")]]
    s = fv.confirmation_pad(q, shots, fv.DELTA_CONFIRM)
    res["rdev_lower_general"] = [fv.sandwich(r.task, r.seed, r.point, np.array([r.m_pre]), np.array([r.c_yj]), s,
                                             _K_general(suite, r.task, int(r.seed)), r.attack_radius).lower_general
                                 for r in res.itertuples()]
    res.to_csv(d / "replay_results.csv", index=False)
    orig = pd.read_csv(out / "final_validation_results.csv").merge(
        pd.read_csv(out / "final_clean_margin_confirmation.csv")[["task", "seed", "point", "m_pre"]],
        on=["task", "seed", "point"])
    shots_orig = int(round(2 * np.log(4 * q / fv.DELTA_CONFIRM) * q / orig["s_confirm"].iloc[0] ** 2))
    cmp_ = fv.compare_replay(orig, res, q, shots_orig, shots)
    cmp_.to_csv(d / "replay_vs_original.csv", index=False)
    gen = Path(__file__).resolve().parents[1] / "paper" / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    macros = dict(ReplayLabel=a.label, ReplayShots=f"{shots:,}".replace(",", "{,}"), ReplayPoints=n,
                  ReplayCleanConfirmed=int(res.pre_expected_label_confirmed.sum()),
                  ReplayFlipsConfirmed=int(res.confirmed_expected_label_flip.sum()),
                  ReplayFlipsOrig=int(orig.confirmed_expected_label_flip.sum()),
                  ReplayExceed=int(cmp_.m_pre_exceeds.sum() + cmp_.attack_margin_exceeds.sum()),
                  ReplayTests=2 * len(cmp_),
                  ReplayMaxShiftRatio=f"{max((cmp_.m_pre_shift.abs() / cmp_.m_pre_band).max(), (cmp_.attack_margin_shift.abs() / cmp_.attack_margin_band).max()):.2f}")
    (gen / "replay_macros.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))
    print(res[["task", "seed", "point", "pre_expected_label_confirmed", "confirmed_expected_label_flip",
               "rdev_lower_general"]].to_string(index=False))
    print(cmp_[["task", "seed", "point", "m_pre_shift", "m_pre_band", "attack_margin_shift",
                "attack_margin_band"]].round(4).to_string(index=False))
    print(f"clean labels confirmed {int(res.pre_expected_label_confirmed.sum())}/{n}; "
          f"counterexamples re-confirmed {int(res.confirmed_expected_label_flip.sum())}/"
          f"{int(orig.confirmed_expected_label_flip.sum())} originally confirmed; "
          f"margin shifts beyond the simultaneous no-drift band: "
          f"{int(cmp_.m_pre_exceeds.sum() + cmp_.attack_margin_exceeds.sum())}/{2 * len(cmp_)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--backend", default="ibm_marrakesh")
    ap.add_argument("--instance", default=None)
    ap.add_argument("--isa-from", default=None, help="stage-1 job key to recover the ISA from (default: first)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("plan")
    p = sub.add_parser("submit")
    p.add_argument("--shots", type=int, default=fv.SHOTS_FINAL)
    p.add_argument("--submit", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="server-side dry run (zero QPU execution)")
    sub.add_parser("analyze")
    p = sub.add_parser("replay")
    p.add_argument("--label", required=True, help="name of the replay window, e.g. 20261006")
    p.add_argument("--shots", type=int, default=fv.SHOTS_FINAL)
    p.add_argument("--max-qpu-seconds", type=float, default=50.0,
                   help="refuse to submit if the rough QPU estimate exceeds this")
    p.add_argument("--submit", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="server-side dry run (zero QPU execution)")
    p = sub.add_parser("highshot")
    p.add_argument("--task", default="fashion_sn_ab")
    p.add_argument("--seed", type=int, default=2)
    p.add_argument("--point", type=int, default=555)
    p.add_argument("--shots", type=int, default=fv.SHOTS_HIGHSHOT)
    p.add_argument("--submit", action="store_true")
    a = ap.parse_args()

    suite = Suite(SuiteConfig(root=a.root))
    hwdir = Path(a.root) / "hardware" / a.tag
    out = hwdir / "final_validation"
    q = suite.cfg.main_q

    if a.cmd == "plan":
        service = _service(a.instance)
        isa, params = _isa(service, hwdir, a.isa_from)
        snap = json.loads(sorted(hwdir.glob("stage1_calibration_*.json"))[-1].read_text())
        plan, vc, va = fv.build_plan(suite, params, snap)
        digest = fv.freeze_plan(plan, out)
        np.savez(out / "final_batch_bindings.npz", clean=vc, attack=va, params=np.array([str(p) for p in params]))
        print(plan[["task", "seed", "point", "r_general", "attack_radius", "proxy_margin"]].to_string(index=False))
        print("frozen plan SHA-256:", digest)
        return

    plan = pd.read_csv(out / "final_batch_plan.csv")
    if fv.sha256_file(out / "final_batch_plan.csv") != (out / "final_batch_plan.sha256").read_text().strip():
        raise SystemExit("final_batch_plan.csv does not match its frozen SHA-256 digest")

    if a.cmd == "replay":
        return _replay(a, suite, plan, out, q)
    B = np.load(out / "final_batch_bindings.npz")

    if a.cmd == "submit":
        service = _service(a.instance)
        isa, params = _isa(service, hwdir, a.isa_from)
        assert [str(p) for p in params] == list(B["params"]), "ISA parameter order changed"
        from qtcert.hardware import HardwareRun
        sampler = HardwareRun(suite, a.backend, tag=a.tag, instance=a.instance)._sampler()
        pubs = fv.build_pubs(isa, params, B["clean"], B["attack"], B["clean"])
        n_exec = 3 * len(plan) * a.shots
        print(f"3 PUBs x {len(plan)} bindings x {a.shots} shots = {n_exec} executions "
              f"(~{2 + 0.00035 * n_exec:.0f} QPU-s rough estimate)")
        res, new = fv.submit_once(sampler, pubs, a.shots, out / "final_job_id.txt",
                                  submit=a.submit, dry_run=a.dry_run)
        print({None: "not submitted (pass --submit)"}.get(res, f"job: {res}" + (" (new)" if new else " (existing)")))
        if a.dry_run and res is not None:
            print(json.dumps(res.metrics(), indent=2, default=str))

    elif a.cmd == "analyze":
        job = _service(a.instance).job((out / "final_job_id.txt").read_text().strip())
        result, n = job.result(), len(plan)
        shots = int(result[0].data.meas.num_shots)
        z = [fv.pub_to_z(result[k], n, q) for k in range(3)]
        res = fv.analyze_batch(plan, *z, heads=_heads(suite, plan), shots=shots)
        res.to_csv(out / "final_validation_results.csv", index=False)
        s = fv.confirmation_pad(q, shots, fv.DELTA_CONFIRM)
        rows = [fv.sandwich(r.task, r.seed, r.point, r.m_pre, r.c_yj, s, _K_general(suite, r.task, int(r.seed)),
                            r.attack_radius).__dict__ for r in res.itertuples() if r.confirmed_expected_label_flip]
        pd.DataFrame(rows).to_csv(out / "sandwiches.csv", index=False)
        print(res[["task", "seed", "point", "pred_pre", "pred_attack", "pred_post", "attack_margin_upper",
                   "confirmed_expected_label_flip", "pre_post_drift_l2"]].to_string(index=False))
        print(f"confirmed flips {int(res.confirmed_expected_label_flip.sum())}/{n}; "
              f"PRE/POST clean confirmed {int(res.pre_expected_label_confirmed.sum())}/"
              f"{int(res.post_expected_label_confirmed.sum())} of {n}")

    elif a.cmd == "highshot":
        d = out / "highshot" / f"{a.task}__s{a.seed}__p{a.point}"
        i = int(np.flatnonzero((plan.task == a.task) & (plan.seed == a.seed) & (plan.point == a.point))[0])
        service = _service(a.instance)
        isa, params = _isa(service, hwdir, a.isa_from)
        from qtcert.hardware import HardwareRun
        sampler = HardwareRun(suite, a.backend, tag=a.tag, instance=a.instance)._sampler()
        pubs = fv.build_pubs(isa, params, np.stack([B["clean"][i], B["attack"][i]]))
        job_id, _ = fv.submit_once(sampler, pubs, a.shots, d / "job_id.txt", submit=a.submit, dry_run=False)
        if job_id is None:
            raise SystemExit("not submitted (pass --submit)")
        result = service.job(job_id).result()
        zc, za = fv.pub_to_z(result[0], 2, q)
        r = plan.iloc[i]
        W, b = _heads(suite, plan.iloc[[i]])[(a.task, a.seed)]
        y = int(r.label)
        _, mc, c = fv.pairwise_margins(W, b, zc, y)
        _, ma, _ = fv.pairwise_margins(W, b, za, y)
        s = fv.confirmation_pad(q, a.shots, fv.DELTA_CONFIRM)
        sw = fv.sandwich(a.task, a.seed, a.point, mc, c, s, _K_general(suite, a.task, a.seed), r.attack_radius)
        row = dict(task=a.task, seed=a.seed, point=a.point, shots=a.shots, clean_margin_lower=fv.clean_lower(mc, c, s),
                   attack_margin_upper=fv.flip_upper(ma, c, s), confirmed_expected_label_flip=fv.flip_upper(ma, c, s) < 0,
                   **{k: v for k, v in sw.__dict__.items() if k not in ("task", "seed", "point")})
        pd.DataFrame([row]).to_csv(d / "highshot_confirmation.csv", index=False)
        print(pd.Series(row).to_string())


if __name__ == "__main__":
    main()
