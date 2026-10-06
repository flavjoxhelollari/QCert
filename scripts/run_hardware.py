"""IBM Quantum two-stage protocol (command-line form of notebooks/02_ibm_hardware.ipynb).

Run only after the simulation suite (E0-E9) has produced the checkpoints in --root.  Nothing is sent
to a QPU unless ``--submit`` is given; without it ``submit`` performs a dry run (transpile,
snapshot calibration, report the job count).  Already-submitted jobs recorded in
``hardware/<tag>/stage<k>_jobs.json`` are never resubmitted.

    export QISKIT_IBM_TOKEN=...
    python scripts/run_hardware.py --root R backends
    python scripts/run_hardware.py --root R --backend ibm_marrakesh --tag ibm_marrakesh_20260929 plan
    python scripts/run_hardware.py --root R ... submit --stage 1            # dry run
    python scripts/run_hardware.py --root R ... submit --stage 1 --submit   # real QPU jobs
    python scripts/run_hardware.py --root R ... fetch --stage 1             # re-run until 0 pending
    python scripts/run_hardware.py --root R ... prepare-stage2
    python scripts/run_hardware.py --root R ... submit --stage 2 --submit
    python scripts/run_hardware.py --root R ... fetch --stage 2
    python scripts/run_hardware.py --root R ... analyze
"""
import argparse
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

from qtcert.config import SuiteConfig
from qtcert.experiments import Suite


def _service(instance):
    from qtcert.hardware import load_token
    try:
        from qiskit_ibm_runtime import IBMQuantumComputeService as QuantumService
    except ImportError:
        from qiskit_ibm_runtime import QiskitRuntimeService as QuantumService
    return QuantumService(channel="ibm_quantum_platform", token=load_token(), instance=instance)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True, help="results directory of the simulation suite")
    ap.add_argument("--backend", default="ibm_marrakesh")
    ap.add_argument("--tag", default=None, help="run tag; reuse it to resume an existing run")
    ap.add_argument("--instance", default=None)
    ap.add_argument("--local-fake", action="store_true",
                    help="use the qiskit-ibm-runtime fake backend of the same name (no account needed)")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("backends", help="list operational backends and queue lengths (read-only)")
    sub.add_parser("plan", help="stage-1 plan: anchors + clean points (no job submitted)")
    p = sub.add_parser("submit")
    p.add_argument("--stage", type=int, choices=(1, 2), required=True)
    p.add_argument("--submit", action="store_true", help="actually submit QPU jobs (default: dry run)")
    p = sub.add_parser("fetch")
    p.add_argument("--stage", type=int, choices=(1, 2), required=True)
    sub.add_parser("prepare-stage2", help="hardware-derived certificates and stage-2 PGD stress plan")
    sub.add_parser("analyze", help="final hardware analysis, tables and figures")
    a = ap.parse_args()

    if a.cmd == "backends":
        for b in _service(a.instance).backends(operational=True, simulator=False):
            print(f"{b.name:20s} qubits={b.num_qubits:4d} pending_jobs={b.status().pending_jobs}")
        return

    from qtcert.hardware import HardwareRun
    suite = Suite(SuiteConfig(root=a.root))
    hw = HardwareRun(suite, a.backend, tag=a.tag, local_fake=a.local_fake, instance=a.instance)
    print("run tag:", hw.tag, "| hardware dir:", hw.store.path(*hw.dir))
    if a.cmd == "plan":
        plan = hw.plan()
        print(plan.groupby(["task", "seed", "role"]).size().unstack(fill_value=0))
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
        print(query_cp.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
