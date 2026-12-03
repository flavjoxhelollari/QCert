"""Reconstruct A5/A6 and run the paper's corrected numerical verifier on archived data.

No training, device access, or replacement of historical results.
"""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import pandas as pd
import qcert_rev as R

REPO = Path(__file__).resolve().parents[2]
RUN_MAP = {"ibm_marrakesh_20260929": "marrakesh",
           "hw_ibm_fez": "fez", "hw_ibm_kingston_s0": "kingston"}
COLUMNS = {"global_vector": "r_vector", "global_margin": "r_margin",
           "local_vector": "r_vector_local", "local_margin": "r_margin_local"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive-root", type=Path, default=REPO / "results")
    p.add_argument("--output", type=Path, default=REPO / "results/reproduced/archived_audit")
    a = p.parse_args()
    root, out = a.archive_root.resolve(), a.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((REPO / "artifacts/manifest.json").read_text())
    for f in manifest["hardware"]["checkpoint_files"]:
        path = root / "checkpoints" / Path(f["path"]).name
        if hashlib.sha256(path.read_bytes()).hexdigest() != f["sha256"]:
            raise ValueError(f"Checkpoint checksum mismatch: {path}")
    paths = R.Paths(str(root), str(out))
    R.a5_hardware_certificates(paths)
    a5 = out / "A5_hardware_certificates_local.csv"
    df = pd.read_csv(a5)
    df = df.loc[~df.run.str.startswith("sim_")].copy()
    if len(df) != 280 or df.duplicated(["run","task","seed","point"]).any():
        raise ValueError("Expected exactly 280 distinct physical clean observations")
    df["processor"] = df.run.map(RUN_MAP)
    if df.processor.isna().any():
        raise ValueError("Unexpected hardware run")
    for row in manifest["table5"]:
        g = df.loc[(df.processor == row["processor"]) & (df.task == row["task"])]
        if len(g) != row["n"]:
            raise ValueError("Incorrect cohort size")
        for method, col in COLUMNS.items():
            val = (g[col] * g.correct).mean()
            if abs(val - row[method]) > .00005 + 1e-12:
                raise ValueError(f"Table 5 mismatch: {row['processor']} {row['task']} {method}: {val}")
    df.to_csv(a5, index=False)
    R.a6_confirmed_attack_brackets(paths)
    a6 = out / "A6_confirmed_attack_brackets_local.csv"
    bounds = pd.read_csv(a6)
    if len(bounds) != 2:
        raise ValueError("Expected two attack brackets")
    for task, values in {"mnist_3v8": (.0468,.1194,.9900),
                         "fashion_sn_ab": (.0616,.0656,.8044)}.items():
        g = bounds.loc[bounds.task == task]
        if len(g) != 1:
            raise ValueError("Missing bracket")
        for col, expected in zip(("lower_global","lower_local","attack_radius"), values):
            if abs(float(g.iloc[0][col])-expected) > .00005+1e-12:
                raise ValueError(f"Table 6 mismatch: {task} {col}")
    extras = REPO / "scripts/revision"
    for script, csv in (("verify_local_rigorous.py",a5),("verify_brackets.py",a6)):
        subprocess.run([sys.executable,str(extras/script),str(REPO),str(extras),str(root),str(csv)],
                       cwd=out,check=True)
    print("Archived Table 5 and Table 6 checks completed.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
