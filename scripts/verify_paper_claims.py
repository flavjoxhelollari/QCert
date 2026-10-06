"""Recompute the paper's IBM-hardware and attack-radius numbers from archived results (no QPU).

    python scripts/verify_paper_claims.py                 # table of claims, exit 1 on any mismatch
    python scripts/verify_paper_claims.py --sensitivity   # also print the appendix sensitivity table
"""
import argparse
import sys

from qtcert.paper_claims import all_claims, confidence_sensitivity, report, HW_TAG

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--sensitivity", action="store_true")
    a = ap.parse_args()
    claims = all_claims(a.results)
    print(report(claims))
    if a.sensitivity:
        print()
        print(confidence_sensitivity(f"{a.results}/{HW_TAG}").round(4).to_string(index=False))
    sys.exit(0 if all(c.ok for c in claims) else 1)
