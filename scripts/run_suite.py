"""Command-line entry point (the notebooks call the same functions).

  python run_suite.py --root /path/to/results                 # full suite + analysis
  python run_suite.py --root /tmp/smoke --smoke               # minutes-scale check
  python run_suite.py --root ... --experiments E1,E2 --no-analysis
"""
import argparse
import warnings

warnings.filterwarnings("ignore", category=DeprecationWarning)

from qtcert.analysis import Analysis
from qtcert.config import SuiteConfig, smoke_config
from qtcert.experiments import Suite

ALL = "E0,E1,E2,E3,E4,E5,E6,E9"

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--experiments", default=ALL)
    ap.add_argument("--no-analysis", action="store_true")
    ap.add_argument("--strict", action="store_true", help="stop at the first error")
    a = ap.parse_args()
    cfg = smoke_config(a.root) if a.smoke else SuiteConfig(root=a.root)
    suite = Suite(cfg)
    suite.run(tuple(a.experiments.split(",")), strict=a.strict)
    if not a.no_analysis:
        Analysis(suite).run()
