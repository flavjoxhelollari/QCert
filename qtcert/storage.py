"""Drive-safe storage: atomic writes, resumable units, run identity, and logging."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import time
from pathlib import Path

import pandas as pd

SUBDIRS = ("checkpoints", "cache", "raw", "summary", "stats", "figures", "logs", "hardware")


def _config_hash_dict(d: dict) -> str:
    """Hash scientific settings while allowing the storage/cache paths to move."""
    d = dict(d)
    d.pop("root", None)
    d.pop("data_cache", None)
    return hashlib.sha1(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:10]


class Store:
    def __init__(self, root: str):
        self.root = Path(root)
        for d in SUBDIRS:
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.log_path = self.root / "logs" / "suite.log"

    def path(self, *parts) -> Path:
        p = self.root.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    # ---- atomic writers -------------------------------------------------------
    def _atomic(self, path: Path, writer):
        tmp = path.with_name(path.name + ".tmp")
        writer(tmp)
        os.replace(tmp, path)

    def save_csv(self, df: pd.DataFrame, *parts) -> Path:
        p = self.path(*parts)
        self._atomic(p, lambda t: df.to_csv(t, index=False))
        return p

    def save_json(self, obj, *parts) -> Path:
        p = self.path(*parts)
        self._atomic(p, lambda t: t.write_text(json.dumps(obj, indent=2, default=str)))
        return p

    def load_csv(self, *parts) -> pd.DataFrame:
        return pd.read_csv(self.path(*parts))

    def load_json(self, *parts):
        return json.loads(self.path(*parts).read_text())

    def exists(self, *parts) -> bool:
        return self.root.joinpath(*parts).exists()

    def gather(self, subdir: str, pattern: str = "*.csv") -> pd.DataFrame:
        files = sorted((self.root / subdir).glob(pattern))
        if not files:
            return pd.DataFrame()
        return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)

    # ---- run identity / reproducibility --------------------------------------
    def assert_config_compatible(self, cfg):
        """Refuse to mix resumable outputs from scientifically different configs.

        `root` and `data_cache` are intentionally ignored because a run may be moved between
        Colab/Drive locations. All scientific/training/certification settings are protected.
        """
        p = self.root / "config.json"
        if not p.exists():
            return
        old = json.loads(p.read_text())
        old_hash = _config_hash_dict(old)
        new = json.loads(cfg.to_json())
        new_hash = _config_hash_dict(new)
        if old_hash != new_hash:
            raise RuntimeError(
                "RESULTS_DIR already contains outputs from a different scientific config "
                f"(existing={old_hash}, requested={new_hash}). Reuse would silently mix "
                "checkpoints/results. Choose a new RESULTS_DIR or restore the original config."
            )

    def write_artifact_index(self):
        """Write a checksum inventory for every persisted artifact in the run directory."""
        rows = []
        out = self.root / "artifact_index.csv"
        for p in sorted(self.root.rglob("*")):
            if not p.is_file() or p == out or p.name.endswith(".tmp"):
                continue
            h = hashlib.sha256()
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
            st = p.stat()
            rows.append(dict(path=str(p.relative_to(self.root)), bytes=st.st_size,
                             sha256=h.hexdigest(), modified=time.strftime(
                                 "%Y-%m-%d %H:%M:%S", time.localtime(st.st_mtime))))
        self.save_csv(pd.DataFrame(rows), "artifact_index.csv")
        return out

    # ---- bookkeeping ---------------------------------------------------------
    def log(self, msg: str, echo: bool = True):
        line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
        with open(self.log_path, "a") as f:
            f.write(line + "\n")
        if echo:
            print(line, flush=True)

    def write_manifest(self, cfg, extra: dict | None = None):
        self.assert_config_compatible(cfg)
        import numpy, scipy, sklearn, torch
        info = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), config_hash=cfg.hash(),
                    python=platform.python_version(), torch=torch.__version__,
                    numpy=numpy.__version__, scipy=scipy.__version__,
                    sklearn=sklearn.__version__, cuda=torch.cuda.is_available(),
                    gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None)
        try:
            import qiskit, qiskit_aer, qiskit_ibm_runtime
            info.update(qiskit=qiskit.__version__, qiskit_aer=qiskit_aer.__version__,
                        qiskit_ibm_runtime=qiskit_ibm_runtime.__version__)
        except Exception:
            pass
        if extra:
            info.update(extra)
        self.save_json(json.loads(cfg.to_json()), "config.json")
        with open(self.root / "logs" / "manifest.jsonl", "a") as f:
            f.write(json.dumps(info) + "\n")
        return info
