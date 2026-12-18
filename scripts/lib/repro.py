"""Reproducibility helpers: config loading, seeding, per-stage provenance and table I/O."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]


def load_config(path: str | Path = ROOT / "config" / "run.yaml") -> dict:
    with open(path) as fh:
        cfg = yaml.safe_load(fh)
    cfg["_sha"] = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]
    return cfg


def p(rel: str | Path) -> Path:
    q = Path(rel)
    return q if q.is_absolute() else ROOT / q


def set_global_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
    except ImportError:
        pass


def md5(path: str | Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for b in iter(lambda: fh.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def _git_commit() -> str:
    try:
        return subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                                       stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "uncommitted"


def write_provenance(stage: str, cfg: dict, inputs: list, outputs: list, extra: dict | None = None) -> Path:
    out_dir = ROOT / "results" / stage
    out_dir.mkdir(parents=True, exist_ok=True)
    def _h(x):
        x = Path(x)
        return md5(x) if x.is_file() and x.stat().st_size < 2e9 else ("dir/large" if x.exists() else "missing")
    rec = {
        "stage": stage,
        "time_utc": datetime.now(timezone.utc).isoformat(),
        "seed": cfg.get("seed"),
        "config_sha": cfg.get("_sha"),
        "git_commit": _git_commit(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "inputs": {str(i): _h(i) for i in inputs},
        "outputs": {str(o): _h(o) for o in outputs},
    }
    try:
        import importlib.metadata as im
        rec["packages"] = {k: im.version(k) for k in
                           ["numpy", "pandas", "scipy", "scikit-learn", "torch", "lightgbm", "xgboost", "statsmodels"]
                           if _has(k)}
    except Exception:
        pass
    if extra:
        rec["extra"] = extra
    out = out_dir / "PROVENANCE.json"
    out.write_text(json.dumps(rec, indent=2, default=str))
    return out


def _has(k):
    import importlib.metadata as im
    try:
        im.version(k)
        return True
    except Exception:
        return False


def write_json(obj, path):
    path = p(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=_np_default))


def _np_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)
