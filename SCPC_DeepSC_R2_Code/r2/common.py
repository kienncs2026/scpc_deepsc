"""Shared helpers: paths, hashing, JSON/CSV I/O, idempotent subprocess runs."""
from __future__ import annotations

import csv
import datetime as _dt
import hashlib
import json
import os
import subprocess
import sys
from typing import Any, Iterable

R2_DIR = os.path.dirname(os.path.abspath(__file__))
CODE_ROOT = os.path.dirname(R2_DIR)
SNRS = [0, 5, 10, 15, 20]


def now() -> str:
    return _dt.datetime.now().isoformat(timespec="seconds")


def sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_json(path: str, default: Any = None) -> Any:
    if not os.path.isfile(path):
        return default
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def save_json(path: str, payload: Any) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, allow_nan=True, default=str)
    os.replace(tmp, path)


def write_csv(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields: list[str] = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields or ["empty"])
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def read_csv(path: str) -> list[dict]:
    if not os.path.isfile(path):
        return []
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def log(path: str, msg: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(f"[{now()}] {msg}\n")


def run(cmd: list[str], log_path: str, cwd: str | None = None, env: dict | None = None) -> int:
    """Run a command, append stdout/stderr to ``log_path`` and return its exit code."""
    os.makedirs(os.path.dirname(os.path.abspath(log_path)), exist_ok=True)
    full_env = {**os.environ, "PYTHONUTF8": "1", **(env or {})}
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"\n[{now()}] $ {' '.join(map(str, cmd))}\n")
        f.flush()
        return subprocess.call([str(c) for c in cmd], cwd=cwd, stdout=f, stderr=subprocess.STDOUT, env=full_env)


def python_exe() -> str:
    return os.environ.get("R2_PYTHON", sys.executable)


def load_paths(path: str | None = None) -> dict:
    """Read the user-edited path configuration (r2/paths.json by default)."""
    path = path or os.environ.get("R2_PATHS", os.path.join(R2_DIR, "paths.json"))
    cfg = load_json(path)
    if cfg is None:
        raise SystemExit(f"Missing path configuration {path}. Copy r2/paths.example.json to r2/paths.json and edit it.")
    for key in ("legacy_root", "data_root", "out_root"):
        if not cfg.get(key):
            raise SystemExit(f"paths.json: '{key}' is required")
    if not os.path.isabs(cfg["legacy_root"]):  # e.g. "legacy_full_scpc" = the verified copy shipped with this package
        cfg["legacy_root"] = os.path.join(CODE_ROOT, cfg["legacy_root"])
    cfg["_path"] = os.path.abspath(path)
    return cfg


def done_marker(out_dir: str) -> str:
    return os.path.join(out_dir, "R2_DONE.json")


def is_done(out_dir: str) -> bool:
    return os.path.isfile(done_marker(out_dir))


def mark_done(out_dir: str, payload: dict) -> None:
    save_json(done_marker(out_dir), {"finished": now(), **payload})


def flatten(items: Iterable[Iterable[Any]]) -> list[Any]:
    return [x for it in items for x in it]
