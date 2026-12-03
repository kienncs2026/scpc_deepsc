#!/usr/bin/env python3
"""Run one legacy full-SCPC script with R2 run-time overrides.

Usage
  python r2/run_legacy.py --legacy-root L --script scripts/reviewer_revision/evaluate_revision.py \
      --overrides '{"tau": 0.0}' --report out/r2_report.json -- <arguments of the legacy script>

The legacy root is placed first on sys.path and used as the working directory, so
the legacy modules (reviewer_revision, models) are the ones imported. The R2 code
root is appended after it only to make the ``r2`` package importable.
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import sys

R2_CODE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    if "--" not in sys.argv:
        raise SystemExit("separate the legacy script arguments with --")
    cut = sys.argv.index("--")
    own, rest = sys.argv[1:cut], sys.argv[cut + 1:]
    ap = argparse.ArgumentParser()
    ap.add_argument("--legacy-root", required=True)
    ap.add_argument("--script", required=True)
    ap.add_argument("--overrides", default="{}")
    ap.add_argument("--report", default="")
    a = ap.parse_args(own)
    legacy = os.path.abspath(a.legacy_root)
    json.loads(a.overrides)  # validate early
    os.environ["R2_OVERRIDES"] = a.overrides
    os.environ["R2_REPORT"] = os.path.abspath(a.report) if a.report else ""
    sys.path[:] = [legacy] + [p for p in sys.path if os.path.abspath(p or ".") not in (legacy, R2_CODE_ROOT)] + [R2_CODE_ROOT]
    # make sure no v6 copy of the shared package names is already imported
    for name in list(sys.modules):
        if name.split(".")[0] in ("reviewer_revision", "models", "scripts"):
            del sys.modules[name]
    os.chdir(legacy)
    from r2 import legacy_patch
    legacy_patch.REPORT["legacy_root"] = legacy
    legacy_patch.REPORT["script"] = a.script
    legacy_patch.REPORT["argv"] = rest
    legacy_patch.install()
    script = os.path.join(legacy, a.script)
    sys.argv = [script] + rest
    runpy.run_path(script, run_name="__main__")


if __name__ == "__main__":
    main()
