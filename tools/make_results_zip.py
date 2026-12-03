#!/usr/bin/env python3
"""Đóng gói kết quả R2 (nhẹ, để gửi) thành một file zip.

Gồm: analysis/ (CSV, REPORT_R2.md, analysis/paper/ nếu có), checks/ (CP0-CP2, profile, epsilon B3),
runs/ (file đánh giá + lịch sử huấn luyện của mọi lượt, jobs_registry.json) và README tùy chọn.
Không gồm: checkpoint .pt, predictions_snr_*.csv, energy.npz, split_manifest.json, log.

  python tools/make_results_zip.py --out-root /home/sudo_user/kiennt/deepsc/runs/r2 \
      --out R2_results.zip [--readme README.md] [--extra file1 file2]
"""
from __future__ import annotations

import argparse
import os
import zipfile

KEEP = {"evaluation.json", "evaluation_config.json", "r2_report.json", "job_meta.json", "evaluation.csv",
        "validation_evaluation.csv", "train_history.csv", "training_status.json", "run_config.json",
        "cp2_method_check.json", "r2_report_train.json", "slim.json", "R2_DONE.json", "calibration.json"}
CHECKS = [("cp0/probe.json", "cp0_probe.json"), ("cp1/cp1_checks.json", "cp1_checks.json"),
          ("cp2/cp2_summary.json", "cp2_summary.json"), ("tier3/profile/complexity_r2.json", "complexity_r2.json"),
          ("tier3/profile/complexity_r2.csv", "complexity_r2.csv"),
          ("tier3/profile/flop_matched_candidates.csv", "flop_matched_candidates.csv"),
          ("tier3/profile_paper/complexity_paper.json", "complexity_paper.json"),
          ("tier3/profile_paper/complexity_paper.csv", "complexity_paper.csv"),
          ("tier2/at_eps_selection.json", "at_eps_selection.json")]
STAGES = ("cp1", "tier0", "tier0csi", "tier3", "tier1", "tier2", "tier4")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-root", required=True, help="out_root trong paths.json, ví dụ .../runs/r2")
    ap.add_argument("--out", required=True, help="file zip đầu ra")
    ap.add_argument("--top", default="SCPC_DeepSC_R2_results", help="thư mục gốc bên trong zip")
    ap.add_argument("--readme", default=None, help="README đặt ở gốc zip")
    ap.add_argument("--extra", nargs="*", default=[], help="file thêm vào gốc zip (ví dụ .diff)")
    a = ap.parse_args()
    R, top, n, missing = a.out_root, a.top, 0, []
    with zipfile.ZipFile(a.out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        def add(src, arc):
            nonlocal n
            if os.path.isfile(src):
                z.write(src, f"{top}/{arc}")
                n += 1
            else:
                missing.append(src)
        if a.readme:
            add(a.readme, os.path.basename(a.readme))
        for f in a.extra:
            add(f, os.path.basename(f))
        for d, _, fs in os.walk(os.path.join(R, "analysis")):
            for f in sorted(fs):
                p = os.path.join(d, f)
                add(p, os.path.relpath(p, R))
        for src, dst in CHECKS:
            add(os.path.join(R, src), f"checks/{dst}")
        add(os.path.join(R, "jobs_registry.json"), "runs/jobs_registry.json")
        for st in STAGES:
            for d, _, fs in os.walk(os.path.join(R, st)):
                for f in sorted(fs):
                    if f in KEEP:
                        p = os.path.join(d, f)
                        add(p, f"runs/{os.path.relpath(p, R)}")
    with zipfile.ZipFile(a.out) as z:
        bad = z.testzip()
    print(f"{a.out}: {n} files, {os.path.getsize(a.out) / 1e6:.1f} MB, testzip={'OK' if bad is None else bad}")
    if missing:
        print("không có (bỏ qua):", *missing, sep="\n  ")
    return 0 if bad is None else 1


if __name__ == "__main__":
    raise SystemExit(main())
