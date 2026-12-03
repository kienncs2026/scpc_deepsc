#!/usr/bin/env python3
"""Gom ĐÚNG các file R1 mà gói R2 cần (không chép cả thư mục nặng) thành một file zip.

Chạy trên máy đang giữ dữ liệu R1 (python có torch, chỉ cần khi run thiếu run_config.json):

    python3 collect_r1_inputs.py --dry-run                       # liệt kê, kiểm tra đủ chưa
    python3 collect_r1_inputs.py --out r1_inputs_for_R2.zip      # tạo zip

Mặc định quét toàn bộ --root /srv/scpc_r1/r1_inputs (không phụ thuộc tên thư mục con).
Lọc giống r2/discover_checkpoints.py:
  scpc      best_model.pt có method=scpc_full, alpha=0.4, lambda_protection=0  (+ calibration.json, run_config.json)
  pm16      best_model.pt có method=baseline, d_model=192                       (DeepSC 16,84M)
  pm13      best_model.pt có method=baseline, d_model=160                       (DeepSC 13,47M)
  baseline  file .pt có SHA-256 nằm trong input_lock.json -> baseline_checkpoints_sha256 (DeepSC 10,58M)
Không sửa/strip checkpoint (R2 nhận dạng baseline bằng SHA-256).

Trong zip:
  r1_inputs/<đường dẫn tương đối so với --root>       checkpoint, calibration.json, run_config.json
  r1_inputs/input_lock.json                           bản sao input_lock.json (vị trí cố định cho paths.json)
  data_r1/europarl/{train_data.pkl,test_data.pkl,vocab.json}   nếu tìm thấy dưới --root hoặc --data-root
  references/official_eval_baseline_seed42.json       nếu tìm thấy
  MANIFEST.json                                       sha256, kích thước, family/channel/seed từng file
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import zipfile

DEFAULT_ROOT = "/srv/scpc_r1/r1_inputs"
EXPECTED = {"scpc": {"Rayleigh": 5, "AWGN": 5}, "pm16": {"Rayleigh": 5}, "pm13": {"Rayleigh": 5},
            "baseline": {"Rayleigh": 5, "AWGN": 5}}


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_json(p):
    try:
        with open(p, encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return {}


def describe(ck):
    """(method, model_config, training_config, channel, seed, run_dir) from run_config.json or the checkpoint."""
    train_dir = os.path.dirname(ck)
    run_dir = os.path.dirname(train_dir) if os.path.basename(train_dir) == "train" else train_dir
    rc = load_json(os.path.join(run_dir, "run_config.json")) or load_json(os.path.join(train_dir, "run_config.json"))
    args = rc.get("adapter_args") or rc.get("args") or {}
    leg = rc.get("legacy_run_config") or (rc if "model_config" in rc else {})
    if not leg.get("model_config"):
        import torch
        pay = torch.load(ck, map_location="cpu", weights_only=False)
        leg = {k: pay.get(k) for k in ("method", "model_config", "channel_config", "training_config")}
    method = leg.get("method") or rc.get("method") or ""
    mc, tc = leg.get("model_config") or {}, leg.get("training_config") or {}
    ch = args.get("channel") or (leg.get("channel_config") or {}).get("channel") or "Rayleigh"
    seed = str(args.get("seed") or tc.get("seed") or "")
    return method, mc, tc, ch, seed, run_dir


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=DEFAULT_ROOT, help="thư mục chứa toàn bộ kết quả R1")
    ap.add_argument("--extra-root", nargs="*", default=[], help="thư mục khác cũng cần quét (nếu có)")
    ap.add_argument("--input-lock", default=None, help="mặc định: tự tìm input_lock.json dưới các root")
    ap.add_argument("--data-root", default=None, help="thư mục chứa europarl/*.pkl nếu không nằm dưới --root")
    ap.add_argument("--out", default="r1_inputs_for_R2.zip")
    ap.add_argument("--dry-run", action="store_true", help="chỉ liệt kê, không tạo zip")
    a = ap.parse_args()

    roots = [os.path.abspath(r) for r in [a.root] + a.extra_root]
    for r in roots:
        if not os.path.isdir(r):
            sys.exit(f"Không thấy thư mục {r}. Dùng --root <đường dẫn đúng>.")
    walk = [(r, d, fs) for r in roots for d, _, fs in os.walk(r)]

    files = {}  # arcname -> (src, info)

    def add(src, arc, info):
        if src and os.path.isfile(src):
            files[arc.replace("\\", "/")] = (src, info)

    def arc_of(root, p):
        rel = os.path.relpath(p, root)
        return os.path.join("r1_inputs", rel) if root == roots[0] else os.path.join("r1_inputs", f"extra{roots.index(root)}", rel)

    # 1. scpc / pm16 / pm13 from best_model.pt
    found = {k: {} for k in EXPECTED}
    seen_ck = set()
    for root, d, fs in walk:
        if "best_model.pt" not in fs:
            continue
        ck = os.path.join(d, "best_model.pt")
        try:
            method, mc, tc, ch, seed, run_dir = describe(ck)
        except Exception as e:  # unreadable run: report and continue
            print(f"[WARN] bỏ qua {ck}: {e}")
            continue
        fam = None
        if method == "scpc_full" and abs(float(mc.get("alpha", -1)) - 0.4) < 1e-9 and abs(float(tc.get("lambda_protection", -1))) < 1e-12:
            fam = "scpc"
        elif method == "baseline" and int(mc.get("d_model", 0)) == 192:
            fam = "pm16"
        elif method == "baseline" and int(mc.get("d_model", 0)) == 160:
            fam = "pm13"
        if not fam:
            continue
        seen_ck.add(ck)
        found[fam].setdefault(ch, []).append(seed)
        info = {"family": fam, "channel": ch, "seed": seed}
        for p in (ck, os.path.join(d, "calibration.json"), os.path.join(d, "run_config.json"),
                  os.path.join(run_dir, "run_config.json")):
            add(p, arc_of(root, p), info)

    # 2. input_lock.json
    lock_path = a.input_lock
    if not lock_path:
        cands = [os.path.join(d, "input_lock.json") for _, d, fs in walk if "input_lock.json" in fs]
        cands.sort(key=lambda p: ("cp0_input_lock" not in p, len(p)))
        lock_path = cands[0] if cands else None
        if len(cands) > 1:
            print(f"[INFO] có {len(cands)} input_lock.json, dùng {lock_path} (đổi bằng --input-lock)")
    lock = load_json(lock_path) if lock_path else {}
    if lock:
        add(lock_path, "r1_inputs/input_lock.json", {"family": "input_lock"})
    else:
        print(f"[WARN] không tìm thấy / không đọc được input_lock.json ({lock_path})")

    # 3. baseline DeepSC 10.58M by SHA-256 from input_lock
    want = {v: k for k, v in (lock.get("baseline_checkpoints_sha256") or {}).items()}
    if want:
        pts = [(root, os.path.join(d, fn)) for root, d, fs in walk for fn in fs if fn.endswith(".pt")]
        print(f"[INFO] băm SHA-256 {len(pts)} file .pt để tìm baseline ...")
        for i, (root, p) in enumerate(pts, 1):
            h = sha256(p)
            if h in want:
                _, ch, s = want[h].split("_")  # baseline_<channel>_seed<k>
                s = s.replace("seed", "")
                if s not in found["baseline"].get(ch, []):
                    found["baseline"].setdefault(ch, []).append(s)
                    add(p, arc_of(root, p), {"family": "baseline", "channel": ch, "seed": s})
            if i % 20 == 0:
                print(f"       {i}/{len(pts)}")

    # 4. dataset + references
    data_dirs = [os.path.join(a.data_root, "europarl")] if a.data_root else []
    data_dirs += [d for _, d, fs in walk if os.path.basename(d) == "europarl" and "train_data.pkl" in fs]
    for dd in data_dirs:
        if all(os.path.isfile(os.path.join(dd, f)) for f in ("train_data.pkl", "test_data.pkl", "vocab.json")):
            for fn in ("train_data.pkl", "test_data.pkl", "vocab.json"):
                add(os.path.join(dd, fn), f"data_r1/europarl/{fn}", {"family": "dataset", "source_dir": dd})
            break
    for _, d, fs in walk:
        if "official_eval_baseline_seed42.json" in fs:
            add(os.path.join(d, "official_eval_baseline_seed42.json"), "references/official_eval_baseline_seed42.json",
                {"family": "reference"})
            break

    # report
    print("\nTìm thấy:")
    ok = True
    for fam, chs in EXPECTED.items():
        for ch, n in chs.items():
            seeds = sorted(set(found[fam].get(ch, [])))
            ok &= len(seeds) >= n
            print(f"  [{'OK ' if len(seeds) >= n else 'THIẾU'}] {fam:8s} {ch:8s} {len(seeds)}/{n} seed {seeds}")
    for fam, need in (("input_lock", 1), ("dataset", 3), ("reference", 0)):
        n = sum(1 for _, i in files.values() if i["family"] == fam)
        tag = "OK " if n >= max(need, 1) else ("THIẾU" if fam == "input_lock" else "nên có")
        ok &= n >= need or fam != "input_lock"
        print(f"  [{tag}] {fam:10s} {n} file")
    total = sum(os.path.getsize(s) for s, _ in files.values())
    print(f"\nTổng {len(files)} file, {total / 2**30:.2f} GB")
    if a.dry_run:
        for arc in sorted(files):
            print("  ", arc)
        return 0 if ok else 2

    manifest = {arc: {"source": src, "bytes": os.path.getsize(src), "sha256": sha256(src), **info}
                for arc, (src, info) in sorted(files.items())}
    with zipfile.ZipFile(a.out, "w", compression=zipfile.ZIP_STORED, allowZip64=True) as z:
        for arc, (src, _) in sorted(files.items()):
            z.write(src, arc)
        z.writestr("MANIFEST.json", json.dumps({"roots": roots, "input_lock": lock_path, "found": found, "files": manifest},
                                               indent=2, ensure_ascii=False))
    print(f"Đã ghi {os.path.abspath(a.out)}" + ("" if ok else "  (CÒN THIẾU, xem dòng THIẾU ở trên)"))
    return 0 if ok else 2


if __name__ == "__main__":
    sys.exit(main())
