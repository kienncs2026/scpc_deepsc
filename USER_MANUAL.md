# SCPC-DeepSC R1 + R2: hướng dẫn chạy

Hướng dẫn chạy từ đầu: tải dataset Europarl, có checkpoint R1, chạy toàn bộ R2, đóng gói kết quả.

Có hai cách có checkpoint R1:
- **Cách A**: dùng checkpoint R1 có sẵn (mục 5A).
- **Cách B**: huấn luyện lại R1 từ đầu bằng `r1_repro/run_r1.py` (mục 5B).

## 1. Tổng quan

### 1.1. Nội dung thư mục `code/`

```
code/
├── USER_MANUAL.md              hướng dẫn này
├── requirements_r2.txt         phiên bản thư viện
├── SCPC_DeepSC_R2_Code/        mã R1 + R2
│   ├── run_R2.sh               lệnh chạy các stage R2
│   ├── legacy_full_scpc/       mã legacy SCPC (không sửa; SHA-256 kiểm ở cp0)
│   ├── r1_repro/run_r1.py      huấn luyện lại checkpoint R1 (mục 5B)
│   ├── r2/                     runner, phần mở rộng, thống kê, bảng
│   │   ├── paths.json          cấu hình đường dẫn
│   │   ├── paths.server01.json bản sao paths.json của server01
│   │   └── paths.example.json  mẫu
│   ├── tests/                  unit test
│   └── scripts/, models/, reviewer_revision/, receiver_correction/   mã phụ trợ
├── tools/
│   ├── setup_env.sh            tạo venv + torch CUDA 12.6
│   ├── prepare_europarl.sh     tải + giải nén + tiền xử lý Europarl
│   ├── preprocess_text.py      script tiền xử lý Europarl
│   ├── collect_r1_inputs.py    gom checkpoint R1 có sẵn thành một file zip (cách A)
│   ├── set_cpu_limit.sh        giới hạn số nhân CPU của job đang chạy
│   └── make_results_zip.py     đóng gói kết quả
└── deepsc_original/            mã DeepSC gốc
```

### 1.2. Luồng công việc

```
Europarl v7 ──► preprocess ──► data/europarl/*.pkl
                                     │
             ┌───────────────────────┴───────────────────────┐
   Cách A: checkpoint R1 có sẵn                 Cách B: R1 từ đầu (r1_repro/run_r1.py)
   collect_r1_inputs → r1_inputs/               baseline → e2 → e3a → e3b → lock → summary
             └───────────────────────┬───────────────────────┘
                                     ▼
   R2: cp0 → cp1 → cp2 → tier0 → analyze → tier0csi → tier3 → tier1 → tier2 (×2) → analyze
       → paper (lần 1) → tier4 --with-awgn → paper (lần 2) → make_results_zip
```

### 1.3. Thời gian trên Quadro GV100

| Bước | Thời gian | Ghi chú |
|---|---|---|
| Cài môi trường | khoảng 10 phút | tải torch khoảng 3 GB |
| Tải và tiền xử lý Europarl | khoảng 10 phút | |
| R1 từ đầu (chỉ cách B) | khoảng 51 giờ | 54 lượt train |
| cp0 | dưới 1 phút | |
| cp1 | khoảng 21 phút | 8 lượt đánh giá |
| cp2 | khoảng 4 phút | 5 lượt train 1 epoch |
| tier0 | khoảng 5 giờ | 125 lượt đánh giá |
| tier0csi | khoảng 3,5 giờ | 165 lượt đánh giá |
| tier3 | khoảng 45 phút | profile + 60 lượt đánh giá |
| tier1 | khoảng 66 giờ | 85 lượt train 80 epoch |
| tier2 (2 lần) | khoảng 13 giờ | 3 + 10 lượt train |
| paper (lần 1) | khoảng 21 phút | |
| tier4 --with-awgn | khoảng 31 giờ | 35 lượt train |
| paper (lần 2) | khoảng 26 phút | |
| **Tổng R2** | **khoảng 5 ngày GPU** | cách B thêm khoảng 2 ngày |

## 2. Yêu cầu hệ thống

| Mục | Yêu cầu |
|---|---|
| Hệ điều hành | Linux (Ubuntu 22.04) |
| GPU | NVIDIA, khoảng 30 GB VRAM (lượt đánh giá CSI `p1` dùng khoảng 29 GB) |
| Driver | 580.159 (CUDA 13.0) |
| Python | 3.10 |
| RAM | 32 GB trở lên |
| Ổ đĩa | còn trống khoảng 40 GB: checkpoint R1 5,4 GB, Europarl 0,4 GB (+1,5 GB file tgz), kết quả R2 khoảng 16 GB; cách B thêm khoảng 5 GB |

GPU Volta (Quadro GV100, V100, sm_70) phải dùng torch 2.8.0 bản CUDA 12.6. torch từ 2.9 trở lên (cu128, cu130) không còn
kernel sm_70 và báo lỗi `no kernel image is available for execution on the device`.

## 3. Cài môi trường

```bash
cd /home/sudo_user/kiennt/deepsc/code
bash tools/setup_env.sh /home/sudo_user/kiennt/deepsc/.venv
export R2_PYTHON=/home/sudo_user/kiennt/deepsc/.venv/bin/python
```

Kết quả đúng: `torch 2.8.0+cu126 cuda 12.6 available True`, có `sm_70` trong danh sách arch, `matmul on GPU OK: True`.
Các mục sau giả định đã `export R2_PYTHON=...`.

## 4. Dataset Europarl

### 4.1. Tải và tiền xử lý

```bash
cd /home/sudo_user/kiennt/deepsc/code
bash tools/prepare_europarl.sh /home/sudo_user/kiennt/deepsc/data "$R2_PYTHON"
```

Script:
1. Tải `http://www.statmt.org/europarl/v7/europarl.tgz` (1,5 GB) vào `data/`.
2. Chỉ giải nén phần tiếng Anh `txt/en` vào `data/europarl/txt/en` (363 MB).
3. Chạy `tools/preprocess_text.py`: chuẩn hóa, giữ câu 5–29 từ, bỏ câu trùng, tạo vocab, chia 90/10.

Kết quả đúng:

```
data/europarl/train_data.pkl   66 125 câu
data/europarl/test_data.pkl     7 347 câu
data/europarl/vocab.json       22 234 token (<PAD>=0, <START>=1, <END>=2, <UNK>=3), câu dài nhất 31 token
```

### 4.2. Dataset dùng với checkpoint R1 có sẵn (cách A)

Script chia train/test theo thứ tự file của `os.listdir`, thứ tự này khác nhau giữa các máy. Bản tự tạo có vocab giống
bản R1 nhưng thứ tự câu khác, nên CP1 không đạt khi dùng checkpoint R1 có sẵn. Với cách A, chép 3 file pkl của R1
(thư mục `data_r1/europarl/` trong `r1_inputs_for_R2.zip`) vào `data/europarl/` rồi kiểm tra SHA-256:

```
f1947745c58b9c0fee16651e17f04e4b86384eeba92e5fd966e0cd75c3291bbd  train_data.pkl
bd86abfae9fc29e3b9c4235d632c91894ba573e50cbc3ee747ace33309bf8074  test_data.pkl
559ba30437959c33e30ec3cf63d6c66ca31f6454453c2e64220a4e45f8612b8b  vocab.json
```

```bash
cd /home/sudo_user/kiennt/deepsc/data/europarl && sha256sum train_data.pkl test_data.pkl vocab.json
```

Với cách B, dùng bản nào cũng được.

## 5. Checkpoint R1

R2 cần 35 checkpoint R1:

| Nhóm | Điều kiện nhận dạng | Số run |
|---|---|---|
| Full SCPC | `method=scpc_full`, alpha 0,4, lambda_protection 0, τ 0,6 | Rayleigh 5 + AWGN 5 (seed 42–46) |
| DeepSC 16,84M | `method=baseline`, d_model 192 | Rayleigh 5 |
| DeepSC 13,47M | `method=baseline`, d_model 160 | Rayleigh 5 |
| DeepSC 10,58M | file `.pt` có SHA-256 nằm trong `input_lock.json` | Rayleigh 5 + AWGN 5 |

Kèm theo: `input_lock.json` (khóa `baseline_checkpoints_sha256`).

### 5A. Cách A: dùng checkpoint R1 có sẵn

Trên máy giữ checkpoint R1 (mặc định `/srv/scpc_r1/r1_inputs`), chạy bằng python có torch:

```bash
python3 collect_r1_inputs.py --dry-run                     # mỗi nhóm phải báo [OK ]
python3 collect_r1_inputs.py --out r1_inputs_for_R2.zip    # khoảng 5,7 GB
```

Tùy chọn khi dữ liệu nằm chỗ khác: `--root`, `--extra-root`, `--input-lock`, `--data-root`. Script chỉ chép `best_model.pt`,
`run_config.json`, `calibration.json` của các run cần, không sửa checkpoint, và ghi `MANIFEST.json` có SHA-256 từng file.

Trên máy chạy R2:

```bash
cd /home/sudo_user/kiennt/deepsc
unzip r1_inputs_for_R2.zip              # tạo r1_inputs/ và data_r1/
cp data_r1/europarl/* data/europarl/    # mục 4.2
```

Sau đó cấu hình `paths.json` (mục 6) và chạy R2 (mục 7).

### 5B. Cách B: huấn luyện lại R1 từ đầu

`SCPC_DeepSC_R2_Code/r1_repro/run_r1.py` huấn luyện bằng mã legacy (`train_revision.py` → `calibrate_confidence.py` →
`evaluate_revision.py`) với siêu tham số:

| Siêu tham số | Giá trị |
|---|---|
| Chung | batch 128, 80 epoch, lr 1e-4, weight decay 5e-4, λ_correction 0,5, λ_gate 0,01, scale_min 0,5, τ 0,6, 8 pilot, 4 bit feedback, split seed 2026 |
| Họ DeepSC | alpha 0,2, λ_prot 0,01 |
| Full SCPC | alpha và λ_prot theo lưới E3; cấu hình dùng cho R2: α = 0,4, λ_prot = 0 |
| Đánh giá | seed 20260, batch 128, SNR {0, 5, 10, 15, 20} dB, tập validation và test |

#### 5B.1. Các stage

| Stage | Nội dung | Số lượt | Thời gian | Thư mục kết quả |
|---|---|---|---|---|
| `baseline` | DeepSC 10,58M (L4, d128, dff512), Rayleigh + AWGN, seed 42–46 | 10 | khoảng 6,5 giờ | `reviewer_revision_final/baseline_<kênh>_seed<k>/` |
| `e2` | DeepSC Rayleigh seed 42–46: 13,47M (L4, d160, dff512) và 16,84M (L4, d192, dff640) | 10 | khoảng 6,5 giờ | `e2_param_matched_v2/…`, `r1_finish/e2_param_matched_16p75M/…` |
| `e3a` | Full SCPC, seed 42, Rayleigh, α ∈ {0,1; 0,2; 0,3; 0,4; 0,5} × λ_prot ∈ {0; 0,005; 0,01; 0,02; 0,05} | 25 | khoảng 27,5 giờ | `r1_finish/e3_full_scpc/a<α>_lp<λ>_seed42/` |
| `e3b` | Full SCPC α 0,4, λ 0: Rayleigh seed 43–46, AWGN seed 42–46 | 9 | khoảng 10,5 giờ | `r1_finish/e3_stageB/a0.4_lp0_<kênh>_seed<k>/` |
| `lock` | `input_lock.json`: SHA-256 dataset, vocab, 10 checkpoint DeepSC 10,58M, split, mã legacy | | vài giây | `input_lock.json` |
| `summary` | `family_em.csv`, `paired_em.csv`, `e3_sweep_seed42.csv`, `r1_reference.json` | | vài giây | `r1_summary/` |

Mỗi lượt có `train/` (checkpoint, `calibration.json`, lịch sử), `validation_eval/`, `test_eval/`, `run_config.json`,
`training_status.json`.

#### 5B.2. Lệnh chạy

```bash
cd /home/sudo_user/kiennt/deepsc/code/SCPC_DeepSC_R2_Code
export R2_PYTHON=/home/sudo_user/kiennt/deepsc/.venv/bin/python
R1OUT=/home/sudo_user/kiennt/deepsc/r1_repro_runs

"$R2_PYTHON" r1_repro/run_r1.py --paths r2/paths.json --out-root $R1OUT --stage all --dry-run   # liệt kê 54 lượt
nohup setsid "$R2_PYTHON" r1_repro/run_r1.py --paths r2/paths.json --out-root $R1OUT --stage all \
  > $R1OUT.console 2>&1 < /dev/null &
```

Chạy từng stage: `--stage baseline`, `e2`, `e3a`, `e3b`, `lock`, `summary`. Bị ngắt thì chạy lại đúng lệnh.
Theo dõi: `grep -E "runs,|rc=" $R1OUT.console`. rc=4 là cờ phân kỳ, lượt vẫn được giữ.

Kiểm tra sau khi xong:
- `$R1OUT/input_lock.json` có đủ 10 khóa trong `baseline_checkpoints_sha256`.
- `$R1OUT/r1_summary/` có `family_em.csv`, `paired_em.csv`, `e3_sweep_seed42.csv`, `r1_reference.json`.

R2 chỉ nhận full SCPC α 0,4, λ_prot 0 (`r2/discover_checkpoints.py`).

#### 5B.3. Nối sang R2

```bash
cd /home/sudo_user/kiennt/deepsc/code/SCPC_DeepSC_R2_Code
cp r2/paths.json r2/paths.repro.json
# sửa "out_root" trong r2/paths.repro.json sang thư mục mới, ví dụ /home/sudo_user/kiennt/deepsc/runs/r2_repro
"$R2_PYTHON" r1_repro/run_r1.py --paths r2/paths.repro.json --out-root $R1OUT --stage summary \
  --write-r2-paths r2/paths.repro.json
export R2_PATHS=$PWD/r2/paths.repro.json      # run_R2.sh dùng file này thay cho r2/paths.json
bash run_R2.sh cp0
```

`--write-r2-paths` đặt `r1_runs_root`, `baseline_root`, `input_lock` trỏ vào `$R1OUT` và ghi `r1_reference` bằng EM test của
SCPC và DeepSC 10,58M seed 42 vừa huấn luyện, để CP1 so khớp. Sau đó chạy R2 từ mục 7.

## 6. Cấu hình `paths.json`

`SCPC_DeepSC_R2_Code/r2/paths.json` đang dùng cho server01 với cách A. Trên máy khác, sửa:

| Khóa | Giá trị trên server01 |
|---|---|
| `legacy_root` | `legacy_full_scpc` |
| `data_root` | `/home/sudo_user/kiennt/deepsc/data` |
| `r1_runs_root` | `/home/sudo_user/kiennt/deepsc/r1_inputs` |
| `extra_search_roots` | `[]` |
| `baseline_root` | `/home/sudo_user/kiennt/deepsc/r1_inputs` |
| `input_lock` | `/home/sudo_user/kiennt/deepsc/r1_inputs/input_lock.json` |
| `out_root` | `/home/sudo_user/kiennt/deepsc/runs/r2` |

Giữ nguyên `r1_reference` với cách A. Khối `checkpoints` do cp0 tự điền. Chạy lại vào thư mục mới: đổi `out_root`.

## 7. Chạy R2 từng bước

```bash
cd /home/sudo_user/kiennt/deepsc/code/SCPC_DeepSC_R2_Code
export R2_PYTHON=/home/sudo_user/kiennt/deepsc/.venv/bin/python
```

Mọi stage idempotent: bị ngắt thì chạy lại đúng lệnh, phần đã xong được bỏ qua, lượt train dở tự tiếp tục từ
`checkpoint_last.pt`. Stage dài nên chạy nền (mục 8.1).

| # | Lệnh | Đạt khi | Kết quả trong `out_root` |
|---|---|---|---|
| 0 | `"$R2_PYTHON" -m pytest -q tests/test_r2_stats.py tests/test_r2_patch.py` | 12 passed | |
| 1 | `bash run_R2.sh cp0` | `CP0-b PASS` và `CP0 PASS` | `cp0/probe.json` |
| 2 | `bash run_R2.sh cp1` | `"CP1": "PASS"` (7/7) | `cp1/cp1_checks.json` |
| 3 | `bash run_R2.sh cp2` | `CP2 PASS` | `cp2/cp2_summary.json` |
| 4 | `bash run_R2.sh tier0` | 125/125 job rc=0 | `tier0/`, `jobs_registry.json` |
| 5 | `bash run_R2.sh analyze` | có `decision_gates.json`; nếu G1 = G2 = G3 = False thì dừng | `analysis/` |
| 6 | `bash run_R2.sh tier0csi` | 165/165 job rc=0 | `tier0csi/` |
| 7 | `bash run_R2.sh tier3` | `CP_P1: PASS` | `tier3/profile/complexity_r2.json` |
| 8 | `bash run_R2.sh tier1` | 85 job rc ∈ {0, 4} | `tier1/` |
| 9 | `bash run_R2.sh tier2` | lần 1: chọn ε | `tier2/at_eps_selection.json` |
| 10 | `bash run_R2.sh tier2` | lần 2: 10 job rc ∈ {0, 4} | `tier2/B3_at_deepsc/` |
| 11 | `bash run_R2.sh analyze` | có `REPORT_R2.md` | `analysis/` |
| 12 | `bash run_R2.sh paper` | lần 1: `CP_P1: PASS`, đủ 10 dòng GPU | `tier3/profile_paper/` |
| 13 | `bash run_R2.sh tier4 --with-awgn` | 35 job rc ∈ {0, 4} | `tier4/` |
| 14 | `bash run_R2.sh paper` | lần 2: `CHECKS.json` có `primary_view: platform`, `missing_profiles: []`, `figures: OK` | `analysis/paper/` |
| 15 | đóng gói (mục 8.4) | `testzip=OK` | file zip |

- Gộp bước 0–5: `bash run_R2.sh all0`. Liệt kê job mà không chạy: thêm `--dry-run`. Chạy vài seed: `--seeds 42 43`.
- rc=4 là cờ phân kỳ (loss cuối cao hơn 10% mức tốt nhất); lượt vẫn được giữ và đánh giá bằng checkpoint epoch tốt nhất.
- Bước 12 chạy trước tier4 để đo độ trễ khi GPU rảnh; P1 chỉ chạy một lần, bước 14 chỉ làm mới P2–P5.

## 8. Vận hành

### 8.1. Chạy nền

```bash
cd /home/sudo_user/kiennt/deepsc/code/SCPC_DeepSC_R2_Code
export R2_PYTHON=/home/sudo_user/kiennt/deepsc/.venv/bin/python
nohup setsid bash -c 'bash run_R2.sh tier4 --with-awgn; bash run_R2.sh paper' \
  > /home/sudo_user/kiennt/deepsc/runs/r2/logs/chain_tier4.console 2>&1 < /dev/null &
```

Theo dõi:

```bash
L=/home/sudo_user/kiennt/deepsc/runs/r2/logs/chain_tier4.console
grep -E "stage|jobs," $L; grep -E "^\[[0-9]+/[0-9]+\]" $L | tail -5     # tiến độ
grep -E "^\[[0-9]+/[0-9]+\].* rc=[^04]" $L                             # lượt lỗi (phải rỗng)
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
```

Log từng stage: `out_root/logs/<stage>.log`. Log từng lượt train: `<thư mục lượt>/unit.log`.

### 8.2. Sau khi máy khởi động lại

```bash
nvidia-smi
"$R2_PYTHON" -c "import torch; print(torch.cuda.is_available())"
bash run_R2.sh <stage> --dry-run      # còn bao nhiêu job
bash run_R2.sh <stage>                # chạy tiếp
```

### 8.3. Dung lượng và CPU

- Thu gọn checkpoint (mặc định bật): sau mỗi lượt train xong, xóa `checkpoint_last.pt` và bỏ trạng thái optimizer khỏi
  `best_model.pt`; SHA gốc ghi trong `train/slim.json`. Biến môi trường: `R2_SLIM=delete` (xóa hẳn), `R2_SLIM=0` (giữ nguyên).
- Giới hạn CPU khi đang chạy, áp cho cả job con sinh sau:
  ```bash
  bash /home/sudo_user/kiennt/deepsc/code/tools/set_cpu_limit.sh 0-15     # 16 nhân
  bash /home/sudo_user/kiennt/deepsc/code/tools/set_cpu_limit.sh 0-111    # bỏ giới hạn
  ```
- Chỉ chạy một chuỗi R2 mỗi lúc; chạy song song dễ hết bộ nhớ GPU.

### 8.4. Đóng gói kết quả

```bash
cd /home/sudo_user/kiennt/deepsc/code
"$R2_PYTHON" tools/make_results_zip.py \
  --out-root /home/sudo_user/kiennt/deepsc/runs/r2 \
  --out /home/sudo_user/kiennt/deepsc/R2_results.zip
```

Thêm `--readme <file>` để đặt một README ở gốc zip. Zip gồm `analysis/` (CSV, `REPORT_R2.md`, `analysis/paper/`), `checks/`
(CP0–CP2, profile, ε của B3), và file đánh giá cùng lịch sử train của mọi lượt. Không gồm checkpoint, `predictions_snr_*.csv`,
`energy.npz`, log.

## 9. Xử lý sự cố

| Triệu chứng | Cách xử lý |
|---|---|
| `no kernel image is available for execution on the device` | Cài lại torch 2.8.0 từ index cu126 (mục 3). |
| `ModuleNotFoundError: No module named 'w3lib'` | `"$R2_PYTHON" -m pip install w3lib` |
| pytest báo `AttributeError: 'NoneType' object has no attribute '__dict__'` | Dùng `tests/test_r2_patch.py` trong thư mục này. |
| `CP0-b FAIL missing [...]` | Thiếu checkpoint R1 hoặc sai đường dẫn trong `paths.json`. Cách A: `collect_r1_inputs.py --dry-run`. Cách B: `run_r1.py --stage all --dry-run`, chạy `lock`. |
| CP1 c1a/c1b FAIL | Cách A: dataset không phải bản R1 (mục 4.2). Cách B: chưa chạy `summary --write-r2-paths` (mục 5B.3). |
| CP1 c1d FAIL khi thử với `--epochs 1` | Mô hình 1 epoch kích hoạt corrector 100% ở τ = 0,6. Với 80 epoch thì đạt. |
| `CUDA out of memory` | Có job khác dùng GPU; chỉ chạy một chuỗi mỗi lúc. |
| `... has not passed ... set R2_FORCE=1` | Stage trước chưa đạt; sửa nguyên nhân rồi chạy lại. |
| Một lượt train rc=1 | Xem `<thư mục lượt>/unit.log`, sửa nguyên nhân, chạy lại cùng lệnh. |
| `paper` báo `B3.verdict: unresolved` | Chưa chạy tier4. |
