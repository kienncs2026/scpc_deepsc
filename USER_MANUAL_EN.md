# SCPC-DeepSC R1 + R2: run guide

A from-scratch guide: download the Europarl dataset, obtain the R1 checkpoints, run the full R2 pipeline, and package the results.

There are two ways to obtain the R1 checkpoints:
- **Option A**: use existing R1 checkpoints (section 5A).
- **Option B**: retrain R1 from scratch with `r1_repro/run_r1.py` (section 5B).

## 1. Overview

### 1.1. Contents of the `code/` directory

```
code/
├── USER_MANUAL.md              this guide (Vietnamese)
├── USER_MANUAL_EN.md           this guide (English)
├── requirements_r2.txt         library versions
├── SCPC_DeepSC_R2_Code/        R1 + R2 code
│   ├── run_R2.sh               command for running the R2 stages
│   ├── legacy_full_scpc/       legacy SCPC code (unmodified; SHA-256 checked in cp0)
│   ├── r1_repro/run_r1.py      retrains the R1 checkpoints (section 5B)
│   ├── r2/                     runner, extensions, statistics, tables
│   │   ├── paths.json          path configuration
│   │   ├── paths.server01.json copy of paths.json for server01
│   │   └── paths.example.json  template
│   ├── tests/                  unit tests
│   └── scripts/, models/, reviewer_revision/, receiver_correction/   supporting code
├── tools/
│   ├── setup_env.sh            creates the venv + torch CUDA 12.6
│   ├── prepare_europarl.sh     downloads + extracts + preprocesses Europarl
│   ├── preprocess_text.py      Europarl preprocessing script
│   ├── collect_r1_inputs.py    bundles existing R1 checkpoints into a single zip file (option A)
│   ├── set_cpu_limit.sh        limits the CPU cores used by a running job
│   └── make_results_zip.py     packages the results
└── deepsc_original/            original DeepSC code
```

### 1.2. Workflow

```
Europarl v7 ──► preprocess ──► data/europarl/*.pkl
                                     │
             ┌───────────────────────┴───────────────────────┐
   Option A: existing R1 checkpoints            Option B: R1 from scratch (r1_repro/run_r1.py)
   collect_r1_inputs → r1_inputs/               baseline → e2 → e3a → e3b → lock → summary
             └───────────────────────┬───────────────────────┘
                                     ▼
   R2: cp0 → cp1 → cp2 → tier0 → analyze → tier0csi → tier3 → tier1 → tier2 (×2) → analyze
       → paper (1st run) → tier4 --with-awgn → paper (2nd run) → make_results_zip
```

### 1.3. Run times on a Quadro GV100

| Step | Time | Notes |
|---|---|---|
| Environment setup | about 10 minutes | torch download is about 3 GB |
| Europarl download and preprocessing | about 10 minutes | |
| R1 from scratch (option B only) | about 51 hours | 54 training runs |
| cp0 | under 1 minute | |
| cp1 | about 21 minutes | 8 evaluation runs |
| cp2 | about 4 minutes | 5 training runs of 1 epoch |
| tier0 | about 5 hours | 125 evaluation runs |
| tier0csi | about 3.5 hours | 165 evaluation runs |
| tier3 | about 45 minutes | profiling + 60 evaluation runs |
| tier1 | about 66 hours | 85 training runs of 80 epochs |
| tier2 (2 runs) | about 13 hours | 3 + 10 training runs |
| paper (1st run) | about 21 minutes | |
| tier4 --with-awgn | about 31 hours | 35 training runs |
| paper (2nd run) | about 26 minutes | |
| **R2 total** | **about 5 GPU-days** | option B adds about 2 days |

## 2. System requirements

| Item | Requirement |
|---|---|
| Operating system | Linux (Ubuntu 22.04) |
| GPU | NVIDIA, about 30 GB VRAM (the CSI evaluation run `p1` uses about 29 GB) |
| Driver | 580.159 (CUDA 13.0) |
| Python | 3.10 |
| RAM | 32 GB or more |
| Disk | about 40 GB free: R1 checkpoints 5.4 GB, Europarl 0.4 GB (+1.5 GB tgz file), R2 results about 16 GB; option B needs about 5 GB more |

Volta GPUs (Quadro GV100, V100, sm_70) must use torch 2.8.0, CUDA 12.6 build. torch 2.9 and later (cu128, cu130) no longer
ship sm_70 kernels and fail with `no kernel image is available for execution on the device`.

## 3. Environment setup

```bash
cd /home/sudo_user/kiennt/deepsc/code
bash tools/setup_env.sh /home/sudo_user/kiennt/deepsc/.venv
export R2_PYTHON=/home/sudo_user/kiennt/deepsc/.venv/bin/python
```

Expected result: `torch 2.8.0+cu126 cuda 12.6 available True`, `sm_70` in the arch list, `matmul on GPU OK: True`.
The following sections assume `export R2_PYTHON=...` has been run.

## 4. Europarl dataset

### 4.1. Download and preprocessing

```bash
cd /home/sudo_user/kiennt/deepsc/code
bash tools/prepare_europarl.sh /home/sudo_user/kiennt/deepsc/data "$R2_PYTHON"
```

The script:
1. Downloads `http://www.statmt.org/europarl/v7/europarl.tgz` (1.5 GB) into `data/`.
2. Extracts only the English part `txt/en` into `data/europarl/txt/en` (363 MB).
3. Runs `tools/preprocess_text.py`: normalizes text, keeps sentences of 5–29 words, removes duplicates, builds the vocab, splits 90/10.

Expected result:

```
data/europarl/train_data.pkl   66,125 sentences
data/europarl/test_data.pkl     7,347 sentences
data/europarl/vocab.json       22,234 tokens (<PAD>=0, <START>=1, <END>=2, <UNK>=3), longest sentence 31 tokens
```

### 4.2. Dataset for use with existing R1 checkpoints (option A)

The script splits train/test following the file order returned by `os.listdir`, which differs between machines. A locally built
copy has the same vocab as the R1 copy but a different sentence order, so CP1 fails when used with existing R1 checkpoints. For
option A, copy the 3 R1 pkl files (directory `data_r1/europarl/` in `r1_inputs_for_R2.zip`) into `data/europarl/` and verify their SHA-256:

```
f1947745c58b9c0fee16651e17f04e4b86384eeba92e5fd966e0cd75c3291bbd  train_data.pkl
bd86abfae9fc29e3b9c4235d632c91894ba573e50cbc3ee747ace33309bf8074  test_data.pkl
559ba30437959c33e30ec3cf63d6c66ca31f6454453c2e64220a4e45f8612b8b  vocab.json
```

```bash
cd /home/sudo_user/kiennt/deepsc/data/europarl && sha256sum train_data.pkl test_data.pkl vocab.json
```

For option B, either copy works.

## 5. R1 checkpoints

R2 needs 35 R1 checkpoints:

| Group | Identification criteria | Runs |
|---|---|---|
| Full SCPC | `method=scpc_full`, alpha 0.4, lambda_protection 0, τ 0.6 | Rayleigh 5 + AWGN 5 (seeds 42–46) |
| DeepSC 16.84M | `method=baseline`, d_model 192 | Rayleigh 5 |
| DeepSC 13.47M | `method=baseline`, d_model 160 | Rayleigh 5 |
| DeepSC 10.58M | `.pt` file whose SHA-256 is listed in `input_lock.json` | Rayleigh 5 + AWGN 5 |

Also required: `input_lock.json` (key `baseline_checkpoints_sha256`).

### 5A. Option A: use existing R1 checkpoints

On the machine holding the R1 checkpoints (default `/srv/scpc_r1/r1_inputs`), run with a Python that has torch:

```bash
python3 collect_r1_inputs.py --dry-run                     # every group must report [OK ]
python3 collect_r1_inputs.py --out r1_inputs_for_R2.zip    # about 5.7 GB
```

Options for when the data lives elsewhere: `--root`, `--extra-root`, `--input-lock`, `--data-root`. The script copies only
`best_model.pt`, `run_config.json`, `calibration.json` of the required runs, does not modify checkpoints, and writes a
`MANIFEST.json` with the SHA-256 of each file.

On the machine running R2:

```bash
cd /home/sudo_user/kiennt/deepsc
unzip r1_inputs_for_R2.zip              # creates r1_inputs/ and data_r1/
cp data_r1/europarl/* data/europarl/    # section 4.2
```

Then configure `paths.json` (section 6) and run R2 (section 7).

### 5B. Option B: retrain R1 from scratch

`SCPC_DeepSC_R2_Code/r1_repro/run_r1.py` trains with the legacy code (`train_revision.py` → `calibrate_confidence.py` →
`evaluate_revision.py`) using these hyperparameters:

| Hyperparameter | Value |
|---|---|
| Common | batch 128, 80 epochs, lr 1e-4, weight decay 5e-4, λ_correction 0.5, λ_gate 0.01, scale_min 0.5, τ 0.6, 8 pilots, 4 feedback bits, split seed 2026 |
| DeepSC family | alpha 0.2, λ_prot 0.01 |
| Full SCPC | alpha and λ_prot from the E3 grid; configuration used by R2: α = 0.4, λ_prot = 0 |
| Evaluation | seed 20260, batch 128, SNR {0, 5, 10, 15, 20} dB, validation and test sets |

#### 5B.1. Stages

| Stage | Content | Runs | Time | Output directory |
|---|---|---|---|---|
| `baseline` | DeepSC 10.58M (L4, d128, dff512), Rayleigh + AWGN, seeds 42–46 | 10 | about 6.5 hours | `reviewer_revision_final/baseline_<channel>_seed<k>/` |
| `e2` | DeepSC Rayleigh seeds 42–46: 13.47M (L4, d160, dff512) and 16.84M (L4, d192, dff640) | 10 | about 6.5 hours | `e2_param_matched_v2/…`, `r1_finish/e2_param_matched_16p75M/…` |
| `e3a` | Full SCPC, seed 42, Rayleigh, α ∈ {0.1, 0.2, 0.3, 0.4, 0.5} × λ_prot ∈ {0, 0.005, 0.01, 0.02, 0.05} | 25 | about 27.5 hours | `r1_finish/e3_full_scpc/a<α>_lp<λ>_seed42/` |
| `e3b` | Full SCPC α 0.4, λ 0: Rayleigh seeds 43–46, AWGN seeds 42–46 | 9 | about 10.5 hours | `r1_finish/e3_stageB/a0.4_lp0_<channel>_seed<k>/` |
| `lock` | `input_lock.json`: SHA-256 of dataset, vocab, the 10 DeepSC 10.58M checkpoints, split, legacy code | | a few seconds | `input_lock.json` |
| `summary` | `family_em.csv`, `paired_em.csv`, `e3_sweep_seed42.csv`, `r1_reference.json` | | a few seconds | `r1_summary/` |

Each run contains `train/` (checkpoint, `calibration.json`, history), `validation_eval/`, `test_eval/`, `run_config.json`,
`training_status.json`.

#### 5B.2. Commands

```bash
cd /home/sudo_user/kiennt/deepsc/code/SCPC_DeepSC_R2_Code
export R2_PYTHON=/home/sudo_user/kiennt/deepsc/.venv/bin/python
R1OUT=/home/sudo_user/kiennt/deepsc/r1_repro_runs

"$R2_PYTHON" r1_repro/run_r1.py --paths r2/paths.json --out-root $R1OUT --stage all --dry-run   # lists 54 runs
nohup setsid "$R2_PYTHON" r1_repro/run_r1.py --paths r2/paths.json --out-root $R1OUT --stage all \
  > $R1OUT.console 2>&1 < /dev/null &
```

Run individual stages with `--stage baseline`, `e2`, `e3a`, `e3b`, `lock`, `summary`. If interrupted, rerun the exact same command.
Monitor with `grep -E "runs,|rc=" $R1OUT.console`. rc=4 is the divergence flag; the run is still kept.

Checks after completion:
- `$R1OUT/input_lock.json` has all 10 keys in `baseline_checkpoints_sha256`.
- `$R1OUT/r1_summary/` contains `family_em.csv`, `paired_em.csv`, `e3_sweep_seed42.csv`, `r1_reference.json`.

R2 only accepts full SCPC with α 0.4, λ_prot 0 (`r2/discover_checkpoints.py`).

#### 5B.3. Hand-off to R2

```bash
cd /home/sudo_user/kiennt/deepsc/code/SCPC_DeepSC_R2_Code
cp r2/paths.json r2/paths.repro.json
# change "out_root" in r2/paths.repro.json to a new directory, e.g. /home/sudo_user/kiennt/deepsc/runs/r2_repro
"$R2_PYTHON" r1_repro/run_r1.py --paths r2/paths.repro.json --out-root $R1OUT --stage summary \
  --write-r2-paths r2/paths.repro.json
export R2_PATHS=$PWD/r2/paths.repro.json      # run_R2.sh uses this file instead of r2/paths.json
bash run_R2.sh cp0
```

`--write-r2-paths` points `r1_runs_root`, `baseline_root`, `input_lock` at `$R1OUT` and writes `r1_reference` from the test EM of
the freshly trained SCPC and DeepSC 10.58M seed 42 runs, so CP1 compares against them. Then run R2 from section 7.

## 6. Configuring `paths.json`

`SCPC_DeepSC_R2_Code/r2/paths.json` is currently set up for server01 with option A. On another machine, edit:

| Key | Value on server01 |
|---|---|
| `legacy_root` | `legacy_full_scpc` |
| `data_root` | `/home/sudo_user/kiennt/deepsc/data` |
| `r1_runs_root` | `/home/sudo_user/kiennt/deepsc/r1_inputs` |
| `extra_search_roots` | `[]` |
| `baseline_root` | `/home/sudo_user/kiennt/deepsc/r1_inputs` |
| `input_lock` | `/home/sudo_user/kiennt/deepsc/r1_inputs/input_lock.json` |
| `out_root` | `/home/sudo_user/kiennt/deepsc/runs/r2` |

Keep `r1_reference` unchanged for option A. The `checkpoints` block is filled in automatically by cp0. To rerun into a new directory, change `out_root`.

## 7. Running R2 step by step

```bash
cd /home/sudo_user/kiennt/deepsc/code/SCPC_DeepSC_R2_Code
export R2_PYTHON=/home/sudo_user/kiennt/deepsc/.venv/bin/python
```

Every stage is idempotent: if interrupted, rerun the exact same command; completed work is skipped, and unfinished training runs
resume from `checkpoint_last.pt`. Long stages should run in the background (section 8.1).

| # | Command | Passes when | Output in `out_root` |
|---|---|---|---|
| 0 | `"$R2_PYTHON" -m pytest -q tests/test_r2_stats.py tests/test_r2_patch.py` | 12 passed | |
| 1 | `bash run_R2.sh cp0` | `CP0-b PASS` and `CP0 PASS` | `cp0/probe.json` |
| 2 | `bash run_R2.sh cp1` | `"CP1": "PASS"` (7/7) | `cp1/cp1_checks.json` |
| 3 | `bash run_R2.sh cp2` | `CP2 PASS` | `cp2/cp2_summary.json` |
| 4 | `bash run_R2.sh tier0` | 125/125 jobs rc=0 | `tier0/`, `jobs_registry.json` |
| 5 | `bash run_R2.sh analyze` | `decision_gates.json` exists; if G1 = G2 = G3 = False, stop | `analysis/` |
| 6 | `bash run_R2.sh tier0csi` | 165/165 jobs rc=0 | `tier0csi/` |
| 7 | `bash run_R2.sh tier3` | `CP_P1: PASS` | `tier3/profile/complexity_r2.json` |
| 8 | `bash run_R2.sh tier1` | 85 jobs rc ∈ {0, 4} | `tier1/` |
| 9 | `bash run_R2.sh tier2` | 1st run: selects ε | `tier2/at_eps_selection.json` |
| 10 | `bash run_R2.sh tier2` | 2nd run: 10 jobs rc ∈ {0, 4} | `tier2/B3_at_deepsc/` |
| 11 | `bash run_R2.sh analyze` | `REPORT_R2.md` exists | `analysis/` |
| 12 | `bash run_R2.sh paper` | 1st run: `CP_P1: PASS`, all 10 GPU rows present | `tier3/profile_paper/` |
| 13 | `bash run_R2.sh tier4 --with-awgn` | 35 jobs rc ∈ {0, 4} | `tier4/` |
| 14 | `bash run_R2.sh paper` | 2nd run: `CHECKS.json` has `primary_view: platform`, `missing_profiles: []`, `figures: OK` | `analysis/paper/` |
| 15 | packaging (section 8.4) | `testzip=OK` | zip file |

- Steps 0–5 combined: `bash run_R2.sh all0`. List jobs without running them: add `--dry-run`. Run only some seeds: `--seeds 42 43`.
- rc=4 is the divergence flag (final loss more than 10% above the best); the run is still kept and evaluated with the best-epoch checkpoint.
- Step 12 runs before tier4 so that latency is measured while the GPU is idle; P1 runs only once, and step 14 only refreshes P2–P5.

## 8. Operations

### 8.1. Running in the background

```bash
cd /home/sudo_user/kiennt/deepsc/code/SCPC_DeepSC_R2_Code
export R2_PYTHON=/home/sudo_user/kiennt/deepsc/.venv/bin/python
nohup setsid bash -c 'bash run_R2.sh tier4 --with-awgn; bash run_R2.sh paper' \
  > /home/sudo_user/kiennt/deepsc/runs/r2/logs/chain_tier4.console 2>&1 < /dev/null &
```

Monitoring:

```bash
L=/home/sudo_user/kiennt/deepsc/runs/r2/logs/chain_tier4.console
grep -E "stage|jobs," $L; grep -E "^\[[0-9]+/[0-9]+\]" $L | tail -5     # progress
grep -E "^\[[0-9]+/[0-9]+\].* rc=[^04]" $L                             # failed runs (must be empty)
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv
```

Per-stage logs: `out_root/logs/<stage>.log`. Per-training-run logs: `<run directory>/unit.log`.

### 8.2. After a machine reboot

```bash
nvidia-smi
"$R2_PYTHON" -c "import torch; print(torch.cuda.is_available())"
bash run_R2.sh <stage> --dry-run      # how many jobs remain
bash run_R2.sh <stage>                # resume
```

### 8.3. Disk space and CPU

- Checkpoint slimming (on by default): after each training run finishes, `checkpoint_last.pt` is deleted and the optimizer state
  is stripped from `best_model.pt`; the original SHA is recorded in `train/slim.json`. Environment variable: `R2_SLIM=delete`
  (delete entirely), `R2_SLIM=0` (keep as is).
- Limit CPU usage while running, applied to child jobs spawned later as well:
  ```bash
  bash /home/sudo_user/kiennt/deepsc/code/tools/set_cpu_limit.sh 0-15     # 16 cores
  bash /home/sudo_user/kiennt/deepsc/code/tools/set_cpu_limit.sh 0-111    # remove the limit
  ```
- Run only one R2 chain at a time; running chains in parallel easily exhausts GPU memory.

### 8.4. Packaging the results

```bash
cd /home/sudo_user/kiennt/deepsc/code
"$R2_PYTHON" tools/make_results_zip.py \
  --out-root /home/sudo_user/kiennt/deepsc/runs/r2 \
  --out /home/sudo_user/kiennt/deepsc/R2_results.zip
```

Add `--readme <file>` to place a README at the root of the zip. The zip contains `analysis/` (CSVs, `REPORT_R2.md`, `analysis/paper/`),
`checks/` (CP0–CP2, profiles, B3's ε), and the evaluation files and training histories of every run. It does not include checkpoints,
`predictions_snr_*.csv`, `energy.npz`, or logs.

## 9. Troubleshooting

| Symptom | Fix |
|---|---|
| `no kernel image is available for execution on the device` | Reinstall torch 2.8.0 from the cu126 index (section 3). |
| `ModuleNotFoundError: No module named 'w3lib'` | `"$R2_PYTHON" -m pip install w3lib` |
| pytest reports `AttributeError: 'NoneType' object has no attribute '__dict__'` | Use the `tests/test_r2_patch.py` in this directory. |
| `CP0-b FAIL missing [...]` | Missing R1 checkpoints or wrong paths in `paths.json`. Option A: `collect_r1_inputs.py --dry-run`. Option B: `run_r1.py --stage all --dry-run`, then run `lock`. |
| CP1 c1a/c1b FAIL | Option A: the dataset is not the R1 copy (section 4.2). Option B: `summary --write-r2-paths` has not been run (section 5B.3). |
| CP1 c1d FAIL when testing with `--epochs 1` | A 1-epoch model triggers the corrector 100% of the time at τ = 0.6. It passes with 80 epochs. |
| `CUDA out of memory` | Another job is using the GPU; run only one chain at a time. |
| `... has not passed ... set R2_FORCE=1` | The previous stage has not passed; fix the cause and rerun. |
| A training run has rc=1 | Check `<run directory>/unit.log`, fix the cause, rerun the same command. |
| `paper` reports `B3.verdict: unresolved` | tier4 has not been run yet. |
