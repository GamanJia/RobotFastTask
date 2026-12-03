# UR3 Dual-Arm Moving-Conveyor Tri-Task Workstation

> **Unified Hierarchical Vision-Language Brain (`Visual Jev-2B v2.1`) + Task-Routed Video-Action World Model (`MoT-ImageWAM [FLUX.2-klein-base-4B]`) + Physical 3D-FK & Near-Belt Safety Guard**

[![Status](https://img.shields.io/badge/Status-Active%20Sprint%20(2026--12--03)-blue)](docs/PROJECT_PROGRESS_AND_PLAYBOOK_20261203.md)
[![Tasks](https://img.shields.io/badge/Tasks-Cloth%20%7C%20Soft%20Parcel%20%7C%20Hard%20Parcel-brightgreen)](docs/PROJECT_PROGRESS_AND_PLAYBOOK_20261203.md)
[![Safety](https://img.shields.io/badge/Safety-0%20Collisions%20(3D--FK%20%2B%20Descent%20Brake)-success)](docs/PROJECT_PROGRESS_AND_PLAYBOOK_20261203.md)

**新成员 / 协作者首读入口**：👉 **[项目最新进展同步与工程避坑指南（2026-12-03）](docs/PROJECT_PROGRESS_AND_PLAYBOOK_20261203.md)**（涵盖总目标、当前方案与方法论、10 条带定量实证的避坑指南、全量实验台账与后续路线图）。

---

## 1. Project Overview & Goals

This repository implements an end-to-end autonomous **dual-arm UR3 moving-conveyor workstation** in Isaac Sim (designed for real-robot transfer), unifying three distinct industrial manipulation tasks under a single visual router and task-routed world-model execution stack:

1. **Task 1 — Cloth Flattening (`P0`, Primary Research Focus)**: Bimanual edge grasping, pulling, and flattening of crumpled short-sleeve (`top_short_tshirt3`) and long-sleeve (`top_long_010`, `long0`) garments on a moving conveyor (`val14` dev split / `test12` strict one-shot blind split).
2. **Task 2 — Soft Courier Pouch FEM Flipping (`P1`, Production Ready)**: Bimanual flipping of deformable plastic pouches and flat bubble mailers so the shipping label faces upward (`< 6.0°`, `dev_seen_20` / `blind_unseen_16`).
3. **Task 3 — Rigid Parcel QR Flipping (`P2`, Production Ready)**: Bimanual flipping of rigid cardboard boxes to expose the QR code (`dev_seen_20` / `blind_unseen_16`).

---

## 2. Locked System Architecture

```mermaid
flowchart LR
    Obs["3-Cam 30 Hz RGB<br/>(Main + Left/Right Wrist)<br/>+ 14-DoF Proprio"] --> Brain["High-Level Brain<br/>Visual Jev-2B v2.1<br/>(Qwen3.5-2B LoRA + Calibrated)<br/>Q1 Task 100% | Q2 Sleeve 100% | Early Stop"]
    Brain -->|"CLOTH: SHORT / LONG"| Cloth["MoT-ImageWAM Cloth Body<br/>(FLUX.2-klein-base-4B + r=64 LoRA)<br/>DualExpert Routing (CPU Cache: 9.16 GiB)"]
    Brain -->|"SOFT_PARCEL"| Soft["MoT-ImageWAM Soft-Parcel Expert"]
    Brain -->|"HARD_PARCEL"| Hard["MoT-ImageWAM Hard-Parcel Expert"]
    Cloth --> Guard["Low-Level Physical Safety Guard<br/>21 µm Fast 3D-FK Projection (ur3_fk_guard.py)<br/>+ Near-Belt 12 mm/frame Descent Brake"]
    Soft --> Guard
    Hard --> Guard
    Guard --> Exec["UR3 30 Hz Async Executor<br/>(Isaac Sim / Real-Robot Bridge)"]
```

- **High-Level Brain (`Visual Jev-2B v2.1`)**: Event-driven VLM (`~75 ms/query`, triggered only on entry frame `t=0.0 s` and post-`4.5 s` early-stop checks), achieving **`14/14 (100%)` Q1 task routing** and **`14/14 (100%)` Q2 sleeve classification** on `val14`.
- **Low-Level Body (`Task-Routed MoT-ImageWAM`)**: Joint video-action diffusion world model (`FLUX.2-klein-base-4B` + `ActionDiT`, `H=48` action horizon, `9.16 GiB` VRAM per active branch). Legacy `π₀.₅` policies are permanently retired.
- **Key Algorithmic & Engineering Pillars**:
  - **Unified Anti-Leakage Dataset (`cloth_unified_v1`)**: `1,969` deduplicated episodes (`347,916` frames, `5,907/5,907` verified MP4s) with exact `1:1:1` three-garment sampling, **100% full-tail trajectories** (critical for long sleeves), and `p=0.55` photometric robustness (`PhotoRob`).
  - **Same-Basin Linear Model Soup**: Zero-overhead linear weight averaging across independently trained same-origin models (`champ`, `R21`, `R29`), reducing variance and eliminating collisions.
  - **DualExpert Garment Specialization**: Decoupled SHORT and LONG experts routed via `Visual Jev-2B v2.1` (`CPU` pinned cache keeps GPU VRAM at `9.16 GiB` with `0 ms` swap cost after `t=0.0 s`).
  - **Dual-Layer Physical Safety & Honest Async Clock**: `21 µm` convex-hull accelerated 3D-FK clearance guard (`--fast-fk`) + near-belt descent limiter (`--max-near-belt-descent-mm 12`) + per-request wall-clock async delay verification (`--measured-request-delay`).

---

## 3. Current Verified Scoreboard (`2026-12-03`)

*All metrics verified directly from closed-loop `summary.json` outputs. Blind test panels (`test12` / `blind_unseen_16`) are strictly one-shot.*

| Task | Model / Configuration | Validation (`val14` / `dev_seen_20`) | Blind Test (`test12` / `blind_unseen_16`) | Safety Stops |
| :--- | :--- | :--- | :--- | :---: |
| **Cloth (Single-Model Champion)** | `soup_3way(R29+R21+champ)` + `Jev v2.1` + `FK10` + `d6` | **Dual-Domain 3-Run Mean: `59.10%`** (Local: `59.85%`, `59.40% [+desc12, 5/14 pass]`; Remote: `58.05%`, gap `1.58%`; Local LONG record **`63.04%`**) | Locked until joint champion finalized | **`0 / 42`** |
| **Cloth (Dual-Expert Champion)** | `DualExp(SHORT=R30_RAW, LONG=3way)` + `Jev v2.1` + `FK10` + `d6` | **Remote 2-Run Mean: `61.50%`** (`62.46%` & `60.54%`, `9/28` pass); `R30` SHORT 7-run dual-domain mean **`64.42%`** (`0/49` stops); Local `d6`: `56.09%` (2-run) | Locked until joint champion finalized | **`0 / 56`** |
| **Cloth (Honest Wall-Clock Async)** | `R21` / `DualExp(R30S, 3wayL)` + `--measured-request-delay` + `descent12` | `R21` + AstraSafeWall: **`57.84%`** (`min_clr 10.25 mm`); `DualExp` (CPU cache): **`53.57%`** (`3/14` pass, both hardest LONG eps `>71%`) | — | **`0 / 28`** |
| **Soft Parcel FEM Flip** | `soft_parcel_v1_champ.pt` + `Visual Jev-2B v2` | **`14 / 20 (70.0%)`** (100% dual-domain reproducible) | **`9 / 16 (56.25%)`** | **`0`** (`11.55 mm`) |
| **Hard Parcel QR Flip** | `hard_parcel_champ.pt` + `Visual Jev-2B v2` | **`10 / 20 (50.0%)`** | **`11 / 16 (68.75%)`** | **`0`** (`9.64 mm`) |
| **3-Task Visual Brain** | `Visual Jev-2B v2.1` (`brain_visual_jev_2b_v21_q1route`) | Cloth `val14`: **`14/14` Q1 + `14/14` Q2 (100%)**; Soft Parcel: **`36/36 (100%)`** | Soft blind: **`16/16 (100%)`** | — |

---

## 4. Repository Structure

```text
.
├── README.md                                  # Project overview & quickstart (this file)
├── PROJECT_MAP.md                             # Detailed workspace, asset mount & hardware map
├── .gitignore                                 # Excludes heavy weights, videos, parquet, venvs & live logs
├── docs/
│   ├── PROJECT_PROGRESS_AND_PLAYBOOK_20261203.md  # ★ Full progress sync, 10 pitfalls & roadmap
│   ├── acceptance_report_20261202.md          # Dec-2 tri-task milestone acceptance report
│   ├── conveyor_jev_imagewam_architecture_and_plan.md
│   ├── GPT_ASTRA_TASK_SPEC_20261202.md        # Track A / Track B dual-agent collaboration protocol
│   └── rlt_experiment_archive_summary.md      # Summary of retired early RL/pi0.5 experiments
├── patches/
│   └── imagewam_ur3_extensions.patch          # Git diff for upstream third_party/ImageWAM (6 files)
├── configs/
│   └── training_recipes/                      # Reproducible Hydra YAMLs (R29, R30, R33, R34, R35, Parcel, 1269)
├── scripts/
│   └── package_github_repo.sh                 # Safe read-only verifier & clean GitHub bundle exporter
├── data/
│   ├── DATASET_INDEX.md                       # Unified tri-task dataset index & anti-leakage policy
│   └── cloth_unified_v1/splits/               # Canonical val_14.json & test_12.json seed lists
├── 20261109__ur3_conveyor_handoff__lijia/
│   └── ur3_conveyor_handoff/                  # Main Cloth & Tri-Task Control/VLM Engine
│       ├── experiments/imagewam_20261127/     # Policy servers, evaluators, 3D-FK guard, soup builder
│       ├── experiments/visual_jev_20261130/   # Visual Jev-2B LoRA training, serving & workstation daemon
│       ├── code/                              # UR3 conveyor scene, IK/FK & Isaac Sim rollout runner
│       ├── eval/ & train/                     # Evaluation and training entry utilities
│       └── reference/                         # Canonical specs and reference interfaces
├── ur3_conveyor_box_flip/                     # Task 2: Rigid Parcel QR Flip env, configs, scripts & tests
└── ur3_conveyor_soft_parcel/                  # Task 3: Soft Parcel FEM Flip env, configs, scripts & tests
```

> **Heavy Assets (Excluded from Git)**: Pretrained base weights (`FLUX.2-klein-base-4B`, `Jev-Vision-2B`), trained `.pt` checkpoints (`~8.5–9.8 GB` each), `.usdc` textures, LeRobot `.parquet`/`.mp4` datasets, virtual environments (`.venvs/`), and live closed-loop evaluation folders are excluded via `.gitignore` and mounted under `models/` and `data/` on the workstation.

---

## 5. Quickstart & Reproduction

### 5.1 Apply Upstream ImageWAM Extensions
Clone upstream `ImageWAM` and `flux2` under `20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/third_party/`, then apply our UR3 dataset/LoRA/trainer patch and copy our Hydra recipes:

```bash
git -C 20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/third_party/ImageWAM \
  apply "$(pwd)/patches/imagewam_ur3_extensions.patch"
cp configs/training_recipes/ur3_conveyor_*.yaml \
  20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/third_party/ImageWAM/configs/data/
cp configs/training_recipes/ur3_*_imagewam.yaml \
  20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/third_party/ImageWAM/configs/task/
```

### 5.2 Run Closed-Loop Cloth `val14` Evaluation (DualExpert + Visual Jev-2B v2.1 + Safety Guard)

```bash
REPO=20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff
"$REPO/.venvs/imagewam/bin/python" -u "$REPO/experiments/imagewam_20261127/eval_jev_adaptive_cloth.py" \
  --run-dir models/imagewam_runs/ur3_iwam_elite400_fastpull_s3000 \
  --checkpoint models/imagewam_soups/soup_3way_R29s2000_25_R21s2000_25_champ_50.pt \
  --short-checkpoint models/imagewam_soups/R30_Stage2PhaseFocused_s1500_raw.pt \
  --long-checkpoint models/imagewam_soups/soup_3way_R29s2000_25_R21s2000_25_champ_50.pt \
  --expert-cache-device cpu \
  --jev-lora-dir models/brain_visual_jev_2b_v21_q1route \
  --garment-prompt-mode \
  --fast-fk \
  --fk-guard-mm 10.0 \
  --max-near-belt-descent-mm 12.0 \
  --delay-ticks 6 \
  --panel val14 \
  --gpu-id 0 \
  --out /tmp/cloth_val14_eval \
  --label "DualExp_val14_repro"
```

*For honest wall-clock async latency evaluation, remove `--delay-ticks 6` and add `--measured-request-delay --fk-guard-mm 9.0 --short-exec 3 --short-seam 4 --short-num-steps 4 --early-stop-threshold 0.92`.*

### 5.3 Package a Clean GitHub Repository Bundle (Safe While Experiments Run)

```bash
bash scripts/package_github_repo.sh /tmp/ur3_conveyor_github_repo
```

This script exports only tracked code/configs/docs according to `.gitignore`, verifies zero large binaries and zero leaked credentials, initializes a fresh `main` branch commit in the export folder, and prints the exact `git push` instructions without touching any live experiment processes.

---

## 6. Scientific & Engineering Discipline

- **Blind-Test Lock**: Never tune hyperparameters, thresholds, or checkpoints on `test12` (`cloth_unified_v1/splits/test_12.json`) or `blind_unseen_16`.
- **Multi-Run Verification**: Require multi-run dual-domain validation (`≥ 28` episodes) and `0` safety stops before promoting any checkpoint.
- **Reproducibility**: Keep every released table 100% backed by raw `summary.json` outputs and verified zero-corrupt-frame MP4s.
