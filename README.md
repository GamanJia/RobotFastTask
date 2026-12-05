# UR3 Dual-Arm Moving-Conveyor Tri-Task Workstation

> **Unified Hierarchical Vision-Language Brain (`Visual Jev-2B v2.1`) + Task-Routed Video-Action World Model (`MoT-ImageWAM [FLUX.2-klein-base-4B]`) + Physical 3D-FK & Near-Belt Safety Guard**

[![Status](https://img.shields.io/badge/Status-2026--12--05%20Real--Robot%20Delivery%20Ready-brightgreen)](docs/DELIVERY_REPORT_20261205.md)
[![Tasks](https://img.shields.io/badge/Focus-Soft%20Parcel%20%7C%20Cloth%20Flattening%20(Hard%20Frozen)-blue)](docs/DELIVERY_REPORT_20261205.md)
[![Safety](https://img.shields.io/badge/Safety-0%20Collisions%20(3D--FK%20%2B%20ZeroBrake125)-success)](docs/DELIVERY_REPORT_20261205.md)

**2026-12-05 真机交付首读入口**：👉 **[2026-12-05 真机交付冲刺验收与交接报告（软袋 + 展衣）](docs/DELIVERY_REPORT_20261205.md)**（含最新冠军权重双机路径与 SHA-256 校验、100 集软袋 + 28 集展衣实测消融、Sim-to-Real 上机核查清单与 Track B 复核任务书）。  
历史完整演进与 10 条工程避坑指南见：[项目进展同步与避坑指南（2026-12-03）](docs/PROJECT_PROGRESS_AND_PLAYBOOK_20261203.md)。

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

## 3. Current Verified Scoreboard (`2026-12-05 Delivery`)

*All metrics verified directly from closed-loop `summary.json` / `panel_summary.json`, `robot_clearance.npz`, and full-frame MP4 decode audits. Blind test panels (`test12` / `blind_unseen_16`) remain strictly locked. Hard Parcel is frozen for real-robot delivery.*

| Task | Champion Model / Configuration | Validation (`dev_seen_20` / `val14`) | Blind Test (`blind_unseen_16` / `test12`) | Safety & Videos |
| :--- | :--- | :--- | :--- | :---: |
| **Soft Parcel FEM Flip (`P0`, Champion)** | **`Soft_V10_ZeroBrake125`** (`models/soft_parcel_v10_zerobrake125_champ.pt`, `step_002000.pt`) + `Visual Jev-2B v2.1` + `mg=12 mm, e8s3, ODE-3, roll12, supported_release, --soft-full-graph, --measured-request-delay` | **L40 5-Run (`100`-ep) Real-Async Mean: `74 / 100 (74.00%)`** (`17, 15, 17, 14, 11 / 20`; peak **`85.0% × 2`**, **`+19.0 pp`** vs `Soft_V9` `55.0%`; Poly pouches **`67/80 = 83.75%`**, Bubble mailers `7/20 = 35.0%`; `req_med = 115.4 ms`) | Locked pending final sign-off | **`0 / 100`** contacts & `<7.5 mm`<br>(`min = 11.87 mm`, **`200/200`** MP4s) |
| **Cloth Flattening (`P0`, DualExpert Champion)** | `DualExp(SHORT=models/cloth_short_champ_r39_soup.pt, LONG=models/cloth_long_champ_r38dd_s1500.pt)` + `Visual Jev-2B v2.1` + `FastFK 11.0 mm` (**no `desc12`**) + `d6` | **A40 2-Run (`28`-ep) Mean: `61.33%`** (`61.66%` & `60.99%`; **SHORT 2-run mean `70.32%` [`69.45% / 71.19%`, >70% target!]**, LONG `52.34%`; **`10/28` pass**, `27/28` dual-arm attach) | Locked pending final sign-off | **`0 / 28`** stops<br>(`grip_min = 8.93 / 11.08 mm`, **`28/28`** MP4s) |
| **Cloth Flattening (Single-Model Champion)** | Local A40: `R38_DD_Gold58_s1500` (`FK10, d6`) / Remote L40 Real-Async: `R38_L40_Gold60_s1500` (`models/cloth_l40_single_champ_r38.pt`, Track B CUDA-Graph `66.9 ms`) | Local A40: **`60.04%`** (`S=58.88%, L=61.21%`, `3/14` pass)<br>Remote L40 Real-Async: **`57.66% / 51.67%`** (`54.67%` 2-run mean; `+10.37 pp` vs old `R29+R30` `47.29%`) | Locked pending final sign-off | **`0 / 42`** stops<br>(`min = 8.62–10.62 mm`) |
| **Hard Parcel QR Flip (Frozen)** | `models/hard_parcel_champ.pt` + `Visual Jev-2B v2` | **`10 / 20 (50.0%)`** (Dec-2 baseline, frozen) | **`11 / 16 (68.75%)`** | **`0`** (`9.64 mm`) |
| **3-Task Visual Brain** | `Visual Jev-2B v2.1` (`models/brain_visual_jev_2b_v21_q1route`) | Soft `dev_seen_20`: **`100%`** Q1 + **`100%`** Stage-1; Cloth `val14`: **`14/14` Q2 (100%)** | Soft blind: **`16/16 (100%)`** | — |

---

## 4. Repository Structure

```text
.
├── README.md                                  # Project overview & quickstart (this file)
├── PROJECT_MAP.md                             # Detailed workspace, asset mount & hardware map
├── .gitignore                                 # Excludes heavy weights, videos, parquet, venvs & live logs
├── docs/
│   ├── DELIVERY_REPORT_20261205.md            # ★ 2026-12-05 Real-Robot Delivery Report & SHA-256 Manifest
│   ├── PROJECT_PROGRESS_AND_PLAYBOOK_20261203.md  # Full historical progress sync, 10 pitfalls & roadmap
│   ├── acceptance_report_20261202.md          # Dec-2 tri-task milestone acceptance report
│   ├── conveyor_jev_imagewam_architecture_and_plan.md
│   ├── GPT_ASTRA_TASK_SPEC_20261202.md        # Track A / Track B dual-agent collaboration protocol
│   └── rlt_experiment_archive_summary.md      # Summary of retired early RL/pi0.5 experiments
├── patches/
│   └── imagewam_ur3_extensions.patch          # Git diff for upstream third_party/ImageWAM (6 files)
├── configs/
│   └── training_recipes/                      # Reproducible Hydra YAMLs (R29–R41, Soft_V10_ZeroBrake125, Parcel)
├── scripts/
│   ├── package_github_repo.sh                 # Safe read-only verifier & clean GitHub bundle exporter
│   └── sprint_20261205/                       # ZeroBrake125 & Dual-Domain Gold RFT collection/pack/train/eval scripts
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

### 5.2 Run Closed-Loop Cloth `val14` Evaluation (`2026-12-05` Champion: `DualExp + FastFK 11.0 mm`, NO `desc12`)

```bash
REPO=20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff
"$REPO/.venvs/isaac61/bin/python" -u scripts/sprint_20261205/eval_jev_adaptive_cloth_g13.py \
  --run-dir models/imagewam_runs/ur3_iwam_R38_DualDomain_Gold58_SleeveFix_From3way_r64_s1500 \
  --checkpoint models/cloth_long_champ_r38dd_s1500.pt \
  --short-checkpoint models/cloth_short_champ_r39_soup.pt \
  --long-checkpoint models/cloth_long_champ_r38dd_s1500.pt \
  --garment-prompt-mode \
  --fast-fk \
  --fk-guard-mm 11.0 \
  --delay-ticks 6 \
  --short-exec 2 --short-seam 5 --short-num-steps 6 \
  --long-exec 5 --long-seam 8 --long-num-steps 4 \
  --early-stop-threshold 0.85 --early-stop-min-t 4.5 \
  --panel val14 \
  --gpu-id 1 \
  --out /tmp/cloth_val14_eval \
  --label "DualExp_R39SHORTSoup_R38DDs1500_FK11_val14"
```

*For `Soft_V10_ZeroBrake125` real wall-clock async evaluation (`--measured-request-delay`, `--soft-full-graph`, `mg=12 mm`, `roll=12°`, `supported_release`), see exact launch flags and SHA-256 manifest in [docs/DELIVERY_REPORT_20261205.md](docs/DELIVERY_REPORT_20261205.md).*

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
