# UR3 Dual-Arm Moving-Conveyor Tri-Task Workstation

> **Unified Hierarchical Vision-Language Brain (`Visual Jev-2B v2.1`) + Task-Routed Video-Action World Model (`MoT-ImageWAM [FLUX.2-klein-base-4B]`) + Physical 3D-FK & Near-Belt Safety Guard**

[![Status](https://img.shields.io/badge/Status-2026--12--06%20Final%20Real--Robot%20Handoff-brightgreen)](docs/DELIVERY_REPORT_20261206.md)
[![Guide](https://img.shields.io/badge/Operator%20SOP-Real--Robot%20Deployment%20Guide-orange)](docs/REAL_ROBOT_DEPLOYMENT_GUIDE_20261206.md)
[![Safety](https://img.shields.io/badge/Safety-0%20Collisions%20(3D--FK%20%2B%2090Hz%20Mesh%20Brake)-success)](docs/DELIVERY_REPORT_20261206.md)

**2026-12-06 真机交接首读入口**：
- 👉 **[《真机操作部署手册（2026-12-06 交接版）》](docs/REAL_ROBOT_DEPLOYMENT_GUIDE_20261206.md)**（可直接转发真机实操人员：三任务锁版权重 + SHA-256、UR3/相机/传送带接口规范、启动配置、分级试跑 SOP、Sim-to-Real 微调与故障排查）
- 👉 **[《2026-12-06 最终交付与闭环验收报告》](docs/DELIVERY_REPORT_20261206.md)**（L40 真实壁钟异步 560 集软袋 + 全量展衣 JSON 复核台账与诚实差距评估）
- 历史演进与避坑手册：[DELIVERY_REPORT_20261205.md](docs/DELIVERY_REPORT_20261205.md) · [PROJECT_PROGRESS_AND_PLAYBOOK_20261203.md](docs/PROJECT_PROGRESS_AND_PLAYBOOK_20261203.md)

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

## 3. Current Verified Scoreboard (`2026-12-06 Final Handoff`)

*All metrics verified directly from closed-loop `panel_summary.json` / `summary.json` / `verified_evidence.json`, `clock_audit`, `robot_clearance.npz`, and full-frame `ffmpeg -xerror` MP4 audits on L40 real wall-clock async (`--measured-request-delay`). Blind test panels (`test12` / `blind_unseen_16`) remain strictly untouched pending sign-off.*

| Task | Champion Model / Configuration | Validation (`dev_seen_20` / `val14`, Real-Async) | Blind Test (`blind_unseen_16` / `test12`) | Safety & Latency |
| :--- | :--- | :--- | :--- | :---: |
| **Soft Parcel FEM Flip (`P0`, #1 Pure-Native)** | **`Soft_V14_Anchored241CLGold`** (`models/soft_parcel_champ_v14_s1500.pt`) + `Visual Jev-2B v2.1` + `--soft-full-graph, ODE-3, mg=12 mm, IMAGEWAM_FLOW_MODE=zero` (**ZERO roll/supp/retry hacks**) | **L40 3-Run (`60`-ep) Mean: `46 / 60 (76.67%)`** (`17, 17, 12 / 20`; peak **`85.0% × 2`**; **`+21.67 pp`** vs `Soft_V9` `55.0%`; Poly `75.0%` [up to `12/12`], **Bubble `7/12 = 58.3%`**, Face-Up `12/12`) | Locked pending sign-off | **`0 / 60`** contacts/clamps/`<7.5 mm`<br>(`min_art = 11.94 mm`, `53.9 ms` GPU / `94.5 ms` req) |
| **Soft Parcel (`#2` Zero-Patch / `#3` Low-Var)** | `#2`: `models/soft_parcel_champ_v12_soup.pt` (pure-native default flow, **no code patch**)<br>`#3`: `models/soft_parcel_champ_v11_soup.pt` (`roll8 + supp`) | `#2`: **`46 / 60 (76.67%)`** (`17, 16, 13 / 20`, Poly **`83.3%`**)<br>`#3`: **`46 / 60 (76.67%)`** (**`16, 15, 15 / 20`**, min **`75.0%`**, Bubble `58.3%`) | Locked pending sign-off | **`0 / 120`** violations<br>(`min_art ≥ 11.97 mm`, `50–55 ms` GPU) |
| **Cloth Flattening (`P0`, #1 Safest Real-Async)** | `DualExp(SHORT=models/cloth_short_trackb_r30_s1500.pt, LONG=models/cloth_long_trackb_r29_3way.pt)` + Gold Timing (`2/5/6 & 5/8/4`) + `gt_trackb` (`FK10+desc12+forecast`) | **L40 Real-Async 2-Run (`28`-ep) Mean: `56.23%`** (`56.32% / 56.14%`, spread `0.18 pp`)<br>Long-Sleeve upgrade (`LONG=models/cloth_long_r39_unified_s1000.pt`): **`56.17%`** (**LONG `58.06%`**, `3/14` pass, `0/14` stops) | Locked pending sign-off | **`0 / 42`** stops<br>(`min_clr = 10.10 / 9.42 mm`, `79–84 ms`) |
| **Cloth Flattening (`#2` No-`desc12` High-Peak)** | `DualExp(SHORT=models/cloth_short_champ_r39_soup.pt, LONG=models/cloth_long_r39_unified_s1000.pt)` + Gold Timing + `gt_fk11` (`FK11`, no `desc12`) | **L40 Real-Async 2-Run (`28`-ep) Mean: `54.76%`** (peak **`57.26%`, `4/14` pass**; `rep2 = 52.26%`)<br>*(A40 `d6` ref `R39S+R38DD`: **`61.33%`**, SHORT **`70.32%`**)* | Locked pending sign-off | **`0 / 28`** stops<br>(`min_clr = 9.26 mm`, `79.7 ms`) |
| **Hard Parcel QR Flip (Frozen)** | `models/hard_parcel_champ.pt` + `models/hard_parcel_dataset_stats.json` | **`10 / 20 (50.0%)`** (frozen production baseline) | **`11 / 16 (68.75%)`** | **`0`** (`9.64 mm`) |
| **3-Task Visual Brain** | `Visual Jev-2B v2.1` (`models/brain_visual_jev_2b_v21_q1route`) | Soft: **`100%`** Q1 + **`100%`** Stage-1; Cloth `val14`: **`14/14` Q2 (100%)** | Soft blind: **`16/16 (100%)`** | `~75 ms/query` |

---

## 4. Repository Structure

```text
.
├── README.md                                  # Project overview & quickstart (this file)
├── PROJECT_MAP.md                             # Detailed workspace, asset mount & hardware map
├── .gitignore                                 # Excludes heavy weights, videos, parquet, venvs & live logs
├── docs/
│   ├── REAL_ROBOT_DEPLOYMENT_GUIDE_20261206.md  # ★ Standalone Real-Robot Operator Handoff SOP & SHA-256 Manifest
│   ├── DELIVERY_REPORT_20261206.md              # ★ 2026-12-06 Final Handoff & L40 Real-Async Verification Report
│   ├── DELIVERY_REPORT_20261205.md              # 2026-12-05 Sprint Delivery Report
│   ├── PROJECT_PROGRESS_AND_PLAYBOOK_20261203.md  # Full historical progress sync, pitfalls & roadmap
│   ├── acceptance_report_20261202.md            # Dec-2 tri-task milestone acceptance report
│   ├── conveyor_jev_imagewam_architecture_and_plan.md
│   ├── GPT_ASTRA_TASK_SPEC_20261202.md          # Track A / Track B dual-agent collaboration protocol
│   └── rlt_experiment_archive_summary.md        # Summary of retired early RL/pi0.5 experiments
├── patches/
│   ├── imagewam_ur3_extensions.patch            # Git diff for upstream third_party/ImageWAM (6 files)
│   └── soft_v14_flow_mode.patch                 # Opt-in IMAGEWAM_FLOW_MODE=zero Full-CUDA-Graph patch for Soft_V14
├── configs/
│   └── training_recipes/                        # Reproducible Hydra YAMLs (R29–R41, R39_Unified, Soft_V10–V14, Parcel)
├── scripts/
│   ├── package_github_repo.sh                   # Safe read-only verifier & clean GitHub bundle exporter
│   ├── sprint_20261205/                         # ZeroBrake125 & Dual-Domain Gold RFT scripts
│   └── sprint_20261206/                         # Soft_V14 full-graph & Cloth R39 L40 championship evaluators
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

### 5.2 Real-Robot Deployment & Closed-Loop Verification (`2026-12-06` Locked Stack)

For complete copy-paste startup commands across **Visual Jev-2B v2.1**, **Soft Parcel (`Soft_V14` pure-native / `Soft_V12_Soup` / `Soft_V11_Soup`)**, **Cloth Flattening (`R30+R29` / `R30+R39_Unified` / `R39S+R39_Unified`)**, and **Hard Parcel**, plus UR3/camera/guard calibration SOP and SHA-256 verification, see:
- 👉 **[docs/REAL_ROBOT_DEPLOYMENT_GUIDE_20261206.md](docs/REAL_ROBOT_DEPLOYMENT_GUIDE_20261206.md)**
- 👉 **[docs/DELIVERY_REPORT_20261206.md](docs/DELIVERY_REPORT_20261206.md)**

```bash
# Quick check: verify local SHA-256 checksums for all locked models & dataset_stats.json
sha256sum -L models/soft_parcel_champ_v14_s1500.pt \
             models/soft_parcel_champ_v12_soup.pt \
             models/cloth_short_trackb_r30_s1500.pt \
             models/cloth_long_trackb_r29_3way.pt \
             models/cloth_long_r39_unified_s1000.pt \
             models/hard_parcel_champ.pt \
             models/*dataset_stats.json
```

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
