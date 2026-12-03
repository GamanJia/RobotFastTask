# `/data1/zw/robotics/llj/` — Project Map & Collaboration Guide

Updated: `2026-12-03` (GitHub-ready scaffolding added: `README.md`, `.gitignore`, `docs/PROJECT_PROGRESS_AND_PLAYBOOK_20261203.md`, `patches/`, `configs/training_recipes/`, `scripts/package_github_repo.sh`; post-reorganization `~5.44 TB` reclaimed across Local & Remotes; Pass-1 Cloth merged into `cloth_unified_v1`).

> **Quick Links**:
> - GitHub Landing Page: [`README.md`](README.md)
> - Latest Progress Sync & 10-Point Pitfalls Playbook: [`docs/PROJECT_PROGRESS_AND_PLAYBOOK_20261203.md`](docs/PROJECT_PROGRESS_AND_PLAYBOOK_20261203.md)
> - Safe GitHub Packaging Script: [`scripts/package_github_repo.sh`](scripts/package_github_repo.sh)

---

## 1. Top-Level Directory Layout

```text
/data1/zw/robotics/llj/
├── PROJECT_MAP.md                             # This file (entry point for User, Antigravity, GPT Astra)
├── data/                                      # Unified read-only data hub (see data/DATASET_INDEX.md)
│   ├── DATASET_INDEX.md
│   ├── cloth_unified_v1/                      # ONE unified Cloth dataset: 1,969 train + val_14 + test_12
│   ├── hard_parcel_v2/                        # Symlink hub -> ur3_conveyor_box_flip datasets & splits
│   ├── soft_parcel_v2/                        # Symlink hub -> ur3_conveyor_soft_parcel datasets & splits
│   ├── visual_jev_3task_v2 -> /data2/...      # 3-Task Visual Jev-2B v2 VQA bundle
│   └── legacy_qjl_raw_20261102/               # Extracted Nov-2 raw demos + Nov-6 audit (archive only)
├── models/                                    # Unified symlink hub to ALL champion weights & caches
│   ├── brain_visual_jev_2b_v2_prod            # Visual Jev-2B v2 LoRA (macro 97.66%, 14/14 Cloth ID, 36/36 Soft Route)
│   ├── brain_visual_jev_2b_v21_q1route        # Visual Jev-2B v2.1 LoRA (Q1_route 100.0%, Q2 94.86%)
│   ├── cloth_cross_domain_champ.pt            # soup_R21s2000_50_champ_50.pt (Local 60.50%, Remote 59.89%, 0/54 stops)
│   ├── cloth_single_domain_champ.pt           # soup_B2s2000_50_S12_50.pt (Local 64.38% fk0, blind12 60.22%)
│   ├── cloth_local_jevv2_peak.pt              # soup_R22s1800_50_champ_50.pt (Local 61.15%, SHORT 70.64%)
│   ├── cloth_remote_peak_3way.pt              # soup_3way_R21s2000_25_R22s1800_25_champ_50.pt (Remote 64.21%, 6/14 pass)
│   ├── hard_parcel_champ.pt                   # soup_parcel_s6000_50_s8000_50.pt
│   ├── soft_parcel_v1_champ.pt                # soup_soft_s2000_50_s3000_50.pt (dev 14/20, blind 9/16)
│   ├── soft_parcel_v2_candidate.pt            # soup_soft_v2_s1500_50_v1champ_50.pt (dev 14/20, blind 7/16)
│   ├── pretrained_base -> /data2/.../checkpoints
│   ├── imagewam_caches -> /data2/.../caches
│   ├── imagewam_runs -> /data2/.../runs
│   └── imagewam_soups -> /data2/.../soups_20261202
├── docs/                                      # Architecture plans, milestone reports, GPT Astra task spec, RLT archive summary
│   ├── conveyor_jev_imagewam_architecture_and_plan.md
│   ├── acceptance_report_20261202.md
│   ├── GPT_ASTRA_TASK_SPEC_20261202.md
│   ├── rlt_experiment_archive_summary.md
│   └── report_20261130/
├── 20261109__ur3_conveyor_handoff__lijia/
│   └── ur3_conveyor_handoff/                  # Main active repo (ImageWAM + Visual Jev-2B + Cloth eval/train)
│       ├── experiments/imagewam_20261127/     # Active Cloth/Parcel/Soft evaluators, servers, FK guard, soups
│       ├── experiments/visual_jev_20261130/   # Visual Jev-2B LoRA training, serving, 3-task daemon
│       ├── experiments/cloth_coverage_20261201/  # [PEER OWNED — DO NOT MODIFY]
│       ├── data/lerobot/                      # Active LeRobot source pools (legacy pi05 moved to _archive_legacy_pi05/)
│       ├── runs/fast_manipulation/e15d/       # [KEEP] Contains .usdc cloth appearance assets used by Isaac Sim
│       └── third_party/{ImageWAM,flux2}/      # Core ImageWAM (FLUX.2-klein-4B) runtime
├── ur3_conveyor_box_flip/                     # Hard Parcel simulator, datasets, eval panels
└── ur3_conveyor_soft_parcel/                  # Soft Parcel simulator, datasets, eval panels
```

*(Note: `/data2/llj_imagewam_20261127/` holds the actual heavy `.pt` checkpoints, pretrained weights, caches, and soups linked from `/data1/zw/robotics/llj/models/`.)*

---

## 2. Locked Architecture & Current Verified Benchmarks (`2026-12-02`)

- **High-Level Brain**: 3-Task `Visual Jev-2B` (`models/brain_visual_jev_2b_v2_prod`, Qwen3.5-2B LoRA)
- **Low-Level Body**: `Task-Routed MoT-ImageWAM (FLUX.2-klein-base-4B)` ONLY (`π₀.₅` permanently retired)

| Task | Production Champion | Validation (`val14` / `dev_seen_20`) | Blind Test (`test12` / `blind_unseen_16`) | Main Remaining Bottleneck |
| :--- | :--- | :--- | :--- | :--- |
| **Cloth Flattening** | `models/cloth_cross_domain_champ.pt` + `Jev v2` + `FK10` | Local `val14`: **60.50%** (d0) / **59.24%** (async d8/d6); Remote `6.9`: **59.89%** (gap `0.61%`, `0` stops) | Local `test12`: **50.93%** (`LONG=58.07%`, `SHORT=43.79%`, `0/12` stops) *(Single-domain ref `cloth_single_domain_champ.pt`: `64.38%` val / `60.22%` blind)* | Short-sleeve grasp/attach under `R21/R22` (32% short training ratio + `10.0 mm` FK clamp cutting `8.0–9.9 mm` thin-edge pinches) |
| **Hard Parcel QR Flip** | `models/hard_parcel_champ.pt` + `Jev v2` | **100%** (20/20) | **100%** (16/16) | Done / Regression lock only |
| **Soft Parcel Flip** | `models/soft_parcel_v1_champ.pt` + `Jev v2` | **70.0%** (14/20) | **56.25%** (9/16) | Unseen flat bubble pouch (`unseen_lavender_bubble`) thin-edge grasp |

---

## 3. Antigravity + GPT Astra Collaboration Rules

1. **Strict GPU Partitioning (NEVER violate)**:
   - **FORBIDDEN GPUs**: Local GPUs `1` & `3`; Remote `10.242.6.9` GPUs `0, 3, 4`; Remote `10.242.0.70` GPU `1` (and check `0.70` GPU `0` is idle before touching).
   - **Recommended Split**:
     - **Antigravity (Model / Data / Training)**: Remote `10.242.6.9` GPUs `1 & 2` (training `R23` 50/50 Short/Long + `p=0.55` PhotoRob + cross-domain eval) + Local GPU `0` (local `val14` eval of new models/soups).
     - **GPT Astra (Control / Inference / Diagnostics)**: Local GPU `2` (FK guard `8.0 / 8.5 mm` sweep, short-sleeve `exec/seam/steps` tuning, per-case failure diagnosis on `val14` ONLY).
2. **Code & Output Isolation**:
   - Never touch `/data1/zw/robotics/wam` or peer folder `experiments/cloth_coverage_20261201/`.
   - Prefix evaluation outputs clearly by agent & date (e.g., `eval_ag_20261202_*` vs `eval_astra_20261202_*`).
3. **Strict Blind-Test Discipline**:
   - All tuning/ablation runs MUST use `--panel val14` (Cloth) or `dev_seen_20` (Parcels).
   - `--panel test12` / `blind_unseen_16` is strictly **ONE-SHOT** after locking the single best model + controller candidate on validation!
