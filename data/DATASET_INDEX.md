# `/data1/zw/robotics/llj/data/` — Unified Tri-Task Dataset Index

Central one-stop data directory for all UR3 conveyor workstation tasks (**Cloth Flattening**, **Hard Parcel QR Flip**, **Soft Parcel Shipping-Label Flip**, and **3-Task Visual Jev-2B Brain**).

| Directory | Task | Train Set | Val / Dev Split | Blind Test Split (Strict One-Shot) | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`cloth_unified_v1/`** | Task 1: Cloth Flattening (Pass-1 + Pass-2 link) | `train/`: **1,969** unique eps (`347,916` frames, `5,907` MP4s; built-in `subgoal_prompt` + 12 nonidle filters in `manifests/`) | `splits/val_14.json` (**14** eps: 7S + 7L; `--panel val14`) | `splits/test_12.json` (**12** eps: 6S + 6L; `--panel test12`) | **VERIFIED** (`0` leakage, `5,907/5,907` MP4 PASS) |
| **`hard_parcel_v2/`** | Task 2: Rigid Parcel QR Flip | `train_600/`: **600** eps (`lerobot_box_flip_600`) | `eval_panels/dev_seen_20_verified.json` (**20** seen eps) | `eval_panels/blind_unseen_16_verified.json` (**16** unseen eps) | **VERIFIED** (Production ready) |
| **`soft_parcel_v2/`** | Task 3: Soft Courier Pouch Flip | `train_600/` (**600** eps) + `bubble_extra_150/` (**150** face-down flat bubble eps) | `eval_panels/dev_seen_20/` (**20** seen eps) | `eval_panels/blind_unseen_16/` (**16** unseen eps) | **VERIFIED** (`0` leakage, `450/450` extra MP4 PASS) |
| **`visual_jev_3task_v2/`** | High-Level Brain (3-Task VLM) | Symlink -> `/data2/llj_imagewam_20261127/jev_v2_bundle` (Cloth + Hard Parcel + Soft Parcel + Bubble + Empty Belt) | Held-out VQA eval splits inside bundle | Evaluated online via 3-task closed-loop stacks | **VERIFIED** (`v2` macro `97.66%`) |
| **`legacy_qjl_raw_20261102/`** | Historical Archive (Nov 2 / Nov 6) | 4 raw UR3 demos (`669 MB`) + `qjl_data` audit (`13.5 MB`) | — | — | **ARCHIVE ONLY** (Do NOT train policies on this) |

## Quick Notes for Collaborators (Antigravity & GPT Astra)
1. **Read-Only Shared Data**: Treat all datasets under `/data1/zw/robotics/llj/data/` as **read-only**. Write new derived filters or training runs to `/data2/llj_imagewam_20261127/` or task-specific `experiments/` output folders.
2. **Cloth Training Recipe Tip**: Use `cloth_unified_v1/train/` with `instruction_column: subgoal_prompt` and select subsets via `cloth_unified_v1/manifests/filter_*.json` (e.g., `filter_elite85_short.json` + `filter_elite85_long.json` for 50/50 Short/Long balanced training!).
3. **Strict Blind-Test Lock**: Never tune parameters, thresholds, or checkpoints on `cloth_unified_v1/splits/test_12.json`, `hard_parcel_v2/.../blind_unseen_16`, or `soft_parcel_v2/.../blind_unseen_16`. Always iterate on `val_14` / `dev_seen_20` first!
