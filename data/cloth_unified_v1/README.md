# `cloth_unified_v1` — Unified UR3 Conveyor Cloth Flattening Dataset (Pass-1)

Single consolidated, geometry-deduplicated, zero-leakage LeRobot v2.1 dataset for UR3 bimanual cloth flattening on a moving conveyor belt.

## 1. Standard Train / Val / Test Split (No More `expert6` vs `hard8` Fragmentation)

| Split | Episodes | Short / Long | Frames | Path | Usage Rule |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **`train`** | **1,969** | 850 / 1,119 | 347,916 | `train/` | Deduplicated union of `top_mixed_1269` (`top_mixed_400` [400] + `raw800` [868 unique]) + `pass1_elite_extra_all701` (701). |
| **`val_14`** | **14** | 7 / 7 | — | `splits/val_14.json` | **Unified Validation Set** (merges historical `expert6` + `hard8` into one standard validation set). Model selection & hyperparameter tuning allowed. |
| **`test_12`** | **12** | 6 / 6 | — | `splits/test_12.json` | **Strictly Held-Out Blind Test Set** (`--panel test12`). **STRICT ONE-SHOT ONLY** — never tune hyperparameters or pick checkpoints on `test_12`. |
| `test_all_26` | 26 | 13 / 13 | — | `splits/test_all_26.json` | Combined `val_14 + test_12` registry (26 SHA256-verified `.npz` initial states copied locally in `splits/initial_states/`). |

## 2. Deduplication & Anti-Leakage Verification (`verification_report.json`)
- **Zero Duplicate Seeds**: `1,969 / 1,969` unique seeds (all `400/400` seeds of `top_mixed_400` and `600/600` seeds of `pass1_elite_extra_600` are included without duplication).
- **Zero Duplicate Initial Geometries**: `1,969 / 1,969` unique `cloth_position_sha256` hashes (1 intra-`raw800` geometry collision — `seed=191903231` [body_cov=0.8065] colliding with `seed=191905302` [body_cov=0.8343] — was cleanly dropped while keeping the higher-coverage trajectory).
- **Zero Train/Test Leakage**: `0` seed overlap and `0` `cloth_position_sha256` overlap against all 26 held-out validation/test states (`splits/anti_leakage_26.json`).
- **Full Media & Loader Verification**:
  - `5,907 / 5,907` MP4 camera streams (`main`, `wrist_left`, `wrist_right`, H.264 `yuv420p` 30 Hz) passed `ffmpeg -v error -xerror` (**0 errors**).
  - `LeRobotDataset("local/cloth_unified_v1_train", root=".../train", video_backend="pyav")` verified (`1,969` episodes, `347,916` frames).

## 3. Source Pools & Garment Breakdown (`train/`)
- **By source pool**: `top_mixed_400`: `400`, `raw800`: `868`, `pass1_elite_extra_all701`: `701` (`600` official top-200/garment + `101` extra clean outer-edge trajectories).
- **By garment asset**: `top_short_tshirt3`: `850` (short), `top_long_010`: `643` (long), `long0`: `476` (long).
- **Built-in `subgoal_prompt` column**: Matches `lerobot_box_flip_600` / `lerobot_soft_parcel_600` schema (`instruction_column: subgoal_prompt`), containing 85% garment-conditioned prompts (`short`: `719`, `long`: `943`) and 15% generic `"flatten the garment on the conveyor"` (`307`). Standard loaders ignoring `subgoal_prompt` automatically read generic `tasks.jsonl`.

## 4. Ready-to-Use ImageWAM Non-Idle Training Filters (`manifests/`)
All filters explicitly map excluded episodes to `[]` (verified exact frame counts in `LeRobotDataset`):

| Filter JSON | Kept Eps | Short / Long | Active Frames | Description |
| :--- | :---: | :---: | :---: | :--- |
| `filter_all_1969.json` | 1,969 | 850 / 1,119 | 310,539 | Full unique Pass-1 dataset (motion-trimmed active frames). |
| `filter_elite85_1439.json` | 1,439 | 612 / 827 | 228,753 | High-quality core (`body_cov >= 0.85` from 1269 + all 701 outer-edge). |
| `filter_elite85_short.json` | 612 | 612 / 0 | 96,292 | Short-sleeve elite85 subset (for 50/50 Short/Long balanced training). |
| `filter_elite85_long.json` | 827 | 0 / 827 | 132,461 | Long-sleeve elite85 subset. |
| `filter_elite85_long0.json` | 346 | 0 / 346 | 55,660 | `long0` elite85 subset. |
| `filter_pure400_400.json` | 400 | 200 / 200 | 62,084 | Original elite `top_mixed_400` subset (also split into `_short` 200 / `_long` 200). |
| `filter_outer_edge_701_all.json` | 701 | 203 / 498 | 114,410 | All outer-edge trajectories (also split into `_short` 203 / `_long` 498). |
| `filter_outer_edge_600_official.json` | 600 | 200 / 400 | 98,029 | Exact 600 official top-200/garment outer-edge trajectories from `manifest_600.json`. |

## 5. Closed-Loop Evaluation Usage
All cloth evaluators (`eval_jev_adaptive_cloth.py`, `eval_imagewam.py`, `eval_hierarchical_imagewam.py`, `eval_jev_hierarchical_imagewam.py`, `run_closed_loop_eval.py`) natively support:
- `--panel val14` (unified 14-episode validation set)
- `--panel test12` (strict one-shot 12-episode blind test set)
- `--panel test26` (all 26 held-out episodes)
*(Legacy `expert6` / `hard8` / `blind12` flags remain supported as backwards-compatible aliases.)*

## 6. Auxiliary Links
- `pass2_fast_pull_v2_hiclr`: Symlink to Pass-2 fast-pull dataset (`ur3_fast_pull_v2_hiclr_train`, kept separate from Pass-1).
- `jev_keyframes_v1`: Symlink to Visual Jev Cloth keyframes.
