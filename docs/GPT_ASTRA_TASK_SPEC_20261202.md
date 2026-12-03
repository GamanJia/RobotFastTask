# GPT Astra 协作任务书、交付标准与接收说明（2026-12-02）

- **任务编号**：`UR3-CLOTH-CTRL-20261202`
- **执行方**：**GPT Astra**（Track B：推理控制、3D-FK 安全护栏、双专家路由与失败诊断）
- **协同方**：**Antigravity**（Track A：模型训练 `R23` 短/长袖 50/50 均衡 + PhotoRob + 跨渲染域 Soup 与最终集成验收）
- **项目总地图**：`/data1/zw/robotics/llj/PROJECT_MAP.md`
- **数据总索引**：`/data1/zw/robotics/llj/data/DATASET_INDEX.md`
- **基线数据参考**：`/data1/zw/robotics/llj/docs/acceptance_report_20261202.md`

---

## 一、硬性边界与防冲突规则（必须 100% 遵守）

### 1. GPU 与算力隔离（绝对禁止越界）
| 主机 | 你的专属 GPU | 严格禁止使用的 GPU |
| :--- | :--- | :--- |
| **本机（Local）** | **GPU 2（NVIDIA A40, 46 GB, `--gpu-id 2`, NUMA1 CPUs `32-47`）** | **GPU 0**（Antigravity 本地评测专用）、**GPU 1**（他人占用）、**GPU 3**（禁止） |
| **远端 `10.242.6.9` / `10.242.0.70`** | **无（本任务纯本机 GPU 2 执行）** | **严禁 SSH 登录或占用任何远端 GPU** |

> **启动前硬检**：每次启动仿真前必须先执行 `nvidia-smi -i 2 --query-gpu=memory.used,utilization.gpu --format=csv,noheader`，确认 GPU 2 空闲（`memory.used < 500 MiB`），且所有评估脚本必须显式传 `--gpu-id 2`。杀残留进程**严禁使用 `pkill -f`**，只能按具体数字 PID 清理。

### 2. 数据、模型与代码隔离
- **严格只读目录（严禁修改/删除）**：
  - `/data1/zw/robotics/llj/data/*`（含 `cloth_unified_v1`、`hard_parcel_v2`、`soft_parcel_v2`）
  - `/data1/zw/robotics/llj/models/*` 及底层 `/data2/llj_imagewam_20261127/{checkpoints,caches,runs,soups_20261202}`
  - `/data1/zw/robotics/wam`（无关仓库，严禁触碰）
  - `ur3_conveyor_handoff/experiments/cloth_coverage_20261201/`（同伴活跃目录，严禁触碰）
  - `ur3_conveyor_handoff/experiments/imagewam_20261127/local_eval_20261202/`（Antigravity 历史基线，只读）
- **你的专属输出目录**：
  - 闭环评测输出统一写入：`/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff/experiments/imagewam_20261127/eval_astra_20261202/<exp_name>/`
  - 最终交付包统一写入：`/data1/zw/robotics/llj/docs/handoff_astra_20261202/`
- **允许修改的代码范围（须 100% 向后兼容）**：
  - 仅限推理控制层：`ur3_fk_guard.py`、`ur3_jev_adaptive_cloth_server.py`、`eval_jev_adaptive_cloth.py`（若做 P1 可扩及 `soft_parcel_policy_env.py` / `eval_soft_parcel_imagewam.py`）。
  - 任何新增特性必须通过**新命令行参数**开启，默认值严格保持现有行为不变，确保 Antigravity 既有脚本零破坏。
- **严禁做模型训练**：本轮所有模型微调与权重 Soup 由 Antigravity 在远端完成，你专注**零重训的控制/推理/护栏/路由增益**。

### 3. 盲测锁定铁律（最高优先级）
- **严禁触碰盲测集**：本次任务**绝对禁止**运行 `--panel test12`、`--panel blind12`、`--panel test26` 或软包裹 `blind_unseen_16`！
- **所有调参、消融、选型必须严格限定在统一验证集**：
  - 展衣：`--panel val14`（对应 `/data1/zw/robotics/llj/data/cloth_unified_v1/splits/val_14.json`，14 集 = 7 短袖 + 7 长袖，已合并原 `expert6 + hard8`）
  - 软包裹（可选 P1）：`dev_seen_20`（20 集）

---

## 二、当前已验证基线与核心痛点

所有评估使用统一工作目录：
`REPO=/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff`

### 关键只读资产路径
| 资产 | 绝对路径 |
| :--- | :--- |
| 统一展衣验证集 (`val14`) | `/data1/zw/robotics/llj/data/cloth_unified_v1/splits/val_14.json`（CLI：`--panel val14`） |
| 高层大脑 `Visual Jev-2B v2`（生产） | `/data1/zw/robotics/llj/models/brain_visual_jev_2b_v2_prod` |
| 跨渲染域冠军权重 (`R21+champ`) | `/data1/zw/robotics/llj/models/cloth_cross_domain_champ.pt` |
| 本地 `Jev v2+FK10` 峰值权重 (`R22+champ`) | `/data1/zw/robotics/llj/models/cloth_local_jevv2_peak.pt` |
| 单域老冠军对照权重 (`champ_50_50`) | `/data1/zw/robotics/llj/models/cloth_single_domain_champ.pt` |
| 远端峰值 3-way 权重 | `/data1/zw/robotics/llj/models/cloth_remote_peak_3way.pt` |
| 标准 `--run-dir` | `/data2/llj_imagewam_20261127/runs/ur3_iwam_elite400_fastpull_s3000` |
| 主评估脚本 | `$REPO/experiments/imagewam_20261127/eval_jev_adaptive_cloth.py` |
| 推理服务器 | `$REPO/experiments/imagewam_20261127/ur3_jev_adaptive_cloth_server.py` |
| 3D-FK 清隙护栏 | `$REPO/experiments/imagewam_20261127/ur3_fk_guard.py` |

### 当前待攻破的本地 `val14` 基线（详见 `/data1/zw/robotics/llj/docs/acceptance_report_20261202.md`）
| 权重 | 配置 | Local `val14` 末态衣身 | 短袖 / 长袖 | 达标率 (≥70%) | 安全中止 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `cloth_cross_domain_champ.pt` | `Jev v2 + GP + FK 10.0mm + d0` | **60.50%** | 56.15% / 64.86% | 4/14 | **0/14** |
| `cloth_cross_domain_champ.pt` | `Jev v2 + GP + FK 10.0mm + async d8/d6` | **59.24%** | — | 4/14 | **0/14** |
| `cloth_local_jevv2_peak.pt` | `Jev v2 + GP + FK 10.0mm + d0` | **61.15%** | **70.64%** / 51.66% | 4/14 | **0/14** |
| `cloth_single_domain_champ.pt` | `Jev v2 + FK 10.0mm + d0` | 60.38% | — | 4/14 | 0/14 |
| `cloth_single_domain_champ.pt` | `Jev v1 + FK 0mm + async d6`（老单域基准） | **64.38%** | — | 6/14 | 0/14 |

### 已确认的核心瓶颈（你的主攻方向）
1. **FK 护栏过严伤及短袖薄边夹取**：硬件防碰红线为 **7.5 mm**；当前固定 `--fk-guard-mm 10.0` 在 `R21` 上将安全中止从 `2/14 -> 0/14`（`+8.75%`），但在 `champ_50_50` 上却因截断了短袖 `8.0–9.9 mm` 的贴带薄边捏取导致掉了 `-3.94%`。
2. **短/长袖最优权重与执行节拍分离**：`cloth_local_jevv2_peak.pt` 短袖高达 **70.64%**，而 `cloth_cross_domain_champ.pt` 长袖高达 **64.86%**；且 `ur3_jev_adaptive_cloth_server.py` 已内置 `--short-checkpoint / --long-checkpoint` 双专家路由及分袖长 `exec / seam / num-steps / delay` 机制，尚未系统挖掘其最优组合。
3. **短袖漏抓（`R_att` / `L_att`）与早停阈值**：需量化每集失败根因（未贴边、夹爪空抓、护栏过度抬升、还是 `early_stop_threshold=0.85` 误早停）。

---

## 三、具体任务清单（按优先级执行）

### P0-1（CPU 优先，零 GPU 耗时）：失败案例取证与清隙分布审计
- 审计 `$REPO/experiments/imagewam_20261127/local_eval_20261202/` 与 `eval_jev3task_adapt_*` 中的 `metrics.json`、`policy_actions.json`、`adaptive_decisions_*.jsonl`、`report.json`。
- 输出短袖 vs 长袖逐集诊断表：明确每集低分原因（`L_att`/`R_att`、最低 `min_clearance_mm`、FK 护栏触发帧数/抬升量、是否触发 `early_stop`）。

### P0-2（核心目标，GPU 2）：3D-FK 清隙护栏精细调优与分袖长自适应护栏
- 在统一 `--panel val14` 上，以 `cloth_cross_domain_champ.pt` 为主锚点、先做 `d0` 快速消融再做诚实异步延迟验证（`--short-delay-ticks 8 --long-delay-ticks 6`）：
  1. 扫描统一门限：`--fk-guard-mm` ∈ `{8.0, 8.5, 9.0}`（对比基线 `10.0`）。
  2. 若发现短/长袖清隙需求分离，可在 `ur3_jev_adaptive_cloth_server.py` / `eval_jev_adaptive_cloth.py` 中新增**向后兼容的可选参数** `--short-fk-guard-mm` / `--long-fk-guard-mm`（默认 `None`，回退到 `--fk-guard-mm`），以及评估平滑过渡/阶段感知护栏（例如仅在抓持/下降段允许 `8.2–8.5 mm`，平拖段维持 `10.0 mm`），严守 **`0/14` 安全中止**硬红线！

### P0-3（核心目标，GPU 2）：短袖执行节拍 + 双专家路由（零重训增益）
- 在最优 FK 护栏下，对 `val14` 开展精准小网格探索：
  1. **双专家路由**：测试 `--short-checkpoint models/cloth_local_jevv2_peak.pt`（或 `cloth_single_domain_champ.pt`）+ `--long-checkpoint models/cloth_cross_domain_champ.pt`（测量精确推理延迟开销与切换显存/耗时，保证诚实延迟对齐！）。
  2. **短袖执行调度与早停**：系统测试 `--short-exec`（`2 / 3 / 4`）、`--short-seam`（`4 / 5 / 6`）、`--short-num-steps`（`4 / 6`，注意 `ode4` 延迟仅 `d6` 而非 `d8`！）、`--early-stop-threshold`（`0.85 / 0.92 / 1.1[off]`）在**诚实延迟**下的净收益。

### P0-4（硬验收门槛）
最优推荐配置必须在 **本机 GPU 2、`--panel val14`、诚实异步延迟（与实测 `infer_median_ms` 对齐）** 下同时复现验证：
- **目标 A（底线）**：`cloth_cross_domain_champ.pt` 单模型 + 新控制方案：`val14` 诚实异步末态衣身 **≥ 62.5%**（较 `59.24%` 提升 `≥ +3.2%`），`d0` **≥ 63.5%**，安全中止 **= 0/14**。
- **目标 B（进阶/双专家）**：若启用双专家路由，须在**含真实切换开销的诚实异步延迟**下，于 `val14` 上达到 **≥ 65.0%** 末态衣身、短袖 **≥ 68%**、长袖 **≥ 62%**、安全中止 **= 0/14**，且所有 MP4 100% 通过 `ffmpeg -v error -xerror`。
- **泛化复核**：同一套推荐控制配置必须无改动直接跑通 `cloth_local_jevv2_peak.pt`（验证不是过拟合单一权重），确保可无缝迁移到 Antigravity 即将交付的 `R23` 新权重！

### P1（可选，仅在 P0 全部达标后推进）：软包裹扁平气泡袋推理控制诊断（`dev_seen_20` ONLY）
- 审计 `models/soft_parcel_v1_champ.pt` 与 `models/soft_parcel_v2_candidate.pt` 在 `dev_seen_20` 的 6 个失败场景（尤其是薄边平放气泡袋），测试推理步数/执行步长/护栏参数能否将 `dev_seen_20` 推高至 **`≥ 15/20 (75%)`** 且零护栏异常。严禁触碰 `blind_unseen_16`。

---

## 四、标准运行命令模板（已实测可用，直接复用）

```bash
REPO=/data1/zw/robotics/llj/20261109__ur3_conveyor_handoff__lijia/ur3_conveyor_handoff
PY=$REPO/.venvs/imagewam/bin/python

# 示例：在 GPU 2 上跑统一验证集 val14（诚实异步延迟 d8/d6，FK 8.5mm）
$PY -u $REPO/experiments/imagewam_20261127/eval_jev_adaptive_cloth.py \
  --run-dir /data2/llj_imagewam_20261127/runs/ur3_iwam_elite400_fastpull_s3000 \
  --checkpoint /data1/zw/robotics/llj/models/cloth_cross_domain_champ.pt \
  --jev-lora-dir /data1/zw/robotics/llj/models/brain_visual_jev_2b_v2_prod \
  --garment-prompt-mode \
  --fk-guard-mm 8.5 \
  --short-exec 2 --short-seam 5 --short-num-steps 6 --short-delay-ticks 8 \
  --long-exec 5 --long-seam 8 --long-num-steps 4 --long-delay-ticks 6 \
  --early-stop-threshold 0.85 --early-stop-min-t 4.5 \
  --panel val14 \
  --gpu-id 2 \
  --out $REPO/experiments/imagewam_20261127/eval_astra_20261202/r21soup_fk8p5_async_val14 \
  --label "Astra_R21Soup_FK8.5_Async_val14"
```

---

## 五、交付物清单与格式规范（Delivery Contract）

完成后，请在 **`/data1/zw/robotics/llj/docs/handoff_astra_20261202/`** 下交付以下 4 项文件，并释放 GPU 2（确认 `memory.used == 0 MiB`）：

1. **`DELIVERY_REPORT.md`**：
   - 失败取证结论（附具体 `seed` 与指标证据）。
   - 完整消融对比总表（所有数据**必须直接来源于对应 `summary.json` / `metrics.json`**，严禁估算或口头四舍五入），至少含列：实验名、权重、延迟设置（`d0` / 诚实异步 `d_S/d_L` 与实测 `infer_median_ms`）、`FK(mm)`、`val14 混合衣身/整衣`、`短袖衣身`、`长袖衣身`、`达标数(/14)`、`L_att/R_att`、`安全中止(/14)`、`summary.json` 绝对路径。
   - 最终推荐方案（Top-1 单模型控制方案 + 若有胜出则附 Top-1 双专家方案）及一键复现命令。
2. **`recommended_control_config.json`**（供 Antigravity 直接程序化读取并接入 `R23`）：
   ```json
   {
     "created_utc": "2026-12-02T...",
     "author": "GPT_Astra",
     "target_evaluator": "experiments/imagewam_20261127/eval_jev_adaptive_cloth.py",
     "single_model_best": {
       "extra_cli_args": ["--garment-prompt-mode", "--fk-guard-mm", "8.5", ...],
       "honest_delay_ticks": {"short": 8, "long": 6},
       "measured_infer_median_ms": {"short": 0.0, "long": 0.0},
       "verified_val14_summary_json": "/abs/path/to/summary.json",
       "verified_metrics": {"mixed_body": 0.0, "short_body": 0.0, "long_body": 0.0, "passes": 0, "safety_stops": 0}
     },
     "dual_expert_best": null
   }
   ```
3. **`code_changes.md` + `code_changes.patch`**：
   - 若修改了任何 `.py` 文件，必须给出精确文件列表、变更说明、向后兼容保证、CPU 单元测试命令与输出日志，以及标准 diff 补丁；若未改代码，说明“零代码修改，纯配置优化”。
4. **`verification_manifest.json`**：
   - 列出所有最终推荐实验的 `summary.json` 路径、`cases/*/main.mp4` 全量 `ffmpeg -v error -xerror` 校验通过计数（须 `14/14` 通过，0 报错），以及最终 `nvidia-smi -i 2` 空闲截图/文本记录。

---

## 六、Antigravity 接收与合入验收说明（Receiving Protocol）

当 GPT Astra 交付 `/data1/zw/robotics/llj/docs/handoff_astra_20261202/` 后，Antigravity 将按以下 5 步执行严格验收并合入主线：

1. **红线合规核查**：检查提交日志与目录，确认**零触碰** `test12`/`blind12`/`blind_unseen_16`、零修改只读数据/权重、零残留 GPU 2 进程。
2. **代码与兼容性验收**：审查 `code_changes.patch`，核实所有新参数默认向后兼容，独立重跑 CPU 单元测试（含 `ur3_fk_guard` 边界测试与 `load_panel("val14")` 检查）。
3. **数据真值复核**：用脚本直接回读 `verification_manifest.json` 中指向的 `summary.json` 与 `cases/*/metrics.json`，核验 `DELIVERY_REPORT.md` 每一个数字与原始 JSON 精确一致，并抽检 `main.mp4` 零坏帧。
4. **跨模型集成迁移（合入 `R23` 主线）**：读取 `recommended_control_config.json`，直接套用到 Antigravity 新训练的 **`R23`（短/长袖 50/50 均衡 + `p=0.55` PhotoRob）** 权重及新 Soup 上，同时在本机 GPU 0 与远端 `10.242.6.9` GPU 1/2 上跑 `val14` 双域对比，锁定最终联合冠军。
5. **联合 One-Shot 盲测终验**：在获得用户批准后，由 Antigravity 用**锁定的联合冠军（`R23` 权重 + Astra 最优控制配置）**执行唯一一次严格 One-Shot `--panel test12` 盲测验收并出具联合终验报告。
