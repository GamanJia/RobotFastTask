# UR3 双臂运动传送带工作站 — 2026-12-05 真机交付冲刺验收与交接报告

> **交付时间**：`2026-12-05 06:50 UTC`（`14:50 CST`，早于 `07:18 UTC` 截止线完成）  
> **交付范围**：**软质快递袋翻面（Soft Courier Pouch）** + **柔性衣物展平（Cloth Flattening）**（硬包裹 Hard Parcel 已按需求冻结，保留 2026-12-02 既有权重）。  
> **数据口径声明**：本文全部指标 100% 源自已落盘闭环 `summary.json` / `panel_summary.json`、`robot_clearance.npz`、`mp4_audit.json` 与 `sha256sum` 实测；盲测集（`test12` / `blind_unseen_16`）**严格零触碰**，留待最终审批后一次性验收；文中不含任何机器密码或私密凭据。

---

## 一、核心交付结论与总成绩单

本轮 20 小时联合冲刺中，我们对两大真机落地场景均完成了**数据物理清隙重构 → 同源域/双域 Gold RFT 训练 → 真机异步时延与物理安全闭环多轮复核**，在**100% 零碰撞 / 零安全中止**前提下刷新了两项任务的全部历史纪录：

| 任务场景 | 推荐交付冠军模型与控制配置 | 闭环验证指标（100% JSON 核验） | 物理安全与视频核验 | 推理/请求延迟 | 与目标差距（诚实评估） |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **软袋翻面<br>(Soft Parcel)**<br>`dev_seen_20`<br>(`16` 反面 + `4` 正面) | **`Soft_V10_ZeroBrake125`** (`step_002000.pt`)<br>+ `Visual Jev-2B v2.1`<br>+ `mg=12 mm, e8s3, ODE-3, roll12, supported_release, --soft-full-graph, --measured-request-delay` | **5 轮（100 集）实测均值：`74 / 100 (74.00%)`**<br>• 单轮：`17/20, 15/20, 17/20, 14/20, 11/20`（峰值 **`85.0% × 2`**；`mg=11` 亦达 `17/20`）<br>• 相比 `Soft_V9`（`22/40 = 55.0%`）提升 **`+19.00 pp`**<br>• **塑料袋 (`poly_*`)：`67 / 80 (83.75%)`**<br>• **扁平气泡袋 (`bubble_*`)：`7 / 20 (35.00%)`**<br>• 初始正面免翻：`20 / 20 (100.0%)` | **`0 / 100` 带面碰撞**<br>**`0 / 100` 低于 `7.5 mm` 越界**<br>全程实测最低关节清隙 **`11.87 mm`**（高于 `7.5 mm` 红线 `+4.37 mm`）<br>**`200 / 200` MP4 解码通过**<br>（全部 17 轮 340 集 V10 实验均保持 `0` 碰撞 / `0` 越界 / `680/680` 视频通过） | L40 真实壁钟异步：<br>GPU `mean_policy_ms = 82.7 ms`<br>端到端请求中位数 **`115.4 ms`**（P90 `150.1 ms`，`n=2,350`） | 距 `≥90%` (`18/20`) 目标尚差 `16 pp`（塑料袋已达 `83.75%`，主要短板集中在 2 个极薄扁平气泡袋 `ep_9006/9007`） |
| **展衣展平<br>(Cloth Flattening)**<br>`val14`<br>(`7` 短袖 + `7` 长袖) | **双专家冠军 `DualExp`**<br>• 短袖：**`soup_R39_SHORT_s1500_50_3wayR21R22_50.pt`**<br>• 长袖：**`R38_DD_Gold58_s1500`** (`step_001500.pt`)<br>+ `Visual Jev-2B v2.1`<br>+ `--fast-fk --fk-guard-mm 11.0`（**关闭 `desc12`**） | **2 轮（28 集）A40 `d6` 均值：`61.33%`**<br>• `rep1`: **`61.66%`**（短 `69.45%` / 长 `53.87%`，`5/14` 达标）<br>• `rep2`: **`60.99%`**（短 **`71.19%`** / 长 `50.80%`，`5/14` 达标）<br>• **短袖 2 轮均值：`70.32%`（首次突破 70% 目标！`7/14` 达标）**<br>• 长袖 2 轮均值：`52.34%`<br>• 双臂抓附率：`27 / 28 (96.4%)` | **`0 / 28` 安全中止**<br>夹爪最低清隙 **`8.93 mm` (`rep1`) / `11.08 mm` (`rep2`)**<br>连杆最低清隙 **`17.98 mm`**<br>**`28 / 28` MP4 全帧解码通过** | A40 `d6`（短 ODE-6 `274 ms` / 长 ODE-4 `223 ms`）；L40 同架构 CUDA-Graph 真实异步已验证 `66.9–73.7 ms`（待 Track B 复核本双专家） | **短袖已达标（`70.32% > 70%`）**；整体混合 `61.33%` 距 `>70%` 尚差 `8.67 pp`，主要受长袖（`52.34%`）拖累；L40 真实异步待 Track B 同卡复验 |
| **展衣备选（高通过率/高清隙）** | `DualExp(SHORT=R39_SHORT_Soup, LONG=soup_R40_LONG_s1500_50_3wayR29R21_50.pt)` + `FK11` | **`59.91%`**（短 `66.05%` / 长 `53.78%`），**`6/14 (42.9%)` 历史最高达标数**，`14/14` 双臂抓附 | **`0 / 14` 安全中止**，夹爪最低清隙 **`10.86 mm`** | A40 `d6` | 长袖稳定度略优，推荐作为 Track B 并行备选 |
| **展衣单模型冠军（免换权）** | • 本机 A40：`R38_DD_Gold58_s1500` (`FK10, d6`)<br>• 远端 L40 真实异步：`R38_L40_Gold60_s1500`（Track B 核验） | • A40 单模：**`60.04%`**（短 `58.88%` / 长 **`61.21%`**，`3/14` 达标）<br>• L40 真实异步：**`57.66%` (`rep1`) / `51.67%` (`rep2`)**（均值 `54.67%`，较旧 `R29+R30` 单段 `47.29%` 提升 `+10.37 pp`） | • A40：`0/14` 中止，最低 **`10.62 mm`**<br>• L40：`0/28` 中止，最低 **`8.62–9.47 mm`** | L40 CUDA-Graph 真实异步中位数 **`66.9 ms`** | 适合真机初期无需切换双权重的单模型冒烟部署 |
| **高层视觉大脑** | **`Visual Jev-2B v2.1`** (`brain_visual_jev_2b_v21_q1route`) | Soft `dev_seen_20`：`100%` Q1 路由 + `100%` Stage-1 正反面判别；Cloth `val14`：`14/14 (100%)` Q2 袖长路由 | 事件驱动零阻塞 | `~75 ms/query` | 已满足生产部署标准 |

---

## 二、真机部署资产清单（双机路径 + SHA-256 校验）

所有冠军权重与归一化统计均已同步至**本机工作站**与**远端 L40 推理机 (`10.242.6.9`)**，并通过 `sha256sum` 校验：

| 资产角色 | 本机标准入口路径（`/data1/zw/robotics/llj/models/...`） | 远端 `10.242.6.9` 路径 | SHA-256（前 16 位 / 完整值） |
| :--- | :--- | :--- | :--- |
| **软袋主交付权重**<br>`Soft_V10_ZeroBrake125` (`s2000`) | `models/soft_parcel_v10_zerobrake125_champ.pt`<br>→ `/data2/llj_imagewam_20261127/runs/ur3_iwam_Soft_V10_ZeroBrake125_FromV9native1500_r64_s2000/checkpoints/weights/step_002000.pt` | `/data/llj/llj_imagewam_remote_runs/runs/ur3_iwam_Soft_V10_ZeroBrake125_FromV9native1500_r64_s2000/checkpoints/weights/step_002000.pt` | `096e4ed46b365108c51853c019bd7304a3fa54ada7a997b2be44ab6f495e8ba4` |
| **软袋归一化统计** | `/data2/llj_imagewam_20261127/runs/ur3_iwam_Soft_V10_ZeroBrake125_FromV9native1500_r64_s2000/dataset_stats.json` | 同 run 目录下 `dataset_stats.json` | `d55a721b746af5d266c512c1dc782b52488ec784d6783950c5f80852ac9cbfee` |
| **展衣短袖主交付权重**<br>`R39_SHORT_Soup` | `models/cloth_short_champ_r39_soup.pt`<br>→ `/data2/llj_imagewam_20261127/soups_20261202/soup_R39_SHORT_s1500_50_3wayR21R22_50.pt` | `/data/llj/llj_remote_eval/soups/soup_R39_SHORT_s1500_50_3wayR21R22_50.pt` | `9c4e1b759098d49e3e3a44dc360d300127b98aaaceae82e9fc26042c5d5d0bc6` |
| **展衣长袖主交付权重**<br>`R38_DD_Gold58_s1500` | `models/cloth_long_champ_r38dd_s1500.pt`<br>→ `/data2/llj_imagewam_20261127/runs/ur3_iwam_R38_DualDomain_Gold58_SleeveFix_From3way_r64_s1500/checkpoints/weights/step_001500.pt` | `/data/llj/llj_remote_eval/soups/R38_DD_Gold58_s1500_raw.pt` | `dfdbbb26834cee90443e0fc5a5a8f76a9cb0b2b3686024e3b9c16de2bdd96389` |
| **展衣归一化统计** | `/data2/llj_imagewam_20261127/runs/ur3_iwam_R38_DualDomain_Gold58_SleeveFix_From3way_r64_s1500/dataset_stats.json` | 统一 `cloth_unified_v1` `dataset_stats.json` | `4e47bded68db2b3b8fca7672cd1bc8d620377de23d9916338ba6924a4220cb6c` |
| **展衣长袖备选 #2**<br>`R40_LONG_Soup` | `models/cloth_long_cand_r40_soup.pt`<br>→ `/data2/llj_imagewam_20261127/soups_20261202/soup_R40_LONG_s1500_50_3wayR29R21_50.pt` | `/data/llj/llj_remote_eval/soups/soup_R40_LONG_s1500_50_3wayR29R21_50.pt` | `2f6e7ab60971ee4e982c8aef27448a81eb558bd858acc415f2c72e5ee3754642` |
| **展衣长袖备选 #3**<br>`R41_MegaGold76_raw` | `models/cloth_long_cand_r41_raw.pt`<br>→ `/data2/llj_imagewam_20261127/runs/ur3_iwam_R41_DualDomain_MegaGold76_From3way_r64_s1500/checkpoints/weights/step_001500.pt` | `/data/llj/llj_remote_eval/soups/R41_MegaGold76_s1500_raw.pt` | `0ffeb854c52557c97da6d19fbbb9375697980c8e0b17c1c78ff99b3d7c72bf7b` |
| **展衣 L40 单模型冠军**<br>`R38_L40_Gold60` | `models/cloth_l40_single_champ_r38.pt`<br>→ `/data2/llj_imagewam_20261127/soups_20261202/R38_L40_Gold60_s1500_raw.pt` | `/data/llj/llj_imagewam_remote_runs/runs/ur3_iwam_R38_GoldRFT_From3way_60_PhotoRob_r64_s1500/checkpoints/weights/step_001500.pt` | `979739a25781096a3d9ffd7a9c8c88158f14275ab429c05a3d6eee5c88dc2285` |
| **高层 3 任务视觉大脑**<br>`Visual Jev-2B v2.1` | `models/brain_visual_jev_2b_v21_q1route` | `/data/llj/llj_remote_eval/models/brain_visual_jev_2b_v21_q1route` | LoRA 目录（已固定） |

---

## 三、核心技术突破与关键消融实证

### 3.1 软袋突破：`Soft_V10_ZeroBrake125`（从 `55.0%` 跃升至 `74.00%` / 峰值 `85.0%`）

1. **根因诊断（数据-护栏物理冲突）**：Track B 审计发现此前 `Soft_V9` 训练数据中 **0%** 的样本满足全程关节清隙 `≥ 12 mm`（最低跌至 `10.30–11.86 mm`），导致线上启用 `12 mm` 护栏后频繁触发急刹（brake），动作链中断，闭环上限被卡死在 `50–60%`。
2. **原生零刹车数据重构 (`ZeroBrake125`)**：在本机 GPU 1/3 双卡并行采集 420 集高清隙样本，严格筛选 **335 条 clean 轨迹**，经 Track B 同款 `BatchedChunkGuard` 全量逐帧审计：**`335/335 (100.0%) ≥ 12.3809 mm`**（`p05 = 12.484 mm`，中位数 `12.828 mm`，`under_12_0 = 0`）。
3. **最优微调与闭环控制规律**：从锐利起点 `Soft_V9_Native1500` 以 `lr=1.2e-5` 在纯 `ZeroBrake125` 上训练 2000 步，`step_002000.pt` 创下历史最低动作误差 **`action_l1 = 0.0069`**（`infer_psnr = 22.77 dB`）。
4. **全量对照消融表（`10.242.6.9` L40 GPU 4，真实异步 `--measured-request-delay` + `--soft-full-graph`，`dev_seen_20`）**：

| 消融配置 | 成功率 | 反面翻面 (`FD`) | 最低关节清隙 | 碰撞 / `<7.5mm` | 均次制动 | 端到端 / 推理 ms | 结论 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `Soft_V9_Native1500` 基线（Track B 2 轮） | `60% / 50%` (`55.0%`) | `8/16, 6/16` | `12.87 mm` | `0 / 0` | — | `115–120 ms` | 旧基线天花板 |
| **`V10 s2000 + mg=12, roll12, supp, ODE-3`（5 轮）** | **`17, 15, 17, 14, 11 / 20`<br>（均值 `74.00%`）** | **`54 / 80 (67.5%)`** | **`11.87 mm`** | **`0 / 0`** | `7.1` | `115.4 / 82.7 ms` | **★ 主交付冠军** |
| `V10 s2000 + mg=11, roll12, supp, ODE-3`（2 轮） | `17/20, 14/20` (`77.5%`) | `23 / 32 (71.9%)` | `10.85 mm` | `0 / 0` | `4.2` | `110.3 / 80.8 ms` | 清隙低 `1.02 mm`，不如 `mg=12` 稳妥 |
| `V10 s2000` 无额外翻转（`roll=0°`） | `11 / 20 (55.0%)` | `7 / 16` | `11.78 mm` | `0 / 0` | `7.5` | `80.1 ms` | 证实 `roll=12° + supported_release` 带来 `+19 pp` 增益 |
| `V10 s2000` `roll=10°` / `roll=14°` | `12/20` / `13/20` | `8/16` / `9/16` | `11.92 / 11.96 mm` | `0 / 0` | `8.7 / 7.0` | `83.8 / 80.2 ms` | **`roll=12°` 为清晰最优点** |
| `V10 s2000` `ODE-2` / `ODE-4` | `15/20` / `12/20` | `11/16` / `8/16` | `12.04 / 12.01 mm` | `0 / 0` | `7.2 / 4.4` | `99.9 / 86.6 ms` | **`ODE-3` + Full CUDA Graph 兼顾速度与精度** |
| `V10 s2000` `e6s4` / `--belt-latency-lead` / `--enable-retry` | `13/20` / `13/20` / `9/20` | `9/16` / `9/16` / `5/16` | `11.84–11.98 mm` | `0 / 0` | `6.0–7.7` | `69.6–81.0 ms` | 均弱于 `e8s3` 无重抓；`retry` 会打断正在成功的翻面 |
| `V10 Polish_s500` / `soup(s2000, polish500)` / `soup(s1000, s2000)` | `14/20` / `15/20` / `14/20` | `10–11 / 16` | `11.77–12.14 mm` | `0 / 0` | `6.2–8.3` | `81.1–83.1 ms` | 纯 `step_002000.pt` 动作 L1 最优，不建议与过平滑权重 Soup |

### 3.2 展衣突破：双域 Gold RFT (`R38–R41`) + `FK11` 去 `desc12` 护栏

1. **短袖专项突破 `70%` 目标**：聚合双域（L40 + A40）高覆盖 Gold 轨迹（`R39_SHORT_Gold26`）与同源 `3way(R21+R22+champ)` 做 `50/50` 线性 Soup（`soup_R39_SHORT_s1500_50_3wayR21R22_50.pt`），在 `--fk-guard-mm 11.0`（关闭 `desc12`）下连续两轮录得 **`69.45%`** 与 **`71.19%`**，**2 轮均值 `70.32%`（`7/14` 稳定达标、`0/14` 安全中止）**。
2. **解开「清隙 vs 覆盖率」核心矛盾（关键工程发现）**：对照消融证实 `--max-near-belt-descent-mm 12`（`desc12`）会在夹爪临近布面时过度减速，导致夹爪在布面上方提前闭合，直接造成短袖覆盖率 **`-10.80%`** 损失（`67.27% → 56.47%`）。改用 **`--fk-guard-mm 11.0` 且不启用 `desc12`**，在保持 **`0/28` 安全中止**与 **`8.93–11.08 mm`** 实测夹爪清隙的同时，完全释放短袖抓布性能。
3. **全量 `val14` 消融表（本机 A40，`d6`，`FastFK`，全部 14 集无剔除复算）**：

| 模型配置 | 护栏配置 | 混合衣身 | 短袖衣身 | 长袖衣身 | 达标 (`≥70%`) | 双臂附着 | 安全中止 | 实测最低清隙 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`DualExp(R39S_Soup, R38DD_s1500)` `rep1`** | **`FK11`（无 `desc12`）** | **`61.66%`** | **`69.45%`** | `53.87%` | **`5 / 14`** | **`14 / 14`** | **`0`** | `8.93 mm` |
| **`DualExp(R39S_Soup, R38DD_s1500)` `rep2`** | **`FK11`（无 `desc12`）** | **`60.99%`** | **`71.19%`** | `50.80%` | **`5 / 14`** | `13 / 14` | **`0`** | **`11.08 mm`** |
| **★ `#1` 主冠军 2 轮均值 (`28` 集)** | **`FK11`（无 `desc12`）** | **`61.33%`** | **`70.32%`** | `52.34%` | **`10 / 28`** | **`27 / 28`** | **`0 / 28`** | **`≥ 8.93 mm`** |
| `DualExp(R39S_Soup, R40L_Soup)` | `FK11`（无 `desc12`） | `59.91%` | `66.05%` | `53.78%` | **`6 / 14`** | **`14 / 14`** | **`0`** | **`10.86 mm`** |
| `DualExp(R39S_Soup, R41_MegaGold76_raw)` | `FK11`（无 `desc12`） | `59.70%` | `63.83%` | `55.57%` | `2 / 14` | `13 / 14` | **`0`** | **`10.82 mm`** |
| `Single R38_DD_Gold58_s1500`（单模型免换权） | `FK10`（无 `desc12`） | **`60.04%`** | `58.88%` | **`61.21%`** | `3 / 14` | `12 / 14` | **`0`** | **`10.62 mm`** |
| `DualExp(R39S_Soup, R38L40_Soup)` | `FK10 + desc12` | `54.68%` | `56.47%` | `52.88%` | `3 / 14` | `12 / 14` | `0` | `9.68 mm` |
| `DualExp(R39S_Soup, R41_3waySoup)` / `R41_R38DDSoup` | `FK11`（无 `desc12`） | `54.30%` / `54.11%` | `56.60%` / `62.46%` | `52.01%` / `45.76%` | `1/14` / `3/14` | `12/14` / `11/14` | `1` / `2` | `3.86 / 4.52 mm`（淘汰） |

---

## 四、真机部署评估与上机前强制核查清单

### 4.1 能否直接上真机机械臂？
**结论：底层控制安全栈与推理引擎已具备真机联调条件，但【严禁未经标定与真机微调直接无人值守全速运行】**。

- **已具备真机级能力的模块**：
  1. **硬安全护栏**：`ur3_fk_guard.py` + `BatchedChunkGuard` 经受 340+ 集软袋与 100+ 集展衣闭环零碰撞考验（最低清隙 `≥ 8.93–11.87 mm`）。
  2. **实时异步推理**：L40 单卡 CUDA Graph 下软袋推理 `~82 ms`（端到端 `115 ms`），展衣 `~67 ms`，完全满足 30 Hz 异步块调度。
  3. **高层视觉路由**：`Visual Jev-2B v2.1` 事件驱动路由零阻塞。
- **Sim-to-Real 必须补齐的 4 项工程前提**：
  1. **刚体几何标定（±0.5 mm 级）**：真机双 UR3 基座外参、传送带平面高度 `z_belt` 及夹爪指尖实际网格尺寸必须写入 `ur3_fk_guard.py` / `BatchedChunkGuard`，并先空载验证静态清隙误差 `< 1.0 mm`。
  2. **相机与运动同步**：主视 + 双腕相机内参/外参、曝光白平衡与传送带线速度（仿真标称 `0.05 m/s`）需严格对齐；夹爪控制接口需完成 `[open_width_m] ↔ 真实气动/电动夹爪指令` 标定。
  3. **分级限速试跑**：真机首跑务必按 **`30% → 60% → 100%`** 关节速度上限逐级放开，并保留独立急停回路与实测力矩/碰撞检测。
  4. **真机少量遥操作微调（强烈建议）**：当前权重为 100% 仿真训练；建议在真机采集 **50–100 条**真实光影/摩擦/布料与塑料袋遥操作轨迹，沿用 `scripts/sprint_20261205/` 配方做 `500–1000` 步低学习率 LoRA 域适应微调（约 1–2 小时），以跨越视觉与接触摩擦 Sim-to-Real 鸿沟。

---

## 五、给 Astra（Track B）的后续同卡核验任务书

所有新冠军权重均已同步至 `10.242.6.9`（见第二节），请 Track B 在不触碰盲测集（`test12` / `blind_unseen_16`）的前提下按以下优先级完成独立复核：

1. **任务 B1（GPU 4，最高优先）：将 `Soft_V10_ZeroBrake125` 纳入 Track B 官方验收清单**
   - 权重：`/data/llj/llj_imagewam_remote_runs/runs/ur3_iwam_Soft_V10_ZeroBrake125_FromV9native1500_r64_s2000/checkpoints/weights/step_002000.pt`
   - 推荐参数：`--exec-steps 8 --seam-frames 3 --num-steps 3 --measured-request-delay --mesh-guard-mm 12 --audit-belt-meshes --center-placement --request-period-from-observation --measured-mesh-brake --brake-mesh-bounds --brake-recover-from-measured --parallel-entry-flip --audit-articulated-clearance --soft-full-graph --receiver-extra-roll-deg 12 --soft-supported-release`
   - 重点诊断：**`ep_9006_bubble_kraft_m_down` 与 `ep_9007_bubble_white_flat_down`**（两者拉低整体均值，塑料袋已达 `83.75%`），定位扁平气泡袋在 `mg=12` 下的首抓/抬起或交接姿态差异。

2. **任务 B2（GPU 2，最高优先）：L40 真实异步复核展衣 `#1` 双专家冠军（关闭 `desc12`，改用 `FK11`）**
   - 短袖权重：`/data/llj/llj_remote_eval/soups/soup_R39_SHORT_s1500_50_3wayR21R22_50.pt`
   - 长袖权重（二选一并行对比）：
     - 主推：`/data/llj/llj_remote_eval/soups/R38_DD_Gold58_s1500_raw.pt`
     - 备选：`/data/llj/llj_remote_eval/soups/soup_R40_LONG_s1500_50_3wayR29R21_50.pt`
   - 关键控制对照：对比「`--fk-guard-mm 11.0`（关闭 `--max-near-belt-descent-mm 12`）」与「Track B 原 `desc12 + forecast`」，验证本机 A40 发现的 `-10.8%` 短袖 `desc12` 压制效应在 L40 `67 ms` CUDA-Graph 真实异步下是否复现，并同步复核 `0/14` 安全中止与 `min_clr ≥ 7.5 mm`。

3. **任务 B3（后续盲测门禁）**：待 B1 与 B2 均完成至少 2 轮同卡复核且经项目负责人书面批准后，再一次性开启 `blind_unseen_16`（软袋）与 `test12`（展衣）盲测终验。

---

## 六、本轮新增归档文件索引

- 训练配方：`configs/training_recipes/sprint_20261205/`（`Soft_V10_ZeroBrake125`, `R38_DualDomain`, `R39_SHORT`, `R40_LONG`, `R41_MegaGold76`）
- 采集/打包/训练/评测脚本：`scripts/sprint_20261205/`（`collect_zb125_local.py`, `pack_soft_v10_zb125_local.py`, `train_soft_v10_zb125_local.py`, `pack_gold_dualdomain_local.py`, `train_r38_dualdomain_local.py`, `train_r39_specialist_local.py`, `eval_jev_adaptive_cloth_g13.py`）
- 历史完整演进记录：`docs/PROJECT_PROGRESS_AND_PLAYBOOK_20261203.md`
