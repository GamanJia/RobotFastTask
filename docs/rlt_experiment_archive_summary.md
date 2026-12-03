# `rlt_experiment` 历史实验归档总结（2026-11-03 ~ 2026-11-12）

- **归档日期**：`2026-12-02`
- **保留材料**：`/data1/zw/robotics/llj/docs/rlt_experiment_archive_20261103_1112/`（约 2 MB，保留核心研究决策、最终/中期验收报告、阶段总结、预算评估与实验台账 CSV）
- **清理空间**：移除 `rlt_experiment/`（689 GB：其中 `597 GB` 过程日志、`40 GB` 早期 `π₀.₅`/RLinf 权重、`39 GB` 缓存、`12 GB` ManiSkill 数据集）、`.rlt_audit/`（1.4 GB）及 `.rlt-ray` 符号链接，合计释放约 **690 GB**。

---

## 一、历史项目定性与当前相关性评估

| 维度 | `rlt_experiment` 历史项目（11 月初） | 当前三任务传送带主线（12 月） | 相关性 |
| :--- | :--- | :--- | :--- |
| **物理任务** | ManiSkill 刚体插销 `PegInsertionSideWideClearance-v1` | UR3 双臂传送带展衣 + 硬包裹翻面 + 软快递袋翻面 | **无直接任务复用** |
| **策略架构** | `RLinf` + `openpi-RLT`（基于 `π₀.₅` Stage-1 + 在线 Actor/Critic） | 高层 `Visual Jev-2B` + 底层 `Task-Routed MoT-ImageWAM (FLUX.2-klein-4B)`（`π₀.₅` 已永久退役） | **架构已全面迭代** |
| **代码/数据依赖** | 独立虚拟环境与旧 ManiSkill 数据集 | 经全库扫描：`ur3_conveyor_handoff`、`data/`、`models/` 与其为 **0 依赖、0 软链** | **零依赖** |

---

## 二、最终实验结论（真实归档记录）

1. **工程打通但未证实在线 RL 收益**：
   - Stage-1（原版 `π₀.₅` FSDP 全参数）在双 A40 上完成 258 次完整更新后暂停（`Original-250` 在 5 个开发种子的冻结参考评估中达到 1/5 抓取→进 Gate→插入成功，主要短板为跨初态抓取不稳定）。
   - Stage-2 原生多进程采集链路打通，累计有效归档 `9,319` 条真实 Replay，但未达到原版 `10,000` Replay / `30,000` 预热更新门槛，正式在线 Actor/Critic 更新为 `0`，**尚未证明在线强化学习优于冻结模仿策略或 BC-only**。
2. **算力性价比结论**：
   - 按原版协议补齐 Stage-1（1,000–3,000 updates）加小规模 Stage-2 约需 **500–620 A40 GPU·小时**（约 10–12 天双 A40 + 1–2 TB 存储），对于当前以高质数据 + `MoT-ImageWAM` 离线微调/Soup 为核心的三任务传送带工程而言，性价比极低。

---

## 三、对后续研究仍具参考价值的工程经验（已提炼留存）

1. **先强基础策略（Stage-1 / BC），再谈在线 RL**：基础策略抓不住或不稳定时，稀疏成功奖励下的在线 RL 极难起效，优先提升数据覆盖度、动作质量与多模态表征（正是当前 `cloth_unified_v1` + `ImageWAM` 路线取得突破的原因）。
2. **严格协议隔离与配对评估**：不同步数/延迟/统计量/随机种子的评估不可横向混比，且必须区分训练集采集成功与独立留出评估。
3. **检查点与资源护栏规范**：大参数多卡训练必须提前核算显存/存储预算，严格隔离他人 GPU，并在恢复 checkpoint 时核查优化器 step/RNG 一致性。

---

## 四、保留的核心原始档案清单

已完整保留至 `/data1/zw/robotics/llj/docs/rlt_experiment_archive_20261103_1112/`：
- `RLT_FINAL_REPORT.md`（最终状态与全链路结论）
- `RLT_STAGE_SUMMARY_20261110.md`（阶段总结）
- `RLT_INTERIM_ACCEPTANCE_REPORT.md`（中期验收）
- `RLT_RESEARCH_DECISIONS.md`（全部 D001–Dxxx 研究决策记录）
- `RLT_ONLINE_BUDGET_20261112.md`（算力预算与可行性评估）
- `RLT_EXPERIMENT_REGISTRY.csv`（完整实验注册表）
