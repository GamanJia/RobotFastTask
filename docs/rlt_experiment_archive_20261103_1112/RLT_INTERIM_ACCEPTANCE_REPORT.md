# RLT 中期验收

截至 2026-11-10T03:12:24.022900+00:00。

**结论：这条路线已有实际可行性证据，值得继续小预算验证；尚未证明在线强化学习能提高成功率。** 当前模型已经能在部分初态下自主完成任务，主要短板是抓取不稳定。

## 已停止长训

按用户要求，自动续训和1000次评估接续器均已取消。双卡在完成第258次完整更新后保存并退出，没有强杀训练，也不会自动继续至500/1000/3000。

258次模型包含模型、优化器、调度器、数据游标与RNG，65,613,255,457字节，CPU保存完整性检查通过；未在新进程实际恢复258次DCP，不能声称该项已验收。原run名称仍含segment500，但500只是此前计划，实际没有完成。launcher因此写completed=false，两个rank均明确stopped_after_complete_update=true且无error；这是用户要求的正常中止，不是训练数值失败。

## 这次让机器人实际做了什么

在查看新rollout前，固定选择已完整审计的Original250次模型；258次作为停止时保存的恢复点，没有按评估结果挑模型。用原生ManiSkill PegInsertionSideWideClearance-v1，保留RGB/proprio、train360统计、原Gate、only_success奖励、pd_joint_delta_pos、10步chunk、10Hz控制/100Hz物理。每回合最多500控制步，不使用Expert或Actor接管，不训练。

| 开发seed | 自主抓取 | 进入Gate | 插入成功 | 回合长度 | 首次Gate |
|---|---|---|---|---:|---:|
| 2026110901 | 是 | 是 | 是 | 77 | 50 |
| 2026110902 | 否 | 否 | 否 | 500 | 未到达 |
| 2026110903 | 否 | 否 | 否 | 500 | 未到达 |
| 2026110904 | 否 | 否 | 否 | 500 | 未到达 |
| 2026110905 | 否 | 否 | 否 | 500 | 未到达 |

本组抓取、Near-hole、Gate和Success均为1/5。成功回合第50步进入Gate、第77步插入成功、累计reward=1；四个失败回合各500步，均未抓住peg。合计2077个有效控制步。5个开发种子不能代表总体20%成功率，也不与历史Modified模型0/20构成同协议配对改善证据。

执行用了GPU3，supervisor 159.190秒，NVML全卡峰值15173.812MiB。逐步原生状态、终止、动作、奖励和真实seed经独立CPU核对；5段视频帧数为77/500/500/500/500，与回合长度一致。未生成Replay或optimizer更新，因为此轮是冻结Reference评估。

## 哪些结论能说，哪些还不能说

- Stage1能训练、模型能加载、任务执行链路可运行：已经有实测支持。
- 当前Reference能自主到达原始RLT接管阶段：已有1个开发回合证明；跨初态稳定性不足。
- 原始完整Stage2已经成功：还没有。本次Replay=0、学习更新=0；此前Expert初始化/诊断更新不能替代此项。
- 在线RL优于冻结策略或BC-only：尚未证明，需要真实在线训练及固定独立评估。

4个失败回合存在state分布漂移和动作越界，但这次只确认它们与失败同时存在，没有证明因果。不能据此随意放宽Gate、改变Success或给抓取失败预设原因。

## 下一步最小验收

先保留当前权重，在预先固定的新训练种子上做小预算真实数据闭环检查：Reference自主进入Gate后，检查有效transition、实际执行动作、reward、done和next observation能否正确写入Replay。随后用真实Replay核对原生learner的数据消费和参数变化。

原版Replay最小10000、warmup30000真实更新等正式条件仍要保留。少量诊断更新即使通过，也只说明接口通，不计正式在线效果。应先根据真实Gate/Replay产出估计正式训练成本，再决定是否投入该预算；当前不自动重启长训或正式Stage2。后续要判断收益，至少同初始策略、同种子比较Frozen/BC-only/Original RLT，不能用训练loss或参数变化代替成功率改善。

## 证据与复现

- [逐回合CSV](rlt_interim_acceptance_episodes.csv)
- [独立逐步日志读回](artifacts/original_rlt_20261110/interim_acceptance_v1/evaluation_readback.json)
- [原始评估结果](logs/original_reference_step250_interim_dev5_20261110/evaluation_result.json)
- [成功回合视频](logs/original_reference_step250_interim_dev5_20261110/seed2026110901.mp4)；[成功终帧](artifacts/original_rlt_20261110/interim_acceptance_v1/seed2026110901_success_step77.png)
- [停止请求](artifacts/original_rlt_20261110/interim_acceptance_v1/stop_request.json)；[258次保存审计](logs/original_stage1_fullmodel_global256_segment500_20261109/segment_integrity.json)
- [评估前登记](artifacts/original_rlt_20261110/interim_acceptance_v1/evaluation_plan.json)

已执行命令（同名输出存在，禁止重复覆盖）：

```bash
cd /data1/zw/robotics/llj/rlt_experiment
.venv/bin/python scripts/launch_original_reference_interim_evaluation.py --gpu 3 --run-id original_reference_step250_interim_dev5_20261110 --reference-checkpoint logs/original_stage1_fullmodel_global256_segment250_20261109/checkpoints/global_step_250/actor --execute
CUDA_VISIBLE_DEVICES='' .venv/bin/python scripts/readback_original_interim_evaluation.py
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 .venv/bin/python scripts/verify_original_stage1_controlled_stop.py original_stage1_fullmodel_global256_segment500_20261109
```

原1000/3000脚本及固定Original源码未改。本次独立副本只修改checkpoint许可与结果名称、受控停止验收的终点条件；不改变算法、Gate、环境、奖励或成功判定。视频元数据工具PATH ffprobe返回255的失败已保留，改用venv OpenCV核对帧数并解码成功帧后通过；没有重跑GPU评估。
