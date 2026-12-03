当前状态（2026-11-10T09:33:36.182019+00:00）：**按用户要求暂停，训练、采集与自动评测均已停止，不再自动接续。** 阶段汇报请看 [RLT_STAGE_SUMMARY_20261110.md](RLT_STAGE_SUMMARY_20261110.md)。RLT 已具备继续验证的工程基础，但尚未证明正式在线学习提高任务成功率，不能作为已验证有效的正式方案。有效归档共9319条（恢复8505＋新增814），最后一轮12轮/120回合/40919有效控制；正式更新0、Actor控制0。新的20姿态评测未运行，结果不可得。暂停后CPU核对归档通过；原始运行仍保留资源保护中断的失败终局。Stage1保存258，当前模型250/250属于中期适配。以下内容为历史记录，涉及“继续运行”“等待评测”的旧描述均已被本段暂停状态取代。

进度核对（2026-11-10T09:03:21.338268+00:00）：GPU0单卡数据续接已通过连续两轮真实验收。恢复旧8505条Replay，新增165条、7076有效控制步，前两轮累计8670条；100次环境请求与发送/接收轨迹独立逐值匹配，Actor/Expert实际控制和学习更新均0。model/target逐张量恢复一致，显存约26GiB，原10000/30000门槛不变。作业在既定200轮/12小时预算内继续，实际Actor数据后400次learner更新即停止。新的CPU评测接续已绑定该作业，只有真实更新/参数及资源审计通过后才用固定20pose评测；当前评测0回合，在线收益未知。Stage1停258；250/250仍是中期适配，非完整官方1000/3000复现。详见[RLT_MIDSTAGE_ONLINE_STATUS.md](RLT_MIDSTAGE_ONLINE_STATUS.md)。下方保留历史记录。

进度核对（2026-11-10T08:34:37.884701+00:00）：本轮已停止，不再运行。08:27:34Z资源保护检测到GPU1新增其他Isaac作业，仅清理本实验进程；全部自有进程已退出。完整113轮/402657有效控制/8505条已接收Replay，另保存第114轮21块/1778有效控制，累计可核对控制至少404435；未保存的在途控制未知。正式更新和Actor控制均0，未达10000/30000门槛。20pose评测未运行，成功率变化不可得，不能补0。终局读回completed表示正确保留失败，不是训练通过。CPU正检查数据重建与单空闲GPU0方案，未重启训练。Stage1停258，在线收益未证实。详见[RLT_MIDSTAGE_ONLINE_STATUS.md](RLT_MIDSTAGE_ONLINE_STATUS.md)。以下为历史快照。

连续学习已实际启动（2026-11-10T04:48:11.070327+00:00）：GPU0/1，最多300轮/16小时，原10000条Replay/30000次预热门槛不变；实际Actor数据后400次learner更新即保存结束，不恢复Stage1。当前处于采集，在线收益未证实。新5种子原生version0评测1抓取/1Gate/1成功，50块动作/图像/状态与历史FrozenRef精确一致。学习前DCP初始化会推进Adam内部step，已采用外部存储时序修正并在真实worker确认空状态未变。状态、证据与限制见[RLT_MIDSTAGE_ONLINE_STATUS.md](RLT_MIDSTAGE_ONLINE_STATUS.md)。进程是否仍运行须重新核对，以下保留历史。

当前状态（2026-11-10T04:32:58.260248+00:00）：连续两轮原生采集验收通过：20回合、6197有效控制步、Gate13次、插入9次、真实Replay207条。100动作块和207条Replay独立逐值核对通过；原版10000/30000门槛不改，正式学习更新0、Actor控制0、权重不变。9/20只是训练采集比例，不是独立评测或RL增益。GPU0/1已释放，Stage1仍停258，未启动长时Stage2。新评测RNG的CUDA夹具通过，完整VLA配对评测仍待接入。详见[RLT_CONTINUOUS_MONITOR_ACCEPTANCE.md](RLT_CONTINUOUS_MONITOR_ACCEPTANCE.md)。下方保留历史记录。

执行准备更新（2026-11-10T04:13:27.778419+00:00）：原生两轮初态/proprio/RL Token一致，但第一块参考动作已不同，不能把5/10与2/10当学习效果。新增评测RNG隔离辅助代码，11项CPU检查通过，CUDA路径未验收；候选配置已在私有CPU Ray通过原生校验，连续监控器尚未准备完毕。粗算约10小时才可能达到原门槛下Actor接管，不是保证。本轮0新增GPU训练/物理/Replay/学习，Stage1仍停止。见[RLT_STAGE2_NEXT_EXPERIMENT.md](RLT_STAGE2_NEXT_EXPERIMENT.md)，下方保留历史结果。

最新验收（2026-11-10T03:57:14.219327+00:00）：原生多进程单轮通过，10个训练采集回合、4155有效控制步，自主Gate3次、插入2次，52条真实Replay经通道进入learner并独立逐条读回。正式Actor/Critic更新仍为0，未达到原10000条Replay/30000次预热门槛；保存时各一次零LR初始化不计学习。GPU0/1已释放，Stage1仍停258，不恢复长训。工程链路可运行，在线收益尚未验证。详见[RLT_NATIVE_FULL_WORKER_PILOT_REPORT.md](RLT_NATIVE_FULL_WORKER_PILOT_REPORT.md)。下方为各日期的历史记录。

最新核对（2026-11-10T03:34:48.956406+00:00）：原生正式run_training在真实81条Replay上正确返回0更新（门槛10000）；另行GPU/FSDP诊断完成5 Critic/2 Actor/5 Target更新，非正式在线训练，0新物理步，未验证策略收益。GPU3已释放，Stage1长训保持停止。见[RLT_REAL_REPLAY_ACCEPTANCE_REPORT.md](RLT_REAL_REPLAY_ACCEPTANCE_REPORT.md)最新节。下方旧状态按各自日期理解。

最新验收（2026-11-10T03:29:11.942699+00:00）：新10训练回合自主抓取6/10、原Gate5/10、插入4/10，3543有效控制步产生81条真实Replay，4条含成功奖励；CPU原生loss/Adam各1次诊断更新并保存读回。正式在线更新0、Actor控制0、ready=false；尚未证明在线收益。Stage1仍停258，自动长训已取消。见[RLT_REAL_REPLAY_ACCEPTANCE_REPORT.md](RLT_REAL_REPLAY_ACCEPTANCE_REPORT.md)。以下为按日期保留的历史记录。

当前阶段（2026-11-10T03:12:24.022900+00:00）：用户要求先验收中期结果，Stage1已停止并完整保存到258，自动1000/3000接续已取消。250次模型固定5开发种子自主成功1/5，抓取/Gate均1/5；尚未验证在线RL收益。见[RLT_INTERIM_ACCEPTANCE_REPORT.md](RLT_INTERIM_ACCEPTANCE_REPORT.md)。以下旧状态均按其时间理解，不代表仍在运行。

# RLT 项目阶段总报告

阶段快照：Original checkpoint250，核对时间2026-11-10T02:38:33.638009+00:00。后续250→500已实际恢复并继续运行；项目仍在进行，当前优先补齐原始方法基线。

我们想验证的是：机器人能否先从示范学会基本操作，再通过自己的交互经验继续进步。**目前已验证部分工程环节，也找到了一份能自主完成任务的公开SFT模型；还没有证明在线强化学习带来了超出模仿学习的收益。**

## 现在做到哪一步

| 工作 | 当前状态 | 能说明什么 |
|---|---|---|
| 独立的原始RLinf工作区 | 已建立并固定版本，历史改动和日志均保留 | 原始基线与本地改进可以分开审计 |
| 原始Stage1示范训练 | 已完整保存并审计到250次调用；250→500同轨迹训练继续运行 | 本段训练、保存和恢复通过；完整3000次尚未完成 |
| 原始模型的离线验证 | step10/50/250在同80个固定验证窗口完成比较 | 相较50，250的动作flow loss下降59.41%，RL Token loss下降68.57%；不等于抓取或成功率提升 |
| 原始模型的采样动作检查 | 同80窗口、每项3组配对噪声，完成实际动作预测 | 夹爪MAE下降，但关节MSE与夹爪方向错误增加；尚无闭环能力结论 |
| 公开SFT模型的自主操作 | 固定5个开发种子，5/5抓取、进入原Gate并插入成功 | 当前原生仿真和该模型的执行链路可以完成任务 |
| 同权重VLA/RLT推理检查 | 5个保存的真实reset观测、3组噪声，两条路径动作最大差0 | 在本次输入下，额外特征提取没有改写Reference动作 |
| 正式Original Stage2在线学习 | 尚未开始 | 需要先验收自训Reference与真实Replay产出 |
| 改进方法与双UR3迁移 | 尚未验收 | 历史探索不能替代原始基线与公平对照 |

第250次训练batch的总loss为0.780926，动作loss为0.014978，RL Token重建loss为0.765947；实际LR为1.245e−5、裁剪前梯度范数为1.647614。本段51–250的200条更新与双卡原始日志逐项一致。250模型已完整保存并通过检查，后续训练已恢复；当前仍没有该模型的自主操作评估。固定验证集动作flow loss为0.0150241、RL Token loss为0.746952。可查看[250次阶段曲线](figures/original_stage1/snapshots/optimizer_calls_250_20261110/training_validation.png)和[实时训练数据](rlt_original_stage1_training_curve.csv)。

这里的Original step250来自新建的独立全模型训练轨迹，不是早期冻结VLM的小预算模型。早期模型的0/20、条件任务的成功结果、合成数据上的参数更新，都有保留，不能混成当前Original的最终结果。

## 当前采用什么学习方法

复现对象是RLinf的π₀.₅ + RLT ManiSkill示例。它与RLT论文中的实体机器人实验需要分别描述。

第一步是示范训练：训练VLA的动作能力，同时训练RL Token把VLA中间视觉语言表示压成较小特征。当前Original训练范围包括VLM、Action Expert和RL Token，沿用官方方法的全模型训练目标。

第二步才是在线强化学习：冻结第一步模型，让它提供RL Token特征、机器人自身状态和参考动作块。轻量Actor生成动作块，Critic评估动作价值；Actor同时受到参考动作的模仿约束和Q目标影响。真实交互写入Replay后更新Actor/Critic。当前采用固定源码的原生Actor-Critic实现，保留原来的Gate、稀疏奖励和预热条件。

当前预定的1000步特征模型也提供默认参考动作；3000步专家只在预热完成且训练环境请求干预时接管，不会自动替弱Reference完成冷启动抓取。这个分工已由原版源码和7种CPU路由检查核对，见[RLT模型分工](RLT_ORIGINAL_MODEL_ROLES.md)。该接口检查没有产生真实Replay或在线更新。

当前任务是单臂PegInsertionSideWideClearance，动作是10步×8维关节增量控制。Qwen Planner和双UR3衣物任务没有接入这一轮。

## 哪些是原始复现，哪些是工程适配和算法改动

| 类别 | 已有工作 | 当前可作的结论 |
|---|---|---|
| 原始方法复现 | 固定官方源码、全模型Stage1训练、原生推理和训练模块检查 | 已完成部分训练与接口验收，完整任务在线收益尚未复现 |
| 工程与数据协议适配 | 360/40数据划分、train-only统计、多卡FSDP、小micro batch累积、checkpoint与资源检查、关闭compile | 使现有A40资源能运行，并提高可追溯性；这些差异需明示，不能称完全照搬官方运行配置 |
| 历史本地算法探索 | Expert初始化、成功示范BC、动态/固定Q、动作约束和Forward-Span | 属于独立适配或改进实验；目前没有证明新增在线Q学习优于BC-only。Forward-Span扩展已停止 |

公开SFT模型是独立的辅助能力对照。它没有RL Token，使用自己的完整400示范统计，训练预算和划分未知；名称中的8000只是发布者的标签。其5/5不是我们的Original结果，也不能外推为总体100%成功率。

已完成的10/50离线采样结果有好有坏：50步模型的夹爪平均绝对误差更低，但关节均方误差更高，张开夹爪指令也更容易出错。训练loss与真实动作采样误差是不同指标；目前不能断言自主抓取变好或变差，仍需固定checkpoint的真实闭环评估。

## 当前真正没解决什么

首先，原始自训Reference还没有完成预定训练和自主操作门槛评估。早期弱策略无法抓取、到不了Gate，Stage2就没有有效Replay，Actor/Critic也无法进入正常学习。公开SFT的成功说明任务本身可被已适配VLA完成，但尚未因果区分训练预算、数据统计、训练目标等因素。

其次，全模型训练成本较高。当前两张A40每次更新约4.4分钟，显存接近满载。3000次更新约需9天纯训练，原计划按10–12天安排。现在是在持续计算，并非训练进程卡死。运行中的配置和脚本保持冻结。

最后，在线学习的独立收益仍未证明。历史Expert初始化任务中，动态Q与BC-only在开发对照中同为8/10，在探索集合中同为3/5；固定Q也能复现局部一步改善。这些结果尚不能支持“价值网络在线学习使操作更好”的结论。

推理一致性检查只覆盖reset状态，不能排除后续接触阶段的问题，也没有检验RLT联合训练目标是否影响策略质量。

## 接下来怎么推进

1. 继续同一条Original Stage1轨迹，先验收预选的1000-update特征模型，再完成3000-update较强模型。checkpoint选择不根据测试成功率临时更改。
2. 用固定种子检查自主抓取、Near-hole、原Gate、成功率及动作/状态异常。1000模型能否自己到Gate是关键；如失败，如实记录，不用Expert送到Gate冒充完整任务复现。
3. Reference合格后，用原始Stage2机制验收真实Replay、正常在线更新和Actor实际接管。原生Replay阈值为每learner10000、预热30000次更新；10/20回合短测不能直接代表走完整个预热。完整预算要根据真实Gate产出和吞吐量确定。
4. 冻结原始基线，再选一个有证据的失败机制研究。改进方法要与相同条件的BC-only、Original RLT和必要消融比较，检验独立在线收益。
5. 方法与环境稳定后迁移训练框架到Isaac双UR3。当前衣物任务还缺完整随机reset、统一step/reward/done、可靠RGB-D和相机标定、更多完整动作级示范及安全验收。单臂模型不能直接当双臂14D策略使用。

GPU规则为只使用已授权且实际空闲的物理GPU0、1、3，GPU2禁用；不抢占他人进程、不修改系统环境或UR3核心工程。所有实验与新文件保留在本实验目录。


100次调用的[训练与固定验证曲线](figures/original_stage1/snapshots/optimizer_calls_100_20261109/training_validation.png)及CSV、绘图代码、配置和SHA已独立存档。该100次快照最后一个训练batch的VLA/RLT loss为0.024496/1.090738，实际学习率4.95e−6、梯度范数1.89747。曲线只表示训练目标变化，验证仍只有step10/50；没有补写step100成功率，也没有额外保存step100模型。

新增的[200次训练曲线快照](figures/original_stage1/snapshots/optimizer_calls_200_20261109/training_validation.png)已保存CSV、绘图代码、配置、summary、PNG/PDF和独立读回记录，100次快照原样保留。训练点到200，验证点仍只有10/50；没有额外保存step200模型、运行评估或补写成功率。

## 查看证据

- [原始实现与本地差异](RLT_ORIGINAL_IMPLEMENTATION_DIFF.md)
- [Original复现记录](RLT_ORIGINAL_REPRODUCTION_REPORT.md)
- [公开SFT模型自主成功的记录](RLT_PUBLIC_SFT8000_CAPABILITY.md)
- [Original实际采样动作检查](RLT_ORIGINAL_STAGE1_ACTION_PREDICTION.md)
- [同权重推理路径检查](RLT_ORIGINAL_REFERENCE_INFERENCE_AUDIT.md)
- [原生Stage2协议与真实预热预算](RLT_ORIGINAL_STAGE2_PROTOCOL.md)
- [Isaac双UR3迁移审查](RLT_TO_ISAAC_DUAL_UR3_TRANSFER.md)
- [实验登记表](RLT_EXPERIMENT_REGISTRY.csv)

本文是阶段汇总，具体运行以日志、配置和checkpoint为准。整理前的逐时记录已原样存档至 `artifacts/original_rlt_20261109/report_snapshots/RLT_FINAL_REPORT_before_consolidation_20261109T145753Z.md`，历史失败和中间结果没有删除。


### 2026-11-10T00:31:29.295896+00:00补充：loss下降确有真实动作维度贡献，但尚非任务能力

新增D051逐维核对：step10→50的原生VLA loss下降，只有0.1672%来自填充项，其余主要来自实际使用的关节/夹爪flow目标改善。80窗口历史loss完整精确复现。此前ODE采样关节误差变差仍保留，不能用本轮loss结果否定它；自主抓取和在线RL收益仍待真实评估。本轮无新物理、Replay或optimizer，训练/评估模型选择不变。详见RLT_ORIGINAL_STAGE1_FLOW_LOSS_AUDIT.md。


250阶段新增的是同轨迹训练、checkpoint保存/恢复和原生flow目标验证，没有新增自主操作或正式Original Stage2。250次训练与10/50/250固定验证的CSV、配置、代码和图片已冻结在`figures/original_stage1/snapshots/optimizer_calls_250_20261110/`；历史负结果保留。完整核验见Original复现报告D052阶段和`artifacts/original_rlt_20261109/stage1_segment250_delivery_20261110/`。


## 2026-11-10T02:52:11.382312+00:00：离线动作预测的阶段补充

250次Original模型完成241次原生ODE预测；独立CPU读回全部预测与Parquet/噪声/SHA通过。固定80窗口的关节MSE从50次0.036038244降至0.014156027（下降60.72%，71/80窗口更低），夹爪方向88.167%→94.458%，请求超范围比例3.78125%→6.28125%。结果是示范状态下离线预测，不是自主抓取、Gate、Success或在线收益。GPU3运行134.410秒、峰值10771.375MiB，0新物理/Replay/optimizer。CPU读回v1误读source_head字段，v2仅改为从manifest读取，失败原件保留。不改变1000/3000模型选择和原生评估条件，不进入Stage2。

报告：[RLT_ORIGINAL_STAGE1_CHECKPOINT250_ACTION_AUDIT.md](RLT_ORIGINAL_STAGE1_CHECKPOINT250_ACTION_AUDIT.md)；独立原始数组读回：artifacts/original_rlt_20261109/action_prediction_step250_comparison_v2/independent_readback.json。
