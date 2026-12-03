# UR3 双臂传送带衣服展平：交接包

交接人：陈光宇 → 刘丽佳。日期：2026-11-09。
要你做的事写在 `任务方案.md`。Isaac Sim 怎么装、我们踩过哪些坑，写在 `环境安装与注意事项.md`。

## 0. 这是什么

两台 UR3 机械臂（每只手是 DH AG-105 两指夹爪）站在一条窄传送带旁边：带宽 0.38 m，以 0.05 m/s 往前走。
一团揉皱的衣服随带子过来，机械臂要在它走出工作区之前把它拎起来、拉开、平铺在带上。动作由我们写的脚本专家来做，有两种放法：

- **动作 B**：两手拉开后往前（远离机械臂）扬一下，再往回铺到带上。
- **动作 C**：两手拉开后往里（往机械臂这边）往上扬一下，再快速往下放，一边放一边往外扫，衣服从近侧铺到远侧。比 B 快约 0.7 s。

这个包里有：

- 场景，含 Isaac Lab 快照；
- 我们的环境和专家代码；
- 8 件 LeHome 衣服，以及 LeHome 的衣服库和布料贴图；
- B 和 C 跑出来的全部回合；
- C 的清洗标签，以及 59 条干净示教；
- 检查数据的网页，只含 B 和 C；
- 造新数据、加新衣服、清洗的工具。

**Isaac Sim 环境不在包里。**

## 1. 包里有什么

交接包分成 3 个压缩包，解压到同一个目录，就是下面这个样子：

| 目录 | 内容 | 在哪个压缩包 |
|---|---|---|
| `README.md`、`任务方案.md`、`环境安装与注意事项.md` | 这几份说明 | 核心包 |
| `env.sh` | 路径变量，所有脚本先 source 它 | 核心包 |
| `env/` | Isaac 环境的版本记录：`constraints.txt`、`pip_freeze_cgy_isaac61.txt`、`setup_e15_isaac61_参考.sh` | 核心包 |
| `code/UR3_Conveyor_Scene/` | 原始场景包：UR3、夹爪、传送带、相机、Isaac Lab 快照。它自己的说明在 `README_中文.txt` | 核心包 |
| `code/fast_manipulation/fm/e15/` | 我们的环境 `e15_env.py`、专家 `e15_expert.py`、录像说明 `e15_demo_info.py`、衣服转换等 | 核心包 |
| `code/scripts/` | `e15_run.sh`（跑一条）、`e15_batch.sh`（一张卡并行跑一个清单）、`e15_make_demo.sh`（做录像）、`video_gallery.py`（网页） | 核心包 |
| `code/tools/` | 造数据和清洗的工具：`make_jobs.py`、`post_batch.sh`、`label_runs.py`、`e15b_body.py`、`add_garment.sh` 等（第 8 节） | 核心包 |
| `data/fast_manipulation/e15/` | 场景布局和机械臂初始姿态（`e15_layout_camA2.json`、`e15_home.json`） | 核心包 |
| `data/fast_manipulation/e15b/` | 转好的衣服。现在用的 8 件见第 4.4 节，另外是早期试过的几个版本 | 核心包 |
| `data/fast_manipulation/lehome/asset_challenge/` | LeHome 的衣服库和布料贴图，加新衣服用。四类各 12 件，LeHome 自己分成 10 件 Seen、2 件 Unseen | 核心包 |
| `runs/fast_manipulation/e15c/` | 动作 C 的全部回合，425 条；清洗标签和名单；录像 | C 数据包 |
| `runs/fast_manipulation/e15b/` | 动作 B 的全部回合，约 1300 条；录像 | B 数据包 |
| `runs/video_gallery/` | 建好的检查网页：索引和缩略图 | 核心包 |
| `reference/training/` | 我们训 π0.5、GR00T N1.7 用的配置和脚本，只当参考，路径是我们集群的 | 核心包 |
| `docs/` | B、C 的实验记录，记了每一轮试了什么、结果怎样；还有最早的展平方案和记录 | 核心包 |

旧回合里的清单和 report.json 写的是我们服务器的绝对路径（`/home/user1/workspace/chenguangyu/...`），只是记录，不影响看数据。
你新跑的回合都用你自己的路径。

## 2. 第一次用

```bash
export E15_PKG=/你解压的地方/ur3_conveyor_handoff
export E15_PY=/你的 Isaac Sim 6.1 环境/bin/python
source $E15_PKG/env.sh
```

冒烟：跑一条和我们完全一样的 C。用短袖 ts3、种子 225；我们这条 4.93 s 做完，衣身展平率 1.03。

```bash
python3 $CODE_ROOT/tools/make_jobs.py --action C --garments ts3 --seeds 225 --out $RUNS/fast_manipulation/e15c/smoke
GPU=0 PAR=1 bash $CODE_ROOT/scripts/e15_batch.sh $RUNS/fast_manipulation/e15c/smoke/jobs_a.txt $RUNS/fast_manipulation/e15c/smoke
```

跑完看 `smoke/ts3F_s225/main.mp4`，再和我们的 `e15c/d01/ts3F_s225/main.mp4` 比一下。
同一个种子重跑，衣服团不会一模一样，因为物理不完全可复现，所以展平率差一点是正常的；动作的样子应该一样。
要确认环境装对了，按组比：比如跑 48 条，看做完时间和干净率是不是和我们差不多（第 4.2 节）。

## 3. 动作 B 和动作 C

两种动作的前半段一样，大约 2.9 s：

1. 左手在衣服团上找衣身的左上角（上衣）或腰头的角（裤子）。找不到就找肩或腰头点，再找不到就抓最高点、之后再换手。
2. 左手拎起来，挂到工作区中间：离带面 0.28 m，0.6 s 拎好。衣服整件垂下来。
3. 左手一往上拎，右手就同时出发，在空中抓衣身的另一个上角，大约 2.8 s 合爪。
4. 两手拉开，0.5 s。

后半段不一样：

- **动作 B**（b39 的 P 那套，是最好的快 B）：往前扬再往回铺。两件短袖上做完一件中位数 5.6 s（b37 w、b38 w、b39 P 合起来 36 条）。
- **动作 C**（c03 的 F 那套）：往机械臂这边扬 16 cm、往上 4 cm，用 0.25 s；接着快速往下放，最快 1 m/s，同时往外扫到离机械臂 0.50 m；手真的到了带面才松手。两件短袖上做完一件中位数 4.9 s。

两种都是做完以后两手抬起来停住。

**参数**：都写在 `e15_env.py --expert` 后面那一串里，同名的以最后一个为准。动作 C = 动作 B 那串后面加上
`,q_back=1,toss_dy=0.16,toss_h=0.04,t_toss=0.25,toss_v=1.0,toss_dy2=-0.3,toss_tol=0.02`。
`code/tools/job_templates.json` 里存着 8 件衣服的原始参数行，是从我们真正跑过的清单里抽出来的，打包时逐字核对过。

**主要的失败**（C，两件短袖，321 条）：

- 拉开时衣服对折着挂（约 2/3 的回合），铺下去就不平，这是展平率不够的主要原因。我们查过、也试过在等右手时拖着走，都没解决。
- 右手抓空、重抓，或者走了换手那条路，时间就超过 5.5 s。
- 两次都没抓住，专家放弃。

主视角是镜像的：画面里右臂在左边，衣服从右往左走。

## 4. 数据

### 4.1 一条回合的目录里有什么

拿 `e15c/d01/ts3F_s225/` 举例。目录名 = 衣服短名 + 字母 + 种子，C 用字母 F。

| 文件 | 内容 |
|---|---|
| `main.mp4` | 主相机 D435i，640×480，30 帧/s。录像从带子开动开始，揉团那几秒不录 |
| `wrist_left.mp4`、`wrist_right.mp4` | 两个腕部相机 D405，320×240，30 帧/s |
| `overview.mp4` | 旁观视角，960×544。不是机器人的相机，只用来看，**不要放进模型的观测** |
| `joints.npz` | `q`：(帧数, 2 只手, 10 个关节)，和录像逐帧对齐。左手在前；每只手是 6 个臂关节加 4 个夹爪关节，名字见 `joint_names`。<br>`frame_tick`：每帧对应的仿真步号，一步 1/90 s。<br>`q_cmd`、`width_cmd`：每 3 步一次（30 Hz）下发的关节目标和夹爪开口；`cmd_tick` 是它们的步号，从仿真一开始就记，比画面多出开头一段，用 tick 对齐 |
| `report.json` | 结果：`final_phase`（`done` 是做完了）、`expert_log`（每一步发生在几秒，比如 `closed`、`spread`、`fling`、`cdrop`、`done`）、抓取记录、开局信息 |
| `body.json` | 衣身展平率 `body_coverage`：俯视 1 cm 格子，只数衣身的顶点，不算袖子；裤子算整条。终态 ÷ 平铺模板，1.0 = 和平铺一样，被拉开时可以超过 1 |
| `cloth_track.npz`、`final_cloth.npz` | 衣服的形状，每 1/3 s 一次，以及终态 |
| `trace.json`、`expert_params.json`、`run.log` | 专家每步的目标和实际位置、这条用的全部参数、日志 |

一条约 10 MB。

### 4.2 动作 C（`runs/fast_manipulation/e15c/`）

| 批次 | 条数 | 是什么 |
|---|---|---|
| `c01`、`c02` | 56、24 | 平铺开局，只看放衣服那一段，8 件衣服。试了竖直放（会堆成一团）、往外扫（F，就是现在的 C）、斜着往里铺（跟不上）。**不是任务数据** |
| `c03`、`c04` | 12、24 | 两件短袖、衣服团开局的 C（F） |
| `c05`、`c06` | 12、12 | 等右手时拖着走（开了 `q_drag`），没用，**不算 C 的数据** |
| `d01`、`d02` | 96、189 | 专门造干净示教的两批，参数同 c03 F，只换种子。d02 有 9 条仿真没跑完 |
| `demos/` | | 录像：`clean_*` 是干净示教，`dirty_*` 是清洗时要扔掉的典型例子，其余是各轮试验的例子 |

清洗结果（`label_runs.py`，c03、c04、d01、d02 的 321 条）：

| 标签 | 意思 | ts3 | as | 合计 |
|---|---|---|---|---|
| `clean` | 干净：5.5 s 内做完、衣身展平率 ≥ 0.8、中间没有卡顿 | 32 | 27 | **59** |
| `stall` | 时间和展平率都够，但中间两只手同时停住超过 0.2 s、又接着动（卡顿） | 1 | 0 | 1 |
| `not_flat` | 5.5 s 内做完，但展平率 < 0.8（多数是挂成对折） | 69 | 66 | 135 |
| `slow` | 做完了，但超过 5.5 s（抓空重抓，或者换手） | 21 | 20 | 41 |
| `grasp_fail` | 没做完：一只手两次都没抓住，放弃 | 31 | 45 | 76 |
| `sim_error` | 仿真没跑完（启动时渲染报错，或者进程被结束），没有 report.json | 7 | 2 | 9 |

- `e15c/labels_v1.tsv`：每条的标签和原因。
- `e15c/train_clean_v1.tsv`：59 条 clean，**训练用这个**。
- `e15c/clean_v1.tsv`：之前按"5.5 s 内、≥ 0.8"挑的 60 条，没查卡顿。比 59 条多出的那条是 `d02/ts3F_s291`，中间停了 0.33 s。

"卡顿"在别的标签里也有：36 条中间停住超过 0.2 s，其中 25 条是 grasp_fail、10 条是 slow，都是抓空以后停下来等、再重试。
这 59 条干净的做完一件中位数 4.9 s（4.63–5.20 s），衣身展平率中位数约 0.91（0.80–1.07）。
做完以后录像还会多录约 2 s，两手停着不动（`tail_s`），转成训练数据时要剪掉。

**测试集不能这样挑。** 闭环测试是模型自己在新的衣服团上做，挂成对折、抓空都是它自己碰上的，要全部算。只有训练集和离线验证集用干净的（见任务方案）。

### 4.3 动作 B（`runs/fast_manipulation/e15b/`）

B 是 11-01～11-05 一轮轮调出来的，约 1300 条回合，大部分是调参过程。要紧的几批：

| 批次 | 是什么 |
|---|---|
| `b39` 的 P | 最好的快 B（参数行就是 `job_templates.json` 里的 B），8 件衣服各 9 条，共 72 条 |
| `b37`、`b38` 的 w | 快 B 之前最好的那套，两件短袖 |
| `b26` | 新转的 6 件衣服（长袖、长裤、短裤）第一次跑 |
| `flat_*` | 各件衣服的平铺模板（静止形状放到带上落平） |
| `demos/` | 75 条录像 |

每一轮试了什么、为什么，看 `docs/E15B_UR3传送带展平B/实验记录.md`。B 的展平标准是衣身展平率 ≥ 0.9。C 的干净示教是 ≥ 0.8，这是光宇 11-07 定的：保证速度，展平度不过分要求。
实验记录里的"用户"就是光宇。

### 4.4 衣服（`data/fast_manipulation/e15b/`）

都从 LeHome 的衣服库转来，衣长要放得下 0.38 m 的带宽。

| 短名 | 目录 | 类 | 大小（宽 × 长，m） |
|---|---|---|---|
| `ts3` | `top_short_tshirt3` | 短袖（LeHome Tshirt3） | 0.21 × 0.30 |
| `as` | `tshirt231tx` | 短袖（LeHome Top231） | 0.29 × 0.32 |
| `tl010` | `top_long_010` | 长袖（TNLC_010） | 0.50 × 0.29 |
| `al` | `long0` | 长袖（TCLC_002，场景包原来那件） | 0.52 × 0.33 |
| `pl095` | `pant_long_095` | 长裤 | 0.17 × 0.32 |
| `pl053` | `pant_long_053` | 长裤 | 0.20 × 0.35 |
| `ps050` | `pant_short_050` | 短裤 | 0.22 × 0.33 |
| `ps089` | `pant_short_089` | 短裤 | 0.22 × 0.31 |

一件衣服的目录里有：

- `garment.usdc`；
- `keypoints.json`：6 个角、领口或腰口一圈、下摆两角，以及类别和中文名；
- `rest_world.npz`、`rest_belt.npz`：静止形状；
- `flat.npz`：平铺模板；
- `textures/`。

加新衣服用 `code/tools/add_garment.sh`（第 6 节）。

## 5. 检查数据的网页

```bash
source $E15_PKG/env.sh
python3 $CODE_ROOT/scripts/video_gallery.py serve --port 18765
# 在远程机器上跑时，在自己电脑上开隧道：ssh -L 18765:127.0.0.1:18765 <那台机器>，再打开 http://localhost:18765/
```

- 网页里有两个来源："UR3 传送带展平 B"和"UR3 传送带展平 C"，可以按来源、成功或失败筛选。
- 每条录像上排是主视角和旁观，下排是右腕和左腕，说明文字写了这条的时间线和展平率。
- `env.sh` 里设了 `GAL_ONLY=e15b,e15c`，所以只扫 B 和 C。
- `post_batch.sh` 做完新录像会自动重建索引，刷新网页就能看到。
- 只用标准库和 ffmpeg，不用激活环境。

## 6. 造新数据

一个完整的例子：两件短袖各 96 个种子跑 C，分成 4 个清单，用 4 张卡。

```bash
source $E15_PKG/env.sh
B=$RUNS/fast_manipulation/e15c/l01
python3 $CODE_ROOT/tools/make_jobs.py --action C --garments ts3,as --seeds 400-495 --lists 4 --out $B
for t in a b c d; do                      # 一张卡一个清单，每张卡同时跑 3 条
  tmux new -d -s e15_l01_$t "GPU=<卡号> PAR=3 bash $CODE_ROOT/scripts/e15_batch.sh $B/jobs_$t.txt $B > $B/batch_$t.log 2>&1"
done
# 跑完（batch_*.log 里出现 __BATCH_DONE__）：
bash $CODE_ROOT/tools/post_batch.sh v2 e15c/c03 e15c/c04 e15c/d01 e15c/d02 e15c/l01
```

`post_batch.sh` 做这几件事：

1. 算展平率；
2. 打清洗标签，写到 `e15c/labels_v2.tsv`；
3. 写训练名单 `e15c/train_clean_v2.tsv`；
4. 给新的干净回合做录像，并重建网页。

- **速度**：一张 L40S 约 60 条/小时。
- **产出**：两件短袖上 C 约 19% 是干净的，所以 100 条干净的 ≈ 530 条回合 ≈ 9 卡时。别的衣服还没在衣服团开局下跑过 C，干净率要先测（任务方案 1.2）。
- **中途停了**：同样的命令再跑一次，已经有 report.json 的会跳过。启动时渲染报错的那几条也是这样补跑。
- **种子**：我们用过 150–167、200–343，你新造的从 400 起，免得和我们的重名。

**加新衣服**：

```bash
GPU=0 bash $CODE_ROOT/tools/add_garment.sh top_short_004 \
  $T3_DATA/lehome/asset_challenge/objects/Challenge_Garment/Release/Top_Short/Top_Short_Seen_2 Fabric079
python3 $CODE_ROOT/tools/make_jobs.py --action C --new ts004:$T3_DATA/e15b/top_short_004:top --seeds 400-405 --out $RUNS/fast_manipulation/e15c/g01
```

`add_garment.sh` 做 4 步：

1. 转网格；
2. 换布料贴图；
3. 把静止形状放到带子中间；
4. 做平铺模板，要 GPU，约 1 分钟。

裤子的 kind 写 `pant`：专家改抓腰头的两个角。新衣服先跑 6 条左右看录像，再放大批。

## 7. 已知的问题

- **同一个种子 ≠ 同一个衣服团**：揉团的过程一样，落下来的团每次差 1–2 cm。比较两种做法要按组比，别按种子一对一配。
- **动作 C 最后两只手停在衣服上方**，会挡住主视角的一部分。
- **清洗规则是按我们的专家定的**："两只手同时停住"对专家很准，对模型做的回合不一定合适。模型有时会犹豫，要另外看。
- **别的衣服的专家参数**：现在的 B 参数在 8 件衣服上都跑过（b39），C 只在两件短袖的衣服团开局上系统跑过。长袖、裤子用 C 的效果还不知道。

## 8. 代码地图

| 文件 | 做什么 |
|---|---|
| `fm/e15/e15_env.py` | 环境：搭场景、揉团、传送带、绑顶点抓布、相机录像、写 report / joints / cloth_track。参数看 `--help` |
| `fm/e15/e15_expert.py` | 脚本专家：`strategy=quick` 是 B，加 `q_back=1` 是 C。参数默认值在文件开头的 DEFAULTS |
| `fm/e15/e15_demo_info.py` | 给录像写中文说明（每一步几秒、展平率、哪里跟不上） |
| `fm/e15/e15b_make_garment.py`、`e15b_texture.py` | LeHome 衣服 → 这个仿真用的衣服；换布料贴图 |
| `scripts/e15_run.sh` | 跑一条：设好 Isaac 的环境变量（`--viz kit`、RTX 实时光照、EULA），再调 `e15_env.py` |
| `scripts/e15_batch.sh` | 一张卡上按清单并行跑，跳过已经跑完的 |
| `scripts/e15_make_demo.sh` | 四路录像拼成一个，写说明，重建网页 |
| `scripts/video_gallery.py`、`video_gallery.html` | 检查网页 |
| `tools/make_jobs.py`、`job_templates.json` | 生成清单 |
| `tools/post_batch.sh` | 一批跑完后的整套处理 |
| `tools/e15b_body.py` | 衣身展平率 → `body.json` |
| `tools/label_runs.py` | 清洗标签 |
| `tools/pick_clean.py` | 只按"5.5 s、0.8"挑，不查卡顿；`clean_v1.tsv` 就是它挑的 |
| `tools/make_clean_demos.sh`、`make_dirty_demos.sh` | 给名单里的回合做录像 |
| `tools/add_garment.sh` | 加新衣服 |
| `tools/fold_cause.py`、`c04_speed.py`、`e15c_pilot.py` | 我们查"挂成对折"、看每一步耗时用的分析脚本，路径可能要改 |
