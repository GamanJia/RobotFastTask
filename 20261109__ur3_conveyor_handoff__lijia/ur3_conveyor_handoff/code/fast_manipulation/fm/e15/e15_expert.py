"""E15 脚本专家（特权信息：直接读布料每个顶点的位置）。每个控制周期（30 Hz）给出两台臂的目标 TCP 位置、夹爪开口、
夹爪倾角；姿态和逆运动学在环境里算（e15_env.py：手指朝下再往外倾 tilt 度、闭合方向水平）。

为什么要倾斜：手指笔直朝下时，右臂在带子中线附近只够得着 x ≥ 0.10，提到带面上方 0.3 m 更是哪个姿态都够不着
（10-27 第 B 步第一版就是这样失败的：IK 一直解不出来，手停在半路）。往外倾 25–45° 以后，右臂能伸到 x ≈ -0.25，
能提到带面上方约 0.2 m（docs/E15_UR3传送带衣服展平/实验记录.md 的可达表）。

策略（"拽旗子"：让带子帮着把衣服拉开）：
1. wait：按带速推算，右手要在 x = grab_x 合上爪（衣服团后端 + 5 cm 的地方），提前 t_app + t_desc 出发，
   这时候衣服还在左臂跟前。
2. 同一时刻挑好两只手的点，都在衣服团后端：
   - 右手：远侧（y ≈ y_right）一个鼓起来的褶（比带面高 min_ridge 以上，露在最上面）；
   - 左手：近侧（y ≈ y_left），平铺状态下离右手那一点约 d_pair，**合爪时不能在右手的下游**（x ≤ 右手 + 2 cm）。
     右臂伸到远侧时，前臂横在近侧上方；左手要是往下游走，就从右臂底下钻过去，两台臂撞上（10-27 att_s2）。
   每个点都要在预测会经过的位置上解得出 IK（倾角从 25°、35°、45° 里挑最小的）。
3. 每只手：接近（顶点上方 h_app，且指尖高过衣服团最高点 clear）→ 下插（顶点下 dz_grasp，指尖离带面约 2 mm）
   → 合爪（指令宽度 close_w，跟着带速走）→ carry：跟着带速往前走、稍微提起来。
   右手先到、先合爪（左手晚 left_lag 秒出发）。两只手都抓住以前一直跟着带速走，衣服不受拉扯，左手抓的时候衣服就是按带速走的。
   左手抓空（环境报告垫子之间没有布）就张开、重新挑点再抓一次。
4. 两只手都抓住：一起减速停到停留点（同一个 x，两手连线横跨带子），drag：原地不动 drag_s 秒，
   带子靠摩擦把衣服往下游拉开，像旗子一样。
5. lay：两手降到带面上方 h_lay，同时加速到带速；release：张开爪子；up：抬起；back：回待机；done。
时间都按仿真时间（秒，带子开动时为 0）算。

10-27 走过的弯路（细节见实验记录）：
- flag_v1：等右手抓住才挑左手的点。右手一停，衣服绕着右手被带子往下游拖，左手追到右臂底下，两台臂撞上。
- flag_v2：右手近侧、左手远侧，右手迎到近侧上游，正好挡在左臂去远侧的路上。
- flag_v3 / w2 / w4：合爪合到 0（把 0.6 mm 的布从缝里挤出去），或者只靠摩擦，带子一拖就滑走 → 环境里改成顶点绑定。
- att_s0：左手合爪前右手已经把衣服拽动了，左手按测出来的 0.2 m/s 去追，垫子从布上扫过去，抓空。
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter

DEFAULTS = dict(
    grab_x=-0.15,          # 右手合爪的地方（世界 x，m）：越小越"提前"。左臂底座在 x = -0.36，两臂中间是 0
    # 10-27 的版本按衣服团后端到 grab_x 触发，可合爪要再过约 2.6 s（接近 1.5 + 下插 0.5 + 合爪 0.6），
    # 结果 grab_x = -0.12 时右手其实在 x = +0.04 才合上，已经过了两臂中间，算不上"提前"
    y_right=0.42, y_left=0.25, left_lag=0.4,   # 两手抓的那条边在带子上横跨的位置（世界 y）；左手晚出发几秒
    h_app=0.06, dz_grasp=0.02, h_carry=0.03, h_hold=0.05, h_lay=0.016, min_tcp=0.017,   # 相对顶点/带面的高度（m）
    clear=0.03, min_ridge=0.02,      # 接近时指尖比衣服团最高点高多少；抓取点至少比带面高多少（有的话）
    t_app=1.5, t_desc=0.5, t_close=0.4, t_settle=0.2, t_lift=0.6,
    drag_s=2.5, t_lay=0.6, t_release=0.3, t_up=0.5, t_back=1.0,
    open_w=0.10, close_w=0.004, tilts=(25.0, 35.0, 45.0), d_pair=0.20, left_retries=1,
    band=0.12,             # 挑点的范围：右手在衣服团中线往远侧 1–band、左手往近侧（y_right / y_left 只是停留点，不是挑点的范围；
                           # 10-28 batch_hem 把停留点当挑点范围，拉宽到 0.21 / 0.46 以后在衣服团边上找不到点，一半回合 no_pick）
    edge=0.02,             # 挑点时奖励布料的边（下摆、袖口、领口的边界顶点 1 cm 内）：边上通常只有一两层，抓得开（相当于高 1 cm）
    lay_move=0.0,          # 0 = 放下时两只手原地不动往下放到带面（带子把两手之间那片布顺势铺平）再松手；1 = 10-27 的做法：
                           # 一边放一边加速到带速。两手之间那片布是悬着的，松手后往前折回去，覆盖率一下掉 0.15（batch_v3 wide_s4：0.80 → 0.65）
    thin=1.0,              # 挑点时罚"厚"：周围 1.5 cm 内的顶点越多（布叠得越多）扣分越多；抓一大坨布，带子拖不开（batch_hem wide_s2：591 个顶点）
    pick_every=0.3,        # 够不着就等衣服往前走一点再挑（秒），衣服团后端过了 retry_until 还挑不到才放弃
    retry_until=0.10,
    strategy="flag",       # flag：两手抓后端、原地拽；pull：右手抓前端往自己那边拉、左手抓拖在后面的尾巴，顺着带子拉开再放下；
                           # lift（10-28 用户给的参考录像 conveyor/传送带叠衣服.mp4）：一只手抓衣服团最高点拎起来，衣服垂下来，
                           # 另一只手抓垂到带面上的下端，两手一起提起、左右拉开，衣服靠重力垂开展平，再放到带上
    grab_x_lift=-0.26,     # lift：上游那只手（左手）合爪的地方（世界 x），衣服一到左臂跟前就拎
    h_lift=0.30, y_lift=0.34, t_lift_hang=1.4, t_hang_settle=0.7,   # lift：拎到带面上方多高、拎到哪个 y、拎上去用几秒、挂着等几秒
    t_app_bottom=0.8,      # lift：右手抓下端的接近时间。左手拎的时候右手先到下端上方候着（ready），用户嫌右手伸过去太慢（10-28 晚）
    cuff_bonus=0.08,       # lift：左手挑点时，袖口附近（平铺时 4 cm 内）的点加分（相当于高 8 cm）：两手抓两个袖口，衣服挂开最宽
    h_fling=0.05, t_fling=0.35,             # lift：放下前先把衣服往上扬一下（参考录像的动作），再快速往下、往机械臂那边收着放平
    # 第一下拎 0.30 m：下端还贴着带面，很快被拖出一截给右手抓（batch_lift7 6 个里 5 个成）。拎到 0.38–0.45 m 时衣服整件悬空，
    # 拖不出那一截，左手要一格一格往下放，6 个里只成 3 个（batch_lift8）。两只手都抓住以后再一起提到 h_spread（倾 60°）挂开
    # y_lift 0.34：挂在带子靠机械臂这一半，拖出来的那一截右手够得着。挂在 0.40 时那一截跑到远侧，右手常常挑不到（batch_lift9 6 个里 3 个没抓到）
    tilts_high=(35.0, 45.0, 60.0),          # lift：拎高、拉开时可用的倾角。倾 60° 能拎到带面上方约 0.42 m（35° 只有 0.28 m），
                                            # 衣服基本整件垂下来，像参考录像那样（10-28 用户：要复现录像里的动作）
    # 挂着等 1.8 s：衣服下端贴着带面那一截被带子往下游拖出来，右手抓这一截的末端，离垂着的那片布远，能从上面下爪。
    # 只等 0.5 s 时这一截才 5 cm 长、就在垂着的布底下，右手要从布上方（1.35 m）绕下来，够不着（batch_lift1 的 3 个回合都没抓到）
    h_spread=0.34, y_spread=0.45, sep_max=0.42, t_spread=1.3, t_hang=0.4,   # lift：两手提起拉开到多高、多远，拉开用几秒，挂着等几秒
    # y_spread 放到带子远侧：衣服垂在远侧，放下时两手往机械臂这边收约 0.2 m，整片布顺势铺开（参考录像那样）。
    # 原来 0.38 → 0.30 只收 8 cm，往下放 0.25 m，布叠在自己身上（batch_lift6）
    x_mid=0.0,             # lift：两手拉开以后的中点（世界 x）：两台臂中间，也在主视角正中
    y_lay=0.27, t_lay2=1.1,                 # lift：放下时两手一边往下、一边往机械臂这边（y_lay）移、一边加速到带速（扬起来以后要快）
    kp_bonus=0.04,         # lift：左手挑点时，离衣服"角"（袖口、肩、下摆角；LeHome 的关键点）近的加分（相当于高 4 cm × 角的权重）
    sleeve_pen=0.06,       # lift：左手挑点时袖子上的点扣分（相当于矮 6 cm）
    pair_dist=(0.18, 0.30),  # lift：右手的点离左手那一点（平铺时）多远：两点连线横跨衣身
    # 10-28 batch_lift10：右手抓"被拖出来那一截的末端"，那一截多半是袖子，两手一拉，袖子被拉成一根绳，
    # 衣身团在一头（参考录像里两只手抓的是衣身同一条边的两头，衣身整片垂下来）。现在右手的点：不在袖子上、
    # 平铺时和左手那点差不多一样高（两点连线是横的）、相距 pair_dist
                                            # （0.22 离右臂底座太近，倾 25° 时 IK 解不出来：batch_lift2）
    h_lift_min=0.16,       # lift：衣服整件都离开了带面（没有拖出来的那一截可抓）时，左手一次往下放 3 cm，最低放到这个高度
    v_pull=0.22, t_pull=1.3, h_pull=0.08,   # pull：右手拉的时候平均多快（m/s，带速之外再加的那部分按 smoothstep 走）、拉几秒、提多高
    t_app_tail=1.0,                         # pull：左手去抓尾巴的接近时间（左手离得近；短一点，整个动作留在主视角里）
    d_stretch=0.05, t_stretch=0.8,          # pull：两手都抓住以后再顺着带子拉开多少（m）
    hem=0.0,               # 1 = 两只手优先都抓下摆那条边（平铺时 y 最低 4 cm、|x| < 0.14 的顶点），平铺时左右隔 0.12–0.25 m；
                           # 抓在衣服不相干的两处，带子一拖就拉成"V"字，松手又缩回去（10-28 w1b_s0 的俯视图）
    # close_w：合爪的指令宽度（= 两个夹爪垫之间的实际间隙，m）。合到 0 会把 0.6 mm 厚的布从缝里挤出去；
    # 场景包 UR3 重放抓布时合到 4–6 mm
    # fling2（10-28 用户定的"方案二"，照 DexGarmentLab 的 Fling Tops 分两段；用户的硬要求：覆盖率 ≥ 0.95）：
    # 1) 两只手抓两个肩（衣身最上面那条边的两头），提起来挂开、扬一下，再一边往下放一边往机械臂这边收（x 跟着带速走），
    #    衣服从下摆开始顺势铺在带上，松手。衣服团上找不到两个肩，就先按 lift 拎起来、拉开、放下，再在带上找两个肩；
    # 2) 补救：把平铺的样子（只用衣身配准，可以是镜像：衣服可能翻过来）放到现在的位置上，算每个顶点该在哪；
    #    露在上面、离该在的地方最远的点抓起来、贴着带面拉过去（多半是袖口）。两只手各管一半，补到覆盖率 ≥ cov_goal 或补够 n_fix 次
    x_pick2=-0.10,         # fling2：衣服团中心（按带速预测到合爪那一刻）到这里就去抓两个肩
    kp_tol=0.04,           # fling2：离肩（平铺时）多近、露在上面的点算"肩"
    pair_out=0.0,          # fling2：抓的点从肩往袖口方向挪多远（m，平铺时）；0 = 就抓肩
    pair_min_sep=0.08, pair_min_dx=0.03,   # fling2：两只手合爪的地方至少隔多远（世界，m）、x 方向至少隔多远（左手在上游）
    open_w2=0.05,          # fling2：抓肩、补救时夹爪只张 5 cm。张 10 cm 时两只手得隔 0.12 m 以上，可衣服团上两个肩露出来的地方
                           # 多半只隔 9–10 cm（10-28 batch_f2a：s2 0.094、s4 0.096，s5 0.127 但 x 方向只差 0.045），6 个里只有 s3 抓得了
    x_hang2=-0.03, y_hang2=0.51, h_hang2=0.28,   # fling2：挂开时两手中点的 x、y，TCP 离带面多高（衣身从肩到下摆约 0.25 m）
    t_hang2=0.5,                                 # fling2：挂开以后等几秒再扬
    stage0_lay45=0.0,      # fling2 先走 lift 时，lift 拉开、扬完以后也改成竖直放 + 45° 斜线铺（原来用 lay2 斜着放，衣身挤成一团，
                           # 之后带上常找不到两个肩：batch_t13 先走 lift 的 6 条只有 0.28–0.57），铺完直接按重挂 / 补救往下走
    pre_flag=0.0, t_flag=3.0, v_flag=0.05, h_flag=0.03,   # 1 = 先让带子把衣服拖开：左手抓衣服团上一点（优先肩、袖口，靠上游的），
                                                 # 贴着带面（TCP 离带面 h_flag）以 v_flag 往上游走 t_flag 秒，带子把衣服往下游拖成一长条，
                                                 # 叠着的布被摩擦拉开；松手后再在带上抓两个肩挂、铺。10-27 拽旗子的衣身最平（0.76）
    shake_n=0, shake_amp=0.04, shake_T=0.5,      # fling2：挂开以后先上下抖几下（次数、振幅 m、一次几秒）再扬、再铺。
                                                 # 揉团时叠在一起的布靠布和布之间的摩擦粘着，光挂着、扬一下（往上 5 cm）甩不开：
                                                 # 重挂 3 次铺完也只到 0.64–0.71，平铺开局挂起来铺是 0.74–0.76（batch_t12、batch_flat2）
    y_end2=0.25, t_lay3=1.8,                     # fling2：铺完时两只手（两个肩）大约在哪个 y（挑点时按这里查可达）
    # 铺（10-28 batch_f2a 改）：先竖直往下放（v_drop），衣服最低点碰到带面再沿 45° 斜线往机械臂这边收、往下放（v_diag）——
    # 放下多少就往回收多少，垂着的那段一直竖直，衣身从下摆开始一点点铺平。原来一条斜线从挂开的地方直接放到 y_end2：
    # 开始放的时候下摆还离带面 8–10 cm，碰到带面时手已经往回收了四分之一，剩下 0.17 m 要铺 0.25 m 的衣身，挤成一团（f2_s3 铺完 0.48）
    v_drop=0.15, v_diag=0.15,
    y_min_lay=0.25,        # 斜线铺完两只手最多收到哪个 y（带面近侧在 y = 0.18）。原来以为肩那条线往机械臂那边还有约 4 cm 领口，
                           # 其实两个肩就是衣服最上沿（平铺时衣身 y -0.212 ~ 0.113，领口那段 0.111–0.113、肩 0.106 / 0.112），整件长 0.325 m。
                           # 0.25 时扬完手在 0.33 m、衣服已经碰到带面，还要竖直往下放到 0.275 m 才够斜线的地方，那 5 cm 布堆在下摆上，
                           # 铺完衣身上头往里缩 5–6 cm（10-29 e15_bands.py）。0.21：肩铺到离带面近侧 3 cm
    goal_margin=0.02,      # 补救 / 铺袖子的目标离带子两边至少多远。衣服 0.325 m 长、带子 0.38 m 宽，只剩 5 cm 余量：
                           # 铺得靠近机械臂一点，领口那条的目标就落在 y < 0.20，补救挑不到（g_s69：领口偏 > 3 cm 又露着的 355 个点只有 2 个能补）
    tug=0.0, t_tug=0.6, y_min_tug=0.21,   # 斜线铺到带面以后先别松手：两只手贴着带面再往机械臂这边拽 tug（m，t_tug 秒，手最多到 y_min_tug）。
                           # 10-29 batch_tug1：只铺不补的覆盖率 0.749 → 0.775，可衣服是整件被拽过去 4 cm（领口只好了 1 cm），
                           # 领口的目标落到带子边上补不了，铺完再补救反而差（0.847 / 0.841，不拽 0.888 / 0.852）。不用
    reg_ok=0.02, n_refling=2, lay_ok=0.0,   # lay_ok：铺完覆盖率低于它也重挂。平铺开局抓肩挂起来铺一次是 0.73–0.76（batch_flat2），
                           # 揉团开局铺完一般 0.6–0.7；从平铺开局铺完再铺袖子、补救能到 0.85–0.89（相对 0.97–1.01），揉团开局只到 0.75 上下   # fling2：铺完以后衣身配准误差（中位数）超过 reg_ok 就重新抓两个肩再挂、再铺，最多 n_refling 次
    n_fix=3, fix_tol=0.03, t_pull2=1.3, h_pull2=0.025, t_app_fix=1.1,   # fling2 补救：每只手最多几次、误差多大才补、拉几秒、拉的高度、接近几秒
    t_desc_fix=0.5,        # fling2 补救：下爪几秒
    sleeve_lift=0.0, t_pull_sleeve=1.6,   # fling2 补救抓的是袖子时：先竖直提多高（m，0 = 不提，照 h_arc 拉）、整个拉用几秒。
                           # 贴着带面拉袖子，袖子拧着、团着铺不开（10-28 batch_t4a：衣身 0.86 了，两只袖子只有 0.66 / 0.73）
    sleeve_lay=0.0, t_slay=2.2,   # 1 = 铺完衣身以后先"铺袖子"：两只手各抓一只袖口，先挪到肩正上方（高 = 0.9 × 袖长，袖子从袖口竖直垂到肩），
                           # 再 45° 斜着放到袖口该在的地方，袖子从肩往外一点点铺直；t_slay：整个铺袖子用几秒。
                           # 袖口原地往上提 18 cm（batch_t5 的 sleeve_lift）不行：袖口离肩 15 cm 时提 18 cm 就离肩 0.23 m，超过袖长 0.2 m，把肩那块拽起来
    rise_h=0.14, park=0.0,  # 收手：先竖直抬到离带面多高；park = 1：抬起来就停在那里，不回待机位（回去的路上 IK 解不出来会扫到衣服）
    start_fix=0.0,         # 1 = 一开始就进补救（e15_env.py --start-npz 从一个回合最后的样子接着做，调补救 / 压袖子用）
    press=0.0,             # 1 = 补救完以后压袖子：夹爪合上，指尖压在袖子上（TCP 离带面 press_h），沿袖子中线从肩往袖口走。
                           # 最好的几条（g_s79、f2_s0、b_s90、k_s175）衣身已经和平铺放到带上一样平（675–680 格 vs 675），
                           # 差的 35–50 格全在袖子：袖子长度对，可宽只有 4–5 cm（平铺 6.4 cm）——袖管鼓成圆的没压扁
                           # （衣服模型的静止形状是立体的，细袖管自己撑得住），或者顺着长边对折了一半（10-29 e15_sleeve_xsec.py）
    press_mode="stamp",    # stamp：每 press_step 压一下、抬起来挪到下一个点；iron：压下去以后贴着袖子滑到袖口
    press_h=0.021, press_step=0.02, press_up=0.025,   # 压的时候 TCP 离带面多高（指尖在 TCP 下约 1.7 cm）、点的间隔、两下之间抬多高
    t_press_down=0.3, t_press_hold=0.2, t_press_up=0.25, t_press_move=0.25, v_iron=0.06,
    press_tilts=(0.0, 25.0),   # 压的时候用的倾角：先试 0（手指笔直朝下，指尖平着压）；倾 25° 时指尖一角先着带面，压的高度多抬 press_dz25
    press_dz25=0.004,
    press_passes=1,        # 2 = 从肩压到袖口以后再从袖口压回肩
    hem_pair=0.0,          # 1 = 带上凑不齐两个肩（等了 1 s）就改抓两个下摆角挂起来铺一次，再找两个肩（只试一次）
    hem_first=0.0,         # 1 = 每次两只手挂衣服（衣服团上、拎起来以后在带上、重挂）都先找两个下摆角倒着挂，找不到再找两个肩。
                           # 10-30 p3–p7：先拎起来再在带上抓的回合，第一次铺完抓下摆角的 0.705（16 次）、抓两肩的 0.645（104 次，相对）；
                           # 抓下摆角铺完以后再按两肩重挂，18 条里平均掉 0.026
    relift_n=0.0,          # 带上两个下摆角、两个肩都凑不齐时，先不补救，再按 lift 拎起来、拉开、铺一次，最多几次（0 = 直接补救）。
                           # 10-31 M + N 两批：这样的 11 条（9%）一条也没到 0.95，平均 0.55
    start_wait2=0.0,       # 1 = --start-npz 开局直接在带上找两个肩（调 hem_pair 用）
    unfold=0.0, unfold_tol=0.025, unfold_min=15, unfold_n=3,   # 1 = 压袖子之前先拉开对折的袖子：袖子上露着、横着偏 > unfold_tol 的点
                           # 有 unfold_min 个以上就算对折，抓偏得最多的点横着拉回去，每只袖子最多 unfold_n 次（压不开对折的：10-29 batch_press1 k_s175）
    stretch_n=0,           # > 0：铺完袖子、补救之前先"抻衣身" stretch_n 次。揉团开局铺完的衣身沿衣长被压短 3–6 cm（领口往下摆偏 1–3 cm、
                           # 下摆往领口缩 1.5–3.4 cm，中间一道道横褶；平铺放到带上的只短 1.7 cm），可补救挑"偏得最远"的点一半以上挑到袖子
                           # （10-29 e15_holes.py：相对 0.80–0.90 的 26 条衣身少 81 格、两只袖子 33 格）。两只手同时抓同一竖条上领口那头、
                           # 下摆那头露着的点，各自贴着带面拉回该在的地方，把这一条沿衣长拉开；竖条按 stretch_xs 轮流
    stretch_xs=(0.0, -0.08, 0.08),   # 抻的竖条在平铺时的 x（衣身 |x| < 0.14）
    stretch_min=0.01,      # 沿衣长偏不到这么多（m）的点不抻
    # 10-29 batch_press1（拿最好四条的最终状态接着压，带子不动）：stamp 0.843 → 0.868、0.836 → 0.862、0.816 → 0.847、0.775 → 0.785；
    # iron 不行（0.782–0.854，压着滑把袖子往前推）；带速 0.02 时 stamp 把 g_s79 压到 0.903（相对 1.02）
    h_arc=0.04,            # fling2 补救：拉的路上中间抬高多少（提起来挪过去再放下，不在带面上拖：拖着走前面的布会被推成一堆）
    fix_kp=0.0,            # 1 = 补救先按顺序把轮廓上的"角"放回去：袖口 → 下摆角 → 肩（每个角最多两次），都放好了再按 fix_gain 挑
    fix_gain=0.0,          # 1 = 补救按"能补上多少空格子"挑点：平铺轮廓里现在空着的格子，看哪个露着的点周围（平铺时 3 cm 内）
                           # 那片布该去的地方落在空格子里的最多；0 = 挑离该在的地方最远的（10-28 batch_t2 的做法，补到 0.85 就上不去了，
                           # 有的补救把别处拽乱了，覆盖率反而掉）
    fix_edge=0.02,         # fling2 补救：挑点时布边上的点（下摆、袖口、领口、侧边）加分（m，按误差算）：覆盖率看的是轮廓
    fix_prefilter=0.0,     # 1 = 先去掉"该去的地方离带边不到 goal_margin"的候选点，再按分数排、试前 fix_try 个。配准出来的轮廓常转 10° 多，
                           # 袖口那头出了带边，这些点误差最大、排在最前面：10-30 e15_why_none.py 离线复现 batch_p3，23 条两只手都挑不到点
                           # 就收手的回合里 12 条前 15 个全是这种点（或者够不着），后面其实有几百个拉得到的——左手早早收手，右手一个人补到挑不到
    fix_try=15,            # 补救每次按分数最多试几个候选点
    fix_collar=1.0,        # 0 = 补救不挑衣身最上面那 5 cm（领口和两肩）的点。10-30 p4 + p5 共 2211 次补救：25% 挑在这里，每轮平均 −0.002
                           # （覆盖率到相对 0.80 以后 −0.005）；这一片连到了 0.95 的回合都有一千多个点偏 > 3 cm，按它拉只会把肩那头拽乱
    fix_hem=0.0,           # 下摆那一条（平铺时衣身每一列最下面 4 cm）的候选点加分（m，按误差算）。同上：只占 10%，每轮 +0.029（0.80 以后 +0.010），各部位里最高
    fix_tol_hem=0.03,      # 下摆那一条误差多大就补。差一点没到 0.95 的回合下摆那一条窄了一成多（相对平铺 0.87，到了的 0.95），每边只偏 1.5–2 cm，
                           # 到不了 fix_tol（3 cm）就挑不上；两个下摆角多半被压在下面（露着的 0.34 个，到了的 0.86 个）
    fix_x_max=9.0,         # 衣服中心（世界 x）过了这里就不再补救、直接压袖子（9 = 不管）。10-30 batch_p4：81% 的回合右手 12 次用完时衣服才到
                           # x ≈ 0.45，最后几次还在涨（0.90–0.95 那 12 条最后 6 次平均 +0.039）；衣服在 0.6–0.7 才压，压到的点只少 3–4 个、增益差不多
    relay_ok=0.0, n_relay=3,   # relay_ok > 0：铺完袖子以后覆盖率还不到它，就再抓两个肩重挂、重铺、再铺袖子（最多 n_relay 次）。10-30 p1–p5：
                           # 铺完袖子那一刻的覆盖率（相对）< 0.75 的回合几乎到不了 0.95，0.80–0.85 有 14%、0.85–0.90 有 36%；只有 24% 的回合铺完袖子到 0.80。
                           # 重挂都挂回 x_hang2，不占带子往下游走的路，只多花时间（一次约 13 s）；补救第 9 次以后基本不涨，时间有富余
    fix_sleeve_only=1.0,   # fling2：补救只抓袖子。衣身没铺平的时候配准不准，按它去拽衣身只会越拽越乱（f2_s3 被拽下了带子）
    cov_goal=0.875,        # fling2：覆盖率到这个数就不再补救。平铺的样子直接放到带上自己就只有 0.883（batch_flat/flat_ride），
                           # 0.875 ≈ 相对平铺在带上 0.99；原来设 0.99 根本到不了，补救一直补到次数用完，有的把铺好的又拽乱
    # tpose（10-28 batch_f2b 以后）：前半段照 lift（左手拎、右手抓垂下来的那一截），两只手都尽量抓袖口；抓到两个袖口就拉成 T 字挂开
    # （袖子拉直，衣身从肩那条线垂下来），扬一下，竖直放到下摆碰带面，再走 45° 斜线铺；之后按平铺的样子补救。
    # 抓两个肩铺（fling2）衣身铺得开，可两只袖子都折在衣身上，铺完只有 0.60（f2b_s3）；T 字挂开时袖子本来就是直的。
    # batch_cuff1 也抓过两个袖口，可那时两手只拉开 0.38 m（高处够不远，袖子耷拉着）、铺的时候挤成一团、一夹一大坨
    sep_t=0.545,           # tpose：两只手隔多远（= 平铺时袖口→肩→肩→袖口那条线 0.574 m × 0.95）
    x_t=-0.03, y_t=0.50, h_t=0.28,   # tpose：两手中点 x、y，TCP 离带面多高（衣身从肩那条线往下 0.23–0.25 m，下摆刚好贴着带面）
    cuff_wait=6.0,         # tpose：左手抓的是袖口时，右手最多等几秒等另一个袖口露出来（只抓它），过了就照 lift 挑
    dy_fling=0.0,          # 扬的时候同时往前（远离机械臂，+y）送多远（m）；0 = 只往上扬（A 的做法）
    # quick（UR3 传送带展平 B，用户 11-01）：短袖，衣服一开始就在带上（e15_env.py --hide-settle），整条 20 s 左右，带子快一点。
    # 左手把衣服团揪起来（团上露着领口就抓领口，露着袖口就抓袖口，都没有就抓最高点），拎到两台臂中间让衣服整件垂下来；
    # 右手认出垂着的衣服上另一个点（领口 / 袖口）过去抓；左手抓的不是这两样时，左手松开再去抓剩下那个点；
    # 两只手往前往上扬一下，竖直放下、碰到带面再沿 45° 斜线往机械臂这边铺（同 fling2），松手。不补救、不压
    q_first="collar", q_second="sleeve",   # 两个目标点：collar（领口那一圈附近）、sleeve（袖口附近），或者某个角（shoulder_l / shoulder_r ...）。
                                           # 用户 11-01 晚：要的是"领口的两个点，相当于肩膀上的两个点" → q_first=shoulder_l,q_second=shoulder_r
    q_tol=0.03,            # 平铺时离目标点（领口四个点、袖口）多近的顶点算"领口"/"袖子"
    q_tip_k=2.0,           # 肩线外端 = 领口那头 + q_tip_k ×（LeHome 肩点 − 领口那头）（平铺时）
    body_hw=0.14,          # 平铺时衣身半宽（m），外面算袖子；长袖 0.14（衣身 x ∈ [-0.13, 0.13]），B 的 T 恤 0.092（下摆那圈 x ±0.091）
    collar_h=0.05,         # 平铺时衣身最上面多高算"领口和两肩"（补救 fix_collar 用）
    q_grab_x=-0.32,        # 衣服团中心（按带速预测到合爪那一刻）到这里左手就去揪
    q_x_lift=-0.08, q_y_lift=0.36, q_h_lift=0.34,   # 左手拎到哪（世界 x、y，TCP 离带面多高）：两台臂中间，衣服（长 0.32 m）整件垂下来
    q_t_settle=0.5,        # 拎起来（或右手抓住）以后等几秒，垂着的衣服不晃了再抓下一个点
    q_t_app=0.9, q_t_desc=0.35,   # 在空中抓垂着的点：接近、下爪几秒（接近点在顶点正上方 h_app）
    q_x_mid=-0.02, q_y_spread=0.46, q_h_spread=0.30,   # 两手拉开以后的中点 x、y、TCP 离带面多高
    q_sep_k=0.95, q_sep_min=0.12, q_sep_max=0.40,      # 两手隔多远 = 平铺时两点距离 × q_sep_k（夹在 min、max 之间）
    q_give_up=4.0,         # 第二、三下抓：找不到点或抓空，这么多秒以后放弃（松手、收手）
    q_dz=0.01,             # 在空中抓：下爪到顶点下多深（垫子内侧从 TCP 上方 1.7 cm 到指尖）
    q_tilts=(25.0, 35.0, 45.0, 60.0),   # 在空中抓可用的倾角
    q_normal=1.0,          # 1 = 在空中抓时闭合方向取布面（目标点 2.5 cm 内顶点的主成分）的水平法向，两个垫子分在布的两面；
                           # 11-01 b03：按底座方向定闭合方向时 12 次全抓空（手指从上往下插，把垂着的布推开，垫子之间没有布）
    q_align_ok=0.85,       # 布面法向和默认闭合方向（按底座方向）夹角的 |cos| 超过它：直接用默认方向抓（IK 最好解）
    q_align_min=0.6,       # 按法向的姿态解不出来时，|cos| 至少这么大才退回默认方向；再小就不挑这个点（11-01 b06：退回去的都抓空了）
    q_align_w=0.15,        # 挑点时 |cos| 的加分（m，和"平铺时离另一只手那点多远"一起比）
    q_track=0.3,           # 接近、下爪的路上每一步按布面现在的法向把闭合方向往那边转多少（0 = 不转）
    q_attach_r=0.05,       # 在空中抓：绑目标点（平铺时）多大半径里夹到的布（--attach-local 只管第一下；11-01 b06：布晃开几厘米，
                           # 夹住的是旁边的布，按 3 cm 全被挡掉）
    q_early=0.0,           # 1 = 左手一合爪开始拎，右手就同时出发去抓另一个目标点（用户 11-02："一开始工作的机械臂先启动揪衣服起来的同时，
                           # 另一只手就要同时启动过去抓领角"）：先朝"挂起来以后那个角大概在哪"去，左手拎到位再跟着真的顶点走。
                           # 只用于目标是某个角（shoulder_l 这些）、左手第一下就抓到目标点的时候；不然照原来等挂稳了再挑
    q_t_app_early=0.8,     # 右手早出发时接近用几秒（比左手拎上去的 t_lift_hang 长一点，到的时候衣服差不多挂好了）
    t_rise=0.6,            # 收手：竖直抬起用几秒
    lay_arc=0.0,           # quick：1 = 衣服碰到带面以后不走 45° 斜线，改走四分之一圆弧（圆心在起点正下方的带面上、半径 = 手离带面多高，
                           # 终点同斜线）：衣服绕着已经着地的下摆倒下去，最后一段手竖直往下，布落到带上时几乎不横着走。
                           # 11-03 b13：0.6–1 m/s 走 45° 斜线，挂着那一截跟着手横着走、着地时还往机械臂那边滑，
                           # 扬开了的衣服（v1_s71 袖子都张着，x 方向 0.28 m）一铺就缩成 0.16 m 长的一团
    q_fling_wait=0.0,      # quick：扬完以后两只手的实际 TCP 离扬的最高点超过 q_reach_tol，就停在那里最多再等这么多秒再往下放（0 = 不等）。
                           # 11-03 b13：0.25 s 扬（往前 11 cm、往上 12 cm），肘关节要 4.5 rad/s（上限 3.15），跟不上，
                           # 实际 TCP 反而往下掉了 15 cm，往下放的时候离目标还有 0.28 m
    q_reach_tol=0.03,
    q_lay_len=0.0,         # quick：> 0 时铺的时候手往机械臂这边收 min(q_lay_len, 起点 y − y_min_lay)（≈ 衣服平铺时肩到下摆的长度），
                           # 往下放多少还是看手离带面多高，不再等"放多少收多少"的余地。11-03 b14：衣服挂着缩了一截，最低点碰到带面时
                           # 手只离带面 0.12–0.22 m，只往回收了这么多，0.30 m 的衣身挤在里面
    t_drop_ramp=0.0,       # 竖直往下放时用几秒从 0 加速到 v_drop（0 = 一下子到 v_drop；11-03 b14 手臂落后目标 7–10 cm）
    q_touch_v=0.0,         # quick：> 0 时往下放的最后一段减速：衣服最低点离带面 q_touch_h 以内，下放速度从 v_drop 线性降到这个数（m/s），
    q_touch_h=0.06,        # 下摆轻轻着地再走斜线（11-03 b18：0.6 m/s 着地，后面落下来的布堆在下摆上）
    q_lay_actual=0.0,      # quick：1 = 斜线从手的实际 TCP 起，往下放多少按实际 TCP 离带面多高。实际 TCP 比目标高 2–3 cm，
                           # 按目标算的斜线比 45° 陡，多出来的那截布挤在着地的地方（b18 lo_s72）
    q_lay_fit=0.0,         # quick：1 = 铺的时候往机械臂这边收"衣身长度 − 已经着地的衣身在手前面多远 + q_lay_margin"（_q_lay_need；
    q_lay_margin=0.0,      # 至少收 45° 那么多、最多收到 y_min_lay）。11-04 b26–b35 没折着挂的 155 条：45° 只收手离带面那么高，
                           # 平均比衣身要的少 4–8 cm，衣身铺短、领口那一条挤皱；少 8 cm 以上的 18% 到 0.9，多 4 cm 以上的 50%
    q_via=0.0,             # quick 11-04：右手抓住以后先挑拉开的路线（_q_via_pick）。右手抓的角差不多在左手正下方，直接拉开（右手往 +x）=
                           # 把两角连线从竖着转成沿 x 水平；衣身挂在 +x 那一边时会被兜到连线上面，只能翻过去（diag/e15b_flipside.py：
                           # 这样的 b32–b37 里 67–91% 折着挂，衣身在下面的 40–45%）。1 = 直接拉开时衣身会到上面（Rs.z ≥ q_via_rz）、
                           # 而先把右手挪到左手旁边 ∓y（连线先转成沿 y 水平，再绕竖直轴转到 +x）衣身能低 q_via_gain 以上，就先去那个中间点
    q_via_rz=-0.25, q_via_gain=0.25,
    q_via_d=0.0, q_via_dz=0.0, t_via=0.35,   # 中间点 = 左手现在的位置往 ∓y 挪 q_via_d（0 = 两手要隔的 sep）、高 q_via_dz；右手 t_via 秒挪过去，左手等着
    q_close_tol=0.0, q_close_wait=0.3,   # quick：> 0 时在空中抓，手的实际 TCP 到要合爪的地方 q_close_tol（m）以内才合爪，最多多跟 q_close_wait 秒。
                           # b13–b21 早出发抓第二个点 74 次里 31 次抓空：合爪时垫子之间有布，可夹到的是离目标点 5 cm 以外晃过来的另一处
    q_pred_kx=0.5, q_pred_kz=0.8,        # quick 右手早出发：另一个角挂起来大概在左手拎到的那点往右 kx·d、往下 kz·d（d = 平铺时两点隔多远）。
                           # b22 抓衣身上角（d 0.19）：实际在左手正下方 0.17–0.21 m、往右 1–5 cm，按 0.5 / 0.8 估差 5–10 cm
    q_retrack_t=0.0,       # quick：> 0 时左手拎到位、右手改跟真的顶点那一刻，从现在的位置起用这么多秒重新接近（0 = 接着原来的接近走完）
    q_first_alt="",        # quick：左手在衣服团上找不到 q_first / q_second 时先试的备用点，用 | 隔开（如 shoulder_l|shoulder_r）；
                           # 抓到备用点以后右手去抓和它不同侧的那个目标点。b23–b24 衣身上角 30 条里 14 条团上没露出来（抓肩时 38 条里 6 条）
    q_body_top_strict=0.0,  # quick：1 = 衣身上角（body_top_l / _r）的候选点只要衣身上（|x| ≤ 衣身半宽 + 5 mm、不低于那个角 3 cm）、
                           # 平铺时和那个角同一层（高差 < 8 mm）的；0 = 和别的角一样，平铺时离角 q_tol 以内的都算
    q_hw_band="hem",       # quick：衣身上角（body_top_l / _r）的"半宽"按哪一条量：hem = 平铺时最下面 5 cm（上衣：下摆，肩线上和衣身一样宽的两点）；
                           # waist = 最上面 5 cm（裤子 11-03：腰头那一条，两个点就是腰头的左右两个角）
    q_replan_tilt=0.0,     # quick：1 = 在空中抓的路上现在的倾角解不出 IK 就换一个解得出的（见 _step_quick；0 = 照旧一直用挑点时的倾角）
    q_close_track=0.0,     # quick：1 = 在空中抓时合爪的那 0.25 s 手接着跟着目标顶点走（0 = 照旧一合爪手就按带速走、不看顶点）
    q_open_gate=0.0,       # quick：1 = 右手在空中抓第二个角（左手抓着第一个角挂着）时，等垂着的衣身张开、在对的一边再合爪（_q_open_ok）：
    q_open_s=0.07,         # 衣身重心离两个角的连线 ≥ q_open_s（m），而且把连线转到拉开以后的方向（+x）时衣身在连线下面；不满足就张着爪
    q_open_wait=0.6,       # 接着跟顶点，最多多等 q_open_wait 秒。11-04 b32/b33 做完的 107 条：合爪那一刻满足的 32 条挂起来折着的 12%，
                           # 不满足的 75 条 75%（折着挂的 61 条一条都没到 0.9）
    q_slay=0.0,            # 1 = 铺完以后两只手先不收，袖口不在该在的地方（> fix_tol）就各铺一次袖子（A 的 sleeve_lay），再收手。
                           # 用户 11-01 晚要展平度 0.98–1：抓两个肩挂起来铺，两只短袖垂在身体两边，铺下去顺着身体往下折
    q_avoid=0.06,          # 在空中挑点：离另一只手的 TCP 至少多远（m）
    q_below_w=0.0,         # 在空中挑点：比另一只手低多少的加分（m/m）。11-01 b07 腕部相机：袖口挂在领口下面 14 cm，
                           # 右手往下插的时候离左手只有 8 cm，插进挂着的那一团布里，布挡在手指前面
    # C（UR3 传送带展平 C，用户 11-05）：前面同 B（左手揪起来、右手在空中抓另一个角、拉开），拉开以后不往前扬，改成往里（往机械臂这边，-y）
    # 往上扬：两只手 t_toss 秒里往机械臂那边挪 toss_dy、往上 toss_h，衣服在空中往外（+y）甩开；停 toss_wait 秒，再快速往下放到带面上方 h_lay
    # （最快 toss_v m/s，smoothstep；同时再往机械臂这边收 toss_dy2，最多收到 y_min_lay），到了就松手。不走 B 的"竖直放 + 45° 斜线铺"
    q_back=0.0,
    toss_dy=0.12, toss_h=0.06, t_toss=0.25, toss_wait=0.0, toss_v=1.0, toss_dy2=0.0,
    # toss_dy2 < 0：放下的同时往外（+y）扫 |toss_dy2|，最多扫到 y_max_lay（c02：竖直快速放下衣服堆在手底下，c01 的 0.33–0.42）。
    # toss_tol > 0：放到底以后手的实际 TCP 离目标 toss_tol 以内才松手，最多等 toss_tmax 秒（c01：1 m/s 往下放手臂跟不上，
    # 目标到底就松手，实际手还在带面上方 8–11 cm，衣服是从空中掉下去的）
    toss_tol=0.0, toss_tmax=0.3, y_max_lay=0.50,
    # 11-07（E15-C c05，用户"试办法 1"）：quick 左手拎到位以后不停住，按 (q_drag_vx, q_drag_vy) m/s 接着慢慢走（q_drag_ramp 秒加到全速），
    # 衣服还躺在带上的下半截一直被拖着、衣身一直张着，等右手抓住第二个角再停（最多走 q_drag_t 秒）。0, 0 = 关（B、C 照旧）。
    # 拖着走的时候衣身拖在左手后面：往下游（+x）拖，衣身在左手上游（-x）那边，右手往 +x 拉开时衣身在两角连线下面、不用翻过去
    # （e15b_flipside.py：要翻过去的 90% 折着挂）。b32/b33：衣身只在左手拎的时候张着（59%），左手一停晃回去团住（2.1 s 以后约 30%），
    # 右手 2.8 s 才合爪
    q_drag_vx=0.0, q_drag_vy=0.0, q_drag_t=1.0, q_drag_ramp=0.1,
)


def cells(points: np.ndarray, cell: float = 0.01) -> int:
    """俯视投影占的 1 cm 格子数（和 e15_env.coverage 一样，覆盖率 = 这个数 ÷ 平铺时的）。"""
    return len(np.unique(np.floor(points[:, :2] / cell).astype(np.int64), axis=0))


BELT_Y = (0.18, 0.56)      # 带面的 y 范围（e15 布局：中线 y = 0.37、宽 0.38）


def smooth(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * (3 - 2 * u)


def rot_to(a, b) -> np.ndarray:
    """把方向 a 转到方向 b 的最小旋转矩阵（a、b 反向时绕 z 转 180°）。"""
    a = np.asarray(a, float) / max(float(np.linalg.norm(a)), 1e-12)
    b = np.asarray(b, float) / max(float(np.linalg.norm(b)), 1e-12)
    w = np.cross(a, b)
    c = float(a @ b)
    if float(np.linalg.norm(w)) < 1e-9:
        return np.eye(3) if c > 0 else np.diag([-1.0, -1.0, 1.0])
    K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
    return np.eye(3) + K + K @ K / (1.0 + c)


def exposed(cloth: np.ndarray, cell: float = 0.01, tol: float = 0.006) -> np.ndarray:
    """俯视露在最上面的顶点：不比周围 3×3 个 1 cm 格子里最高的点低 tol 以上。"""
    ij = np.floor(cloth[:, :2] / cell).astype(np.int64)
    ij -= ij.min(0) - 1
    H = np.full(ij.max(0) + 2, -np.inf)
    np.maximum.at(H, (ij[:, 0], ij[:, 1]), cloth[:, 2])
    Hm = maximum_filter(H, size=3, mode="constant", cval=-np.inf)
    return cloth[:, 2] >= Hm[ij[:, 0], ij[:, 1]] - tol


class Arm:
    """一台臂的动作序列。抓：pending → app → desc → close → carry；停：lift → hold；放：lay → release → up → back → done。
    抓空重来：carry → reopen → pending → ...。grip_ok：环境在合爪以后告诉专家垫子之间有没有布（None = 还不知道）。"""

    def __init__(self, side, home, P, belt_speed, belt_top):
        self.side, self.home, self.P, self.v, self.belt_top = side, np.asarray(home, float), P, belt_speed, belt_top
        self.vb = np.array([belt_speed, 0.0, 0.0])
        self.state, self.t0 = "home", 0.0
        self.target, self.width, self.tilt = self.home.copy(), P["open_w"], 0.0
        self.open_w = P["open_w"]     # 这只手接近时张多大（fling2 抓肩、补救时用 open_w2）
        self.t_desc = P["t_desc"]     # 这只手下爪用几秒（补救时用 t_desc_fix）
        self.lift_h, self.T_pull = 0.0, P["t_pull2"]   # 补救：袖子先提多高、拉几秒（不是袖子就贴着带面拉，lift_h = 0）
        self.retired = False        # 补救阶段已经收手（retire）了：不再派补救。只看状态不行——先走 lift 的回合两只手都停在待机位（done），
                                    # 按状态跳过的话补救一次都不做（10-28 batch_t3 起先走 lift 的回合全是"补救 0 次"）
        self.p_from = self.home.copy()
        self.node, self.hold_pt, self.tilt_goal, self.t_start = None, None, 0.0, 0.0
        self.grip_ok, self.tries = None, 0
        self.pulled = self.stretched = False
        self.lifted = self.spread_done = self.flung = False
        self.ready_pt = None
        self.vtrack = None          # 不为 None 时，接近和合爪按这个速度预测顶点（lift 的下端被拎着的衣服拽着，比带子慢）
        self.app_z = None           # 不为 None 时，接近高度用它（挑点时按局部算好），不看整件衣服的最高点（lift 时那是被拎着的衣服）
        # lift：每一段各用各的倾角（挑点时分别算最小的可行倾角），换段时在动作里慢慢转过去。
        # 一个倾角管到底不行：右臂高处拉开要倾 35° 以上，可放下的地方离底座近，只有 25° 解得出来（batch_lift3 全部挑不到点）
        self.tilt_hold = self.tilt_spread = self.tilt_lay = None
        self.t_app = P["t_app"]
        self.lay_y = None           # fling2：铺完时这只手在哪个 y
        self.goal0, self.t_goal0, self.goal_pt = None, 0.0, None   # fling2 补救：挑点那一刻目标的世界位置（之后跟着带子走）
        self.stay = False           # True：松手抬起以后停在那里（hover）等下一次补救，不回待机位
        self.fixes = 0
        self.closing = None         # quick：在空中抓垂着的布时夹爪的闭合方向（布面的水平法向，世界 x、y）；None = 按底座方向（e15_env.tool_rot）
        self.dz = None              # 下爪到顶点下多深；None = dz_grasp
        self.attach_r = None        # 环境绑布时只绑目标点（平铺时）这个半径里的；None = --attach-local
        self.pred_pt = None         # 接近时先朝这个点去（不看顶点现在在哪）；None = 跟着顶点
        self.D_diag_y = None        # quick（q_lay_len）：铺的时候往机械臂这边收多少；None = 和往下放的一样多（D_diag）
        self.v_cap = None           # quick（q_touch_v）：往下放的速度上限（专家每步按衣服最低点离带面多高给）
        self.z_drop = self.t_drop = None   # q_touch_v：往下放时按速度一步步积出来的目标高度、上一步的时刻
        self.tcp = None             # 这一步手的实际 TCP（专家每步给；q_close_tol 用）
        self.drag, self.t_drag0 = None, 0.0   # quick q_drag：hang 时 hold_pt 按这个速度（m/s）接着走，从 t_drag0 起
        self.hold_close = False     # q_open_gate：专家每步给，True = 衣身还没张开 / 在错的一边，下爪到位了也先别合爪
        self.gate_info = None       # q_open_gate：这一步的 (|s|, (R s).z)，记日志用
        self.t_gate = None          # q_open_gate：这一下从什么时候开始等

    def go(self, state, t):
        self.prev_state = self.state
        self.state, self.t0, self.p_from = state, t, self.target.copy()
        self.tilt_from = self.tilt

    def retire(self, t):
        """回待机位（back → done）。手还低就先竖直抬起来（rise）再回：直接斜着回去，路上 IK 解不出来时手臂会一下子跳过去，
        从铺好的衣服上扫过（10-28 batch_t3 s7：0.78 → 0.45）。park = 1 时抬起来就停在那里（done），不回待机位。"""
        self.retired = True
        if self.target[2] < self.belt_top + self.P["rise_h"] - 1e-3:
            self.go("rise", t)
        elif self.P["park"]:
            self.go("done", t)
        else:
            self.go("back", t)
            self.tilt_back0 = self.tilt

    @property
    def idle(self):
        return self.state in ("hover", "home", "done")

    def start(self, t, node, tilt, delay=0.0):
        self.retired = False
        self.node, self.tilt_goal, self.grip_ok = node, tilt, None
        self.tries += 1
        self.go("pending", t)
        self.t_start = t + delay

    def update(self, t, cloth, log):
        P, tau = self.P, t - self.t0
        if self.state == "pending" and t >= self.t_start - 1e-9:
            self.go("app", t)
            self.tilt0 = self.tilt
            tau = 0.0
        if self.state == "app":
            n = cloth[self.node] if self.pred_pt is None else self.pred_pt   # pred_pt：先朝预测的位置去（quick 右手早出发）
            vt = self.vb if self.vtrack is None else self.vtrack
            goal = n + vt * max(self.t_app - tau, 0.0) + [0, 0, P["h_app"]]
            top = float(cloth[:, 2].max()) + P["clear"] + 0.015 if self.app_z is None else self.app_z
            goal[2] = max(goal[2], top)   # 指尖在 TCP 下方约 1.5 cm
            self.target = self.p_from + smooth(tau / self.t_app) * (goal - self.p_from)
            self.tilt = self.tilt0 + (self.tilt_goal - self.tilt0) * smooth(tau / self.t_app)   # 倾角慢慢转过去
            self.width = self.open_w
            if tau >= self.t_app:
                self.go("desc", t)
                self.z_desc0 = float(self.target[2])
                self.hold_close, self.gate_info, self.t_gate = False, None, None
        elif self.state == "desc":
            n = cloth[self.node]
            z_goal = max(float(n[2]) - (P["dz_grasp"] if self.dz is None else self.dz), self.belt_top + P["min_tcp"])
            self.target = n.copy()
            self.target[2] = self.z_desc0 + smooth(tau / self.t_desc) * (z_goal - self.z_desc0)
            # quick q_close_tol：在空中抓时手的实际 TCP 离要合爪的地方还远（垂着的布在晃、手跟在后面），就接着跟最多 q_close_wait 秒再合爪
            lag = (P["q_close_tol"] > 0 and self.attach_r is not None and self.tcp is not None
                   and float(np.linalg.norm(np.asarray(self.tcp, float) - self.target)) > P["q_close_tol"])
            if tau >= self.t_desc and not (lag and tau < self.t_desc + P["q_close_wait"]):
                # q_open_gate：衣身还没张开 / 在错的一边，张着爪接着跟顶点（上面 target 一直跟着），最多多等 q_open_wait 秒
                if P["q_open_gate"] and self.hold_close and tau < self.t_desc + P["q_open_wait"]:
                    if self.t_gate is None:
                        self.t_gate = t
                else:
                    if P["q_open_gate"] and self.gate_info is not None:
                        log.append({"t_s": round(t, 3), "arm": self.side, "event": "open_gate",
                                    "waited_s": round(t - self.t_gate, 3) if self.t_gate is not None else 0.0,
                                    "open": not self.hold_close, "s_m": round(self.gate_info[0], 3),
                                    "rs_z": round(self.gate_info[1], 2)})
                    self.go("close", t)
        elif self.state == "close":
            vt = self.vb if self.vtrack is None else self.vtrack
            if P["q_close_track"] and self.attach_r is not None:
                # q_close_track（11-03 晚）：在空中抓时合爪那 0.25 s 手接着跟着顶点走。b26 抓空多半是手跟到了、一合爪手就停住，
                # 垂着的布接着晃，合完顶点离 TCP 1.6–3.3 cm（指垫外面、也过了 air_snap）
                n = cloth[self.node]
                self.target = n.copy()
                self.target[2] = max(float(n[2]) - (P["dz_grasp"] if self.dz is None else self.dz), self.belt_top + P["min_tcp"])
            else:
                self.target = self.p_from + vt * tau           # 合爪时不再看顶点（抓住以后它跟着手走），按带速（或测出来的速度）走
            self.width = self.open_w + smooth(tau / P["t_close"]) * (P["close_w"] - self.open_w)
            if tau >= P["t_close"] + P["t_settle"]:
                self.width = P["close_w"]
                self.go("carry", t)
                log.append({"t_s": round(t, 3), "arm": self.side, "event": "closed", "try": self.tries,
                            "node_to_tcp_m": round(float(np.linalg.norm(cloth[self.node] - self.target)), 4)})
        elif self.state == "carry":
            self.target = self.p_from + self.vb * tau
            z1 = max(self.p_from[2], self.belt_top + P["h_carry"])
            self.target[2] = self.p_from[2] + smooth(tau / 0.4) * (z1 - self.p_from[2])
        elif self.state == "pull":                           # 右手往下游拉：带速之外再多走 (v_pull - v)·t_pull，顺便提起来
            T = P["t_pull"]
            D = (P["v_pull"] - self.v) * T
            self.target = self.p_from + self.vb * tau + [D * smooth(tau / T), 0, 0]
            self.target[2] = self.p_from[2] + smooth(tau / T) * (self.belt_top + P["h_pull"] - self.p_from[2])
            if tau >= T:
                self.go("carry", t)
                self.pulled = True
        elif self.state == "stretch":                        # 两手顺着带子拉开：右手往前、左手往后各一半
            T = P["t_stretch"]
            sign = 1.0 if self.side == "Right" else -1.0
            self.target = self.p_from + self.vb * tau + [sign * 0.5 * P["d_stretch"] * smooth(tau / T), 0, 0]
            if tau >= T:
                self.go("carry", t)
                self.stretched = True
        elif self.state == "lift_hang":                      # lift：拎起来（原地，不跟带子走），衣服垂下来
            T = P["t_lift_hang"]
            s = min(tau, T)
            coast = self.vb * (s - s * s / (2 * T))          # 从带速减到 0
            rest = self.hold_pt - self.p_from - self.vb * T / 2
            self.target = self.p_from + coast + smooth(tau / T) * rest
            if self.tilt_hold is not None:
                self.tilt = self.tilt_from + smooth(tau / T) * (self.tilt_hold - self.tilt_from)
            if tau >= T:
                self.go("hang", t)
                self.lifted = True
        elif self.state == "hang":                           # lift：拎着不动
            self.target = self.hold_pt.copy()
            if self.drag is not None:                        # quick q_drag：拎到位以后接着慢慢拖（q_drag_ramp 秒加到全速），最多 q_drag_t 秒
                r, T = P["q_drag_ramp"], P["q_drag_t"]
                s = min(max(t - self.t_drag0, 0.0), T)
                dist = (0.5 * s * s / r if s < r else s - 0.5 * r) if r > 0 else s
                self.target = self.hold_pt + self.drag * dist
                if t - self.t_drag0 >= T:                    # 走满了：停在那里
                    self.hold_pt, self.drag = self.target.copy(), None
                    log.append({"t_s": round(t, 3), "arm": self.side, "event": "drag_stop", "why": "max_time",
                                "hold_m": np.round(self.hold_pt, 3).tolist()})
        elif self.state == "ready":                          # lift：右手在左手拎的时候先挪到下端上方候着
            T = 1.2
            self.target = self.p_from + smooth(tau / T) * (self.ready_pt - self.p_from)
            self.tilt = self.tilt_from + smooth(tau / T) * (25.0 - self.tilt_from)
        elif self.state == "flag_drag":                      # 先拖开：贴着带面往上游走（世界坐标，不跟带子），带子把衣服往下游拖
            self.target = self.p_from + [-P["v_flag"] * tau, 0, 0]
            self.target[2] = self.p_from[2] + smooth(tau / 0.5) * (self.belt_top + P["h_flag"] - self.p_from[2])
            if tau >= P["t_flag"]:
                self.go("release", t)
        elif self.state == "shake":                          # fling2：挂着上下抖 shake_n 下（从挂开的位置开始，回到原处）
            T = P["shake_T"] * P["shake_n"]
            self.target = self.hold_pt + [0, 0, P["shake_amp"] * np.sin(2 * np.pi * min(tau, T) / P["shake_T"])]
            if tau >= T:
                self.target = self.hold_pt.copy()
                self.go("hang", t)
                self.shaken = True
        elif self.state == "fling_up":                       # lift：把衣服往上扬一下（dy_fling：同时往前送）
            T = P["t_fling"]
            self.target = self.p_from + [0, P["dy_fling"] * smooth(tau / T), P["h_fling"] * smooth(tau / T)]
            if tau >= T:
                self.go("hang", t)
                self.flung = True
        elif self.state == "toss":                           # C（q_back）：往里（往机械臂这边，-y）往上扬：t_toss 秒里挪 toss_dy、抬 toss_h
            T = P["t_toss"]
            u = smooth(tau / T)
            self.target = self.p_from + [0, -P["toss_dy"] * u, P["toss_h"] * u]
            if tau >= T:
                self.hold_pt = self.target.copy()            # 停在扬的最高点（toss_wait）
                self.go("hang", t)
                self.flung = True
        elif self.state == "fdrop":                          # C（q_back）：快速往下放到带面上方 h_lay（x 跟着带速走），同时往机械臂这边收 toss_dy2
            ax = 0.3
            xs = 0.5 * self.v * tau * tau / ax if tau < ax else self.v * (tau - ax / 2)
            D = max(float(self.p_from[2] - self.belt_top - P["h_lay"]), 0.0)
            if P["toss_dy2"] >= 0:                           # 往里收（-y），最多收到 y_min_lay
                Dy = min(P["toss_dy2"], max(float(self.p_from[1]) - P["y_min_lay"], 0.0))
            else:                                            # 往外扫（+y），最多扫到 y_max_lay
                Dy = -min(-P["toss_dy2"], max(P["y_max_lay"] - float(self.p_from[1]), 0.0))
            T = max(1.5 * max(D, abs(Dy)) / P["toss_v"], 0.1)   # smoothstep 的最大速度 = 1.5 × 平均速度 = toss_v
            u = smooth(tau / T)
            self.target = self.p_from + [xs, -Dy * u, -D * u]
            if self.tilt_lay is not None:
                self.tilt = self.tilt_from + u * (self.tilt_lay - self.tilt_from)
            late = (P["toss_tol"] > 0 and self.tcp is not None and tau < T + P["toss_tmax"]
                    and float(np.linalg.norm(np.asarray(self.tcp, float) - self.target)) > P["toss_tol"])
            if tau >= T and not late:
                self.go("release", t)
        elif self.state == "spread_via":                     # q_via：右手先挪到左手旁边的中间点 hold_pt（停住），再拉开
            T = P["t_via"]
            s = min(tau, T)
            v0 = self.vb if self.prev_state == "carry" else np.zeros(3)
            coast = v0 * (s - s * s / (2 * T))
            rest = self.hold_pt - self.p_from - v0 * T / 2
            self.target = self.p_from + coast + smooth(tau / T) * rest
            if getattr(self, "tilt_via", None) is not None:
                self.tilt = self.tilt_from + smooth(tau / T) * (self.tilt_via - self.tilt_from)
            if tau >= T:
                self.go("hang", t)
                self.via_done = True
        elif self.state == "spread":                         # lift：两手提起、左右拉开（从当前速度减到 0，到 hold_pt 停住）
            T = P["t_spread"]
            s = min(tau, T)
            v0 = self.vb if self.prev_state == "carry" else np.zeros(3)
            coast = v0 * (s - s * s / (2 * T))
            rest = self.hold_pt - self.p_from - v0 * T / 2
            self.target = self.p_from + coast + smooth(tau / T) * rest
            if self.tilt_spread is not None:
                self.tilt = self.tilt_from + smooth(tau / T) * (self.tilt_spread - self.tilt_from)
            if tau >= T:
                self.go("hang", t)
                self.spread_done = True
        elif self.state == "lay2":                           # lift：一边往下放、一边往机械臂这边移、一边加速到带速
            T = P["t_lay2"]
            s = min(tau, T)
            self.target = self.p_from + [self.v * s * s / (2 * T) + self.v * max(tau - T, 0.0), 0, 0]
            u = smooth(tau / T)
            self.target[1] = self.p_from[1] + u * (P["y_lay"] - self.p_from[1])
            self.target[2] = self.p_from[2] + u * (self.belt_top + P["h_lay"] - self.p_from[2])
            if self.tilt_lay is not None:
                self.tilt = self.tilt_from + u * (self.tilt_lay - self.tilt_from)
            if tau >= T:
                self.go("release", t)
        elif self.state == "reopen":                         # 抓空：张开、抬起，跟着带速走，等重新挑点
            self.target = self.p_from + self.vb * tau + [0, 0, 0.04 * smooth(tau / 0.3)]
            self.width = P["close_w"] + smooth(tau / 0.3) * (self.open_w - P["close_w"])
        elif self.state == "lift":
            T = P["t_lift"]
            s = min(tau, T)
            coast = self.vb * (s - s * s / (2 * T))          # 从带速线性减到 0
            rest = self.hold_pt - self.p_from - self.vb * T / 2
            self.target = self.p_from + coast + smooth(tau / T) * rest
            if tau >= T:
                self.go("hold", t)
                n = cloth[self.node]
                log.append({"t_s": round(t, 3), "arm": self.side, "event": "lift_check",
                            "node_height_above_belt_m": round(float(n[2] - self.belt_top), 4),
                            "node_to_tcp_m": round(float(np.linalg.norm(n - self.target)), 4)})
        elif self.state == "hold":
            self.target = self.hold_pt.copy()
        elif self.state == "lay":
            T = P["t_lay"]
            s = min(tau, T)
            v0 = self.v if self.prev_state in ("carry", "stretch", "pull") else 0.0     # 放下之前手在跟着带子走还是停着
            v1 = P["lay_move"] * self.v
            self.target = self.p_from + [v0 * s + (v1 - v0) * s * s / (2 * T) + v1 * max(tau - T, 0.0), 0, 0]
            self.target[2] = self.p_from[2] + smooth(tau / T) * (self.belt_top + P["h_lay"] - self.p_from[2])
            if tau >= T:
                self.go("release", t)
        elif self.state == "release":
            self.target = self.p_from + [P["lay_move"] * self.v * tau, 0, 0]
            self.width = min(self.width, P["close_w"]) + smooth(tau / P["t_release"]) * (self.open_w - P["close_w"])
            if tau >= P["t_release"]:
                self.width = self.open_w
                self.go("up", t)
        elif self.state == "lay3":                           # fling2：一边往下放、一边往机械臂这边收（衣身从下摆开始铺），x 跟着带速走
            T, ax = P["t_lay3"], 0.3
            u = smooth(tau / T)
            xs = 0.5 * self.v * tau * tau / ax if tau < ax else self.v * (tau - ax / 2)   # 0.3 s 里从停着加速到带速
            self.target = self.p_from + [xs, 0, 0]
            self.target[1] = self.p_from[1] + u * (self.lay_y - self.p_from[1])
            self.target[2] = self.p_from[2] + u * (self.belt_top + P["h_lay"] - self.p_from[2])
            if self.tilt_lay is not None:
                self.tilt = self.tilt_from + u * (self.tilt_lay - self.tilt_from)
            if tau >= T:
                self.go("release", t)
        elif self.state == "drop":                           # fling2：竖直往下放（x 跟着带速走），专家看到衣服碰到带面就转 diag
            ax = 0.3
            xs = 0.5 * self.v * tau * tau / ax if tau < ax else self.v * (tau - ax / 2)
            self.target = self.p_from + [xs, 0, 0]
            tr = P["t_drop_ramp"]
            if P["q_touch_v"] > 0:                           # quick：速度 = 加速段 × 专家给的上限（下摆快着地就减速），按步积分
                if tau <= 0.0 or self.z_drop is None:
                    self.z_drop, self.t_drop = float(self.p_from[2]), t
                v = P["v_drop"] * (min(tau / tr, 1.0) if tr > 0 else 1.0)
                if self.v_cap is not None:
                    v = min(v, self.v_cap)
                self.z_drop -= v * max(t - self.t_drop, 0.0)
                self.t_drop = t
                self.target[2] = max(self.z_drop, self.belt_top + P["h_lay"] + 0.05)
            else:
                dz = P["v_drop"] * (0.5 * tau * tau / tr if tau < tr else tau - tr / 2) if tr > 0 else P["v_drop"] * tau
                self.target[2] = max(self.p_from[2] - dz, self.belt_top + P["h_lay"] + 0.05)
        elif self.state == "diag":                           # fling2：沿 45° 斜线往机械臂这边收、往下放，放下多少就收多少
            D = self.D_diag
            Dy = D if self.D_diag_y is None else self.D_diag_y   # quick q_lay_len：往回收的和往下放的不一样多（斜线不是 45°）
            T = max(max(D, Dy) / P["v_diag"], 0.3)
            u = smooth(tau / T)
            self.target = self.p_from + self.vb * tau + [0.0, -u * Dy, -u * D]
            if self.tilt_lay is not None:
                self.tilt = self.tilt_from + u * (self.tilt_lay - self.tilt_from)
            if tau >= T:
                self.go("tug" if P["tug"] > 0 else "release", t)
        elif self.state == "arc":                            # quick（lay_arc）：四分之一圆弧，先往机械臂这边、最后竖直往下，终点同 diag
            D = self.D_diag
            Dy = D if self.D_diag_y is None else self.D_diag_y   # q_lay_len：横着收的和往下放的不一样多时是四分之一椭圆
            T = max(max(D, Dy) / P["v_diag"], 0.3)
            th = 0.5 * np.pi * smooth(tau / T)
            self.target = self.p_from + self.vb * tau + [0.0, -Dy * np.sin(th), -D * (1.0 - np.cos(th))]
            if self.tilt_lay is not None:
                self.tilt = self.tilt_from + smooth(tau / T) * (self.tilt_lay - self.tilt_from)
            if tau >= T:
                self.go("tug" if P["tug"] > 0 else "release", t)
        elif self.state == "tug":                            # 铺到带面以后贴着带面再往机械臂这边拽一点，把衣身拉直再松手
            S = max(min(P["tug"], float(self.p_from[1]) - P["y_min_tug"]), 0.0)
            self.target = self.p_from + self.vb * tau + [0.0, -S * smooth(tau / P["t_tug"]), 0.0]
            if tau >= P["t_tug"]:
                self.go("release", t)
        elif self.state == "slay":                           # 铺袖子：先到肩正上方（slay_top），再斜着放到目标（都跟着带子走）
            T = P["t_slay"]
            T1 = 0.4 * T
            top = self.slay_top + self.vb * tau
            if tau < T1:
                self.target = self.p_from + self.vb * tau + smooth(tau / T1) * (self.slay_top - self.p_from)
            else:
                u = smooth((tau - T1) / (T - T1))
                self.target = top + u * (self.goal_pt + self.vb * tau - top)
            if self.tilt_lay is not None:
                self.tilt = self.tilt_from + smooth(tau / T) * (self.tilt_lay - self.tilt_from)
            if tau >= T:
                self.go("release", t)
        elif self.state == "pull2":                          # fling2 补救：抓住的点贴着带面拉到该在的地方（起点、目标都跟着带子走）
            if self.lift_h > 0:
                # 袖子：先竖直提起 lift_h（整只袖子从袖口垂下来、只有肩那头还在带面上），再斜着往目标放下去，
                # 袖子从肩往外一点点铺直（和铺衣身一样的道理）
                T1, T2 = 0.35 * self.T_pull, 0.65 * self.T_pull
                top = self.p_from + [0, 0, self.lift_h]
                if tau < T1:
                    self.target = self.p_from + self.vb * tau + smooth(tau / T1) * (top - self.p_from)
                else:
                    u = smooth((tau - T1) / T2)
                    self.target = top + self.vb * tau + u * (self.goal_pt - top)
                u_tilt = smooth(tau / self.T_pull)
            else:
                u = smooth(tau / self.T_pull)
                self.target = self.p_from + self.vb * tau + u * (self.goal_pt - self.p_from) + [0, 0, P["h_arc"] * np.sin(np.pi * u)]
                u_tilt = u
            if self.tilt_lay is not None:
                self.tilt = self.tilt_from + u_tilt * (self.tilt_lay - self.tilt_from)
            if tau >= self.T_pull:
                self.go("release", t)
        elif self.state == "wp":                             # 按一串路点走（压袖子）：路点都跟着带子走，每段 smoothstep，倾角也按路点变
            k = int(np.searchsorted(self.wp_t, tau, side="right")) - 1
            if k >= len(self.wp_t) - 1:
                self.target = self.wp_p[-1] + self.vb * tau
                self.go("up", t)
            else:
                u = smooth((tau - self.wp_t[k]) / (self.wp_t[k + 1] - self.wp_t[k]))
                self.target = self.wp_p[k] + u * (self.wp_p[k + 1] - self.wp_p[k]) + self.vb * tau
                a0 = self.tilt_from if k == 0 else self.wp_tilt[k]
                self.tilt = a0 + u * (self.wp_tilt[k + 1] - a0)
                self.width = P["close_w"]
        elif self.state == "hover":                          # fling2：松手抬起以后停着，等下一次补救
            self.target = self.p_from.copy()
        elif self.state == "rise":                           # 回待机位之前先竖直抬到离带面 rise_h
            T = P["t_rise"]
            self.target = self.p_from.copy()
            self.target[2] = self.p_from[2] + smooth(tau / T) * (self.belt_top + P["rise_h"] - self.p_from[2])
            if tau >= T:
                if P["park"]:
                    self.go("done", t)
                else:
                    self.go("back", t)
                    self.tilt_back0 = self.tilt
        elif self.state == "up":
            self.target = self.p_from + [0, 0, 0.08 * smooth(tau / P["t_up"])]     # 不再跟着带子走：左臂往下游够不远
            if tau >= P["t_up"]:
                if self.stay:
                    self.go("hover", t)
                else:
                    self.retire(t)
        elif self.state == "back":
            self.target = self.p_from + smooth(tau / P["t_back"]) * (self.home - self.p_from)
            self.tilt = self.tilt_back0 * (1 - smooth(tau / P["t_back"]))
            if tau >= P["t_back"]:
                self.go("done", t)
                self.tilt = 0.0


class Expert:
    def __init__(self, belt_speed: float, belt_top: float, home_tcp: dict, flat: np.ndarray, feasible, params=None,
                 boundary=None, keypoints=None, tri=None, bases=None):
        self.P = {**DEFAULTS, **(params or {})}
        self.tri = None if tri is None else np.asarray(tri)      # 布料三角形（顶点号），quick 算布面法向用
        self.bases = {k: np.asarray(v, float)[:2] for k, v in (bases or {}).items()}   # 两台臂底座的世界 x、y（quick 算默认闭合方向）
        self.v, self.belt_top, self.flat, self.feasible = belt_speed, belt_top, np.asarray(flat), feasible
        self.arms = {s: Arm(s, home_tcp[s], self.P, belt_speed, belt_top) for s in ("Left", "Right")}
        self.phase, self.t_phase, self.log = "wait", 0.0, []
        fc = self.flat[:, :2] - self.flat[:, :2].mean(0)
        self.flat_c = fc
        bhw = self.P["body_hw"]
        self.sleeve = np.abs(fc[:, 0]) > bhw            # 平铺时衣身在 x ∈ [-0.13, 0.13]，外面是袖子（长袖；B 的 T 恤 body_hw = 0.092）
        self.hem_band = (fc[:, 1] < fc[:, 1].min() + 0.04) & (np.abs(fc[:, 0]) < bhw)
        # 单层布在 1.5 cm 半径里大约有几个顶点：平铺状态（前后两层叠着）的一半
        rs = np.random.default_rng(0).choice(len(fc), 200, replace=False)
        dd = ((fc[None, :, :] - fc[rs, None, :]) ** 2).sum(-1)
        self.single_layer = max(1.0, float(np.median((dd < 0.015 ** 2).sum(1))) / 2.0)
        self.t_next_pick = 0.0
        # 衣服的"角"（LeHome check_point：0/1 两肩、2/3 两个袖口、4/5 下摆两侧）。成对：同一条边的两头。
        # lift 时两只手抓同一对的两头，衣服就挂成一整片（参考录像那样）；抓在不相干的两处，衣服被拉成扭着的一条（batch_lift5）
        self.kp = dict(keypoints or {})
        self.kp_pair = {"cuff_l": "cuff_r", "cuff_r": "cuff_l", "shoulder_l": "shoulder_r", "shoulder_r": "shoulder_l",
                        "hem_l": "hem_r", "hem_r": "hem_l", "waist_l": "waist_r", "waist_r": "waist_l"}   # waist：裤子（11-03）
        self.kp_weight = {"cuff_l": 1.0, "cuff_r": 1.0, "shoulder_l": 0.7, "shoulder_r": 0.7, "hem_l": 0.5, "hem_r": 0.5}
        self.kp_A = None
        # 布料的边：边界顶点（只属于一个三角形的边上的顶点）平铺时 1 cm 内的顶点
        self.near_edge = np.zeros(len(fc), bool)
        if boundary is not None and len(boundary):
            from scipy.spatial import cKDTree
            self.near_edge[np.unique(np.concatenate(cKDTree(self.flat[:, :2]).query_ball_point(self.flat[boundary, :2], 0.01)))] = True
        body = np.abs(fc[:, 0]) < bhw
        self.collar = body & (fc[:, 1] > fc[:, 1].max() - self.P["collar_h"])   # 平铺时衣身最上面那 5 cm（领口和两肩，网格很密，5137 个顶点）
        xb = np.clip(np.floor((fc[:, 0] + 0.15) / 0.01).astype(int), 0, 30)
        ybot = np.full(31, np.inf)
        np.minimum.at(ybot, xb[body], fc[body, 1])
        self.hem_fix = body & (fc[:, 1] < ybot[xb] + 0.04)   # 平铺时衣身每一列最下面 4 cm（下摆那一条）
        self.body_idx = np.where(np.abs(fc[:, 0]) < bhw - 0.02)[0]     # fling2 配准只用衣身：袖子乱放的时候配不准
        from scipy.spatial import cKDTree
        self.flat_tree = cKDTree(fc)
        self.A0 = cells(self.flat)
        self.stage0 = self.stage0_done = False
        self.pair_tries = self.n_refling = 0
        self.n_relay = 0                   # relay_ok：铺完袖子以后已经重挂过几次
        self.kp_fixed = {}                 # fix_kp：每个角已经补过几次
        self.unfold_cnt = {}               # unfold：每只袖子已经拉过几次
        self.n_stretch = 0                 # stretch_n：已经抻过几次衣身
        if self.P["strategy"] in ("fling2", "tpose", "quick"):
            self.P["lay_move"] = 1.0       # 松手那 0.3 s 手也跟着带子走，不然把刚铺好的布往回拽
        if self.P["strategy"] == "quick":   # 目标点：平铺时离领口四个点 / 袖口 q_tol 以内的顶点
            # 肩线外端（shoulder_tip_l / _r，肩和袖子接缝那里）：从领口那头（collar_l / _r）经过 LeHome 的肩点往外延长到 q_tip_k 倍，
            # 取平铺时最近的顶点。11-01 b09：抓 LeHome 的两个肩（肩线中段，平铺时只隔 0.12 m，身宽 0.18 m），挂起来两边往里折成口袋
            for sd in ("l", "r"):
                if f"collar_{sd}" in self.kp and f"shoulder_{sd}" in self.kp:
                    c, s = self.flat_c[self.kp[f"collar_{sd}"]], self.flat_c[self.kp[f"shoulder_{sd}"]]
                    goal = c + self.P["q_tip_k"] * (s - c)
                    self.kp[f"shoulder_tip_{sd}"] = int(np.argmin(np.linalg.norm(self.flat_c - goal, axis=1)))
            # 袖口上角（sleeve_top_l / _r）：平铺时最外面 1.5 cm 里最高的顶点。11-03：抓肩（不管是 LeHome 的肩还是肩外端）挂起来，
            # 两只袖子都顺着身体垂下来、铺下去盖在衣身两边（袖子占平铺面积的 10%）；抓两个袖口上角拉成 T 字，袖子上沿和肩线拉直
            for sd, sx in (("l", -1.0), ("r", 1.0)):
                xo = sx * self.flat_c[:, 0]
                m = np.where(xo > xo.max() - 0.015)[0]
                self.kp[f"sleeve_top_{sd}"] = int(m[np.argmax(self.flat_c[m, 1])])
            # 衣身上角（body_top_l / _r）：平铺时 x = ±衣身半宽（最下面 5 cm 那一条的半宽）1 cm 以内最高的顶点，就是肩线上和衣身一样宽的两点。
            # 11-03 下午 e15b_width.py：抓 LeHome 的两个肩（两手只隔衣身宽的 0.6–0.8）挂起来，衣身两边往里收，下摆挂着只有平铺宽的
            # 0.2–0.6，铺下去也这么窄；抓肩外端 / 袖口上角（隔 0.8–1.4）挂着的下摆有 0.8–1.3
            # 11-03 晚：有下摆两个角（hem_corner_l / _r，上衣）/ 腰头两个角（waist_corner_l / _r，裤子）就按它们量半宽；
            # 没有（11-03 以前转的 tshirt231tx、long0）照旧按平铺时最下面 / 最上面 5 cm 那一条
            yc = self.flat_c[:, 1]
            cl, cr = ("waist_corner_l", "waist_corner_r") if self.P["q_hw_band"] == "waist" else ("hem_corner_l", "hem_corner_r")
            if cl in self.kp and cr in self.kp:
                hw = float(np.mean([abs(self.flat_c[self.kp[k], 0]) for k in (cl, cr)]))
            else:
                band = (yc > yc.max() - 0.05) if self.P["q_hw_band"] == "waist" else (yc < yc.min() + 0.05)
                hw = float(np.percentile(np.abs(self.flat_c[band, 0]), 99))
            for sd, sx in (("l", -1.0), ("r", 1.0)):
                m = np.where(np.abs(self.flat_c[:, 0] - sx * hw) < 0.01)[0]
                self.kp[f"body_top_{sd}"] = int(m[np.argmax(self.flat_c[m, 1])])
            # q_open_gate 看的衣身：上衣 = 平铺时 |x| ≤ 衣身半宽（同 e15b_body.py），裤子 = 整条
            self.q_body = (np.ones(len(fc), bool) if self.P["q_hw_band"] == "waist"
                           else np.abs(self.flat_c[:, 0]) <= hw)
            d_kp = {n: np.linalg.norm(self.flat[:, :2] - self.flat[k, :2], axis=1) for n, k in self.kp.items()}
            self.q_dist = dict(d_kp)               # 每个角单独一类（shoulder_l 这些）
            col = [n for n in ("collar_back", "collar_front", "collar_l", "collar_r") if n in d_kp]
            if col:                                # 裤子没有领口、袖口这两类
                self.q_dist["collar"] = np.min([d_kp[n] for n in col], axis=0)
            if "cuff_l" in d_kp and "cuff_r" in d_kp:
                self.q_dist["sleeve"] = np.minimum(d_kp["cuff_l"], d_kp["cuff_r"])
            self.q_mask = {k: d < self.P["q_tol"] for k, d in self.q_dist.items()}
            # 左手从衣服团上抓第一下用没收窄的：b23 衣身上角收窄以后，19 条里 8 条左手在团上找不到上角、改抓团顶走换手（大多失败）
            self.q_mask_pile = {k: m.copy() for k, m in self.q_mask.items()}
            self.q_alt = [k for k in str(self.P["q_first_alt"]).split("|") if k and k in self.kp]
            if self.P["q_body_top_strict"]:
                # 衣身上角只认衣身上、和那个角同一层的点：q_tol 3 cm 以内的点挑点时总往外挑（离另一只手越远分越高），挑到的是
                # 衣身外面的袖子，或者平铺时叠在衣身角上的袖子（b22 长袖重抓挑到 x 0.115、比带面高 2 cm 的点，衣服挂短了 7 cm）
                for sd in ("l", "r"):
                    k = self.kp[f"body_top_{sd}"]
                    self.q_mask[f"body_top_{sd}"] &= ((np.abs(self.flat_c[:, 0]) <= hw + 0.005)
                                                      & (self.flat_c[:, 1] >= self.flat_c[k, 1] - 0.03)
                                                      & (np.abs(self.flat[:, 2] - self.flat[k, 2]) < 0.008))
            self.q_hold = {}               # 每只手抓的是哪一类点（collar / sleeve / top）
        if self.P["strategy"] == "tpose":
            self.P["n_refling"] = 0        # tpose 铺完直接补救（再挂一次要重新抓两个袖口）

    def _enter(self, name, t, **info):
        self.phase, self.t_phase = name, t
        self.log.append({"t_s": round(t, 3), "phase": name, **info})

    def _plan(self, side, pts, tilts=None, closing=None):
        """预测要经过的几个点都解得出 IK 的最小倾角（closing：给定的闭合方向，见 Arm.closing）。"""
        for tilt in (self.P["tilts"] if tilts is None else tilts):
            if all((self.feasible(side, p, tilt) if closing is None else self.feasible(side, p, tilt, closing=closing)) for p in pts):
                return tilt
        return None

    def _path(self, n, lead, t_app=None):
        """顶点 n（lead 秒后出发）的接近点 / 合爪点 / 合爪完的位置，都按带速预测。"""
        P, v = self.P, self.v
        t_app = P["t_app"] if t_app is None else t_app
        a = n + [v * (lead + t_app), 0, P["h_app"]]
        g = n + [v * (lead + t_app + P["t_desc"]), 0, 0]
        g[2] = max(n[2] - P["dz_grasp"], self.belt_top + P["min_tcp"])
        c = g + [v * (P["t_close"] + P["t_settle"]), 0, 0]
        return a, g, c

    def _cands(self, cloth, y_lo, y_hi, x_max, avoid=None, ref=None):
        x_back = float(np.percentile(cloth[:, 0], 3))
        mask = exposed(cloth) & (cloth[:, 0] <= x_max) & (cloth[:, 1] >= y_lo) & (cloth[:, 1] <= y_hi)
        if avoid is not None:
            mask &= np.linalg.norm(cloth[:, :2] - np.asarray(avoid)[:2], axis=1) >= 0.08
        if self.P["hem"]:
            hem = mask & self.hem_band
            if ref is not None:
                dx = np.abs(self.flat_c[:, 0] - self.flat_c[ref, 0])
                hem &= (dx >= 0.12) & (dx <= 0.25)
            if hem.any():
                mask = hem
        ridge = mask & (cloth[:, 2] - self.belt_top >= self.P["min_ridge"])
        if ridge.any():
            mask = ridge
        cand = np.where(mask)[0]
        y_mid = 0.5 * (y_lo + y_hi)
        score = 2.0 * (cloth[cand, 2] - self.belt_top) - 0.3 * (cloth[cand, 0] - x_back) - 0.3 * np.abs(cloth[cand, 1] - y_mid)
        score = score + self.P["edge"] * self.near_edge[cand]
        if len(cand) and self.P["thin"]:
            # 厚度：周围 1.5 cm（水平）内的顶点数 ÷ 单层布在同样范围里的顶点数 = 大约叠了几层。只算按高度排前 64 的候选
            top = np.argsort(-score)[:64]
            cand, score = cand[top], score[top]
            d2 = ((cloth[None, :, :2] - cloth[cand, None, :2]) ** 2).sum(-1)
            layers = (d2 < 0.015 ** 2).sum(1) / self.single_layer
            score = score - self.P["thin"] * 0.02 * np.clip(layers - 2.0, 0, None)
        return cand, score

    def _pick_right(self, cloth):
        P = self.P
        x_back = float(np.percentile(cloth[:, 0], 3))
        cy = float(np.median(cloth[:, 1]))
        cand, score = self._cands(cloth, cy + 0.01, cy + P["band"], x_back + 0.12)
        top = float(cloth[:, 2].max()) + P["clear"] + 0.015
        for idx in cand[np.argsort(-score)][:12]:
            a, g, c = self._path(cloth[idx], 0.0)
            a[2] = max(a[2], top)
            carry_end = c + [self.v * 1.5, 0, 0]          # 等左手抓住，最多再跟着带子走约 1.5 s
            tilt = self._plan("Right", (a, g, c, carry_end))
            if tilt is not None:
                return int(idx), tilt, c
        return None

    def _pick_left(self, cloth, lead, x_limit, ref, avoid):
        """x_limit：左手合爪那一刻允许的最大 x（右手那时的 x + 2 cm）。"""
        P = self.P
        T_g = lead + P["t_app"] + P["t_desc"]
        cy = float(np.median(cloth[:, 1]))
        cand, score = self._cands(cloth, cy - P["band"], cy - 0.01, x_limit - self.v * T_g, avoid=avoid,
                                  ref=ref if self.P["hem"] and self.hem_band[ref] else None)
        if len(cand) and ref is not None and not (self.P["hem"] and self.hem_band[ref]):
            d_flat = np.linalg.norm(self.flat[cand, :2] - self.flat[ref, :2], axis=1)
            score = score - 2.0 * np.abs(d_flat - P["d_pair"])
        top = float(cloth[:, 2].max()) + P["clear"] + 0.015
        for idx in cand[np.argsort(-score)][:12]:
            a, g, c = self._path(cloth[idx], lead)
            a[2] = max(a[2], top)
            tilt = self._plan("Left", (a, g, c, c + [self.v * 0.6, 0, 0]))
            if tilt is not None:
                return int(idx), tilt
        return None

    def _abort(self, name, t):
        self._enter(name, t)
        for arm in self.arms.values():
            if arm.state not in ("home", "done"):
                arm.go("release", t)

    def step(self, t: float, cloth: np.ndarray, tcp_now: dict) -> dict:
        """返回 {臂: (目标 TCP 位置, 夹爪开口, 倾角°)}。"""
        P = self.P
        R, L = self.arms["Right"], self.arms["Left"]
        self.tcp_now = tcp_now
        for s_, a in self.arms.items():
            a.tcp = None if tcp_now is None else tcp_now.get(s_)
        if P["strategy"] == "pull":
            return self._step_pull(t, cloth)
        if P["strategy"] == "lift":
            return self._step_lift(t, cloth)
        if P["strategy"] == "fling2":
            return self._step_fling2(t, cloth)
        if P["strategy"] == "tpose":
            return self._step_tpose(t, cloth)
        if P["strategy"] == "quick":
            return self._step_quick(t, cloth)
        if self.phase == "wait":
            x_back = float(np.percentile(cloth[:, 0], 3))
            lead = P["t_app"] + P["t_desc"] + P["t_close"] + P["t_settle"]
            if x_back + 0.05 + self.v * lead >= P["grab_x"] and t >= self.t_next_pick:
                self.t_next_pick = t + P["pick_every"]
                pr = self._pick_right(cloth)
                pl = None
                if pr is not None:
                    # 左手合爪的时刻比右手晚 left_lag：那时右手在 c_x + v·left_lag
                    x_limit = pr[2][0] + self.v * P["left_lag"] + 0.02
                    pl = self._pick_left(cloth, P["left_lag"], x_limit, pr[0], cloth[pr[0]])
                if pr is None or pl is None:
                    if x_back > P["retry_until"]:
                        self._enter("no_pick", t, x_back=round(x_back, 3), right=pr is not None)
                    else:
                        self.log.append({"t_s": round(t, 3), "event": "pick_later", "x_back_m": round(x_back, 3),
                                         "right": pr is not None})
                else:
                    R.start(t, pr[0], pr[1])
                    L.start(t, pl[0], pl[1], delay=P["left_lag"])
                    d = float(np.linalg.norm(self.flat[pr[0], :2] - self.flat[pl[0], :2]))
                    self._enter("grasp", t, pile_back_x_m=round(x_back, 4), pile_center_m=cloth.mean(0).round(4).tolist(),
                                right={"node": pr[0], "tilt_deg": pr[1], "node_world_m": cloth[pr[0]].round(4).tolist()},
                                left={"node": pl[0], "tilt_deg": pl[1], "node_world_m": cloth[pl[0]].round(4).tolist()},
                                flat_distance_m=round(d, 4))
        elif self.phase == "grasp":
            if R.state == "carry" and R.grip_ok is False:
                self._abort("right_missed", t)
            elif L.state == "carry" and L.grip_ok is False:
                if L.tries <= P["left_retries"]:
                    L.go("reopen", t)
                    self.log.append({"t_s": round(t, 3), "arm": "Left", "event": "missed_retry"})
                else:
                    self._abort("left_missed", t)
            elif L.state == "reopen" and t - L.t0 >= 0.3:
                # 右手还在跟着带速走：左手合爪的时候，右手已经往前走了 v·(t_app + t_desc)
                x_limit = float(R.target[0]) + self.v * (P["t_app"] + P["t_desc"]) + 0.02
                pl = self._pick_left(cloth, 0.0, x_limit, R.node, R.target)
                if pl is None:
                    self._abort("left_missed", t)
                else:
                    L.start(t, pl[0], pl[1])
                    self.log.append({"t_s": round(t, 3), "arm": "Left", "event": "repick", "node": pl[0],
                                     "tilt_deg": pl[1], "node_world_m": cloth[pl[0]].round(4).tolist()})
            elif R.state == "carry" and L.state == "carry" and R.grip_ok and L.grip_ok:
                x_hold = float(R.target[0]) + self.v * P["t_lift"] / 2
                for arm, y in ((R, P["y_right"]), (L, P["y_left"])):
                    arm.hold_pt = np.array([x_hold, y, self.belt_top + P["h_hold"]])
                    arm.go("lift", t)
                self._enter("stop", t, hold_x_m=round(x_hold, 4))
        elif self.phase == "stop":
            if R.state == "hold" and L.state == "hold":
                self._enter("drag", t)
        elif self.phase == "drag":
            if t - self.t_phase >= P["drag_s"]:
                for s, arm in self.arms.items():
                    self.log.append({"t_s": round(t, 3), "arm": s, "event": "before_lay",
                                     "node_to_tcp_m": round(float(np.linalg.norm(cloth[arm.node] - arm.target)), 4)})
                    arm.go("lay", t)
                self._enter("lay", t)
        elif self.phase in ("lay", "right_missed", "left_missed"):
            if R.state in ("done", "home") and L.state in ("done", "home"):
                self._enter("done" if self.phase == "lay" else self.phase + "_done", t)
        for s, arm in self.arms.items():
            arm.update(t, cloth, self.log)
        return {s: (arm.target.copy(), arm.width, arm.tilt) for s, arm in self.arms.items()}

    # ---------------- pull：右手抓前端往自己那边拉，左手抓拖在后面的尾巴 ----------------
    def _pick_front(self, cloth):
        """右手：衣服团前端（下游端）露在上面、鼓起来、不太厚的点，按带速预测在 grab_x 合爪。"""
        P = self.P
        x_front = float(np.percentile(cloth[:, 0], 97))
        cy = float(np.median(cloth[:, 1]))
        cand, score = self._cands(cloth, cy - 0.10, cy + 0.10, x_front + 0.01)
        keep = cloth[cand, 0] >= x_front - 0.08
        cand, score = cand[keep], score[keep] + 0.5 * (cloth[cand[keep], 0] - x_front)
        top = float(cloth[:, 2].max()) + P["clear"] + 0.015
        for idx in cand[np.argsort(-score)][:12]:
            a, g, c = self._path(cloth[idx], 0.0)
            a[2] = max(a[2], top)
            D = (P["v_pull"] - self.v) * P["t_pull"]
            pull_end = c + [self.v * P["t_pull"] + D, 0, 0]
            pull_end[2] = self.belt_top + P["h_pull"]
            later = pull_end + [self.v * 3.5, 0, 0]           # 左手去抓尾巴、两手拉开、放下，这段时间一直跟着带速走
            tilt = self._plan("Right", (a, g, c, pull_end, later))
            if tilt is not None:
                return int(idx), tilt
        return None

    def _pick_tail(self, cloth, ref):
        """左手：拖在右手后面的尾巴（上游端）露在上面的点，平铺时离右手那一点越远越好。"""
        P = self.P
        x_back = float(np.percentile(cloth[:, 0], 3))
        cy = float(np.median(cloth[:, 1]))
        # 尾巴只在近侧找：左臂往远侧够不远（y = 0.40 时只到 x ≈ 0.10–0.15）。batch_pull pull_s0 在远侧挑，一直解不出 IK
        cand, score = self._cands(cloth, cy - 0.16, cy + 0.0, x_back + 0.08)
        if len(cand):
            d_flat = np.linalg.norm(self.flat[cand, :2] - self.flat[ref, :2], axis=1)
            score = score + 0.8 * np.minimum(d_flat, 0.40) - 0.5 * (cloth[cand, 0] - x_back)
        top = float(cloth[:, 2].max()) + P["clear"] + 0.015
        for idx in cand[np.argsort(-score)][:12]:
            a, g, c = self._path(cloth[idx], 0.0, P["t_app_tail"])
            a[2] = max(a[2], top)
            tilt = self._plan("Left", (a, g, c, c + [self.v * (P["t_stretch"] + P["t_lay"] + 0.3), 0, 0]))
            if tilt is not None:
                return int(idx), tilt, float(np.linalg.norm(self.flat[idx, :2] - self.flat[ref, :2]))
        return None

    def _step_pull(self, t, cloth):
        P = self.P
        R, L = self.arms["Right"], self.arms["Left"]
        if self.phase == "wait":
            x_front = float(np.percentile(cloth[:, 0], 97))
            lead = P["t_app"] + P["t_desc"] + P["t_close"] + P["t_settle"]
            if x_front - 0.04 + self.v * lead >= P["grab_x"] and t >= self.t_next_pick:
                self.t_next_pick = t + P["pick_every"]
                pr = self._pick_front(cloth)
                if pr is None:
                    if x_front > 0.25:
                        self._enter("no_pick", t, x_front=round(x_front, 3))
                    else:
                        self.log.append({"t_s": round(t, 3), "event": "pick_later", "x_front_m": round(x_front, 3)})
                else:
                    R.start(t, pr[0], pr[1])
                    self._enter("grasp", t, x_front_m=round(x_front, 4), pile_center_m=cloth.mean(0).round(4).tolist(),
                                right={"node": pr[0], "tilt_deg": pr[1], "node_world_m": cloth[pr[0]].round(4).tolist()})
        elif self.phase == "grasp":
            if R.state == "carry" and R.grip_ok is False:
                self._abort("right_missed", t)
            elif R.state == "carry" and R.grip_ok and not R.pulled:
                R.go("pull", t)
                self._enter("pull", t)
        elif self.phase == "pull":
            if R.state == "carry" and R.pulled and L.state in ("home", "reopen") and t >= self.t_next_pick:
                self.t_next_pick = t + P["pick_every"]
                pl = self._pick_tail(cloth, R.node)
                if pl is None:
                    if R.target[0] > 0.45:
                        self._abort("left_missed", t)
                else:
                    L.t_app = P["t_app_tail"]
                    L.start(t, pl[0], pl[1])
                    self.log.append({"t_s": round(t, 3), "arm": "Left", "event": "pick_tail", "node": pl[0], "tilt_deg": pl[1],
                                     "node_world_m": cloth[pl[0]].round(4).tolist(), "flat_distance_to_right_m": round(pl[2], 4)})
            elif L.state == "carry" and L.grip_ok is False:
                if L.tries <= P["left_retries"]:
                    L.go("reopen", t)
                    self.log.append({"t_s": round(t, 3), "arm": "Left", "event": "missed_retry"})
                else:
                    self._abort("left_missed", t)
            elif L.state == "carry" and L.grip_ok and R.state == "carry":
                for arm in (R, L):
                    arm.go("stretch", t)
                self._enter("stretch", t, gap_x_m=round(float(R.target[0] - L.target[0]), 4))
        elif self.phase == "stretch":
            if R.stretched and L.stretched and R.state == "carry" and L.state == "carry":
                for s, arm in self.arms.items():
                    self.log.append({"t_s": round(t, 3), "arm": s, "event": "before_lay",
                                     "node_to_tcp_m": round(float(np.linalg.norm(cloth[arm.node] - arm.target)), 4)})
                    arm.go("lay", t)
                self._enter("lay", t, gap_x_m=round(float(R.target[0] - L.target[0]), 4))
        elif self.phase in ("lay", "right_missed", "left_missed"):
            if R.state in ("done", "home") and L.state in ("done", "home"):
                self._enter("done" if self.phase == "lay" else self.phase + "_done", t)
        for s, arm in self.arms.items():
            arm.update(t, cloth, self.log)
        return {s: (arm.target.copy(), arm.width, arm.tilt) for s, arm in self.arms.items()}

    # ---------------- lift：左手拎起来、右手抓垂下来的下端、两手拉开靠重力展平（参考录像的做法） ----------------
    # 为什么左手先拎：带子往 +x 走，衣服还贴在带面上的那部分总被拖到拎着的那只手的下游。
    # 上游那只手（左）拎，下游那只手（右）在自己这一侧抓下端，两条手臂不交叉；反过来右手先拎，左手就得伸到右臂底下去抓。
    def _local_top(self, cloth, p, r=0.06):
        near = np.linalg.norm(cloth[:, :2] - np.asarray(p)[:2], axis=1) < r
        return float(cloth[near, 2].max()) if near.any() else float(p[2])

    def _pick_top(self, cloth):
        """左手：衣服团中心附近露在最上面的点（拎起来以后其余部分垂下去）。"""
        P = self.P
        c = np.median(cloth[:, :2], axis=0)
        r_c = np.linalg.norm(cloth[:, :2] - c, axis=1)
        near_cuff = np.zeros(len(cloth), bool)
        for name in ("cuff_l", "cuff_r"):
            if name in self.kp:
                near_cuff |= np.linalg.norm(self.flat[:, :2] - self.flat[self.kp[name], :2], axis=1) < 0.04
        # 衣服团中心 7 cm 内的点都能挑；袖口在衣服团边上（15 cm 内）露着也算，两手抓两个袖口时衣服挂开最宽
        mask = exposed(cloth) & ((r_c < 0.07) | (near_cuff & (r_c < 0.15)))
        cand = np.where(mask)[0]
        if len(cand) == 0:
            return None
        top = float(cloth[:, 2].max()) + P["clear"] + 0.015
        score = cloth[cand, 2].astype(float).copy() - P["sleeve_pen"] * self.sleeve[cand]
        near_kp = {}
        for name, k in self.kp.items():           # 离某个角（平铺状态里）近的候选加分；袖口加得最多（两手抓两个袖口）
            d = np.linalg.norm(self.flat[cand, :2] - self.flat[k, :2], axis=1)
            is_cuff = name.startswith("cuff")
            hit = d < (0.04 if is_cuff else 0.03)
            score[hit] += P["cuff_bonus"] if is_cuff else P["kp_bonus"] * self.kp_weight[name]
            if is_cuff:                           # 袖口本来就在袖子上，把前面扣的袖子分加回来
                score[hit] += P["sleeve_pen"]
            for i in np.where(hit)[0]:
                near_kp.setdefault(int(cand[i]), name)
        for idx in cand[np.argsort(-score)][:10]:
            self.kp_A = near_kp.get(int(idx))
            a, g, c_ = self._path(cloth[idx], 0.0)
            a[2] = max(a[2], top)
            spread = np.array([P["x_mid"] - 0.20, P["y_spread"], self.belt_top + P["h_spread"]])
            lay_end = np.array([P["x_mid"] - 0.20 + self.v * P["t_lay2"] / 2, P["y_lay"], self.belt_top + P["h_lay"]])
            tg = self._plan("Left", (a, g, c_))
            ts, tl = self._plan("Left", (spread,), P["tilts_high"]), self._plan("Left", (lay_end,))
            if tg is None or ts is None or tl is None:
                continue
            for h in (P["h_lift"], P["h_lift"] - 0.04, P["h_lift"] - 0.08):        # 够不着就拎低一点
                hold = np.array([c_[0] + self.v * P["t_lift_hang"] / 2, P["y_lift"], self.belt_top + h])
                th = self._plan("Left", (hold,), P["tilts_high"])
                if th is not None:
                    return int(idx), (tg, th, ts, tl), hold
        return None

    def _pick_bottom(self, cloth, ref, x_hand, strict_cuff=False):
        """右手：垂下来贴着带面、被带子往下游拖出来的那一截，挑它下游的末端（上方没有垂着的布），平铺时离左手那一点越远越好。"""
        P = self.P
        low = cloth[:, 2] < self.belt_top + 0.035
        mask = low & exposed(cloth) & (cloth[:, 0] >= x_hand + 0.03) & (cloth[:, 1] >= 0.20) & (cloth[:, 1] <= 0.48)
        cand = np.where(mask)[0]
        if len(cand) == 0:
            return None
        # 上方 3.5 cm 内不能有垂着的布（局部最高点比这个点高不过 7 cm）
        clear_above = np.array([self._local_top(cloth, cloth[i], 0.035) < cloth[i, 2] + 0.07 for i in cand])
        cand = cand[clear_above]
        if len(cand) == 0:
            return None
        if strict_cuff and self.kp_A is not None and self.kp_A.startswith("cuff"):
            k2 = self.kp[self.kp_pair[self.kp_A]]          # tpose：左手抓的是袖口，先只等另一个袖口
            cand = cand[np.linalg.norm(self.flat[cand, :2] - self.flat[k2, :2], axis=1) < 0.04]
            if len(cand) == 0:
                return None
        d_flat = np.linalg.norm(self.flat[cand, :2] - self.flat[ref, :2], axis=1)
        lo, hi = P["pair_dist"]
        dy = np.abs(self.flat_c[cand, 1] - self.flat_c[ref, 1])       # 平铺时两点的高度差：越小，两点连线越横
        score = (0.5 * (cloth[cand, 0] - x_hand) - 2.0 * np.clip(lo - d_flat, 0, None) - 2.0 * np.clip(d_flat - hi, 0, None)
                 - 1.5 * dy - 1.0 * self.sleeve[cand] + P["edge"] * self.near_edge[cand])
        if self.kp_A is not None and self.kp_A.startswith("cuff"):        # 左手抓的是袖口：右手只管去抓另一个袖口
            k2 = self.kp[self.kp_pair[self.kp_A]]
            d2 = np.linalg.norm(self.flat[cand, :2] - self.flat[k2, :2], axis=1)
            score = 0.5 * (cloth[cand, 0] - x_hand) + 3.0 * np.clip(0.08 - d2, 0, None) / 0.08
        elif self.kp_A is not None and self.kp_pair[self.kp_A] in self.kp:   # 左手抓的是一个角：右手去抓同一条边另一头的那个角
            k2 = self.kp[self.kp_pair[self.kp_A]]
            d2 = np.linalg.norm(self.flat[cand, :2] - self.flat[k2, :2], axis=1)
            score = score + 1.0 * np.clip(0.10 - d2, 0, None) / 0.10
        else:                                    # 左手抓的不是角：袖口也算好点（衣服至少一边挂得开）
            for k2 in (self.kp.get("cuff_l"), self.kp.get("cuff_r")):
                if k2 is not None:
                    d2 = np.linalg.norm(self.flat[cand, :2] - self.flat[k2, :2], axis=1)
                    score = score + 1.0 * np.clip(0.06 - d2, 0, None) / 0.06
        spread = np.array([P["x_mid"] + 0.20, P["y_spread"], self.belt_top + P["h_spread"]])
        lay_end = np.array([P["x_mid"] + 0.20 + self.v * P["t_lay2"] / 2, P["y_lay"], self.belt_top + P["h_lay"]])
        for idx in cand[np.argsort(-score)][:12]:
            n = cloth[idx]
            a, g, c = self._path(n, 0.0, P["t_app_bottom"])
            a[2] = max(n[2] + P["h_app"], self._local_top(cloth, n, 0.04) + P["clear"] + 0.015)
            tg = self._plan("Right", (a, g, c))
            ts, tl = self._plan("Right", (spread,), P["tilts_high"]), self._plan("Right", (lay_end,))
            if tg is not None and ts is not None and tl is not None:
                return int(idx), (tg, None, ts, tl), float(np.linalg.norm(self.flat[idx, :2] - self.flat[ref, :2])), float(a[2])
        return None

    def _step_lift(self, t, cloth):
        P = self.P
        R, L = self.arms["Right"], self.arms["Left"]
        if R.node is not None and R.state in ("pending", "app", "desc") and getattr(self, "prev_cloth", None) is not None:
            dt = t - self.prev_cloth[0]
            if dt > 1e-6:
                v = (cloth[R.node] - self.prev_cloth[1][R.node]) / dt
                v[2] = 0.0
                R.vtrack = v if R.vtrack is None else 0.7 * R.vtrack + 0.3 * v
        self.prev_cloth = (t, cloth.copy())
        if self.phase == "wait":
            c = float(np.median(cloth[:, 0]))
            lead = P["t_app"] + P["t_desc"] + P["t_close"] + P["t_settle"]
            if c + self.v * lead >= P["grab_x_lift"] and t >= self.t_next_pick:
                self.t_next_pick = t + P["pick_every"]
                pk = self._pick_top(cloth)
                if pk is None:
                    if c > 0.0:
                        self._enter("no_pick", t, pile_center_x=round(c, 3))
                    else:
                        self.log.append({"t_s": round(t, 3), "event": "pick_later", "pile_center_x_m": round(c, 3)})
                else:
                    L.start(t, pk[0], pk[1][0])
                    L.tilt_hold, L.tilt_spread, L.tilt_lay = pk[1][1:]
                    L.hold_pt = pk[2]
                    self._enter("grasp_top", t, pile_center_m=cloth.mean(0).round(4).tolist(), corner=self.kp_A,
                                left={"node": pk[0], "tilt_deg": list(pk[1]), "node_world_m": cloth[pk[0]].round(4).tolist(),
                                      "lift_to_m": np.round(pk[2], 4).tolist()})
        elif self.phase == "grasp_top":
            if L.state == "carry" and L.grip_ok is False:
                self._abort("top_missed", t)
            elif L.state == "carry" and L.grip_ok:
                L.go("lift_hang", t)
                # 右手同时挪到左手下游、带面上方 12 cm 候着（拖出来的那一截大概会在那里）
                R.ready_pt = np.array([float(L.hold_pt[0]) + 0.16, P["y_lift"] + 0.02, self.belt_top + 0.12])
                R.go("ready", t)
                self._enter("lift", t)
        elif self.phase == "lift":
            if L.lifted and L.state == "hang" and t - L.t0 >= P["t_hang_settle"] and t >= self.t_next_pick:
                self.t_next_pick = t + P["pick_every"]
                strict = P["strategy"] == "tpose" and t - L.t0 < P["cuff_wait"]
                pb = self._pick_bottom(cloth, L.node, float(L.target[0]), strict_cuff=strict)
                if pb is None:
                    # 贴着带面的布太少（< 3%），带子拖不出那一截：每 0.5 s 放低 2 cm，最低到 h_lift_min。
                    # 只在"一点都没贴着"时放低的话，放低一次刚好碰到带面就停了，那一点布在垂着的布正下方、摩擦太小拖不出来
                    # （batch_lift4 的 s1、s2：最低点离带面 1 cm，3 s 里一动不动）
                    n_low = int((cloth[:, 2] < self.belt_top + 0.035).sum())
                    if (n_low < 0.03 * len(cloth) and t >= getattr(self, "t_next_lower", 0.0)
                            and L.hold_pt[2] - 0.02 >= self.belt_top + P["h_lift_min"] - 1e-6):
                        self.t_next_lower = t + 0.5
                        L.hold_pt = L.hold_pt + [0, 0, -0.02]
                        self.log.append({"t_s": round(t, 3), "arm": "Left", "event": "lower_hang", "low_nodes": n_low,
                                         "hold_z_above_belt_m": round(float(L.hold_pt[2] - self.belt_top), 3)})
                    elif (n_low >= 0.03 * len(cloth) and getattr(self, "n_nudge", 0) < 2
                          and t - getattr(self, "t_nudge", L.t0) > 2.0):
                        # 贴着带面的布够多，可都堆在手底下（被垂着的衣服拽住，带子拖不走）：手往上游挪 5 cm，把那堆布相对拉到下游
                        # （batch_lift6 s0：在 1.30 m 挂了 9 s，右手一直挑不到点）
                        self.n_nudge = getattr(self, "n_nudge", 0) + 1
                        self.t_nudge = t
                        L.hold_pt = L.hold_pt + [-0.05, 0, 0]
                        self.log.append({"t_s": round(t, 3), "arm": "Left", "event": "nudge_upstream", "low_nodes": n_low,
                                         "hold_x_m": round(float(L.hold_pt[0]), 3)})
                    elif t - L.t0 > 9.0:
                        self._abort("bottom_missed", t)
                else:
                    R.t_app = P["t_app_bottom"]
                    R.start(t, pb[0], pb[1][0])
                    R.tilt_spread, R.tilt_lay = pb[1][2], pb[1][3]
                    R.vtrack = None
                    R.app_z = pb[3]
                    self.d_pair_now = pb[2]
                    self._enter("grasp_bottom", t, right={"node": pb[0], "tilt_deg": list(pb[1]),
                                "node_world_m": cloth[pb[0]].round(4).tolist(), "flat_distance_to_left_m": round(pb[2], 4)})
        elif self.phase == "grasp_bottom":
            if R.state == "carry" and R.grip_ok is False:
                if R.tries <= P["left_retries"]:
                    R.go("reopen", t)
                    self.log.append({"t_s": round(t, 3), "arm": "Right", "event": "missed_retry"})
                    self.phase = "lift"
                else:
                    self._abort("bottom_missed", t)
            elif R.state == "carry" and R.grip_ok and P["strategy"] == "tpose":
                self._tpose_spread(t)
            elif R.state == "carry" and R.grip_ok:
                sep = min(P["sep_max"], 0.9 * self.d_pair_now)
                x_mid = P["x_mid"]
                z = self.belt_top + P["h_spread"]
                L.hold_pt = np.array([x_mid - sep / 2, P["y_spread"], z])
                R.hold_pt = np.array([x_mid + sep / 2, P["y_spread"], z])
                L.go("spread", t)
                R.go("spread", t)
                self._enter("spread", t, separation_m=round(sep, 3), x_mid_m=round(x_mid, 3))
        elif self.phase == "spread":
            if L.spread_done and R.spread_done and L.state == "hang" and R.state == "hang" and t - max(L.t0, R.t0) >= P["t_hang"]:
                for arm in (L, R):
                    arm.go("fling_up", t)
                self._enter("fling", t)
        elif self.phase == "fling" and (P["strategy"] == "tpose" or (P["strategy"] == "fling2" and P["stage0_lay45"])):
            if L.flung and R.flung:
                for a in (L, R):
                    a.stay = True                 # 铺完停在那里，接着重挂 / 补救
                    a.go("drop", t)
                self._enter("drop", t, cloth_lowest_above_belt_m=round(float(cloth[:, 2].min() - self.belt_top), 4))
        elif self.phase == "fling":
            if L.flung and R.flung:
                for s_, arm in self.arms.items():
                    self.log.append({"t_s": round(t, 3), "arm": s_, "event": "before_lay",
                                     "node_to_tcp_m": round(float(np.linalg.norm(cloth[arm.node] - arm.target)), 4)})
                    arm.go("lay2", t)
                self._enter("lay", t, cloth_lowest_above_belt_m=round(float(cloth[:, 2].min() - self.belt_top), 4),
                            cloth_highest_above_belt_m=round(float(cloth[:, 2].max() - self.belt_top), 4))
        elif self.phase in ("lay", "top_missed", "bottom_missed"):
            if R.state in ("done", "home") and L.state in ("done", "home"):
                self._enter("done" if self.phase == "lay" else self.phase + "_done", t)
        for s_, arm in self.arms.items():
            arm.update(t, cloth, self.log)
        return {s_: (arm.target.copy(), arm.width, arm.tilt) for s_, arm in self.arms.items()}

    # ---------------- fling2：两只手抓两个肩挂开、扬、铺（DexGarmentLab Fling Tops 第一段），再按平铺的样子补救 ----------------
    def _coverage(self, cloth):
        return cells(cloth) / self.A0

    def _pick_pair(self, cloth, names=(("shoulder_l", "cuff_l"), ("shoulder_r", "cuff_r"))):
        """两只手各抓一个肩：离肩（平铺时）kp_tol 内、露在上面的点；世界 x 小的给左手（两条手臂不交叉）。
        names 换成两个下摆角就是 hem_pair 的后备（两个肩凑不齐时）。
        返回 ({臂: (顶点, 下爪倾角, 挂开倾角, 铺完倾角, 挂开的位置)}, 平铺时两点距离, 挂开时两手间距)。"""
        P = self.P
        if any(n not in self.kp for n, _ in names):
            return None
        ex = exposed(cloth)
        sets = []
        for name, cuff in names:
            aim = self.flat[self.kp[name], :2].copy()
            if P["pair_out"] > 0 and cuff in self.kp:
                # 不抓肩本身，抓肩往袖口方向 pair_out 的地方（袖子上沿）：两只手挂得比衣身宽，袖子垂在衣身两侧外面，
                # 铺下去袖子在衣身旁边、不压在衣身上（抓肩的话两手隔 0.146 m、衣身宽约 0.20 m，袖子垂在衣身前后，铺完都折在衣身上）
                u = self.flat[self.kp[cuff], :2] - aim
                aim = aim + P["pair_out"] * u / np.linalg.norm(u)
            d = np.linalg.norm(self.flat[:, :2] - aim, axis=1)
            m = np.where(ex & (d < P["kp_tol"]))[0]
            sets.append((m[np.argsort(d[m])][:6], d))
        pairs = []
        for i in sets[0][0]:
            for j in sets[1][0]:
                a, b = (i, j) if cloth[i, 0] <= cloth[j, 0] else (j, i)
                if np.linalg.norm(cloth[a, :2] - cloth[b, :2]) < P["pair_min_sep"] or cloth[b, 0] - cloth[a, 0] < P["pair_min_dx"]:
                    continue
                pairs.append((float(sets[0][1][i] + sets[1][1][j]), int(a), int(b)))
        pairs.sort()
        for _, a, b in pairs[:12]:
            d_flat = float(np.linalg.norm(self.flat[a, :2] - self.flat[b, :2]))
            sep = float(np.clip(0.95 * d_flat, 0.12, 0.30))
            plan = {}
            for side, n, sx in (("Left", a, -1.0), ("Right", b, 1.0)):
                pa, g, c = self._path(cloth[n], 0.0)
                pa[2] = max(pa[2], self._local_top(cloth, cloth[n], 0.04) + P["clear"] + 0.015)
                hang = np.array([P["x_hang2"] + sx * sep / 2, P["y_hang2"], self.belt_top + P["h_hang2"]])
                lay_end = np.array([hang[0] + self.v * (P["t_lay3"] - 0.15), P["y_end2"], self.belt_top + P["h_lay"]])
                tg = self._plan(side, (pa, g, c))
                ts = self._plan(side, (hang, hang + [0, 0, P["h_fling"]]), P["tilts_high"]) if tg is not None else None
                tl = self._plan(side, (lay_end,), (25.0, 35.0, 0.0)) if ts is not None else None
                if tl is None:
                    break
                plan[side] = (n, tg, ts, tl, hang)
            if len(plan) == 2:
                return plan, d_flat, sep
        return None

    def _pick_flag(self, cloth):
        """先拖开：左手抓的点。露在上面、平铺时离肩（4 cm）或袖口（4 cm）近的加分，越靠上游越好；接近、下爪、合爪、拖完都要解得出。"""
        P = self.P
        ex = np.where(exposed(cloth))[0]
        if len(ex) == 0:
            return None
        bonus = np.zeros(len(ex))
        for name, w in (("shoulder_l", 0.10), ("shoulder_r", 0.10), ("cuff_l", 0.06), ("cuff_r", 0.06)):
            if name in self.kp:
                bonus += w * (np.linalg.norm(self.flat[ex, :2] - self.flat[self.kp[name], :2], axis=1) < 0.04)
        score = bonus - 0.5 * (cloth[ex, 0] - float(np.median(cloth[:, 0])))
        for idx in ex[np.argsort(-score)][:12]:
            a, g, c = self._path(cloth[idx], 0.0)
            a[2] = max(a[2], self._local_top(cloth, cloth[idx], 0.04) + P["clear"] + 0.015)
            end = np.array([c[0] - P["v_flag"] * P["t_flag"], c[1], self.belt_top + P["h_flag"]])
            tg = self._plan("Left", (a, g, c, end, end + [0, 0, 0.08]))
            if tg is not None:
                return int(idx), tg
        return None

    def _register(self, cloth):
        """平铺的样子（衣身那部分）到现在位置的二维刚体变换，可以是镜像（衣服翻过来了）。去掉误差最大的 30% 再配，配三次。
        返回 (R, t)：顶点 i 该在 flat_c[i] @ R.T + t。"""
        idx = self.body_idx
        Pf, Q = self.flat_c[idx], cloth[idx, :2]
        keep = np.ones(len(idx), bool)
        for _ in range(3):
            pm, qm = Pf[keep].mean(0), Q[keep].mean(0)
            U, _, Vt = np.linalg.svd((Pf[keep] - pm).T @ (Q[keep] - qm))
            R = Vt.T @ U.T
            tvec = qm - pm @ R.T
            res = np.linalg.norm(Pf @ R.T + tvec - Q, axis=1)
            keep = res <= np.percentile(res, 70)
        return R, tvec

    def _reg_residual(self, cloth):
        """衣身配准误差的中位数（m）：衣身铺平了才小。"""
        R, tv = self._register(cloth)
        idx = self.body_idx
        return float(np.median(np.linalg.norm(self.flat_c[idx] @ R.T + tv - cloth[idx, :2], axis=1)))

    def _pick_fix(self, cloth, side, R, tvec, both=False):
        """补救：这只手管的那一半里（按该在的 x 分，左手管上游那一半），露在上面、离该在的地方最远的点。
        返回 (顶点, 下爪倾角, 拉的倾角, 目标的世界位置, 误差)。"""
        P = self.P
        T = self.flat_c @ R.T + tvec
        err = np.linalg.norm(cloth[:, :2] - T, axis=1)
        x_split = float(np.median(T[:, 0]))
        half = (T[:, 0] <= x_split) if side == "Left" else (T[:, 0] > x_split)
        if both:                        # 另一只手已经够不着了：这只手两半都管
            half = np.ones(len(T), bool)
        tol = np.where(self.hem_fix, min(P["fix_tol_hem"], P["fix_tol"]), P["fix_tol"])
        cand = np.where(exposed(cloth) & half & (err > tol))[0]
        if not P["fix_collar"]:
            cand = cand[~self.collar[cand]]
        if P["fix_sleeve_only"]:
            cand = cand[self.sleeve[cand]]
        if P["fix_prefilter"]:
            gy = T[cand, 1]
            cand = cand[(gy >= BELT_Y[0] + P["goal_margin"]) & (gy <= BELT_Y[1] - P["goal_margin"])]
        lead = P["t_app_fix"] + P["t_desc"] + P["t_close"] + P["t_settle"]
        if P["fix_kp"]:
            ex_all = exposed(cloth)
            for name in ("cuff_l", "cuff_r", "hem_l", "hem_r", "shoulder_l", "shoulder_r"):
                k = self.kp.get(name)
                if k is None or self.kp_fixed.get(name, 0) >= 2 or not half[k] or err[k] <= P["fix_tol"]:
                    continue
                dk = np.linalg.norm(self.flat[:, :2] - self.flat[k, :2], axis=1)
                near_k = np.where(ex_all & (dk < 0.03) & (err > P["fix_tol"]))[0]
                for idx in near_k[np.argsort(dk[near_k])][:5]:
                    pl = self._fix_plan(cloth, side, int(idx), T, lead)
                    if pl is not None:
                        self.kp_fixed[name] = self.kp_fixed.get(name, 0) + 1
                        return (int(idx), *pl[:3], float(err[idx]), *pl[3:])
        score = err[cand] + P["fix_edge"] * self.near_edge[cand] + P["fix_hem"] * self.hem_fix[cand]
        if P["fix_gain"] and len(cand):
            # 平铺轮廓（配准到现在的位置）里现在空着的格子；每个候选点那片布（平铺时 3 cm 内）该去的地方有多少落在空格子里
            key = lambda xy: np.floor(xy / 0.01).astype(np.int64) @ np.array([1_000_003, 1], np.int64)
            missing = ~np.isin(key(T), key(cloth[:, :2]))
            top = cand[np.argsort(-score)][:200]
            near = self.flat_tree.query_ball_point(self.flat_c[top], 0.03)
            gain = np.array([missing[nb].sum() for nb in near], float)
            cand, score = top, gain + 0.1 * err[top]
            keep = gain > 0
            cand, score = cand[keep], score[keep]
        for idx in cand[np.argsort(-score)][:int(P["fix_try"])]:
            pl = self._fix_plan(cloth, side, int(idx), T, lead)
            if pl is not None:
                return (int(idx), *pl[:3], float(err[idx]), *pl[3:])
        return None

    def _pick_slay(self, cloth, side, R, tvec):
        """铺袖子：这只手这一侧（按袖口该在的 x 分）那只袖子的袖口（露着的、平铺时离袖口 3 cm 内，没有就挑这只袖子上离肩最远的露着的点），
        先到肩正上方 0.9 × 袖长，再放到它该在的地方。返回 (顶点, 下爪倾角, 放的倾角, 目标, 肩上方那一点) 或 None。"""
        P = self.P
        T = self.flat_c @ R.T + tvec
        cuffs = [(n, self.kp[n], self.kp["shoulder" + n[4:]]) for n in ("cuff_l", "cuff_r")
                 if n in self.kp and "shoulder" + n[4:] in self.kp]
        if len(cuffs) < 2:
            return None
        cuffs.sort(key=lambda c: T[c[1], 0])                 # 该在上游的那只袖子给左手
        name, kc, ks = cuffs[0] if side == "Left" else cuffs[1]
        if np.linalg.norm(cloth[kc, :2] - T[kc]) < P["fix_tol"]:
            return None                                       # 这只袖子已经在该在的地方
        ex = exposed(cloth)
        side_mask = (self.flat_c[:, 0] < 0) == (self.flat_c[kc, 0] < 0)
        sleeve = self.sleeve & side_mask
        dk = np.linalg.norm(self.flat[:, :2] - self.flat[kc, :2], axis=1)
        cand = np.where(ex & sleeve & (dk < 0.03))[0]
        cand = cand[np.argsort(dk[cand])] if len(cand) else np.where(ex & sleeve)[0]
        if len(cand) and dk[cand[0]] >= 0.03:                 # 袖口没露着：挑这只袖子上离肩最远（平铺时）的露着的点
            ds = np.linalg.norm(self.flat[cand, :2] - self.flat[ks, :2], axis=1)
            cand = cand[np.argsort(-ds)]
        L_s = float(np.linalg.norm(self.flat[kc, :2] - self.flat[ks, :2]))
        lead = P["t_app_fix"] + P["t_desc"] + P["t_close"] + P["t_settle"]
        for idx in cand[:6]:
            idx = int(idx)
            goal = np.array([T[idx, 0], T[idx, 1], self.belt_top + P["h_pull2"]])
            if not (BELT_Y[0] + P["goal_margin"] <= goal[1] <= BELT_Y[1] - P["goal_margin"]):
                continue
            d_anchor = float(np.linalg.norm(self.flat[idx, :2] - self.flat[ks, :2]))   # 这一点到肩（平铺时）多远：提起来不能超过它
            top = np.array([cloth[ks, 0], cloth[ks, 1], self.belt_top + 0.9 * min(L_s, d_anchor)])
            a, g, c = self._path(cloth[idx], 0.0, P["t_app_fix"])
            a[2] = max(a[2], self._local_top(cloth, cloth[idx], 0.04) + P["clear"] + 0.015)
            tg = self._plan(side, (a, g, c))
            if tg is None:
                continue
            end = goal + [self.v * (lead + P["t_slay"]), 0, 0]
            pts = (top + [self.v * (lead + 0.4 * P["t_slay"]), 0, 0], end, end + [0, 0, 0.08],
                   np.array([end[0] + self.v, end[1], self.belt_top + P["rise_h"]]))
            tp = self._plan(side, pts, (25.0, 35.0, 45.0, 0.0))
            if tp is not None:
                return idx, tg, tp, goal, top
        return None

    def _fix_plan(self, cloth, side, idx, T, lead):
        """补救抓顶点 idx、拉到 T[idx]：目标在带面上、接近/下爪/合爪/拉完都解得出 IK 才行。返回 (下爪倾角, 拉的倾角, 目标)。"""
        P = self.P
        goal = np.array([T[idx, 0], T[idx, 1], self.belt_top + P["h_pull2"]])
        if not (BELT_Y[0] + P["goal_margin"] <= goal[1] <= BELT_Y[1] - P["goal_margin"]):
            return None
        a, g, c = self._path(cloth[idx], 0.0, P["t_app_fix"])
        a[2] = max(a[2], self._local_top(cloth, cloth[idx], 0.04) + P["clear"] + 0.015)
        tg = self._plan(side, (a, g, c))
        lift = P["sleeve_lift"] if (P["sleeve_lift"] > 0 and self.sleeve[idx]) else 0.0
        T_pull = P["t_pull_sleeve"] if lift > 0 else P["t_pull2"]
        end = goal + [self.v * (lead + T_pull), 0, 0]
        pts = [end, end + [0, 0, 0.08], np.array([end[0] + self.v * 1.0, end[1], self.belt_top + P["rise_h"]])]
        # 松手以后要能抬起来（up：+8 cm）、收手时要能竖直抬到 rise_h：右手在下游太远（x ≈ 0.6）补救，松手后抬不起来，
        # 张着的手指一直搭在布上，回待机位时把衣服拖走（10-28 batch_t8 o_s18：0.72 → 0.54）
        if lift > 0:
            pts.append(c + [self.v * 0.35 * T_pull, 0, lift])
        tp = self._plan(side, tuple(pts), (25.0, 35.0, 45.0, 0.0)) if tg is not None else None
        return None if tp is None else (tg, tp, goal, lift, T_pull)

    def _pick_stretch(self, cloth, R, tvec):
        """抻衣身（stretch_n）：两只手同时抓同一竖条（平铺时 x ≈ stretch_xs 里轮到的那个）上领口那头、下摆那头露着的点，各自拉回该在的地方。
        按沿衣长的偏差挑：领口那头挑往下摆偏得最多的，下摆那头挑往领口偏得最多的。两只手都解得出来才行，这一条不行就换下一条。
        返回 {手: (顶点, 下爪倾角, 拉的倾角, 目标, 沿衣长的偏差, 提多高, 拉几秒, "collar" / "hem")} 或 None。"""
        P, fc = self.P, self.flat_c
        T = fc @ R.T + tvec
        body = np.abs(fc[:, 0]) < 0.14
        y0, y1 = fc[body, 1].min(), fc[body, 1].max()          # 平铺时下摆在 y 小的那头、领口在 y 大的那头
        collar, hem = body & (fc[:, 1] > y1 - 0.05), body & (fc[:, 1] < y0 + 0.05)
        ax = T[hem].mean(0) - T[collar].mean(0)
        ax /= max(float(np.linalg.norm(ax)), 1e-6)               # 现在的衣长方向：从领口指向下摆
        s = (cloth[:, :2] - T) @ ax                               # > 0：比该在的地方更靠下摆
        ex = exposed(cloth)
        lead = P["t_app_fix"] + P["t_desc"] + P["t_close"] + P["t_settle"]

        def first_plan(side, cand):
            for i in cand:
                pl = self._fix_plan(cloth, side, int(i), T, lead)
                if pl is not None:
                    return int(i), pl
            return None

        xs = list(P["stretch_xs"])
        for k in range(len(xs)):
            strip = np.abs(fc[:, 0] - xs[(self.n_stretch + k) % len(xs)]) < 0.03
            cc = np.where(ex & collar & strip & (s > P["stretch_min"]))[0]
            hc = np.where(ex & hem & strip & (s < -P["stretch_min"]))[0]
            if len(cc) == 0 or len(hc) == 0:
                continue
            cc, hc = cc[np.argsort(-s[cc])][:6], hc[np.argsort(s[hc])][:6]
            for s_c, s_h in (("Left", "Right"), ("Right", "Left")):
                pc = first_plan(s_c, cc)
                ph = first_plan(s_h, hc) if pc is not None else None
                if ph is not None:
                    return {s_c: (pc[0], *pc[1][:3], float(s[pc[0]]), *pc[1][3:], "collar"),
                            s_h: (ph[0], *ph[1][:3], float(s[ph[0]]), *ph[1][3:], "hem")}
        return None

    def _press_pts(self, cloth, name):
        """袖子 name（"L" / "R"：平铺时 x 小 / 大的那只）的压点：沿平铺时袖子的长轴（从肩那头到袖口）每 press_step 一段，
        点 = 现在这一段顶点的中心，z = 这一段最高处。press_passes = 2 时压完再从袖口压回肩。"""
        P = self.P
        m = np.where(self.flat_c[:, 0] <= -0.12)[0] if name == "L" else np.where(self.flat_c[:, 0] >= 0.12)[0]
        F = self.flat_c[m]
        mu = F.mean(0)
        ax = np.linalg.svd(F - mu, full_matrices=False)[2][0]
        if np.dot(ax, mu) < 0:
            ax = -ax                                   # 从肩那头指向袖口
        s = (F - mu) @ ax
        pts = []
        for lo in np.arange(s.min(), s.max(), P["press_step"]):
            b = m[(s >= lo) & (s < lo + P["press_step"])]
            if len(b) >= 8:
                q = cloth[b]
                pts.append(np.array([np.median(q[:, 0]), np.median(q[:, 1]), float(q[:, 2].max())]))
        if len(pts) < 2:
            return None
        pts = np.array(pts)
        if P["press_passes"] >= 2:
            pts = np.concatenate([pts, pts[::-1][1:]])
        return pts

    def _press_plan(self, cloth, side, p_from, name=None, t_off=0.0):
        """压袖子 name（不给就按现在袖子中心的 x：上游那只给左手）。路点按现在的位置，之后跟着带子走；t_off：这一段从现在起
        多少秒以后才开始（一只手接着压第二只袖子时），查可达用。压完要能抬起来（+8 cm）、能竖直抬到 rise_h，不然手指搭在布上收不回来。
        返回 (倾角, 路点时刻, 路点, 每个路点的倾角, 袖子, 压了几个点, 一共几个点) 或 None。"""
        P = self.P
        if name is None:
            cx = {k: float(np.median(cloth[self.flat_c[:, 0] <= -0.12, 0] if k == "L" else cloth[self.flat_c[:, 0] >= 0.12, 0]))
                  for k in ("L", "R")}
            name = min(cx, key=cx.get) if side == "Left" else max(cx, key=cx.get)
        pts = self._press_pts(cloth, name)
        if pts is None:
            return None
        z_top = max(self.belt_top + P["press_h"] + 0.05, float(pts[:, 2].max()) + P["clear"] + 0.015)
        drift = lambda q, tk: np.asarray(q, float) + [self.v * (t_off + tk), 0, 0]
        best = None
        for tilt in P["press_tilts"]:
            z_p = self.belt_top + P["press_h"] + (P["press_dz25"] if tilt > 0 else 0.0)
            z_b = z_p + P["press_up"]
            t_app = max(P["t_app_fix"], float(np.linalg.norm(pts[0, :2] - p_from[:2])) / 0.3)
            wt, wp = [0.0, t_app], [np.asarray(p_from, float), np.array([pts[0, 0], pts[0, 1], z_top])]
            if not self.feasible(side, drift(wp[1], t_app), tilt):
                continue
            ends = []                                  # 每压完一个点，路点到哪
            for k, p in enumerate(pts):
                seg = []
                if P["press_mode"] == "iron" and k > 0:
                    seg.append((float(np.linalg.norm(p[:2] - pts[k - 1, :2])) / P["v_iron"], [p[0], p[1], z_p]))
                else:
                    if k > 0:
                        seg.append((P["t_press_move"], [p[0], p[1], z_b]))
                    seg += [(P["t_press_down"], [p[0], p[1], z_p]), (P["t_press_hold"], [p[0], p[1], z_p])]
                    if P["press_mode"] != "iron":
                        seg.append((P["t_press_up"], [p[0], p[1], z_b]))
                tk = wt[-1] + sum(d for d, _ in seg)
                if not all(self.feasible(side, drift(q, tk), tilt) for _, q in seg):
                    break
                for d, q in seg:
                    wt.append(wt[-1] + d)
                    wp.append(np.array(q, float))
                ends.append(len(wt))
            # 从最后一个点往回退，直到压完以后抬得起来
            while ends:
                n = ends[-1]
                if P["press_mode"] == "iron":
                    wt2, wp2 = wt[:n] + [wt[n - 1] + P["t_press_up"]], wp[:n] + [wp[n - 1] + [0, 0, P["press_up"]]]
                else:
                    wt2, wp2 = wt[:n], wp[:n]
                e = wp2[-1]
                if (self.feasible(side, drift(e + [0, 0, 0.08], wt2[-1] + P["t_up"]), tilt) and
                        self.feasible(side, drift([e[0], e[1], self.belt_top + P["rise_h"]], wt2[-1] + P["t_up"] + 0.6), tilt)):
                    break
                ends.pop()
            if len(ends) >= 2 and (best is None or len(ends) > best[5]):
                best = (tilt, np.array(wt2), np.array(wp2), np.full(len(wt2), tilt), name, len(ends), len(pts))
                if len(ends) == len(pts):
                    break
        return best

    def _sleeve_err(self, cloth, name):
        """袖子 name 每个顶点横着偏了多少：袖子自己的长轴按肩那头、袖口那头两段的中心算；沿长轴每 2 cm 一段，
        用这一段最底下的四成顶点（对折时压在底下、没折过去的那一半）定平铺时横坐标和现在横坐标的关系（镜像与否 + 平移），
        其余顶点按这个关系该在哪、现在偏了多少。返回 (顶点号, 偏多少 m, 该去的 xy, 露在上面又偏 > unfold_tol 的点数)。
        平铺的袖子没有一个露着的点偏 > 2.5 cm；10-28 f2_s0 对折的右袖有 58 个，最多偏 6 cm（10-29 e15_fold_probe.py）。"""
        P = self.P
        m = np.where(self.flat_c[:, 0] <= -0.12)[0] if name == "L" else np.where(self.flat_c[:, 0] >= 0.12)[0]
        F = self.flat_c[m]
        mu = F.mean(0)
        ax = np.linalg.svd(F - mu, full_matrices=False)[2][0]
        if np.dot(ax, mu) < 0:
            ax = -ax
        s, tf = (F - mu) @ ax, (F - mu) @ np.array([-ax[1], ax[0]])
        q = cloth[m]
        s0, s1 = np.percentile(s, [33, 66])
        A, B = q[s < s0, :2].mean(0), q[s > s1, :2].mean(0)
        a2 = (B - A) / max(np.linalg.norm(B - A), 1e-6)
        n2 = np.array([-a2[1], a2[0]])
        tp = (q[:, :2] - q[:, :2].mean(0)) @ n2
        z = q[:, 2]
        e, want = np.zeros(len(m)), tp.copy()
        for lo in np.arange(s.min(), s.max(), 0.02):
            b = (s >= lo) & (s < lo + 0.02)
            if b.sum() < 12:
                continue
            low = b & (z <= np.percentile(z[b], 40))
            sg = 1.0
            if low.sum() > 5 and np.std(tf[low]) > 1e-6 and np.std(tp[low]) > 1e-6:
                sg = 1.0 if np.corrcoef(tf[low], tp[low])[0, 1] >= 0 else -1.0
            off = float(np.median(tp[low] - sg * tf[low])) if low.sum() else 0.0
            want[b] = sg * tf[b] + off
            e[b] = np.abs(tp[b] - want[b])
        tgt = q[:, :2] + (want - tp)[:, None] * n2
        n_bad = int(((e > P["unfold_tol"]) & exposed(cloth)[m]).sum())
        return m, e, tgt, n_bad

    def _pick_unfold(self, cloth, side, m, e, tgt):
        """拉开对折：袖子上露在上面、横着偏得最多的点，抓起来横着拉回它该在的地方（同补救，贴着带面拉）。
        返回 (顶点, 下爪倾角, 拉的倾角, 目标, 偏多少, 提多高, 拉几秒) 或 None。"""
        P = self.P
        ex = exposed(cloth)[m]
        cand = np.where(ex & (e > P["unfold_tol"]))[0]
        T = cloth[:, :2].copy()
        T[m] = tgt
        lead = P["t_app_fix"] + P["t_desc"] + P["t_close"] + P["t_settle"]
        for j in cand[np.argsort(-e[cand])][:12]:
            pl = self._fix_plan(cloth, side, int(m[j]), T, lead)
            if pl is not None:
                tg, tp, goal, lift, T_pull = pl
                return int(m[j]), tg, tp, goal, float(e[j]), lift, T_pull
        return None

    def _press_assign(self, cloth):
        """两只手各压一只袖子（上游那只给左手）；一只手够不着（或只够得着不到七成的点）时，另一只手压完自己那只接着压它。"""
        L, R = self.arms["Left"], self.arms["Right"]
        plans = {"Left": self._press_plan(cloth, "Left", L.target), "Right": self._press_plan(cloth, "Right", R.target)}
        for s_, o_ in (("Right", "Left"), ("Left", "Right")):
            f, g = plans[s_], plans[o_]
            if f is None or (g is not None and g[5] >= 0.7 * g[6]):
                continue
            other = "L" if f[4] == "R" else "R"
            h = self._press_plan(cloth, s_, f[2][-1], name=other, t_off=float(f[1][-1]))
            if h is not None and (g is None or h[5] > g[5]):
                plans[s_] = (f[0], np.concatenate([f[1], f[1][-1] + h[1][1:]]), np.concatenate([f[2], h[2][1:]]),
                             np.concatenate([f[3], h[3][1:]]), f[4] + h[4], f[5] + h[5], f[6] + h[6])
                plans[o_] = None
            break
        return plans

    def _step_fling2(self, t, cloth):
        P = self.P
        R, L = self.arms["Right"], self.arms["Left"]
        if P["start_wait2"] and self.phase == "wait":     # --start-npz：衣服在带上铺着，直接找两个肩（找不到就按 hem_pair / 补救往下走）
            for a in self.arms.values():
                a.stay = True
            self.stage0_done = True
            self.t_next_pick = t
            self._enter("wait2", t, coverage=round(self._coverage(cloth), 3))
        if P["start_fix"] and self.phase == "wait":       # --start-npz：衣服已经在带上铺着，直接补救 / 压袖子
            for a in self.arms.values():
                a.stay = True
            self.t_next_pick = t
            self._enter("fix", t, coverage=round(self._coverage(cloth), 3), body_residual_m=round(self._reg_residual(cloth), 4))
        if self.stage0 and self.phase in ("drop", "diag"):    # lift 拉开扬完以后改走竖直放 + 45° 铺（stage0_lay45）
            self.stage0, self.stage0_done = False, True
            for arm in self.arms.values():
                arm.retired = False
            self.log.append({"t_s": round(t, 3), "event": "stage0_lay45"})
        if self.stage0:                      # 衣服团上找不到两个肩：先按 lift 拎起来、拉开、放下，再在带上找
            out = self._step_lift(t, cloth)
            if self.phase in ("done", "no_pick") or self.phase.endswith("_done"):
                self.log.append({"t_s": round(t, 3), "event": "stage0_end", "phase": self.phase,
                                 "coverage": round(self._coverage(cloth), 3)})
                self.stage0, self.stage0_done = False, True
                for arm in self.arms.values():
                    arm.retired = False          # lift 收手时也走过 retire，接下来还要用
                self.t_next_pick = t
                self._enter("wait2", t)
            return out
        if self.phase == "wait" and P["pre_flag"] and not getattr(self, "flag_done", False):
            c = float(np.median(cloth[:, 0]))
            lead = P["t_app"] + P["t_desc"] + P["t_close"] + P["t_settle"]
            if c + self.v * lead >= P["x_pick2"] - 0.05 and t >= self.t_next_pick:
                self.t_next_pick = t + P["pick_every"]
                pf = self._pick_flag(cloth)
                self.flag_done = True                     # 只拖一次；挑不到就照常抓两个肩
                if pf is not None:
                    L.t_app, L.open_w = P["t_app"], P["open_w2"]
                    L.start(t, pf[0], pf[1])
                    L.stay = True
                    self._enter("flag_grasp", t, node=pf[0], node_world_m=cloth[pf[0]].round(4).tolist(),
                                coverage=round(self._coverage(cloth), 3))
        elif self.phase == "flag_grasp":
            if L.state == "carry" and L.grip_ok:
                L.go("flag_drag", t)
                self._enter("flag_drag", t)
            elif L.state == "carry" and L.grip_ok is False:
                L.go("release", t)
                self._enter("wait", t)
        elif self.phase == "flag_drag":
            if L.idle:
                self.t_next_pick = t
                self._enter("wait2", t, coverage=round(self._coverage(cloth), 3))
        elif self.phase in ("wait", "wait2"):
            if t >= self.t_next_pick:
                self.t_next_pick = t + P["pick_every"]
                c = float(np.median(cloth[:, 0]))
                lead = P["t_app"] + P["t_desc"] + P["t_close"] + P["t_settle"]
                ready = self.phase == "wait2" or c + self.v * lead >= P["x_pick2"]
                pk, kind = None, "shoulders"
                if ready and P["hem_first"]:
                    pk = self._pick_pair(cloth, names=(("hem_l", None), ("hem_r", None)))
                    kind = "hem" if pk is not None else kind
                if ready and pk is None:
                    pk = self._pick_pair(cloth)
                if (pk is None and self.phase == "wait2" and P["hem_pair"] and not getattr(self, "hem_tried", False)
                        and t - self.t_phase > 1.0):
                    # 带上凑不齐两个肩（多半是一个肩露着、另一个被压住；两个下摆角一半以上的回合都露着，10-29 e15_nopair_probe.py）：
                    # 改抓两个下摆角倒着挂起来铺一次，铺开以后再按原来的办法找两个肩重挂
                    pk = self._pick_pair(cloth, names=(("hem_l", None), ("hem_r", None)))
                    kind = "hem"
                    if pk is not None:
                        self.hem_tried = True
                if ready and pk is None and self.phase == "wait":
                    self.n_try_pile = getattr(self, "n_try_pile", 0) + 1
                if pk is not None:
                    plan, d_flat, sep = pk
                    for side, arm in self.arms.items():
                        n, tg, ts, tl, hang = plan[side]
                        arm.t_app, arm.open_w = P["t_app"], P["open_w2"]
                        arm.start(t, n, tg)
                        arm.tilt_spread, arm.tilt_lay, arm.hold_pt = ts, tl, hang
                        arm.stay, arm.spread_done, arm.flung = True, False, False
                        arm.shaken = False
                    self.pair_tries += 1
                    self._enter("grasp2", t, flat_distance_m=round(d_flat, 4), separation_m=round(sep, 3),
                                coverage=round(self._coverage(cloth), 3), pair=kind,
                                **{s.lower(): {"node": plan[s][0], "tilt_deg": list(plan[s][1:4]),
                                               "node_world_m": cloth[plan[s][0]].round(4).tolist()} for s in plan})
                elif self.phase == "wait" and getattr(self, "n_try_pile", 0) >= 3:
                    # 衣服团在带上不变形，挑 3 次（0.9 s）都没有就是真没有
                    self.log.append({"t_s": round(t, 3), "event": "no_pair_on_pile", "pile_center_x_m": round(c, 3)})
                    for arm in self.arms.values():
                        arm.stay, arm.open_w = False, P["open_w"]
                    self.stage0 = True
                    self.t_next_pick = t
                    return self._step_fling2(t, cloth)
                elif self.phase == "wait2" and t - self.t_phase > 2.0:
                    relift = getattr(self, "n_relift", 0) < P["relift_n"]
                    self.log.append({"t_s": round(t, 3), "event": "no_pair_on_belt", "relift": relift})
                    if relift:
                        # 再拎一次（relift_n）：lift 那一套从头来，铺完再在带上找两个点。lift 用的标记都是第一次的，要清掉
                        # （flung 还是 True 的话，扬那一步一开始就算做完了）
                        self.n_relift = getattr(self, "n_relift", 0) + 1
                        for arm in self.arms.values():
                            arm.stay, arm.open_w, arm.tries = False, P["open_w"], 0
                            arm.lifted = arm.spread_done = arm.flung = arm.shaken = False
                        self.n_nudge = 0
                        self.__dict__.pop("t_nudge", None)
                        self.stage0 = True
                        self.t_next_pick = t
                        self._enter("wait", t)
                        return self._step_fling2(t, cloth)
                    self._enter("fix", t, coverage=round(self._coverage(cloth), 3))
        elif self.phase == "grasp2":
            missed = [s for s, a in self.arms.items() if a.state == "carry" and a.grip_ok is False]
            if missed:
                for a in self.arms.values():
                    if not a.idle:
                        a.go("release", t)
                self.log.append({"t_s": round(t, 3), "event": "pair_missed", "arms": missed, "try": self.pair_tries})
                if self.pair_tries >= 2 and not self.stage0_done:
                    for arm in self.arms.values():
                        arm.stay = False
                    self.stage0 = True
                    self._enter("wait", t)
                else:
                    self._enter("wait2" if self.stage0_done else "wait", t)
                self.t_next_pick = t + 1.0          # 等手松开、抬起来
            elif all(a.state == "carry" and a.grip_ok for a in self.arms.values()):
                for a in self.arms.values():
                    a.go("spread", t)
                self._enter("lift2", t)
        elif self.phase == "lift2":
            if L.spread_done and R.spread_done and L.state == "hang" and R.state == "hang" and t - max(L.t0, R.t0) >= P["t_hang2"]:
                if P["shake_n"] > 0 and not (getattr(L, "shaken", False) and getattr(R, "shaken", False)):
                    for a in (L, R):
                        a.shaken = False
                        a.go("shake", t)
                    self._enter("shake", t)
                else:
                    for a in (L, R):
                        a.go("fling_up", t)
                    self._enter("fling2", t)
        elif self.phase == "shake":
            if getattr(L, "shaken", False) and getattr(R, "shaken", False) and L.state == "hang" and R.state == "hang":
                for a in (L, R):
                    a.go("fling_up", t)
                self._enter("fling2", t)
        elif self.phase in ("fling2", "drop", "diag", "fix", "finish"):
            self._lay_fix(t, cloth)
        for s_, arm in self.arms.items():
            arm.update(t, cloth, self.log)
        return {s_: (arm.target.copy(), arm.width, arm.tilt) for s_, arm in self.arms.items()}

    def _lay_fix(self, t, cloth):
        """fling2 / tpose 共用：扬完以后竖直往下放 → 下摆碰到带面再走 45° 斜线铺 →（fling2：衣身没铺平就再挂一次）→ 补救 → 收手。"""
        P = self.P
        R, L = self.arms["Right"], self.arms["Left"]
        if self.phase == "fling2":
            if L.flung and R.flung:
                for a in (L, R):
                    a.go("drop", t)
                self._enter("drop", t, cloth_lowest_above_belt_m=round(float(cloth[:, 2].min() - self.belt_top), 4))
        elif self.phase == "drop":
            low = float(cloth[:, 2].min() - self.belt_top)
            floor = all(a.target[2] <= self.belt_top + P["h_lay"] + 0.05 + 1e-6 for a in (L, R))
            # 斜线铺完两只手（肩那条线）不能比 y_min_lay 更靠近机械臂（领口还要在带面上）：手还太高就接着竖直往下放
            room = min(float(a.target[1]) - P["y_min_lay"] - (float(a.target[2]) - self.belt_top - P["h_lay"]) for a in (L, R))
            if (low < 0.012 and room >= 0.0) or floor:
                for a in (L, R):
                    a.D_diag = max(float(a.target[2] - self.belt_top - P["h_lay"]), 0.0)
                    a.go("diag", t)
                self._enter("diag", t, hand_above_belt_m=round(float(L.target[2] - self.belt_top), 3),
                            cloth_lowest_above_belt_m=round(low, 4))
        elif self.phase == "diag":
            if L.idle and R.idle:
                cov = self._coverage(cloth)
                res = self._reg_residual(cloth)
                if cov < P["cov_goal"] and (res > P["reg_ok"] or cov < P["lay_ok"]) and self.n_refling < P["n_refling"]:
                    self.n_refling += 1          # 衣身没铺平：再抓两个肩挂一次、铺一次
                    self._enter("wait2", t, coverage=round(cov, 3), body_residual_m=round(res, 4), refling=self.n_refling)
                else:
                    self._enter("fix", t, coverage=round(cov, 3), body_residual_m=round(res, 4))
                self.t_next_pick = t
        elif self.phase == "fix":
            for s_, a in self.arms.items():
                if a.state == "carry" and a.grip_ok and getattr(a, "slay_top0", None) is not None:
                    a.goal_pt = a.goal0 + a.vb * (t - a.t_goal0)
                    a.slay_top = a.slay_top0 + a.vb * (t - a.t_goal0)
                    a.slay_top0 = None
                    a.go("slay", t)
                elif a.state == "carry" and a.grip_ok:
                    a.goal_pt = a.goal0 + a.vb * (t - a.t_goal0)
                    a.go("pull2", t)
                elif a.state == "carry" and a.grip_ok is False:
                    a.go("release", t)
                    self.log.append({"t_s": round(t, 3), "arm": s_, "event": "fix_missed"})
            if L.idle and R.idle and t >= self.t_next_pick:
                self.t_next_pick = t + P["pick_every"]
                cov = self._coverage(cloth)
                started = False
                if cov < P["cov_goal"] and P["sleeve_lay"] and not getattr(self, "slay_done", False):
                    self.slay_done = True                       # 铺袖子只做一轮，接着照常补救
                    self.relay_check = True                     # 铺完袖子的下一轮看要不要重挂（relay_ok）
                    Rm, tv = self._register(cloth)
                    for s_, a in self.arms.items():
                        ps = self._pick_slay(cloth, s_, Rm, tv)
                        if ps is None:
                            continue
                        idx, tg, tp, goal, top = ps
                        a.t_app, a.open_w, a.t_desc = P["t_app_fix"], P["open_w2"], P["t_desc_fix"]
                        a.start(t, idx, tg)
                        a.tilt_lay, a.goal0, a.t_goal0, a.slay_top0 = tp, goal, t, top
                        started = True
                        self.log.append({"t_s": round(t, 3), "arm": s_, "event": "sleeve_lay", "node": idx, "coverage": round(cov, 3),
                                         "node_world_m": cloth[idx].round(4).tolist(), "goal_world_m": goal.round(4).tolist(),
                                         "top_world_m": top.round(4).tolist(), "tilt_deg": [tg, tp]})
                    if started:
                        return
                if getattr(self, "relay_check", False):
                    self.relay_check = False
                    if P["relay_ok"] > 0 and cov < P["relay_ok"] and self.n_relay < P["n_relay"]:
                        self.n_relay += 1                       # 铺完袖子还不够平：再抓两个肩挂一次、铺一次、再铺袖子
                        self.slay_done = False
                        self.t_next_pick = t
                        self._enter("wait2", t, coverage=round(cov, 3), relay=self.n_relay)
                        return
                if (cov < P["cov_goal"] and self.n_stretch < P["stretch_n"] and not getattr(self, "press_done", False)
                        and not (L.retired or R.retired)):
                    Rm, tv = self._register(cloth)
                    ps = self._pick_stretch(cloth, Rm, tv)
                    if ps is None:
                        self.log.append({"t_s": round(t, 3), "event": "stretch_none", "coverage": round(cov, 3)})
                        self.n_stretch = P["stretch_n"]         # 挑不到能抻的（或者够不着）：不再试，照常补救
                    else:
                        self.n_stretch += 1
                        for s_, (idx, tg, tp, goal, e, lift, T_pull, band) in ps.items():
                            a = self.arms[s_]
                            a.t_app, a.open_w, a.t_desc = P["t_app_fix"], P["open_w2"], P["t_desc_fix"]
                            a.lift_h, a.T_pull = lift, T_pull
                            a.start(t, idx, tg)
                            a.tilt_lay, a.goal0, a.t_goal0 = tp, goal, t
                            self.log.append({"t_s": round(t, 3), "arm": s_, "event": "stretch", "band": band, "node": idx,
                                             "along_m": round(e, 4), "coverage": round(cov, 3),
                                             "node_world_m": cloth[idx].round(4).tolist(), "goal_world_m": goal.round(4).tolist(),
                                             "tilt_deg": [tg, tp]})
                        return
                cx = float(np.median(cloth[:, 0]))
                if cx >= P["fix_x_max"] and cov < P["cov_goal"] and not getattr(self, "x_stop", False):
                    self.x_stop = True
                    self.log.append({"t_s": round(t, 3), "event": "fix_x_stop", "coverage": round(cov, 3), "cloth_center_x_m": round(cx, 3)})
                if cov < P["cov_goal"] and not getattr(self, "press_done", False) and cx < P["fix_x_max"]:
                    Rm, tv = self._register(cloth)
                    left_none = L.retired or L.fixes >= P["n_fix"]
                    for s_, a in self.arms.items():
                        if a.fixes >= P["n_fix"] or a.retired:
                            continue
                        pf = self._pick_fix(cloth, s_, Rm, tv, both=(s_ == "Right" and left_none))
                        if pf is None:
                            if s_ == "Left":
                                # 衣服往下游走远了，左手够不着：回待机位，让右手两半都管
                                left_none = True
                                a.retire(t)
                                self.log.append({"t_s": round(t, 3), "arm": "Left", "event": "fix_out_of_reach"})
                            continue
                        idx, tg, tp, goal, e, lift, T_pull = pf
                        a.t_app, a.open_w, a.t_desc = P["t_app_fix"], P["open_w2"], P["t_desc_fix"]
                        a.lift_h, a.T_pull = lift, T_pull
                        a.start(t, idx, tg)
                        a.tilt_lay, a.goal0, a.t_goal0 = tp, goal, t
                        a.fixes += 1
                        started = True
                        self.log.append({"t_s": round(t, 3), "arm": s_, "event": "fix", "node": idx, "err_m": round(e, 4),
                                         "coverage": round(cov, 3), "node_world_m": cloth[idx].round(4).tolist(),
                                         "goal_world_m": goal.round(4).tolist(), "tilt_deg": [tg, tp],
                                         "sleeve": bool(self.sleeve[idx]), "lift_m": lift})
                if not started and P["unfold"] and not getattr(self, "unfold_done", False) and not getattr(self, "press_done", False):
                    # 压袖子之前先把对折的袖子拉开（压不开对折的）：每轮每只对折的袖子派一只够得着的手拉一次
                    busy = set()
                    for name in ("L", "R"):
                        cnt = self.unfold_cnt.get(name, 0)
                        if cnt >= P["unfold_n"]:
                            continue
                        idx_s, e, tgt, n_bad = self._sleeve_err(cloth, name)
                        if n_bad < P["unfold_min"]:
                            continue
                        cx = float(np.median(cloth[idx_s, 0]))
                        other_x = float(np.median(cloth[self.flat_c[:, 0] >= 0.12, 0] if name == "L" else cloth[self.flat_c[:, 0] <= -0.12, 0]))
                        order = ("Left", "Right") if cx <= other_x else ("Right", "Left")
                        for s_ in order:
                            a = self.arms[s_]
                            if s_ in busy:
                                continue
                            pu = self._pick_unfold(cloth, s_, idx_s, e, tgt)
                            if pu is None:
                                continue
                            idx, tg, tp, goal, err, lift, T_pull = pu
                            a.t_app, a.open_w, a.t_desc = P["t_app_fix"], P["open_w2"], P["t_desc_fix"]
                            a.lift_h, a.T_pull = 0.0, T_pull
                            a.start(t, idx, tg)
                            a.tilt_lay, a.goal0, a.t_goal0 = tp, goal, t
                            a.stay = True
                            busy.add(s_)
                            self.unfold_cnt[name] = cnt + 1
                            started = True
                            self.log.append({"t_s": round(t, 3), "arm": s_, "event": "unfold", "sleeve": name, "node": idx,
                                             "err_m": round(err, 4), "bad_exposed": n_bad, "coverage": round(cov, 3),
                                             "node_world_m": cloth[idx].round(4).tolist(), "goal_world_m": goal.round(4).tolist()})
                            break
                    if not started:
                        self.unfold_done = True
                if not started and P["press"] and not getattr(self, "press_done", False):
                    self.press_done = True                      # 补救做完了（或者够了）再压一轮袖子，压完不再补救
                    for s_, pp in self._press_assign(cloth).items():
                        a = self.arms[s_]
                        if pp is None:
                            self.log.append({"t_s": round(t, 3), "arm": s_, "event": "press_none"})
                            continue
                        tilt, a.wp_t, a.wp_p, a.wp_tilt, name, n_ok, n_all = pp
                        a.retired, a.stay = False, True
                        a.go("wp", t)
                        started = True
                        self.log.append({"t_s": round(t, 3), "arm": s_, "event": "press", "sleeve": name, "points": n_ok,
                                         "points_all": n_all, "tilt_deg": tilt, "mode": P["press_mode"], "coverage": round(cov, 3),
                                         "duration_s": round(float(a.wp_t[-1]), 2),
                                         "cloth_center_x_m": round(float(np.median(cloth[:, 0])), 3)})
                if not started:
                    for a in self.arms.values():
                        a.retire(t)
                    self._enter("finish", t, coverage=round(cov, 3))
        elif self.phase == "finish":
            if all(a.state in ("done", "home") for a in self.arms.values()):
                self._enter("done", t, coverage=round(self._coverage(cloth), 3))


    # ---------------- tpose：两只手捏两个袖口拉成 T 字挂开、扬、45° 铺，再补救 ----------------
    def _which_kp(self, node, r=0.04):
        """这个顶点（平铺时）离哪个"角"在 r 以内；都不在就 None。"""
        if node is None or not self.kp:
            return None
        d = {k: float(np.linalg.norm(self.flat[node, :2] - self.flat[v, :2])) for k, v in self.kp.items()}
        k = min(d, key=d.get)
        return k if d[k] < r else None

    def _tpose_spread(self, t):
        """两只手都抓住以后：抓的是两个袖口就拉成 T 字（sep_t），不然照 lift 拉开；挂开、铺完的倾角现在按目标位置挑。"""
        P = self.P
        R, L = self.arms["Right"], self.arms["Left"]
        held = [self._which_kp(a.node) for a in (L, R)]
        cuffs = all(h is not None and h.startswith("cuff") for h in held) and held[0] != held[1]
        if cuffs:
            sep, x_mid, y, z = P["sep_t"], P["x_t"], P["y_t"], self.belt_top + P["h_t"]
        else:
            sep, x_mid, y, z = min(P["sep_max"], 0.9 * self.d_pair_now), P["x_mid"], P["y_spread"], self.belt_top + P["h_spread"]
        for a, side, sx in ((L, "Left", -1.0), (R, "Right", 1.0)):
            a.hold_pt = np.array([x_mid + sx * sep / 2, y, z])
            ts = self._plan(side, (a.hold_pt, a.hold_pt + [0, 0, P["h_fling"]]), P["tilts_high"])
            a.tilt_spread = ts if ts is not None else a.tilt_spread
            lay_end = a.hold_pt + [self.v * 2.2, -(z - self.belt_top), 0.0]
            lay_end[2] = self.belt_top + P["h_lay"]
            tl = self._plan(side, (lay_end,), (25.0, 35.0, 0.0))
            a.tilt_lay = tl if tl is not None else 0.0
            a.stay = True
            a.go("spread", t)
        self._enter("spread", t, separation_m=round(sep, 3), x_mid_m=round(x_mid, 3), tpose=bool(cuffs), held=held)

    def _step_tpose(self, t, cloth):
        if self.phase in ("drop", "diag", "fix", "finish"):
            self._lay_fix(t, cloth)
            for s_, arm in self.arms.items():
                arm.update(t, cloth, self.log)
            return {s_: (arm.target.copy(), arm.width, arm.tilt) for s_, arm in self.arms.items()}
        return self._step_lift(t, cloth)

    # ---------------- quick（UR3 传送带展平 B）：揪起来 → 抓领口、袖子两个点 → 往前扬一下 → 直接铺到带上 ----------------
    def _q_lay_plan(self, side, hold):
        """挂开、扬（tilts_high）和 45° 斜线铺完那一刻（x 跟着带子走约 2 s）的倾角；解不出来是 None。"""
        P = self.P
        if P["q_back"]:                   # C：往里往上扬的最高点、快速放下松手那一刻（x 跟着带子走约 1 s）
            top = hold + [0, -P["toss_dy"], P["toss_h"]]
            ts = self._plan(side, (hold, top), P["tilts_high"])
            lay_end = top + [self.v * 1.0, -P["toss_dy2"], 0.0]
            lay_end[1] = (max(min(lay_end[1], top[1]), P["y_min_lay"]) if P["toss_dy2"] >= 0
                          else min(max(lay_end[1], top[1]), P["y_max_lay"]))
            lay_end[2] = self.belt_top + P["h_lay"]
            return ts, self._plan(side, (lay_end,), (25.0, 35.0, 0.0))
        ts = self._plan(side, (hold, hold + [0, P["dy_fling"], P["h_fling"]]), P["tilts_high"])
        lay_end = hold + [self.v * 2.0, -(hold[2] - self.belt_top - P["h_lay"]), 0.0]
        lay_end[1] = max(lay_end[1], P["y_min_lay"])
        lay_end[2] = self.belt_top + P["h_lay"]
        return ts, self._plan(side, (lay_end,), (25.0, 35.0, 0.0))

    def _q_pick_first(self, cloth):
        """左手揪衣服团：团上露着的 q_first 类点，没有就 q_second，再没有就抓团中心 7 cm 内最高的点；按带速预测合爪，
        拎到 (q_x_lift, q_y_lift, q_h_lift) 也要解得出 IK。返回 (顶点, 类, 合爪倾角, 拎着的倾角, 拎到哪)。"""
        P = self.P
        hold = np.array([P["q_x_lift"], P["q_y_lift"], self.belt_top + P["q_h_lift"]])
        pts = (hold,)
        if P["q_drag_vx"] or P["q_drag_vy"]:  # q_drag：拖完停在哪也要用同一个倾角解得出（c05：拎到 x -0.10 挑了 35°，拖过 -0.06 就解不出）
            pts = (hold, hold + np.array([P["q_drag_vx"], P["q_drag_vy"], 0.0]) * P["q_drag_t"])
        th = self._plan("Left", pts, P["tilts_high"])
        if th is None:
            return None
        ex = exposed(cloth)
        c = np.median(cloth[:, :2], axis=0)
        top = float(cloth[:, 2].max()) + P["clear"] + 0.015
        for kind in (P["q_first"], P["q_second"], *self.q_alt, "top"):
            if kind == "top":
                cand = np.where(ex & (np.linalg.norm(cloth[:, :2] - c, axis=1) < 0.07))[0]
                score = cloth[cand, 2].astype(float)
            else:
                cand = np.where(ex & self.q_mask_pile[kind])[0]   # 从衣服团上抓：不用 q_body_top_strict 收窄过的
                score = cloth[cand, 2] - 0.5 * self.q_dist[kind][cand]
            for idx in cand[np.argsort(-score)][:10]:
                a, g, c_ = self._path(cloth[idx], 0.0)
                a[2] = max(a[2], top)
                tg = self._plan("Left", (a, g, c_))
                if tg is not None:
                    return int(idx), kind, tg, th, hold
        return None

    def _q_pick_air(self, cloth, side, kinds, other):
        """在垂着的衣服上给 side 这只手挑点（kinds 里的类，按顺序）：离另一只手 6 cm 以外、离带面 3 cm 以上；
        平铺时离另一只手抓的那点越远越好（挂开越宽），在这只手那一侧的加分。接近点在顶点正上方 h_app、下爪到顶点下 dz_grasp，
        挂开、扬、铺完都要解得出 IK。返回 (顶点, 类, 倾角, 接近高度, 两手隔多远)。"""
        P = self.P
        sx = -1.0 if side == "Left" else 1.0
        o = self.arms[other]
        why = {}                                  # 挑不到时记下每类点卡在哪（候选数、接近 / 下爪解不出、挂开 / 铺完解不出）
        for kind in kinds:
            in_kind = self.q_mask[kind]
            cand = np.where(in_kind & (np.linalg.norm(cloth - o.target, axis=1) > P["q_avoid"])
                            & (cloth[:, 2] > self.belt_top + 0.03))[0]
            w = why[kind] = {"in_kind": int(in_kind.sum()), "cand": int(len(cand)), "grasp_ik": 0, "lay_ik": 0}
            if not len(cand):
                continue
            d_flat = np.linalg.norm(self.flat[cand, :2] - self.flat[o.node, :2], axis=1)
            score = (d_flat + 0.3 * sx * (cloth[cand, 0] - o.target[0]) - 0.5 * self.q_dist[kind][cand]
                     + P["q_below_w"] * (o.target[2] - cloth[cand, 2]))
            w["best_world_m"] = cloth[cand[np.argmax(score)]].round(3).tolist()
            # 分数前 40 个算布面法向，和默认闭合方向越平行（|cos| 越大）越好：默认姿态下两个垫子正好分在布的两面
            top = np.argsort(-score)[:40]
            nrm = [self._q_normal(cloth, int(cand[j])) if P["q_normal"] else None for j in top]
            al = np.array([1.0 if nm is None else abs(float(np.dot(nm, self._q_default_closing(side, cloth[cand[j]]))))
                           for j, nm in zip(top, nrm)])
            for k in np.argsort(-(score[top] + P["q_align_w"] * al))[:16]:
                j = top[k]
                idx, n = int(cand[j]), cloth[cand[j]]
                closing = None if (nrm[k] is None or al[k] >= P["q_align_ok"]) else nrm[k]
                a = n + [0, 0, P["h_app"]]
                g = n.copy()
                g[2] = max(n[2] - P["q_dz"], self.belt_top + P["min_tcp"])
                tg = self._plan(side, (a, g), P["q_tilts"], closing=closing)
                if tg is None and closing is not None and al[k] >= P["q_align_min"]:   # 按法向够不着、默认方向也还算对得上
                    w["normal_ik"] = w.get("normal_ik", 0) + 1
                    closing = None
                    tg = self._plan(side, (a, g), P["q_tilts"])
                if tg is None:
                    w["grasp_ik"] += 1
                    continue
                sep = float(np.clip(P["q_sep_k"] * d_flat[j], P["q_sep_min"], P["q_sep_max"]))
                ts, tl = self._q_lay_plan(side, np.array([P["q_x_mid"] + sx * sep / 2, P["q_y_spread"],
                                                          self.belt_top + P["q_h_spread"]]))
                if ts is not None and tl is not None:
                    return idx, kind, tg, float(a[2]), sep, closing
                w["lay_ik"] += 1
        self.q_why = why
        return None

    def _q_default_closing(self, side, pos):
        """e15_env.tool_rot 不给闭合方向时的闭合方向（水平，⟂ 底座 → 目标）；不知道底座位置就当世界 x。"""
        if side not in self.bases:
            return np.array([1.0, 0.0])
        tw = self.bases[side] - np.asarray(pos, float)[:2]
        tw = tw / max(float(np.linalg.norm(tw)), 1e-6)
        return np.array([-tw[1], tw[0]])

    def _q_normal(self, cloth, idx, r=0.02):
        """布面法向：目标点 r 内的三角形（现在的位置）的单位法向 n，按面积加权求 Σ n nᵀ，最大特征向量（正反面一样算，前后两层叠着也不怕；
        11-01 b04 用顶点主成分算，前后两层只隔 1–2 cm 时最小主成分常常落在布面里）；取水平分量（单位向量）。
        没有三角形、或者布面差不多是平的（法向竖直）时返回 None，闭合方向照常按底座方向。"""
        if self.tri is None:
            return None
        c = cloth[self.tri].mean(1)
        f = self.tri[np.linalg.norm(c - cloth[idx], axis=1) < r]
        if len(f) < 3:
            return None
        nv = np.cross(cloth[f[:, 1]] - cloth[f[:, 0]], cloth[f[:, 2]] - cloth[f[:, 0]])
        area = np.linalg.norm(nv, axis=1)
        u = nv / np.maximum(area, 1e-12)[:, None]
        n = np.linalg.eigh((u * area[:, None]).T @ u)[1][:, -1]
        h = float(np.linalg.norm(n[:2]))
        return None if h < 0.5 else [float(n[0] / h), float(n[1] / h)]

    def _q_want(self, held):
        """另一只手要抓的点：held 是 q_first / q_second 之一 → 剩下那个；held 是 q_first_alt 里的备用点（左手在团上没找到目标点，
        抓了某一侧的备用点）→ 和它不同侧的那个目标点；top 或别的 → 两个都行。"""
        pair = [self.P["q_first"], self.P["q_second"]]
        if held in pair:
            return [k for k in pair if k != held]
        if held in self.q_alt and held[-2:] in ("_l", "_r"):
            other = "_r" if held.endswith("_l") else "_l"
            return [k for k in pair if k.endswith(other)] or pair
        return pair

    def _q_pick_early(self, kinds):
        """右手早出发（q_early）：左手刚合爪、还没拎起来，就挑另一个角——平铺时就是那个角的顶点。它挂起来以后大概在左手拎到的那一点
        斜下方：平铺时两点隔 d，按右手那一侧 0.5 d、往下 0.8 d 估。接近点、下爪点、挂开、扬、铺完都要解得出 IK。
        返回 (顶点, 类, 倾角, 接近高度, 两手隔多远, 闭合方向 None, 预测的位置)。"""
        P = self.P
        L = self.arms["Left"]
        for kind in kinds:
            if kind not in self.kp:
                continue
            idx = int(self.kp[kind])
            d = float(np.linalg.norm(self.flat_c[idx] - self.flat_c[L.node]))
            pred = np.asarray(L.hold_pt, float) + [P["q_pred_kx"] * d, 0.0, -P["q_pred_kz"] * d]
            # q_drag：拎到位以后左手接着拖，右手先朝拖了约 0.5 s 以后那个角在哪去（到时候再改跟真的顶点）
            pred = pred + np.array([P["q_drag_vx"], P["q_drag_vy"], 0.0]) * min(P["q_drag_t"], 0.5)
            a, g = pred + [0, 0, P["h_app"]], pred - [0, 0, P["q_dz"]]
            tg = self._plan("Right", (a, g), P["q_tilts"])
            if tg is None:
                continue
            sep = float(np.clip(P["q_sep_k"] * d, P["q_sep_min"], P["q_sep_max"]))
            ts, tl = self._q_lay_plan("Right", np.array([P["q_x_mid"] + sep / 2, P["q_y_spread"], self.belt_top + P["q_h_spread"]]))
            if ts is not None and tl is not None:
                return idx, kind, tg, float(a[2]), sep, None, pred
        return None

    def _q_start_air(self, t, side, pk):
        a = self.arms[side]
        a.t_app, a.t_desc = self.P["q_t_app"], self.P["q_t_desc"]
        a.vtrack = np.zeros(3)              # 垂着的布不跟带子走
        if side == "Right" and self.arms["Left"].drag is not None:   # q_drag：左手正拖着，垂着的布跟着左手走
            a.vtrack = self.arms["Left"].drag.copy()
        a.pred_pt = None
        a.app_z = pk[3]
        a.closing, a.dz = pk[5], self.P["q_dz"]
        a.attach_r = self.P["q_attach_r"]
        a.start(t, pk[0], pk[2])
        self.q_hold[side] = pk[1]

    def _q_lay_need(self, cloth):
        """q_lay_fit：铺的时候该往机械臂这边收多少，衣身才能从已经着地的地方起铺满自己的长度 =
        衣身长度（平铺模板里两个抓点的连线到衣身最远那头，99 分位）− 已经着地的衣身（离带面 2 cm 以内的衣身顶点 y 的 90 分位）在手前面多远
        + q_lay_margin。返回 (要收多少, 衣身长度, 着地的在手前面多远)。"""
        L, R = self.arms["Left"], self.arms["Right"]
        fc = self.flat_c
        qb = getattr(self, "q_body", None)
        qb = np.ones(len(fc), bool) if qb is None else qb
        if L.node is None or R.node is None:
            return 0.0, 0.0, 0.0
        v = 0.5 * (fc[L.node, 1] + fc[R.node, 1]) - fc[:, 1]
        lb = float(np.percentile(v[qb], 99))
        yh = 0.5 * (float(L.target[1]) + float(R.target[1]))
        landed = qb & (cloth[:, 2] - self.belt_top < 0.02)
        ahead = float(np.percentile(cloth[landed, 1], 90)) - yh if landed.sum() >= 20 else 0.0
        return lb - ahead + self.P["q_lay_margin"], lb, ahead

    def _q_open_ok(self, cloth, a_node, b_node):
        """q_open_gate（11-04）：左手抓着 a_node 挂着、右手要合爪抓 b_node 的这一刻，垂着的衣身是不是张开、在对的一边。
        s = 衣身重心（平铺时在两个角连线下面 6 cm 以外的衣身顶点）相对 a、垂直于 a→b 连线的分量；R = 把 a→b 转到 +x（拉开以后的
        方向）的最小旋转。|s| ≥ q_open_s 而且 (R s).z < 0（拉开以后衣身挂在连线下面，不用翻过连线）才算好。
        b32/b33 diag/e15b_opentime.py：|s| 小 = 衣身还团在两个角跟前，拉开以后挂着就是拧着、折着的。返回 (好不好, |s|, (R s).z)。"""
        fc = self.flat_c
        v = 0.5 * (fc[a_node, 1] + fc[b_node, 1]) - fc[:, 1]
        m = self.q_body & (v > 0.06)
        A = np.asarray(cloth[a_node], float)
        e = np.asarray(cloth[b_node], float) - A
        ne = float(np.linalg.norm(e))
        if ne < 0.02 or m.sum() < 10:
            return False, 0.0, 0.0
        u = e / ne
        c = np.asarray(cloth[m], float).mean(0) - A
        s = c - float(c @ u) * u
        ns = float(np.linalg.norm(s))
        if ns < 1e-6:
            return False, 0.0, 0.0
        ex = np.array([1.0, 0.0, 0.0])
        w = np.cross(u, ex)
        cth = float(u @ ex)
        if float(np.linalg.norm(w)) < 1e-9:
            rs = s if cth > 0 else s * np.array([-1.0, -1.0, 1.0])
        else:
            K = np.array([[0.0, -w[2], w[1]], [w[2], 0.0, -w[0]], [-w[1], w[0], 0.0]])
            rs = (np.eye(3) + K + K @ K / (1.0 + cth)) @ s
        rz = float(rs[2] / ns)
        return (ns >= self.P["q_open_s"] and rz < 0.0), ns, rz

    def _q_spread(self, t, cloth, via_ok=False):
        """两只手都抓着目标点：拉开到 q_x_mid 两边（隔 q_sep_k × 平铺时两点的距离）、远侧 q_y_spread、带面上方 q_h_spread。
        via_ok（左手先拎、右手在空中抓的那种）且 q_via 挑中了绕路：右手先去中间点（phase via），到了两只手再一起拉开。"""
        P = self.P
        L, R = self.arms["Left"], self.arms["Right"]
        d = float(np.linalg.norm(self.flat[L.node, :2] - self.flat[R.node, :2]))
        sep = float(np.clip(P["q_sep_k"] * d, P["q_sep_min"], P["q_sep_max"]))
        via, vinfo = self._q_via_pick(cloth, sep) if (via_ok and P["q_via"] > 0) else (None, None)
        for a, side, sx in ((L, "Left", -1.0), (R, "Right", 1.0)):
            a.drag = None                    # q_drag：拉开以后不再拖
            a.hold_pt = np.array([P["q_x_mid"] + sx * sep / 2, P["q_y_spread"], self.belt_top + P["q_h_spread"]])
            ts, tl = self._q_lay_plan(side, a.hold_pt)
            a.tilt_spread = ts if ts is not None else a.tilt
            a.tilt_lay = tl if tl is not None else 0.0
            a.closing = a.dz = None          # 拉开的路上腕部转回按底座方向的闭合方向
            a.spread_pt = a.hold_pt.copy()
            if via is None:
                a.go("spread", t)
        self.q_spread_info = dict(separation_m=round(sep, 3), flat_distance_m=round(d, 3), held=dict(self.q_hold),
                                  left_node=L.node, right_node=R.node)
        if vinfo is not None:
            self.q_spread_info["via"] = vinfo
        if via is None:
            self._enter("spread", t, **self.q_spread_info)
        else:
            L.hold_pt = L.target.copy()          # 左手原地等右手到中间点
            R.hold_pt, R.tilt_via, R.via_done = via[0], via[1], False
            R.go("spread_via", t)
            self._enter("via", t, **self.q_spread_info)

    def _q_via_pick(self, cloth, sep):
        """q_via：右手刚在左手下面抓住另一个角，挑拉开的路线。s = 衣身重心（平铺时两角连线下面 6 cm 以外的衣身顶点）相对左手那个角、
        垂直于两角连线的分量（单位向量）。三条路线把连线转到 +x 以后 s 的朝上分量：直接拉开 = 最小旋转转到 +x；绕 ∓y = 先最小旋转
        转到 ∓y、再绕竖直轴转到 +x（不改朝上分量）。直接的 ≥ q_via_rz、绕路的又低 q_via_gain 以上才绕，中间点要解得出 IK。
        返回 ((中间点, 倾角) 或 None, 记录)。"""
        P = self.P
        L = self.arms["Left"]
        R = self.arms["Right"]
        fc = self.flat_c
        qb = getattr(self, "q_body", None)
        qb = np.ones(len(fc), bool) if qb is None else qb
        v = 0.5 * (fc[L.node, 1] + fc[R.node, 1]) - fc[:, 1]
        m = qb & (v > 0.06)
        A = np.asarray(cloth[L.node], float)
        e = np.asarray(cloth[R.node], float) - A
        ne = float(np.linalg.norm(e))
        if ne < 0.02 or m.sum() < 10:
            return None, {"skip": "short_edge_or_no_body"}
        u = e / ne
        c = np.asarray(cloth[m], float).mean(0) - A
        s = c - float(c @ u) * u
        ns = float(np.linalg.norm(s))
        if ns < 1e-6:
            return None, {"skip": "no_side"}
        sh = s / ns
        rz = {k: float((rot_to(u, b) @ sh)[2]) for k, b in (("x", (1.0, 0.0, 0.0)), ("-y", (0.0, -1.0, 0.0)), ("+y", (0.0, 1.0, 0.0)))}
        info = {"rz_direct": round(rz["x"], 2), "rz_minus_y": round(rz["-y"], 2), "rz_plus_y": round(rz["+y"], 2),
                "side_m": round(ns, 3), "edge_dir": np.round(u, 2).tolist()}
        if rz["x"] < P["q_via_rz"]:
            return None, info
        dd = P["q_via_d"] if P["q_via_d"] > 0 else sep
        for k in sorted(("-y", "+y"), key=lambda k_: rz[k_]):
            if rz[k] > rz["x"] - P["q_via_gain"]:
                break
            via = np.array([L.target[0], L.target[1] + (-dd if k == "-y" else dd), L.target[2] + P["q_via_dz"]])
            th = self._plan("Right", (via,), P["q_tilts"])
            if th is not None:
                info.update(dir=k, via_m=np.round(via, 3).tolist(), tilt_deg=th)
                return (via, th), info
            info.setdefault("ik_fail", []).append(k)
        return None, info

    def _q_retry_or_abort(self, t, arm, back_to, name):
        """抓空：还能再试就张开、回到挑点那一步；不然放弃。"""
        arm.pred_pt = None
        if arm.tries <= self.P["left_retries"]:
            arm.go("reopen", t)
            self.log.append({"t_s": round(t, 3), "arm": arm.side, "event": "missed_retry"})
            self.phase, self.t_next_pick = back_to, t + 0.3
        else:
            self._abort(name, t)

    def _step_quick(self, t, cloth):
        P = self.P
        L, R = self.arms["Left"], self.arms["Right"]
        for a in (L, R):                  # 接近、下爪的路上闭合方向跟着布面现在的法向转一点（布晃、转的时候垫子还分在布的两面）
            if a.closing is not None and a.state in ("app", "desc") and P["q_track"] > 0:
                nm = self._q_normal(cloth, a.node)
                if nm is not None:
                    c0 = np.asarray(a.closing, float)
                    nm = np.asarray(nm) * (1.0 if np.dot(nm, c0) >= 0 else -1.0)
                    c1 = (1 - P["q_track"]) * c0 + P["q_track"] * nm
                    a.closing = (c1 / max(float(np.linalg.norm(c1)), 1e-6)).tolist()
            # q_replan_tilt（11-03 晚 b26）：在空中抓的路上目标点晃到现在这个倾角解不出 IK 的地方，手就停在原地、到时间照样合爪，
            # 合爪时离目标点 3–16 cm（b26 头 15 条右手抓空 9 次，抓空的回合右臂接近 / 下爪时 IK 失败几十次，抓住的回合是 0）。
            # 每 0.1 s 查一次接近点、合爪点在现在的倾角下还解不解得出，解不出就换 q_tilts 里解得出的最小倾角（还不行就改按底座方向闭合）
            if (P["q_replan_tilt"] and a.attach_r is not None and a.state in ("app", "desc") and a.pred_pt is None
                    and a.node is not None and t >= getattr(a, "t_replan", -1.0)):
                a.t_replan = t + 0.1
                n = cloth[a.node]
                pts = (n + [0, 0, P["h_app"]], n - [0, 0, P["q_dz"]])
                if self._plan(a.side, pts, (a.tilt_goal,), closing=a.closing) is None:
                    cl = a.closing
                    alt = self._plan(a.side, pts, P["q_tilts"], closing=cl)
                    if alt is None and cl is not None:
                        cl = None
                        alt = self._plan(a.side, pts, P["q_tilts"])
                    if alt is not None:
                        self.log.append({"t_s": round(t, 3), "arm": a.side, "event": "replan_tilt", "state": a.state,
                                         "from_deg": a.tilt_goal, "to_deg": alt, "normal": cl is not None})
                        a.tilt_goal, a.closing = alt, cl
                        if a.state == "desc":     # 接近时倾角本来就在往 tilt_goal 转；下爪时直接换
                            a.tilt = alt
        # q_drag（11-07）：左手拎到位（lifted、hang）以后接着慢慢拖，右手抓住第二个角时（grasp2 里）或走满 q_drag_t 秒再停；一回合只拖一次
        if ((P["q_drag_vx"] or P["q_drag_vy"]) and not getattr(self, "q_dragged", False) and self.phase in ("grasp2", "lift")
                and L.lifted and L.state == "hang" and L.drag is None):
            self.q_dragged = self.q_drag_on = True
            L.drag, L.t_drag0 = np.array([P["q_drag_vx"], P["q_drag_vy"], 0.0]), t
            if R.state in ("pending", "app", "desc", "close") and R.attach_r is not None:
                R.vtrack = L.drag.copy()              # 右手在空中抓：垂着的布跟着左手走，接近时按这个速度预测顶点
            self.log.append({"t_s": round(t, 3), "arm": "Left", "event": "drag_start", "v_m_s": [P["q_drag_vx"], P["q_drag_vy"]],
                             "from_m": np.round(L.hold_pt, 3).tolist()})
        elif getattr(self, "q_drag_on", False) and L.drag is None:   # 停了（右手抓住了，或走满了）
            self.q_drag_on = False
            if R.vtrack is not None and R.attach_r is not None:
                R.vtrack = np.zeros(3)
        if self.phase == "wait":
            c = float(np.median(cloth[:, 0]))
            lead = P["t_app"] + P["t_desc"] + P["t_close"] + P["t_settle"]
            if c + self.v * lead >= P["q_grab_x"] and t >= self.t_next_pick:
                self.t_next_pick = t + P["pick_every"]
                pk = self._q_pick_first(cloth)
                if pk is None:
                    if c > P["q_x_lift"]:
                        self._enter("no_pick", t, pile_center_x=round(c, 3))
                    else:
                        self.log.append({"t_s": round(t, 3), "event": "pick_later", "pile_center_x_m": round(c, 3)})
                else:
                    L.start(t, pk[0], pk[2])
                    L.tilt_hold, L.hold_pt = pk[3], pk[4]
                    self.q_hold["Left"] = pk[1]
                    self._enter("grasp1", t, kind=pk[1], node=pk[0], tilt_deg=pk[2],
                                node_world_m=cloth[pk[0]].round(4).tolist(), pile_center_m=cloth.mean(0).round(4).tolist())
        elif self.phase == "grasp1":
            if L.state == "carry" and L.grip_ok is False:
                self._q_retry_or_abort(t, L, "wait", "first_missed")
            elif L.state == "carry" and L.grip_ok:
                L.go("lift_hang", t)
                held = self.q_hold["Left"]
                pk = None
                if P["q_early"] and held in self.kp:  # 左手抓到的就是一个角：右手现在就出发去抓另一个角
                    pk = self._q_pick_early(self._q_want(held))
                if pk is not None:
                    self._q_start_air(t, "Right", pk[:6])
                    R.t_app, R.pred_pt = P["q_t_app_early"], pk[6]
                    self._enter("grasp2", t, kind=pk[1], node=pk[0], tilt_deg=pk[2], early=True,
                                predicted_m=np.round(pk[6], 3).tolist())
                else:
                    R.ready_pt = np.array([P["q_x_lift"] + 0.16, P["q_y_lift"] - 0.04, self.belt_top + 0.24])
                    R.go("ready", t)
                    self._enter("lift", t)
        elif self.phase == "lift":
            if L.lifted and L.state == "hang" and t - L.t0 >= P["q_t_settle"] and t >= self.t_next_pick:
                self.t_next_pick = t + P["pick_every"]
                held = self.q_hold["Left"]
                want = self._q_want(held)
                pk = self._q_pick_air(cloth, "Right", want, "Left")
                if pk is None:
                    if not getattr(self, "q_why_logged", False) or t - L.t0 > P["q_give_up"]:
                        self.q_why_logged = True
                        self.log.append({"t_s": round(t, 3), "arm": "Right", "event": "air_pick_none", "why": self.q_why,
                                         "other_tcp_m": np.round(L.target, 3).tolist()})
                    if t - L.t0 > P["q_give_up"]:
                        self._abort("second_none", t)
                else:
                    self._q_start_air(t, "Right", pk)
                    self._enter("grasp2", t, kind=pk[1], node=pk[0], tilt_deg=pk[2], node_world_m=cloth[pk[0]].round(4).tolist())
        elif self.phase == "grasp2":
            if R.pred_pt is not None and L.lifted:    # 左手拎到位了：右手改成跟着真的顶点走；闭合方向按布面现在的法向（同一个倾角解得出才换）
                R.pred_pt = None
                if P["q_retrack_t"] > 0 and R.state == "app":   # 从现在的位置起重新接近真的顶点（不然只剩约 0.15 s，要挪 5–10 cm）
                    R.t_app = P["q_retrack_t"]
                    R.go("app", t)
                    R.tilt0 = R.tilt
                nm = self._q_normal(cloth, R.node) if P["q_normal"] else None
                n = cloth[R.node]
                if nm is not None and all(self.feasible("Right", p, R.tilt_goal, closing=nm)
                                          for p in (n + [0, 0, P["h_app"]], n - [0, 0, P["q_dz"]])):
                    R.closing = nm
                self.log.append({"t_s": round(t, 3), "arm": "Right", "event": "early_track", "node_world_m": n.round(4).tolist(),
                                 "closing": R.closing})
            # q_open_gate：右手下爪到位以后，衣身张开、在对的一边才合爪（Arm.update 的 desc 里按 hold_close 等）
            if P["q_open_gate"] and R.state == "desc" and L.node is not None and R.node is not None \
                    and self.q_hold.get("Left") in self.kp:
                ok, ns, rz = self._q_open_ok(cloth, L.node, R.node)
                R.hold_close, R.gate_info = not ok, (ns, rz)
            if R.state == "carry" and R.grip_ok is False:
                self._q_retry_or_abort(t, R, "lift", "second_missed")
            elif R.state == "carry" and R.grip_ok:
                if L.drag is not None:            # q_drag：右手抓住了，左手停下（拉开从这里开始）
                    L.hold_pt, L.drag = L.target.copy(), None
                    self.log.append({"t_s": round(t, 3), "arm": "Left", "event": "drag_stop", "why": "right_closed",
                                     "hold_m": np.round(L.hold_pt, 3).tolist()})
                if not (L.lifted and L.state == "hang"):
                    pass                          # 右手先抓住了、左手还在往上拎：等左手到位
                elif self.q_hold["Left"] != "top":
                    self._q_spread(t, cloth, via_ok=True)
                else:                             # 左手揪的是随手一点：右手先把衣服拎住（原地竖直往上，够不着就低一点），左手松开再去抓剩下那个目标点
                    R.hold_pt, R.tilt_hold = R.target.copy(), None
                    for h in (P["q_h_lift"], P["q_h_lift"] - 0.04, P["q_h_lift"] - 0.08):
                        p = np.array([R.target[0], R.target[1], max(self.belt_top + h, float(R.target[2]))])
                        th = self._plan("Right", (p,), P["q_tilts"])
                        if th is not None:
                            R.hold_pt, R.tilt_hold = p, th
                            break
                    R.closing = None
                    R.go("lift_hang", t)
                    self._enter("handover", t, right_hold_m=np.round(R.hold_pt, 3).tolist())
        elif self.phase == "handover":
            if R.lifted and R.state == "hang":
                L.go("reopen", t)
                self.t_next_pick = t + P["q_t_settle"]
                self._enter("regrasp", t)
        elif self.phase == "regrasp":
            if L.state == "reopen" and t >= self.t_next_pick:
                self.t_next_pick = t + P["pick_every"]
                want = [k for k in (P["q_first"], P["q_second"]) if k != self.q_hold["Right"]]
                pk = self._q_pick_air(cloth, "Left", want, "Right")
                if pk is None:
                    if t - self.t_phase > P["q_give_up"]:
                        self.log.append({"t_s": round(t, 3), "arm": "Left", "event": "air_pick_none", "why": self.q_why,
                                         "other_tcp_m": np.round(R.target, 3).tolist()})
                        self._abort("third_none", t)
                else:
                    self._q_start_air(t, "Left", pk)
                    self._enter("grasp3", t, kind=pk[1], node=pk[0], tilt_deg=pk[2], node_world_m=cloth[pk[0]].round(4).tolist())
        elif self.phase == "grasp3":
            if L.state == "carry" and L.grip_ok is False:
                self._q_retry_or_abort(t, L, "regrasp", "third_missed")
            elif L.state == "carry" and L.grip_ok:
                self._q_spread(t, cloth)
        elif self.phase == "via":                 # q_via：右手到了左手旁边的中间点，两只手再一起拉开
            if R.via_done and R.state == "hang":
                for a in (L, R):
                    a.hold_pt = a.spread_pt.copy()
                    a.go("spread", t)
                self._enter("spread", t, **self.q_spread_info)
        elif self.phase == "spread":
            if L.spread_done and R.spread_done and L.state == "hang" and R.state == "hang" and t - max(L.t0, R.t0) >= P["t_hang"]:
                for a in (L, R):
                    a.go("toss" if P["q_back"] else "fling_up", t)
                self._enter("fling", t, **({"back": True} if P["q_back"] else {}))
        elif self.phase == "fling":
            if L.flung and R.flung:
                lag = max(float(np.linalg.norm(np.asarray(self.tcp_now[s_], float) - a.p_from)) for s_, a in self.arms.items())
                if P["q_back"]:                   # C：扬到最高点停 toss_wait 秒，再快速往下放（不看手臂跟没跟上）
                    if t - max(L.t0, R.t0) >= P["toss_wait"]:
                        for a in (L, R):
                            a.go("fdrop", t)
                        self._enter("cdrop", t, lag_m=round(lag, 3), hand_above_belt_m=round(float(L.target[2] - self.belt_top), 3),
                                    cloth_lowest_above_belt_m=round(float(cloth[:, 2].min() - self.belt_top), 4))
                elif lag > P["q_reach_tol"] and t - max(L.t0, R.t0) < P["q_fling_wait"]:
                    for a in (L, R):              # 手臂还没跟上：停在扬的最高点等（hang 的目标是 hold_pt）
                        a.hold_pt = a.p_from.copy()
                else:
                    if P["q_fling_wait"] > 0:
                        self.log.append({"t_s": round(t, 3), "event": "fling_top", "lag_m": round(lag, 3),
                                         "waited_s": round(t - max(L.t0, R.t0), 3)})
                    for a in (L, R):
                        a.stay = bool(P["q_slay"])    # 要铺袖子：铺完松手抬起来先停着（hover），不收手
                        a.go("drop", t)
                    self._enter("drop", t, cloth_lowest_above_belt_m=round(float(cloth[:, 2].min() - self.belt_top), 4))
        elif self.phase == "slay":                # 铺袖子（A 的 _pick_slay / slay）：袖口提到肩正上方、再斜着放到该在的地方
            for a in (L, R):
                if a.state == "carry" and a.grip_ok and getattr(a, "slay_top0", None) is not None:
                    a.goal_pt = a.goal0 + a.vb * (t - a.t_goal0)
                    a.slay_top = a.slay_top0 + a.vb * (t - a.t_goal0)
                    a.slay_top0 = None
                    a.go("slay", t)
                elif a.state == "carry" and a.grip_ok is False:
                    a.go("release", t)
                    self.log.append({"t_s": round(t, 3), "arm": a.side, "event": "slay_missed"})
            if L.idle and R.idle:
                for a in (L, R):
                    a.stay = False
                    a.retire(t)
                self._enter("finish", t, coverage=round(self._coverage(cloth), 3))
        elif self.phase == "finish":
            if L.state in ("done", "home") and R.state in ("done", "home"):
                self._enter("done", t, coverage=round(self._coverage(cloth), 3))
        elif self.phase == "drop":                # 同 fling2：衣服最低点碰到带面（手也有往机械臂这边收的余地）就走 45° 斜线
            low = float(cloth[:, 2].min() - self.belt_top)
            if P["q_touch_v"] > 0:                # 下摆快着地了：往下放减速（臂的 drop 状态按 v_cap 一步步往下走）
                k = min(max((low - 0.01) / P["q_touch_h"], 0.0), 1.0)
                for a in (L, R):
                    a.v_cap = P["q_touch_v"] + k * (P["v_drop"] - P["q_touch_v"])
            floor = all(a.target[2] <= self.belt_top + P["h_lay"] + 0.05 + 1e-6 for a in (L, R))
            room = min(float(a.target[1]) - P["y_min_lay"] - (float(a.target[2]) - self.belt_top - P["h_lay"]) for a in (L, R))
            if P["q_lay_len"] > 0:                # 往回收多少按衣服长度定：只要还能往回收 5 cm 就行
                room = min(float(a.target[1]) - P["y_min_lay"] for a in (L, R)) - 0.05
            if (low < 0.012 and room >= 0.0) or floor:
                fit = self._q_lay_need(cloth) if P["q_lay_fit"] > 0 else None
                for s_, a in self.arms.items():
                    if P["q_lay_actual"] and getattr(self, "tcp_now", None) is not None:
                        a.target = np.asarray(self.tcp_now[s_], float).copy()   # 斜线从手实际在的地方起
                    a.D_diag = max(float(a.target[2] - self.belt_top - P["h_lay"]), 0.0)
                    a.D_diag_y = (min(P["q_lay_len"], float(a.target[1]) - P["y_min_lay"]) if P["q_lay_len"] > 0 else a.D_diag)
                    if fit is not None:           # q_lay_fit：按衣身长度收，最多收到 y_min_lay，至少收 45° 那么多
                        a.D_diag_y = max(min(fit[0], float(a.target[1]) - P["y_min_lay"]), a.D_diag)
                    a.go("arc" if P["lay_arc"] else "diag", t)
                extra = {} if fit is None else dict(lay_need_m=round(fit[0], 3), body_len_m=round(fit[1], 3), landed_ahead_m=round(fit[2], 3))
                self._enter("diag", t, hand_above_belt_m=round(float(L.target[2] - self.belt_top), 3), cloth_lowest_above_belt_m=round(low, 4),
                            arc=bool(P["lay_arc"]), lay_back_m=round(float(L.D_diag_y), 3), **extra)
        elif self.phase == "cdrop":               # C：快速放下 → 松手 → 抬手，两只手都停住就做完
            if L.state in ("done", "home") and R.state in ("done", "home"):
                self._enter("done", t, coverage=round(self._coverage(cloth), 3))
        elif self.phase == "diag":
            if L.state in ("done", "home") and R.state in ("done", "home"):
                self._enter("done", t, coverage=round(self._coverage(cloth), 3))
            elif P["q_slay"] and L.idle and R.idle:    # 铺完、两只手停在上面：袖子不在该在的地方就铺一次袖子
                cov = self._coverage(cloth)
                Rm, tv = self._register(cloth)
                started = False
                if cov < P["cov_goal"]:
                    for s_, a in self.arms.items():
                        ps = self._pick_slay(cloth, s_, Rm, tv)
                        if ps is None:
                            continue
                        idx, tg, tp, goal, top = ps
                        a.t_app, a.open_w, a.t_desc = P["t_app_fix"], P["open_w2"], P["t_desc_fix"]
                        a.closing = a.dz = a.attach_r = a.app_z = None
                        a.vtrack = None
                        a.start(t, idx, tg)
                        a.tilt_lay, a.goal0, a.t_goal0, a.slay_top0 = tp, goal, t, top
                        started = True
                        self.log.append({"t_s": round(t, 3), "arm": s_, "event": "sleeve_lay", "node": idx, "coverage": round(cov, 3),
                                         "node_world_m": cloth[idx].round(4).tolist(), "goal_world_m": goal.round(4).tolist()})
                self._enter("slay", t, coverage=round(cov, 3), started=started)
        elif self.phase in ("first_missed", "second_none", "second_missed", "third_none", "third_missed"):
            if L.state in ("done", "home") and R.state in ("done", "home"):
                self._enter(self.phase + "_done", t)
        for s_, arm in self.arms.items():
            arm.update(t, cloth, self.log)
        return {s_: (arm.target.copy(), arm.width, arm.tilt, arm.closing) for s_, arm in self.arms.items()}
