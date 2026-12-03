"""Build Chinese HTML and Word documents from completed, copied experiment evidence."""
import html
import json
from pathlib import Path
import zipfile
from xml.etree import ElementTree as ET


def read(path):return json.loads(path.read_text())


def sections(bundle):
    train=read(bundle/'training/experiment.json');full=read(bundle/'evaluation/offline/experiment_result.json')
    post=read(bundle/'evaluation/postprocess_complete.json');versions=read(bundle/'model_versions.json')
    blocks=[('p','本报告是UR3衣物传送带交接项目的研究阶段快照。当前候选已完成500步全参数训练和本轮完整验证、开发场景测试。'
        '模型完成训练、数值检查或静态误差降低，都不等于闭环抓持成功。独立715测试集尚未使用，本报告不作最终优化验收。'),
        ('h','模型与训练方式'),
        ('p','模型为π0.5，33.53亿参数全部参与训练。初始化来自新52条数据基线的2000步参数，重新初始化AdamW。'
        'seed=43，batch=4，GPU2/3双卡FSDP，学习率3e-6，预热50步，余弦调度按2000步定义，本轮停止于500步。'
        '保存250和500步检查点；完整500步检查点含FP32参数、优化器状态、计数器和归一化资产。'),
        ('p','原三路RGB图像、当前14维机械臂状态和原始动作标签保持不变，图像进入模型时为224×224。'
        '模型输出50×32，其中14维为有效双臂关节和夹爪动作，18维为填充。部署每次执行前5步后重新观察。'),
        ('p','训练使用确定性端点监督：t=1、动作潜变量全0，以-velocity回归归一化专家动作，并保留前5步TCP位置辅助项，权重0.002。'
        '推理必须严格使用1次Euler迭代和显式零潜变量；普通随机噪声10步推理不属于此模型的声明方法。'
        '验证损失与旧原生随机时间/噪声流匹配损失不能直接比较。'),
        ('p','本轮相对均匀采样端点模型只改变训练采样：当前右夹爪宽度>12毫米，且未来前5个专家动作中任一宽度≤8毫米，定义为闭合起始关键状态。'
        '原8944帧中有583个此类观测。每批2个来自关键池、2个来自全训练集，池内打乱循环。实际500步共2000次采样、1514个不同观测、'
        '1069次关键状态曝光，覆盖全部583个关键观测；真实序列与预先CPU核验的SHA256一致。验证集采样不加权。'),
        ('h','训练、验证与开发测试数据'),
        ('table',[['用途','条数/规模','包内位置'],['训练','52条，8944帧','datasets/train52'],
            ['验证','6条，1004帧','datasets/validation6'],['归一化','仅由训练数据计算','datasets/normalization_assets'],
            ['开发闭环','612003/612004，2模型×2场景','evaluation/development_*']]),
        ('p','训练与验证轨迹种子不重叠。6条验证轨迹在研究中用于模型评估和方案比较，因此不应称作新的独立最终测试集。'
        '两个开发场景反复用于研究选择；每次仿真的实际初态具有随机差异，记录原样保留。'),
        ('h','完整1004观测验证')]
    rows=[['模型','综合动作评分↓','右夹爪MAE/mm↓','右闭合召回率↑','右闭合TCP误差/mm↓']]
    for model in full['models']:
        m=model['metrics'];t=model['kinematics']['per_hand']['right']
        title='闭合起始均衡采样500' if model['label'].startswith('candidate') else '均匀采样端点500'
        rows.append([title,f"{m['score']:.5f}",f"{m['first5_right_gripper_mae_mm']:.3f}",
            f"{m['first5_right_close_recall']:.2%}",f"{t['closed_label_tcp_mean_error_mm']:.3f}"])
    blocks += [('table',rows),('p','两组在同一评测作用域中重新逐条推理，均使用50步输出、1步零潜变量、相同完整标签和参考噪声。'
        '实际有效潜变量都为0。参数为FP32，内部保持原生计算精度。TCP由校准后的运动学计算，是命令位姿误差，不是布料接触点或抓持力测量。')]
    pose=read(bundle/'evaluation/commanded_tcp_orientation_analysis.json')
    onset=[]
    for label,hands in pose['models'].items():
        onset.append(('候选' if label.startswith('candidate') else '均匀采样对照')+f"右手闭合起始TCP误差{hands['right']['closing_onset']['tcp_position_mm']['mean']:.3f}毫米")
    blocks.append(('p','；'.join(onset)+'。完整验证的闭合起始宽度召回率两组均约84.91%，该采样方案尚未解决所有应闭合但未闭合的动作。'))
    blocks += [('h','真实闭环开发测试'),('p','每次场景8秒模型控制+2秒保持，240个执行动作、48次模型查询，每次执行5步。'
        '保留原相机、物理参数、夹爪过滤和净空保护，不恢复初态快照或注入专家抓取目标。')]
    rows=[['模型/场景','左/右抓持','初始→最终衣身覆盖率','同时抓持秒数','最小净空/mm']]
    for row in read(bundle/'evaluation/experiment_result.json')['episodes']:
        rows.append([row['label'],f"{row['left_grasps']}/{row['right_grasps']}",
            f"{row['initial_body_coverage']:.2%} → {row['final_body_coverage']:.2%}",
            f"{row['simultaneous_hold_s']:.3f}",f"{row['minimum_actual_clearance_mm']:.3f}"])
    blocks.append(('table',rows))
    a,b=post['groups']['control'],post['groups']['candidate']
    blocks.append(('p',f"对照右手抓持{a['right_grasp_cases']}/2、候选{b['right_grasp_cases']}/2；"
        f"平均最终衣身覆盖率分别为{a['mean_final_body_coverage']:.2%}、{b['mean_final_body_coverage']:.2%}。"
        '覆盖率表示衣身在传送带平面上的展开程度，不是衣物占图像面积的比例。'
        '少量随机仿真场景不能给出可靠总体成功率，也不能证明真实机器人效果。'))
    decision=read(bundle/'evaluation/selection_decision.json')
    blocks.append(('p','本轮选择结论：'+decision['reason']))
    blocks.append(('p','两次候选测试首次达到8毫米闭合阈值分别在第180、127帧，原始动作与过滤后执行命令均在同一帧闭合。'
        '这些记录不支持把首次命令闭合的延迟归因于夹爪命令过滤器；它们也不等于实际夹爪已经形成有效布料接触。'))
    blocks += [('h','视觉条件诊断与限制'),('p','保存的阶段观测中，保持当前机械臂状态不变，只替换为同款衣物、同阶段另一条轨迹的三路图像。'
        '候选右手闭合起始TCP误差由原图像13.87毫米变为替换图像16.75毫米，说明这些观测上的图像条件具有帮助。'
        '这不证明模型已找到正确布料抓取点；正确视觉定位仍须由实际闭环接触与抓持结果支持。'),
        ('p','同一均匀采样检查点在两次进程/不同GPU推理中并非逐位相同：前5步关节绝对差均值约0.519毫弧度、最大约4.709毫弧度，'
        '夹爪绝对差均值约0.058毫米、最大约0.527毫米。相同标签、参考噪声和有效零潜变量已核对；差异原因尚未单独确认，'
        '不把很小的静态差值视为确定的训练收益。详见uniform_endpoint_fresh_reproducibility.json。'),
        ('h','已有训练版本'),('p','以下14种方案均使用本轮新52条完整训练集。250/500/1000等为方案内检查点；旧数据基线、单轨迹诊断和恢复目录不重复计数。'
        '各开发对照的随机初态不同，不能把这些小样本结果当成统一排行榜。'),
        ('table',[['方案','阶段结论']]+[[v['scheme'],v['conclusion']] for v in versions['schemes']]),
        ('h','下一步与复现资料'),('p','本轮不因静态误差下降而盲目延长训练。优先分析闭环中实际闭合时刻、夹爪附近布料与TCP轨迹，'
        '并研究执行前5步但监督50步的目标侧重。已有预测显示远期动作贡献了大部分归一化平方误差；这不是梯度干扰或缩短预测一定有效的证明。'
        '后续保持数据版本明确、单项修改对照和机器稳定性限制。'),
        ('p','model/500为原生Orbax完整检查点；model/policy_config.json记录动作/状态/图像与1步零潜变量推理契约。'
        'training目录保存配置、指标、采样池和冻结源码；evaluation目录保存完整预测、逐次动作与状态记录、实际录像及分析。'
        '包内不包含IsaacSim安装、全部仿真场景资产或完整Python虚拟环境；依赖版本与原项目路径在environment.json和原始配置中保留。'
        '在其他机器运行需安装对应JAX/OpenPI环境并映射配置路径，不应直接把原始绝对路径当作可移植启动命令。'),
        ('p','校验方式：在解压后的目录运行 python3 verify_delivery.py。SHA256SUMS和MANIFEST.json覆盖交付文件。'
        '请从evaluation/visualization/index.html或本HTML报告打开MP4。')]
    return blocks


def make_docx(path,blocks):
    ns='http://schemas.openxmlformats.org/wordprocessingml/2006/main';ET.register_namespace('w',ns)
    tag=lambda x:'{'+ns+'}'+x
    document=ET.Element(tag('document'));body=ET.SubElement(document,tag('body'))
    def paragraph(parent,text,bold=False):
        p=ET.SubElement(parent,tag('p'));r=ET.SubElement(p,tag('r'));props=ET.SubElement(r,tag('rPr'))
        ET.SubElement(props,tag('rFonts'),{tag('ascii'):'Calibri',tag('eastAsia'):'Microsoft YaHei'})
        if bold:ET.SubElement(props,tag('b'))
        ET.SubElement(r,tag('t')).text=str(text)
    paragraph(body,'UR3传送带交接项目阶段报告',True)
    for kind,value in blocks:
        if kind!='table':paragraph(body,value,kind=='h');continue
        table=ET.SubElement(body,tag('tbl'))
        for i,row in enumerate(value):
            tr=ET.SubElement(table,tag('tr'))
            for cell in row:paragraph(ET.SubElement(tr,tag('tc')),cell,i==0)
    sec=ET.SubElement(body,tag('sectPr'));ET.SubElement(sec,tag('pgSz'),{tag('w'):'11906',tag('h'):'16838'})
    with zipfile.ZipFile(path,'w',zipfile.ZIP_DEFLATED) as archive:
        archive.writestr('[Content_Types].xml','<?xml version="1.0"?><Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/></Types>')
        archive.writestr('_rels/.rels','<?xml version="1.0"?><Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>')
        archive.writestr('word/document.xml',ET.tostring(document,encoding='utf-8',xml_declaration=True))


def write_documents(bundle):
    blocks=sections(bundle);cards=[]
    for kind,value in blocks:
        if kind=='table':cards.append('<table>'+''.join('<tr>'+''.join(('<th>' if i==0 else '<td>')+html.escape(str(c))+('</th>' if i==0 else '</td>') for c in row)+'</tr>' for i,row in enumerate(value))+'</table>')
        else:cards.append(('<h2>' if kind=='h' else '<p>')+html.escape(value)+('</h2>' if kind=='h' else '</p>'))
    for video in sorted((bundle/'evaluation/visualization').glob('*_four_cameras.mp4')):
        cards.append('<h3>'+html.escape(video.stem)+'</h3><video controls preload="metadata" src="'+html.escape(str(video.relative_to(bundle)))+'"></video>')
    for image in sorted((bundle/'evaluation').glob('*contactsheet.png')):
        cards.append('<img style="width:100%" src="'+html.escape(str(image.relative_to(bundle)))+'">')
    (bundle/'REPORT.html').write_text('<!doctype html><meta charset="utf-8"><title>UR3项目阶段报告</title><style>body{font:16px/1.8 system-ui;max-width:1200px;margin:40px auto;padding:0 24px;color:#182735}h1,h2{color:#173e53}table{border-collapse:collapse;width:100%;font-size:14px}td,th{border:1px solid #d5dfe4;padding:8px;text-align:left}th{background:#edf4f6}video{width:100%;max-width:1000px}@media print{video{display:none}h2{break-after:avoid}tr{break-inside:avoid}}</style><h1>UR3传送带交接项目阶段报告</h1>'+''.join(cards))
    make_docx(bundle/'阶段报告.docx',blocks)
    (bundle/'README.txt').write_text('UR3项目阶段交付包\n\n先阅读REPORT.html或阶段报告.docx。\n当前候选模型：model/500（含params、train_state、assets）。\n训练52条：datasets/train52；验证6条：datasets/validation6。\nMP4入口：evaluation/visualization/index.html；原始四路录像在evaluation/development_*。\n训练与评测源码、配置、指标均随包保存。\n本包不代表独立最终测试通过；请阅读报告中的闭环失败与研究限制。\n解压后运行 python3 verify_delivery.py 校验完整性。\n归档自包含；本机暂存目录中的模型/数据可能使用只读用途硬链接，不要编辑暂存模型或数据文件。\n')
