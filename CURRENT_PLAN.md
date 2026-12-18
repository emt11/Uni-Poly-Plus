# Uni-Poly-Plus 下一阶段实验方案

## UA3D-OVERLAP/r1 执行登记（2026-12-18 UTC）

用户授权执行附件 v1.0（本地归档），后续明确限物理 GPU 2、3。[公开配置](configs/overlap_r1.json)保留科学参数，原始配置、设备 UUID 和工作树记录留在本地。Sol 单 writer，dev d838f6a，02:14:46 UTC 起算，按工作量累计，无新增绝对期限。原文档改动不动。上一轮 HEAD 归档补记复核通过、清理待办，保护 CHAINMAP 和 CONTACTPH 的全部共用依赖。下文 REPEAT-POSE 是历史登记。

原 BASE 不变，历史 B 只读。按附件第 5–20、25–26 节执行。AS XS AD XD XR XT XN XQ，主 XD 对 AD。paper5_outer 七任务全部 5875 行含缺失 15 行，PT 42/142/242 × FT 42/43，不加折号。复用父 BEST 和 O，0.5P + 17 核，训练折唯一 GP 解，全部冻结进程 exit 0 后排他 TEST。35 折 × 6 × 8 各 1680 个 GP 和正式单元，282000 行次。无 PT、FT、构象搜索或历史重测。无标签 pilot 只在原 T 有效键中按重原子数四分位（等值归低组）、芳香、杂原子分层，SHA256(盐 + 键)，各取至多 4，全局补至 64。主、封端、半场共同有效键计算扰动，非退化 SD > 1e-10。第 10、11 节门槛任一失败即止，保留证据。新增单点含故障至多 79702。原 T 无效键不补算。Q 同样以盐加键哈希。五折均值七项等权，六组单模型均值，目标、稳定性、消融和留存按附件及 AGENTS。不发布权重、不启动备选方向。

MTS 单线程，Uni-Poly 独立窗口，CPU 4 起最多 8，GPU 各 1 起共享至多 4 路，按负载降并发，每半小时巡检。预检后依次各一次 `python -B -m scripts.overlap_register`、`python -B -m pytest -q tests/test_overlap*.py`、`python -B -m scripts.overlap_controller`，控制器按 pilot、features、fit、freeze、test、audit 串行推进，故障修订另记。账本见 results/ua3d_overlap/r1，日志见 logs/ua3d_overlap/r1。独审另列。

**OVERLAP/r1-test1**　02:38:06 UTC 首次登记 exit 0，suite exit 1（11 passed，1 failed）。异常形式电荷注入了 M 裁掉的左单元，现改到保留的中心原子。额外显式拒绝原始两端非单键，防止历史构图的异常键级回退。未启动 controller，消耗 0。原登记、源码和回执保存在本轮 results 与 logs 的 repairs/test1。重登记并仅复测受影响的 invalid、shared_geometry 各一次，保持同一配置、时钟和预算。

**OVERLAP/r1-test1 运行记录**　登记 3afe1e41… 和初版的配置、64 键、210 单元及依赖完全一致。受影响 7 项复测 exit 0。用户补充授权，正式 TEST 完成后仅一名只读子代理独审，共享预算，不用 GPU、不训练、不重测、不改文件。02:38:36 UTC 控制器启动，CPU 从 4 升至 8。02:40:16 无标签门槛通过，64/64，共 4480 单点，半场 Q 0.127，封端 Q 0.007。02:59:24 全量通过，3624/3646，79387 次。物理 2、3 各一路起步，主机 PID 与本地 PID 不同，未将无法核实的主机 PID 视为可加并发的依据。

**OVERLAP/r1-test1 正式结果**　03:08:23 UTC 冻结进程 exit 0，03:08:26 首个正式 TEST 启动。8 个试验、24 个全量电子、24 个拟合、1 个冻结、24 个正式评价和 1 个复算作业均 exit 0。按启动至回收统计，GPU 2 在调度衔接处短暂达到 2 路，GPU 3 峰值 1 路。03:12:08 控制器 exit 0，1680 个独立 GP、1680 个正式单元、282000 行次，含 720 缺 3D。XD 六组平均 0.813，6/6 超过 0.810，达到稳定性门槛。相对指定 BASE 为 +8.609 千分点，项目性能未通过。主差 XD−AD 为 +2.028 千分点，结构重加权区间跨零，融合、差分机制和留存未通过。XR 为对照，不改主候选或 BASE。详见[中文报告](docs/research/2026-12-18-overlap/README.md)和[完整精度](docs/research/2026-12-18-overlap/summary.json)。

**收尾**　执行和数值[独审通过](docs/research/2026-12-18-overlap/independent_review.md)，项目性能和研究总目标未通过。按本地依赖清单删除 XD 210 份权重及一次性入口、专用测试与合成件。复核全部 1470 份对照权重与 1680 份预测，保留原父模型、推理依赖、注册源码和故障证据。原入口按登记保存在本地 source.zip，不可重跑正式 TEST。最终状态见 [closeout.json](docs/research/2026-12-18-overlap/closeout.json)。无后续作业。

**公开归档**　用户授权本轮收尾并推送 GitHub 的 dev 分支。发布留存实现、科学配置、[研究报告](docs/research/2026-12-18-overlap/README.md)、逐折汇总和独审结论。仅用 `python -B docs/research/2026-12-18-overlap/verify.py` 复算公开表，检查发布差异与哈希。公开归档不包含原始数据、模型权重、逐行预测、运行缓存和日志。下文第 10.1 节的 887 维同输入对照仍属未执行提案。

## 上轮归档 UA3D-REPEAT-POSE/r1

> **2026-12-18 更新**　[本轮正式 TEST 与独立复核](docs/research/2026-12-18/README.md)已完成。J 的六组平均 macro R² 为 0.789，0/6 超过 0.810。主机制与性能目标均未通过，BASE 保持不变。下文保留原方案和执行修订。另见[上一轮计划与历史记录](https://github.com/emt11/Uni-Poly-Plus/blob/eec116bd7998ce423935c5bc00ec4484648b1cde/CURRENT_PLAN.md)。

**用三聚体中连续两次重复单元的相对位姿，直接预测聚合物性质**

2026-12-17 · 方案版本 1.0 · 建议任务 ID `UA3D-REPEAT-POSE/r1` · 适配 [emt11/Uni-Poly-Plus 的 dev 快照](https://github.com/emt11/Uni-Poly-Plus/tree/eec116bd7998ce423935c5bc00ec4484648b1cde)

> **决策摘要**　保留 ADD256 预训练骨干、二维周期图、C0 三维键图、Morgan 指纹和预测头 Dropout 0.5。把电子描述符直接送进一个神经网络预测头。主模型不拟合残差，不需要 GP、训练样本库或其他模型的预测值。唯一主创新是在相邻三个重复单元上追踪同一化学位点，学习连续两步的空间变换是否一致。以七任务单模型平均 macro R² 严格超过 0.810 为应用目标，另行检验创新贡献。
>
> **当前状态**　已复核公开结果和源码，附录有可运行的几何算例。以下新增模型、阈值和实验矩阵均为待验证方案。新模型没有实测分数。本文供下一次 Codex 执行使用，不替换原 BASE，也不代表服务器实验已启动。

**快速定位**　[选型与 Dropout](#2-为什么调整现有架构) · [配置与资产](#3-固定实验身份与输入) · [几何公式](#4-同一位点连续两步的位姿一致性) · [网络结构](#5-直接神经网络的完整实现规格) · [消融和预算](#6-实验矩阵与预算) · [实施步骤](#8-执行顺序与停止条件) · [数值算例](#附录-a-可独立运行的-numpy-算例) · [交接指令](#附录-b-给-codex-的交接文字) · [论文索引](#附录-c-论文和证据索引)

## 1. 先把研究问题说清楚

把一段链想成三个形状相似、朝向可以不同的积木。挑中每块积木上同一个位置，观察第一块到第二块怎样转动、前进，再观察第二块到第三块。两步可能近似重复，也可能发生明显改变。只看两次各自的平均距离，容易把这两种情况混在一起。

**论文的可检验问题是，在化学组成、已有单构象表示和多构象径向统计都给定后，同一构象中连续两步的相对位姿还能提供多少额外信息？**

建议暂用题目《基于重复单元相对位姿一致性的多构象聚合物性质预测》。英文工作题目为 *Learning Successive Repeat-Unit Transformations from Trimer Conformers for Polymer Property Prediction*。待结果出来后再决定标题中能否使用“提升”“稳健”等结论词。

| 需要回答的问题 | 预先指定的证据 | 这一项不能证明什么 |
|---|---|---|
| 直接神经预测能否达到要求 | 唯一主候选 J 的完整六组七任务成绩 | 历史 B 的成绩不能转移给 J |
| 同一构象中的两步配对是否有用 | J 对 I，保留完全相同的两侧经验边缘分布 | 不能据此推断热力学耦合 |
| 两步变换的一致性是否比普通几何量更有用 | J 对 A，两者均用真实同构象和相同的局部坐标系 | 不能证明所有常规 3D 网络都较弱 |
| 新分支对完整直接神经模型是否有实际价值 | J 对 N1，保留原 C0、顺序、径向和电子输入 | 单看 J 对 I 不够 |
| 电子信息能否直接用 | J 对 J0，N1 对 N0 | 不能把所有改善归因于某一个电子量 |
| 固定 0.5P 是否值得保留 | 历史 B 对同一套核的新 G0 | 只能评价该均值路径，不能裁决所有核方法和神经网络 |

**阅读顺序**　研究者先看第 2–5、9、11 节。Codex 从第 3 节的配置和第 7 节的文件对应关系开始，依次执行第 8 节。附录 A 给数值对照，附录 B 是可直接复制给 Codex 的交接文字，附录 C 收录论文和仓库证据。

## 2. 为什么调整现有架构

### 2.1 现有模型已经有神经预测头

原生 P 的 ADD256 分别编码二维周期图、开放三聚体的三维物理键图和 2,048 位 Morgan 指纹。两个图编码器各 6 层，宽 256，8 头。三路门控融合得到 256 维向量，经过 `Linear(256,256) → ReLU → Dropout(0.5) → Linear(256,1)` 就能直接输出性质。

CONTACTPH-B 在此基础上又拟合了一个带截距的 16 核高斯过程（GP）。令训练折标准化标签为 $y^*=(y-\mu)/\sigma$，父网络标准化输出为 $P(x)$。训练和推理分别是

$$
r_i=y_i^*-0.5P(x_i),\qquad
\hat y(x)=\mu+\sigma\left[0.5P(x)+b+K(x,X_{\rm train})\alpha\right].
$$

**这里的残差是标准化性质值扣除半份父网络预测后的剩余量。** 轨道、电荷、响应和张量进入核函数，和周期图、指纹、潜变量等共同解释误差。没有把电子描述符减去某个电子真值。0.5 是固定均值系数，与 Dropout 0.5 含义完全不同，也不能解释为双方各占最终预测的 50%。

给定均值函数后对差值拟合 GP 有标准理论依据 [L1]。这里的 P 又用过同一训练折的标签，训练行的残差可能偏小，属于两阶段拟合风险，单凭这一点不能断言泄漏了外折标签。完整 B 的推理还依赖有序训练特征、中心化统计和核系数。直接头只保存模型与折内变换参数，更适合本轮希望得到的独立推理系统。原编码器内部正常的 Transformer 跳连仍保留。

### 2.2 为什么曾经选择核方法

| 已有证据 | 观察 | 决策 |
|---|---|---|
| CHAINMAP P → D | 0.791227 → 0.810731，项目归档将约 88.5% 的净增益分解为跨训练组合的预测波动下降 | 核读出值得保留作高分参照。此处同时变了读出与输入，无法单独归功于 GP |
| CONTACTPH-B | 六组均值 0.812635，样本 SD 0.001184，最低 0.811000，6/6 过线 | 保留原封存结果。主候选 J 需从自己的预测重新计算 |
| 历史 P5 八组 | 无电子核读出 O 约 0.806，加全局电子量的 D 约 0.811，配对提高 0.004682 | 保留电子输入并做等宽消融。P5 是另一批来源 |
| P5 的 GD、KD | 混合描述符加在不同位置后约 0.773、0.774，均低于原生 A50 约 0.791 | 不重做大规模描述符回写。旧方法同时改过输入、位置和正则，仍需独立检验电子量 |
| 表面、PH、TDL 相关分支 | CONTACTPH 原 J 比 B 低 0.000825，TDRPH F1111 比 K 低 0.000875 | 不把表面、条形码、持久同调或另一套拓扑编码接到本轮模型 |

七个任务中六个只有 368–561 行，分折后可用训练行更少。核方法可以通过人为规定相似性引入先验，再学习少量核幅度。神经读出有更大的拟合自由度，波动需要实测。GP 在化学问题上有成熟用例 [L2]，现有数字尚不能回答“相同输入下 GP 一定更强吗”。第 10 节给出这个问题的独立诊断。

### 2.3 Dropout 的处理

- **主设定保留 0.5。** 历史 P5 的 A30 比 A50 平均低约 0.003，八组只赢两组。现有证据支持保留这个值，尚未确定它是所有新架构的全局最优。
- 0.5 只用在最终 256 维隐藏层的 ReLU 之后。微调时二维、三维原生分支为 0，指纹为 0.2。预测时 `eval()` 关闭 Dropout。这样既能正则化较宽的读出层，又不用随机删除原始物理通道 [L3]。
- 增加 J30 验证这个经验是否延续。只把主头 0.5 改成 0.3。保持参数、数据顺序、训练日程一致。记录每轮训练误差、验证 RMSE、最佳轮次和种子间波动。训练损失含 Dropout 和辅助项，分析过拟合时用同一训练子集的 eval 模式 RMSE 对比验证 RMSE。
- 新的参数预算集中在窄几何分支和一次头扩展。首轮不叠加学习率搜索、改损失、重训大骨干等变量。已完成的 FTDRIFT 降低了部分波动，同时降低了均值。

直接引入电子量还有独立的文献动机。Li 等在 16 项分子性质上发现，量子描述符对小数据集的帮助取决于它们与目标的相关性及计算质量 [L4]。本项目把它作为待检验输入。若 J0 与 J 相近，核查各任务差值、估计范围和推理成本后再决定是否值得保留电子计算。

### 2.4 与已有草案和论文的区别

仓库原计划第 6.2 节已经建议将 52 个电子量和两个标志送入神经头，第 7.3 节也提出过在连续五个重原子上计算相邻两扭转角的联合矩。前一轮审查还提出按 C0 的代表性调节第 16 个核。三者均不作为本文拟主张的原创贡献。

本方案追踪**相隔一个完整重复单元的同一原子及其有序邻域**。两步可以跨越多条键，甚至跨越环系。测量的是两步刚体变换的复合偏差。局部坐标系、重复单元取向、多构象学习各有先例 [L5–L10]。拟验证的贡献限于把这三者落实成**同位点连续步进的几何量、原子条件化的神经聚合、保持两侧边缘分布的反事实实验**。检索未确认完全相同的实现，不能写成“首次使用重复单元取向”或“首次使用多构象”。

## 3. 固定实验身份与输入

### 3.1 首轮配置

下列 JSON 可作为新配置文件的起点。数值是本方案的预设。Codex 需要在注册时补齐本次授权、源代码、输入摘要、预算和执行时钟。`J` 只在当前新任务 ID 下使用，旧 CONTACTPH 中也有一个同名实验臂，读取时务必使用完整 ID。

```json
{
  "plan": "UA3D-REPEAT-POSE/r1",
  "reference_commit": "eec116bd7998ce423935c5bc00ec4484648b1cde",
  "protocol": "paper5_outer",
  "tasks": ["eea", "egb", "egc", "ei", "eps", "nc", "xc"],
  "n_rows": [368, 561, 3380, 370, 382, 382, 432],
  "folds": [0, 1, 2, 3, 4],
  "paired_pt": [42, 142, 242],
  "ft": [42, 43],
  "ft_add_fold": false,
  "main": "J",
  "matched_control": "I",
  "practical_control": "N1",
  "neural_arms": ["N0", "N1", "A", "I", "J", "J0", "J30"],
  "diagnostic_gp": ["G0"],
  "archive_only": ["CHAINMAP/P", "CONTACTPH/B", "TDRPH/K"],
  "context_pca": [32, 32],
  "electronic_dims": [41, 11, 2],
  "geometry": {"min_views": 2, "min_sin": 0.2, "eps_angstrom": 1e-6, "token": 8, "out": 16},
  "head": [391, 256, 1],
  "p_native_2d": 0.0, "p_native_3d": 0.0, "p_fp": 0.2,
  "p_head": 0.5, "p_head_override": {"J30": 0.3},
  "batch": 24, "drop_last": false, "balanced": false,
  "epochs": [10, 60], "lr_head": 0.0003, "lr_joint_native": 0.0001,
  "lr_joint_other": 0.001, "weight_decay": 0.02, "clip": 5.0,
  "align": 0.08, "gate_entropy": 0.08,
  "target_mean_gt": 0.810, "paired_gain_gt": 0.003,
  "new_pt": 0, "new_conformer_search": 0, "new_quantum_single_points": 0,
  "allow_test_retries": false
}
```

原七任务 5,875 行，去重后 3,654 个结构键。每组先计算各任务五折 R² 的等权平均，再对七任务等权。六组单独报告并等权平均，禁止平均预测或挑选任务、折、种子拼接。主任务不改原划分，独立材料验证另立周期。

### 3.2 服务器资产核对

在仓库根目录执行只读检查。公开 Git 足够完成源码检查、合成测试与历史复算。完整训练需要原服务器资产。

```bash
git rev-parse HEAD
git status --short --branch
git diff --stat
python -B docs/research/2026-12-17/verify.py
```

参考快照的验证输出末行应为 `Verified 11,970 arm-folds, 57 configurations and 102 contrasts.`。本次复核退出码为 0。若服务器包含更新，记录差异并核对适用性，禁止强制回退或覆盖别人的改动。

以下路径均相对项目根，令 `C=Data/ua3d_chainmap_20261215/r1`，`R=results/ua3d_chainmap_20261215/r1`，`Bdata=Data/ua3d_contactph_20261217/r1`，`Bres=results/ua3d_contactph_20261217/r1`。路径变量仅是本文简写。

| 资产 | 路径或入口 | 核查和用途 |
|---|---|---|
| 原始标签与折 | `data/processed/mcl_ph_r4_20260930/downstream_direct_01.staging/`、`data/splits/mips_paper5_outer/` | `data/` 只读。核对任务、原始行号、键、规范 SMILES、角色及缺失掩码 |
| 原始网络输入 | `C/inputs/`、`C/rows.json`、`R/inputs.json` | 区分原始行号与紧凑训练索引。不得只用 SMILES 连接样本 |
| 三组预训练端点 | `R/pretrain/P/{pt}/step10000.pt`、`R/pretrain/O/{pt}/deploy.pt` | P 10,000 步，O 3,072 步，同号绑定。仅加载预训练权重。神经主线不得加载旧微调 BEST |
| 几何 | `C/chains/{key}.npz`、`C/geometry/{key}/slot{1,2}.npz` 及同目录 JSON、清单 | C0 用 `xyz[heavy]`，补充视图用 `pos`。坐标单位 Å。校验 SHA、key 和重原子顺序 |
| 共用特征 | `C/features/{task}.npz` 与 `C/features/manifest.json` | 读取 `x,O,M,hasC0,homo,lumo,gap,frontier,charge,response,tensor,ground,valid` 和 `keys`。神经路径禁读训练核矩阵 |
| G0 专用 | `Bdata/{task}.npz` 的 `sorted`，原始 CHAINMAP 的核输入，`R` 与 `Bres` 的注册和封存摘要 | 只为 G0 加载。历史 B 结果只读，禁止调用原 12 臂 worker |
| 核查入口 | `docs/research/2026-12-17/manifest.json` 中的 `local_sha256` | 先核服务器清单，再逐级核文件。实际运行源码基于 `d213f2f` 及工作树，发布快照不能单独还原服务器 |

必须保留 Egb 缺 3D 的 7 行和 Egc 缺 3D 的 8 行。另有 9 条 Egc 有零场而有限场无效。按原档案有 C0 的唯一键为 3,646 个，3,645 个有三视图，1 个有两视图。按下游样本行，三视图、双视图、缺视图应为 5,858、2、15。任何不一致先定位到具体键，不允许静默丢行、换坐标或重新算一份覆盖。

### 3.3 为什么仍用三聚体

两个重复单元只能给出一步相对位姿。三个重复单元首次提供相邻两步，并让中央单元有真实的左右相邻单元。这是本研究选用三聚体的几何理由。

历史的 C0 采用首个有效构象。3,646 个 C0 只有 319 个在 200 步 MMFF94 内收敛。其余仍通过了原坐标、有限能量和立体检查。3,637 个通过有限场质量检查。两种质量状态需要分开。128 个独立无标签结构上的接缝二面角圆周差中位数约为 72.265°，提示需要检验几何敏感性，不能直接推出性能提升。

原 L3/L5/L7 是从同一七聚体裁剪表面窗口。原独立链长筛查只有 22/128 满足三个长度的共同构象要求。两者均不足以选出最佳聚合度。首轮复用已有 C0/C1/C2，不做新封端、长链、能量加权或分子动力学。三个视图按等权有限样本解释。模型不估计平衡分布、真实持久长度、结晶结构或无限链的螺旋参数。

## 4. 同一位点连续两步的位姿一致性

### 4.1 位点和坐标系

有些链段每一步都弯曲，但每一步的弯曲方式几乎一样。直接比较链的直线程度会把它和不规则弯折混为一谈。规则螺旋链可以用每个重复单元的旋转和平移来描述 [L5]。这里仅借用这一几何关系，允许真实三聚体偏离理想重复关系，偏差可以大也可以小。**不加入强迫偏差趋近零的损失。**

1. 键控单位为 `(sample_key, canonical_atom_id, ru_offset)`，偏移为 −1、0、+1。使用 `canonical`、`offset[heavy]`、`z[heavy]`、`isotope[heavy]`、`bonds`。物理键前两列是重原子压紧后的编号，第三列为键型。不要用显氢下标直接访问重原子键表。
2. 以规范拓扑的 `mips_backbone_mask` 选主链重原子 $i$，允许侧链邻居参与定向。枚举同一单元内与 $i$ 直接相连的所有有序不同重原子邻居 $(j,k)$。三份单元中须有相同规范编号的三元组，对应元素、同位素和两条键的类型都匹配。不用跨单元接缝键补齐缺邻居，也不按最小数组编号挑唯一邻居。
3. 对每个构象 $c$，在每个偏移 $s$，以 $p_s=x_{i,s,c}$ 为原点，用该单元自己的 $a=x_{j,s,c}-p_s$、$b=x_{k,s,c}-p_s$ 构造右手正交基

$$
e_1=a/\|a\|,\quad e_3=(a\times b)/\|a\times b\|,\quad
e_2=e_3\times e_1,\quad F_s=[e_1,e_2,e_3].
$$

4. 任一向量长度或相邻同位点间距小于 $10^{-6}$ Å，或夹角正弦小于 0.2，该三元组在该视图无效。坐标、索引、元素身份损坏属于数据错误，不能伪装成无效角度。单个三元组只用左右和中央都有效的共同视图集合 $V$，要求 $n=|V|\ge2$。多个三元组的可用集合可以不同。
5. 无可用三元组时令新分支输出全零，`has_pose=0`。保留可用的其他模态。短重复单元、近线性主链和映射失败分别计数，映射失败必须排错。不能把没有局部坐标系的样本解释为“变换完全一致”。

### 4.2 变换方向及可验证性质

令 $H_s=(F_s,p_s)$ 把局部坐标变到实验室坐标。把左右邻居都表达在各自构象的中央局部坐标系内

$$
L=H_0^{-1}H_{-1}=(R_L,t_L),\qquad
U=H_0^{-1}H_{+1}=(R_U,t_U),
$$

$$
R_s=F_0^\top F_s,\qquad t_s=F_0^\top(p_s-p_0),\quad s\in\{-1,+1\}.
$$

第一步沿链向前是 $L^{-1}$，第二步是 $U$。若两步相同，便有 $LU=UL=I_4$。刚体变换按 $(R,t)(S,u)=(RS,t+Ru)$ 复合。**旋转项用 $R_LR_U$。** 写成 $R_L^\top R_U$ 会变成比较两个外侧坐标系的直接朝向差，回答了另一个问题。

定义以下两个有界量，令 $D=\|t_L\|^2+\|t_U\|^2$。

$$
q_R=\frac{3-\operatorname{tr}(R_LR_U)}{4},\qquad
q_t=\frac{\|t_L+R_Lt_U\|^2+\|t_U+R_Ut_L\|^2}{4D}.
$$

- $q_R$ 是合成旋转角半角正弦的平方。$q_t$ 是两个相反复合次序的平移误差，经相邻位移尺度归一化。分子每项最多为 $2D$，所以两项指标都落在 $[0,1]$。仅消除浮点误差范围内的越界，越界超过 $10^{-8}$ 视作实现错误。
- 每个构象可以单独旋转和平移。因为 $F_s$ 同时左乘相同旋转，$R_s,t_s$ 不变。交换左右时，迹的循环性质和双向平均让结果不变。两种邻居顺序均纳入平均。每个构象在自己的局部基底中算完变换，再做配对，无需跨构象刚体叠合。
- 输入重复单元切点改变、重复单元倍写、封端改变都会影响有限链。不能把上述不变性扩张成任意周期写法不变。位姿标量本身也不能区分所有镜像手性。原有立体信息必须保留。

### 4.3 对照的关键在于保留两侧分布

对每个三元组，记 $g(L,U)=[q_R,q_t,q_R^2,q_t^2]$。先求每对的量和平方，再求均值。将下面三种方式实现为同一函数的固定开关。

| 方式 | 计算 | 保留的信息 |
|---|---|---|
| J，真实两步 | $n^{-1}\sum_c g(L_c,U_c)$ | 同一个构象两步是否一致 |
| I，独立重组 | $n^{-2}\sum_c\sum_d g(L_c,U_d)$ | 同一化学位点、同一组视图、相同左右经验边缘，移除配对约束 |
| A，普通几何 | 在真实配对上用下式 $a_R,a_t$ 替换 $q_R,q_t$，也保留平方 | 末端取向差和同位点弯折，控制普通三维关系的贡献 |

$$
a_R=\frac{3-\operatorname{tr}(R_L^\top R_U)}{4},\qquad
a_t=\frac{1+\hat t_L^\top\hat t_U}{2},\quad \hat t=t/\|t\|.
$$

**I 包含对角。** 三个视图有 9 对，每对权重 1/9。真实配对有 3 对，每对权重 1/3。两侧各个视图的总权重都等于 1/3。若只平均非对角，结果恰好是 $(nI-J)/(n-1)$，会引入反向的配对信号。只随机打乱一次还会给对照引入额外方差。实现时共用同一组配对张量，J 使用对角权重，I 使用全矩阵均匀权重。I 只是统计对照，不能当成生成的新分子。

J、I、A 三种计算方式还共享四个单侧统计。对每个 $T=(R,t)$ 取 $\ell=\|t\|/(1\,{\rm Å}+\|t\|)$、$u=(3-\operatorname{tr}R)/4$。将 $[\ell,u,\ell^2,u^2]$ 在左右两侧与全部共同有效视图上等权平均。与上述四个配对统计拼接成 8 维。先在同一主链原子上对有效有序邻居对等权平均，再按第 5 节进行原子条件化并对有效主链原子等权平均。高配位原子不额外获票。

**解释限制**　J 和 I 共享的三维骨干仍看到 C0，M 仍含构象内距离信息。该差值只隔离新增分支的配对规则。真实配对还共享同一中央坐标系的局部形变，正结果可能部分来自坐标系质量。应按局部夹角、主链长度、力场状态和可用视图数检查。即使三视图齐全，也仅观测到三次几何探测。

## 5. 直接神经网络的完整实现规格

### 5.1 输出只有一条路径

| 输入 | 尺寸 | 处理方式 |
|---|---:|---|
| $f$ | 256 | 原生 ADD256 三路门控融合。二维原子隐状态单独保留给几何分支 |
| $o$ | 32 | 同号 O 预训练编码器的 256 维输出，经训练折 PCA 压缩。O 不参与反向传播 |
| $m$ | 32 | 现有 2,940 维径向均值 M，经训练折 PCA 压缩。缺 3D 时输出零 |
| $e$ | 54 | 41 维零场量、11 维有限场量、`ground` 和 `valid` 两个标志 |
| $h$ | 16 | 新增位姿信息与二维主链原子隐状态按位点结合 |
| $b_g$ | 1 | 是否有可用位姿。所有神经臂保留同样的可用性标志 |
| **总计** | **391** | `Linear(391,256) → ReLU → Dropout(p) → Linear(256,1)` |

$$
\hat y=\mu_{\rm tr}+\sigma_{\rm tr}\,\mathrm{MLP}([f,o,m,e,h,b_g]).
$$

新系统有一个监督预测头。O 是冻结的自监督特征提取器，PCA 是固定线性预处理，电子量来自已有量化计算。可称为“融合物理描述符的直接神经回归”，不能声称全部输入均从原始 SMILES 端到端学习。部署新结构仍需相应的分子特征生成流程。首轮交付至少支持从完整特征包进行推理。

### 5.2 输入处理不能读取测试分布

- **O 与 M。** O 按 `32 * concat(x,O)` 送入冻结顺序编码器，用 `eval()`、`no_grad()`，仅前向当前角色。M 沿用原归一化径向均值。各自按外折训练行在 FP64 做列中心化，M 只用 `hasC0` 行。对中心化矩阵做确定性薄 SVD，按奇异值降序取前 32 个右奇异向量。每个向量绝对值最大分量置正，并列取最小列号。小于等于最大奇异值 $10^{-10}$ 倍的方向弃用，空余位补零。固定 BLAS 线程与软件版本，缓存一次并让所有臂共享，保存均值、投影、奇异值、解释方差和文件摘要。
- 投影得分除以训练行上的**单个**均方根尺度 $\sqrt{\operatorname{mean}_{i,d} z_{id}^2}$，下限 $10^{-8}$，截断至 ±5。各块分别计算，不逐个主成分白化。缺失行在变换后置零。此处压缩到 32 维是小样本下控制参数量的工程选择，未有项目成绩支持。不要将压缩效应误归因于核或神经架构。
- **电子量。** 顺序为 `homo(1), lumo(1), gap(1), frontier(7), charge(31), response(1), tensor(10)`。前 41 列用 `ground`，后 11 列用 `valid`。每列仅在相应有效训练行上拟合均值与总体 SD，SD ≤ $10^{-10}$ 时除数置 1，截断到 ±5。失效分组归零，最后追加两位 0/1 标志。断言 `valid ⇒ ground ⇒ hasC0`。训练折无人有效的分组全零并记录，不借验证或测试样本估计。
- 电子量只描述 C0。禁止把同一电子向量复制到 C1、C2 后声称有多构象电子信息。N0、J0 只关闭 52 个数值，标志保持。未引入旧残差、GP 输出、父网预测或教师软标签。
- **输入身份。** O、M 和电子块分别按角色绑定。输出统一转 FP32。原始三维缺失时 $m,h$ 和所有电子数值为零，$o$ 和二维、FP 仍可用。新几何分支不可用不影响已有的 C0 或电子量。

### 5.3 原子条件化的位姿聚合

从 `encode_modalities(batch)` 取 `z, atoms, bonds`，使用原始 `fuse(z, availability)` 产生 $f$ 与门控权重。要求 `atoms` 与规范二维原子逐行对应且末维为 256。先核对每条结构的图内规范编号，禁止按三聚体展开顺序重复三倍。令 $\psi_i$ 为第 4 节的 8 维原子统计，$a_i$ 为相应二维原子隐状态。只在有效原子集合 $S$ 上计算

$$
h_i=\operatorname{SiLU}(W_g(2\psi_i-1)+b_g^{\prime})\odot
2\operatorname{sigmoid}(W_a\operatorname{LN}(a_i)+b_a),
\qquad h=\frac{1}{|S|}\sum_{i\in S} h_i .
$$

`LN` 用 `LayerNorm(256, eps=1e-5, elementwise_affine=False)`。$W_g$ 为 16×8，$W_a$ 为 16×256。两者带 bias。空集合直接返回零和 `has_pose=0`。N0、N1 在分支输出后整体乘零，保留可用性标志。使用图内均值归约，不能把整个 batch 的原子平均为一个向量。

这个门控回答“同样的几何偏差，出现在哪一类局部化学环境”。整条分支随预测损失学习。每个任务独立训练，无跨任务参数更新。在所有臂中声明同样的参数形状，N0/N1 的几何参数没有有效监督梯度，不能声称它们有效容量也相同。

### 5.4 初始化、参数和训练协议

1. 从干净的同根 P 预训练端点，按原 `AddResponse` 加载 A50 架构、融合初值和 `new_head(task,fold)` 的初始权重。不要读取已经监督训练的 P 折级 BEST。先严格核对原 state_dict，再构造新模块及扩大第一层。加载新模型时同样要求键集合和形状完全一致。
2. 头初始化种子为 `20261025 + 100 * task_index + fold`，任务下标从 0 起。新几何分支用独立 CPU 随机流 `head_seed + 1000000`，两层按 `Wg, Wa` 顺序执行 Xavier uniform，偏置清零。在 `fork_rng` 内完成，恢复训练随机流。头第一层原有 256 列和 bias 原样复制，新增 135 列置零，末层原样复制。不要把几何投影也全部置零。
3. 第一层新增 $135\times256=34,560$ 个权重。几何分支新增 $(8+1)\times16+(256+1)\times16=4,256$。合计新增 **38,816** 个可训练参数，O 不计入增量。必须在实际模型中枚举验证。初始 eval 输出与原始 A50 初值在容差内相等。第一步新增头列可有梯度，几何分支通过这些列收到的梯度初始为零，更新头后再检查几何梯度。
4. `batch=24`、关闭平衡重采样、`drop_last=False`、`workers=0`。FT seed 42/43 不加折号。训练前重新设定 Python、NumPy、PyTorch 随机流，复用原始 loader。匹配臂的实际样本批序一致。沿用 FP32、确定性算子、关闭 TF32、`CUBLAS_WORKSPACE_CONFIG=:4096:8`。不能为某一臂私自改变数值路径。
5. 前 10 轮冻结 `o8,norm2,encoder3d,norm3`。训练其余投影、指纹、门控、头和新增分支。AdamW，betas=(0.9,0.999)，eps=1e−8，weight decay=0.02。学习率 3e−4，`CosineAnnealingLR(T_max=10, eta_min=3e-5)`。
6. 第 11 轮从第 10 轮末状态继续，重建 AdamW。原生组 1e−4，其他组 1e−3，`CosineAnnealingWarmRestarts(T_0=10,T_mult=1,eta_min=1e-6)`，训练 60 轮。两阶段均每轮结束 step 一次，全局梯度裁剪 5。`encoder3d.mask_token` 始终冻结。O 在模型外提取，避免原优化器重设 `requires_grad` 时解冻。
7. 训练目标为标准化 MSE 加 $0.08\sum L_{\rm ALIGN}$ 再减 $0.08 H_{\rm gate}$。沿用 `CURRENT=((0,2),(1,0),(2,1))`、原负例与去重实现。ALIGN 只看三路原表征，门控熵只看原三路融合权重。新增位姿不参与这两项。禁止引入预测相加、汇总多个 BEST、测试时随机 Dropout。
8. 每轮结束按原单位计算 validation RMSE，采用最早严格最小值的 BEST，跑满 70 轮。validation 不决定臂是否进入 TEST，也不选择实验方向。记录训练行上固定小批的 eval 诊断，恢复模式和随机状态，不改变优化步数。

## 6. 实验矩阵与预算

### 6.1 预登记的七个神经臂

所有行都用同一 $f,o,m$、三个位和 391 维总输入。原生三维分支、M 和 O 在所有神经臂中保持。每个臂独立训练，使用相同来源和初始化。同一行只允许一种预测结果。

| ID | 电子数值 | 新几何分支 | 头 Dropout | 需要回答的问题 |
|---|---|---|---:|---|
| N0 | 关闭 | 关闭 | 0.5 | 扩展头与公共上下文的直接回归参照 |
| N1 | 开启 | 关闭 | 0.5 | 电子量能否直接帮助预测 |
| A | 开启 | 普通取向差、弯折，真实配对 | 0.5 | 常规同构象几何是否已足够 |
| I | 开启 | 连续两步一致性，全部组合 | 0.5 | 同边缘、同几何计算、同参数的主对照 |
| **J** | **开启** | **连续两步一致性，真实配对** | **0.5** | **唯一主候选** |
| J0 | 关闭 | 与 J 相同 | 0.5 | 去掉电子信息后是否仍有几何增益 |
| J30 | 开启 | 与 J 相同 | 0.3 | 新头对 Dropout 的敏感性 |

预先报告 `J−I`、`J−A`、`J−N1`、`J0−N0`、`J−J0`、`N1−N0`、`J30−J`，再报告交互差 `(J−J0)−(N1−N0)`。交互差只表示两类输入在本模型的联合效果，不表示发现了物理耦合。J0−N0 检验无电子情况下整条几何分支的增量，不能替代无电子条件下的 J 对 I。任何其他臂更高也不回填 J。

### 6.2 仅用于解释旧残差的 G0

G0 不参与新模型预测。复用 B 的 15 个基础核和第 16 个交互核，去掉固定均值项 0.5P，保留截距。训练右端直接是 $y^*$，预测为 $\mu+\sigma(b+K\alpha)$。必须重新估计所有幅度、噪声、截距和系数，不能将原 B 的预测简单减去 0.5P。

- 由 `response_gp.covariances('D', ...)` 获得原 15 个核。只重写 `contactph_kernel.interventions` 的 B 部分。排序片段与指纹各自中心化后平均，有限场和张量各自中心化后平均，两者逐元素相乘后再次中心化。每一步用同一 `valid` 掩码和训练中心，分母下限 0.03。与原函数在合成数据和训练小批逐元素核对。G0 无需表面或 PH 输入。
- 使用同号 O，将训练行按样本键稳定排序后，取前 `min(512,n_train)` 个样本拟合幅度。FP64，限制边际似然加对数幅度惩罚，L-BFGS-B 最多 40 步，核先验每项 0.92/16，噪声先验 0.08，对数标准差 1.6。完整训练行 Cholesky 求解。保留求解状态和梯度，区分达到迭代上限与真正收敛。
- 由于移除了 P，固定 PT、任务和折时，两个 FT 号不再改变 G0。**只拟合和正式评价 105 个唯一单元**，即 3 PT × 7 任务 × 5 折。两组 B 先在同一 PT、任务、折内平均后与对应 G0 相减。需要展示六格配对时仅在汇总表关联 G0，明确同值复用。禁止重复 TEST 或声称有六次独立 G0 训练。
- G0 既有电子量也有其他结构核。B 高于 G0 支持“加入 0.5P 均值路径在该读出中有益”。G0 与 B 相近时，描述实际差值和波动即可，不能据此直接宣称统计等效。该诊断不产生新的基模。

### 6.3 工作量与资源

| 范围 | 拟合单元 | 唯一正式评价单元 | 正式预测行次 | 含缺原 3D 的行次 |
|---|---:|---:|---:|---:|
| 单个神经臂 | 210 | 210 | 35,250 | 90 |
| 七个神经臂合计 | 1,470 | 1,470 | 246,750 | 630 |
| G0 诊断 | 105 | 105 | 17,625 | 45 |
| **首轮总计** | **1,575** | **1,575** | **264,375** | **675** |

- 每个神经单元的更新次数为 $70\lceil n_{\rm train}/24\rceil$。仓库原始分折估计每臂 336,000 步，七臂 **2,352,000 步**。注册时由真实折文件复算，若不同须解释。神经臂和 G0 均为新增实验，历史 B、K、P 不再前向或重测。
- 新增预训练、量子单点、构象搜索、分子动力学、表面探测和 PH 计算均为零。另计输入核查、几何提取、O 前向、PCA、每轮验证、诊断、封存、报告和复核。单元数与操作系统作业数分列。若每个单元分别起一个 fit 和 test 进程，则为 3,150 个模型进程，未含控制作业。
- 原项目同类 BEST 的文件量级约 48 MB。按每个新 BEST 约 49 MB 粗估，1,470 份约 72 GB，未含临时文件、日志、旧结果和 G0。先用合成实例序列化估算，再查实际磁盘并记录最坏占用。不要在执行前承诺 GPU 小时数。记录首批已登记训练单元实际耗时并据此更新 ETA，不增补试跑或重复测试。
- 默认按项目当前约定使用物理 GPU 2 和已有锁，建议初始每卡 1 个下游作业。以本次实际授权为上限，不继承上轮 GPU 3 或已到期时钟。执行时核对 `results/.gpu-slots`、tmux、PID、实测显存、CPU、缓存和 `logs + results` 的 300 GB 约束。外部进程占用时等待。首轮资源不足时保留中间进度，不删旧 B，不裁掉困难任务，不按已见分数缩减矩阵。

## 7. Codex 实现清单

### 7.1 增量文件和可复用函数

下列文件名是新建建议，不能当作已经存在的命令。优先新增薄适配层。原历史任务的控制器、时钟、白名单、权重格式、正式评价标记均不得直接复用或解锁。

| 建议新文件 | 责任 | 先阅读的仓库位置 |
|---|---|---|
| `configs/repeat_pose_r1.json` | 保存第 3 节配置、明确预算、资产快照、主比较和版本 | `AGENTS.md`、`CURRENT_PLAN.md` |
| `scripts/repeat_pose_inputs.py` | 检查清单、身份映射、角色、无标签几何与原子分组，生成缓存 | `scripts/chainmap_features.py` 的 `chains/geometric`、`scripts/contactph_features.py` 的 `aligned_views`、`scripts/chainwindow_trimer_audit_geometry.py` 的 `mapped_trimer` |
| `src/dataset/repeat_pose.py` | 原始行号绑定、规范原子映射、按折 scaler/PCA、无标签 TEST 数据集 | `src/dataset/ua3d_base_scratch3_r1.py`、`src/dataset/ua3m_paperfuse.py`、`scripts/response_readout.py` |
| `src/modules/repeat_pose.py` | 继承或封装 `AddResponse`，实现 8→16 几何门控与 391→256→1 性质头 | `src/modules/compact_attention.py`、`add_response.py`、`ua3d_base_opt_r6.py`、`ua3m_paperfuse.py`（后 3 个同目录） |
| `scripts/repeat_pose_fold.py` | 单臂单折 FT、BEST 写回与无标签正式推理 | `scripts/chainmap_network.py` 的 `fit_parent`、`scripts/add_response_fold.py` 的 `training` |
| `scripts/repeat_pose_gp0.py` | 独立的无父预测 GP 诊断 | `scripts/contactph_kernel.py` 的 `center/fit/predict`、`scripts/response_gp.py` |
| `scripts/repeat_pose_run.py` | 注册、资源锁、任务编排、排他认领、总冻结、恢复、退出码 | `scripts/gpu_slots.py`、`scripts/chainmap_stages.py`、`scripts/contactph_model.py` |
| `scripts/repeat_pose_audit.py` | 只读独立重算、生成统计表、图和验收结论 | `docs/research/2026-12-17/verify.py` 的聚合口径 |
| `tests/test_repeat_pose_*.py` | 几何不变量、配对、索引、网络、训练、恢复及防泄漏 | 第 8 节测试列表 |

### 7.2 实现中最容易出错的接口

- 用映射函数核对重原子编号和规范编号。已有 `aligned_views` 返回坐标、键端点、偏移和元素，**没有返回规范编号或键型**，需另从 `chains` 取回。用 `canonical_periodic.py` 的主链掩码，并断言每个有效锚点能映回唯一二维原子。
- 原 `ModalBatch.identity` 是 SMILES 列表。`Data.indices` 才是原始行号，`ds.train` 和 `ds.validation` 是紧凑索引。新数据集或其外层 wrapper 要在 collate 时传递 `(task,raw_row,key,smiles)`，按 `canonical_graph_index` 与图内规范编号将几何张量铺到二维原子行。扩展 batch 的 `to(device)` 不能丢掉新增字段。保留原 `identity`，它还用于 ALIGN 去重。
- 原 `Data(formal=True)` 会读取该角色的标签。新正式推理不直接走这条路径。仿照 `chainmap_gp.forward` 从 `InputCache` 与已封存行表取输入，collate 若需要 $y$ 则先用哑元，随后设置 `batch.y=None`。预测写完并生成摘要后，独立评估程序再读真值。模型的 `forward`、PCA 和几何函数均不得接收测试标签。
- 原 `AddResponse` 初始化有严格 schema。先构造原网络并核验，再扩展第一层。覆盖 `predict` 时保留返回 `(pred,weights,z)` 的接口，令原 `training_loss` 继续工作。核查 `optimizer_ft` 没有把冻结的 O 加回优化器。新的模块名不能误落入 `NATIVE` 冻结前缀。
- `registration.json` 逐项保存 `plan,arm,pt,ft,task,fold,raw_rows,roles,inputs,code,init_sha,feature_sha,scaler_sha,parameters,expected_steps`。G0 的 `ft=null`，只在确认两组 FT 的原训练顺序、掩码、标签尺度和输入一致后折叠。若不一致立即查源，不能静默将其算成相同单元。
- 禁止对旧 `Data/` 或 `results/` 的封存件做原地改写。使用新目录 `Data/ua3d_repeat_pose/r1/`、`results/ua3d_repeat_pose/r1/`、`logs/ua3d_repeat_pose/r1/`。每个几何记录只计算一次，按键复用。新训练身份使用 `{arm}/{pt}-{ft}-{task}-{fold}`，G0 使用 `G0/{pt}-{task}-{fold}`。

### 7.3 缓存和最小交付接口

每个键缓存 `canonical_id[A]`、`pose_valid[A]`、`psi_J[A,8]`、`psi_I[A,8]`、`psi_A[A,8]`、`valid_frame_count[A]` 和按原因汇总的无效率。这里 A 表示该重复单元的规范原子数。各臂共享前四维和可用掩码，数据集按臂只取所需视图。逐位点的构象数、几何筛除计数、原始来源 SHA 另存诊断文件，不给预测头额外输入。

一个可加载的神经网络包须含完整 BEST、冻结 O 或其可验证引用、任务/折/种子、几何规范、特征列顺序、目标与电子 scaler、PCA 均值/投影/尺度、缺失约定、环境和 SHA。提供 `load_bundle` 和 `predict_features`。后者接受单条或多条对齐且无标签的特征包，返回原单位预测。用封存前训练小批验证离线加载后结果一致。推理不得访问历史 GP、训练样本、训练标签或训练行索引库。

## 8. 执行顺序与停止条件

### 阶段 0　预检与登记

1. 阅读最新 `AGENTS.md`、`CURRENT_PLAN.md` 和用户本次执行指令。确认任务 ID、现有工作树、活跃作业、记录目录、使用资源和时钟。先完成允许的只读预检。由当前 writer 按仓库约定记录本次范围，旧周期授权不自动沿用。执行前先确定必要权限和可用资产，已明确给出的授权无需重复索取。
2. 复算公开表，核对第 3 节资产。生成 `preflight.json`，逐项标为可用、缺失或不匹配。缺服务器资产时继续完成独立于它的代码、合成测试与干运行，列出准确缺件。缺 G0 独有资产时单列该诊断未完成，不能把它变成阻塞神经主线的理由。
3. 填写配置，锁定比较、指标、预算、停止条件及代码 SHA。启动前核对新目录为空或属于当前可恢复任务。不要把后面的示意命令当成授权凭据。

### 阶段 1　一次定向测试与合成干运行

- 几何。理想平移、规则螺旋、第二步扰动、序列反向、独立旋转平移、视图重排、规范原子重排、邻居顺序交换、近共线、零向量、单视图、双视图、全缺失。不变性比较优先在 FP64 上做，理想值误差 ≤ $10^{-8}$。坐标经 FP32 缓存往返另报容差，避开角度门槛边界构造测试。
- 对照。I 对任意一侧视图排列不变，J 对共同排列不变。只改一侧配对时存在合成例让 J 改变且 I 不变。J/I/A 前四维、掩码、样本、有效位点和参数逐项一致。到阶段 2 时，在真实三聚体上再查无恒零、无几何标签串入。
- 数据。构造相同 SMILES 不同原始行、混合三维缺失、非连续原子 ID 重排，以及非连续训练索引。打乱验证和测试的数值后，训练 scaler、PCA、训练特征和初始化摘要不变。无标签 TEST 路径对标签访问主动抛错。
- 神经网络。全缺三维批和混合批均可前向。首步检查新增头列的非零梯度，更新后再检查几何分支。断言阶段切换、优化器无重无漏、真实 LR、Dropout 位置、O 无梯度、门控熵与 ALIGN 输入、尾批、早期并列 BEST、权重保存加载。FP32 初值对照用 `atol=1e-5, rtol=1e-5`。
- G0。训练中心只来自有效训练行。合成小矩阵与原 B 的核逐项对齐，训练/查询转置和掩码正确，无 P 依赖，重复 FT 键不能重复认领。验证对一条查询单独预测或与其他查询同批预测的结果一致。
- 控制器。使用假数据演练哈希损坏、资源锁、抢占、已封存禁止训练、部分完成禁止正式评价、重复 TEST 认领拒绝、断点账本和异常退出。不得拿正式 TEST 做冒烟测试。

### 阶段 2　无标签几何审查与真实输入断言

合成测试通过后，执行真实数据审查。按 `SHA256("pose-r1/" + key)` 升序取前 128 个不同结构做结构级检查，随后对全体键一次性计算，其余阶段只读缓存。先算过的 128 键不重复生成。此处不访问性质标签或历史预测。逐项完成下述断言以及上阶段中涉及真实缓存的核对。

| 项目 | 实施条件 |
|---|---|
| 身份 | 每个有坐标的结构在三份 RU 中的规范映射一一对应。任何错误键、越界、损坏 SHA、非有限值都要定位 |
| 有效覆盖 | 以有 C0 的键为分母，报告全体和各任务的 `has_pose`。同时列全样本覆盖，区分短单元、共线、视图不足 |
| 干预强度 | 对有效键，统计任意有效原子的 J、I 后四维最大绝对差大于 $10^{-6}$ 的比例，报告中位数和四分位数。与 A 同样比较 |
| 成本与偏差 | 报各视图数、主链原子数、不同邻居数、单元尺寸、C0 收敛状态及重复单元切点敏感性，不把无效原子计为零误差 |

建议预登记的可行性门槛为全体有效覆盖至少 80%，各任务至少 60%，有效键中 J 与 I 可区分的至少 50%。这三个数是节省计算的设计阈值，未由论文给定。未达到时本轮几何机制记为“覆盖或干预不足”，不临时增补特征、修改角度阈值或筛掉该类样本。N0、N1、G0 若输入和预算完整可按预登记的独立问题执行。没有 J 的结果不得宣称整轮成功。若三者独立完成，计 420 个 FT、105 个 GP、525 个正式评价单元和 88,125 行预测。

### 阶段 3　训练、冻结、正式评价

建议把状态机固定为 `PREFLIGHT → TEST_CODE → PREPARE → REGISTERED → FITTING → FROZEN → FORMAL_TEST → AUDIT → COMPLETE`。其中 `TEST_CODE` 仅指合成和代码测试。无标签门槛未通过时按第 8 节受限矩阵登记，不能事后修改登记。单元出现可疑状态进入 `BLOCKED`，保留上下文并在当前授权下继续无依赖的工作。

以下是给新控制器的命令接口约定，**需先实现**。假定 Python 环境已按服务器记录激活。测试文件名与 `--plan` 入口应与实际提交一致。实际运行由符合资源限制的唯一 controller 编排，不在多个终端手工并发。`run` 内部依序执行 fit、全局 seal、test、audit，不另外手动重复调用 test。

```bash
python -B -m scripts.repeat_pose_run preflight --plan configs/repeat_pose_r1.json
python -B -m pytest -q -p no:cacheprovider tests/test_repeat_pose_*.py
python -B -m scripts.repeat_pose_run prepare --plan configs/repeat_pose_r1.json
python -B -m scripts.repeat_pose_run register --plan configs/repeat_pose_r1.json
python -B -m scripts.repeat_pose_run run --plan configs/repeat_pose_r1.json
```

1. `preflight` 只读旧资产，写本周期证据。先运行一次合成测试，`prepare` 先做 128 键再做完整覆盖，检查真实输入断言。`register` 按无标签可行性预案锁定完整或受限矩阵及清单，任何修改必须在训练前记入正式修订。硬件契约和工作目录约束先于控制器启动。
2. 按任务、折、PT、FT 组成配对组。组内按固定顺序 `N0,N1,A,I,J,J0,J30` 循环平移，位移取该组完整 UID 的 SHA-256 前 8 个十六进制数转整数模 7。避免硬件时段总与某一臂重合。记录每个任务的设备、顺序、开始结束、退出状态、峰值显存和更新数。G0 独立运行并计入同一封存清单。
3. 每个模型保存 BEST、配置、行身份、缺失掩码、折内变换、环境、代码和训练摘要。全部登记单元拟合、校验完毕后总冻结。冻结进程退出码 0，权重及输入摘要复核后才允许首次正式 TEST。不得一边看某些臂分数一边训练其他臂。
4. 每个冻结单元只认领一次。先写预测与哈希，再由评估端读真值。任何不匹配、非有限、错行、越权读标签、重复认领立即停止受影响的流程。发生中断先查存活 PID、锁和日志。已正式评价或无法排除曾读过测试数据的单元不自动重跑。未完成按未完成报告，保留现场，不能靠重新挑一个种子补齐。
5. 使用新目录的运行账本，训练前后和约每 30 分钟更新资源及进度。预算不足或用户叫停时停止新派发，按仓库规则收尾。禁止自动扩卡、追加训练、偷偷变更候选。按仓库实际留存规则先做产物依赖和独审核对，区分长期保留资格与性能目标。清理不能破坏原 B 或仍需加载的模型。

### 阶段 4　独立审计和移交

独立计算程序从预测行重建成绩，不导入模型评估代码。检查每个任务、折、臂、种子上的原始行、键、SMILES、真值、掩码、顺序、数量、预测哈希和冻结时间。核对同一原始行的真值在不同模型中完全一致。折内反标准化须使用对应训练折的参数。独立复算与主程序的 R²、MAE、RMSE、宏平均最大差应 ≤ $10^{-10}$，超出先核对原始预测保存精度与统计定义。另由执行者以外的审查者核对真实证据，未完成独审时标记待审。

最终至少交付以下文件，均放在本次新结果目录。不得把服务器权重、原数据或私有绝对路径直接发布到公共仓库。

| 文件 | 内容 |
|---|---|
| `preflight.json`、`registration.json`、`frozen.json`、`seal.json` | 参数与资源清单、所有身份、校验和、测试准入时间 |
| `geometry_audit.json`、`coverage.csv` | 有效率、无效原因、可区分比例、几何量分布、刚体与置换检查 |
| `jobs.json`、`budget.json` | 拟合、评价、诊断、恢复、实际更新、峰值资源、时间与退出码 |
| `predictions/`、`folds.csv` | 按原始行对齐的预测和真值、每折 R²、MAE、RMSE、缺失计数及摘要 |
| `cells.csv`、`contrasts.csv`、`summary.json` | 六组逐项均值与五折样本 SD、G0 三组、配对差、稳定性和判定 |
| `bundles/`、`retention.json` | 新模型依赖清单、加载接口、训练小批复现证据、可留存权重或不可加载原因 |
| `report.md`、`independent_review.md` | 结论、负结果、无效范围、论文图表、独审者与未完成项 |

## 9. 评价规则和结果判读

### 9.1 四种判断分别给出

对每个种子组合 $s$、任务 $t$、折 $k$，使用原单位真值与预测。在同一折中计算

$$
R^2_{stk}=1-\frac{\sum_i (y_i-\hat y_i)^2}{\sum_i(y_i-\bar y_{stk})^2},\quad
M_s=\frac17\sum_t\frac15\sum_k R^2_{stk},\quad
\bar M=\frac16\sum_s M_s.
$$

不能将 5 折拼成一个 R²，也不能按各任务行数加权。常数真值折须报警，不能用零或一替代。对每组每项报告 5 折均值及样本 SD，再对 6 个宏平均报告均值、样本 SD、最小、最大和过线数。判定使用未舍入值，汇总表按仓库规范显示三位小数，机器证据保留完整精度并以千分点辅助呈现小差异。

| 结论 | 预登记建议 |
|---|---|
| 用户分数目标 | J 的 $\bar M>0.810$。恰好等于 0.810 不算超过。另列 $M_s>0.810$ 的组数，只有最低值也过线才能写本批 6/6 |
| 重训稳定性 | 固定 FT 时跨 PT 最大样本 SD ≤0.003，固定任一方向另一方向的极差 ≤0.005，任一任务跨六组的极差 ≤0.020 |
| 创新机制 | 主比较 J−I 均值为正，至少 5/6 组为正，每个 PT 下的两 FT 平均差为正。J−A 和 J−N1 也分别报告上述方向条件，三项都通过才建议重点写“两步一致性优于普通几何且有净价值” |
| 实用提升与项目原标准 | 本轮对同期完整神经参照 N1 的建议实用标准为 J−N1 严格大于 0.003，并列方向条件。另列原始 `performance_pass`，要求相对 `F_PD_N1_F0` 至少 +0.010，即至少 0.814675462276949。各配方的留存按仓库正式约定单列 |

这些方向条件用于判断结果是否值得独立复验，不是统计显著性检验。原始 B 是多轮开发后挑出的强参照，不能用 J 相对 B 的差单独归因于读出方式。历史 P 与 N0 还差 O、M 和新头维度。任何历史排名都只能作为开发背景。

### 9.2 论文需要的证据

1. **主表。** 原 P、B、K 作为历史参照，G0 单列三个 PT。N0、N1、A、I、J、J0、J30 全列七任务、宏平均、SD、最差组、过线数、参数量和推理依赖。逐项列仓库 `SOTA_RESULT.md` 的论文数值和对应模型。项目 Egc/Xc 行数与文献表不同，不做同数据 SOTA 声明。
2. **消融表和配对热图。** 每个预定差值报告 6 个宏差、3 个 PT 平均差、7 个任务差、35 个按六组平均的任务折差和 210 个单元胜平负。报告去掉任一任务后的六任务均值差，尤其是 Xc。EPS 和 Nc 共享一批结构，另做同步去掉其中同一折的敏感性检查，两个任务各对余下四折均分。主表始终保留全部行。
3. **波动诊断。** 在每个任务折，用六次预测的均值 $\bar p_i$ 计算 $E=\sum_i(\bar p_i-y_i)^2/S$，用 $V=\sum_i\operatorname{Var}_{s,\mathrm{ddof}=0}(p_{si})/S$ 衡量波动，$S=\sum_i(y_i-\bar y)^2$。核对 $1-\overline{R^2}=E+V$。预测均值只用于误差分解，不作为集成成绩。若均值降低而 V 大幅升高，先归为训练稳定性风险。
4. **几何机制图。** 画同一化学位点的两次变换和两种配对权重，再画 J−I 在主链长度、视图数、MMFF94 是否收敛和局部框架稳定性上的差异。每层必须报结构数。建议用所属完整测试折的 $S$ 归一化误差贡献，避免小分组自己的 R² 不稳定。按对照差预先规定符号，正值代表 J 减少了平方误差。
5. **不确定性。** 补充做 2,000 次配对结构键加权重采样，固定随机种子 20261217。每次给每个唯一键独立抽一个均值为 1 的指数权重，在所有臂、任务、折和训练组合中共享该键的权重。逐折用加权真值均值与加权 SSE/SST 重算 R²，再按原层次等权汇总。报告差值的 2.5% 与 97.5% 分位。该区间只描述固定预测对材料组成的敏感性，不能替代重训或独立外测。若跨零，正文注明方向仍有不确定性。
6. **错误样本。** 按结构键跨训练组合平均，列 EPS、Nc、Xc 中 J−N1 平方误差改善和恶化最大的各 5 例。核对近邻结构、标签范围、缺失和几何质量。不得删掉失败样本或利用这些例子改写本轮参数。

## 10. 什么时候需要第二个实验周期

### 10.1 如果要严格比较神经头和核读出

这组实验只解决架构疑问，首轮不自动执行。G0 与 B 只能检验均值函数。J 与 G0 的原始输入、参数训练和读出都不同。若论文或导师需要同输入证据，另登记以下两臂。

1. 从每个对应的 P 预训练端点得到未见下游标签的三路表示，全部冻结，eval 模式，不使用微调父预测。取门控前的三个 256 维向量，拼接同一折的 $o,m,e$ 和 `hasC0`，共 $768+64+54+1=887$ 维。三路分别仅按可用训练行做逐列标准化和 ±5 截断，缺失 3D 块再置零。后面 119 维沿用原规则。两臂使用同一矩阵的逐字节摘要。
2. Z-NN 使用 `887→256→1`、ReLU、Dropout 0.5、标准化 MSE、原分批，AdamW 1e−3，weight decay 0.02，clip 5，70 轮，余弦重启周期 10、下限 1e−6。保留任务折初始化种子和 FT 随机种子，取最早严格最小验证 RMSE。输入已冻结，不使用 ALIGN 或门控正则。
3. Z-GP 用同一 $X$ 直接预测 $y^*$，不含 P 均值项。两个核为 $x^\top x'/887$ 与 $\exp(-\|x-x'\|^2/(2\times887))$，各自先验 0.46，噪声 0.08，其余求解设置同 G0。该诊断检验特定两种读出在相同固定输入上的差异，无权推广到全部网络。
4. 两个训练随机种子只给 Z-NN。Z-NN 210 个单元，Z-GP 105 个单元，总计 315 个正式评价单元、52,875 行。按 PT 先平均两个 Z-NN 的分数再做差。若两个系统各有胜负，按任务给出差值和代价，不选单项拼一行。

### 10.2 如果要把机制写进小论文

**先做独立于分数的外推检查。** 同一主链可有不同重复单元切点和倍写形式。对无标签结构建立周期等价组，分开检查同一物理三元组重编号后的不变性，与重新切窗、重新封端产生的实际表征差异。短链末端和芳香接缝需单列。对同一坐标的原子重编号必须通过不变性测试。重新构建的不同有限物理链不要求数值相同。

**确认训练稳定性。** 若首轮结果支持主张，另立预注册周期，只运行 J、I、A、N1。建议使用经历史清单确认未用的三个新 PT 根和两个新 FT 种子，P/O 同号，保留原 PT 实现。新编号候选为 PT 342、442、542 和 FT 1042、1043，正式登记时检查是否已用。独立预训练 3 个 P 和 3 个 O，共 $3\times(10,000+3,072)=39,216$ 次更新。新微调 840 个单元，正式预测 141,000 行。不得把原有三根下换 FT 称为全新预训练复验。

**确认材料泛化。** 最强证据来自未参与模型设计的独立材料系列。若没有新增材料，可在独立研究周期先按周期等价图和化学骨架构造跨任务不拆分结构组，再固定五折。各任务保留样本映射、标签方差和可用性的审查。只以结构和计数平衡分组，不根据模型成绩调整。原始 0.810 门槛只用于原始协议。旧材料分组重切只能叫分组泛化敏感性，不能冒充全新外测。

**确认有限链解释。** 有额外预算时，用无标签、事先按主链长度与柔性分层的样本，独立生成三聚体和五聚体，在相同封端、构象数、力场收敛规则下比较中央三个单元的位姿统计。先报告共同覆盖、收敛与构象变异，再谈分数。不能把原七聚体的裁剪结果用作独立弛豫证据。以上确认实验不在首轮预算中，也不通过旧 TEST 修改首轮模型。

## 11. 结果出来后怎么决策

| 可能结果 | 可以写的结论 | 后续动作 |
|---|---|---|
| J 超过 0.810，且 J−I、J−A、J−N1 都有稳定正向 | 在共享开发评价上，连续步进一致性提供了超出普通几何和单侧分布的信号 | 将方法冻结，按 10.2 做独立确认。实用阈值若没达到，明确增幅有限 |
| J 超过 0.810，但不优于 I | 神经替代方案达到应用分数。未证明同构象配对有效 | 保留神经架构的独立结果，放弃以配对机制为核心的正面结论 |
| J 优于 I 却不优于 A | 构象配对可能有用，特殊变换公式的价值未证实 | 论文须给出 A。不能将普通几何收益写成新机制 |
| J 优于 I、A，却未超过 N1 | 加入几何分支的总体代价抵消了局部优势 | 不建议把 J 当成新的性能基模。检查覆盖、梯度和波动 |
| J 低于 0.810，但几何差值稳定 | 可报告受控实验观察，直接神经替代尚未达标 | 保留历史 B 作为可用参照。先做同输入读出诊断，无权将 B 的分数标给 J |
| 只有某一任务或极少数结构驱动增益 | 明确写出适用范围与异常样本依赖 | 独立验证该材料类别或性质。禁止删任务、重调权重或回填最优种子 |
| 机制与分数均不支持 | 本轮假设未获支持 | 如实归档，按诊断定位几何质量或神经读出问题，结束该版本 |

建议论文图 1 表示同一化学位点跨三个单元的映射，图 2 展示真实配对与独立重组的差别，表 1 给完整模型，表 2 给配对消融，图 3 给误差与稳定性。不能把参数微调、取消 GP、使用多构象分别包装为三个创新点。真正值得投稿的证据是一个清楚的机制在多个严格对照下成立，并且在新来源上可复现。

## 附录 A　可独立运行的 NumPy 算例

这是公式和配对的最小参考实现。只依赖 NumPy，用人工刚体变换检验数学方向。正式实现另需真实的原子映射、容差处理、缓存和位点归约。可将本段复制为单独测试，或在 Python 中直接执行。

```python
import numpy as np

def frame(x):
    p, j, k = np.asarray(x, dtype=np.float64)
    a, b = j - p, k - p
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    v = np.cross(a, b)
    nv = np.linalg.norm(v)
    if min(na, nb) < 1e-6 or nv / (na * nb) < 0.2:
        raise ValueError("invalid local frame")
    e1, e3 = a / na, v / nv
    return np.column_stack((e1, np.cross(e3, e1), e3)), p

def relative(center, other):
    F, p = center
    G, q = other
    return F.T @ G, F.T @ (q - p)

def pair(L, U, ordinary=False):
    R, t = L
    S, u = U
    nt, nu = np.linalg.norm(t), np.linalg.norm(u)
    if min(nt, nu) < 1e-6:
        raise ValueError("zero step")
    if ordinary:
        a = (3.0 - np.trace(R.T @ S)) / 4
        b = (1.0 + (t @ u) / (nt * nu)) / 2
    else:
        a = (3.0 - np.trace(R @ S)) / 4
        x, y = t + R @ u, u + S @ t
        b = (x @ x + y @ y) / (4 * (t @ t + u @ u))
    q = np.array([a, b, a*a, b*b])
    assert np.isfinite(q).all() and q.min() >= -1e-8 and q.max() <= 1 + 1e-8
    return np.clip(q, 0.0, 1.0)

def aggregate(left, right, mode):
    n = len(left)
    assert n == len(right) and n >= 2 and mode in ("J", "I", "A")
    one = []
    for R, t in list(left) + list(right):
        r = np.linalg.norm(t)
        ell, u = r / (1 + r), (3.0 - np.trace(R)) / 4
        one.append([ell, u, ell*ell, u*u])
    pairs = np.array([[pair(L, U, mode == "A") for U in right] for L in left])
    ids = np.arange(n)
    joint = pairs.mean(axis=(0, 1)) if mode == "I" else pairs[ids, ids].mean(axis=0)
    return np.r_[np.mean(one, axis=0), joint]

def rot(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]])

def ideal(theta, t):
    S = rot(theta)
    return (S.T, -S.T @ t), (S, t)

triad = np.array([[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]])
t = np.array([1.0, 0.25, 2.0])
left, right = [], []
for z, angle in enumerate([0.0, np.pi / 3, -np.pi / 2]):
    L, U = ideal(angle, t)
    assert np.max(np.abs(pair(L, U))) < 1e-12
    frames = [triad @ R.T + p for R, p in [L, (np.eye(3), np.zeros(3)), U]]
    Q = rot(0.29 + z) @ np.array([[1., 0., 0.], [0., 0., -1.], [0., 1., 0.]])
    a, b, c = [frame(x @ Q.T + np.array([z, 5., -1.])) for x in frames]
    l, u = relative(b, a), relative(b, c)
    for actual, expect in [(l, L), (u, U)]:
        for x, y in zip(actual, expect):
            np.testing.assert_allclose(x, y, atol=1e-12, rtol=0)
    left.append(l)
    right.append(u)

j = aggregate(left, right, "J")
i = aggregate(left, right, "I")
assert np.max(np.abs(j[4:])) < 1e-12 and i[4] > 0.1
np.testing.assert_allclose(j[:4], i[:4], atol=1e-12)
swapped = right[1:] + right[:1]
np.testing.assert_allclose(aggregate(left, swapped, "I"), i, atol=1e-12)
assert aggregate(left, swapped, "J")[4] > 0.1
for mode in ("A", "I", "J"):
    ref = aggregate(left, right, mode)
    np.testing.assert_allclose(aggregate(right, left, mode), ref, atol=1e-12)
    np.testing.assert_allclose(aggregate(left[::-1], right[::-1], mode), ref, atol=1e-12)
assert aggregate(left, right, "A")[4] > 0.1
print("PASS", np.round(j[4:], 6), np.round(i[4:], 6))
```

**本文编写时已实跑的合成结果**　J 的四个配对统计为 `[0, 0, 0, 0]`，I 为 `[0.374003, 0.039247, 0.262892, 0.002895]`。另用固定随机种子 20261217 做了 100 组双视图和三视图人工局部坐标测试。独立刚体变换、左右交换和共同反排序出现的最大绝对差约为 6.66×10⁻¹⁶。零向量和共线样例均触发退化保护。这些是 NumPy 参考几何的检查，尚未覆盖实际训练代码与真实数据。

此例中每个构象的前后步进都规则，但三个构象的旋转幅度不同。普通端点角可以变化，J 的两项偏差仍为零。单独重排右侧会破坏 J，不改变 I。这说明特征算子在一个可构造的非平凡情形下可区分，尚未说明真实数据具有可用信号。

## 附录 B　给 Codex 的交接文字

> 请将本 Markdown 作为 UA3D-REPEAT-POSE/r1 的下一阶段科学方案。先读取仓库最新规则、当前计划和实际服务器状态，核对我本次指令给出的授权范围、资源和时间。保护原 BASE、全部历史注册、封存件及现有工作树改动。先复算历史表和核查资产，再按第 7 节实现第 3–6 节的直接神经网络、几何缓存和对照。用附录 A 作数值参考，并补齐第 8 节的定向测试。生成所需的新登记和成本账本。
>
> 主候选固定 J，机制主对照 I，完整神经参照 N1。新模型不允许使用监督父预测、历史预测、GP 或残差。G0 只用于评估旧方案中的均值路径。不得新增 PT、量子单点、构象搜索、PH 或表面计算。锁定所有标签无关的几何门槛并报告实际覆盖。依照当前执行权限完成所有已授权步骤，不因早期验证分数改变实验或停止某个候选。
>
> 训练和正式评价按第 8 节完成总冻结、排他评价与独立复核。按第 9 节给出四类判断及完整负结果。明确哪些是公开归档，哪些是本轮新跑。若没有服务器资产，完成可做的实现、合成验证和缺件清单，不伪造正式分数。第 10 节单独核算，不在首轮末尾自动扩项。不得自动更换 BASE 或发布权重。

## 附录 C　论文和证据索引

### 公开文献

下列链接用于核对方法来源，具体公式、网络宽度、阈值和首轮比较均为本文研究设计。

| 编号 | 文献 | 支持的判断及适用范围 |
|---|---|---|
| L1 | Rasmussen & Williams, [Gaussian Processes for Machine Learning, Chapter 2, 第 2.7 节](https://gaussianprocess.org/gpml/chapters/RW2.pdf)，2006 | 固定均值函数可以通过拟合差值处理。不能为在相同训练行拟合均值的两阶段系统提供无偏保证 |
| L2 | Griffiths et al., [GAUCHE: A Library for Gaussian Processes in Chemistry](https://proceedings.neurips.cc/paper_files/paper/2023/hash/f2b1b2e974fa5ea622dd87f22815f423-Abstract-Conference.html)，NeurIPS 2023 | 分子指纹、图和其他结构的化学核有实际应用。不能预言本项目核与神经读出的胜负 |
| L3 | Srivastava et al., [Dropout: A Simple Way to Prevent Neural Networks from Overfitting](https://jmlr.org/papers/v15/srivastava14a.html)，JMLR 2014 | 随机失活的正则化依据。具体 0.5 来自本项目经验 |
| L4 | Li et al., [When Do Quantum Mechanical Descriptors Help Graph Neural Networks to Predict Chemical Properties?](https://doi.org/10.1021/jacs.4c04670)，JACS 2024 | 小样本条件下 QM 描述符可有帮助，依赖目标相关性和计算质量。支持直接输入及去电子消融 |
| L5 | Sugeta & Miyazawa, [General method for calculating helical parameters of polymer chains](https://doi.org/10.1002/bip.1967.360050708)，Biopolymers 1967 | 规则链每重复单元的旋转和平移提供物理动机。本文的局部偏差由此另行构造 |
| L6 | Du et al., [SE(3) Equivariant Graph Neural Networks with Complete Local Frames](https://proceedings.mlr.press/v162/du22e.html)，ICML 2022 | 局部正交基和几何投影的依据。本文只采用不变标量，未复刻全套等变网络 |
| L7 | Wang et al., [PolyConf](https://proceedings.mlr.press/v267/wang25ah.html)，ICML 2025 | 聚合物局部构象和重复单元取向可以分层处理。其任务是生成 |
| L8 | Wang et al., [A Conformation-Centric Generative Foundation Model for Linear Polymer Modeling and Design](https://arxiv.org/abs/2510.16023v2)，预印本 v2，2026 | PolyConFM 已通过生成预训练学习局部构象及其取向。本文小样本读出问题须与其区分 |
| L9 | [Symmetry-Preserving Conformer Ensemble Networks for Molecular Representation Learning](https://proceedings.neurips.cc/paper_files/paper/2025/hash/62891522c00cf7323cbacb500e6cfc8d-Abstract-Conference.html)，NeurIPS 2025 | 多构象应考虑各自的刚体变换和集合置换对称性 |
| L10 | [FACET: A Fragment-Aware Conformer Ensemble Transformer](https://proceedings.iclr.cc/paper_files/paper/2026/hash/74a43cca51015f8fbf91f0154f13bfa1-Abstract-Conference.html)，ICLR 2026 | 已有片段与多构象融合方法，不能把两类输入的简单融合当作贡献 |
| L11 | [Polymer Informatics at Scale with Multitask Graph Neural Networks](https://doi.org/10.1021/acs.chemmater.2c02991)，Chemistry of Materials 2023 | 周期图、切点平移和重复单元倍写的等价性问题 |
| L12 | Zhu et al., [Learning Over Molecular Conformer Ensembles: Datasets and Benchmarks](https://proceedings.iclr.cc/paper_files/paper/2024/hash/7eb6233e02f7d9efbb84acd839a996fb-Abstract-Conference.html)，ICLR 2024 | 支持保留多构象基准与简单聚合对照，数据和目标不同 |

### 仓库证据

- [五轮结果和历史判定](https://github.com/emt11/Uni-Poly-Plus/blob/eec116bd7998ce423935c5bc00ec4484648b1cde/docs/research/2026-12-17/README.md) · [逐折指标](https://github.com/emt11/Uni-Poly-Plus/blob/eec116bd7998ce423935c5bc00ec4484648b1cde/docs/research/2026-12-17/folds.csv) · [清单](https://github.com/emt11/Uni-Poly-Plus/blob/eec116bd7998ce423935c5bc00ec4484648b1cde/docs/research/2026-12-17/manifest.json)
- [P5 对照与误差分解](https://github.com/emt11/Uni-Poly-Plus/blob/eec116bd7998ce423935c5bc00ec4484648b1cde/MODEL_OPTIMIZATION_PLAN.md#L45-L65) · [直接神经头旧提案](https://github.com/emt11/Uni-Poly-Plus/blob/eec116bd7998ce423935c5bc00ec4484648b1cde/MODEL_OPTIMIZATION_PLAN.md#L251-L265) · [相邻扭转旧提案](https://github.com/emt11/Uni-Poly-Plus/blob/eec116bd7998ce423935c5bc00ec4484648b1cde/MODEL_OPTIMIZATION_PLAN.md#L303-L307)
- [B 的训练目标与推理](https://github.com/emt11/Uni-Poly-Plus/blob/eec116bd7998ce423935c5bc00ec4484648b1cde/scripts/contactph_model.py#L147-L204) · [B 的交互核](https://github.com/emt11/Uni-Poly-Plus/blob/eec116bd7998ce423935c5bc00ec4484648b1cde/scripts/contactph_kernel.py#L46-L83) · [原生神经头](https://github.com/emt11/Uni-Poly-Plus/blob/eec116bd7998ce423935c5bc00ec4484648b1cde/src/modules/ua3m_paperfuse.py#L103-L121)
- [电子描述符](https://github.com/emt11/Uni-Poly-Plus/blob/eec116bd7998ce423935c5bc00ec4484648b1cde/scripts/chainmap_physics.py#L134-L178) · [构象生成与对齐](https://github.com/emt11/Uni-Poly-Plus/blob/eec116bd7998ce423935c5bc00ec4484648b1cde/scripts/chainmap_features.py#L52-L126) · [覆盖率与收敛](https://github.com/emt11/Uni-Poly-Plus/blob/eec116bd7998ce423935c5bc00ec4484648b1cde/CURRENT_PLAN.md#L322-L335) · [接缝二面角审查](https://github.com/emt11/Uni-Poly-Plus/blob/eec116bd7998ce423935c5bc00ec4484648b1cde/PROJECT_HISTORY.md#L122)
- [正式评价、授权与留存约定](https://github.com/emt11/Uni-Poly-Plus/blob/eec116bd7998ce423935c5bc00ec4484648b1cde/AGENTS.md) · [论文参照数值](https://github.com/emt11/Uni-Poly-Plus/blob/eec116bd7998ce423935c5bc00ec4484648b1cde/SOTA_RESULT.md)


## UA3D-REPEAT-POSE/r1 执行登记（2026-12-17 UTC）

用户本轮授权第 3–9 节实施、合成验证、缓存、训练、总冻结、排他正式评价和复核。Sol 为本轮 writer，基于 dev eec116b 工作树增量实施，保留已有改动与所有旧周期资产。08:51:04 UTC 开始预检，未规定绝对截止或 GPU 小时上限，按第 6、8 节固定工作量累计，失败和中断计入，不沿用旧时钟。第 10 节单列，禁止自动启动、更换 BASE、发布。仅物理 2、3，UUID 见 [配置](configs/repeat_pose_r1.json)，每卡初始 1、跨工作树合计至多 4，按实时资源降并发。单 controller 在 Uni-Poly 独立窗口，CPU 单线程，loader 0。按第 8 节所列命令顺序各一次，pytest 只运行本轮定向文件，缺陷修复另记。锁定 80% / 60% / 50% 无标签门槛及 1e-6 差异阈值。J 对 I 判主机制和留存，J 对 N1 判实用增量。保护对照、审计与推理依赖。见 results/ua3d_repeat_pose/r1/ 的 preflight、registration、jobs、budget、status 和 logs/ua3d_repeat_pose/r1/。状态以真实退出和产物为准，独审另记。

r1-map1 工程修订。首次 prepare 于 08:59:27 UTC exit 1。键 419da9cf… 的显式氘导致规范重原子编号不连续，改为按重原子 ID 计算后原位映回完整图，氘不作为位姿锚点。保留旧源码、日志和已有 580 个键，核 SHA 后继续，几何公式、门槛、矩阵与时钟不变。原 CPU suite exit 0，含非连续 ID；用该键的真实断言核对修复。register 的 CPU 折内变换单列 contexts 步骤。

r1-views2 证据更正。map1 已生成所有键，汇总行数断言于 09:01:33 UTC exit 1。第 3.2 节按行的预期计数有误。唯一双视图键 fc4d1e7f389082507d1f06b2c2f97f18331dce9e0a62f0c4470e3b5d2952c2e0 仅在 Egc 原始行 1420 出现一次，slot1 TIMEOUT、slot2 valid。逐任务核对 features.keys、rows.json、原始行与历史 geometry 回执，正确计数为三视图 5859、双视图 1、无 3D 15。仅修正计数断言且增加精确身份检查，复用 3654 个键，保留原 coverage 与源码于 repairs/views2。未改输入或科学门槛。

09:06 UTC。preflight 通过，定向 suite 6 passed（exit 0），FP64 最大差 4.44e-16，FP32 往返 5.97e-10。views2 汇总 exit 0，3638/3646 有效，最低 Egb 549/554，J/I 可区分 3636/3638，完整矩阵。python -B -m scripts.repeat_pose_register 单线程上下文步骤 exit 0，105 份初始化对照最大差 0。模型 12123954 参数，合成序列化 48573187 字节，按 51 MB/份预计神经 BEST 最多约 75 GB。控制器从每卡 1 路开始，已有 worker 上下文可核、启动至少 12 秒、利用率 ≤95%、余量 ≥14 GiB 且温度 <80°C、主机资源允许时逐次加至最多 4，外部占用时等待。详见 admission、resources、inspection.jsonl。正式预测先全量写完再调用 score 与 audit。CPU 阶段均在不可见 GPU 的 MTS 环境执行。

r1-slot3 工程修订。09:06:50 UTC 首次控制器 exit 1，传给 gpu_slots.reserve 的拟合阶段名应为 ft。未取得锁、未派发，0 次模型尝试。原登记 7715ddfa…、源码包、状态和账本保存在 repairs/slot3，旧运行日志为 run.log。仅修正锁阶段映射及累计收据归档，重新 register 后核实除代码摘要外单元逐项相同，再 run。保持原时钟。

r1-gp4 工程修订。slot3 重新登记 7fb00f79… 与原 1575 项身份、顺序、预算一致。首个 G0/42-eea-0 在已完成求解和写件后，用 torch.testing.assert_close 核对字符串 unit 触发 TypeError，worker exit 1，controller 09:11:52 UTC exit 1，现场在 repairs/gp4。15 份神经 BEST 完成，10500 步。仅将字符串单独按相等核对，数值仍要求精确回读；账本累加原故障进程及复核，原登记不改，补充代码变更摘要。CPU 只读训练行复核 exit 0，原件 SHA ff44ba1e…，方程偏差 2.56e-8，目标与梯度偏差均 <1e-6，无重拟合，原故障 GPU 峰值未知。复核进程作为该单元最终收据，真实拟合原 exit 1 保存在 jobs.failed_processes 与原账本，预算仍计 1 次 GP。复用已核实 16 件，正式评价 0。用户已明确授权正式评价后 1 个只读子代理独审，共用预算，不用 GPU、不训练、不重测。
