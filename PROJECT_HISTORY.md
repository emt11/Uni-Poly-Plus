# Uni-Poly 项目实验历史

更新于 2026-12-17 UTC。指标显示三位小数，历史排序、差值与门槛沿用各轮未舍入结果。

> **证据状态。** 2026-12-15 清理了此前的运行目录。早期条目的路径与留存说明反映当时状态。原 BASE 仍只有数值归档。此后五轮的[公开折表与复核说明](docs/research/2026-12-17/README.md)可随 Git 查阅，逐样本原件留在实验服务器。

## 1. 当前模型基线

**F_PD_N1_F0** 由用户于 2026-10-28 指定，来源为 `UA3D-BASE-OPT-20261026-01/r6/F_PD_N1_F0`。七任务五折正式 macro R² 为 `0.804675462276949`，展示为 **0.805**。历史独立审查为 PENDING。原 35 个 BEST 和原预测文件目前缺失，逐折完整精度留在本节归档。默认新比较按未舍入 ΔBASE ≥ 0.010 判定，绝对分数线为 `0.814675462276949`。 [基线实现与训练协议](PIPELINE.md)

| 身份 | 正式 macro R² | 适用范围 |
|---|---:|---|
| 当前指定 F_PD_N1_F0 | 0.805 | 原 r6 七任务 `paper5_outer`，FT seed=42+fold，五折样本标准差。 |
| 历史 r4 FULL/BASE | 0.795 | 未舍入 `0.795244745287872`，沿用旧周期的预登记比较。 |
| 2026-11-25 F_PD_N1_F0 重训 | 0.794 | 未舍入 `0.7938259581825455`，组合周期实测 reference。[重训正式结果](results/ua3d_base_retrain_20261125/r1/results.json) |

### F_PD_N1_F0 七任务论文数值对照

项目列按每任务五折的 R² 均值与样本标准差列出。ADD256 全部折固定 FT seed 42。论文七任务最佳配置包络为 0.810，Egb、Egc 取 Periodic-TDL (+Chem, +RC)，其余取 Periodic-TDL。项目数据、折与统计协议的等价性未建立，表中为数值对照。 [论文参考](SOTA_RESULT.md) · [ADD256 逐折和论文报告](results/ua3d_optimization_20261124/26/r1/report.md)

| 任务 | 指定 BASE | ADD256 | 论文最佳 | BASE−论文 | ADD256−论文 |
|---|---:|---:|---:|---:|---:|
| Eea | 0.930±0.018 | 0.919±0.017 | 0.934±0.013 | −0.004 | −0.015 |
| Egb | 0.921±0.015 | 0.918±0.013 | 0.923±0.009 | −0.002 | −0.005 |
| Egc | 0.914±0.013 | 0.910±0.014 | 0.911±0.008 | +0.003 | −0.001 |
| Ei | 0.821±0.040 | 0.815±0.030 | 0.839±0.018 | −0.018 | −0.024 |
| EPS | 0.776±0.068 | 0.769±0.061 | 0.787±0.033 | −0.011 | −0.018 |
| Nc | 0.831±0.057 | 0.847±0.043 | 0.856±0.032 | −0.025 | −0.009 |
| Xc | 0.440±0.143 | 0.433±0.091 | 0.423±0.102 | +0.017 | +0.010 |

<details>
<summary>指定 BASE 的完整精度五折归档（sota.BASE_ORIGINAL）</summary>

```json
{"sota":{"BASE_ORIGINAL":{"eea":{"project":{"folds":[0.9042462676091063,0.936522089722451,0.9461348217978401,0.9420014155542406,0.9189396799195242],"mean":0.9295688549206325,"std":0.017546795192059674},"base":{"folds":[0.9042462676091063,0.936522089722451,0.9461348217978401,0.9420014155542406,0.9189396799195242],"mean":0.9295688549206325,"std":0.017546795192059674},"delta":-0.004431145079367593},"egb":{"project":{"folds":[0.9344724655190414,0.8962762606909007,0.9295219329466198,0.9266852682771768,0.9168286644428185],"mean":0.9207569183753115,"std":0.01512300256286361},"base":{"folds":[0.9344724655190414,0.8962762606909007,0.9295219329466198,0.9266852682771768,0.9168286644428185],"mean":0.9207569183753115,"std":0.01512300256286361},"delta":-0.0022430816246885588},"egc":{"project":{"folds":[0.894251062769743,0.9226138291508453,0.9216657911459155,0.9080928795335959,0.9240709656189622],"mean":0.9141389056438124,"std":0.012837492697864484},"base":{"folds":[0.894251062769743,0.9226138291508453,0.9216657911459155,0.9080928795335959,0.9240709656189622],"mean":0.9141389056438124,"std":0.012837492697864484},"delta":0.003138905643812362},"ei":{"project":{"folds":[0.8154527928121775,0.7881013579288078,0.7788210062438925,0.8717048225688533,0.8527999901119295],"mean":0.8213759939331322,"std":0.04022956381089582},"base":{"folds":[0.8154527928121775,0.7881013579288078,0.7788210062438925,0.8717048225688533,0.8527999901119295],"mean":0.8213759939331322,"std":0.04022956381089582},"delta":-0.01762400606686776},"eps":{"project":{"folds":[0.7500065364473627,0.8534280199002735,0.6745190824049889,0.7852747286165359,0.8161740260783943],"mean":0.775880478689511,"std":0.06831734147455618},"base":{"folds":[0.7500065364473627,0.8534280199002735,0.6745190824049889,0.7852747286165359,0.8161740260783943],"mean":0.775880478689511,"std":0.06831734147455618},"delta":-0.011119521310488989},"nc":{"project":{"folds":[0.8192336274766476,0.9143316193548923,0.8223237570269492,0.7557382671352346,0.845256778552259],"mean":0.8313768099091966,"std":0.057063030367198966},"base":{"folds":[0.8192336274766476,0.9143316193548923,0.8223237570269492,0.7557382671352346,0.845256778552259],"mean":0.8313768099091966,"std":0.057063030367198966},"delta":-0.024623190090803382},"xc":{"project":{"folds":[0.4975306697687487,0.37308740370305815,0.46865083461754664,0.23778406631488924,0.621098397930996],"mean":0.4396302744670478,"std":0.14343567714831815},"base":{"folds":[0.4975306697687487,0.37308740370305815,0.46865083461754664,0.23778406631488924,0.621098397930996],"mean":0.4396302744670478,"std":0.14343567714831815},"delta":0.01663027446704779}}}}
```

</details>

## 2. ADD256 的正式证据

| 周期与来源 | 正式 macro R² | 结论 |
|---|---:|---|
| 第 26 项 `UA3D-OPT-26-20261124/r1` | **0.802** | 原 ADD256 为 `0.8017645370646351`，较 WIDE512 +0.005、同宽 DOT256 +0.011，较指定 BASE −0.003。原项目目标与性能线均未达，原独审 PENDING。[正式结果](results/ua3d_optimization_20261124/26/r1/results.json) |
| `UA3D-OLDG2-20261207/r1`，固定第 26 项原 10K 权重和原折内头 | **0.802** | 35 折、5,875 行与第 26 项逐位一致，未舍入 macro 完全相同。35 折 FT、56,000 次更新、35 折正式 TEST，新增 PT 为零，controller 与审计 exit 0，独审 PASS。[正式结果](results/ua3d_oldg2_20261207/r1/results.json) · [独审](results/ua3d_oldg2_20261207/r1/result_review.json) |
| `UA3D-ADD256-PT20K-20261207/r1`，四卡从步零新训 | 0.784 / 0.793 / 0.788 / 0.789 | 5K、10K、15K、20K 各端点完成 35 折 FT 与 TEST，独审 PASS。原 10K 与本轮 10K 的训练记录在第 125 步首次观测到差异，本轮延至 20K 仍低于原端点。[正式结果](results/ua3d_add256_pt20k_20261207/r1/results.json) · [独审](results/ua3d_add256_pt20k_20261207/r1/result_review.json) |
| `UA3D-ADD256-GPU2-20261207/r1`，GPU2 从步零新训两次 | 0.789 / 0.789 | 两条 10K 轨迹各完成 35 折，35 对 BEST 与 5,875 行预测逐位一致。独审 PASS，项目性能未通过。[正式结果](results/ua3d_add256_gpu2_20261207/r1/results.json) · [独审](results/ua3d_add256_gpu2_20261207/r1/result_review.json) |
| `UA3D-ADD256-20261206/r1`，迁移两项 PT 改动 | 0.786 / 0.784 | FRAGMENT 和 WINDOW1008 相对原 ADD256 分别为 −0.015、−0.017。两条 PT、70 折 FT、70 折正式 TEST，独审 PASS。[正式结果](results/ua3d_add256_20261206/r1/results.json) · [独审](results/ua3d_add256_20261206/r1/result_review.json) |
| `UA3D-ADD256-SCRATCH-20261208/r1-gpu2`，GPU2 从步零串行执行四个逻辑副本 | 0.790 | 未舍入 `0.7898629562188523`。较前次 GPU2 新训 +0.001，较第 26 项 −0.012，未达 0.800 接近线或 0.802 目标。10K PT、35 折 FT 和 TEST 均完整，单次终局 CPU 审计 exit 0，独审 PENDING。[正式结果](results/ua3d_add256_scratch_20261208/r1-gpu2/results.json) · [报告](results/ua3d_add256_scratch_20261208/r1-gpu2/report.md) |

- **复现依赖。** 原 10K 端点、35 个原头、35 个原 BEST 和 35 份原预测均可定位。OLD 的逐位一致结论可从留存结果和独审回执复核，OLD 的原始逐折预测当前路径已缺失。 [PT 冻结](results/ua3d_optimization_20261124/26/r1/pt_frozen.json) · [折内冻结](results/ua3d_optimization_20261124/26/r1/frozen.json) · [作业账本](results/ua3d_optimization_20261124/26/r1/jobs.json)
- **解释边界。** OLD 较 GPU2 A 共提升 +0.013，全量差值有 21/35 折同时涉及下游设备变化。固定原端点和折头已复现同一共享开发 TEST 成绩。已评价的新端点均低于原端点，跨 PT 稳定性尚未证实。 [分设备配对](results/ua3d_oldg2_20261207/r1/report.md)
- **验收口径。** 固定原端点时已复现三位小数 0.802，未舍入原值距离严格 0.802 差 `0.0002354629353649`。GPU2 串行四逻辑副本的从零实验距 0.802 为 0.012，PT 记录在第 125 步首次偏离原轨迹。相对原第 26 项，EPS、Nc、Ei 分别为 −0.040、−0.027、−0.015。 [从零实验结项](CURRENT_PLAN.md#正式结果与收尾) · [PT 封存](results/ua3d_add256_scratch_20261208/r1-gpu2/pt_frozen.json)

## 28 项 BASE 优化结项

`UA3D-OPTIMIZATION-20261124/r2` 于 2026-12-05 结项。81 组估计共 2,835 次正式 TEST、475,875 行正式预测，队列、最终 CPU 审计和汇总退出码为 0。重启、中断、累计消耗和留存按分项账本复核。全部主候选低于历史指定 BASE，原周期的 `target_met=false`、`performance_pass=false`，独立审查均为 PENDING。 [结项汇总](results/ua3d_optimization_20261124/closeout/results.json) · [资源与结项报告](results/ua3d_optimization_20261124/closeout/report.md)

### 28 项预登记主比较

Δ 为候选减同期主对照。未舍入 Δ > 0.003 的主比较共 8 项。 [完整精度配对](results/ua3d_optimization_20261124/closeout/positive_formal_test_pairs.csv)

| 项 | 改动 | 主对照 macro R² | 主候选 macro R² | Δmacro R² | 达线 |
|---|---|---|---|---:|---|
| [01](results/ua3d_path_degree_20261124/r1/results.json) | 按局部邻居数修正三、四跳注意力偏置 | C 0.798 | DEGREE 0.795 | −0.003 | 否 |
| [02](results/ua3d_optimization_20261124/02/r1/results.json) | 用原子、键及局部化学序列编码替代路径哈希 | C 0.798 | COMPOSE 0.787 | −0.011 | 否 |
| [03](results/ua3d_optimization_20261124/03/r1/results.json) | 在片段层加入跨片段消息 | BASE 0.793 | FRAG_MSG 0.788 | −0.005 | 否 |
| [04](results/ua3d_optimization_20261124/04/r1/results.json) | 2D 池化加入原子状态的标准差 | BASE 0.793 | MEAN_STD 0.785 | −0.007 | 否 |
| [05](results/ua3d_optimization_20261124/05/r1/results.json) | 中央重复单元的周期 Morgan 计数 | DUMMY_BITS 0.793 | PERIODIC_COUNT 0.794 | +0.001 | 否 |
| [06](results/ua3d_optimization_20261124/06/r1/results.json) | 池化前匹配中央原子的 2D 和 3D 表示 | BASE 0.793 | MATCH 0.795 | +0.003 | 否 |
| [07](results/ua3d_optimization_20261124/07/r1/results.json) | 按八组通道学习模态权重 | SCALAR 0.793 | GROUP_FULL 0.784 | −0.009 | 否 |
| [08](results/ua3d_optimization_20261124/08/r1/results.json) | 3D 物理键加入显式化学属性 | BASE 0.793 | BOND_CHEM 0.792 | −0.001 | 否 |
| [09](results/ua3d_optimization_20261124/09/r1/results.json) | 学习同一构象集合中各构象的权重 | UNIFORM 0.789 | ATTEND 0.795 | +0.006 | 是 |
| [10](results/ua3d_optimization_20261124/10/r1/results.json) | 在固定 3D 线图加方向等变残差 | BASE 0.793 | VECTOR 0.790 | −0.003 | 否 |
| [11](results/ua3d_optimization_20261124/11/r1/results.json) | 四跳路径与局部方向形变的四格析因 | A 0.793 | CR 0.789 | −0.004 | 否 |
| [12](results/ua3d_optimization_20261124/12/r1/results.json) | 下游固定四跳，改变预训练的路径跳数 | 2H_PT 0.792 | 4H_PT 0.791 | −0.001 | 否 |
| [13](results/ua3d_optimization_20261124/13/r1/results.json) | 通过双视图原子映射学习重复单元换切点一致性 | SAME 0.789 | RECUT 0.786 | −0.003 | 否 |
| [14](results/ua3d_optimization_20261124/14/r1/results.json) | 遮蔽预算相同的连通片段遮蔽 | IID 0.777 | FRAGMENT 0.784 | +0.007 | 是 |
| [15](results/ua3d_optimization_20261124/15/r1/results.json) | 遮蔽物理键类别改为条件分解预测 | JOINT256 0.777 | FACT128 0.790 | +0.012 | 是 |
| [16](results/ua3d_optimization_20261124/16/r1/results.json) | 从原有加噪表示恢复干净的键长与夹角 | ZERO 0.777 | RESTORE 0.789 | +0.011 | 是 |
| [17](results/ua3d_optimization_20261124/17/r1/results.json) | 将 ALIGN 负例池从一个微批扩大至完整更新窗 | MICRO168 0.777 | WINDOW1008 0.787 | +0.009 | 是 |
| [18](results/ua3d_optimization_20261124/18/r1/results.json) | 2D 分支预测原 Morgan 指纹 | STANDARD 0.790 | FP_AUX 0.791 | +0.001 | 否 |
| [19](results/ua3d_optimization_20261124/19/r1/results.json) | 固定展示数的结构频率加权有放回采样 | UNIFORM 0.783 | WEIGHTED 0.793 | +0.011 | 是 |
| [20](results/ua3d_optimization_20261124/20/r1/results.json) | 按深度分配两条原生分支的 joint 学习率 | BASE_UNIFORM 0.793 | DEPTH 0.795 | +0.002 | 否 |
| [21](results/ua3d_optimization_20261124/21/r1/results.json) | 原生注意力 Q、V 的 rank-8 微调 | FULL 0.793 | QV8 0.781 | −0.012 | 否 |
| [22](results/ua3d_optimization_20261124/22/r1/results.json) | 保持平均强度，令 FT ALIGN 权重余弦衰减 | CONST 0.793 | COSINE 0.785 | −0.008 | 否 |
| [23](results/ua3d_optimization_20261124/23/r1/results.json) | 相同零点曲率的伪 Huber 回归 | MSE 0.793 | PSEUDO_HUBER 0.790 | −0.003 | 否 |
| [24](results/ua3d_optimization_20261124/24/r1/results.json) | 在同一条 FT 轨迹上比较 RAW 与 EMA | RAW 0.793 | EMA 0.790 | −0.003 | 否 |
| [25](results/ua3d_optimization_20261124/25/r1/results.json) | 以完整输入教师监督被遮蔽 3D 的学生 | FULL 0.793 | DISTILL 0.788 | −0.004 | 否 |
| [26](results/ua3d_optimization_20261124/26/r1/results.json) | 六层宽度 256 的点积、加性与宽模型对照 | WIDE512 0.796 | ADD256 0.802 | +0.005 | 是 |
| [27](results/ua3d_optimization_20261124/27/r1/results.json) | 在冻结父模型上比较潜变量、表面统计与谱残差 | A 0.793 | SPECTRAL 0.792 | −0.001 | 否 |
| [28](results/ua3d_optimization_20261124/28/r1/results.json) | 冻结父模型后对固定投影 FP 拟合线性残差 | A 0.793 | RAWFP 0.796 | +0.003 | 是 |

- **保留的配对结论。** 第 15 项 FACT128−JOINT256 主比较 +0.012。第 05 项 PERIODIC_COUNT−PERIODIC_BITS 次比较 +0.013。第 26 项 ADD256−DOT256 为 +0.011，分离了同宽条件下的打分算子。第 27 项 LATENT−A 为 +0.005，SPECTRAL−A 为 −0.001。第 28 项固定父模型后 ZFP−A 为 +0.003（原值 `0.003164858708494145`），RAWFP−ZFP 约为 0.000。 [完整配对账本](results/ua3d_optimization_20261124/stack_screen/r1/deltas.json)
- **前置几何结果。** 原生路径 C−A 为 +0.006，多构象方向形变 R−M 为 +0.006。第 12 项固定下游四跳后，四跳 PT−两跳 PT 为 −0.001。第 01、02 项进一步修改 C 的主比较分别为 −0.003、−0.011。 [原生路径](results/ua3d_native_path_20261123/r1/results.json) · [多构象](results/ua3d_native_arap_20261123/r1/results.json)
- **留存和审计。** 第 06 项父 BEST 供第 27、28 项使用，第 13 项 RECUT 数据库长期保留。第 06、17、18 项保留首轮失败或中断与实际消费，2026-12-05 的 I/O 巡检缺口见留存证据。 [故障记录](results/ua3d_optimization_20261124/incident_20261124_1140/incident.json) · [分项留存清单](logs/ua3d_optimization_20261124/retention/)

## 2026-12-06 组合实验结项

`UA3D-COMBO-20261206/r1` 新训 4 条 PT、评估 15 个新臂，独审接受共享开发 TEST 的执行与结果。唯一主候选 P4.CA.RAW 为 **0.799**（原值 `0.7991456325462863`），相对同期重训 F_PD_N1_F0 **+0.005**，仍低于历史指定 BASE **−0.006**。主比较改善 4/7 个任务、18/35 折，其中 EPS +0.050、Xc −0.011。项目 +0.010 门槛未达。 [正式结果](results/ua3d_combo_20261206/r1/results.json) · [独审](results/ua3d_combo_20261206/r1/result_review.json)

主候选相对同父同读出的 RAWFP 增量为 +0.002。P4 的 PT 相对 P3 同时改变片段遮蔽、样本抽取与对齐负例。独立迁移后两项单改在 ADD256 上的正式结果见第 2 节。 [配对报告](results/ua3d_combo_20261206/r1/report.md)

## 早期路线与停止记录

| 周期 | 保留结论 |
|---|---|
| UA2D（10 月） | PTSCALE/P10K 为 0.793，P20K 为 0.785。R10 固定融合为 0.804，对同期 P10K 未舍入 +0.01027562964426787。 |
| UA3M-PAPERFUSE、TMOL3M 3D 消融 | 三模态整体比较的 TMOL3M 对 B_A020 为 +0.005。下游完整 3D 路径对关闭该路径的配对为 +0.005。两项均未达各自 +0.010 门槛。 |
| UA3D-SPATIAL/r4、STAGE/r2、FROZEN-TRANSFER/r1 | 3D 探针曾改善，完整模型空间残差或冻结迁移未达原门槛。r4 旧 BASE 的身份和停止后修订见原归档。 |
| BASE-OPT/r6（10 月） | 原 FINAL=E_P_SYM_SHARED，原周期性能未通过。F_PD_N1_F0 后由用户明确指定为后续 BASE，配方和逐折分数见第 1 节。 |
| HMR、COND-SPECTRAL、表面路线（11 月） | HMR/r3 的 S_FIXED 曾有正差但含额外残差层。条件谱及后续表面诊断没有证实受控正式增益，工程停止及仅 validation 的周期沿用原状态。 |
| BASE-STABILIZE/r3、RESTART30/r3 | STABILIZE/r3 的 E3 为 0.804，正式输出完整且最终 CPU exit 1，整体验收未通过。RESTART30 的三 PT 单模型平均约 0.789，跨 PT 稳定性未通过。 |
| PCGR、READOPT、PTANCHOR、GATE-FP、PTMID/r1 | 历史开发门槛、资源或工程停止的各轮保留原状态，缺正式 TEST 的轮次记未完成/不可比较。PTMID/r2 后续完成正式 TEST。[PTANCHOR](results/ua3d_base_ptanchor_20261117/r1/report.md) · [PTMID](results/ua3d_base_ptmid_20261119/r1/report.md) |
| FPRES、COUNTPRIOR、PCGRFORMAL | FPRES 为 0.797，配对 +0.004。计数核在两次正式评估为 0.772、0.768。PCGR 原冻结模型后来补做正式 TEST 为 0.793，Δ指定 BASE −0.012。[FPRES](results/ua3d_base_fpres_20261120/r1/report.md) · [PCGRFORMAL](results/ua3d_base_pcgrformal_20261121/r1/report.md) |
| PERIODIC-CELL、PERIODIC-OPT（11 月） | 已完成的几何周期保留逐折与视图诊断。PERIODIC-OPT 的 JOINT 与匹配 BASE 均展示为 0.795，未达到项目目标。[周期单元](results/ua3d_periodic_cell_20261121/r1/report.md) · [周期优化](results/ua3d_periodic_opt_20261123/r1/report.md) |

## 2026-12-11 · UA3D-CHAINWINDOW 三聚体单／多构象正式对照

以同一 P-SMILES、A/PT42 和 FT seed 42+fold 比较原单构象与最多三个开放三聚体构象的等权 3D 表示。共享开发评价 paper5_outer 七任务五折，物理 GPU2，0 新 PT，70 FT、70 正式 TEST，70 个单模型 BEST 在正式 TEST 前统一冻结。新增构象来自相同 ETKDGv3/MMFF94 配方；对照与候选保留相同 15 条缺失 3D 行。七任务等权 macro R² 为单构象 0.783、多构象 0.793，未舍入配对差 +0.009803916481587282。至少有两个构象的 5,860 条共同覆盖记录，配对差 +0.009793754808565067。多构象相对指定 BASE 的未舍入差为 −0.0121017978943474，performance_pass=false，target_met=false。超过同期正增益留存线，保留候选全部 35 份 BEST 及同期对照、几何与加载依赖。独立正式复算 PASS，真实 exit 0。[正式结果](results/ua3d_chainwindow_20261211/trimer_only/fit/results.json) · [冻结清单](results/ua3d_chainwindow_20261211/trimer_only/fit/frozen.json) · [独审](results/ua3d_chainwindow_20261211/trimer_only/review/formal_independent.json)

无标签 PI1M 分层审查另取 128 个结构，每个三次构象搜索。384 次均通过项目有效性检查，其中 29 次达到固定迭代预算内的 MMFF94 收敛。对每个起点对先求该结构各位点的平均绝对差，再取 384 对的中位数，中央键长为 0.003 Å、键角为 1.425°、跨接缝四原子路径二面角的圆周差为 72.265°。本对照检验单／多构象采样对有限三聚体表征的贡献，未测量链长、无限链周期或跨训练种子稳定性。[几何独审](results/ua3d_chainwindow_20261211/trimer_only/review/geometry_independent.json)

## 2026-12-12 · UA3D-CHAIN-20261212 / r1 科学方案、r2 调度

原 paper5_outer 七任务五折，共 8 次新 PT、32 组各 35 次解析拟合与正式 TEST，1,120 折、188,000 行预测均完成复算。按四根种子宏分均值，固定第 26 项原 ADD256 父模型、几何辅助预训练与多构象均值的 FM 为 0.803，相对原 ADD256 为 +0.002，较指定 BASE 为 −0.001。同期主候选 FD 增加同位点离散度后四根均略低于 FM。所有轨迹均未超过 0.810，performance_pass=false，target_met=false。指定 BASE 不变，独审 PENDING。

在新 PT 根 42 下，残差模型将 A05 三个父模型的宏分极差从 0.015 降到 0.004，原与串行 ADD256 两条路径从 0.012 降到 0.002。A05 组 EPS、Xc 跨父任务极差仍超过 0.020。跨父与固定父的稳定性口径不同。历史原 BASE 权重未参与。详见[正式报告](results/ua3d_chain_20261212/r1/report.md)、[精度与配对](results/ua3d_chain_20261212/r1/summary.json)、[历史与链表征审查](results/ua3d_readout_audit_20261212/r1/review.md)、[冻结](results/ua3d_chain_20261212/r1/frozen.json)和[留存](results/ua3d_chain_20261212/r1/retained.json)。

## 2026-12-12 · UA3D-RESPONSE-20261212 / r1，调度与输入修订至 r1e

原七任务 paper5_outer、共享开发正式 TEST。四根 PT 等权汇总单模型分数，**D 与主候选 L 均为 0.811**。未舍入均值 D 居首，D 的四根均严格高于 0.810。D 结合周期顺序、三聚体零场轨道与全局外场响应，以同折第 26 项 ADD256 为固定先验均值的来源。主候选 L 另将响应投影到中央单元物理键。L−O +0.004，四根均正，L−D 略负且绝对差小于 0.001，L−U +0.018。不能将全部收益归于局部映射。指定 BASE 保留。两者较 BASE 均 +0.006，稳定目标达成，项目 Δ≥0.010 未达，独审 PENDING。

固定新 PT 根 42，只对 L 更换父网络。两条 ADD 路径的宏分极差从 0.012 降至不足 0.001，三条 A05 重训来源从 0.015 降至 0.005，A05 仍有一条 0.808，Xc 任务极差 0.026。历史原 BASE 权重缺失。以上结果无法证明全流程从零跨种子达标。

**资源合规 DEVIATION。** 共享控制器同期补位。合并两边进程账本有 12 个五路区间，GPU2 在其中一个区间内 7 次采到 5 个上下文。峰值温度 46°C，最低空闲显存 42.4 GiB。无 OOM 或缺行，不重新评估。[资源记录](results/ua3d_response_20261212/r1/concurrency.json)

8 PT、1,120 FT、1,120 TEST 和 188,000 条预测核对完毕，最终派发、全量审计与清理后复核 exit 0。保留 980 份 BEST、8 个 PT 端点及全部原始预测。历史工程退出见 [运行修订](CURRENT_PLAN.md) 与 [账本](results/ua3d_response_20261212/r1/scheduler_r1e/jobs.json)。[报告和论文对照](results/ua3d_response_20261212/r1/report.md) · [完整精度](results/ua3d_response_20261212/r1/summary.json) · [留存](results/ua3d_response_20261212/r1/retained.json) · [加载器](scripts/response_readout.py)

## 2026-12-12 · UA3D-SPSN-20261211 / r5 和 UA3D-RELATIVE-20261212 / r1

七任务 paper5_outer 共享开发评价，各配方三根等权。SPSN 1,050 折、176,250 行，主候选 A5 为 0.761，原参照 R3 为 0.774，同期从零 BASE 为 0.788。A3−A2 未舍入 0.0030748272967230004，额外分支同时改变参数量。持久秩替换、跨阶传播和零初始化残差均未提高平均精度。相对同调 630 折、105,750 行，H 为 0.803，相对同期图对照 G 为 −0.001，较同期重训 BASE 为 +0.014，较历史 BASE 为 −0.002。H−H0 为 +0.006，包含电子输入与额外核。两轮主候选均未通过 0.810 绝对线和历史 +0.010 线，未替换指定 BASE。

控制器、逐行复算和收尾复核均 exit 0。共享调度 DEVIATION，合并四周期记录发现 22 个五路时间窗口，其中一个在 GPU2 有实际五上下文采样。两个后续发起器已加共享文件锁，7 项 CPU 检查通过。另对 RESPONSE 的 188,000 行做只读交叉复算，L 四根 0.811。归属见上节，不构成 PH 增益。独审仍为 PENDING。

[完整报告](../Uni-Poly-spsn-20261211/reports/new_model/FINAL_REPORT.md) · [SPSN 完整精度](results/ua3d_spsn_20261211/r5/verified.json) · [相对同调完整精度](results/ua3d_relative_20261212/r1/report.json) · [收尾核验](results/ua3d_spsn_20261211/r5/close/recheck.json) · [共享并发复核](results/ua3d_spsn_20261211/r5/shared/overlap.json) · [公开提交](https://github.com/emt11/Uni-Poly-Plus/tree/69542c5e5264da95ec9a731ccef690276916dd87)

## 2026-12-15 UA3D-DIRECT-20261213

**r1 未达到 0.815 的目标，保留指定 BASE。** 原七任务 `paper5_outer`，PT 42、142、242 与 FT 42、43 交叉。各任务五折平均后七任务等权，再等权平均六个种子组合。原生 ADD256/F0 以 0.791 居本轮首位，仍比指定 BASE 的历史 macro R² 低 0.013。

|主候选|六格平均 macro R²|六格样本 SD|同期主比较|Δ × 1,000|正向格|
|---|---:|---:|---|---:|---:|
|A · ADD256/F3|0.788|0.003|真实物理键 − 同类错配 F2|+3.267|5/6|
|A · 重训 BASE/F3|0.782|0.005|真实物理键 − 同类错配 F2|−1.840|2/6|
|B · ADD256/T3|0.780|0.007|真实包含 − 同参数广播 T2|+0.357|2/6|

- **物理键对应。** ADD256 上真实配对优于错配，但较原生 F0 低 0.004，PT 242 下相对错配的平均差也转负。重训 BASE 未复现该增益。
- **表面拓扑。** B0 在 3,646 个有效结构中发现 1,505 个有稳健分裂，906 个同时具备可辨的包含关系。T3 相对显式秩表 T1 提高 0.008，六格全正，但该对照同时改变容量和局部化学信息。同参数主比较未支持真实包含路由的稳定贡献。
- **共同限制。** 两个 ADD256 主比较的正差都集中在 Xc。按预登记敏感性分析排除 Xc 后，其余六项的平均差分别为 −0.001 和 −0.003。正式计分保留七项。B 的三个 Egc 折存在组内训练设备差异，不能分离设备影响。

按六格误差分解，固定共同误差并将跨种子波动设为零，各配方的理论值最高也只有 0.812。仅降低当前配方的训练波动不足以达到 0.815。

A、B 正式 TEST 完成，B0 物理可行性通过。三阶段在清理前均已通过独审。所有配方均未达到项目性能、分数及稳定性要求。联合 C11 与外部泛化未执行，`target_met` 为未完成／不可比较。结果限于共享开发评价，原始证据已清空，详见[本轮结果与七任务对照](CURRENT_PLAN.md#本轮正式结果与结论)。

## 2026-12-16 至 17 · 七任务五轮正式 TEST

沿用原七任务、5,875 行、五折和 15 行缺失 3D，PT 42/142/242 × FT 42/43。先算五折均值、再对七任务和六个单模型分数依次等权。五轮的 57 个配方共 1,050 个正式评价作业、11,970 个配方折次、2,009,250 行预测，逐行比对与算术复核通过。所有主候选均未达到指定 BASE 加 0.010 的项目线。指定 BASE 不变。

| 任务 ID | 主候选 | 平均 macro R² | 同期主差，千分点 | 独审 |
|---|---|---:|---:|---|
| UA3D-CHAINMAP-20261215 / r1 | J | 0.810 | J−C +0.817 | 通过 |
| UA3D-ORDER-RESPONSE-20261216 / r1 | TRUE_CROSS | 0.810 | TRUE_CROSS−TRUE_SEP −0.754 | 通过 |
| UA3D-ADD256-FTDRIFT-20261216 / r1，执行修订 r2 | F11 | 0.790 | F11−F00 −1.323 | 待审 |
| UA3D-CONTACTPH-20261217 / r1 | J | 0.812 | J−C +0.558 | 通过 |
| UA3D-TDRPH-20261217 / r1 | F1111 | 0.811 | F1111−F0000 +0.190 | 通过 |

前两项的未舍入均值均低于 0.810。CONTACTPH 的化学与电子交互对照 B 为 0.813，六组均高于 0.810。该轮 J 与四项联合的 F1111 均通过各自均值目标和稳定性要求，但相对 B、K 两个各自的强对照分别低 0.825、0.875 千分点。跨构象 PH 相对共享边像有小幅正差，尚未超过普通接触重叠对照。结论限于共享开发评价。

[五轮结果与七任务对照](docs/research/2026-12-17/README.md) · [完整精度](docs/research/2026-12-17/models.csv) · [配对与交互](docs/research/2026-12-17/contrasts.csv) · [正式运行与收尾](CURRENT_PLAN.md)

## UA3D-OVERLAP/r1（2026-12-18）

r1-test1 在原七任务上完成 1680 个正式 TEST 单元、282000 行预测，执行与数值独审通过。XD 六组平均 Macro R² 0.813，6/6 高于 0.810，稳定性达标。XD−AD 为 +2.028 千分点，结构重加权区间跨零。相对历史 CONTACTPH-B 为 +0.649 千分点，相对指定 BASE 为 +8.609 千分点。差分表征、条件融合、项目性能和正提升留存未通过。原始片段对照 XR 均值 0.815，仅作后续线索。共享开发评价，未更换主候选或 BASE。

[中文报告](docs/research/2026-12-18-overlap/README.md) · [完整精度](docs/research/2026-12-18-overlap/summary.json) · [收尾与审查](docs/research/2026-12-18-overlap/closeout.json)

## 原文归档

压缩前的工作树全文（含历史内嵌结果、事故、真实退出、清理清单和当时未提交的补记）保存在本地 Git 引用 `refs/archive/project-history/20261208-before-summary`。用 `git show refs/archive/project-history/20261208-before-summary` 读取。Git blob ID 为 `cb443b9a43922be47263440fe02a454724f1b22e`，远端共享版本可从 Git 历史查看。旧运行目录部分已清理，缺失的旧入口以本地原文归档为准。
