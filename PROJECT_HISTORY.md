# Uni-Poly 项目实验历史

更新于 2026-12-08 UTC。正文保留指定 BASE、关键正式结果、失败结论和复核入口。逐折原始值、预算、冻结、真实 exit 和独立审查见对应结果与日志。指标显示三位小数，排序、差值与门槛使用未舍入值。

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

- **复现依赖。** 原 10K 端点、35 个原头、35 个原 BEST 和 35 份原预测均可定位。OLD 的逐位一致结论可从留存结果和独审回执复核，OLD 的原始逐折预测当前路径已缺失。 [PT 冻结](results/ua3d_optimization_20261124/26/r1/pt_frozen.json) · [折内冻结](results/ua3d_optimization_20261124/26/r1/frozen.json) · [作业账本](results/ua3d_optimization_20261124/26/r1/jobs.json)
- **解释边界。** OLD 较 GPU2 A 共提升 +0.013，全量差值有 21/35 折同时涉及下游设备变化。固定原端点和折头已复现同一共享开发 TEST 成绩。已评价的新端点均低于原端点，跨 PT 稳定性尚未证实。 [分设备配对](results/ua3d_oldg2_20261207/r1/report.md)
- **验收口径。** 已复现三位小数 0.802。未舍入原值距离严格 0.802 差 `0.0002354629353649`。 [当前复现与优化计划](CURRENT_PLAN.md)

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

## 原文归档

压缩前的工作树全文（含历史内嵌结果、事故、真实退出、清理清单和当时未提交的补记）保存在本地 Git 引用 `refs/archive/project-history/20261208-before-summary`。用 `git show refs/archive/project-history/20261208-before-summary` 读取。Git blob ID 为 `cb443b9a43922be47263440fe02a454724f1b22e`，远端共享版本可从 Git 历史查看。旧运行目录部分已清理，缺失的旧入口以本地原文归档为准。
