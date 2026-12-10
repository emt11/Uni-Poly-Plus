# UA3D-BASE-R3-20261210

仅物理 GPU2，UUID `GPU-31456dd5-a421-142b-644b-7a80f482dfb9`。FT／TEST 合计上限四路，PT 更新为零。固定 F_PD_N1_F0 原始 35 折父权重，从 R2 复用三个 seed 的 R0。复算 R2 S1–S3 已归档正式预测。S4／S5 各 105 折，使用同形逐原子编码器及值投影、掩码均值和继承的四模态门控。相对 R2 任务条件化池化，去掉原子隐状态投影、surface 条件投影和打分。仍为 28 个输入通道。按用户后续授权从冻结 Trimer 补算被清理的 Rich 缓存，核验逐结构 owner 摘要、signed-H fallback、全部训练折尺度及完整分位数。新增 Trimer 和谱计算为零。

P1 的 head 阶段仅回归头可训练，joint 恢复 R0 训练范围。P2 保留 R0 参数组，损失为 MSE。P3 按登记的任务 dropout、weight decay、epochs、LR 和 scaler 执行，joint 的 BASE 解冻范围沿用 R0。Xc 使用 identity transform。P3 head 使用 CosineAnnealingLR，下限 3e-5。Joint 使用 CAWR T₀ 10、T_mult 1、eta_min 1e-6，和作者公开训练脚本相同的轮末 `step(joint_epoch - 1)`，其中 joint_epoch 从 1 开始。其他候选和 R0 使用既有 scheduler 调用。

P1/P2/P3 各 seed42 先做 35 折。以同 seed R0 为对照，预登记「明显退化」为单任务平均 ΔR² 低于 −0.020。至少 4/7 个任务 Δ 非负、整体均差为正，且以同 fold 对七任务等权汇总时至少 3/5 个 fold 编号严格改善。取符合条件者的最高 validation macro R²，精确同分按组 ID。协议胜者补齐 seed43、44。Track C 对 S4、S5 及入选协议使用三个 seed 的同 seed validation 配对均值，分别要求 Δmacro R² ≥0.002、至少 3/5 个 fold 编号的任务及 seed 等权均差为正，且无明显任务退化。按平均得分选表面候选，随后在同一冻结入口登记全部正式候选。性能只由完整正式 TEST 判定。

启动命令为 `python -m scripts.base_surface_protocol_r3_controller`。执行前运行 CPU 接口检查。运行中一次 GPU smoke，零次 optimizer step。逐折最早严格最低原单位 validation RMSE 为 BEST。训练结束统一冻结，正式 TEST 后由单独 CPU 进程核验预测、权重、覆盖和指标。十小时从首个 controller 启动开始。
