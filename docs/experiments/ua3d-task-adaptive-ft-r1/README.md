# UA3D-TASK-ADAPTIVE-FT-20261210/r1

七任务沿用 paper5_outer 和原始逐折 scaler。父模型为 10K PT 的 F_PD_N1_F0 现存 35 个 BEST，对应正式 macro R² 0.7946678116376727。R0 对照 0.8022745882449447，使用已归档并核验的逐折 BEST 和预测。冻结 3D 与 Morgan，按原 R0 的可训练参数范围和调度器训练。没有新增 PT、几何或表面计算。

- 以远端 dev 为起点，沿用已提交的 BASE optimization 折训练代码。执行前运行 `python -m scripts.task_adaptive_ft_r1_analysis interface`，检查 11 个配置的参数组、调度器、冻结模式和选择规则。控制器开始后执行一次历史身份预审，结束后在独立 CPU 进程重算预测与指标。
- EPS、Ei、Xc 按 JSON 中的四、三、四组分别搜索。控制组复用 R0。对 task 计算等权五折 validation R² 配对差。新增配置须满足均差 >0 且至少 3/5 折严格改善，合格项按均差选最大，精确同分取较短训练、再按 ID。否则选 R0。Eea、Egb、Egc、Nc 固定 R0。
- 先完成 40 个专项 FT 并冻结配置，再运行 seed43、44 共 70 个 FT，根种子加折号。正式 TEST 在全部 BEST 和任务组合共同冻结后统一运行。110 个新权重各评估一次。seed42 直接引用所选权重的正式预测，R0 引用已复核的既存正式预测。历史 EPS fold2 分析不参与选择。
- 仅物理 GPU2，FT 和正式 TEST 总并发最多四路，PT 预算为零。tmux `Uni-Poly:task-adaptive-ft-r1` 使用 `python -m scripts.task_adaptive_ft_r1_controller`，本地记录在 `results/ua3d_task_adaptive_ft_20261210/r1/` 和对应日志目录。新权重保存可训练张量、配置、scaler 和父检查点身份，加载时校验不可变原父权重 SHA。
- 绝对目标 0.805。正式结果报告 R0、三个确认 seed、35 折配对和 5,875 行覆盖，并保留专项候选各折预测。项目性能门槛、跨 seed 正增益和独立科学审查分别记载。

## 用户授权的四卡接续

初始 GPU2 控制器暂停派发。原在途折自然结束后，从其未回收子进程的内核 wait status 取得真实退出并保存收据，随后退出旧调度器。接续只处理未启动的确认折，允许物理 GPU0–3，每卡 FT／TEST 合计最多四路。各作业使用一张卡。运行配置、折、seed 和权重选择维持原登记，新增 PT 为零。

接续入口为 `python -m scripts.task_adaptive_ft_r1_handoff`。全局冻结时记录两版执行 SHA。正式 TEST 按原折顺序和单模型配置校验检查点，并按 GPU 实际派发记录审计每折。权重和日志使用同一实验根目录下唯一的逐折位置。
