# ADD256 从步零预训练与正式 TEST

**UA3D-ADD256-SCRATCH-20261208 / r1-gpu2** · 2026-12-08 04:14 UTC · **RUNNING / PT**

用户授权仅使用物理 GPU2，每卡 PT 最多两路，FT 与 TEST 合计最多三路。用户随后明确本轮从步零预训练，检验 ADD256 是否达到或接近 0.802。此前固定原 10K 权重复跑的计划由本次任务替代。本轮以未舍入 macro R² ≥0.802 为严格目标，预先将 ≥0.800 定义为接近目标，差值照实报告。相对指定 BASE 的项目通过线仍为 0.814675462276949。

## 科学设计

- 唯一候选为 **ADD256**，从原第 26 项登记的未训练公共 step0 开始，以 seed 42 重新执行全部 10,000 次预训练更新。旧 ADD256 的 10K endpoint、旧 FT BEST 和旧预测只提供事后参照。下游加载新生成并封存的 10K endpoint 及原未训练折内头。
- 第 26 项原四卡 PT 为 0.802（0.8017645370646351）。此前四卡从零重训的 10K 为 0.793，GPU2 两条同种子新训均为 0.789。新候选在 GPU2 串行运行原四个逻辑副本，保持微批级梯度隔离、按原微批序号做 FP32 梯度加法归并，再统一 clip 和 AdamW 更新。逐模态 RNG 按原全局微批序号生成。相同的逻辑归并用于尽量贴近原四卡数值路径。GPU 拓扑和实际 CUDA 调度差异通过本轮结果量化。
- 保持第 26 项 ADD256 六层宽 256、2D/3D 加性注意力、原 PI1M 910,756 行缓存、全局有序流、1008 总批量、6×168 微批、4 loader workers、prefetch 1、原掩码和 ALIGN、BF16 及 DET。新 PT 不允许加载已训练的 endpoint 或优化器。原历史及同期关联结果见 [项目历史](PROJECT_HISTORY.md#2-add256-的正式证据)。
- 冻结新 10K endpoint 后，执行七任务 paper5_outer、每任务五折、固定 FT 和 loader seed 42。沿用原折内头、原 scaler、FP32/DET、batch 24、workers 0、head 10 + joint 60 epochs、原优化器、调度和损失。每折按最早最低 validation RMSE 保存 BEST。全部 35 折统一冻结后启动正式 TEST，保留原有的 15 行缺失 3D。

## 执行与验收

- 预算为 1 路新 PT，10,000 updates、10,080,000 次结构展示；35 个 FT、56,000 次更新；35 个正式 TEST、5,875 行。顺序为 PT → FT → 全局冻结 → 正式 TEST → 一次终局 CPU 审计。无第二条候选或事后端点改选。原 5K 仅供故障举证。
- 在 tmux `Uni-Poly:add256-scratch` 运行。PT 只派一路，FT 和 TEST 最多三路。记录 GPU2 UUID `GPU-31456dd5-a421-142b-644b-7a80f482dfb9` 和实际运行环境。资源接近阈值时停派并让在途作业收尾。仅访问 GPU2，只读 `data/` 与旧产物。每 30 分钟巡检预算、实际并发和磁盘。
- 启动前对新增入口做一次 CPU 编译及配置契约检查。PT 结束登记 10K 权重摘要、来源、更新与退出和训练记录相对历史的首次分歧。终局 CPU 按原样本键、SMILES、真值、3D 可用性及全量 OOF 覆盖复算 R²、RMSE、MAE。按七任务等权的五折均值得到宏平均，明确报告接近目标、严格目标、项目性能和独立审查。单条训练轨迹的结论适用于此次共享开发 TEST。
- 运行入口为 `python -m scripts.opt_add256_scratch`，日志及运行记录在 `logs/ua3d_add256_scratch_20261208/r1-gpu2/` 与 `results/ua3d_add256_scratch_20261208/r1-gpu2/`。记录每次实际退出和累积消耗。修复保留原现场，在原科学条件和预算内执行。

## 运行记录

04:14 UTC，CPU 配置契约检查通过，确认输入为未训练 step0、固定 35 折和单卡设备设置。工作流在 tmux 启动并核对了物理 GPU2 UUID。运行时状态以 [status.json](results/ua3d_add256_scratch_20261208/r1-gpu2/status.json) 和 [PT 消耗](results/ua3d_add256_scratch_20261208/r1-gpu2/pretrain/ADD256/attempt1/consumption.json) 为准。
