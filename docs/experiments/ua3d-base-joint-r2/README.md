# UA3D-BASE-JOINT-R2

本轮使用冻结的 10K PT 和原 BASE 35 个 BEST。七任务沿用 paper5_outer，根 seed 为 42、43、44，每折实际 seed 为 root + fold。R0 seed42 复用逐折验证通过的历史控制。445 个新权重均执行一次正式 TEST。O0 等同 R0，O1、O2、O3 以及 S2-TASKLOSS 按预登记任务映射汇总。各 seed 的预测独立保存。

## 表面和任务目标

S1 复用现有 10 个逐原子通道，18 个扩展通道置零。S2 加入暴露面积、同元素相对面积、面积加权 H/K 分位数与绝对均值、16 个等宽柱的面积加权熵、H 正负面积比例和法向协方差特征值。H 值在面片绕向一致、各连通分量体积为正且至少 99% 物理表面积朝向密度梯度外侧时取有符号统计。其余结构登记绝对 H 的降级和掩码。K 的符号由角缺陷计算。无暴露顶点的原子在曲率和法向通道取零。法向协方差特征值对同一法向样本的刚体旋转不变。S3 使用按结构身份固定的同元素置换。所有尺度从当前训练折的 canonical 映射原子拟合。

三个表面组使用相同的逐原子 MLP、任务独立参数的池化和四模态门控。新增门控初始 logit 为 −4，原三模态权重继承父模型，缺失表面掩码产生严格为零的表面权重。表面参数使用原 projection/fusion/head 学习率。EPS 加权仅替换回归 MSE 项。Xc 的 Log1p scaler 在训练折拟合，验证与 TEST 在原始单位计分。两项继续使用原 ALIGN 和 gate entropy 系数。

## 运行

CPU 接口检查运行 `python -m scripts.base_joint_r2_check`，复用先前表面实验的 scikit-image 环境。控制器在 tmux `Uni-Poly:base-joint-r2` 执行 `python -m scripts.base_joint_r2_controller`，核对四卡物理 UUID，执行单次 GPU smoke、冻结及 CPU 审计。结果位于主工作区的 `results/ua3d_base_joint_20261210/r1/`。十小时从 controller 启动计时，FT 和 TEST 设停止派发与终止时点，结项预留 GitHub 时间。未完成候选按覆盖实报。
