# SPSN 复现

执行分支为 `experiment/spsn-20261211`。工作树与原项目目录独立，数据和历史 BASE 训练入口从原项目目录只读复用。运行实际路径登记在原项目 CURRENT_PLAN。几何环境使用 `/opt/conda/bin/python`、GUDHI 3.8.0、PyTorch 2.8.0+cu128、RDKit 2026.03.2。同期 BASE 复用项目 `MTS` 环境及 PH-STABILITY 的 A 臂代码。

```bash
project=/root/workspace/Uni-Poly-Plus-master
out="$project/results/ua3d_spsn_20261211/r1"
CUDA_VISIBLE_DEVICES="" /opt/conda/bin/python -m scripts.spsn_prepare audit --project "$project" --out "$out/audit"
CUDA_VISIBLE_DEVICES="" /opt/conda/bin/python -m pytest -q tests/test_spsn.py > "$out/cpu_r2.log" 2>&1
check_exit=$?
printf '%s\n' "$check_exit" > "$out/cpu_r2.exit"
test "$check_exit" = 0 || exit "$check_exit"
CUDA_VISIBLE_DEVICES="" /opt/conda/bin/python -m scripts.spsn_prepare materialize --project "$project" --out "$out/input_r2" > "$out/input_r2.log" 2>&1
input_exit=$?
printf '%s\n' "$input_exit" > "$out/input_r2.exit"
test "$input_exit" = 0 || exit "$input_exit"
/opt/conda/bin/python -m scripts.run_spsn --project "$project" --out "$out"
```

每条长作业在 `Uni-Poly` 的独立 tmux 窗口内执行，并保留真实退出码。所有输出目录新建。既有实验的复盘使用 `registration.json`、`jobs.json`、`frozen.json`、每个作业的 `job.json`、`worker.log`、`worker.exit` 和输出子目录。

新参考和 SPSN 各自随机初始化，三个根种子 42、142、242，折训练使用根种子加折号。使用同一个 batch 24 与 80 epochs，AdamW 0.001、weight decay 0.001、梯度裁剪 5、cosine 到 0.00005。固定配方保证 A1 至 A5 配对可解释。同期 BASE 在每个根种子从随机初始化训练 10K PT，再用 10 head + 60 joint 的原协议训练。训练折拟合 scaler，最早最低验证原单位 RMSE 的 checkpoint 被选作 BEST。

持久性使用 F₂ 系数，以边长度为 filtration 值构建二维 VR 复形。区间采用 [birth, death)，超出 4.5 Å 仍存活的 H1 区间保留右删失语义。Betti 与持久秩分支的宽度均为 35，共同部分包含 H0 与持久性汇总。Betti 的 21 点网格包含秩矩阵的 6 个节点。A4 − A3 比较同宽的两种编码，含尺度分辨率差异。A4 与 A5 接收同一持久秩，差别是 A5 的 PH 更新由初值为零的可学习标量控制。

已发生的 CUDA 初始化错误和交接错误由 r3 最小修复，原真退出均保留。该运行用 `--resume-zero-pt` 继承三份已完成参考折。全新复现无需此参数。

外部对照的来源和可比性见原项目 SOTA_RESULT.md 与 PIPELINE.md。SPSN 使用冻结的单构象三单元缓存，3D 原子通过规范 ID 和重复单元位移映回周期 2D 图。缺失 3D 的 15 条保留。

[单纯形消息传递](https://proceedings.mlr.press/v139/bodnar21a.html) · [GUDHI Rips](https://gudhi.inria.fr/python/latest/rips_complex_user.html)
