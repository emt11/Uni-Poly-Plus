# 复现、审计与恢复

实验在独立工作树进行。本分支整合方法、代码和统计结果。下文以本机实际数据和冻结产物为前提。原始数据、三聚体、旧 PT、既有结果和其他会话的运行文件均不随分支分发。对已执行的目录只读，重放需使用空目录及单独工作树，生成的报告也会写入工作树。GPU 作业由 `Uni-Poly` 的独立 tmux 窗口执行。

## 固定环境和文件

- 控制器、SPSN、相对同调用 `/opt/conda/bin/python`，Python 3.11，GUDHI 3.8.0，PyTorch 2.8.0+cu128，RDKit 2026.03.2。同期 BASE 在主工作树由 `/opt/conda/envs/MTS/bin/python` 启动。BASE 专用入口在进程初始化前绑定 PYTHONHASHSEED=20261028。四张物理卡的设备 UUID 留在 registration.json，子进程只看见对应的一张卡。
- 原项目的 `results/ua3d_spsn_20261211/r5/baseline/manifest.json` 和 `dependencies.tar.gz` 保存实测导入清单。脚本、数据和模型路径中有 3 份源码只在主工作树及本地归档可用，分别是 `scripts/ph_stability_worker.py`、`src/dataset/ph_stability_input.py`、`src/modules/ph_stability.py`。另一个不在分支的入口为归档工具本身。重放前按清单核验，避免覆盖原文件。
- 主项目 `data/processed/mcl_ph_r4_20260930/downstream_direct_01.staging` 为原数据和物理图，`data/splits/mips_paper5_outer` 为折清单。训练仅使用 train 拟合标签尺度。原模型按最早最低验证原单位 RMSE 记录 BEST。新 GP 不使用 validation。两者都在全矩阵冻结后逐折正式评估。
- CPU、BLAS 各一线程。SPSN 下游和新模型 loader 0，原 BASE 的 PT 用 4 个 worker，预取 1。下列新目录示例只用于独立复现，不构成额外实验预算。需要先完成物理设备核验并满足实时负载限制。

```bash
set -euC
project="${PROJECT_ROOT:-/root/workspace/Uni-Poly-Plus-master}"
export PROJECT_ROOT="$project"
PY=/opt/conda/bin/python
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=''
with_receipt() {
    stem=$1
    shift
    if "$@" >"$stem.log" 2>&1
    then code=0
    else code=$?
    fi
    printf '%s\n' "$code" >"$stem.exit"
    return "$code"
}
```

## SPSN 的干净重放

从新检出的实验分支进入下面的命令。后续复现入口将纯结构审查和标签描述分开。旧 r1 的几何步骤曾解析带标签的 JSON 行，参阅 [实现审查](PROJECT_REVIEW.md)。新入口验证无标签 rows.json 的 SHA，测试核对全部 5,875 行与旧冻结清单相同。下面的 out 必须为空，控制器拒绝覆盖已有作业。

```bash
out="$project/results/ua3d_spsn_20261211/replay"
mkdir "$out"
with_receipt "$out/audit" "$PY" -B -m scripts.spsn_prepare audit --project "$project" --out "$out/audit"
with_receipt "$out/tasks" "$PY" -B -m scripts.spsn_prepare tasks --project "$project" --out "$out/task_stats"
with_receipt "$out/cpu_r2" "$PY" -B -m pytest -q -p no:cacheprovider tests/test_spsn.py tests/test_spsn_preparation.py
with_receipt "$out/input_r2" "$PY" -B -m scripts.spsn_prepare materialize --project "$project" --out "$out/input_r2"
with_receipt "$out/controller" "$PY" -B -m scripts.run_spsn --project "$project" --out "$out"
```

R1 周期 GIN、R2 空间 SchNet、R3 拼接、R4 Morgan、A1–A5 均独立初始化，根 seed 为 42、142、242，折 seed 为根加 0 到 4。AdamW 0.001，weight decay 0.001，裁剪 5，80 epochs，batch 24，余弦到 0.00005。同期 BASE 每根由随机初态做 10,000 步 PT，再做 10 个 head 和 60 个 joint epochs。两个训练预算不同。H₀、H₁ 在 F₂ 上计算，区间左闭右开，末半径仍在的区间标为右删失。Betti 与持久秩各 35 维，A5 对更新使用零初始化标量。确切模型和数值环境由每个 job.json 和相应运行代码给出。

历史运行按 `r1 → r4 → r5` 交接。r2、r3 控制器退出文件也在 r1。r5 下的 `continue.sh`、`drain_r4.py`、`handover.json`、`source.sha256` 和 `jobs.json` 定义了当次交接，不能用作从零重放。原始登记 SHA 为 `4a9cfb25a015e13260e3d00c8a052a90c3fd1f2536d88cc52a36ecfe3976c6a7`。r5 的每个成功工作项都要沿 jobs.json 中的 folder 读取，不能只扫描 r5 的新目录。历史专属复核入口为 `python -B -m scripts.spsn_final_review "$project/results/ua3d_spsn_20261211/r5"`，限定在成功的全量正式报告后首次执行。

## 相对同调矩阵的复现

代码和超参见[预登记](../../RELATIVE_PLAN.md)。本机执行版本为 192f821，公开分支的提交号不同。运行所需的历史共享输入如下。

|主项目相对路径|用途|
|---|---|
|`results/ua3d_spsn_20261211/r1/input_r2`|七任务结构键、Morgan 指纹和第一份物理三聚体|
|`results/ua3d_spsn_20261211/r1/jobs_r2/pt/BASE`|三个冻结 BASE PT，最终部署端点|
|`results/ua3d_spsn_20261211/r5/handover.json`|上述端点的 SHA 和来源，另需 r5 状态|
|`results/ua3d_path_degree_20261124/r1/inputs`|结构索引和三模态编码输入|
|`results/ua3d_optimization_20261124/shared_pt/r1/pt_templates`|PI1M 物理模板与源行索引|
|`results/ua3d_ph_stability_20261210/targets-r1/slots.npy`|既有 32,768 个结构槽位。仅用清单，不加载监督目标|
|`results/ua3d_chainwindow_20261211/trimer_only/downstream_geometry_r2`|同一原子身份的两份补充空间视图|
|`results/ua3d_chain_20261212/r2/status.json`|同机调度的另一周期状态。只读其阶段和并发，不能缺省为无其他任务|

下面列出实际单点脚本的等价命令，使用前文的 with_receipt 函数。原命令和退出分别在本机 physics/ 下。只在项目根下新建工作目录，Python 包仅安装在该目录 vendor 中。设备或共享输入变化需要重新登记。启动前确认 SPSN 状态文件代表实际控制器，避免向其他会话的运行目录写入调度开关。

```bash
new="$project/results/ua3d_relative_20261212/replay"
mkdir "$new" "$new/physics"
q="$new/physics"
with_receipt "$q/download" "$PY" -m pip download --only-binary=:all: --no-deps -d "$q" tblite==0.8.0
wheel=$(find "$q" -name 'tblite-0.8.0-*.whl' -type f)
printf '%s  %s\n' 43d440860feb904154373d9862d5e4187b773e38a1ff273af55d047f0cef14ef "$wheel" | sha256sum -c -
with_receipt "$q/setup" "$PY" -m pip install --no-deps --target "$q/vendor" "$wheel"
with_receipt "$q/pilot" env PYTHONPATH="$q/vendor" nice -n 10 "$PY" -B -u -m scripts.relative_physics "$q"
pidlist=()
for part in {0..7}
do
    with_receipt "$q/part$part" env PYTHONPATH="$q/vendor" nice -n 12 "$PY" -B -u -m scripts.relative_sp_batch "$new" "$part" &
    pidlist+=("$!")
done
for worker in "${pidlist[@]}"
do
    wait "$worker"
done
with_receipt "$q/batch" "$PY" -B -u -m scripts.relative_sp_batch "$new" collect
with_receipt "$new/contacts_r2" "$PY" -B -m scripts.relative_inputs "$new"
with_receipt "$new/chemical" "$PY" -B -m scripts.relative_chem "$new"
with_receipt "$new/cpu" "$PY" -B -m pytest -q -p no:cacheprovider tests/test_relative.py
with_receipt "$new/controller" "$PY" -B -m scripts.relative_control "$new"
with_receipt "$new/verify" "$PY" -B -m scripts.relative_report "$new"
with_receipt "$new/details" "$PY" -B -m scripts.relative_details "$new"
```

本次真实运行的 PT 可与无标签电子准备重叠，下游等待二者均完成。新矩阵的登记 SHA 为 `4b4709c7a059170543b51d785ba1ed23f4921c0d947090f0e4ada7d4e658a8e5`。H0 与 H 共享同一份 PT，B 不启动接触 PT。每臂每根由一个 FT 进程和一个 TEST 进程各执行 35 折，退出码对应进程。折级 receipt.json、消费账本、预测输入和 freeze.json 一起核验。完整执行账本位于 `results/ua3d_relative_20261212/r1/`。

已经完成的历史目录保留清单和锁定的模型输入。原始接触批次和单点计算的中间原子坐标副本已按清单清理。完整重放会从原始几何重建它们。独立环境下还需要原始三份 BASE 源码、共享物理输入和真实设备登记，公开仓库不能单独生成对应的历史端点。

## 资源与停止

每卡 2 路 PT 加 4 路 FT/TEST 是共享上限。作业不足和主机压力大时并发会低于上限。真实退出在 controller.exit、jobs.json、CPU 与物理准备各自的 exit 文件中。

## 封存之后的离线复核

历史 `spsn_final_review` 在收尾前成功执行，其输入含完整 1,050 份 BEST。现在不能再次用该入口验证已经移除的 105 份 A5 BEST。下列命令从项目归档复核两轮的原始行、等权统计、保留模型哈希、原冻结记录和清理清单，不加载神经网络或重新推理。

```bash
"$PY" -B -m scripts.spsn_archive "$project"
```

首轮清理后的实测为 exit 0，输出见 `results/ua3d_spsn_20261211/r5/close/recheck.json`。全部模型若需重新训练，应使用上文的新目录与原始数据。表格可从本分支的 [SPSN 逐折数据](spsn_folds.csv)、[SPSN 汇总](spsn_summary.json)、[新模型逐折数据](relative_folds.csv)和[新模型汇总](relative_summary.json)离线读取。公开 CSV 只含逐折统计，不含用户原始化学输入和逐行真实标签。

## 调度修订

收尾后的两个发起器共同使用 `scripts/gpu_slots.py`，要求在同一 Linux 主机上指向同一个主项目目录。各自的工作树可以不同。未接入共享锁的控制器无法被这段代码约束。具体历史偏差见[资源复核](PROJECT_REVIEW.md)。原始运行并未包含这项修订。控制器代码哈希或重新登记的运行时间会与历史记录不同。

```bash
"$PY" -B -m pytest -q -p no:cacheprovider tests/test_gpu_slots.py tests/test_spsn.py tests/test_relative.py \
  -k 'gpu_slots or shared_resource_limits or keep_finished_pt or registration_and_admission'
```
