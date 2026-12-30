# Cu K 的 91 点全阶预测、迭代修正和实验复核

[预先约定](protocol.md) · [预测入口](../../../scripts/cu_k_satellite_predict.py) · [互易方程](../../../src/atomx/scattering/reciprocal.py) · [回归测试](../../../tests/test_cu_k_kgrid.py)

**保持十温和独立铜箔的实验评分，单核提速 1.36 倍，四核提速 1.86 倍。** 固定 11 与 293 K，从读取相移和光学极点到压缩写盘，包括 177 位点、ℓ≤12、1929 个约化通道的全阶传播、198596 条相关短闭路、60 条弯折及卫星卷积。未计上游晶体自洽场、导入、首次编译、实验提取和 FEFF10。

|双温模式|两次墙钟 / s|墙钟中位 / s|进程 CPU 中位 / s|峰值 RSS 中位 / MiB|相对 A 的配对比值|
|---|---|---:|---:|---:|---|
|A 原单核|45.30、46.27|45.78|45.78|489.1|1|
|C 单核 `--refine`|33.55、33.97|33.76|33.76|439.8|1.350、1.362|
|B 四核 `--refine --workers 4`|22.91、26.60|24.76|48.35|1018.4|1.977、1.740|

[六次记录](paired.json)按 A₁ C₁ B₁ B₂ C₂ A₂ 排列，提速取每对墙钟之比的中位。Ryzen 9 9950X3D、Python 3.10.21、NumPy 2.2.6、SciPy 1.15.3、Numba 0.65.0，单核固定 CPU 8，四核固定 CPU 8–11。每次新进程预热一次 k=0 双温传播，计入建池开销。各次开始和结束的一分钟负载为 3.72–7.16。B 的 CPU 秒除以墙钟为 2.05 和 1.87。两对测量仅覆盖本机暖态。

批量任务优先 C，节约 CPU 秒和内存。单任务追求较短耗时可用 B，代价是相对 A 的 CPU 秒增加约 5.6%，峰值 RSS 约为两倍。两种模式均未减小物理空间，也未拟合实验。

## 数值与物理边界

[双温剖析](profile.json)固定原版 7aaefde0，预热后整段 51.07 s。互易全阶传播 37.52 s，其中求解 23.84 s、投影 10.32 s。相关短闭路 7.88 s，横向弯折 5.60 s。剖析有额外开销，计时基线另测。[五点两温初筛](probe.json)的十个方程中，求解环节中位比为 1.86 倍。该值只用于筛选。

1. 保留[复对称上三角和有符号轨道度量](../reciprocal/README.md)。默认仍用复双精度 zsysv。选择 `refine=True` 后，csysv 在独立复单精度副本上分解，csytrs 复用该因子求修正。原方程 A、右端 s、累加解 y、转置收缩和残差均为复双精度。每次检验 ‖G⁻¹(s−Ay)‖₂ / max(1, ‖G⁻¹s‖₂)，在非对角置换下二范数仍等于逐元素除以 g 后的范数。目标 <10⁻¹³，最多四次修正。若分解或修正失败，发出 RuntimeWarning 并用未改写的原矩阵重解。缺少 SciPy csytrs 时显式报错。近奇点的小残差不能保证小前向误差。
2. 四个线程共享只读角系数，分别处理连续 k 块。短闭路只枚举一次，传播和弯折可与其重叠。每个 k 的平移只生成一次用于各温度的全阶传播，衰减后逐温解方程。按索引还原全部 91 点后才做跨能量的[卫星卷积](../satellites/README.md)，避免分块边缘丢掉低能贡献。单次散射仍与短闭路独立对照。
3. CLI 默认单线程调度，可独立选择 `--workers 1…4` 与 `--refine`。并行模式临时限制整个进程的 BLAS 线程数。该脚本只支持一个活跃预测，多任务请用独立进程，避免进程内同时切换线程数。Numba 内核是串行循环，允许不同 k 并行执行。预热和计时都固定每个内核一条线程。

## 实验判据

[十温正向重算](live.json)的 910 个方程中，最大归一残差 9.993×10⁻¹⁴。与原双精度逐点对照，卷积前后最大 |Δχ| 分别为 8.853×10⁻¹⁴ 和 1.756×10⁻¹⁴。另重算 10 和 11 K，含新 [NSLS 铜箔](../heldout/README.md)。下述命令把警告视为错误，所有预测均无需回退。

[重新提取和评分](scores.json)包括十条单温谱、11 K 减 293 K、两条 APS 及一条 NSLS 扫描各两种能零。17 项两窗 R、Pearson r 和范数比的最大变化为 3.531×10⁻¹⁴。相同损失核下与 FEFF10 相比，7–9 Å⁻¹ 的 R 有 17 项较低，3–9 Å⁻¹ 有 8 项较低，逐项排序不变。两个能零并非两次独立实验。该检验只说明这批输入可安全加速，未修复原来的中段振幅或冷却响应不足。

## 复算

使用项目的 .venv。下面的预测只读取版本库电子表和光学极点。评分另需[原始实验与提取代码](../satellites/README.md)。使用新输出目录，避免覆盖证据。

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
O=$(mktemp -d)
D=docs/spectra_tier2/kgrid
taskset -c 8-11 .venv/bin/python -W error::RuntimeWarning scripts/cu_k_satellite_predict.py "$O/ten.npz" --workers 4 --refine --temperatures 11 50 100 150 175 200 225 250 275 293
taskset -c 8-11 .venv/bin/python -W error::RuntimeWarning scripts/cu_k_satellite_predict.py "$O/held.npz" --workers 4 --refine --temperatures 10 11
.venv/bin/python docs/spectra_tier2/satellites/verify.py "$O/ten.npz" "$O/live.json"
.venv/bin/python "$D/score.py" "$O/ten.npz" "$O/held.npz" "$O/scores.json"
.venv/bin/python -m pytest -q tests/test_cu_k_kgrid.py tests/test_reciprocal*.py
```

[剖析](forward_profile.py)和[初筛](probe.py)需要原版私有接口。[计时程序](paired.py)对旧版检查原始源码和输入哈希，新旧均在独立子进程执行。Linux 主机需可用 CPU 8–11，且已取回基线提交。

```bash
mkdir "$O/base"
git archive 7aaefde0 src/atomx scripts docs/spectra_tier2/satellites/low.json docs/spectra_tier2/dispersion/ip16_32_tf.json docs/spectra_tier2/loss/poles.json | tar -x -C "$O/base"
PYTHONPATH="$O/base/src:$O/base" taskset -c 8 .venv/bin/python "$D/forward_profile.py" "$O/profile.json"
PYTHONPATH="$O/base/src:$O/base" taskset -c 11 .venv/bin/python "$D/probe.py" "$O/probe.json"
taskset -c 8-11 .venv/bin/python "$D/paired.py" "$O/measure" --base "$O/base"
```
