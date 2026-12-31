# Ne 闭壳层 MBPT(2)

## 固定协议

基线 `6a5a5b3e1c0f363e79755b6673bcbe1a3efa9526`。先剖析完整 `mbpt2_energy`，检验相同角通道反复逐对计算 6j、径向矩阵构造与虚轨道对角化各自占比。优先消除最耗时的重复收缩，若两次候选都不能稳定加速，保留原路径与实测原因。固定 Ne Z=10 点核，无 Breit/QED，非局域 HF，动能平衡，ns=80，ks=7，SCF 容差 1e−8。计时排除相同的上游 SCF，包含 V^N 虚空间构建、全部 10 个占据对与 ℓ≤4 的全部虚轨道及多极阶数，禁止修改原门槛和舍弃小振幅。预估九个 κ、各不超过 80 个电子态，原版四类径向积分及转置按 7 阶、80² × 8² 个 double 约 175 MiB，工作预算 2 GiB，单核 4，BLAS 和 Numba 单线程。

接受要求为 κ 列表、逐 κ 虚态数和占据对标签精确相同，总 E2 和逐占据对 E2 的 rtol=1e−11，atol=1e−13 Ha。独立检查有符号交换干涉、逐项输出和 He 回归。此项是同一物理模型的数值验证，不代表实验谱的一致性。

矩阵自能的附加对照采用 Na⁺ 闭核，Z=11，ns=60，ks=7，动能平衡，非局域 HF，SCF 容差 1e−8。V^N 正交补最低两个 κ=−1 自旋轨道作为外态，κ=−1,+1,−2,+2,−3 各取最低八个 50 Ha 以下虚态。假设二空穴一粒子图反复构造非对角径向矩阵的开销显著，尝试相同的精确双线性分解。保持极点数和位置，逐个比较残量矩阵与 E=ε₁+0.071 Ha 处的 Σ、Σ′，rtol=1e−11，atol=1e−13。若不能保持此约定，保留原方式。此对照不计入 Ne 的加速比。

## 观测和改动

原版 Ne 在上述 680 个虚轨道上有 673957 个角选择允许的无序轨道对项。热态 `cProfile` 计 2.749 s，其中 `_mbpt2_pair_contribution` 自耗 2.247 s，53 次径向双线性构造累计 46 ms，虚空间构建 42 ms，287 次 Slater 表乘法 24 ms。剖析带有 Python 调用开销，正式时间看[交替复测](README.md)。

1. 每个占据壳的直接场仅构造一次，每个允许的交换阶数仅构造一次，分发给相同参考态的各 κ。每个 H 的加法顺序与单 κ 相同。Ne 的直接场调用从 36 降到 4，交换场从 43 降到 22。各 κ 的 H、S 同时在内存中，额外存储上界为每 κ 的 8 ns² 个 double，求解后立即释放。
2. 用 `build_slater_rk_bilinear(..., factored=True)` 将每个实源外积作用在已有的精确近场元和分离矩上。源轨道不同时，PP、QQ 均须完整保留上下三角，不能从半矩阵镜像。几何缓存按完整或对称布局区分，轨道值只在当前求解中使用。共享函数默认保留原算法。
3. 每个 κ 只准备一次 P、Q、ε 列表。对固定 (a,b,κᵣ,κₛ) 构建按 k 的 X 表并复用到全部 J。每个轨道对的振幅仍为 `V_J(abrs) − (−1)^(jᵣ+jₛ−J) V_J(absr)`，平方前保留符号。同 κ 的交换表直接转置。无序对掩码、同态因子及 |Δε| < 1e−10 Ha 排除规则不变。求和顺序改为通道内数组归约，逐项回调仍按原顺序发出。Ne 的 GEMM 表调用从 287 降到 227。
4. 曾试用分解形式替换 Fock 的交换收缩，Ne 总能改变量从约 1.24e−14 增至 2.76e−13 Ha。保留了原有 Fock 收缩与加法顺序，避免本征问题放大舍入差。未改变筛选、相位、虚空间或误差预算。

## 带符号的矩阵自能

原版 Na⁺ 热态剖析 164 ms，608 次 `_rkb_bilinear` 占 55 ms。单换为分解矩收缩后，完整入口单次探测约 116 ms，对照 115 ms，未见收益。对实自旋轨道，第二个径向坐标上的点乘满足 `Rᵏ(a b, r c) = Rᵏ(a b, c r)`。故 2h1p 图可固定占据态 c，一次收缩全部虚态 r 和占据态 b，径向块构造降到 160 次。只对径向积分使用这个等式。角标签、外态相位、两个图的归一化和逐项记录顺序保持原样。2p1h 的虚态平方表只保留当前占据伙伴，2h1p 交叉表按当前外态、占据伙伴和多极阶数惰性分配，每表为 n占据 × n虚态 个 double。

在独立进程中切换源码，以 [prepare_matrix](mbpt.py) 固定上游后调用 `call()` 两遍，第二遍从入口到返回计时，`extract` 在计时外。单核 4、BLAS/Numba 单线程，起止负载 6.29，CPU/墙钟均约 1。该附加对照用同一个已收敛参考完成两遍调用。主验收使用 [paired.py](paired.py) 的重新准备规则。

| 臂 | 墙钟 ms | CPU ms | 峰值 RSS MiB |
|---|---:|---:|---:|
| A₁ | 124.73 | 124.73 | 240.0 |
| B₁ | 80.13 | 80.13 | 250.8 |
| B₂ | 84.04 | 84.04 | 251.2 |
| A₂ | 122.69 | 122.68 | 240.2 |

两对分别为 1.56×、1.46×，峰值 RSS 增约 11 MiB。1464 个极点逐项相同，残量矩阵最大绝对差 6.78e−20 Ha²，Σ 差 5.42e−20 Ha，Σ′ 差 3.25e−19。单核、小外态空间的结果不能外推到大核、多外态、复自旋轨道或实验精度。

## 回归与限制

`tests/test_mbpt2.py` 用普通与动能平衡基比较四块完整积分，另用标量 `_pair_v_J` 独立检查每个有效项、相位、归一化和零分母排除。`tests/test_mbpt_matrix.py` 逐项核对多占据壳的两类图，包括零残量、非对角元和全部极点。原有磁量子数显式收缩、外态反号、导数和 He 文献门继续独立执行。

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 \
taskset -c 4 .venv/bin/python -m pytest -q tests/test_mbpt2.py tests/test_exchange_factors.py \
  tests/test_convol.py tests/test_pair_ladder.py tests/test_closed_shell_fock.py \
  tests/test_nist_levels.py::test_ar_mbpt2_correlation_energy_is_physical \
  tests/test_mbpt_matrix.py tests/test_mbpt_transitions.py tests/test_ci_mbpt_sigma1.py \
  tests/test_mbpt_sigma2.py
```

联合复测通过 129 项，另 1 项为预期失败。Ar I 原有 |E2| < 0.35 Ha 的严格预期失败仍保留，见[原诊断](../test_audit/PHYSICS_ar_mbpt2.md)。本次验证没有将相关能解释为实验谱误差。

## 参考适配与发布验证

[AMBiT 对照的 Atomx 适配器](../atomic_external_benchmark_2026_10_11/ambit/atomx_action.py)以固定伙伴替换径向表。初版整批传入占据集会破坏这个旧入口。发布版让每个固定伙伴仍独立接收回调，径向表的两个轴可以不同。以原 [19 轨道和 37350 积分](../atomic_external_benchmark_2026_10_11/ambit/fresh_inputs001/matched_sigma_results.json)重放，27 个矩阵元的两个图、总和与坐标均与原版逐位一致。这里重放了 Atomx 端，未重编外部软件。上面独立复测属于接口修复前的诊断。最终源码和计时以[联合记录](results.json)为准。

复用联合说明的目录。额外需要原始本地 `fresh_inputs001/radial_inputs.npz`，SHA-256 为 `ca92224e70c6b85f6d25a634d6749161eaaf13076417ca3497274f2b06c6ae11`，该文件未纳入 Git。

```bash
R="$PWD/docs/atomic_external_benchmark_2026_10_11/ambit"
for arm in base candidate; do
    PYTHONPATH="$O/$arm/src:$O/$arm" .venv/bin/python "$R/atomx_action.py" "$R/fresh_inputs001" "$O/$arm.json"
done
.venv/bin/python -c 'import numpy as np, sys
a, b = [np.load(p)["output"] for p in sys.argv[1:]]
assert a.shape == (27, 6)
np.testing.assert_array_equal(a, b)' "$O/base.npz" "$O/candidate.npz"
```
