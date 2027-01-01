# Dirac 连续谱的恒定 rV 尾区传播

从 `perf/continuum-coulomb-tail` 的 `d8ad0142` 吸收了宽步传播思想，
在 `c4dfc66a` 的 [积分器](../../src/atomx/numerics/shooting/dirac_integrator.py)
与[连续谱求解器](../../src/atomx/numerics/shooting/dirac_continuum.py)上重写。
没有移入旧分支的势重拟合、近似库仑尾截断、WKB 匹配或 EII 数据重标。

## 数值与物理约束

- 连续谱正能解由 DOUTW 传播至 VINT 最后一个样条结点。只有该段
  `vb=vc=vd=0`，且起点在 Frobenius 原点区以外时才允许复用级数。
  电荷取 `-va[-1]`，`Z_residual` 仅用于布网。VINT 识别终端平台的原有
  数值容差未变，严格恒定指插值后的势，不能据此断言原始势在远处严格库仑化。
- `wide_tail=True` 是单波、批量和可复用上下文的默认值。若
  `k (r_max − r_tail) ≥ N_tail − 1`，即平均自由相位步长至少一弧度，
  沿用逐区间 DOUTW。此条件只用于估算复用机会。粗网格高能试算曾出现
  宽步更慢，故保留此判断及显式 `wide_tail=False` 逐区间对照。
- 每步仍由 DIR0 在原容差下判定收敛。两分量的同一组系数在实际步宽
  `r_end − r_start` 上做 Horner 回填。若发生缩放，同步缩放已写入的内区。
  末步被拒绝后缩步重试，只有全部写出才退出，机器精度下不能前进或对半舍入回原拒步末点时会报错。
  不合并势随半径变化的内部区间，也不改变束缚态节点计数、积分及稠密输出采样器。
- 两点匹配保留 Dirac–Coulomb 两分量行列式、相移符号与能量归一化。
  原有匹配系数相对残差上限 `max(100 eps_tol, 1e-8)` 不变。
  仅最后一个点已到达库仑尾的情况仍只能单点匹配。

## 验证

[回归测试](../../tests/test_coulomb_tail_transport.py)固定
`r_i=100+0.035(i+0.09 i(i−1)/(32×31))`，`i=0…32`，
初值 `(P,Q)=(1,0)`，能量 7350 Ha，κ = −1，电荷 1，容差 1e−11。
在旧分支 `58c2b143` 实测第 32 号点未写入，等间隔对照正常。
本实现用 SciPy DOP853 对照两种网格的每个点，绝对误差低于 2e−10。
另用独立非均匀内部节点、非零小分量和触发重缩放的种子验证两分量。
这些检验独立于构造插值或求积所用的节点，避免在重合节点上自证。
负例包括畸变的末点小分量、非恒定终区和无法前进的步长。

[复算脚本](tail.py)与[原始数据](tail.json)记录了源文件散列与三轮 ABBA。
固定 40 a₀、26515 点、1e−10，取 `rV=−1` 与
`rV=−17−9 exp(−r/0.3)`，κ 取 −1、1、−2、5，能量取
0.1、10、150、7350 Ha，共 32 波。预定门限为两分量逐波最大差除以
同一分量峰值、相移差绝对值和匹配残差均小于 1e−8。全部通过。

| 指标 | 逐区间 | 宽步 |
|---|---:|---:|
| P、Q 与逐区间最大相对差 | 0 | 2.79e−9、2.82e−9 |
| 相移最大差 (rad) | 0 | 2.59e−9 |
| 双点系数相对残差最大值，独立 2×2 线性求解 | 2.22e−10 | 5.78e−11 |
| 纯氢库仑相移最大绝对误差 (rad) | 2.21e−9 | 3.98e−10 |

## 端到端 E1 辐射复合

CPU 10 单核、单 worker、BLAS 单线程。各路径预热一次，计时三轮
ABBA，各六次取中位数。每次重建 B 样条基态、清除连续谱网格缓存、
准备势和样条、求解并归一化连续谱、收缩 E1 矩阵元并按 Milne 关系计算截面。
程序导入与首次 JIT 不计时。连续谱列包含准备、匹配、归一化，属于总耗时的一部分。

| 通道 | 连续谱 ms | 含基态总墙钟 ms | 进程 CPU ms | 总加速比 | 截面最大相对变化 |
|---|---:|---:|---:|---:|---:|
| H⁺ → H 1s | 60.80 → 31.43 | 343.07 → 313.24 | 343.04 → 313.21 | 1.095× | 2.65e−10 |
| Fe²⁵⁺ → Fe²⁴⁺ 1s² | 60.72 → 61.82 | 103.65 → 105.83 | 103.65 → 105.81 | 0.979× | 1.17e−10 |

进程峰值 RSS 为 268500 KiB。首轮一分钟平均负载最高 9.43，超过
预设上限 8，计时作废。上表复测最高负载 7.82，最低 CPU/墙钟比
0.99976，高于门限 0.95。保留了 Fe 宽步的一次 148.6 ms 离群值。
Fe 没有观察到加速。分开剖析时 8000 点中恒定尾区从下标 7179 才开始，
24 次外向函数求值中有 10 次需高精度特殊函数，匹配成本主导。
不因该结果放宽精度。另试 512 点分块 Horner 回填，五个探针均慢于
逐点 Horner，未采用。

氢用 26515 点、20–200 eV 共 24 点，与非相对论 Stobbe/Milne 解析参考
最大相对偏差 0.07864%，门限 1%。铁用 8000 点、残余离子局域交换模型，
取 [sfac 外部理论](../../benchmarks/results_fac_pi_rr.csv) ILEV 0→1
全部六点，最大相对偏差 4.7441%，门限 15%。两面板均沿用 50 a₀，
不做能量平移、强度拟合或更换实验标尺。两者都不是独立实验谱。
这些测试约束数值误差与理论一致性，不能证明对实验的误差改善。

## 回归范围与复算

下列十个测试文件最终合计 412 项通过。额外运行
`tests/test_fac_dw_benchmarks.py` 时前四项通过，在 EII 实算期间达到
112 秒预算。加入单 ULP 拒步保护后，按原阈值和原参考复跑该文件，
7 项全部通过，总计 215.75 s，其中 EII 实算准备 211.27 s。
此处的测试耗时仅记录回归资源需求。

在仓库根目录运行，按本机可用逻辑 CPU 选择亲和性。

```sh
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
taskset -c 10 .venv/bin/python docs/branch_physics/tail.py > /tmp/atomx-tail.json
taskset -c 8-11 .venv/bin/python -m pytest -q \
  tests/test_coulomb_tail_transport.py tests/test_pi_rr_vs_fac.py tests/test_scattering_models.py \
  tests/test_dirac_continuum_shooting.py tests/test_dirac_dense_output.py tests/test_dirac_coulomb_reference.py \
  tests/test_scattering_spectroscopy_consistency.py tests/test_explicit_ci_photoionization.py \
  tests/test_xfel_ci_continuum.py tests/test_auger_continuum_cache.py
```
