# 从分支到实验谱的核验

基线为 `c4dfc66a`。本轮在同一 Python 3.10 环境中比较了三个问题。
**N₂ 无泵谱形有改善，峰位和 Ce 绝对能标仍未通过。** 手性、强场和库仑尾各有独立数值对照。

| 计算 | 实验或独立参照 | 实际墙钟范围 |
|---|---|---|
| [奇数阶晶场与手性跃迁](chiroptical.md) · [Ce 实算](ce.md) | Ce IV 三条实测线的波数低 12.5%–13.2%。Ce:YAG 首两带在 O₈ 含球项模型中高 53.1%、26.6%。合成镜像和局域氢两规通过 | 24 态合成 Ce 模型，从四次 SCF 到发射谱，单进程逐配体 4.426 s，四进程批量 2.071 s |
| [振电与 Floquet RIXS](rixs.md) | 无泵 N₂ 六条扫描平均 r 从 0.771 到 0.907，21 个实验峰窗的 MAE 从 28.12 到 31.07 meV。联合泵浦路径缺同条件实验 | N₂ 六条从读表到相干谱评分 3.724 ms。另一个合成强场算例 129 点从 32.636 到 1.516 ms |
| [连续谱库仑尾](tail.md) | DOP853、Stobbe/Milne 和 sfac 数值及理论对照，辐射复合截面改变低于 2.66×10⁻¹⁰。未建立独立实测精度 | 含基态 H 343.07 → 313.24 ms，Fe 103.65 → 105.83 ms。Fe 未加速 |

![气相氮六个入射能量的实验点、相干 KH 和非相干两步对照](n2.png)

黑点来自 [Kjellsson 等，Phys. Rev. A 103, 022812，图 3 右板](https://doi.org/10.1103/PhysRevA.103.022812)，按 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) 数字化并扣除各行背景。
[作图程序](plot.py)对各条曲线除以自身窗内最大值仅供显示，未移动能量轴。
右上角 r 由橙色虚线的两步近似到绿色实线的相干计算。保留了 401.35 eV 的退化。
401.75 eV 的弹性峰改善明显，但损失 0.3–1 eV 仍有多余强度。
[另取能损 0.15–3.0 eV](rixs.md#去掉零能损附近后优势还有多大)后，平均 r 仅从 0.867 增至 0.882，
401.75 和 401.35 eV 两条均退化。原全窗增益对弹性区敏感。
这组数据取自同一论文的六次扫描，仪器与分子常数取自论文，没有使用谱形拟合参数。

## 取舍与适用范围

- [Ryan Zhao 的 PR #105](https://github.com/zezhong-zhang/atomx/pull/105) 取自 `7c021c44`。
  保留奇数阶、复数晶场、E1/M1 及测试，修改配体外径向积分、逐线光子频率和初态准备。
  稀疏实数 CI 支持跨 κ 的实奇阶，遇到虚部显式拒绝。复数手性计算使用单电子矩阵。
- 从 `perf/continuum-coulomb-tail` 提取恒定 rV 尾区复用幂级数的思路，重写末步拒绝重试。
  保留主线的双分量匹配、势与参考数据。吸收 `docs/frozen-ci-negative-result` 的
  [Fe XVII 负结果](../HPC_NUMERICS_RESEARCH_2026-09-27.md)，未重新启用变慢的冻结 CI。
- 已在主线历史或现行实现中的组态、壳层容量、CI 求解器和谱学改动保留主线实现。
  本地未跟踪的 `driven.py` 和 `vibronic.py` 纳入审查并修正相位、坐标变换、截断和出射能边界。
  联合接口限单色泵浦和流形内共享振动基。未发布本地其他脉冲、电离和 Volkov 草稿。
- [回归](../../tests/test_branch_validation.py)将两个 Ce 目标、逐条 N₂ 无退化和峰位目标分别列为严格预期失败。
  数据读取、数值一致性和收敛检查在这些断言之外运行。任何目标意外通过都要求复核。
  [实验谱库](../experimental_spectra/README.md) v1 的计数未变，本轮增量单独冻结为
  [Ce 观测](ce_lines.json)与 [N₂ 六条曲线](rixs_n2.csv)，避免把图中点值当作实验原始计数。

## 离线复现

各分项记录输入、线程、收敛和逐次耗时。下列命令在仓库根目录运行。

```sh
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_crystal_field.py tests/test_point_charge_matrix.py \
  tests/test_chiroptical.py tests/test_branch_validation.py tests/test_branch_rixs.py \
  tests/test_floquet_cluster.py tests/test_coulomb_tail_transport.py
MPLBACKEND=Agg .venv/bin/python docs/branch_physics/plot.py
```

## 后续优先级

1. 固定气相 4f、5d 匹配，引入共同正交空间的芯价关联和相容跃迁流，分离自由离子重心、两规差及局域晶场贡献。
2. 用实测掺杂几何、晶格嵌入和配体杂化复算 Ce:YAG，另用具可靠绝对构型的单一手性材料测 CD/CPL。
3. 逐条检查 N₂ 高失谐时额外强度和峰位，区分仪器与模型误差。用有泵及关泵配对数据验收侧带。
4. Fe 先量化精确外向函数的开销和误差上界，保留高精度回退与相移约束。
