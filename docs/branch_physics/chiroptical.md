# PR #105 的奇数阶晶场与手性跃迁

[手性跃迁模块](../../src/atomx/properties/transitions/chiroptical.py) 处理单活性电子在复数 jj 基中的各磁子态。输入为同一径向工作区的实正交归一轨道、按 `(n, κ, 2m)` 排列的基、Hartree 能量和按列排列的正交归一本征矢。调用方负责保证轨道的正交归一、基序、相位和 Hamiltonian 身份一致。不同的芯层优化、截断价空间和实验样品不能视作同一物理体系。

## 原始贡献与后续修正

[Ryan Zhao（@Fedteny）](https://github.com/Fedteny) 在
[PR #105](https://github.com/zezhong-zhang/atomx/pull/105) 的
[原始提交 7c021c44](https://github.com/zezhong-zhang/atomx/commit/7c021c44c6a8979ae6ef3680991bca575ec9b3b4)
中实现了奇数阶点电荷晶场、复数晶场矩阵和相对论 E1/M1 手性跃迁，
包括旋光强度、辐射寿命、CD/CPL 合成，以及 G8–G10 和 C1–C6 物理检验。

[后续集成 b881ab3c](https://github.com/zezhong-zhang/atomx/commit/b881ab3cca839a75355df43419047298cf6ffe51)
在这套实现上补充配体内外分段积分、逐线有符号频率、与筛线独立的布居和绝对谱权重，
并扩展到 C7–C12。复用原分支算例时，速度规改用下面的逐线接口，发射显式指定初态。
[Ce 实验对照与尚未通过的目标](ce.md)记录了集成后模型的适用范围。

## 从晶场到有符号振幅

[点电荷算符](../../src/atomx/methods/csf/crystal_field.py) 的 `point_charge_matrix(..., include_odd=True)` 允许相反宇称混合。它对每个配体的内外区域分别积分，默认排除球对称项。仅在整个电子分布都位于电荷半径以内时，才能直接外推内部展开。晶场和跃迁共同使用 FAC 符号约定的 `reduced_cl_j2`。对所有径向节点之外的单位正电荷，一级势满足
\(R^2 V_1=\hat{\mathbf R}\cdot\boldsymbol{\mu}\)，其中电子的 \(\boldsymbol{\mu}=-\mathbf r\)。倾斜电荷同时检测三个笛卡尔分量及虚部的符号。

- 长波极限用 `dipole_matrices_jj(orbitals, bsp, spinors)` 生成厄米 E1、M1 矩阵，交给 `compute_chiroptical_transitions`。M1 已含小分量造成的抑制，其单位与 E1 同为 \(e a_0\)。
- 有限光子能量用 `radiative_transitions_jj(E, C, orbitals, bsp, spinors, gauge="length")`。改为 `gauge="velocity"` 可独立求速度规。每条线都按 \(\langle l|O|u\rangle\) 收缩，[两个电算符](../../src/atomx/properties/transitions/multipole.py) 对全部轨道项使用同一 \(E_l-E_u<0\)，磁算符使用其绝对值。角因子和轨道网格按本次调用复用，只有频率完全相等时才共享径向算符。
- 检查单个方向时可给 `dipole_matrices_jj` 传有符号 `omega_ha=E_f-E_i`。一般有 \(O(-\omega)=O(\omega)^\dagger\)。固定频率的矩阵无需自身厄米。PR 初版逐轨道能差的 `orbital_energies` 参数已移除。速度规拒绝缺失频率或零频率，不能把简并轨道的贡献直接置零。谱线列表只收录 \(E_u-E_l>\texttt{min_omega_ha}\)，默认阈值为 \(10^{-9}\) Ha。

## 权重、布居与寿命

两向振幅用复共轭联系。对每个已分辨的磁子态对，定义
\(D=|\mu_{lu}|^2+|m_{lu}|^2\)，
\(R=\mathrm{Im}(\mu_{lu}\cdot m_{lu}^{*})\)，
\(g=4R/D\)。令 \(\omega=E_u-E_l>0\)，则
\(f=2\omega D/3\)，
\(A=4\alpha^3\omega^3 D/(3t_{\rm au})\)。
简并度已由显式磁子态体现。任意旋转 Kramers 双重态可能改变单对磁子态的 \(g\)。等布居时应比较完整简并块的 \(\sum R\)、\(\sum D\) 和布居谱，块内 \(g\) 用两者之比计算。

`synthesize_chiroptical_spectrum` 在筛线之外确定归一布居。吸收默认在全部给定能级上按 Boltzmann 分布。发射须指定热化初态子集 `initial_indices`，或提供全空间归一概率向量 `populations`。两种准备方式互斥。暗态和筛掉的态保留其布居。输出 `intensity` 分别为每 nm 的布居加权振子强度或光子发射率，`differential` 为左右差 \(g I/2\)。在强度阈值以上 `g_spectrum` 为左右差的两倍除以总强度。线型按完整波长轴积分为一，有限窗口截掉的面积不重新分配。

`radiative_lifetimes(lines)` 只对输入分支求 \(1/\sum A\)。同时提供 `energies_ha=E` 可要求指定上态在给定空间及频率阈值内的全部向下分支齐全，包括暗线。Ce³⁺ 的 5d 到 4f 子集给出部分辐射寿命，未包含其他辐射及非辐射衰变。

## 验证范围

[测试 C1–C12](../../tests/test_chiroptical.py) 覆盖自由离子速率、中心反演、镜像双重态、斜向晶场、氢原子非对角 M1 闭环符号、混合态频率、筛线和绝对面积等。C12 对共同局域 Coulomb 场中简并的 2s 和 2p₁/₂ 做复叠加，比较其到混合自旋 1s 的复 E1、M1 及非零旋光强度。两种规范直接调用各自的径向算符。

[Ce 算例](ce.py) 单独报告独立线位、规范差和计时。C5 七配位电荷是合成镜像对，镜像对称性只检验算符和统计处理。独立 ΔSCF 轨道、非局域交换和截断的价态空间不满足共同局域场的规范等价前提。该结果不能证明实验 CD/CPL 的绝对符号、振幅或寿命精度。

```sh
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  .venv/bin/python -m pytest -q tests/test_chiroptical.py \
  tests/test_velocity_gauge_full_order.py tests/test_radiative_normalization.py \
  tests/test_transition_conventions.py
```
