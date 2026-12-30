# 从光学损失函数到光电子多极点自能

[计算接口](../../src/atomx/scattering/many_pole.py)将零动量光学损失函数
$L(\omega)=-\operatorname{Im}\epsilon^{-1}(0,\omega)$ 转为有限动量的延迟自能。
采用 [Kas 等的多极点框架](https://doi.org/10.1103/PhysRevB.76.195116)，
极点权重和频率按[预印本式 5–8](https://arxiv.org/pdf/0709.1732)求得。
默认 `dispersion="high_frequency"` 延续[电子气模型](self_energy.md)的高频长波系数 3/5，
下文原有计算均采用该值。`dispersion="thomas_fermi"` 使用原文式 (2) 的 1/3。
[Cu 相移脚本](../../scripts/cu_k_solid.py)在给定光学输入时支持 `--dispersion thomas_fermi`。
切换时须重算费米面扣除、实传播动量、消光和站点相移，见[实验对照与重放](../spectra_tier2/dispersion/README.md)。

## 输入与求积

`loss_poles(energy_Ha, loss, bins=32)` 返回极点能量（Ha）和无量纲静态权重。
能量需严格递增，损失需非负。若含零能量样本，要求 $L(0)=0$。
正能量首尾之间按对数等距分区，第一区间延伸到输入下界。
若只有原点与一个正能量点，改用等宽区间。
对每个区间 $I_i$ 内的分段线性插值函数，逐段解析积分：

$$
g_i=\frac2\pi\int_{I_i}\frac{L(\omega)}{\omega}\,d\omega,\qquad
g_i\omega_i^2=\frac2\pi\int_{I_i}\omega L(\omega)\,d\omega.
$$

跨分区界面的线段先插入分界点，严格零权重的分区不生成极点。
在首段 $[0,h]$ 上，反频积分的值为 $L(h)$。保留有限窗内两矩，
不作重归一、不拟合 Drude 项，也不外推高能尾部。金属全谱的静态权重和应为 1，
有限窗或带内项缺失会破坏费米面附近交换项与相关项的斜率抵消。
如果另行补谱或改变权重，需重新报告两矩及费米面参考值。

`many_pole_self_energy(p_au, kf_au, omega_Ha, strengths, *, dispersion="high_frequency")` 接受同一组光学极点及
可广播的实动量 $p\ge k_F>0$（bohr⁻¹），返回复数自能（Ha）。

$$
\Omega_i^2(q)=\omega_i^2+c k_F^2 q^2+q^4/4,\qquad
\Sigma^R=\Sigma_x+\sum_i g_i\Sigma_{c,i}^R.
$$

这里 $c=3/5$ 或 $1/3$，取决于色散选择。每极动态项的分子含 $\omega_i^2$。所有极点共用费米球和一次 Fock 交换。
保留费米面常数。本文初始 Cu 算例以每个原子一个传导电子确定 $k_F$，
这与光学谱可包含多个能带贡献相容。传播器以
$\Sigma^R(p)-\Sigma^R(k_F)$ 替换原单极点动态修正。
零动量光学数据不能唯一确定有限动量损失，本模型也没有求晶体自能矩阵或芯孔干涉。

## Cu 光学输入与数值核验

[Cu 光学入口](../../scripts/cu_k_optical.py)的 2401 点网格从 0 至 5.997501041 Ha，
6 Ha 为未取样上界。下表的有效电子数为
$N_\mathrm{eff}=V_\mathrm{atom}\sum_i g_i\omega_i^2/(4\pi)$，
$V_\mathrm{atom}=a^3/4$ 用 bohr³。Simpson 列为原始网格的独立积分，
分段线性列分别用 32 和 64 区间计算，在表中精度下一致。

| k 网格 | 反频矩，Simpson | Σg，分段线性 | 有效电子数，Simpson | 有效电子数，分段线性 |
|---|---:|---:|---:|---:|
| 12³ | 0.99912801 | 0.99913611 | 7.24565937 | 7.24565929 |
| 16³ | 0.99900361 | 0.99901295 | 7.13337677 | 7.13337671 |

12³ 的 32 极点和 16³ 的 32、64 极点三个快照重放中，极点、权重、
以及 Cu 冻结网格上扣费米面后的复自能与传播输入的最大差均为 0。
有效电子数是有限窗光学权重。两矩在分区改变下保持一致，
仍需分别考察自能和光谱对分区、能量窗及布里渊区取样的收敛。

[多极点测试](../../tests/test_many_pole.py)独立对两个矩逐区间求积，
并检验零损失区间、非单位权重和、交换仅计一次及单极点极限。
[单极点测试](../../tests/test_electron_gas.py)另以角向 Cauchy 主值核对相关项。
共享径向核改动前后，单极点原入口的以下两组数组按小端 complex128、
C 顺序计算的 SHA-256 完全相同。Cu 极点先求平方根再输入新接口时，
与原入口的最大复数差为 $3.2\times10^{-16}$ Ha 以内。

| 核验 | SHA-256 |
|---|---|
| 原 electron_gas.py | `54bad35085847111c8d188224f91c770c6dcb21ed532f3eca4d241f40f3d4d33` |
| 抽出单极动态项后的 electron_gas.py | `52142af9ac2d4332c40ad5dcff83c8599fd1b79863c62f1884a78960991661dd` |
| Cu 费米面及 61 个动量的原入口输出 | `44a0160e72a314dbee3879938dfc2fef0a7a948fe889594e0580edc6ca1c34ab` |
| 21 × 81 电子气扫描的原入口输出 | `ad4966a04ddcc0a1c624fb986a287c0a0edf64886008a084fc982b1a1b25c52f` |

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:.
.venv/bin/python -m pytest -q tests/test_electron_gas.py tests/test_many_pole.py
.venv/bin/python - <<'PY'
import hashlib
import numpy as np
from scripts.cu_k_solid import A, BOHR, GRID
from atomx.scattering.electron_gas import on_shell_self_energy as sigma
def digest(array):
    return hashlib.sha256(array.astype('<c16').tobytes()).hexdigest()
kf = (3*np.pi**2 * 4 / A**3)**(1/3)
print(digest(sigma(np.r_[kf, np.hypot(GRID*BOHR, kf)], kf)))
kf = np.geomspace(0.05, 5, 21)[:, None]
print(digest(sigma(kf*np.linspace(1, 9, 81), kf)))
PY
```
