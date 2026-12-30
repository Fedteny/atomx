# 光电子的延迟自能与等离激元发射阈值

[计算入口](../../src/atomx/scattering/electron_gas.py)
`on_shell_self_energy(p_au, kf_au)` 接受可广播的实数组，要求
$p\ge k_F>0$，动量单位 bohr⁻¹。返回相同广播形状的复数组，单位 Ha。
输出是零温、无自旋极化的三维均匀电子气中，按自由粒子色散取壳上的
$\Sigma_x+\Sigma_c^R$。保留费米面常数，不含离子势、Hartree 势或芯孔宽度。
若传播器使用已有的静态交换关联势，调用端需明示势替换和能量零点，
避免重复计入交换。$-\mathrm{Im}\,\Sigma^R$ 为半宽，寿命展宽的全宽是其两倍。

## 极点模型与近似

采用原子单位，$n=k_F^3/(3\pi^2)$，$\omega_p^2=4\pi n$。
借用 [Kas 等的单极点 GW 表述，附录式 25–30](https://arxiv.org/pdf/0709.1732)
中的交换项、损失函数归一与耦合强度。
这里用 $\Omega_q^2=\omega_p^2+\alpha q^2+q^4/4$，
$\alpha=3 k_F^2/5$ 来匹配[三维电子气的长波等离激元色散](https://doi.org/10.1021/jp3113073)。
Kas 等附录采用 $k_F^2/3$ 以匹配低频 Thomas–Fermi 屏蔽。
本模型在大动量下取自由电子反冲极限，未按谱形拟合色散。

令 $\Delta=pq\cos\theta-q^2/2$，$f$ 为 $|\mathbf p-\mathbf q|<k_F$
的占据指示函数。计算的延迟相关项为

$$
\Sigma_c^R=\int \frac{d^3q}{(2\pi)^3}\frac{4\pi}{q^2}
\frac{\omega_p^2}{2\Omega_q}
\left[\frac{1-f}{\Delta-\Omega_q+i0^+}
+\frac{f}{\Delta+\Omega_q+i0^+}\right].
$$

未采用人为的小虚部。单个无阻尼极点没有粒子空穴连续谱，
会在阈值以下给出严格为零的非弹性损失。该结论限于这一模型。
壳上动量依赖给出了均匀背景中的非局域性，未重建晶体的
$\Sigma(\mathbf r,\mathbf r';E)$，也未覆盖 Cu 的真实多峰损失函数、
带间激发或芯孔与光电子之间的干涉。

## 积分与门槛

静态同自旋 Fock 项为

$$
\Sigma_x=-\frac{k_F}{\pi}+\frac{p^2-k_F^2}{2\pi p}
\ln\frac{p+k_F}{p-k_F}.
$$

$p=k_F$ 时直接取 $-k_F/\pi$。记 $s=pq-q^2/2$，
$e=(p^2-k_F^2)/2$，$u=\min(e,s)$。
未占据末态的能量转移区间为 $[-pq-q^2/2,u]$。
以 $d\cos\theta=d\Delta/(pq)$ 完成角向积分，得到

$$
\Sigma_c^R=\frac{\omega_p^2}{2\pi p}\int_0^\infty
\frac{dq}{q\Omega_q}
\left[
\ln\frac{|\Omega_q-u|}{\Omega_q+pq+q^2/2}
+\mathbf 1_{s>e}\ln\frac{\Omega_q+s}{\Omega_q+e}
-i\pi\mathbf 1_{u>\Omega_q}
\right].
$$

发射既要满足能量条件 $e>\Omega_q$，又要满足 $s>\Omega_q$。
后一条件的边界由 $q^2(p^2-\alpha-pq)-\omega_p^2=0$ 的两正根给出。
前一条件截取允许区间的上界。虚部在交集上用 $z=1/q^2$ 的对数原函数求值。
重合端点在 64 个浮点间距内视为零宽。实部在费米角窗分界
$p\pm k_F$、发射区间端点和反冲极值处分段，以 $3t^2-2t^3$ 变换
减弱端点对数奇性。尾部直接积分到无穷。求积不收敛或估计总误差超过
$10^{-8}$ Ha 时拒绝返回。

## 核验

[测试](../../tests/test_electron_gas.py)保留独立数值角积分，未占据部分使用
Cauchy 主值求积，直接对占据角窗积分验证交换，数值积分留数验证虚部。
6 个参照点覆盖费米面、发射阈值上下及低密度反冲限制，
与解析角积分的复数差小于 $6\times10^{-15}$ Ha，测试门为 $2\times10^{-9}$ Ha。
这是同一物理模型中不同数值算法的比较。

| $k_F$ | $p$ | Re Σ (Ha) | Im Σ (Ha) |
|---:|---:|---:|---:|
| 1 | 1 | −0.374996392 | 0 |
| 1 | 1.4 | −0.359845845 | 0 |
| 1 | 1.7 | −0.421658316 | −0.048080687 |
| 1 | 2 | −0.355606655 | −0.135317917 |
| 1 | 4 | −0.152993599 | −0.153944783 |

在 $k_F=1$ 时阈值由 $q=p-1$ 与 $\Omega_q=e$ 相交确定，
$p=1.6390965583$。$p=1.6$ 虽满足 $e>\omega_p$，仍不允许发射。
另取 21 个等比 $k_F$ 和 81 个 $p/k_F$ 的交叉网格，1701 点输出均有限、
虚部非正且费米面虚部为零。可用下列命令重放。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:.
.venv/bin/python -m pytest -q tests/test_electron_gas.py
.venv/bin/python - <<'PY'
import numpy as np
from atomx.scattering.electron_gas import on_shell_self_energy as sigma
kf = np.geomspace(0.05, 5, 21)[:, None]
s = sigma(kf * np.linspace(1, 9, 81), kf)
assert np.isfinite(s).all() and np.all(s.imag <= 0) and np.all(s[:, 0].imag == 0)
print(sigma([1, 1.4, 1.7, 2, 4], 1.0))
PY
```
