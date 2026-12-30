# Cu L₂,₃ 芯损的角度收集和多次非弹性散射

## 判据

假设固定 [Cu LAPW 棒谱](../exciting_2026_12_30/phase2/cu_nio.md) 后，有限 q 顶点和样品内附加低损事件可用两组独立对照区分。固定平行束 200 keV、0–20 mrad 圆孔、932.7 eV 的 L₃ 锚、两边高斯 FWHM 0.5 和 3.5 eV、0.05 eV 分箱。先仅把有限 q 换为偶极极限，再在原有限 q 信号上叠加平均 0.5 次、每次 20 eV 的假设低损。两项皆报原始分箱质量的相对 L1 差，不调参。

先检验角窗可加、解析偶极和独立角积分，相对误差需小于 10⁻¹⁰。零厚度应精确回到原芯损，离散单峰和双峰低损需复现 Poisson 分布和显式逐阶卷积，绝对误差需小于 10⁻¹³。实算要求积分质量相对误差和移出窗口比例均小于 10⁻¹⁰。任一失败即停，不作材料推断。

## 算符和边界

[角窗收集](../../src/atomx/embedding/elnes_transport.py)沿用各边各自的 `ε−μ`，对 L₂ 再加 20.493486 eV。相对论自由电子运动学给出每根棒的入射及出射波数。在原子单位下

\[
k(T)=\sqrt{T(2+\alpha^2 T)},\qquad
x=q^2=(k_i-k_f)^2+4k_i k_f\sin^2(\theta/2).
\]

平行束、轴对称角窗、标量库仑一阶 Born 近似下，按相对强度计算

\[
\int_{\Omega} \frac{k_f}{k_i}\frac{S(q,\omega)}{q^4}\,d\Omega
=\frac{\pi}{k_i^2}\int_{x_{\min}}^{x_{\max}}\frac{S(\sqrt{x},\omega)}{x}\frac{dx}{x}.
\]

将六个轴向的平均作为各向同性近似，在正 q 格点间对 S/q² 随 x 作线性插值，逐段解析积分。超出表域报错。q=0 行存的是长度偶极权重，仅用于独立对照。未检验粗 q 网格的插值误差和完整方向平均。无会聚、衍射、横向相互作用或绝对截面标定。

[驱动](../../scripts/excited_cu_transport.py)先按上述角窗给每根棒赋权，再将高斯在每个能量箱内积分。条件为已发生一次芯损。附加低损单次分布 P 的第 j 项为损失 j 个能量步长的概率，零损峰已剔除。给定平均事件数 μ=t/λ_low，复合 Poisson 核的生成函数为 K(z)=exp[μ(P(z)−1)]。由 K′=μP′K 递推窗口内全部系数。因损失只向高能侧移动，线性卷积可直接记录上界溢出，无回绕、重归一或散射阶数截断。此处忽略其余事件改变出射角和入射能的反馈。μ 只计独立低损，不含芯孔内禀卫星、弹性相干多次散射或再次芯电离。

## 重放

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_elnes_transport.py tests/test_core_elnes.py
.venv/bin/python scripts/excited_cu_transport.py "$d/cu-ae.npz" cu_transport.npz
```

若无被忽略的汇总文件，可按[上游重放步骤](../exciting_2026_12_30/phase2/cu_nio.md)只重算到 `cu-ae.npz`，直接将其作为输入。输出 `loss_eV` 为能量箱中心，`single` 为有限 q 单芯损，`dipole` 为偶极对照，`plural` 为叠加低损后的结果。三者均为相对强度的分箱质量。`low_loss_pmf` 和 `kernel` 从零能移起，`metadata` 保存参数、质量和源码及输入 SHA-256。

## 2026-12-30 实算

[验证](../../tests/test_elnes_transport.py)与上游顶点测试共 17 项通过。输入汇总 SHA-256 为 `bb8d4e9f743022485b618ed96ae33ca7d32ab47718aec12e6283b241d80e1b10`。

|角窗内信号|总质量（相对单位）|相对有限 q 单芯损的 L1 差|
|---|---:|---:|
|有限 q 单芯损|3.981974×10⁻⁶|0|
|偶极单芯损|4.185072×10⁻⁶|5.10%|
|有限 q 加模型低损|3.981974×10⁻⁶|34.11%|

窗口外损失比例 4.52×10⁻¹³，无附加损失的概率 0.606531，质心移动 10.0000 eV，与模型一阶矩 μ×20 eV 一致。这里 20 eV 接近 L₃ 与 L₂ 间隔，单次附加低损可使 L₃ 强度进入 L₂ 窗。这个例子只检验模型响应。两项 L1 差均不能作为实验准确度，仍需同区域、同收集几何的单次低损分布和厚度信息。

后续[实测角窗与低损](../spectra_tier2/eels/README.md)改用另一组 100 kV 会聚束几何，
直接卷积关联低损全核，不从该记录反演厚度或单次损失概率。
