# Cu K 内禀激发与往返轨迹干涉

**判定为负，保持生产谱不变。** 冻结 [3/5 色散与十温度基准](../exafs/README.md)，
只改 8 Å 内的两段回路。引入点芯孔后，十温度的全窗残差都减小，但十温度的
相关系数都下降，冷却差谱残差增大。按同一谐振子模型保留芯孔与光电子的
交叉项后，[预先约定](protocol.md)的十个实验条件全部失败。32→64 极点的复指数
稳定性也未通过。这里拒绝的是这套规定轨迹近似与原传播器的组合。结果无法
说明真实干涉可忽略，也不能据此把点孔的零损失权重用作常数 $S_0^2$。

## 动态项与原传播器的分工

光学输入沿用 16³ 网格的[有限窗多极点](../../cu_k_solid/many_pole.md)，
[32 与 64 极点快照](poles.json)同时固定光学原档及电子档 SHA-256。
以 [Cu 间隙电荷](../../cu_k_solid/metrics.json)确定
$k_F=0.9755008937\ \mathrm{bohr}^{-1}$。用 32 极点及原内势重新调用
[体传播器](../../../scripts/cu_k_solid.py)，与[冻结电子档](../production/ip16_32.json)
的实动量 $p$、电子衰减 $\kappa_e$、1s 寿命衰减 $\kappa_c$ 和极点档的
$k_F$ 逐项相同。它已包括相对于费米面的壳上 GW 自能，芯孔寿命宽度
FWHM 为 1.729 eV。以下不再加电子平均自由程、寿命或静态能移。

[Kas 等 2007 式 11–16](https://arxiv.org/pdf/0709.1732#page=12)
给出 EXAFS 路径相量和多极点卫星权重。[Kas 等 2016 式 5–12 与附录 A](https://arxiv.org/pdf/1604.06829#page=3)
讨论粒子与空穴的累积量分解、静态能量参考及反冲问题。下面采用前者式 15
的点孔强度，并自行推导**有限时间往返轨迹**的干涉。此近似用相同的规定轨迹
明确划分三项，未实现前者式 16 的量子反冲或完整有效谱函数。

### 点孔极限

下文以原子单位计算，$q$ 为转移动量，$\omega_i$ 为零动量极点，
$g_i$ 为无量纲静态权重。定义 $\int da\,f=\sum_i\int_0^\infty da_i\, f_i$。

$$
\alpha=\tfrac35 k_F^2,\qquad
\Omega_i^2=\omega_i^2+\alpha q^2+q^4/4,\qquad
da_i=\frac{g_i\omega_i^2}{\pi\Omega_i^3}\,dq.
$$

时间 $\tau$ 内，静态弛豫能已从相位扣除，点孔指数为
$H(\tau)=\int da\,(\exp(-i\Omega\tau)-1)$。独立振子真空下 $\exp H$
为归一的复合泊松特征函数，$\tau=0$ 时等于 1。零损失权重为
$Z_h=\exp(-a)$，$a=\int da$。一阶矩可令 $q=\sqrt{2\omega_i}\,u$
化成四次有理积分得到

$$
M_1=\int\Omega\,da=\sum_i\frac{g_i\omega_i}{2\sqrt{\omega_i+\alpha}}.
$$

| 极点数 | $\sum g_i$ | $a$ | $Z_h$ | $M_1$ (eV) | 逐极点一阶矩绝对误差和 (Ha) |
|---:|---:|---:|---:|---:|---:|
| 32 | 0.999013 | 0.332928 | 0.716821 | 8.936502 | 5.34×10⁻¹⁷ |
| 64 | 0.999013 | 0.333114 | 0.716689 | 8.920919 | 4.16×10⁻¹⁷ |

$M_1$ 相对零损失峰定义，不能再平移边位。有限光学窗及分箱并未解析金属
零能连续谱或边奇点，$Z_h$ 仅为这个离散模型的量。

### 干涉的符号与扣除项

令 $v=p$，$\tau=2R/v$，$\mathbf r(t)=\hat{\mathbf z}v\min(t,\tau-t)$，
$\rho_{\mathbf q}(t)=1-\exp(i\mathbf q\cdot\mathbf r(t))$，角括号表示对
$\mathbf q$ 方向平均。对线性驱动谐振子真空振幅做时间排序，并减去瞬时
静态弛豫相位，每份振子权重的指数为

$$
\frac{dC[\rho]}{da}=
-\Omega^2\int_0^\tau dt\int_0^t ds\,e^{-i\Omega(t-s)}
\langle\rho(t)\rho^*(s)\rangle
-i\Omega\int_0^\tau dt\,\langle|\rho(t)|^2\rangle .
$$

取 $\rho=1$ 得点孔指数。展开电荷差得 $C=H+E+X$，其中 $E$ 为纯光电子，
$X$ 为交叉项。定义 $u=qR$、$b=\Omega R/v$、
$\Delta f=f(b+u)-f(b-u)$、$\mathrm{Cin}(x)=\int_0^x (1-\cos y)dy/y$。
用 $\langle e^{i\mathbf q\cdot\mathbf r}\rangle=j_0(qr)$ 分别积分两程得到

$$
\frac{dX}{da}=i\Omega\int_0^\tau j_0(qr(t))
\left(e^{-i\Omega t}+e^{-i\Omega(\tau-t)}\right)dt
=\frac{2ib e^{-ib}}{u}
\left(\cos b\,\Delta\mathrm{Si}+\sin b\,\Delta\mathrm{Cin}\right).
$$

$u=0$ 时 $X=-2H$、$E=H$，同位置的中性对完全相消。任意轨迹满足
$\operatorname{Re}dC/da=-\langle|\Omega\int_0^\tau e^{-i\Omega t}\rho(t)\,dt|^2\rangle/2\le0$。
[测试](../../../tests/test_cu_k_intrinsic.py)独立积分角度和两个时间变量，
核验复交叉项、纯电子模方及中性极限。只用 $\operatorname{Re}E$ 审计振幅。

已有 GW 的传播项保留一次。新增指数取 $D=C-E=H+X$，在代数上消去同一
规定轨迹中的纯电子项。$\exp D$ 是两个振幅的比值，模可大于 1，本身不具备
概率解释。无芯孔时 $D=0$。这种替换并未证明轨迹模型与 GW 微观等价。

令 $P_j(k,T)$ 为第 $j$ 壳完整复往返幅，包含壳简并度、吸收原子 $p$ 通道
相位、出入平移矩阵和散射 $t$ 矩阵的 $p$ 通道平均迹，已乘
$\exp[-2R_j(\kappa_e+\kappa_c)-2p^2\sigma_j^2(T)]$。该处 $R_j$ 和
$p$ 分别以 Å 和 Å⁻¹ 计。归档 $p$ 乘以每 bohr 的 Å 数即为上文的原子单位
速度。正向传播相位取 $+2ipR_j$，正能量损失一阶展开得到 $-i\Omega\tau$。
保留原有高阶多次散射，并按有符号差分求谱

$$
\chi'=\chi_{\rm base}+\operatorname{Re}\sum_{j=1}^9 P_j[\exp(D_j)-1].
$$

仅芯孔消融取 $D=H$。原谱中的全部 176 条二段路径都参与替换，未叠加弯曲项。
九壳实部之和与独立闭路枚举的最大差为 $1.19\times10^{-15}$。

## 数值误差与模型误差

- 同时把 $q$ 截断 16 提到 32 bohr⁻¹、分段 Gauss 阶数 20 提到 24，
  九壳 61 点的 $H,X$ 最大复差分别为 $5.29\times10^{-7},1.17\times10^{-6}$。
  令 $P=\sum_i g_i\omega_i^2/\pi$，用 $\Omega\ge q^2/2$、
  $|j_0(x)|\le\min(1,1/|x|)$，在 $QR\ge1$ 时可界定剩余尾部为
  $|H_{>Q}|\le16P/(5Q^5)$ 和
  $|X_{>Q}|\le4P[1.25+\ln(QR)]/(vQ^4)$。细网格下全体路径的上界分别为
  $3.42\times10^{-8}$ 和 $5.64\times10^{-6}$。此界仅约束高动量区间。
- 速度与传播固定，32→64 极点在 $k=3,6,9$ Å⁻¹ 上的最大复差为
  $0.01095,0.02149$，均超过 0.01。两矩稳定未保证有限时间相量稳定。
- 同一轨迹模型的 $\max|\exp(C)|=0.75092$。替换纯电子部分后
  $\max|\exp(-2R\kappa_e+D)|=0.95961$。全网格中
  $|\operatorname{Re}E+2R\kappa_e|$ 最大为 1.864。第一壳的差异如下。

| $k$ (Å⁻¹) | $-2R\kappa_e$ | 轨迹 $\operatorname{Re}E$ | $\lvert\exp D\rvert$ | $\operatorname{Im}D$ (rad) |
|---:|---:|---:|---:|---:|
| 3 | −0.31433 | −0.83280 | 1.31404 | 0.27080 |
| 6 | −0.52157 | −0.52140 | 1.09759 | 0.21843 |
| 9 | −0.33454 | −0.32272 | 1.03692 | 0.16283 |

尤其在低 $k$，同一轨迹的纯电子衰减远强于原 GW。交叉项抵消的对象和最终
保留的传播器不一致。轨迹还忽略量子反冲、泡利阻塞、速度的能量导数、实际
1s 形状因子、有限动量晶体屏蔽矩阵、损失能超过可用动能的阈值以及高阶路径
的动态干涉。以上限制无法靠本次数据逐一归因。下一步应先在相同反冲、
占据和能量参考下检验电子与空穴的联合核，再考虑修改生产传播。

## 冻结实验对照

[铜箔十温谱](https://doi.org/10.5281/zenodo.15127434)和
[APS 13-ID-E 独立扫描](../../cu_k_solid/aps.md)沿用既定处理。
记 $z=k^2\chi$，$y$ 为实验目标，$r$ 为 Pearson 相关系数，
$R=\|z-y\|^2/\|y\|^2$，$A=\|z\|/\|y\|$。全窗为 3–9 Å⁻¹，高段为
7–9 Å⁻¹。所有三元数组均按**基线、仅芯孔、芯孔加交叉项**排列。

| 对照 | 全窗 $r$ | 全窗 $R$ | 高段 $R$ | 高段 $A$ |
|---|---|---|---|---|
| 11 K | .93888 / .93092 / .87428 | .16111 / .13552 / .35644 | .26407 / .20181 / .50096 | 1.24641 / .98871 / 1.32804 |
| 293 K | .95862 / .95553 / .90521 | .13509 / .09009 / .32037 | .30321 / .15202 / .56087 | 1.35723 / 1.05648 / 1.44465 |
| 11 K 减 293 K | .88513 / .86458 / .81281 | .24169 / .25383 / .42616 | .29356 / .30433 / .49553 | 1.10588 / .89423 / 1.17944 |
| APS 导数边 | .84248 / .85267 / .75087 | .40896 / .27531 / .71016 | .47572 / .27894 / .81265 | 1.40488 / 1.09357 / 1.49537 |
| APS 表头边 | .76075 / .77384 / .65737 | .56727 / .40981 / .89184 | .56806 / .37439 / .92406 | 1.37742 / 1.07220 / 1.46615 |

## 重放

[脚本](../../../scripts/cu_k_intrinsic.py)输出[无权重预测](predictions.csv)、
[每壳复指数和纯电子实部](exponents.csv)、[全量指标及输入哈希](metrics.json)。
其中来源键 `metrics.json` 指 [Cu 自洽输入](../../cu_k_solid/metrics.json)。
[两次重放](identity.json)在传播器新增 Thomas–Fermi 选项前后都使用默认
3/5 色散，两个 CSV 逐字节一致，指标仅三个源码指纹变化。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONPATH=src:.
taskset -c 22 .venv/bin/python -m pytest -q tests/test_cu_k_intrinsic.py
taskset -c 22 .venv/bin/python scripts/cu_k_intrinsic.py /tmp/cu-loss-theory --theory-only
taskset -c 22 .venv/bin/python scripts/cu_k_intrinsic.py /tmp/cu-loss-full
```

第一条脚本命令只需仓库输入，跳过实验打分，同时输出极点检查状态。
此次[纯理论重放记录](theory.json)的矩与检查项均同全流程，两个 CSV 逐字节相同。
基线来自[十温度表](../exafs/six_temperatures.csv)的 `chi_atomx` 列，
同表的 FEFF 对照列不参与计算。两种入口都不调用 FEFF 可执行文件。
第二条需要原铜箔与 APS 文件，保留所有结果后因预定判据未通过返回状态 1。
原电子 NPZ 如在本地，可通过 `export_poles` 逐字节复核极点快照。
