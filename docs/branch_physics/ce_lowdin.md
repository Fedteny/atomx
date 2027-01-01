# Ce 光谱的外氧占据空间、反对称传播和自洽振电弛豫

后续[逐样品应变、共同弛豫和温度检验](ce_samples.md)表明，最低初态的强度不足不能直接推广到室温热布居。以下保留原有初态、基组和计时协议。

**晶体的限制首先体现在样品差异。** EFG 与参考外延膜的实验第一带约差 412 cm⁻¹。同一局域笼配合成分插值，四种内外层基组只给出 2.35–2.50 cm⁻¹。预先指定的主计算中两份单晶与薄膜通过双带 1%，EFG 和粉末系列仍越界。薄膜结果随基组改变，第二带相对强度也偏低。气相 Ce IV 三线平均绝对误差维持在 119.87 cm⁻¹。

![逐样品误差、弥散基组、薄膜实测曲线、反对称传播、振电棒谱和交替计时](ce_lowdin.png)

[联合核验](ce_lowdin_checks.py)与[结果索引](ce_lowdin_checks.json)通过源文件和输入哈希串联各项记录。[图](ce_lowdin_plot.py)不移动峰、不拟合展宽。以下是以 `2b82de97` 的[单离子场](ce_outer.md)为起点的 Python 研究对照。生产默认算法和默认数据库均未改动。保留原有实验分组与状态匹配，逐带用计算波数除以实验波数再减一，任一带绝对误差超过 1% 即不通过。外部实验属于回顾性检验，已有数据用于发现问题，未构成新的盲测。

## 同一基组下的逐样品结果

[主计算](ce_ionpanel.py)固定 Ce V 点核 Dirac–Coulomb、132 个九阶样条、L ≤ 20、3200 Ha、四个对角 GW 附着态。气相 Ce IV 三条[独立跃迁](ce_lines.json)相对误差为 −0.257%、−0.094%、−0.365%。气相谱学的 Ce IV 是 Ce³⁺，下文 Ce⁴⁺ 中性电荷转移另算。晶体采用内层八个 aug-cc-pVTZ 氧、氧 cc-pV5Z-JKFIT、32 个 cc-pVDZ 外氧。以 106 电子宿主和 26 电子幽灵参照求解相同空间的增量，36 维标量空间降至 12 维后提升到 24 维自旋空间。107 电子附着态使用裸长度规范 E1，初始 Kramers 双重态平均，末态求和。

| 样品 | 实验双带 cm⁻¹ | 原独立外氧误差 | 联合外氧误差 | 联合计算 cm⁻¹ |
|---|---:|---:|---:|---:|
| [Xu](https://doi.org/10.1016/j.optmat.2006.11.043) | 21739 / 29412 | −0.72% / −0.75% | −0.52% / −0.66% | 21626.5 / 29217.8 |
| [Assylbayev，约数](https://doi.org/10.3390/cryst15080683) | 21777 / 29439 | −0.89% / −0.85% | −0.69% / −0.76% | 21627.0 / 29216.9 |
| [Páterek，EFG 约数](https://www.sciencedirect.com/science/article/abs/pii/S0022231318323597) | 22222 / 29412 | −2.88% / −0.76% | −2.68% / −0.67% | 21627.5 / 29216.0 |
| [Gorbenko，外延膜](https://www.mdpi.com/1996-1944/16/5/1869) | 21810 / 29412 | −1.06% / −0.74% | −0.85% / −0.65% | 21625.0 / 29220.5 |
| [粉末](https://pmc.ncbi.nlm.nih.gov/articles/PMC9051217/) x = 0.006 | ≈21739 / 28169 | −5.38% / +2.29% | −5.14% / +2.38% | 20621.9 / 28840.0 |
| x = 0.17 | 同系列 | −3.68% / +3.34% | −3.43% / +3.43% | 20992.9 / 29134.7 |
| x = 0.21 | 同系列 | −3.63% / +4.16% | −3.39% / +4.24% | 21002.6 / 29363.1 |

[原始记录](ce_ionpanel.json)中粉末三组平均衍射结构共用同一组近似峰位。它们是三个结构预测和一组实验。对前四行沿用 [George 等表 1](https://doi.org/10.1021/cm401598n)的 295 K 周期晶格和氧位插值。保持同一 2.40 / 2.50 Å 的局域八配位约束、14 个邻近阳离子、周期 Ewald 和 160 个响应位点。EFG 与膜分别使用每化学式 0.006 和 0.05 个 Ce。论文的 0.245% 失配属于共掺样品 4，不能赋给参考膜样品 1。局域应变、实际缺陷和表面取向仍缺同试样结构证据。实验峰位的约数精度也限制了对样品差值的解释。

## 外氧联合正交和加密检验

[实现](ce_interion.py)从完美基质球平均 Madelung 场中的 O²⁻ RHF 解恢复每离子的五个占据空间轨道。保留完整原始密度和惩罚矩阵，先校验原子重构，再建立跨离子的 AO 度量 S。令 C 为分中心占据系数，G = CᵀSC，采用[对称正交化](https://doi.org/10.1063/1.1747632) Y = CG⁻¹ᐟ²。P = YYᵀ 为单自旋密度。把 [AIMP 型](https://doi.org/10.1103/PhysRevB.53.1138)原子惩罚 −2ε 的完整矩阵 B 按同一轨道旋转搬运为 YBYᵀ。不同规范下需要同时变换 B，不能只搬运能量列表。

原晶格已有 −2 电荷。电子新增 2J[P] − 10∑ᵢ1/rᵢ、−K[P] 和交叠夹住的惩罚项，核能用相反静电势。四中心积分包含跨离子密度的全部配对。利用完整 D₂ 轨道及不同轨道间的离子对互换，按重数累加并恢复对称算符。该约化仅对协变密度和完整对称簇有效。[检验](../../tests/test_ce_interion.py)包含实际外氧的对称性、随机规范、全配对张量及独立积分。联合正交只覆盖冻结外氧之间，量子簇与外氧仍采用有限排斥势，未重新求解整晶格 Fock。

共同结构的 160 个占据轨道给出 320 电子，‖PSP−P‖ 从 0.572 降至 3.56×10⁻¹⁴。固定联合 J 和 K，单独把独立惩罚换成联合惩罚，两带分别移动 +34.2 / +32.5 cm⁻¹，外氧 aug-DZ 时为 +164.8 / +167.0。32 增至 64 个 DZ 外氧只改变 +8.3 / +21.9 cm⁻¹。不能据此推出径向收敛。

| 内层 / 32 外氧 | 共同结构 cm⁻¹ | [EFG](ce_cross8.json) 误差 | [外延膜](ce_cross9.json) 误差 |
|---|---:|---:|---:|
| aug-TZ / DZ | 21614.6 / 29217.8 | −2.68% / −0.67% | −0.85% / −0.65% |
| aug-TZ / aug-DZ | 21143.8 / 28791.4 | −4.80% / −2.11% | −3.01% / −2.10% |
| aug-QZ / DZ | 21888.3 / 29728.4 | −1.45% / +1.07% | +0.40% / +1.09% |
| aug-QZ / aug-DZ | 21447.0 / 29301.6 | −3.44% / −0.38% | −1.62% / −0.36% |

[交叉加密](ce_cross.py)保持同一样品、辅助基和基态求解门槛。内层增阶与外层弥散的作用方向相反。共同结构上外氧 DZ 换成 aug-DZ，投影 5d−4f 重心的穿透项从 −112 变到 −628 cm⁻¹，交换从 −327 变到 −644，惩罚从 +488 变到 +875。三者相消且投影轨道也随自洽改变，这些重心变化不能直接充当光学带位修正。无弥散内层 TZ、QZ、5Z 在固定外氧 DZ 下的第一带分别为 20817、20667、20952 cm⁻¹。现有结果还不足以外推基组极限。

## 用同一次实测检查强度

[图 3 数据和授权](../experimental_spectra/README.md#同一薄膜的吸收曲线)来自同一参考膜的 56 段印刷虚线。仍采用文中报告的两个极大值。按预定 400–550、300–400 nm 两窗，在波数轴作分段线性插值，分别取端点连线作背景，保留负面积。窗口内各 23、13 个质心，[积分](ce_weight.py)为 1608.96 和 295.08 相对吸光度乘 cm⁻¹。第二窗负面积的绝对值为 38.23。用各窗较低端点作平背景时比值由 **0.1834** 变为 **0.3456**，这是背景敏感性检验。

[结果](ce_weight.json)中 f₂/f₁ 从独立外氧 0.07983 变为联合 0.08075。四种基组均在 0.0755–0.0831，和两种面积估计均有差距。此处仅比较相对权重，未拟合线宽、强度因子或背景。实验含薄膜与基底光学效应，未校正局域场色散。只有裸离散 E1，不能据此宣称绝对截面或连续谱形通过。

## 完整反对称传播在固定屏蔽模型中的效果

沿用[原自旋重耦合和 polar(X) 坐标](ce_outer.md#有限屏蔽与费米交换)，固定 120 样条、SVP、静态基态浴、实轨道和两套完整 TDHF 模式。[共同输入](ce_intermediate_frame.py)逐一重建宿主与幽灵的模式、原始根及光学参考。此小空间模型与上表的大基组静态结果不可相加。

[中间态实现](ce_intermediate.py)按两个时间序分别处理 2h1p 和 2p1h。设 T 互换两个相同费米子，a = (√3+1)/4，b = (√3−1)/4。用 JZ = (aZ−bTZ, −bZ−aTZ) 得到 JᵀJ = I 和 JJᵀ = Π。原来只在两端投影，内部仍用自由 D 传播。现在在全部模式上使用 JᵀDJ 及同一 J 旋转的耦合。宿主每个向量有 337080 + 763200 个反对称中间坐标。两支分别扩展试探子空间，避免把极点间隙里的伪根选为物理解。对宿主、幽灵各求十二个根，回到原受限空间计算残差与完整度量，并用空穴 Galerkin 下界和粒子松弛下界核对低根计数。[独立测试](../../tests/test_ce_intermediate.py)覆盖显式小矩阵和带符号光学回放。

| 输入耦合 | 仅两端投影 cm⁻¹ | 内部同样受限 cm⁻¹ | f₁ / f₂ | 相对外延膜 |
|---|---:|---:|---:|---:|
| [电荷](ce_intermediate.json) | 33449.6 / 40313.2 | 33004.3 / 39879.2 | 0.02036 / 0.00412 | +51.32% / +35.59% |
| [既有顶角投影](ce_intermediate_pair.json) | 38745.2 / 45993.7 | 38204.6 / 45458.4 | 0.02181 / 0.00488 | +75.17% / +54.56% |

电荷支的宿主前七根与后五根平均分别上移 778.00 与 282.24 cm⁻¹，幽灵分别上移 265.79 与 138.92。宿主减幽灵的平均间隔净变 −368.89 cm⁻¹，与固定旧能量及方向下的自能二次型界 [−479.60, −478.84] 不同。实际光学双带移动 −445.30 / −434.02。完整约束改善了此模型的蓝移，离实验仍远。没有实现独立粒子粒子、空穴空穴梯形图或守恒的光子顶角。共同基态与输入准备实测 232.68 s，两种传播含评分另用 63.31 和 53.28 s。合计 349.27 s，负载超限，仅报告用时。

## 显式 Mg 补偿下的 Ce⁴⁺ 振电势

沿用[六配位 Mg 与两种缺陷几何](ce_outer.md)，依次报告原几何和键价约束几何。该 106 电子问题的激发是 O 2p → Ce 4f。对原点和八氧同步呼吸位移 ±0.005、±0.010 bohr 分别重求基态。分开运输八个 O 1s 深层与剩余占据空间，随后在每点[重新优化](ce_displaced.py)锚定与释放主跃迁轨道两个单重态，保留轨道、粒子和组态系数残差及对应诱导场。十个基态、二十个激发端点的三类最大残差分别为 4.96×10⁻¹⁰、4.27×10⁻¹⁰、4.82×10⁻¹¹ Ha，耗时 388.50 s。端点变分后重建公共极化场下的非正交两态问题。公共场没有反馈到新的多态联合变分。[逐根场对照](ce_displaced_bath.json)低根为 3.231 / 3.623 eV，两个极值向量交叠约 0.046 / 0.050，不能把不同场的解直接拼成正交棒谱。

[跨几何行列式交叠](ce_displaced_vib.py)确定相位和两态旋转，同时运输 H 与偶极矩。振子强度保留 μ 与 qμ′ 的干涉，温度取零。垂直低根为 3.363 / 3.743 eV。冻结运输时的首棒 3.017 / 3.416 eV 在[重优化后二次模型](ce_displaced.json)变为 2.917 / 3.326 eV。两种位移步长给出的电子能隙矩阵二阶导相对差 0.00139 / 0.00267，均未通过 0.001。最低态的位移均值约 0.118 / 0.110 bohr，远大于微分探针，必须验证外推。

**独立位移检验。** 固定中心平衡外力，在 +0.10、+0.12 bohr 分别重做两种结构的 SCF。直接 Anderson 迭代 240 步的[四次失败](ce_displaced_tail_failed.json)保留历史源哈希。用 L-BFGS-B 预优化、重新建立局部坐标后再按原门槛求驻点，[四算例](ce_displaced_tail.json)全部收敛。两轮分别耗时 168.20 / 227.62 s。二次近似对低根激发能的偏差不超过 1.82 meV，基态势误差却达到 21.89 meV。以下是自洽最低激发态总势减局部模型，单位 meV，逐点要求小于 10 meV。

| 模型 | 原 +0.10 | 原 +0.12 | 键价 +0.10 | 键价 +0.12 |
|---|---:|---:|---:|---:|
| 二次 | −10.92 | −18.61 | −11.68 | −20.07 |
| 中心五点三、四阶 | +1.15 | +2.23 | +1.59 | +2.92 |
| 宽五点三、四阶 | +0.99 | +1.90 | +1.21 | +2.23 |

[局域非谐计算](ce_anharmonic.py)仅由中心五点基态能量确定四次多项式，激发能矩阵及偶极沿用上述二阶和一阶展开。[独立宽模板](ce_wide.py)增加 ±0.03 / ±0.06 bohr 八个基态，复用同一零点结构和外力，不使用远端四点或实验作输入。四阶项的最坏误差放大按 h⁻⁴ 增长，键价约束一例的系数由 −0.04537 变为 +0.00295 Ha/bohr⁴。两个模板都不支持全局外推，不能据此推断晶格不稳定。

先在局部证明曲率下界为正，再用相同的正弦离散变量基求初态、末态与初态零点能。对称边界半宽 0.40、0.50、0.60 bohr，最大盒内检查 128、192、256 个点。前十二棒的能量与振子强度门槛分别为 10⁻⁸ eV 和 10⁻¹⁰。窄模板原几何在最小盒的第十二棒差 1.43×10⁻⁸ eV，宽模板盒与网格均通过。换模板后前十二棒最大能差仍有 3.50 / 4.90 meV。

| 基态模板 | 几何 | 首棒 eV | 首棒 f | 低电子分量过半的最强棒 eV | 约 330 nm 起始以下总 f |
|---|---|---:|---:|---:|---:|
| [窄](ce_anharmonic.json) | 原 | 2.89206 | 3.22×10⁻⁶ | 3.29431 | 0.001096 |
| 窄 | 键价 | 3.30338 | 6.37×10⁻⁶ | 3.71912 | 0.000704 |
| [宽](ce_wide.json) | 原 | 2.89256 | 3.27×10⁻⁶ | 3.29600 | 0.001098 |
| 宽 | 键价 | 3.30418 | 6.51×10⁻⁶ | 3.72157 | 0.000710 |

[Zapadlík 等](https://doi.org/10.1016/j.omx.2022.100165)给出系列级约 330 nm 的起始，只用于开发诊断。约 3.757 eV 以下两结构分别存在 11 和 6 条线。首棒很弱，最强棒也不能替代仪器吸收起始。没有独立的同条件阈值、有限温度多模和非绝热动力学，未确认阈值一致。十点公共场归并用时 0.89 s，[逐根极值](ce_displaced_bath.py)另用 15.70 s，窄模板 0.41 s，宽模板含八个基态 49.87 s。这些阶段复用了中心波函数，不能计作独立端到端加速。

## 含基态的交替计时

[气相路径](ce_rankfast.py)保持正负频率、四靶态和 46,969,542 个极点槽。对称 RPA 平方问题用上三角 Householder 化三对角和 DSTEVD，先把外腿乘以正交变换，再投影三对角本征矢，免去对整组本征矢的回变换。闭芯 PP、QQ、QP 交换分开并行，保留各块累加顺序。屏蔽分项的计时边界改变，比较完整 GW 和气相总耗时。

[晶体路径](ce_quickfield.py)将 160 个位点的诱导矢量按 D₂ 旋转，从 480 个分量投影到 120 个独立坐标。源、响应矩阵和场同时变换，再做 Cholesky。收敛后恢复全部分量，用未压缩的 Hessian、AO 单电子势和实数三中心因子分别复核驻点及 J、K。只有宿主自洽依赖新增的外氧场，故可让外氧积分与密度拟合、幽灵场同时推进。

[计时程序](ce_twin.py)固定 AMD Ryzen 9 9950X3D 的 26–31 号逻辑核，数学库每核单线程。A 使用上一轮已优化的气相多极和分块晶体路径，B 使用上述两项及并行调度。两者都重新生成相同的联合 32 外氧四中心场、429 AO、1606 辅助函数。每次全新进程，编译缓存已预热。从启动计算至三条气相线、晶体五带及数据库评分完成，包含基态、幽灵、GW、SCF 和投影，排除导入及输出文件写入。气相与晶体并行，分项墙钟不能相加。该目标只覆盖这一条完整流程，另列的有限屏蔽、多个基组与振电任务不在此计时内。

[第一次 ABBA](ce_twin_load.json)为 45.03、31.49、32.15、46.15 s。采样的一分钟负载最高 23.66，超过 16，只保留为数值对照。每轮都检查气相核与根、留数、密度、势、能量、光学矩阵和谱重。要求两对计时各自至少十倍且父进程与气相负载均低于 16。

[低负载复测](ce_twin.json)的全部 20 个负载读数在 5.69–7.85。四次墙钟依次为 36.76、23.36、24.12、35.82 s。正反两对分别为 1.57× 和 1.48×。两对用时和之比 **1.53×，没有达到 10×**。两法平均如下。

| 计时范围 | A 秒 | B 秒 |
|---|---:|---:|
| 含基态的联合墙钟 | 36.29 | 23.74 |
| 全进程树 CPU | 121.87 | 114.11 |
| 气相含闭芯和根 | 20.78 | 18.35 |
| 其中 GW | 13.76 | 13.25 |
| 启动到宿主完成 | 34.35 | 21.82 |
| 其中宿主 SCF | 2.07 | 1.71 |
| 幽灵 SCF | 1.33 | 2.33 |
| 外氧场 | 15.99 | 19.57 |

最大气相根差 2.23×10⁻¹⁶ Ha 以内，宿主密度元差小于 1.22×10⁻¹¹，带位差小于 1.03×10⁻⁹ cm⁻¹，振子强度差小于 2.62×10⁻¹⁴。主要收益来自重叠调度。B 的宿主和幽灵 SCF 用时合计变长，外氧场平均也多用 3.58 s，不能把端到端比值当作单个内核的加速。两次 B 在启动宿主前平均还需等待外氧 3.02 s。后续需分别测试外氧积分、幽灵 SCF 和气相多极任务的并发竞争。

## 重放与文档范围

使用项目 `.venv` 和记录中的 Linux、PySCF、Numba、SciPy 环境。每个数学库单线程，使用磁盘临时目录。单个高阶晶体面板峰值约 12.5 GiB，含 789 AO 的 5Z 检查。不要将所有高阶算例同时启动。`taskset` 编号按本机分配，气相分叉前要求单线程。复测用同样绑核、同样物理空间。代码以仓库根目录为起点。

```bash
source .venv/bin/activate
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
out=$(mktemp -d)
mkdir "$out/run" "$out/temp" "$out/panel" "$out/fermion" "$out/clock" "$out/parent"
export TMPDIR="$out/temp" PYSCF_TMPDIR="$out/temp"
python -m scripts.experimental_sources.ce_series "$out/series.sqlite"
python -m scripts.experimental_sources.ce_film "$out/film.sqlite"
python -m scripts.experimental_sources.ce_absorbance "$out/observations.sqlite"
python -m scripts.experimental_spectra --db "$out/observations.sqlite" verify
taskset -c 28-30 python -m docs.branch_physics.ce_outer prepare "$out/series.sqlite" "$out/run"
for i in 1 3 0 2 4 6 7 8 9 10 11 12; do
    taskset -c 26-28 python -m docs.branch_physics.ce_ionpanel "$i" "$out/series.sqlite" "$out/panel" "$out/run"
done
python -m docs.branch_physics.ce_ionpanel combine "$out/panel.json" "$out/panel"
for i in 8 9; do
    taskset -c 26-28 python -m docs.branch_physics.ce_cross "$i" "$out/series.sqlite" "$out/panel" "$out/run"
done
taskset -c 16-18 python -m docs.branch_physics.ce_intermediate_frame "$out/fermion"
for leg in charge projected; do
    taskset -c 16-18 python -m docs.branch_physics.ce_intermediate "$out/fermion" "$out/film.sqlite" "$leg" "$out/$leg.json"
done
```

中性位移使用[原中心态](ce_ct_states.json)的两份 `npz`。若没有上轮临时帧，先在新目录生成，再以提交的中心哈希核对。重算产生的时间元数据不能代替输入来源记录。下面保留原计时文件，给各阶段复制已归档的父记录。哈希不符时停止，不能把新波函数指向旧身份。

```bash
taskset -c 16,17 python -m docs.branch_physics.ce_ct_states "$out/parent"
mv "$out/parent/ct_states.json" "$out/rebuilt_states.json"
for step in states mix vib quad transport; do
    cp "docs/branch_physics/ce_ct_$step.json" "$out/parent/ct_$step.json"
done
taskset -c 19-22 python -m docs.branch_physics.ce_displaced "$out/parent" "$out/disp"
taskset -c 22 python -m docs.branch_physics.ce_displaced_vib "$out/parent" "$out/disp" "$out/displaced.json"
taskset -c 22 python -m docs.branch_physics.ce_displaced_bath "$out/parent" "$out/disp" "$out/bath.json"
taskset -c 19-22 python -m docs.branch_physics.ce_displaced_tail "$out/parent" "$out/tail.json"
taskset -c 22 python -m docs.branch_physics.ce_anharmonic "$out/local.json"
taskset -c 19-22 python -m docs.branch_physics.ce_wide "$out/parent" "$out/wide.json"
for i in 0 1 2 3; do
    taskset -c 26-31 python -m docs.branch_physics.ce_twin "$i" "$out/series.sqlite" "$out/clock"
done
taskset -c 26-31 python -m docs.branch_physics.ce_twin combine "$out/clock.json" "$out/clock"
```

`ce_displaced_tail`、`ce_anharmonic`、`ce_wide` 的中心导数、独立尾点及窄模板对照读取提交记录。以下核验同样读取提交的档案。仅波函数和物理量按声明精度比较，实际计时不会逐字节相同。

```bash
python -m docs.branch_physics.ce_weight "$out/observations.sqlite" "$out/weight.json"
cmp "$out/weight.json" docs/branch_physics/ce_weight.json
python -m docs.branch_physics.ce_lowdin_checks "$out/checked.json"
cmp "$out/checked.json" docs/branch_physics/ce_lowdin_checks.json
python -m docs.branch_physics.ce_lowdin_plot
python -m pytest -q tests/test_ce_{interion,ionpanel,absorbance,intermediate,displaced,displaced_tail,anharmonic,wide,rankfast,quickfield,twin}.py
```

同步更新[分支导航](README.md)、[实验库](../experimental_spectra/README.md)、[测试](../TESTING.md)、[能力表](../ARCHITECTURE_CAPABILITIES.md)及[文档目录](../README.md)。保留上轮未通过的屏蔽、基组和性能记录作为同模型比较依据。下一步优先在固定样品局域结构上检验外氧占据空间与簇共同弛豫，对同一吸收曲线同时核对两带位置和积分权重。只有覆盖更多振动支撑区、独立强度和测量阈值后才评定电荷转移起始。
