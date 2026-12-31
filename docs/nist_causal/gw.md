# 从 Dirac 自洽场到 GW–BSE 原子 E1 谱

后续[矩阵 Dyson 与双电子投影对照](../gw_dyson/README.md)采用相同的 20 线协议。本页保留静态 BSE 基线。

这条链能从收敛的球对称闭壳层 Dirac–Fock 结果直接算奇宇称 J=1 的线位、振子强度和复频极化率。现阶段最可靠的改进是**低位亮线能量**。20 条类氦实测线的平均绝对误差下降 27.2%，18 条有推荐值的振子强度平均绝对误差却增加 82.6%。这限制了强度和整谱方面的结论。

## 原始观测与验收

[逐线差值和根号](gw_score.json) · [原始观测及文献编号](gw_lines.json) · [全部 30 组计算](gw.json) · [评分实现](gw_score.py)

取本地 Z≤18 同时有 1s² → 1s2p、1s3p ¹P₁ 两条真空实测波长的 10 个类氦体系。未检索到本机 P 和 Cl 的相应导出表，其他缺测不以 Ritz 值补齐。对每种方法和网格，按能量排序的第 1–2、第 3–4 个根中各取强度较大者，全部选中第 2、4 根。实验未参与选根或移动能轴。线位按每条线等权，实验来自 [NIST ASD](https://physics.nist.gov/PhysRefData/ASD/lines_form.html) 的 Obs 列，以 hc/λ 换算。Ar¹⁶⁺ 的 2p 只计一次，按预定的[精密测量表 VI](https://arxiv.org/pdf/1802.05970#page=23)取 3139.5927(80) eV。ASD 原值仍留在谱库。推荐 f 与其 tp_ref 单列，不能算作独立实测强度。没有新盲测。

|方法|20 线 MAE / eV|最大误差 / eV|18 条 f 的 MAE|
|---|---:|---:|---:|
|同基 TDHF|1.095067|3.565237|0.005090|
|G₀W₀ + BSE，TDA|0.813483|3.110503|0.006403|
|G₀W₀ + BSE，含反共振|0.797485|3.074934|0.009296|

按实验中心值，线位改善 19/20，f 改善 6/18。8 条有测量不确定度，对每条重算两个区间端点，6 条保持改善。Na 3p 与 Ar 3p 排序可反转，另外 12 条未经不确定度检验。唯一中心值退化为 Ar 3p，从 −0.652 到 −1.133 eV，实验波长不确定度折合约 3.29 eV。Ar 2p 则从 +3.565 到 +3.075 eV。同文表 VI 列出的 Artemyev 等理论值 3139.5821 eV，仅差 −0.0106 eV。该差距说明需要按同核、同态引入磁相互作用、辐射与高阶关联。

中性 Ne 的[多壳层复核](gw_neon.json)取 2p⁵3s 最低两个奇 J=1 根，未按实验强度重排。四个占据子壳都参与，保留 861 个 E1 对。实验为 16.67083、16.84806 eV，TDHF 为 17.98086、18.33065 eV，100/9 的 GW–BSE 为 17.05928、17.31514 eV。劈裂从 0.34979 降至 0.25586 eV，实测 0.17723 eV。80/3→80/4 漂移 166 meV，100/5→100/6 仍有 32 meV。追加至 100/8→100/9 才降至 6.2 meV，不能用最后一个增量界定剩余尾项。小空间偶然更接近实验，保留完整序列。两条 f 从 0.00471、0.16163 变为 0.00557、0.13046，ASD 推荐值为 0.01095、0.14320。8 个空间实算合计 118.11 s，其中 100/9 用时 22.78 s，峰值约 1.03 GiB。

## 如何复用

```python
from atomx.methods import spinor_bse, spinor_sigma
from docs.nist_causal.gw import parent  # 示例输入，Z=2，100 样条

response = spinor_bse.dipole(parent(2, 100), lmax=5, save_holes=((1, -1),))
lines = response.bse
print(lines.omega[:4], lines.strength[:4], lines.alpha(0))
print(response.screening.poles[0].at(-0.9 + 0.01j))
f = response.reference
p12 = [i for i, (_, k) in enumerate(f.keys) if k == 1]
sigma = spinor_sigma.matrix(f, p12, 0.01j)
print(sigma.sigma.shape, sigma.derivative.shape)
```

能量单位为 Ha，极化率为原子单位，振子强度无量纲。频率的正虚部由调用者指定。离散极点没有仪器宽度或绝对寿命。默认保留到 ℓ 上限的全部正根，显式 roots 只用于受限空间。负 n 代表本次径向盒的根标识。旋量、能量、κ、核电荷和共同度量同属一个 Reference。计算时不要修改这些数组。`save_holes` 仅控制持久保留哪些自能极点。外部腿序号由 screening.active 给出。

## 从不同理论和代码学到什么

1. [BerkeleyGW 自旋量实现](https://arxiv.org/abs/2206.00808)提示需要把旋量贯穿极化、自能与双粒子核，并单独检验非对角自能。这里在球对称 Dirac 基下直接对大、小分量积分。与本机 [exciting](https://github.com/exciting/exciting) 源码 `src/src_xs/m_setup_bse.f90` 的自旋量分支核对交换系数。jj 求和已包括自旋，不再乘标量单重态的 2。
2. [PySCF GWExact](https://pyscf.org/_modules/pyscf/gw/gw_exact.html)提供可直接核对的占据与空态极点分母、实频导数。另用 PySCF 2.14.0 生成非相对论 He 的实空间高斯积分，直接解加倍矩阵并调用其自能及导数代码，独立构造静态吸引核。该对照没有调用 AtomX 的屏蔽或 BSE 核。[程序](gw_gto.py) · [数值](gw_gto.json)
3. [Li 等的氦基准表 IV](https://arxiv.org/pdf/1611.07456#page=4)给出 TDHF、BSE 和高精度 f 分别为 0.2916、0.2763、0.27616。这里为 0.251838、0.233430。独立 155 函数弥散基给出 0.251988、0.237660，支持当前趋势。小高斯基甚至把最低亮线推到电离阈值附近或以上。两套程序没有复现论文强度，基组、连续谱和准粒子方案仍须同条件分离。

### 传播与相互作用

[旋量 GW](../../src/atomx/methods/spinor_gw.py)使用裸 Dirac–Coulomb 闭壳层、共同 P/Q 样条、非局域 HF 交换和投影去占据的 Vᴺ 正能谱。主档 100 样条、11 阶、75 bohr、ℓ≤5、Fermi 核，检验 80/5 和 100/6。质量数只用于核半径，轻核遵循原求解器的半径下限并记录真实采用值。无反冲、Breit、QED 或负能支。

每阶 K 的跃迁密度为 (PₚPₕ+QₚQₕ)⟨p∥Cᴷ∥h⟩/√(2K+1)，库仑收缩得到 V。D 为正能隙对角阵。求解 √D(D+2V)√D 的本征值 Ω²，T=X+Y。相互作用响应为 T diag[2Ω/(z²−Ω²)] Tᵀ。在静态极限直接验算 (D+2V)χ(0)=−2I。两侧再乘库仑顶角才得到 Wc。静态与动态共用同一组振幅。

相关自能的极点在占据腿 εₘ−Ω 和空态腿 εₘ+Ω，外腿角权重为 |⟨i∥Cᴷ∥m⟩|²/(2jᵢ+1)。有效位移为 Σc(εᵢ)/(1−Σc′(εᵢ))。DHF 的 Fock 交换只计一次。小残数警示单极近似失效，例如 Ne 100/4 存在 Z≈2.4×10⁻⁹ 的外腿。没有按残数删除态，箱中高根不能直接解释成寿命或物理共振。

[完整 BSE](../../src/atomx/methods/spinor_bse.py)从同空间 TDHF 的 A、B 出发，只对吸引项加入 −Wc(0)。A 配对 pq 与 hg，B 配对 pg 与 qh，排斥项保持裸库仑。准粒子能隙仅进入 A。用 A±B 的 Cholesky 因子交叉做 Jacobi SVD，再解三角方程恢复 X±Y。初试普通 SVD 在约 10⁹ Ha 的盒谱上方程误差达 2.9×10⁻⁴，已否决。改法保留全部根和原容差。逐列检查两支方程与度量。长度规范 f=(2/3)Ω|dᵀ(X+Y)|²，α(z)=Σ f/(Ω²−z²)。

类氦三档中最大 Gram 偏差 4.90×10⁻¹⁰，静态 Dyson 偏差 1.06×10⁻¹¹，BSE 方程与归一偏差小于 3×10⁻¹²。亮线最大增量 4.73 meV，f 最大变化 0.000728。单独检验裸 TDHF、相位翻转、复频因果性、解析导数和致密逆矩阵。

### 为什么要保留非对角项

[频率依赖的矩阵自能](../../src/atomx/methods/spinor_sigma.py)保留同 κ 的有符号外腿并分片求和。He 的虚粒子能量处在离散连续谱上。为检验径向盒的影响，将虚粒子自能冻结在真空阈值 0，保持空穴修正和 BSE 的 W 相同，比较对角与完整矩阵。[实验脚本](gw_box.py) · [结果](gw_box.json)

|He 首亮线|75 bohr 能量 / Ha|75 bohr f|50、75、100 bohr 的 f 极差|
|---|---:|---:|---:|
|对角线性化|0.789772|0.233430|9.08×10⁻⁴|
|固定阈值，对角|0.789805|0.233054|8.15×10⁻⁴|
|固定阈值，全矩阵|0.787462|0.247982|1.13×10⁻⁷|

同频对照支持非对角项恢复径向盒间稳定性。阈值冻结仍低估强度，未替换主计算。下一项有辨识力的实验是从矩阵 Dyson 极点构造带残数的响应，并与同一自能的顶角变化配套检验极化率与振子强度求和。没有实现完整 δW/δG、动态 BSE、周期 k/q 网格、开放壳层或 QED 一致耦合。

## 性能与重放

固定同一轨道、正根、极点、求解器和输出，A 显式组装每对旋量的乘积带，B 先将屏蔽场作用于外旋量，两分量一起矩阵乘，内维从 11N 降至 2N。无阈值删项。He 100/5 绑 CPU 19，数值库单线程，ABBA 再 BAAB，每条路径四次，编译缓存已热。

|实测范围|原始密度法|先作用带场|倍数|
|---|---:|---:|---:|
|[独立进程](gw_wall.json)，含导入、SCF、GW、完整 BSE、两个对照和 JSON 输出，均值|3.059 s|1.863 s|1.64|
|[同进程](gw_perf.json)，两路径各预热一次后的计算中位数|2.431 s|1.254 s|1.94|

两组负载均低于预定 8。两方法的旋量指纹、空间、屏蔽检查相同，逐态低四根、强度、极化率、总和及外腿诊断差小于 2×10⁻¹⁵。更早的高负载试算不计入倍速。尚未达到端到端十倍。30 组类氦主计算与网格检验的计算计时合计 33.38 s。

在[公共环境](README.md)中执行。归档再生成会改写计时，建议在独立检出目录运行。PySCF 只用于独立高斯基对照。

```bash
taskset -c 16 .venv/bin/python -m docs.nist_causal.gw docs/nist_causal/gw.json
.venv/bin/python -m docs.nist_causal.gw_score
.venv/bin/python -m docs.nist_causal.gw_box
.venv/bin/python -m docs.nist_causal.gw_gto
taskset -c 15 .venv/bin/python -m docs.nist_causal.gw_neon
taskset -c 19 .venv/bin/python -m docs.nist_causal.gw_perf
taskset -c 19 .venv/bin/python -m docs.nist_causal.gw_wall
.venv/bin/python -m docs.nist_causal.overview
.venv/bin/python -m pytest -q tests/test_nist_causal_gw.py
```
