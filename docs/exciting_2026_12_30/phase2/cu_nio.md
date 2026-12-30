# Cu 与 NiO 的芯孔自洽及散射输入

[有限动量与多次散射](../../excited_chain/README.md)和[实测几何 EELS](../../spectra_tier2/eels/README.md)的上游数据与重放步骤。

## Cu 两条自洽链与芯损

- [全电子 SCF](../../../scripts/exciting_cu_lapw.py)使用原胞 fcc 3.615 Å、PBE、
  8³ Γ、29 个不可约点、rgkmax 7、Gaussian 0.01 Ha。满壳层、L₃、L₂ 各自从头算。
  通过 Cu.xml 的 2p 核占据施加约束，`init0.f90` 计数，`gencore.f90` 更新径向 Dirac 芯。
  L₃ 将 κ 绝对值 2 的占据改为 3.96875，L₂ 将 1 的占据改为 1.96875。
  各移去 1/32 电子，不回填，芯与价计数为 11.96875 和 17。
  三者均 15 步收敛，两个孔末步最大 ΔE 7.58×10⁻¹⁰ Ha，势 RMS 2.68×10⁻¹¹，
  电荷变化 2.83×10⁻¹²。见[清单](cu_lapw.json)。这是平移对称的周期分数孔，
  不能据此推出局域整孔、超胞稀释收敛或绝对束缚能。
- [ABACUS 对照](../../../scripts/exciting_core_scf.py)的 Cu-sp-high.UPF 冻结 2p。
  用 32 原子超胞 2³ 网格展开成 256 个原胞 k 点，约化为 19 点。固定均匀 3p 孔，
  保留 18.96875 电子，外循环以同一 μ 重新求每个 k 的价占据，内循环收敛电荷。
  三次最大占据残差 0.02069、1.087×10⁻⁴、5.59×10⁻¹⁰，末次 DRHO 8.12×10⁻⁹。
  见[清单](cu_scf.json)。原 k2b 未收敛，旧分数仍作失败记录。
- [LAPW 芯损](../../../scripts/exciting_cu_lapw_elnes.py)在满壳层芯轨道和各自有孔的
  29 条标量末态之间计算。每个 k 检查本征值、权重及价电子数。能量取各自 ε−μ，
  L₂ 相对 L₃ 用同一基态两芯能之差 20.49349 eV。[PW 对照](../../../scripts/exciting_cu_elnes.py)
  用 24 条赝带和 DF 2p 分裂 20.79452 eV。两条路线各自保持同套能标和波函数。
- [有限 q 算符](../../../src/atomx/embedding/core_elnes.py)求
  ⟨2pᵢ|exp(−iQ·r)(1−P₂ₚ)|n,k⟩。q=0 行单存长度偶极，正 q 存 S(q,ω) 棒权重，
  单位 bohr⁻¹，取 0.001、0.25、1、2、4、8。平均六个 ± 笛卡尔轴，
  对自旋求迹后乘 (2j+1)/3 和每自旋空穴权重。LAPW 取半径 2 bohr 的球内
  l≤8 全分波，密度算符保留三角规则允许的所有 L≤9，19 阶 Lebedev 积分角向多项式。
  仅用归一化大分量，忽略小分量与球外芯尾。未加入末态自旋极化、芯激子、
  仪器角窗、厚度多重非弹性散射或实验 ELNES 验收。
- [独立测试](../../../tests/test_core_elnes.py)核对解析高斯、平面波与球谐分波的复振幅。
  q=0.001 时 S/q² 与偶极棒权重的相对二范数误差，LAPW 为 3.62×10⁻⁸，
  PW 为 3.30×10⁻⁸。判据 10⁻⁵。分波与 PW 两种表示的一致性检验使用同一解析波函数。
- **R1 实验谱形仍未通过**。使用本地 Zenodo 18142209 的 Cu metal、原窗口与
  `score_against` 单刚性平移，932.7 eV 为锚，面积归一高斯 FWHM 分别取
  (0.2,0.2) 和 (0.5,3.5) eV，评分器另卷积 0.2 eV。
  LAPW r=0.2908 / 0.3837，PW r=0.1673 / 0.2130。后组 LAPW L₃ 面积分数
  0.4374，实验 0.8455。两路网格、芯孔和算符输入不同，分数之差不能单归因于核区处理。

## NiO 从约束 SCF 到全阶散射

[散射入口](../../../scripts/exciting_nio_scattering.py)读取[两套收敛快照清单](nio_scf.json)。
标量顺磁 PBE、8³ Γ、100 Ry，冻结晶格与原子轨道。Ni 3p 总占据 6→5，电子回填价带，
总数 24。末次占据残差 2.12×10⁻⁷，DRHO 2.25×10⁻⁸。两套 S(R) 数值一致。
8 位 CSR 初测最高带最大误差 4.14 meV，超 1 meV 门。保留 40 带，使用 16 位输出与
ABACUS 的 13.605698 eV/Ry 后，基态与芯孔态 29 个不可约点回算误差均低于 0.009 meV。

在相同对称 Löwdin 基中，对齐独立 O 2s 带的全网格均值，移去 0.3605503 eV。
以基态自然 Ni 3d 五列和最近邻六个 O 的全部双 ζ p 轨道构造 P(k)，平移相位为
exp(−2πik·R)。检查平均 P†P=I。V=⟨P†(H孔−H基−ΔE₂ₛI)P⟩ₖ，单位 eV。
V 的 Frobenius 范数 5.3713，跨原子项 1.0785，特征值范围 [−2.331,0.112]。
这是从周期中性 3p 孔求得的**投影有效非局域矩阵**。同一赝势的裸离子非局域项在做差时
抵消，不等价于显式非局域交换自能、孤立 2p 孔或无穷配位壳。O 2s 也可能响应芯孔，
能量对齐是模型约定。

保留 20,480 个宿主态。U 含每自旋空穴平方根、站点相位和 k 权重。仅在中间态的
旁观者传播中加入 UVU†，不再叠加手设吸引势。共享 U†G₀U 后按每个局域极点求解
(I−VU†G₀U)Y=C，Ψ=G₀UY。入射分母 ω+E_g=−123.5 eV，Γ=2 eV，入射球分量 0，
平均三个简并基态，非相干求和旁观者自旋及发射偏振。局域 d⁸ 多重度仍用脚本参数。
[复数求逆检验](../../../tests/test_spectator_scattering.py)覆盖 Born 与全阶、批量源、平移相位和能零平移。

|传播|吸收|KH 总强度|相对全阶的谱 L1 差|
|---|---:|---:|---:|
|自由|0.0144443|0.00979737|15.79%|
|一次 Born|0.0177711|0.01306427|12.29%|
|只保留同原子项，全阶|0.0165336|0.01147801|1.35%|
|完整矩阵，全阶|0.0166753|0.01163428|0|

分母为完整谱总强度，未分别归一化。宿主 PBE 为金属，入射能未对齐实际边。
这些差别衡量固定计算中各项的影响，尚不能评估真实 NiO 的实验误差。

## 重放与数据

从仓库根目录执行。使用已有 .venv、ABACUS 二进制和赝势、轨道库、Cu 实验归档，
以及本地 exciting 源码及其构建依赖。所有外部路径和哈希见脚本及本页三份清单。
[构建脚本](build_lapw.sh)只对新目录内的源码副本插入
[LiF 顶点](export_vertices.py)和 [Cu 分波](export_cu.py)导出点。
只支持串行、小端、当前 Fortran 记录布局。Cu 的标记文件只在最后一次 SCF 导出。
记录计算先构建 LiF 版，再增量编译 Cu 导出，最终两套计算均已用包含两处导出的版本重跑。
预留数 GB 临时空间，构建四任务，数值运行单进程单线程。

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
d=$(mktemp -d)
p=docs/exciting_2026_12_30/phase2
py=$PWD/.venv/bin/python
bash "$p/build_lapw.sh" "$d/build" "$d/ae"
"$py" scripts/exciting_cu_lapw.py "$d/build/b/src/exciting_serial" "$d/cu-ae"
"$py" scripts/exciting_cu_lapw_elnes.py "$d/cu-ae" "$d/cu-ae.npz"
for m in cu nio; do "$py" scripts/exciting_core_scf.py "$m" "$d/$m"; done
"$py" scripts/exciting_cu_elnes.py "$d/cu" "$d/cu.npz"
"$py" scripts/exciting_nio_scattering.py --work "$d/nio" --output "$d/nio.npz"
```

Cu 程序验证数值与偶极极限，实验一致性另看 r。请保留本地的 `$d/cu-ae.npz` 与 `$d/nio.npz` 供后续使用。
