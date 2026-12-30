# Cu 箔 K 边 EXAFS 的冻结比较

## 数据与判据

使用 Kuzmin 的 [Zenodo 15127434](https://doi.org/10.5281/zenodo.15127434) 中的
`Cu/Cu_foil_293K_Cu_K-edge.dat`。读取时校验原始成员的 SHA-256。
文件头记录 E₀ = 8981 eV、能量偏移 0 和 `k power = 2.0`。据此按 k（Å⁻¹）
及 k²χ（Å⁻²）读取两列，与[原研究的图 2、图 3](https://arxiv.org/pdf/2410.19342)一致。
这里使用已处理的实验谱，未重做原始透射数据的背景扣除，也未复现论文的多温度拟合。

[评分脚本](../../scripts/excited_cu_score.py)固定 k = 3.0 至 9.0 Å⁻¹，含两端，
步长 0.1 Å⁻¹，共 61 点。对实验的 k²χ 和各理论的 χ 各自线性插值，后者再乘 k²。
保留正负号和原幅值，不平移、不展宽、不做幅度拟合或面积归一。
因此这里不调用面向能量谱的 `frozen_score` 对齐与归一流程。
设 y 为实验 k²χ，ŷ 为理论 k²χ。报告 Pearson r 和 R = Σ(ŷ − y)² / Σy²。
验收要求 atomx 全阶结果同时满足 **r ≥ 0.80** 和 **R 严格低于 FEFF10**。
单散射结果仅作机制对照。

| 固定模型 | Pearson r | R |
|---|---:|---:|
| atomx，单散射 | 0.459556 | 10.330118 |
| atomx，全阶 | 0.468824 | 11.053640 |
| FEFF 10.0.0，有限路径 | 0.702818 | 3.124754 |

全阶求和使 r 略升，但原幅度下的 R 增大，两项实验门均未通过。
主结果固定在 ℓ ≤ 12。扩展至 ℓ ≤ 14 后 χ 的最大绝对变化为
3.59 × 10⁻⁵，低于预设 0.005。两次最大求解残差为 8.62 × 10⁻¹⁶ 以下。
这些检查只适用于所选的 13 个原子和静态势。

## 比较模型

双方使用 fcc Cu，晶格常数 3.615 Å，中心原子加 12 个近邻，距离 2.5562 Å。
两者均取 S₀² = 1，未加入热振动或静态无序。该选择不能证明实际材料
S₀² = 1。293 K 热展宽及更远配位壳对实验谱的影响仍在。

本机 FEFF 10.0.0 按 K 边 EXAFS 路径展开至 12 Å⁻¹，取 `RPATH 5.5`
（半路径长 ≤ 5.5 Å）、`NLEG 4`、`CRITERIA 0 0`。480 条路径归并为 14 类，
全部用于求和。保留非自洽重叠原子势、终态规则芯孔、Hedin–Lundqvist 交换与
1.729 eV 芯孔寿命宽度。atomx 在同一有限几何中用静态弹性相移求全阶解。
两者的芯孔、自能、能量参考和多次散射截断不同。得分差无法单独归因于高阶路径，
也不足以评价收敛壳层或热模型下的 FEFF 精度。

本机 FEFF 的 Fortran 运行时曾报告除零、无效运算、下溢与非正规数标志。
串行启动脚本和逐模块重放产生逐字节相同的 `chi.dat`，全表有限，
SHA-256 为 `40cb8a53afd3713147bb3be1ffda2f62c10abb2f1f004a22130296eaa8f85356`。
标志来源未定位。重放一致仅验证当前基线的可重复性。

## 重放

从仓库根目录运行。[Cu 计算脚本](../../scripts/excited_cu_ms.py)输出的 NPZ 中
k 以 Å⁻¹ 为单位，single、full 均为未加权 χ。还需保留原子位置、元数据、
求解残差和 ℓ ≤ 14 的数值对照，评分入口会核对结构、网格及数值门。
使用有权访问的本地 FEFF10 串行二进制及原始 ZIP，输出目录必须为新路径。

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src:.
d=$(mktemp -d)
.venv/bin/python scripts/excited_cu_ms.py "$d/cu-ms.npz"
.venv/bin/python scripts/excited_cu_score.py "$d/cu-ms.npz" "$d/feff" \
  --binaries "$HOME/code/feff10/bin/Seq" \
  --archive "$HOME/code/hyper-xas/xas-database/zenodo/15127434_EXAFS_spectra_of__metal_foils.zip"
.venv/bin/python -m pytest -q tests/test_excited_cu_score.py
```

`scores.json` 保存得分、判据结果、数值标志与各输入及程序摘要。
先检查文件是否完整。写出报告后科学门未过时返回码为 1。
目录中另有本次 `feff.inp`、`feff.log` 和 `chi.dat`，不随文档分发实验数据或 FEFF 二进制。
