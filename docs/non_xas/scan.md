# CORE65 同位点的独立 SCAN 对照

## 先固定比较范围

[原 16 条 XPS 评测](xps.md)使用 [Golze 等的表 S1](https://doi.org/10.1021/acs.jpclett.9b03423.s001)。看到 PBE0 的结果后检索到 [Jana 与 Herbert，JCP 158, 094111 (2023)](https://doi.org/10.1063/5.0134459) 的[作者补充材料 S1、S2](https://www.asc.ohio-state.edu/herbert.44/reprints/JCP_158_094111_suppinfo.pdf#page=5)。这些表使用同一批实验值，提供独立的 SCAN ΔSCF 理论列。这是事后扩展，九个分子不再独立于新方法的选择。假设新泛函能降低绝对线位与相对位移误差。冻结以下规则后才评价 atomx 的 SCAN 计算。

- 以分子和轨道位点匹配两份 PDF，三张表的实验列必须逐项相同。使用 SCAN 两张表的 ΔSCF 列，逐一比较 def2-QZVP 和 def2-TZVP 的常规及全解收缩结果。排除分数占据的 STM、GSTM 和经验平移列。作者用 Q-Chem、IMOM、Boys 等价位点定域和 SG-2 网格，表内已经包含 C、N、O 的原子相对论修正 0.14、0.28、0.51 eV。我们直接对比原表绝对结合能，不额外校正。
- 保留 atomx 的 PBE0 网格 3 基线。除泛函和积分网格外，沿用原始有限高斯核、sf-X2C-1e、仅解收缩非氢 s 的 def2-TZVP、相同结构与投影制备的 23 个局域芯孔。新增候选预先指定为 SCAN 网格 4，网格 3 只作数值检查，任一线位变化超过 0.01 eV 即失败。各组均按原自洽与位点判据验收，任一失败则该组不计分。
- 分别比较 16 条线等权 MAE、九个分子等权 MAE、全体 16 条的最大绝对误差和预设四对有符号差值的 MAE。每对以预测的两条线之差减去实验的对应差值，沿用 [xps.py](xps.py) 的位点顺序。四个指标必须均严格低于上述四列，且通过数值检查，才能报告本项领先。打印精度相近时不得声称有统计显著性。禁止变更位点、逐元素平移、选择性报告或按实验重新选网格。
- 独立核对 [Mester 与 Kállay 的表格](https://doi.org/10.1021/acs.jctc.6c00015.s001) 中 CORE65 区的 IP-CVS-EOM-CCSD*，作为单独的理论参照。这个参照不参与上述四列门槛，不与另一组小分子表中的 EOMIP-CCSDT 混用。
- 计分只解析固定的坐标、两个 PDF、一个 XLSX 和三个 JSON，CPU 7 单线程，预估存储远小于 3 GiB。自洽求解及资源记录由 [xps.py](xps.py) 负责。

## 外部对照与 PBE0 基线

在相同的 16 条线上，PBE0 比常规 def2-TZVP 的 SCAN 四项误差都低，但落后于两列全解收缩 SCAN。以两位小数发表的结合能，若按最近数舍入，单条理论值本身可有约 0.005 eV 的舍入差，一对差值可达 0.01 eV。PBE0 与常规 QZVP 的逐线 MAE 相差仅约 0.0025 eV，不能据此认定优劣。

|方法|逐线 MAE|分子等权 MAE|最大绝对误差|四对差值 MAE|PBE0 误差更小的线数|
|---|---:|---:|---:|---:|---:|
|atomx + PySCF PBE0，网格 3|0.14746|0.12877|0.63840|0.35652|—|
|文献 SCAN，常规 def2-QZVP|0.14500|0.13815|0.65000|0.34250|8/16|
|文献 SCAN，全解收缩 def2-QZVP|0.11938|0.10333|0.48000|0.30750|5/16|
|文献 SCAN，常规 def2-TZVP|0.53750|0.53241|1.11000|0.36250|16/16|
|文献 SCAN，全解收缩 def2-TZVP|0.11750|0.10167|0.51000|0.31250|5/16|
|文献 IP-CVS-EOM-CCSD*|0.37625|0.36259|0.88000|0.30250|14/16|

所有误差单位为 eV。与 IP-CVS-EOM-CCSD* 相比，PBE0 的绝对线位误差更低，四对相对位移误差更高。四对依次为 CO₂ 的 C 减 O、乙腈的甲基 C 减腈基 C、甲酸的羟基 O 减羰基 O 和臭氧的中心 O 减端位 O。第一对跨元素，不能把这组差值都解释成同一元素的化学位移。

## SCAN 受限开壳层候选未通过

三个计算组均通过单次 SCF 和位点检查。[网格 3](scan3.json)与[网格 4](scan4.json)的最大线位差为 0.01954 eV，出现在 CO₂ 的 O 1s。另有甲酸羰基 O、臭氧中心与端位 O 超过 0.01 eV。**网格稳定性和四列挑战均失败。** 以下结果用于诊断，保留两组的全部位点。

|atomx + PySCF|逐线 MAE|分子等权 MAE|最大绝对误差|四对差值 MAE|
|---|---:|---:|---:|---:|
|SCAN，网格 3|0.49749|0.50168|1.00050|0.31204|
|SCAN，网格 4|0.50172|0.50514|1.01684|0.31756|

[汇总结果](scan.json)中，网格 4 的逐线绝对误差比文献四列小的次数按表中顺序为 0、0、12、0，各以 16 条为分母。仅与常规 def2-TZVP 比较时四项均较低。相对常规 def2-QZVP，只有四对差值 MAE 较低。两种全解收缩 SCAN 与 IP-CVS-EOM-CCSD* 均在四项汇总误差上更低。两个网格的所有线均偏高，因此有必要检查共同的系统误差。对相对位移的改善不意味着绝对结合能也改善。

## 如何复核

[计分程序](scan.py)按 SHA-256 固定来源，并从 Golze 原件提取 16 个实验值。每次读取 Jana 与 Herbert 表 S1（第 S5 页）和表 S2（第 S6 页）的实验值、前两列 ΔSCF 结合能。另读 Mester 与 Kállay 附件中 `benchmark` 工作表第 37–101 行的 A、B、C、E 列，先按分子式和位点选定同 16 条，再核对实验值。CCSD* 列来自 [Jangid 等](https://doi.org/10.1021/acs.jpclett.4c00957)，包含微扰三激发贡献，[转录论文图 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC13085246/#fig2)注明为标量相对论计算。没有运行作者的 Q-Chem 或耦合簇程序。这些对照涉及不同轨道处理、基组、相对论近似与求解器，单次横比无法把误差归结到某一项。

从仓库根目录运行下列命令。依赖 `pdftotext -layout`。三个 atomx 文件使用同一版求解源码，脚本复查几何、方法、SCF 残差、全部位点和原始预测与总能差的一致性。报告仅保留外部表格的汇总误差和比较结果。重新进行 SCF 时，按 [XPS 重放说明](xps.md)分别生成名为 `xps.json`、`scan3.json` 和 `scan4.json` 的三组结果，并对计分程序加 `--runs` 指向它们的目录。新进程产生的 SCF 数值末位变化会改变输入哈希，复算应比较物理量和各项判据。

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
d=$(mktemp -d)
curl -fL https://ndownloader.figshare.com/files/21789834 -o "$d/coordinates.txt"
curl -fL https://ndownloader.figshare.com/files/21789825 -o "$d/primary.pdf"
curl -fL https://www.asc.ohio-state.edu/herbert.44/reprints/JCP_158_094111_suppinfo.pdf -o "$d/scan.pdf"
curl -fL https://ndownloader.figshare.com/files/62938246 -o "$d/cc.xlsx"
taskset -c 7 .venv/bin/python docs/non_xas/scan.py "$d/coordinates.txt" "$d/primary.pdf" "$d/scan.pdf" "$d/cc.xlsx" "$d/scan.json"
cmp docs/non_xas/scan.json "$d/scan.json"
taskset -c 7 .venv/bin/python -m pytest -q tests/test_non_xas_scan.py tests/test_non_xas_xps.py
```

## N₂ 自旋空间控制的判据

SCAN 网格 3 的 16 条线全部高估，平均误差 0.49749 eV。此后单独检验 N₂ 上开放自旋轨道自由度是否足以改变误差量级。固定 [CORE65 原坐标](https://doi.org/10.1021/acs.jpclett.9b03423.s002) 0 号 N，所有 def2-TZVP 壳层全解收缩，同一 14 电子 RKS 初态、相同的 1s 定域投影和 β 孔初始密度。保持高斯核 sf-X2C-1e、SCAN 网格 3、IMOM，终态只比较 13 电子 ROKS 与 UKS。ROKS 限制 α 和 β 共用空间轨道，UKS 分别优化。预期允许独立轨道弛豫后 UKS 能量降低。若终态能差量级达 0.1 eV，值得在同一制备下检查其他分子。此操作不改变 16 条线的候选定义。

两终态冻结能一致到 10⁻⁹ Ha，梯度范数 ≤10⁻⁵ Ha，粒子数、正交、占据和自旋平方交叉核验至 10⁻⁷。α 同一位点芯轨道占据，β 留空，重叠与投影均 ≥0.9。独立由两自旋占据子空间重叠计算 ⟨S²⟩ 并与求解器值比较。ROKS 应为双重态 0.75，UKS 报告偏离，若偏离超过 0.05 则不作近纯自旋解释。CPU 7，内存限制 3 GiB，预计少于 150 AO，八重对称存储单个四指标积分数组小于 510 MB。两个终态依次计算。

### 相同 N₂ 初态下的结果

[单点程序](nitrogen.py)与[原始诊断](nitrogen.json)给出以下结果。共同中性态能量 −109.5869890722 Ha，初始空穴行列式能量 −93.8997536134 Ha，两个终态自洽前一致。以原件 409.93 eV 对照，仅计算 0 号 N，未用它替代双位点平均。

|终态|总能 / Ha|结合能 / eV|偏差 / eV|梯度 / Ha|⟨S²⟩|
|---|---:|---:|---:|---:|---:|
|ROKS|−94.5111536603|410.23438|+0.30438|4.75×10⁻⁸|0.75000|
|UKS|−94.5215164457|409.95239|+0.02239|2.81×10⁻⁸|0.81418|

两个自旋通道的轨道重叠均超过 0.9990，位点投影超过 0.99999。允许 α、β 轨道独立弛豫使该位点的终态降低 0.28199 eV，初态不变。UKS 行列式的自旋平方较 0.75 高 0.06418，超过预设的 0.05。结合能更接近实验并不能证明所得行列式具有纯双重态自旋，这个结果也不能直接外推至其余体系。

沿用上方环境与坐标。单进程两次从中性态到两个芯孔解分别用时 11.96 和 14.38 秒，峰值 RSS 分别为 399860 和 399932 KiB。两次输出字节相同，共享机未隔离其他任务，不作加速比较。

```bash
taskset -c 7 .venv/bin/python docs/non_xas/nitrogen.py "$d/coordinates.txt" "$d/nitrogen.json"
cmp docs/non_xas/nitrogen.json "$d/nitrogen.json"
```
