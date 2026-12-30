# Cu L₂,₃ 角积分与 hBN B K 芯激子

## 计算前冻结的检验

- [EELS DB Cu](https://eelsdb.eu/spectra/copper-2/) 已由 ELP 扣背景，100 kV，入射与收集半角均 3 mrad。沿用既有 Cu LAPW 输入、932.7 eV 锚、分裂和 0.5/3.5 eV 高斯宽度，不调能量、宽度、厚度。若有[关联低损](https://eelsdb.eu/spectra/copper/)，用含零损的实测全核线性卷积一次，与单散射、平行束和偶极极限分开。假设实测低损能改善高能侧强度。930–970 eV 固定网格按窗内总面积归一，r 上升且平方残差比 R 下降才算改善。数值门为角积分加密相对误差 <10⁻⁵。停止于这组对照，保留负结果。
- hBN 体相 AA′，a=2.504、c=6.661 Å，PBEsol，6×6×2 基态，3×3×1 与 4×4×2 BSE，B 1s 到 12 条空带，屏蔽 40 空带，gqmax=2，半宽 0.018 Ha 固定。假设核空穴吸引增强层外低能共振。以 singlet 层外主峰 ±1 eV 的层外/面内面积比 >2、相对 IP 峰红移和两网格峰位差 ≤0.5 eV 为检查，任一失败保留为诊断。计算长波极限的方向依赖，不把光学输入外推为已验证的有限 q。
- 32 逻辑核、可用约 96 GiB，单线程。单芯轨道，激子空间至多 384 维，复矩阵约 2.3 MiB，LAPW 与屏蔽预计各任务 <4 GiB。Cu 逐块卷积，单任务 <0.5 GiB。

补充实验门（读取谱形前）：[Bertoni hBN 多晶](https://eelsdb.eu/spectra/hexagonal-boron-nitride-2/) 的 B K 边取 150–180 eV 拟合幂律背景，188–210 eV 同窗面积比较。粉末取 (xx+yy+zz)/3，300 kV，0.2/2.55 mrad，加入[关联低损](https://eelsdb.eu/spectra/hexagonal-boron-nitride/)一次。保留原始主峰差，检验谱形时按各模型层外主峰分别对到实验 189–195 eV 内最大值，再比较 IP、singlet，同样要求 r 升且 R 降。该峰锚定不检验绝对能量。低损负计数截零、以实测零损峰最大值作零点，不再另加仪器高斯。

Cu 额外数值检查。六轴平均只作原输入复现。固定相同电子态，不改变分波，利用整壳 2p 求和的旋转协变性，将一个方向的算符按终态 ℓ 逐块求迹并除以 2ℓ+1，获得连续方向平均。用独立 19 阶 Lebedev 定向强度积分核验至相对 10⁻⁹。对 0.001、0.25、1 bohr⁻¹ 粗网格区间加密至间隔 0.05、0.025，角积分总 L1 差要 <10⁻⁴。保留六轴和细网格两套，均不得按实验挑选。一次一个 k 点和一条边，最多约 100 MiB 波函数与投影。

看到 Cu 全核结果后追加归因。假设改善主要来自零损展宽。用负能侧自零损最大值对称镜像到正能侧作为近似零损核，保留原始负侧噪声，不设切窗或拟合函数。各自卷积一次，若仅镜像已贡献 R 降幅过半则支持假设。此对照不改变主门。

## 与实验比较

**Cu 的提升主要来自把实测能量响应带入计算。** 以下数据沿用文首固定能轴。
零损镜像单独解释全核 R 降幅的 80.03%。镜像把负能侧的噪声和任何能量增益也算入，
只能用来区分量级，不能精确分离仪器和多次散射。完整低损核同时包含两者。
此比较以实测低损为条件，不能证明从头算出了损失函数。

|Cu L₂,₃ 模型|r|R|
|---|---:|---:|
|连续方向平均，单芯损|0.31549|0.23325|
|仅镜像零损响应|0.59076|0.06049|
|实测全核，平行束|0.89950|0.01765|
|实测全核，偶极|0.90044|0.01748|
|实测全核，会聚束和有限 q|0.90101|0.01739|

[角积分与粉末平均](../../../src/atomx/embedding/elnes_aperture.py)用入射、收集球冠的交集除以入射立体角，
再以 log(q²) 为变量，对 S/q² 分段积分，角度均为半角。按末态 ℓ 对算符的磁量子数求迹，
保留径向相干，用显式 19 阶球面积分核验。会聚束相对平行束改变单芯损总 L1 约 10.74%
（分母为会聚束），但两者面积归一后的谱形很近。相同粗 q 网格下，用六轴替代全方向平均
的相对 L1 差为 0.0825%。角求积 48→96 与 q 步长减半的差分别为 4.30×10⁻⁸、1.34×10⁻⁷。
低损按原始零损通道居中，负强度截零，整体归一，只做一次线性卷积，左右溢出均计入守恒。
温度、厚度未从芯损反演。不含束斑相干、角度再分配、横向相互作用或 Cu 芯激子。
旧高斯宽度继续固定，若包含仪器贡献会有重复展宽风险。

**hBN 的峰间距改善，整谱比较没有稳定改善。** 实测扣背景后两个局部峰在 195.0 和
202.0 eV。细网格 IP 给出层外和面内主峰间距 9.758 eV，singlet 为 6.526 eV。
裸 BSE 层外主峰 171.562 eV，距实验首峰 23.438 eV，IP 也差 18.963 eV。
只检验各自首峰锚定后的谱形。BSE 相对 IP 红移 4.475 eV，±1 eV 区间层外/面内比
145.5，网格变化 0.124 eV。两种模型的相对排序随网格反转。

|hBN 网格|IP r / R|singlet r / R|
|---|---:|---:|
|3×3×1|0.7832 / 0.1548|0.8256 / 0.1293|
|4×4×2|0.8412 / 0.1195|0.8313 / 0.1242|

![hBN 的光学极限方向响应](direction.png)

[原始介电张量](hbn_tensor.csv)由外部 exciting 的全电子 BSE 求得，atomx 完成几何与
谱比较。图中仅保留芯边贡献，S/q² 正比于 ε₂,ab sin²θ + ε₂,c cos²θ，θ 相对 c 轴，
忽略完整介电分母。单晶方向图未做能量对齐。EELS 实验样品为粉末，不能验证方向分布。
尚无有限动量色散、完整 Bethe 面及独立 q 分辨实测门。低损关联记录含零损与非弹性事件，
未重复加 1.2 eV 高斯。理论能窗外按零处理，不能据此判断高能尾。
[Cu 预测](cu.csv)与[BN 预测](bn.csv)按原始通道输出，评分与 SHA 见[结果](metrics.json)。

## 数据归属与复算

Cu 为 Y. Kihn，J. P. Ngantcha、M. Gerland、Y. Kihn、A. Rivière，
Eur. Phys. J. Appl. Phys. 29, 83–89 (2005)。hBN 为 G. Bertoni，
J. Verbeeck、S. Van Aert、G. Bertoni，Ultramicroscopy 106, 976–980 (2006)。
数据库见 [Ewels 等 2016](https://doi.org/10.1017/S1431927616000179)。
四个实验文件按上方网页的下载地址读取，磁盘输入核验 SHA-256。晶格为固定代表值，
[结构参数范围](https://www.mdpi.com/2079-4991/15/20/1567)只供物理尺度核对。

从仓库根目录使用已有的 [LAPW 导出与独立芯损谱](../../exciting_2026_12_30/phase2/cu_nio.md)。
本机 CU_WORK=/tmp/ax4-cu-lapw、EXCITING=/tmp/ax2-exc/b/src/exciting_serial，
SPECIES=$HOME/code/exciting/exciting/species。Cu 的 summary 必须对应实际读取的原目录。
本轮 exciting 与动态库 SHA-256 分别为
`4b1a7067f0b06f532f23544ee729cd95de6014c45609e94ddf9528d68faf9773` 与
`17fb41744dd63601efaeb0f248313ba729bc318e863962fd2172f40b52b3934f`。
WORK 和 OUT 可与 [Cu K 重放](../exafs/README.md)共用。

```bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
mkdir -p "$WORK" "$OUT/eels"
base=https://eelsdb.eu/wp-content/uploads/2015/09
curl -fL "$base/Dspec16f4H0.msa" -o "$WORK/21635.txt"
curl -fL "$base/DspeciDRgmA.msa" -o "$WORK/21634.txt"
curl -fL "$base/DspecnOA4UQ.msa" -o "$WORK/21614.txt"
curl -fL "$base/DspecEIn4Xv.msa" -o "$WORK/21611.txt"
ae="$WORK/cu-ae.npz"
.venv/bin/python scripts/exciting_cu_lapw_elnes.py "$CU_WORK" "$ae"
.venv/bin/python scripts/tier2_hbn.py "$WORK/bn" "$SPECIES" "$EXCITING"
.venv/bin/python scripts/tier2_cu_powder.py "$CU_WORK" "$ae" "$WORK/powder.npz"
.venv/bin/python scripts/tier2_eels.py "$WORK" "$ae" "$OUT/eels"
.venv/bin/python scripts/tier2_compare.py "$WORK" "$OUT"
```
