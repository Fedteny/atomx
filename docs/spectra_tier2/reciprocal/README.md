# Cu K 多温度全阶传播的互易求解

[计时前约定](protocol.md) · [数值实现](../../../src/atomx/scattering/reciprocal.py) · [正向预测](../production/README.md) · [有限动量色散与实验](../dispersion/README.md)

**11 K 与 293 K 的两温预测从 69.28 s 降至 34.56 s，峰值常驻内存从 773.27 降至 450.93 MiB。** 配对速度比中位数为 2.004×，内存中位数降 41.7%。计时固定原 3/5 光学极点档和 60 条横向弯折，保留 177 位点、ℓ≤12、1929 个约化通道、全阶散射及半程 8 Å 内的 198596 条有向闭路。未改变能量网格、几何、相移、温度、极点或误差预算。

## 做法

本文计时采用默认的复双精度直接解。后续 [91 点多温重放](../kgrid/README.md)增加了可选的 `refine=True`，
用复单精度分解和原方程复双精度迭代修正求同一复对称系统。两次测量的起点、能窗和计算范围不同。

[原 293 K 剖析](../production/profile.json)中全阶传播占 80.0%。当前的 `cubic_k_edge_series` 在每个 k 上复用平移和角向系数。立方团簇中以中心 p_z 为源，利用 D₄ₕ 将 532 种非零位移映射至 x≥y≥0、z≥0 的 109 个代表。每个温度在投影前逐段施加该长度上的总衰减，再单独解方程。块只保留一个 k，避免把整个频率网格常驻内存。

复球谐的互易关系为 UᵀJ=JU，其中同一站点同一 ℓ 的 J(m,−m)=(−1)ᵐ。取含轨道相位的展开矩阵 Q 和 G=QᵀJQ，得到 H=G Uᵣ 为复对称矩阵。G 每行恰有一个非零元，这个算例有 852 行的非零元在对角线之外。令 b=diag(√t)，p 表示中心 p_z 通道，s=b H[:,p]。只组装上三角，并用 LAPACK zsysv 求解

```text
(G − b H b) y = s
单次回程 = sᵀ G⁻¹ s / Gpp
全阶回程 = sᵀ y / Gpp
```

收缩使用转置，保留复相位。乘中心相位后取实部得到 χ。将残差映回原方程并归一化。只允许精确立方对称、同轨道等价站点具有相同实相移、对立方群不变的实衰减。长度接口 leg_factors 保持原行为，[方向接口 orbit_factors](../lattice_full/README.md)按绝对分量排序去重，保留同长不等价位移。上限为 ℓ=16、原通道 40000、约化通道 3000、接收通道与站点组合 400 万、单 k 平移块 1 GiB、衰减表 256 MiB，另计矩阵和工作区。达不到条件时显式拒绝。

[直接矩阵测试](../../../tests/test_reciprocal.py)含 (2,1,1) 整壳以检查非对角互易置换。只用高对称小壳会漏掉这一步。[独立求解器对照](solver/README.md)将 G 统一除以 16，对单个线性系统的求解阶段测得 1.616×，与以下正向实测分开。

## 配对计时与精度

每次用新进程在逻辑核 8 单线程预热同规格单点，按 A₁ B₁ B₂ A₂ 各跑一次。A 为原逐温 direct，B 为 reciprocal。取两对 A/B 的中位数。四次运行均满足一分钟负载 ≤8 和进程 CPU 时间占比 ≥0.85。

|范围|A 时间中位数 / s|B 时间中位数 / s|配对速度比|
|---|---:|---:|---:|
|[7 个 k 的全阶传播](stage.json)|8.681|4.891|1.799×|
|[61 个 k 的完整两温正向](end.json)|69.278|34.557|2.004×|
|[1/3 色散 61 个 k 的两温正向](../dispersion/end.json)|62.191|28.276|2.199×|

原 3/5 完整计时按运行顺序为 71.751、34.798、34.317、66.805 s。包括重新读紧凑 JSON、相关六段、逐温全阶传播、弯折和写 NPZ。不含解释器启动、编译预热、上游自洽电子结构、实验打分或 FEFF10。另一次 [1/3 色散计时](../dispersion/load_failed.json)在 B₂ 与 A₂ 超过负载上限，该轮作废。待负载下降后在同一 CPU 重新跑完四次，依次为 64.645、28.373、28.178、59.738 s，最大 |Δχ| 为 1.67×10⁻¹⁶。表中该行基于重测。两组计时均使用加入晶向接口以前的长度接口版本，未包含低 k 延伸和卫星卷积。

- 最终驱动[十温度逐点重放](ten.csv)对照原直接求解器。610 点含弯折的 χ 最大差 2.013×10⁻¹⁶，全阶最大归一化残差 7.717×10⁻¹⁶，高 k R 最大差 1.444×10⁻¹⁵。[核对记录](ten.json)含输入与代码指纹。
- 用节省的计算量扩大了原来只检查三个 k 的分波复核。原 3/5 输入下，11 K 和 293 K 的 61 点全部从 ℓ=12 提至 14，含弯折的 χ 最大差分别约 4.27×10⁻⁵ 和 1.97×10⁻⁵。[加密结果](refined.json)与[逐点值](refined.csv)保留旧、新两档。新 1/3 输入的[加密检验](../dispersion/refined.json)单列。
- 默认测试 457 项通过。专题测试 194 项通过，另有一项[扩大共线族的严格预期失败](../focus/README.md)。两组有交集。

## 重放

从仓库根目录执行。计时须在空闲时逐项进行，脚本验证线程、CPU 亲和性、负载、输入和输出，失败时保留记录。预测与计时只用仓库文件，温度打分及加密的实验对照另需[本地实验输入](../../cu_k_solid/README.md)。分波加密还需按[上游重放](../../cu_k_solid/replay.sh)和[汇总步骤](../../cu_k_solid/README.md)生成本地 results.npz。

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
R=docs/spectra_tier2/reciprocal
OUT=$(mktemp -d)
taskset -c 8 .venv/bin/python "$R/paired.py" "$OUT/stage" --stage
taskset -c 8 .venv/bin/python "$R/paired.py" "$OUT/end"
taskset -c 8 .venv/bin/python "$R/paired.py" "$OUT/tf" --tf
.venv/bin/python scripts/tier2_cu_predict.py docs/spectra_tier2/production/ip16_32.json "$OUT/ten.npz" --temperatures 11 50 100 150 175 200 225 250 275 293 --bending
.venv/bin/python "$R/verify_ten.py" "$OUT/ten.npz" "$OUT"
.venv/bin/python "$R/refine.py" docs/cu_k_solid/results.npz "$OUT"
```

[驱动身份](sources.json)分别记录原逐温代码、首次互易计时版本和支持两个相移档的版本。核函数在两次互易版本间保持相同。若需复查计时原件，用以下命令在临时副本恢复首次互易版本。[更早的逐温剖析](../production/README.md)使用另一份差异文件，两者均从最终版本独立恢复。

```bash
COPY=$(mktemp -d)
mkdir -p "$COPY/scripts" "$COPY/$R"
cp scripts/*.py "$COPY/scripts/"
cp "$R/paired.py" "$R/refine.py" "$R/ten.csv" "$R/ten.json" "$COPY/$R/"
cp -R docs/spectra_tier2/production "$COPY/docs/spectra_tier2/"
patch --batch --fuzz=0 -d "$COPY" -p1 < "$R/before_tf.patch"
sha256sum "$COPY/scripts/tier2_cu_predict.py" "$COPY/$R/paired.py" "$COPY/$R/refine.py"
```
