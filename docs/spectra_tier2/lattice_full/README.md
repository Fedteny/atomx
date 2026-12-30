# Cu K 边的晶向相关全阶热传播

[预先约定](protocol.md) · [求解器](../../../src/atomx/scattering/reciprocal.py) · [驱动](../../../scripts/cu_k_lattice_full.py) · [两壳结果](report.json) · [六壳结果](six/report.json)

**两种谐振动模型都没有通过冷却差谱检验。** 把短程的协方差模型延伸到团簇内所有传播段后，11 K 减 293 K 的全窗 R 变化不到 0.00013。长短程使用不同的热模型只能解释很小一部分偏差。保持原默认值，不将振动模型与[内禀卫星](../satellites/README.md)叠加。

下表各格为 3–9 和 7–9 Å⁻¹ 的 R。各列共用[相移、电子衰减和实验协议](../dispersion/README.md)。2、6 壳是中子测得的谐力常数范围，取自不同温度的文献，不指 EXAFS 路径阶数。窗内版仅替换半程 8 Å 以内路径的热模型。全阶版对更长的回程也使用同一模型的逐段纵向投影。

|观测|原 Debye|[两壳窗内](../lattice/README.md)|两壳全阶|[六壳窗内](../six_shells/README.md)|六壳全阶|
|---|---|---|---|---|---|
|11 K|0.13336 / 0.21546|0.11922 / 0.18573|0.11892 / 0.18526|0.12382 / 0.19551|0.12362 / 0.19517|
|293 K|0.10776 / 0.24484|0.06397 / 0.11600|0.06301 / 0.11376|0.07142 / 0.14930|0.07080 / 0.14751|
|冷却|0.21321 / 0.25407|0.25134 / 0.30910|0.25121 / 0.30853|0.22821 / 0.27676|0.22809 / 0.27630|

各单温的两窗 R 均下降。独立的 190→300 K 最近邻纵向均方相对位移增量见[四壳比较](../six_shells/README.md)。从两壳切换到六壳时该增量的偏高程度由 21.7% 降到 11.1%，冷却差谱也改善，但单温谱的残差更高。过强的热衰减有可能抵消部分过高的电子振幅。当前谐模型没有包含热膨胀、非谐累积量或温度依赖的电子结构。

## 如何避免重复阻尼

每个温度下从三维相对位移张量 D(R) 构造 σ²(R)=uᵀD(R)u，u 为单位键向量。对 177 位点的所有非零位移，取绝对值并按分量排序后得到 45 组，逐一检验组内等价。代表 (0,3,3) 和 (1,1,4) 同长，不能共用一个 σ²。通过 cubic_k_edge_series 的 orbit_factors 参数传入 exp(−κ|R|−p²σ²)，在立方群投影前逐段施加。κ 包含原传播自能与 1s 寿命。新接口和原长度接口 leg_factors 二选一，前者只允许立方群不变的实透射系数。

令 F 为有限团簇全阶逐段回程，L 为窗内逐段求和，W 为短路径相关方差与弯折已替换的窗内版整谱。新旧逐段差要减去窗内已有贡献。

```text
χ = W + (F晶格 − FDebye) − (L晶格 − LDebye)
  = W + outside
```

[两壳](mesh80.csv)与[六壳](six/mesh80.csv)逐点保留 F晶格、单次散射、残差、窗内逐段差和 outside。窗外仍是逐段阻尼，未包含任意长路径的整条位移协方差。两壳与六壳的最大 |outside| 分别为 0.001638 和 0.001010。40³→80³ 的端点温度增量变化分别为 2.14×10⁻⁷ 和 2.11×10⁻⁷。原两壳专用版本与统一入口的 732 点逐位相同。

[独立稠密解](../../../tests/test_reciprocal_orbits.py)直接在球面求积、显式构造 37 位点的 333 通道平移并取三极化平均。与 24 通道约化解在两种方向权重下的 χ 差低于 3×10⁻¹⁶。[表格和实测门](../../../tests/test_cu_k_lattice_full.py)保留两项严格预期失败。数值收敛无法保证低温和室温的差别正确。

## 重放

从仓库根目录执行。前三个计算步骤所用相移和窗内闭路表随库提供。compare.py 的[实验输入](../satellites/README.md#重放)另需本地实测档。

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
D=docs/spectra_tier2
OUT=$(mktemp -d)
for s in 2 6; do
  for n in 80 40; do
    .venv/bin/python scripts/cu_k_lattice_full.py "$OUT/$s" "$n" --shells "$s"
  done
done
.venv/bin/python "$D/lattice_full/compare.py" "$OUT/2" "$D/lattice/ten/prediction.csv"
.venv/bin/python "$D/lattice_full/compare.py" "$OUT/6" "$D/six_shells/prediction.csv"
```
