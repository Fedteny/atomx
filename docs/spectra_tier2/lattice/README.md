# Cu K 边各向异性晶格振动

[事前约定和追加检验次序](protocol.md) · [两温数值检验](report.json) · [十温及 APS 评分](ten/report.json) · [逐路径阶数改变量](ten/prediction.csv) · [各壳位移](ten/shells.csv)

**十个单温谱的两窗误差都下降，冷却差谱两窗都退步，未通过联合标准。** 保持原默认值。该实验只改变 8 Å 半程内的振动模型，长回路继续沿用逐段 Debye。沿用 [TF 1/3 电子输入、Kuzmin 铜箔和 APS 数据处理](../dispersion/README.md)，不调整能零、振幅或力常数。两窗分别为 3–9 和 7–9 Å⁻¹。R 为带符号 k²χ 相对于实验的残差平方和除以实验平方和。单散射列只替换二段往返。晶格列替换窗内全部路径及原共线弯折。

|观测|全窗 Debye|全窗单散射|全窗晶格|高 k Debye|高 k 单散射|高 k 晶格|
|---|---:|---:|---:|---:|---:|---:|
|11 K|0.133359|0.125475|0.119216|0.215463|0.201409|0.185733|
|293 K|0.107764|0.075868|0.063969|0.244837|0.164352|0.115995|
|11 K 减 293 K|0.213213|0.235304|0.251336|0.254070|0.274976|0.309101|
|APS 导数边能|0.361585|0.305808|0.281114|0.391875|0.303736|0.218003|
|APS 文件头边能|0.513230|0.453244|0.421830|0.475279|0.395770|0.292084|

293 K 全窗 r 从 0.961225 到 0.967790，高 k 范数比从 1.308828 到 1.030628。冷却差谱高 k 范数比从 1.072237 升至 1.204594。两窗冷却 R 仍低于[该配置 FEFF10](../dispersion/README.md) 的 0.294758 和 0.327390。十温共用同一批数据，不能当作独立盲测。

## 独立力常数及符号

取 [Vila 等表 I](https://arxiv.org/pdf/cond-mat/0702397#page=5) 转列的 [Nicklow 等铜中子散射](https://doi.org/10.1103/PhysRev.164.922) 49 K 两壳数据。单位 N/m，按键刚度 B 读入。110 的 xx、yy 为 13.278，zz 为 −1.351，xy、yx 为 14.629。沿键和面内垂直本征值分别为 27.907 和 −1.351。200 的 xx 为 −0.041，yy、zz 为 −0.198。用立方对称生成 12+6 个有向邻居。非对角原子间 Hessian 为 −B，对角为 ΣB。两壳截断和跨温度固定力常数是近似，未复原完整色散，也未加热膨胀。

用 63.546 u 换算 kg 后，Σ B(v)(1−cos q·v)/M 的特征值为 ω²。80³ 原胞网格除平移零模外频率均为正，范围 0.1225–7.2025 THz。相对位移张量按下式在原胞倒空间求和，乘 10²⁰ 转为 Å²。

    A(R) = ħ/(MN) Σ(q,s) e eᵀ coth(ħω/2kBT) (1−cos q·R)/ω

闭路半程对各点的导数 g 为入、出方向单位向量之差的一半。使用 V = −Σᵢⱼ gᵢᵀ A(Rᵢ−Rⱼ) gⱼ/2，阻尼 exp(−2p²V)。同位点重复访问保留交叉项。177 位点、198596 条有向闭路按立方对称归为 10、147、977、2405、910 类。330 和 411 等长，但 293 K 的纵向均方相对位移分别约为 0.01321 和 0.01398 Å²。最短 60 条共线族延续[弯折计算](../bending/README.md)，中点相对两端均值的协方差为 A(R)−A(2R)/4。横向两个方向分别积分对应的椭圆高斯径向密度，纵向端到端阻尼只计一次。

两温 40³→80³ 的最大张量元差 1.1941×10⁻⁶ Å²，最大谱差 2.057×10⁻⁶ 以内。弯折求积 16→32 点差小于 2.4×10⁻¹⁶，原 Debye 回代误差小于 5×10⁻¹⁶，十温重算端点差为零。[测试](../../../tests/test_cu_k_lattice.py) 另以 4³ 有限晶格实空间正常模核验量纲和符号。

## 温度尺度

[Vila 等表 II](https://arxiv.org/pdf/cond-mat/0702397#page=6) 的 Cu 数据按 190 到 300 K 的纵向均方相对位移增量比较，消去实验列的常数平移。单位 10⁻³ Å²。

|来源|110|200|211|220|
|---|---:|---:|---:|---:|
|表列实验|2.42|3.80|3.00|4.40|
|Debye 343 K|2.412|3.052|3.191|3.252|
|两壳晶格|2.945|4.460|4.085|4.087|

最近邻增量高于表列实验约 22%，方向与冷却振幅过大相符。单温改善可能包含误差抵消。尚不能归因到某个远邻力常数或电子项。

## 复算与接续

从仓库根目录运行，实验输入位置同[电子基线](../dispersion/README.md)。为[独立六壳检验](../six_shells/protocol.md)提取了共用函数。[十温差分](ten.patch)和[两温差分](endpoint.patch)依次在临时目录恢复两次原始源码。[现行脚本](../../../scripts/cu_k_lattice.py)默认仍计算两壳十温。

```sh
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
OUT=$(mktemp -d)
mkdir -p "$OUT/scripts"
cp scripts/cu_k_lattice.py "$OUT/scripts/"
patch --batch --fuzz=0 -d "$OUT" -p1 < docs/spectra_tier2/lattice/ten.patch
taskset -c 6 .venv/bin/python "$OUT/scripts/cu_k_lattice.py" "$OUT/ten"
patch --batch --fuzz=0 -d "$OUT" -p1 < docs/spectra_tier2/lattice/endpoint.patch
taskset -c 6 .venv/bin/python "$OUT/scripts/cu_k_lattice.py" "$OUT/endpoint"
taskset -c 6 .venv/bin/python scripts/cu_k_lattice.py "$OUT/current"
cmp "$OUT/current/prediction.csv" "$OUT/ten/prediction.csv"
taskset -c 6 .venv/bin/python -m pytest -q tests/test_cu_k_lattice.py
taskset -c 6 .venv/bin/python - <<'PY'
import numpy as np
from scripts.cu_k_lattice import HALF, covariance, debye
x = np.array([[1,1,0],[2,0,0],[2,1,1],[2,2,0]])
r = np.linalg.norm(x, axis=1)
u = x / r[:,None]
d, _ = covariance(80, x, temps=(190,300))
print(1000*np.einsum('ri,rij,rj->r',u,d[1]-d[0],u))
print(1000*np.diff([debye.correlated_debye_msrd(r*HALF, temperature_K=t) for t in (190,300)], axis=0))
PY
```

十温数据中 lattice = debye + d2 + d3 + d4 + d5 + d6 + d_bend。leg_delta 记录相同窗内独立逐段阻尼的晶格与 Debye 之差，不加进本次结果。若全阶逐段也替换，组合式为 lattice + (全阶逐段晶格 − 全阶逐段 Debye) − leg_delta。以 a/2 为单位的整数站点 x 传给 `covariance(80, x[:, None] - x[None])`，首个返回值按温度和站点对索引，单段使用 exp(−p² uᵀA u)。此操作仍不含窗外跨段协方差。本文记录独立诊断，公共接口和默认模型保持原状。
