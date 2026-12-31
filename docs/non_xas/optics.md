# 硅光学介电谱的同网格检验

本页保留裸动量的初始对照。沿用相同实验采样的后续[非局域速度算符检验](../gw_p0/si.md)和[周期自洽 GW 后的光学 BSE](../gw_p0/cycle.md)分别报告网格变化。

## 评分前协议

复核现有 4×4×4 Γ 中心 ABACUS 硅结果。假设裸动量的固定展宽 IPA 用单边洛伦兹和有限窗 KK 会引入虚部静态尾巴和色散端点误差。保留同一占据、能带、简并空间、展宽 0.01 Ha、单位和无剪刀修正。比较原 x 分量、同分量因果双极点、立方不可约星的迹平均。以迹平均双极点为候选。横轴取室温 Aspnes–Studna 整个实测 n、k 表的全部能量，复介电函数按 (n+i k)² 计算。所有计算在原 exciting 网格上线性插值至实验点，不能外推、移峰或归一化。固定 100 Ry 主算，150 Ry 控制。对实部和虚部分别取 R、MAE、Pearson r。两种截断的两分量 R 与 MAE 都更低才算优于原算或同窗 exciting。外码复现与实验分别判断。数据不足时不声明全球领先。

单芯 CPU 12，库单线程，额外工作集 <1 GiB，以全带跃迁分块计算。先用单跃迁极点和正负频共轭、无损端点、对称性及与原正频减负频逐点等价验证。若解析门失败，停止实验判定。保留原接口。未考虑非局域赝势速度对易子、电子空穴及局域场。用时从相同跃迁输入至复介电函数，不含上游 DFT。内核速度以 2 对 ABBA、起止负载 ≤8、进程 CPU/墙钟 ≥0.85、每对 >1 和中位 ≥1.2 判定，与不同物理的改动分开。

## 加密前的追加协议

4³ 时两组成对截断的 R 在 0.0001 内相符，离实验仍远且不及 exciting。假设 k 采样限制精度。保留 100 Ry / 32 带主算，原始 Si.UPF、光学算符、展宽、频率网格、实验样本均固定，追加 8³ 和 12³ 的 Γ 中心 SCF。exciting 也用原参考输入的晶格、物种和 LDA_PW，保留动量与介电计算，分别重跑 4³、8³、12³。比较均使用各自原生频率，核对能量覆盖。同格实、虚部的 MAE 与 R 均较低才判优，且两细格需共同通过。12³ 相对 8³ 的上述每项变化 <5% 才称这两个网格稳定。若仍不稳定则标出限制并停止本轮，不调峰位或宽度。两码各一核，CPU 12、13，单进程上限 3 GiB。12³ 约 75 个星，波函数约 180 MiB，按 k 逐文件流入，计时包含 SCF 单列。不能以两码差归因单个物理项。

追加计时复验。首轮 2×ABBA 通过，原始时钟约 0.32–0.35 ms 对 2.40–2.82 ms。原件重新导入比对时，计时进程与 ABACUS 12³ 同在 CPU 12，最低 CPU/墙钟低于 0.51，四对比率为 0.78、17.66、6.83、18.91，判为无效。待 SCF 结束后在同一核复验一次，用下列独立计时记录决定是否确认，只计预热后同公式、同输入。

## 无平移的介电谱

[实验](https://doi.org/10.1103/PhysRevB.27.985)为室温 ⟨111⟩ n 型 Si，掺杂 2.3×10¹⁴ cm⁻³。[CC0 转录](https://raw.githubusercontent.com/polyanskiy/refractiveindex.info-database/master/database/data/main/Si/nk/Aspnes.yml)有 46 个波长（0.2066–0.8266 μm）。逐个用 1.2398419843320026 eV μm 转换，全窗均在计算范围内。R 为残差平方和除以实测平方和，MAE 与 R 均无量纲，不作谱强缩放。

|4³ 方法|Re 的 R / MAE|Im 的 R / MAE|
|---|---:|---:|
|原 x 单边和有限窗 KK，100 Ry|2.02055 / 21.746|2.23237 / 19.660|
|x 因果，100 Ry|2.04098 / 21.517|2.19960 / 19.466|
|因果迹平均，100 Ry|1.64091 / 19.325|1.75053 / 17.597|
|因果迹平均，150 Ry|1.64092 / 19.324|1.75055 / 17.597|
|exciting 存档 11 分量|1.36451 / 17.240|1.41040 / 16.545|

第一项变化单独看未能改善实部 R，迹平均起主要作用。原对照及新算都从占据恢复准确星权重，避免 KPT.info 四位小数截断。100/150 Ry 各保留 32/40 条带，所以这里只检验联合变化。用 [causal_dielectric](../../src/atomx/embedding/band_optics.py) 对每个跃迁能 d 和含自旋、星权、长度规范偶极平方的 s 计算
`ε(z) = 1 + (4π/V) Σ s [1/(d−z) + 1/(d+z)]`，其中 `z = ω + iη`。对立方晶体的不可约点，单取每个代表点的 x 投影未遍历星；对整个迹求平均保持所有简并通道。配对分母在零频虚部严格为零。与直接双极点及原正负频之差核对，容差 10⁻¹³。

|重新自洽与同格比较|Re 的 R / MAE / r|Im 的 R / MAE / r|
|---|---:|---:|
|atomx + ABACUS 4³|1.64091 / 19.325 / 0.6411|1.75053 / 17.597 / 0.3645|
|exciting 4³|1.36381 / 17.224 / 0.6057|1.41041 / 16.543 / 0.2979|
|atomx + ABACUS 8³|0.43535 / 9.850 / 0.7408|0.41794 / 9.867 / 0.5916|
|exciting 8³|0.44077 / 9.509 / 0.7100|0.40159 / 9.021 / 0.5327|
|atomx + ABACUS 12³|0.21352 / 6.619 / 0.8665|0.20789 / 6.341 / 0.8102|
|exciting 12³|0.23207 / 6.507 / 0.8526|0.21153 / 6.147 / 0.7833|

**12³ 的两个分量均有更低 R、更高 r，但 MAE 较高。** 8³ 到 12³ 两码变化均远大于 5%，未过稳定与整体比较门。4³ 的外码重算用 33 分量，保留与冻结 11 分量的小差异。两边沿用各自的基组、晶格、势和光学算符，后续需先解决 k 收敛、非局域速度和电子空穴相互作用，尚不能给出收敛后排名。

## 开销与复验

[计时记录](optics.json)中 896 个跃迁、400 个频点，A 直接 NumPy 两项，B 编译后的等价配对实算，不分配跃迁数乘频点数的工作数组。独立复验四对 A/B 为 7.89、7.65、7.00、7.58，中位 7.62。该段约由 2.4 ms 降至 0.33 ms。数字只含热核，不含 JIT、SCF、波函数读取或速度矩阵。记录附有计时时的源码哈希，此后仅排序导入，再核对两套评分完全不变。ABACUS 8³、12³ 单核整次运行分别 17.37、41.85 s，峰值 192892、320504 KiB。exciting 4³、8³、12³ 为 3.65、5.15、8.38 s，峰值 ≤156376 KiB。并发运行且输出不同，不据此比较端到端速度。

从仓库可离线复验两套档案。[4³](si.npz)和[细网格](mesh.npz)只保存评分所需光学权重、跃迁能、实验和对照采样。100 Ry 逐格为 896、3248、8064 个跃迁。[网格记录](mesh.json)含输入和可执行文件哈希。重建还需 ABACUS v3.11.0-beta16 f8bdd93e9 的 si_pw 和 si_pw150 原始目录、同一 Si.UPF、exciting 光学测试样例和程序。本仓库不分发这些程序与波函数。

```bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
d=$(mktemp -d)
.venv/bin/python docs/non_xas/optics.py --timing "$d/optics.json"
.venv/bin/python docs/non_xas/mesh.py "$d/mesh.json"
.venv/bin/python -m pytest -q tests/test_non_xas_optics.py tests/test_band_optics.py
```

如需重建，在 ROOT 下取上述两套原始计算，在 REF 下取 `test/test_farm/properties/LDA_PW-optical_properties-Si/ref`。设好 ABACUS、EXCITING、ASPNES 绝对路径。新建目录只更改下列参数，其他沿用原件。两套程序须能运行，其中 ABACUS 的 MPI 初始化需要本机 UCX 可用。

```bash
for n in 8 12; do
  mkdir "$d/ab$n"
  cp "$ROOT/si_pw/"{INPUT,STRU,Si.UPF} "$d/ab$n/"
  sed "s/^4 4 4/$n $n $n/" "$ROOT/si_pw/KPT" > "$d/ab$n/KPT"
  (cd "$d/ab$n" && "$ABACUS" > run.log 2>&1)
done
for n in 4 8 12; do
  mkdir "$d/ex$n"
  cp "$REF/Si.xml" "$d/ex$n/"
  sed -e "s/ngridk=\"4 4 4\"/ngridk=\"$n $n $n\"/" -e '/<expiqr>/,/<\/expiqr>/d' -e '/<moke\/>/d' -e '/<shg>/,/<\/shg>/d' -e '/<elnes/d' "$REF/input.xml" > "$d/ex$n/input.xml"
  (cd "$d/ex$n" && "$EXCITING" > run.log 2>&1)
done
.venv/bin/python docs/non_xas/optics.py --archive "$d/si.npz" --export "$ROOT" "$REF/EPSILON_11.OUT" "$ASPNES" "$d/new.json"
.venv/bin/python docs/non_xas/mesh.py --archive "$d/mesh.npz" --export "$d" "$ABACUS" "$EXCITING" "$d/new-mesh.json"
```

第二个导出始终用发布的 4³ 输入作一致性基线。时钟、日志和舍入可能随编译及机器改变，须复核源身份和观测量。
