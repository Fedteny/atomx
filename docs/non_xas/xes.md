# X 射线发射 · 闭壳层原子的 Kα 双线

## 计算前固定的范围

目标是检验逐孔态的非局域 Dirac–Fock 弛豫、静态 Breit 和模型 QED 能否改进 Kα 绝对线位和分裂。固定为 Ne 至 Kr 之间所有中性基态各非相对论壳都全满的元素，即 Ne、Mg、Ar、Ca、Zn、Kr。取质量数 20、24、40、40、64、84 的有限 Fermi 核。与 NIST X 射线跃迁能数据库同一 KL₂ 与 KL₃ 行比较，按实验 Direct 列逐线等权，对照 Theoretical 列。缺失或无法分开两线的行保留标记，禁止从组合值补齐。气相原子与固体、同位素和线心定义的差别限制解释能力。

用中性闭壳层分别移去一个 1s₁/₂、2p₁/₂ 或 2p₃/₂ 电子。三个电荷 +1 的固定 jj 空穴态分别自洽优化。KL₂ 和 KL₃ 光子能取 K 孔总能分别减 L₂、L₃ 孔总能，分裂为 KL₃ 减 KL₂。先看相同轨道模型的 DF，再逐步计入静态 Breit、模型自能与 Uehling 势。全项是主算。所有理论能量未经经验平移。线强另用 K 孔初态轨道的长波 E1 和对应的弛豫光子能，只用于支化诊断。

每态使用 120 及 160 个 B 样条、阶数 11、75 bohr 盒，SCF 残差 ≤10⁻⁹，未阻尼轨道更新 ≤10⁻⁸，同 κ 重叠误差 ≤10⁻⁷，最多 160 次。每条线和分裂的两格差均须小于 0.001 eV。失败先查态和数值精度，不切换实验对象。完整胜出须数值门通过，主算逐线 MAE 和最大绝对误差、逐元素分裂 MAE 三项均小于表列理论。另列逐线胜负，严禁用子集代替全组。预算 36 次解，CPU 8–9，单进程库单线程，3 GiB，单态稠密矩阵最高约 320 阶。先用 Ne 核对占据、符号、单位和校正账本，再启动全组。

首轮核对发现，直接调用 DiracFock.solve 时默认安装的物理网格会替换给定 ns。Ne 两次结果完全一致提示两次未实际加密。该轮不进入网格门。改用与先前 Ne 电离计算一致的显式固定样条网格，并逐态核对原生基维数。固定网格使用 CPU 10–11，先前自动网格探查占 CPU 8–9，重叠期间临时增加 2 GiB。测量只评精度，未用两种网格作速度比较。

## 阈值和分裂的实测结果

[原始行索引](nist.json)逐元素给出 NIST 直接下载地址、文件摘要、实验不确定度与 Ref. 编号。核对 [Direct 与组合值说明](https://physics.nist.gov/PhysRefData/XrayTrans/Html/combined.html)、[理论口径](https://physics.nist.gov/PhysRefData/XrayTrans/Html/theoretical.html)及 [Ar 数据表](https://physics.nist.gov/cgi-bin/XrayTrans/search.pl?element=Ar&lower=&units=eV&upper=)。Ne 的两个 Direct 都标作 KL2,3，同一个 848.61 ± 0.26 eV 混合峰只入实验库一次，不能评价单线。以下主算用 120 样条，160 仅供数值检验。分裂只用五个可分辨对。单位 eV。

|理论|10 线 MAE|最大绝对误差|5 组分裂 MAE|
|---|---:|---:|---:|
|弛豫 DF|10.68599|29.72889|0.44213|
|再加静态 Breit|3.37029|9.55620|0.11139|
|主算，再加 SE 和 VP|1.01505|1.97497|0.15239|
|同表理论|0.40030|0.73900|0.12780|

**主算 2/10 逐线更准，整体未过门。** 按 KL₂、KL₃ 顺序列理论减实验。Mg 为 +0.822、+0.841，Ar 为 −0.109、−0.081，Ca 为 −1.167、−1.190，Zn 为 −1.342、−1.016，Kr 为 −1.975、−1.609。加入模型 QED 改善绝对线位，但分裂反而变差，不能事后删去这一项评判分裂。下一步要用同一态空间核查差分关联能和屏蔽自能，也要查核参考材料的化学环境。未证实这些因素各自贡献。

36 次显式网格 SCF 全部通过残差、占据、重叠和校正账本核验，两套网格的最大差为 2.61×10⁻¹⁰ eV 以内。只验证所选盒和阶数下的加密。Ne 半径使用元素参考值，其余五种按质量数经验公式。Ne 的 KL₃ 条件分支为 0.66625。E1 两线采用各自频率和 K 孔初态径向轨道，忽略旁观轨道非正交、卫星和非辐射竞争，不能当作实测强度或荧光产额。Ne 的两次三孔求解约 9.91 和 14.19 s。Zn 约 44.39 和 80.31 s，工作进程最高峰值约 1470 MiB。计时含 DF、校正和 E1，不是加速比。

## 重放

[公开入口](../../src/atomx/properties/transitions/k_emission.py)只支持满足条件的中性闭壳组态。存档含 36 组能量分解和残差。离线重算评分时拒绝源文件指纹漂移。给出可选的六份 NIST 制表符文件则按表头和行号规则重导入，逐项核对。来源更新须人工复核。

```bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
d=$(mktemp -d)
.venv/bin/python docs/non_xas/xes.py --replay "$d/replay.json"
cmp docs/non_xas/xes.json "$d/replay.json"
for el in Ne Mg Ar Ca Zn Kr; do
  curl -fL "https://physics.nist.gov/cgi-bin/XrayTrans/search.pl?download=tab&element=$el&lower=&units=eV&upper=" -o "$d/$el.tsv"
done
.venv/bin/python docs/non_xas/xes.py --tables "$d" "$d/live.json"
.venv/bin/python -m pytest -q tests/test_non_xas_xes.py
```

### 从头生成评分的回归

首版 `b520ad7a` 的逐项物理计算和读档评分可重放，但整批从头求解时，计算给出的 NumPy 标量会让最大网格差的比较产生无法直接写入标准 JSON 的布尔类型。初版归档由分元素求解结果重新读取再汇总，所以没触发该错误。当前导出在比较前把上界转为标准浮点值。[新增回归](../../tests/test_non_xas_xes.py)覆盖原生 NumPy 标量和默认串行任务分发。源码身份随评分脚本一同更新。

默认仍为串行。若在单线程库环境中有四核和 8 GiB 预算，可用以下命令独立求解十二个元素与网格组合。每个组合内的三孔保持相同核、算符与残差门。先启动高 Z 的大矩阵任务，按原表次序合并，不复用其他空穴的轨道。

```bash
taskset -c 10-13 .venv/bin/python docs/non_xas/xes.py --workers 4 --tables "$d" "$d/parallel.json"
```

本次四进程正式命令从读取六份表到 JSON 写出共 91.68 s，累计用户态 347.11 s、系统态 0.74 s。已核对 36 个孔态、12 组跃迁能与速率、分解和评分与前一存档全部相同。仅评分脚本指纹及综合记录引用的文件指纹改变。无同负载交替串行对照，不报告加速比。
