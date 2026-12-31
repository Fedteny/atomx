# 重元素 Kα 盲算与 Ca 跨壳层强度比

**封存预测的四条重元素线全部偏低。** 在 Yb、Hg 上，补入静态磁响应和一阶辐射反馈后，线位 MAE 从 3.204 降至 1.685 eV，但同表 Theory 的 MAE 为 0.445 eV，Hg 的劈裂偏差还增大了。封存后做的两组实验是对偏差起源的诊断，不能算作新盲测。

![十二种元素 Kα 两条线与劈裂残差](panel.png)

## 先算 4f¹⁴，再读线表

用 [blind.py](blind.py) 在独立进程中把 ¹⁷⁴Yb 的 [Xe]4f¹⁴6s²、²⁰²Hg 的 [Xe]4f¹⁴5d¹⁰6s² 接到[前轮流程](../nist_dynamics/heavy.py)。核质量数是计算输入，实验未要求同位素纯样品。中性 200、K/L₂/L₃ 空穴各 120 个径向基，11 阶，75 bohr，Fermi 核。中性正能谱 ℓ≤11，保留每个角块的全部正支。逐孔 Dirac–Fock 加 Breit、频率差、反冲、Uehling、WK 与 Shabaev 模型项，按[原规则](../nist_next/hold.py)和中性去电子极点合成。4f 参与平均场与关联，模型自能只覆盖 s、p、d。没有把 He 样基态图加到中性 4f¹⁴ 原子。

先封存[八态计算](blind.json)，SHA-256 为 `972b2323b536d5d0c680cf7a3c84596458db1601511143454d52f3a49c1cf279`。再下载 [Yb](https://physics.nist.gov/cgi-bin/XrayTrans/search.pl?download=tab&element=Yb&lower=&units=eV&upper=) 和 [Hg](https://physics.nist.gov/cgi-bin/XrayTrans/search.pl?download=tab&element=Hg&lower=&units=eV&upper=) 的全表。此处盲算指本轮取表前固定输出，未作第三方时间戳公证。四条都是 SRD 128 Direct 的 1d 条目，不假设四个独立的系统误差。取原表 KL₂、KL₃，不移动能轴，不按实验数据选择计算空间。逐线残差为预测减 Direct，重心为 (KL₂+2KL₃)/3，劈裂为 KL₃−KL₂。通过要求线位 MAE、最大绝对误差与劈裂 MAE 同时低于 Theory。

|流程|Yb KL₂ / KL₃ 残差|Hg KL₂ / KL₃ 残差|线位 MAE|重心 MAE|劈裂 MAE|
|---|---:|---:|---:|---:|---:|
|同表 Theory|+0.100 / −0.380|−0.800 / −0.500|0.445|0.410|0.390|
|封存预测|−2.256 / −2.435|−4.293 / −3.831|3.204|3.180|0.321|
|静态反馈|−1.852 / −1.957|−3.618 / −3.016|2.611|2.569|0.353|
|再计一阶辐射反馈|−1.182 / −1.279|−2.452 / −1.827|1.685|1.641|0.361|

单位均为 eV。[按原表不确定度做压力测试](independent.json)，允许每条 Direct 在其正负一个标注不确定度内独立移动，Theory 和预测保持固定。AtomX 减 Theory 的 MAE 差在封存组为 [1.204, 2.809] eV，反馈后为 [−0.315, 1.290] eV。后者的排序可能反转。这些是最坏组合范围，不是统计置信区间。

## 哪个环节能产生 eV 级变化

- [逐孔反馈](feedback.py)对每个元素的三个空穴分别在 120 与 160 基上走静态 Breit 耦合 0、½、1。保留正支约束与占据间允许旋转，逐态检查梯度、方向导数、子空间保留率和耦合积分。120 基起点逐态匹配封存旋量与能量账，耦合积分最大缺陷低于 8×10⁻¹¹ Ha。只取弛豫净增量，及终点减起点的 Uehling、WK、Shabaev 一阶期望差。把 K 增量减同网格 L 增量加在线上，160 基只比较增量，两组相差低于 10⁻⁹ eV。没有再加一次静态 Breit，也未重新计算弛豫后的频率依赖、反冲或完整两电子自能。Hg 劈裂偏差从 +0.462 升到 +0.625 eV，故保留诊断入口。
- [中性关联复算](refine.py)在 200/11 上与旧核独立核对，最大极点差小于 10⁻¹⁰ Ha。固定 ℓ≤11 做 160→200→240，固定 200 做 ℓ≤11→12→13。最大逐步线位变化分别为 0.00162 和 0.00157 eV 以内，主要来自开放通道主值与双虚态。均通过本次 0.01 eV 增量门。它们无法解释当前偏差，有限步长试验也不给出全空间余项上界。
- 四进程单线程 BLAS。八态封存外部墙时 20.78 s，响应与加密由程序分别记录约 140 和 61 s，含各自对照。这些共享机器上的成本不能当成加速比。

## 新增独立可观测量

[市售 Ca 粉末实验](https://doi.org/10.1016/j.radphyschem.2006.04.003)表 2 的 Z=20、present work 给出 Kβ/Kα = 0.1228 ± 0.0060。Si(Li) 探测器在 5.9 keV 为 160 eV 分辨率。对[同一逐母态谱](ca.md)取完整积分光子数，分母合入 T(2s)、L(2p)，分子合入 S(3s)、M(3p)、V(外层)。先逐一核对 17 个分支，再验证总和闭合到产额。旧结果 0.12678550，新结果 0.12678570，仅 E1 为 0.12678292，去掉最外层为 0.12678308。新旧差距远小于实验不确定度。这项检查不约束单条寿命，也未模拟固态粉末环境或复刻探测器的分峰方法。

## 重放

在仓库根用已有虚拟环境。离线检查读取冻结数据并复算度量，图使用[逐线原值](panel.py)。外部重取时将两个下载文件命名为 Yb.tsv、Hg.tsv，执行 `python -m docs.nist_poles.independent --tables 目录`，原表字节变化会停止。主脚本会更新归档，只在独立副本重算。

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
.venv/bin/python -m docs.nist_poles.independent
.venv/bin/python -m pytest -q tests/test_nist_poles_independent.py
```

从头验证时，分别在保留原归档的干净副本执行 `python -m docs.nist_poles.blind`、`python -m docs.nist_poles.feedback`、`python -m docs.nist_poles.refine`。后两者依赖原封存件。重算产生新时间和进程信息，比较物理量、态与残差，禁止改动封存常量来接受新输出。两项严格预期失败保留未达的联合实验目标。
