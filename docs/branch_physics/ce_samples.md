# Ce:YAG 的样品差、联合变分和室温光学权重

后续[变温和薄膜验证](ce_thermal.md)已在 CeO₁₆ 上贯通有限频率响应。下文是先前的固定晶格、分开求解基线。陶瓷有独立变温数据，同片参考膜仍无配对低温吸收。

[全谱对照 PDF](../spectra_atlas/atomx_spectra_zh.pdf) · [上轮冻结外氧基线](ce_lowdin.md) · [联合复核](ce_samples.py) · [证据索引](ce_samples.json)

**初态布居能显著改变第二带强度，尚不能解释第一带的样品差。** 本轮从 `72cb5c2b` 重新计算气相与晶体主链，另用同一已核验的 132 样条气相径向快照做三组独立检验。没有用实验移动谱线、拟合强度、选取取向权重或调整基组。只提供 Python 研究入口，生产默认计算保持不变。以下为已有外部观测的回顾性验证。

## 先固定样品与判据

[Páterek 等的 EFG 生长单晶](https://doi.org/10.1016/j.jlumin.2019.05.056)为不共掺的参考片，两个极大值约 450、340 nm。[Gorbenko 等图 3 的参考膜 1](https://doi.org/10.3390/ma16051869)为 458.5、340 nm。按波数 10⁷/λ，第一带 EFG 减膜为 411.97 cm⁻¹。原文取整限制了差值精度。两个样品和两个能带都要逐项满足 |计算值/实验值 − 1| ≤ 1%。不把差值准确当作另一项可以相互抵消的误差。实验峰位与离散跃迁或合并取向重心还会受振电和仪器效应影响。

[气相三线](ce_crossover.json) MAE 119.87 cm⁻¹，最大相对误差 0.365%。[主计算](ce_ionpanel.json)中 Xu、Assylbayev 和自由膜双带进入 1%，EFG 第一带及共享一组峰位的三套粉末衍射结构未通过。主膜两带 21625.03、29220.48 cm⁻¹，更换 32 个外氧为 aug-cc-pVDZ 后变成 21153.64、28794.24 cm⁻¹，达标结论不稳。下列独立检验都以各自的完整计算对照，禁止把它们的修正量相加。

## 局部结构能解释多少差值

[结构计算](ce_strain.py)保持内层 aug-cc-pVTZ、32 个外氧 cc-pVDZ 及原交换与点场定义。[汇总](ce_strain_report.py)先按位点多重性累加强度及一阶矩，再求比值和重心。[七组原始审计](ce_strain.json)含每组 SCF 残差和五支跃迁。自由膜重放的最大线差 5.36×10⁻⁹ cm⁻¹。

|情景|第一带 cm⁻¹|第二带 cm⁻¹|第一带偏差|第二带偏差|f₂/f₁|
|---|---:|---:|---:|---:|---:|
|自由膜|21625.03|29220.48|−0.85%|−0.65%|0.08075|
|完全相干膜，偏振平均|21579.62|29204.02|−1.06%|−0.71%|0.08093|
|相干膜，条件法向入射|21574.60|29201.71|−1.08%|−0.71%|0.08175|
|EFG 原结构|21627.48|29215.97|−2.68%|−0.67%|0.0809|
|EFG 反位 A / B|21681.61 / 21682.17|29136.86 / 29132.27|−2.43%|−0.93% / −0.95%|0.08231 / 0.08171|
|EFG 仅迁移两壳均距|21735.85|29162.27|−2.19%|−0.85%|0.08349|

- 用实测 (110) 衬底 11.9930 Å、插值得到的自由膜晶格及[室温 YAG 弹性常数](https://doi.org/10.1063/5.0024723)求零法向牵引下的相干极限。面内 −0.16023%，法向 +0.10295%。局部笼与周期晶格共同作仿射变换。三类等占位取向按 1∶1∶4 合并。样品差由 2.45 增至 47.86 cm⁻¹，仍缺约 364 cm⁻¹。原文 0.245% 是样品 4 的失配。样品 1 的实际应变和位点占比未知。
- 两种最近 16a–24c 反位只交换 Y、Al 有效芯势，形式电荷相同。另一组只取[反位计算表 III 的 1a 局部距离](https://doi.org/10.1039/C2JM34479C) 2.4165、2.5000 Å。没有用文献模型替代真实缺陷构型或推断其浓度。反位使一带上移约 54 cm⁻¹，二带下移约 80 cm⁻¹。初次探索时修改了 16a 映射，来源检查拒绝了混合版本。表内全部用最终映射重新计算。
- [结构回归](../../tests/test_ce_strain.py)覆盖剪切晶格和正交超胞的 Ewald 等价、非对称密度收缩和偏振矩恒等式。失去对称性时使用完整空间。

## 量子簇和外氧共同弛豫

[CeO₁₆](ce_mutual.py)将八个最近外氧连同原 CeO₈ 一起变分，删去八处点氧、诱导偶极和对应冻结罚项，补齐近邻阳离子边界，保留 152 个诱导偶极。固定与释放 40 维占据子空间共享同一 186 电子 DF-RHF 泛函、虚空间和幽灵场。释放后只约束总占据数。用完整 AO 任务审计占据与虚轨道间的梯度。该组附着投影使用裸长度算符，不与下节宿主响应拼接。

|外氧空间及条件|EFG 两带 cm⁻¹|膜两带 cm⁻¹|第一带差 cm⁻¹|膜 f₂/f₁|
|---|---:|---:|---:|---:|
|DZ 固定|21727 / 29499|21718 / 29499|9.16|0.07483|
|DZ 联合|21652 / 29649|21645 / 29649|6.89|0.07525|
|aug-DZ 固定|21427 / 29303|21418 / 29303|8.63|0.07268|
|aug-DZ 联合|21504 / 29723|21498 / 29723|5.84|0.07394|

[四次计算](ce_mutual.json)的联合能量分别降低 0.17058、0.17049、0.90624、0.90533 Ha。最大释放后梯度 9.64×10⁻¹¹ Ha，前三目标双重态最小子空间重叠平方 0.99932。增广外氧对膜的两带移动从 −299 / −197 变成 −147 / +74 cm⁻¹。弥散敏感度下降，仍不能判作收敛，联合增广下两个样品均未通过。[对照](../../tests/test_ce_mutual.py)含独立 RHF、子空间旋转、密度导数和去重检查。

## 光学顶角与可检验的温度效应

[有限频率长度规范](ce_light.py)对 106 电子宿主和 160 个诱导场位点做同一能量泛函的响应。保留全部 19928 个粒子空穴坐标、正反向振幅、两项交换和外场直接驱动。只将诱导变化投到附着光学算符，先在每一初态相干相加，再按热占据加权。固定离子、气相 GW 和附着投影没有做变分，尚未实现整个 GW 自能或 CeO₁₆ 联合场的相容顶角。[独立测试](../../tests/test_ce_light.py)含 LiH 的显式张量、PySCF 响应和有限场对照。三个算例的全空间残差小于 1.27×10⁻¹²。

- [主膜](ce_light_film.json)最低双重态的 f₂/f₁ 依次为裸 0.08075、仅外浴 0.08294、静态 0.07645、动态 0.07226。动态第二带从裸平方 0.00161553，加裸与诱导的干涉 −0.00163636 和诱导平方 0.00041443，得 0.00039360。[EFG](ce_light_paterek.json)动态比 0.07240。顶角单独没有修复缺重。
- 薄膜文献只标室温。取晶格参考温度 295 K，保留七个 4f 双重态，各按自身跃迁频率求两条光学响应。第二初态高 390.35 cm⁻¹，布居 12.82%，贡献第二带约 70.3%。动态窗口比变成 0.25250，[增广外氧](ce_light_film_aug.json)为 0.26166。主膜热重心 21617、28933 cm⁻¹，不替代原峰位判据。
- [同片吸光积分](ce_weight.json)用波数轴、400–550 与 300–400 nm 固定两窗。端点连线得 0.18340，低端平背景得 0.34555。主膜热动态比相对两者高 37.7% 和低 26.9%。背景敏感性不能当作误差区间。离散 f 和膜加基底的实测吸光度尚缺透射与色散换算。
- [固定晶格的预测](ce_samples.json)只改变初态热布居，77 K 时主膜与增广膜分别给出 0.07308、0.07534，是 295 K 的 28.94%、28.79%。需要同片变温、偏振分辨的吸收与空白衬底来检验。这组计算未包含热膨胀或振电线宽。

## 端到端实测

[分块计算](ce_lanes.py)分别调度 J、K，最长八列，保留全部跨离子密度与交换反向项。投影前检验 D₂ 协变性。幽灵场在正交分块里做全占据 Aufbau 和仿射 DIIS，重用对角块的占据投影来构造 J 的源。收敛后按原 AO 因子独立重建 J、K、能量、梯度与真实占据间隙。

[交替计时](ce_crossover.py)和[四次记录](ce_crossover.json)均使用 26–31 逻辑核，数学库单线程。每次新进程从点核 Ce V 基态、132 样条与完整极点 GW 至共同参考笼的 429 AO 宿主、32 外氧、幽灵场、投影和数据库评分。编译器缓存已热，不复用基态。两臂气相均用上轮快速求解器。外氧线程从 3 增至 5，六核亲和范围不变。ABBA 实测 24.022、22.943、22.374、23.943 s，一分钟负载 7.20–8.61。配对比 1.047 和 1.070，合计 **1.058 倍**。最大宿主密度差 4.83×10⁻¹¹，线差 2.27×10⁻⁷ cm⁻¹，振子强度差 9.28×10⁻¹²。

四中心均值 19.27 → 17.45 s，幽灵场含审计 5.13 → 1.79 s，宿主迭代 2.03 → 3.22 s，气相全程 19.42 → 21.95 s。CPU 用时 116.12 → 119.21 s。并发阶段不可相加。未隔离线程竞争与调度效应，不能将阶段变化当作单核提速。十倍未达，下一步需在气相极点批次与外氧积分间共享任务预算。此计时不覆盖七组结构总计 407.50 s、四组变分总计 269.67 s 或主膜响应帧和评分 43.94 + 80.01 s，后三组复用气相快照。

## 离线复算

先用 `python -m docs.branch_physics.ce_samples /tmp/new-ce-result.json` 输出到新文件，与[索引](ce_samples.json)比较。重新求解时使用下列独立目录。光学帧约 2.2 GB 一份，最大变分算例预留 18 GiB。计算与评分逐条记录来源，运行环境、计时和临时数组哈希可能变化。

```bash
set -e
source .venv/bin/activate
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
out=$(mktemp -d)
mkdir "$out"/{gas,strain,light,clock,temp}
export TMPDIR="$out/temp" PYSCF_TMPDIR="$out/temp"
db="$out/observations.sqlite"
python -m scripts.experimental_sources.ce_absorbance "$db"
python -m scripts.experimental_spectra --db "$db" verify
python -m scripts.experimental_sources.ce_series "$out/series.sqlite"
taskset -c 28-30 python -m docs.branch_physics.ce_outer prepare "$out/series.sqlite" "$out/gas"
for key in mixed y z free antisite_a antisite_b radial; do
    taskset -c 16-19 python -m docs.branch_physics.ce_strain "$out/gas" "$out/strain" "$key"
done
taskset -c 16-19 python -m docs.branch_physics.ce_strain_report "$out/gas" "$db" "$out/strain" "$out/strain.json"
for i in 0 1 2 3; do
    taskset -c 20-23 python -m docs.branch_physics.ce_mutual_panel "$i" "$db" "$out/gas" "$out/mutual$i.json"
done
python -m docs.branch_physics.ce_mutual_checks "$db" "$out" "$out/mutual.json"
for key in film paterek film_aug; do
    taskset -c 24-27 python -m docs.branch_physics.ce_light_frame "$key" "$out/gas" "$out/light"
    taskset -c 24-27 python -m docs.branch_physics.ce_light_run "$key" "$db" "$out/light"
done
for i in 0 1 2 3; do
    taskset -c 26-31 python -m docs.branch_physics.ce_crossover "$i" "$db" "$out/clock"
done
taskset -c 26-31 python -m docs.branch_physics.ce_crossover combine "$out/clock.json" "$out/clock"
```

本轮更新分支物理索引、能力边界、测试导航和全谱 PDF。既有主计算和未通过项保留作历史对照。实验事实、原文许可与[导入协议](../experimental_spectra/README.md)未改动。跨谱报告用首次 XES 面板的元素身份固定历史分母，扩展的 NIST Direct 元素仍保留在数据库中。
