# 非局域与多次散射的激发态谱学验证

[主路线图](../EXCITED_STATE_SPECTRA_SOTA_AND_AGENT_PATH_zh.md) · [计算记录](metrics.json) · [重放入口](replay.sh)

**在固定模型中，散射阶数和非局域项的效应相互依赖。这一轮的静态 Cu K 边实验验收未通过。**
后续[晶体与损失对照](../cu_k_solid/README.md)已通过同窗实验门，团簇截断仍未收敛。
NiO 的两种近似在不同入射能上会互换误差大小。Cu 芯损的附加低损采用假设分布。

![Cu K 边与实验、交换干预、NiO 吸收及 KH 能损图和 Cu 芯损](spectra.png)

|问题|对照|结论|
|---|---|---|
|[Cu K 边能否复现实验](cu_score.md)|13 原子、293 K 箔、同窗 FEFF10|全阶 r=0.469、R=11.05，FEFF10 为 0.703、3.12。未过。FEFF 有浮点警告，输出可重复|
|[交换与路径是否可分离](cu_exchange.md)|同一 R 矩阵下局域 / Fock × 单次 / 全阶|交叉差占 Fock 全阶 ∑\|χ\| 的 30.51%，远高于网格变化。静态 Fock 没有改善实验分数|
|[NiO 扫描能否用单点代表](nio_map.md)|完整势与同原子块、一次 Born 与全阶|9 点中 4 点删去跨站点项导致更大谱差。原点重放和范数门通过|
|[Cu 芯损对附加低损的敏感性](cu_transport.md)|平行束 200 keV、0–20 mrad，附加低损 20 eV、平均 0.5 次|相对有限 q 单次芯损，叠加低损的 L1 差 34.11%，质心移 10 eV。条件模拟|

## 实验前约定

- Cu K 边。检验有限团簇中相干往返是否改变单次散射谱及其对实验的误差。
  固定 fcc 晶格常数 3.615 Å、中心和 12 近邻、相同中性原子静态直接势与
  局域 Slater 交换。球半径取最近邻距离一半，球边界为自由连续谱能零。
  不引入能移、芯孔、振动或非弹性衰减。以 Dirac 自旋伙伴相移的简并度加权
  标量近似，l≤12 为主结果，l≤14 为截断对照。检查两者 χ 最大绝对差
  < 0.005，否则标记截断未收敛。若小团簇的独立平面波积分、解析回程相位、
  对称约化与全矩阵在 1e−9 内不符，或求解残差超过 1e−9，停止物理打分。
  Zenodo 15127434，Cu 箔 293 K，按文件头解释为 k²χ，3–9 Å⁻¹ 含端点，
  步长 0.1 Å⁻¹。固定 k，无平移、归一拟合或重选窗口。
  同几何 FEFF10 作对照，r≥0.80 且平方残差比 R 低于 FEFF10 才算通过此窗。
  单壳层不代表体相收敛。未通过时保留分数，停止调参。
- NiO。沿用[第二轮](../exciting_2026_12_30/phase2/cu_nio.md)的宿主、有效散射势、
  能零与 Γ，检验移开原入射能后，去掉跨原子矩阵元与截断到一次 Born 的影响。
  原点重放和厄米传播的吸收–范数恒等式须通过，否则不解释图谱。
- Cu L₂,₃。固定原有有限 q 顶点，检验角窗和独立低损事件分别怎样改变芯损谱。
  先验算偶极极限、角窗可加性、零厚度、泊松概率和无回卷质量守恒。
  合成低损只作条件对照，不能代替实验厚度或低损测量。

## 第二项判别实验的预注册

首轮弹性模型失败后，固定相同 Cu 构型、原子 DF 轨道、静电势、半径、局域模型的
边界能零、k 网格和 l≤12。假设非局域交换与散射阶数的效应相互依赖。用同一
非相对论单通道 R 矩阵比较局域交换与球内、冻结轨道、自旋平均 Fock 交换，各做
单散射和全阶。不能把这两组与首轮 Dirac 的差归因于交换。主算 100 个 7 阶样条、
每区间 16 点，复核 140 个样条、每区间 20 点。解析交换矩阵元与独立求和、相位极限
不过，或两组网格的最大 |sin Δδ| 超 10⁻³ 时停止物理解读。交叉差定义为两种交换的
(全阶−单散射) 之差，报告相对非局域全阶的 χ L1，须超过两网格交叉差变化的十倍
才判断数值可分辨。仍用原实验评分，不回选主模型。

## 重放与产物

2026-12-30，基于 atomx `9ffb790c` 和现有工作树。上游用已有的
[约束 SCF 与 LAPW 结果](../exciting_2026_12_30/phase2/cu_nio.md)，
本次重建 NiO 投影并重算下游光谱，同时从头求解 Cu 原子和运行 FEFF10。
[数值及 SHA-256](metrics.json)记录实际计算脚本、关键物理模块、输入快照和
FEFF 模块，路径对应此次本机计算。上游的 SCF 身份按原清单验证。

从仓库根目录运行，使用原项目 .venv、已授权的 FEFF10 串行程序和
[Cu 箔 ZIP](cu_score.md)。下面的 d 是按上游说明生成的工作目录，
`cu-ae.npz` 也可换为第二轮汇总文件 `results.npz`。
NiO 原点文件须与 SCF 目录和记录的绝对路径匹配。

```bash
bash docs/excited_chain/replay.sh "$d/cu-ae.npz" "$d/nio" "$d/nio.npz" "$d/chain"
```

[脚本](replay.sh)先跑 42 项内部门，再依次生成四份数值文件、FEFF 对照和
[汇总图与指标](report.py)。实验门未过时仍生成报告，最后保留退出码 1。
若在生成 nio.npz、loss.npz 后中断，且该目录尚无 Cu K 结果，可用
`bash docs/excited_chain/replay.sh --finish "$d/chain"` 继续。
本机完整重放在这一步收到终止信号，原因未定。按上述方式续算后，
与独立逐段运行的四份 NPZ、FEFF chi.dat、最终图、指标和结果包逐字节一致。
未声称一次不中断的总运行通过。

- `report/results.npz` 含各脚本原始数值输出，字段分别加 `cu-ms_`、`exchange_`、
  `nio_`、`loss_` 前缀。Cu K 保存自旋伙伴相移、标量相移、坐标和截断对照。
  实验数组与 FEFF 原始输出未打包。当前本机副本在本页同目录，按项目设置忽略 NPZ。
- [NiO](nio_map.md)保留每格 0.05 eV 的全能损窗口。图 c 仅显示 0–16 eV，
  每十格合并求和，平方根色阶。图 d 的 L1 用原分箱全窗口，图 e 为模型单位。
  [Cu 芯损](cu_transport.md)在图 f 只截取显示窗口，质量与质心用完整能量网格。
- 图 a 的处理后实验来自 [Kuzmin 金属箔数据](https://doi.org/10.5281/zenodo.15127434)。
  图 b 在相同 R 矩阵中作差，和图 a 的 Dirac 基线分开。
- 默认回归 457 通过，另选 21 个相关文件 203 通过，两组有交集。专项命令如下。

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m pytest -q tests/test_{real_space,r_matrix_exchange,r_matrix,r_matrix_phase2_vs_burke1971,dirac_continuum_shooting,slater_kernel_crosscheck,excited_cu_score,elnes_transport,core_elnes,excited_nio_map,spectator_scattering,cluster_band_rixs,ct_spectator_rixs,band_rixs,abacus_hr_csr,abacus_cf,band_optics,band_response,band_bse,architecture_boundaries,architecture_scientific_fidelity}.py
```

## 后续判别

1. Cu K 边先在相同几何上控制初态与屏蔽终态势、共同内势和能零。用独立的寿命、
   非弹性损失和温度输入，再验证配位壳收敛。每次只改一个物理定义，保留当前失败对照。
2. NiO 优先换成匹配的稀释 2p 孔和自旋有序宿主，再评估散射势投影半径与入射能依赖。
3. Cu 芯损先加密 q 采样，验证角向平均，再用同一区域的低损和实验几何做厚度序列。
   现有模型不负责衍射、复混合响应或内禀芯激子。

文档处置已更新主路线图、R2c/R5 进展、能力边界和索引。
第二轮原始记录、L 边 XAS 评分与多通道 R 矩阵设计保持原样，本次没有改变这些契约。
