# exciting 全面复现与超越计划

状态：草案 v0（2026-12-30）。主文档：[EXCITED_STATE_SPECTRA_SOTA_AND_AGENT_PATH_zh.md](EXCITED_STATE_SPECTRA_SOTA_AND_AGENT_PATH_zh.md)。

## 0. 指令

用户指令（2026-12-30）："先在 atomx 里全面复现 exciting，然后基于物理全面超越"。

- **复现** = 在 atomx 自有机制内实现 exciting 谱学链路的等价物理，并以
  exciting 的公开基准/发行版算例为冻结复现目标（不是逐行移植代码）。
- **超越** = 在 exciting 的已知物理缺口上建立独有能力（多重度/CI、动态屏蔽、
  振动、超快强场、QED），复现为基线、超越为增量。
- 证据纪律（AGENTS.md §3）：每个复现项 = 冻结输入 + 冻结参考输出 + 明确
  接受判据；先声明近似与算符覆盖；不用调参凑分。

## 1. exciting 能力清单（主源核实）

主源：exciting-code.org input reference（已存档
`~/code/exciting/docs/{xs,properties}_reference.txt` + `excitinginput.pdf`）、
发行版源码 `~/code/exciting/exciting-sodium.tar.gz`（解包中）。

| 模块 | exciting 实现（已核实） | 源 |
|------|------------------------|-----|
| 基态 | 全电子 FP-LAPW(+lo)，relativistic 选项，DFT-1/2 | input ref |
| XS 总开关 | `xs` 元素：TDDFT(Casida) / **RT-TDDFT** / BSE / fastBSE | xs ref :63,708 |
| XAS | `bse` + `xas/xasatom/xasedge/xasspecies`：芯 BSE，nstlxas | xs ref :3867-3874 |
| XES | `xes` 元素（芯→价发射） | xs ref :3875 |
| BSE | 转移空间 e–h 对；`bsetype`（singlet/triplet）；`fxcbsesplit`；aresbse 反共振项；storeexcitons | xs ref :3770-3931 |
| fastBSE | 快速 BSE 变体 | xs ref :81,714 |
| RIXS | 代码内无独立 rixs 元素；`brixshdf5` 输出供 **BRIXS** 后处理（Kramers-Heisenberg 平面） | xs ref :3954 |
| EELS/ELNES | `properties/elnes`：`vecql`（q 矢量）、wmin/wmax 窗口、ngrid/wgrid | properties ref :1267-1306 |
| 介电/光学 | q 依赖介电（含 Q 在 BZ 外的两种处理）、MOKE(AHC)、局域场(gqmax)、anti-resonant 开关 | xs ref :3108-3648 |
| GW | `gw` 元素（scGW 等） | input ref |
| 加速 | exciton 分量存取（HDF5/ASCII） | xs ref :726,863 |

待源码解包后核实：RIXS/BRIXS 的具体物理（中间态传播子近似、终态 BSE？）、
elnes 的算符（偶极 vs 四极展开）、芯孔处理方式（supercell full core-hole?）、
自旋极化芯谱/XMCD 是否存在。

## 2. atomx 现状对照（gap 分析）

| exciting 模块 | atomx 对应 | 状态 |
|--------------|-----------|------|
| FP-LAPW 基态 | ABACUS pw 接口（P6 战役） | ✅ 在跑（k2，Kerker 已修） |
| 芯 BSE XAS | v3 带+芯孔偶极链（G 系数 × DF 2p） | 🔄 P6 进行中，冻结 r≥0.80 门 |
| XES | `kedge_xes.py` Kα/Kβ 团簇模块（12 gates） | ✅ 团簇级；带 XES 缺 |
| RIXS | `core_spectra.rixs`（团簇 Kramers-Heisenberg）+ `td_cluster_rixs`（时域驱动） | ✅ 团簇级；**带 RIXS 缺**（无 k 分辨 e–h BSE 平面） |
| EELS/ELNES | 无 q 依赖带介电模块 | ❌ 全缺 |
| 价 BSE 光学 | `d10_spectra`/原子级；带 BSE 缺 | ❌ 带级缺 |
| RT-TDDFT | `td_cluster_rixs`/`driven.py`（团簇含时驱动） | ⚠ 团簇级有，带级无 |
| GW | 无 | ❌ |
| 多重度/CI 芯谱 | 团簇 CI 全链（冻结记分板 10 化合物 9 领先） | ✅ **atomx 领先项（超越支点）** |
| 动态屏蔽/振动/超快/QED | `dynamic_screening`/`vibronic`/`volkov*`/QED 计划 | ✅ **atomx 领先项（超越支点）** |

**结论**：复现的硬缺口集中在"带结构 BSE 族"——EELS(q)、带 RIXS 平面、价 BSE；
XAS 带链已在 P6 线上。超越支点（多重度/CI/动态屏蔽/振动/超快）已在 atomx。

## 3. 复现实施顺序（最小区分实验优先）

原则：每个增量自带冻结门；能复用 P6 链（ABACUS 带 → G 系数 → 芯轨道）
的优先。

- **R1（进行中）**：P6 Cu L-edge 带 XAS = exciting 芯 BSE 等价链的 atomx 版。
  门：冻结 r ≥ 0.80（注册）。完成后带 XAS 复现项闭环。
- **R2（建议下一项）**：带 EELS/ELNES 模块 `band_eels.py`：
  IPA 介电 ε(q,ω)（占据→空带动量矩阵元 + 芯→带跃迁含 E1/E2），
  复现 exciting `properties/elnes`（vecql, 窗口）。冻结目标：exciting 发行版
  算例（如 TiO2/BN ELNES，待从 examples/ 选定）。这是与 P6 共享带输入、
  但独立于 SCF 收敛的最小模块。
- **R3**：带 RIXS 平面（Kramers-Heisenberg，带 e–h 中间态 + 芯孔 BSE 终态），
  输出对接 BRIXS 格式可比性检查；复现目标 = exciting+BRIXS 公开 RIXS 算例。
- **R4**：价 BSE 光学（转移空间 e–h，Lanczos 免空带——OCEAN 式），复现
  exciting XS 介电函数算例。
- **R5（超越增量，紧随 R3）**：把团簇多重度/CI 终态接到带 RIXS 上
  （"多重度+能带 RIXS"，exciting/BRIXS 没有）。

## 4. 超越锚点（复现基线之上的独有物理）

1. 局域多重度/CI 终态进带 XAS/RIXS（exciting 的转移空间 BSE 无 3d–3d 多极）。
2. 动态屏蔽芯孔（`dynamic_screening.py`，shake/边带）。
3. 振动 RIXS（`vibronic.py` + Duschinsky；exciting 无）。
4. 超快强场缀饰/泵浦（`volkov*`、`sfa_pump`；XFEL SASE 脚本族）。
5. QED 芯能级修正（重元素定位，文献空白已核实）。
6. 相对论 GW-BSE 芯谱（文献空白已核实）。

## 5. 待办（信息缺口）

- [ ] 源码解包后：RIXS/BRIXS 物理细节、elnes 算符阶数、芯孔方案、
      XMCD/自旋极化芯谱有无——回填 §1 表格"待核实"行。
- [ ] 从发行版 examples/tests 选定冻结复现算例（每个谱系 ≥1）。
- [ ] 调研代理报告交叉核对（后台运行中）。
