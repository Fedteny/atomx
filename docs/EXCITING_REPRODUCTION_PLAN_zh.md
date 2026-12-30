# exciting 全面复现与超越计划

状态：草案 v1（2026-12-30，调研代理主源核实回填）。主文档：[EXCITED_STATE_SPECTRA_SOTA_AND_AGENT_PATH_zh.md](EXCITED_STATE_SPECTRA_SOTA_AND_AGENT_PATH_zh.md)。

## 0. 指令

用户指令（2026-12-30）："先在 atomx 里全面复现 exciting，然后基于物理全面超越"。

- **复现** = 在 atomx 自有机制内实现 exciting 谱学链路的等价物理，以 exciting
  公开算例/回归数据为冻结复现目标（不是逐行移植代码）。
- **超越** = 在 exciting 的已知物理缺口上建立独有能力（显式芯孔、多重度/CI、
  动态屏蔽、振动、超快、QED）。
- 证据纪律（AGENTS.md §3）：每个复现项 = 冻结输入 + 冻结参考输出 + 明确
  接受判据；先声明近似与算符覆盖；不用调参凑分。

**主源**：GitHub 镜像 `github.com/exciting/exciting`（`release` 分支 = magnesium，
head 49b8d08，2026-07-22；本地 `~/code/exciting/exciting`）。gitlab 已私有。
文档存档 `~/code/exciting/docs/`（xs/properties reference 文本 + input PDF）。
注意：**镁版 (magnesium) 比钠 tarball 新**——一律以 git 仓库为准。

## 1. exciting 能力清单（主源核实，v1）

| 模块 | exciting 实现 | 源/证据 |
|------|--------------|---------|
| 基态 | 全电子 FP-LAPW(APW+lo)+LO；芯态 = MT 球形势中**径向 Dirac 方程**，每个 SCF 自洽更新（`src/gencore.f90`, `mod_corestate.f90`） | 源码 |
| XAS | 芯→导带 **BSE 转移空间**；`xasedge`=K/L1/L2/L3/L23/M1–M45/N1–N45；芯态 j、m_j 分辨（`xasinit.f90`, `modxas.f90`）；TDA 默认，`coupling=true` 全 BSE；静态全 RPA 屏蔽；q→0 偶极 | xs ref + 源码 |
| **芯孔** | **无显式芯孔**：全源码 grep 无 corehole 关键字、无超胞机制；边位靠手工 scissor/能窗对齐（TiO2 教程即剪刀差 Ti 2p） | 源码缺失证据 + 教程流程 |
| XES | 与 XAS 同机（`xes="true"`），价→芯发射 = Im ε；教程 LiF F K 边 `bsetype='IP'` | xs.xsd L1774 + 教程 |
| RIXS | **代码内无 rixs**：`brixshdf5` 输出（芯 BSE + 价 BSE + pmat 三个 h5）→ 外部 **BRIXS**（github.com/exciting/BRIXS：`rixs-pathway`, `rixs_oscstr`）+ pyBRIXS。广义 Kramers-Heisenberg：中间传播子 = **全芯 BSE 本征态** t³(ω1)=Σc t²t¹/(ω1−Eᶜ+iη)，终态 = 价 BSE 本征态；TDA、singlet、直接 RIXS；常数 η 寿命；e^{iQr} 动量转移；芯/价 BSE 必须同 k 网格同 vkloff（相位相干）；实测：金刚石 2 原子胞 20,000 个 C-1s 激子、β-Ga2O3 20 原子胞 K 边 | PCCP 2022 (arXiv:2205.05201) + PRR 2, 042003(R) (2020) + 源码 |
| 泵浦 RIXS | **2026 新增**：RT-TDDFT 非平衡占据 + KH/BRIXS，任意入/出偏振；例：泵浦石墨 K 边（Richter, Maurer, Draxl, JCP 165, 154110 (2026), arXiv:2606.09440）；BSE schema 有 `noneqocc`/`noneqscr` | 论文 |
| EELS/ELNES | `properties/elnes`：**仅价带带间 IP ε2、单 q、无芯级、无芯孔、无局域场**（`src/src_optics/elnes.f90`）。价 EELS 带局域场走 xs + qpointset（TDDFT/BSE，输出 LOSS/） | 源码 |
| 介电/光学 | LR-TDDFT Casida（IPA/RPA/ALDA/LRC/BSE 导出的核/bootstrap）；价 BSE；**fastBSE**（ISDF+Lanczos，**仅价、仅 TDA**，`xas=true` 直接 abort，`fastbse.f90:757`）；MOKE、SHG、Raman、谷选择性圆二色（JPCL 2022） | 源码 |
| GW | `gw` 元素（scGW 等）；BSE 可读 EVALQP.OUT QP 能量 | xs ref |
| 其他谱 | Mössbauer 接触密度/超精细场（无声子 NRIXS）；`coreoverlap`；EFG | 源码 |
| **没有** | **XMCD/XNCD 与和规则**（仅光学 MOKE/谷 CD）；**XPS/芯结合能流程**；声子辅助谱；芯级 RT-TDDFT（价级才有）；任何谱中的电子-振动耦合（BSE 屏蔽里有 phonon_screening 修正，非谱学振动结构） | 源码 grep 缺失 |

## 2. atomx 现状对照（gap 分析 v1）

| exciting 模块 | atomx 对应 | 状态 |
|--------------|-----------|------|
| 芯 BSE XAS（**无芯孔**+剪刀差） | P6 带链：**显式 3p 芯孔** ocp + v3 偶极 | 🔄 在跑（k2 系）；物理上 atomx 多显式芯孔，少 e-h BSE 激发态效应 |
| XES | `kedge_xes.py` Kα/Kβ 团簇模块（12 gates） | ✅ 团簇级；带 XES 缺 |
| RIXS（BRIXS：芯 BSE 中间态 + 价 BSE 终态） | `core_spectra.rixs` 团簇 KH（全多重度中间态）+ `td_cluster_rixs` 时域 | ✅ 团簇级机制更全（多重度+含时）；**带 k 分辨 RIXS 平面缺** |
| 泵浦 RIXS | `driven.py`/`td_driven.py`/`volkov*` 强场驱动族 | ⚠ 团簇级有；带级缺 |
| ELNES（价 IP 单 q） | 无带介电模块 | ❌ 全缺（复现便宜） |
| 价 EELS 带局域场（q 依赖 BSE） | 同上 | ❌ 缺 |
| 价 BSE 光学 | `d10_spectra` 原子级 | ❌ 带级缺 |
| fastBSE | 无（但 atomx 有 Lanczos 团簇 RIXS 机制可迁移） | ❌ |
| XMCD/和规则 | `xmcd.py` + 冻结参考矩数据集（0378a362） | ✅ **atomx 领先** |
| XPS/芯结合能 | 无 | ❌（双方都没有——机会） |
| 多重度/CI/动态屏蔽/振动/超快/QED | 全链具备 | ✅ **atomx 领先** |

## 3. 复现实施顺序（最小区分实验优先）

- **R1（进行中）**：P6 Cu L-edge 带 XAS = exciting 芯 BSE 链的 atomx 等价物
  （且物理更多：显式芯孔）。门：冻结 r ≥ 0.80（注册）。
  附属复现目标：exciting `test_farm/BSE/PBE_SOL-XANES-TiO2`（Ti L2,3 XANES）
  协议头对头（atomx 团簇 L2,3 已有 resolved_l23 机制）。
- **R2（✅ 已完成 2026-12-30）**：带光学模块 `band_optics.py`（b6f854f2，
  长度规范/de_floor 19e528df）：IPA ε₂ 速度矩阵元 v_cv=Σ_G c*_c i(G+k) c_v，
  Kramers-Kronig Re ε，loss 函数。冻结目标：exciting
  `test_farm/properties/LDA_PW-optical_properties-Si/ref/EPSILON_11.OUT`。
  协议：Si 金刚石 a=10.26 bohr fcc 初基、PW92、ecut 100 Ry、Γ 中心 4×4×4、
  ABACUS PW wfk → atomx IPA，η=0.01 Ha。
  结果：**r(ε₂)=0.9928 ≥ 0.99，r(Re ε)=0.9949 ≥ 0.98，onset 差 0.0015 Ha ≤ 0.05
  ——三门全过**（100/150 Ry 双ecut复现；scorer：/data/runs/exciting_r2/r2_score.py）。
  参考-free 校准：裸动量 f-sum = 6.07/8（NC-PP 非局域对易子不在裸矩阵元内，
  ecut 无关 → 声明的物理，非缺陷；单位测试 Gate 3 有限基恒等式 1e-10 已过）。
  过程教训：STRU 先后踩 Å/bohr 与 sc/fcc 两个坑（sc+1/4³ 基元 = Si₂ 二聚体！
  QE pw.x 同 PP 交叉验证定位）；评分器体积改由 STRU 解析。
  后续 EELS q 依赖与芯级 ELNES 超越增量仍开放（本节原计划头两项已覆盖，
  q 依赖 loss / 芯级 ELNES 尚缺）。
- **R2b（可选增强）**：EELS q 依赖 loss 函数 + 芯级 ELNES（exciting 无）——
  band_optics 机制直接扩展。
  已有有限 q 密度矩阵元 `⟨m,k'|exp(+i(q+G)·r)|n,k⟩`，其中
  `k'=k[p]=k+q-u`。分数坐标的完整均匀 k 网格可平移、折返或乱序，q 须与网格相容。
  两端用各自单位归一的标量系数 `(nb, npw)` 和同一倒格基下的整数向量
  `(npw, 3)`；输出 `(nb_kq, nb_k, nG)`，不含自旋或体积因子。例如：

  ```python
  from atomx.embedding.density_vertices import q_partners, transition_density_q

  p, u = q_partners([[0, 0, 0], [0.5, 0, 0]], (2, 1, 1), [0.5, 0, 0])
  rho = transition_density_q([[1j]], [[1]], [[1, 0, 0]], [[0, 0, 0]],
                             [[0, 0, 0]], wrap=u[1])
  assert p[1] == 0 and rho[0, 0, 0] == -1j
  ```

  `tests/test_density_vertices.py` 对照实空间积分和 q=0 的 FFT；
  该接口不计算屏蔽、loss 或芯级 ELNES。
  切换到负指数约定时，应对调左右态并取复共轭，保留同一折回向量 u。
  在零外部动量的单重态 BSE 中，交换项耦合不同 k 点各自的带间跃迁。
  屏蔽直接项需要跨 k 的导带与导带、价带与价带顶点，折回时须同时处理倒格平移。
  [斜晶格截断和光学归一化检验](../tests/test_band_bse.py)覆盖倒格平移和无相互作用极限。
- **R3（✅ 已完成 2026-12-30）**：带 RIXS 平面：`band_rixs.py`（34973286）——
  Kramers-Heisenberg 转移空间机制（t1 吸收顶点 / t2 芯孔收缩+窗口对齐 /
  oscstr 能量分母，字面 27.211 常数，BRIXS 共轭与转置约定逐行对齐）。
  冻结目标：**BRIXS test/data/lif/**（core/optical_output.h5 + pmat.h5 同输入）。
  结果：**t1 偏差 3.0e-16、t2 6.1e-16、20 个入射能点 oscstr ~1e-15、
  Pearson |r|=1.0 —— 机器精度复现**（门 1e-9；scorer
  /data/runs/exciting_r3/r3_score.py；4 解析单测门）。
  范围声明：BSE 本征态为模块输入（此处 = exciting 冻结输出），
  ABACUS+atomx BSE 求解器自行产生本征态是 R4/R5 增量。
  坑记录：h5 复数 (re,im) 尾随维、Fortran 二维写入的 h5py 转置、
  pmat (pol, from, to) 绝对带标号布局。
- **R4（进行中）**：价 BSE 光学，自产转移空间 TDA singlet BSE：
  `band_bse.py`（静态 RPA 全屏蔽 W + 裸交换，H = diag(εc−εv+scissor) + 2V − W，
  270 转移直接对角化）。冻结目标：**test_farm/BSE/PBE_SOL-LiF/ref/
  EPSILON_NAR_BSE-singlet-TDA-BAR_SCR-full_OC{11,22,33}.OUT**（LiF 岩盐
  a=7.608 bohr fcc，PBE，xs k 网格 3³+vkloff(0.05,0.15,0.25)/3 偏移，
  valence 1-5 / conduction 6-7，scissor 0.20947 Ha，screening nempty 115
  gqmax=2 bohr⁻¹，broad 0.0073499 Ha，窗口 0-1 Ha 50 点，q=0 singlet TDA）。
  ABACUS 侧：Li_ONCV_PBE-1.2/F_ONCV_PBE-1.2，27 k 显式列表（无对称），
  nbands 130，ecut 100 Ry。
  **预注册门（跑分前声明）**：内部门——W=0∧V=0 时 ε2 退化为同能带 IPA
  （r=1，衔接 R2）；冻结门——r(ε2, OC11) ≥ 0.99，onset 差 ≤ 0.5 eV，
  第一激子峰位差 ≤ 0.5 eV（LAPW vs NC-PP 带差异声明），OC22/OC33 同门。
  声明的协议差：AE-LAPW vs NC-PP。
  **更正**：Li 1s 在**两个**代码中都是显价带（frozen evalcore.xml 中
  EVALCORE 对 Li 为空；frozen eigval.xml 的带 1 = −1.534 Ha ≈ −41.7 eV
  即 Li 1s；F 1s ≈ −23.96 Ha 才是芯）。ABACUS 侧 Li.UPF z_valence=3
  （1s²2s¹ 全部显式），两边占据窗口一致（5 价带）。
  **现状（2026-12-30）**：模块+内部门已提交（730a41e8，6/6 PASS，
  W=0∧V=0==IPA x3 偏振逐点一致）。冻结协议链已完整解码并逐行对照
  exciting 源码（oxygen.0.0 与 HEAD 双版本函数级一致）：
  SCREEN 文本 = EPS0 二进制同内容（δ−χ 已应用）；angavsc0 spherical
  支 wings 按对称性恒为零（偶/奇 l 投影正交，两边相同）；q≠0 W̄ 用
  genwiqggp flag 0（clwt=sptclg⊗sptclg；frozen 输入全默认
  sciavqhd/wg/bd=false）；星象映射补上了非原始平移相位
  (−1)^Δm（Fm-3m symmorphic，τ_F=(1/2)³，影响 <0.01 eV）；
  buildham 下三角 = conj(转置(上三角))；ofac=1；K=2V−W；de=Δ+scissor。
  锚定全部通过：ε∞ head 求和规则 0.5146 vs 1/1.947=0.5136；
  emat≡G-求和；形式因子完备性 Σ_m|F|²=0.97–1.0；交换算符
  V=pref·Σ_G v(G)|m_G⟩⟨m_G| 按完备性归一验证。
  **冻结绝对能量门未过**：第一激子 9.06 eV vs frozen 12.16 eV
  （结合能 5.97 vs 2.87 eV；最佳均匀平移 2.726 eV 后 onset 差 0、
  第一激子差 0.38 eV、r(ε2) 0.10→0.77，组间结构残差 ±0.2–0.4 eV）。
  分解证据：交换 ⟨2V⟩≈0.006 eV（LiF 电荷转移激子，物理合理）；
  代入 frozen eigval.xml 能带（min Δ_KS 9.333 eV 与 ABACUS 9.321 一致）
  后差距不变 → 排除能带输入；q=0 对角块单独即给 4.6 eV 结合能，
  其全部成分（head 250.8、body ε⁻¹、sptclg、pref、M(0)=I 自门）
  均有独立锚定。结论：残差归于 NC-PP 与 AE-LAPW 在 |G|≤2 bohr⁻¹
  带内形式因子/带间矩阵元上的**表示差异**（机制层面无剩余未核约定）。
  登记为已知限制；后续选项：PAW/AE 矩阵元重建或全电子参考校准。
  Scorer：/data/runs/exciting_r4/r4_score.py（R4_FROZEN_EIG /
  R4_W_SCALE / R4_Q0_MODE / R4_COMP 诊断开关）。
- **R5（超越增量）**：把团簇多重度/CI 终态接进带 RIXS/R2 芯级 ELNES
  （"多重度+能带 RIXS"，exciting/BRIXS 没有）。
  **现状（2026-12-30）**：`cluster_band_rixs.py` 模块 + 四内部门已提交——
  "旁观者带电子 + 局域 d^{n−1} 多重度终态" KH 通道：
  A(k,μ;ω) = p1_k·Σ_ν ⟨μ|D2|ν_c⟩⟨ν_c|g⟩/(ω−ε_k−E_νc+iΓ)，
  损失能量 ω−ω' = (E_μ−E_g)+ε_k（多重度谱线骑在带电子反冲上，BRIXS 的
  BSE 粒子-空穴终态无此物理）。门：①闭包 Σ_μ|⟨μ|d_{iσ}|g⟩|²=⟨n_{iσ}⟩；
  ②求和规则 ∫I = Σ_k|p1_k|²‖D2 G_k g‖²（G_k 为 KH resolvent，任意 ω_in
  成立，对解析网格内 Lorentzian 质量核对）；③无多重度极限（U=U'=J=t_c=
  δ=0）退化为单一带线 ε_k−ε_d；④双态芯孔混合与直接 resolvent 参考
  逐点一致（<1e-12）。玩具簇为双轨道 Hubbard+Hund，Fock 代数精确构造。
  **生产接线（2026-12-30 二步）**：`ct_spectator_inputs` 适配器已提交——
  三个 RAS 扇区全走 charge_transfer_multiplet 现有机制：基态
  st_g=ras_states(n_d,6,mlh)（2p⁶3dⁿ）、中间 st_c=ras_states(n_d−1,5,mlh)
  （2p⁵3dⁿ，守恒公式自动保持 d 计数——带电子显式化）、终态
  st_f=ras_states(n_d−1,6,mlh)（2p⁶3d^{n−1}，dd 空穴多重度）。突近似重叠
  ⟨ν_c|g⟩ 按去芯位 (d|配体) 键匹配；发射腿为 q 不相干粉末和
  （T⁺=c†_p c_d 行堆叠）。生产门 4/4 过：①d¹→d⁰ 损失线位=−E_g+ε_k
  （E_g=−0.4·10Dq 独立核对）；②d²→d¹ 适配器 evals_f 与独立 d¹ 块本征值
  逐点一致、全部多重度线在谱中可见；③resolvent 求和规则（任意 ω_in）；
  ④显式 resolvent 解+显式 T⁺ 应用与 spectator_amplitudes 一致 (<1e-10)。
  捕获真 bug 二：spectator_amplitudes 对复 dipole 误取共轭（实 dipole
  玩具下不可见，zeta_p 复本征矢量暴露）；适配器 overlap 漏 conj 同理。
  **真实材料演示（2026-12-30，/data/runs/r5_nio/demo.py + nio_medge_rixs.npz）**：
  NiO M 边（3p→3d）dd RIXS + 带反冲。选 M 边因 Ni_ONCV_PBE-1.0 为 18 电子
  PP（3s/3p 半芯显式），3p→3d 偶极在 LCAO 基组下免 AE 重建（绕开 P6）。
  输入全第一性：/data/runs/abacus_l23/NiO_PBEU 的 hs2  dump（LCAO
  DFT+U U=6.07，nspin=1 PM——带 11/12 跨 k 交叠为 PM 解已知产物，已声明）
  → lowdin_hk 对角化 → Ni-3d 自然轨道投影给 p1_k（径向积分设 1，强度为
  相对值，能量物理）与 ε_k；团簇侧离子 d⁸→d⁷（10Dq=1.2、F2=10、F4=6、
  zeta_p=8、F0pd=6 演示值；CT 混合为后续）。结果：3p 共振在 −123.5 eV
  （pd 直移后），共振轮廓 I(−119)=0.17≫I(−127/−111)=0.04/0.02；主导
  dd 多重度 2.81/2.88 eV；**同一多重度线骑在带反冲 1.12–2.41 eV 上散成
  4.0–5.3 eV 系列，且损失峰随入射能在共振间移动**（Raman 行为）——
  "多重度+能带 RIXS"物理成立，BRIXS 的 BSE 终态无此通道。
  待续：CT 混合（mlft_setup 接配体带）、AFM（spin_field）、m 分辨吸收
  偶极（Gaunt×C_3d 而非 d-char 总量）、L 边 AE 重建（P6 决策后）。

## 4. 超越锚点（复现基线之上的独有物理）

1. **显式芯孔 + 动态屏蔽**（exciting 无芯孔、静态 RPA W）：`dynamic_screening.py`。
2. 局域多重度/CI 终态进带 XAS/RIXS（exciting 转移空间 BSE 无 2p–3d 多极）。
3. 振动 RIXS（`vibronic.py` + Duschinsky；BRIXS 只有常数 η）。
4. 超快强场缀饰/泵浦（`volkov*`、`sfa_pump`；exciting 泵浦 RIXS 是占据快照近似）。
5. QED 芯能级修正（重元素定位，文献空白）。
6. 相对论 GW-BSE 芯谱（文献空白）。
7. XPS/芯结合能流程（双方皆无，先建者立标准）。

## 5. 复现冻结目标登记（从 exciting 仓库直接取得）

- [x] clone 完成（49b8d08d Magnesium，~/code/exciting/exciting）；BN-XAS / TiO2-XANES /
      LiF-q-dep 参考输出已核对存在；diamond-brixshdf5/ref/bse_output.h5 ✓
- [x] BRIXS 已克隆（~/code/exciting/BRIXS）；test/data/lif/ 含 core_output.h5、
      optical_output.h5、pmat.h5、rixs_ref.h5、input.cfg（R3 现成复现基准）；
      test/data/diamond/ 有 coherence/ 与 pathway/ 两组
- [ ] 教程 notebooks：rixs_from_bse、xray_absorption_spectra_using_bse、
      xray_emission_spectra、rt_tddft pump-probe

## 6. 未决/风险

- L 边 RIXS 在 BRIXS 中未见演示（机制可迁移，未证实）；SOC 在 RIXS 演示中缺席。
- 自旋极化（共线 AFM）芯 BSE 无 test-farm 案例——XMCD 方向 exciting 全缺。
- exciting 芯 BSE 的 e-h 激子效应在 L 边白线中的权重 vs atomx 显式芯孔+多重度：
  两套近似在 Ti L2,3 上的差异本身就是 R1 附属门要量的物理。
