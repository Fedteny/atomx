# Hyper-XAS 数据库软 X 射线 L 边谱清点（2026-12-25）

> 由 Explore 子代理全量遍历生成（find/os.walk，无文件名 glob），调用方落盘。
> 数据源：nims_raw_data（NIMS MDR 原始数据）、nims_mdr/xdi、xaslib、xasdb_canada、xasdb-ihep、eelsdb_xas、zenodo。

## 摘要统计

| 类别 | 谱数（L 边） | 说明 |
|---|---|---|
| rutile TiO2 Ti-L2,3 | 4 | Ritsumeikan BL-11 (tey+pey, 校准) + SAGA-LS BL10/BL12 (未校准但峰位准确) |
| anatase TiO2 | **0** | 全库无任何锐钛矿 L 边谱 |
| hematite α-Fe2O3 Fe-L2,3 | 3 | Ritsumeikan BL-11 (tey+pey) + CGS2024/Lee2009 (标尺未校准，README 明确警告) |
| 其他铁氧化物 Fe-L | 2 | lepidocrocite + fayalite（CGS2024，同警告） |
| NiO Ni-L2,3 | 4 | Ritsumeikan BL-11 (tey+pey, 校准 854 eV) + SAGA-LS BL10/BL12 (未校准，实测峰 853.9/854.0) |
| CuO Cu-L2,3 | 2 | Ritsumeikan BL-11 (tey+pey, 校准 931.1 eV) |
| Cu2O / Cu 金属 Cu-L2,3 | 2 | 仅 zenodo 18142209（Cu2O XAS.csv、Cu Metal XAS.csv，920–999 eV） |
| LiCoO2 Co-L（非基准但相关） | 2 | SAGA-LS BL10/BL12 |
| Mn L 边（Yb1-xMnxB4 等） | 5 条曲线 | zenodo 19435429，TEY/FY，619–669 eV |
| P L2,3 | 9 | zenodo 7837362，128–155 eV |
| Nb L2,3（4d，非 3d） | ~19 | zenodo 5484779，SOLEIL LUCIA，2300–2400 eV |
| Fe L3 PEEM-XAS | 2 组 | zenodo 10044134（金属 Fe + Fe-CN，~700–740 eV） |

- nims_raw_data 软 X 产额文件共 **101** 个（91 .tey + 9 .pey + 1 .tfy；另 .pfy 59 + .cey 7 全部为 K 边，无 L 边；其中 ca4ab021_extracted 为重复解压根）。L 边文件共 **14** 个（Ti 4、Fe 2、Co 2、Ni 4、Cu 2）。每个 UUID 目录都有 metadata.json（两种 schema：SAGA-LS 用 xafs-schema 20230203、Ritsumeikan-SR 用旧 schema，均已解析）。
- **eelsdb_xas：3d 过渡金属 L2,3 = 0**（20 个文件全是 K 边 + Ga/P/S L3）。
- **xasdb_canada：3d TM L2,3 = 0**（544 个 JSON 除 2 个重元素 L1/L3 外全为 K 边）。
- **xaslib：47 个 L 边文件**（元数据中 41 个唯一 + 元素前缀重复副本），全部 Eu/W/Ce/Au/Pb/Pt L3/L1/L2，**无 3d TM**。
- nims_mdr/xdi 4257 个 XDI 中 L 边全为 Ta/Nd/Ba/Eu/Pb/Ce/Yb/Er/Ir/Pt/La/Tb 等重元素，无 3d TM L 边。
- Puri-a XAS 库（zenodo 10778098）、VCrOx（10450563）、19681499（Cu 计算谱，起始于 8959 eV = Cu K 边）均为 K 边，不计入。

## 能量标尺可靠性评估

- **可靠（有明确校准记录且峰位自洽）**：Ritsumeikan-SR BL-11 全套（hematite L3 峰 709.7 eV 命中、CuO 931.1 命中、NiO 854.0 命中、rutile 458.0 命中；O-K 边用 hematite pre-edge 529.4 eV）。Ritsumeikan BL-10/13 的 K 边谱均有标准样品校准（α-Al2O3 1567.6-1567.7、K2SO4 2481.72、NaCl 1076.6、SiO2 1846.8、Ca(OH)2 4038.5、KCl、MgO、LiF 692 等），一致性很好。
- **名义未校准但实际可信**：SAGA-LS 2017-12 数据（metadata 标 "Uncalibrated"），实测白线位置 NiO 853.9/854.0、rutile 458.1、LiCoO2 781.2 eV 均与文献值吻合（≤0.2 eV）；可用但建议与白线对齐后使用。
- **可疑/需谨慎**：(1) rutile SAGA BL12 的全局最大值在 465.8 eV（仅略强于 458.1 的 L3 主峰，L2 双峰 463.5/465.8 结构尚存，可能正常但建议复核）；(2) CGS2024 FeL（Lee et al. 2009 吸收谱）README 明确声明能量标尺未经校准、"needs to be revisited"——hematite/lepidocrocite/fayalite/metallic Fe/iron sulfate 只可作相对形状参考；(3) zenodo 19435429 Mn L 边 CSV 无能量校准说明；(4) zenodo 18142209 的 Cu XAS csv 网格规整（920–999.2 eV），覆盖 L3+L2，可信度中等偏上。
- 许可证：SAGA-LS 条目 CC-BY-NC-SA（access=open）；Ritsumeikan 条目 metadata 中无 license 字段（NIMS MDR 服务条款，access_rights 未标注）；xaslib 标 CC BY 4.0（Matthew Newville）；CGS2024/Cu-EELS/P L2,3/Nb L2,3 为 Zenodo 开放数据。

## zenodo 软 X / L 边数据集（全部位于 xas-database/zenodo/）

| Zenodo ID | 内容 | 边/能量范围 | 标尺评估 |
|---|---|---|---|
| 10823180 CGS2024-FeL-data.tar.gz | Corrales+2024：hematite、fayalite、lepidocrocite、metallic iron、iron sulfate(_anhydrous) 的 Fe L 壳吸收（Lee et al. 2009 测量，kkcalc 输入/折射率/fits/pdf） | Fe L2,3，~690–780 eV（f2 列） | **未校准（README 明示 caution）** |
| 10044134_001_XAS_Fe.zip | Fe 金属 L3 PEEM-XAS（34 个 scan 图像堆 + XAS_Fe.txt） | Fe L3，~700–740 eV（Mono ~704 eV，undulator+GRX） | 有 mono 能量日志，中等可靠 |
| 10044134_013_XAS_Fe_L3_CN.zip | Fe L3 PEEM-XAS of CN 样品（34 scan） | Fe L3，同上线站 | 同上 |
| 10044134_XMCD-data.zip | XMCD 配套数据（unzip -l 列不出条目，待人工查） | Fe L3 | 未知 |
| 19435429_fig2.csv | Yb1-xMnxB4 (x=0.041/0.11/0.27/0.49) + Lu 同类 + Mn 金属(FY) 的 Mn L 边 TEY XAS + 计算 | Mn L2,3，619–669 eV | 无校准说明，中等谨慎 |
| 18142209（Cu EELS/XAS ML 数据集 zip） | xas paper/: Cu Metal/Cu2O/CuO XAS.csv（920–999.2 eV）；Cu_deconvolved_spectra/*.dm4；Additional_Literature_Spectra/: CuS、Cu2S、CuFeS2、ZrCuSiAs(P)、LaCuSO/SeO/TeO csv；FEFF 模拟 joblib/zip | Cu L2,3 | 数据规整、覆盖 L3+L2，较可靠 |
| 7837362_*_exp_PL23edge.txt（9 个） | GaP、InP、redP(c_redP)、H3PO3、Na2H2P2O6、H3PO4、KH2PO4、Na2HPO4、InPO4（另各有 PKedge 文件） | P L2,3，128–155 eV | 规整归一化谱，较可靠 |
| 5484779_XANES_*.dat（Nb，4d 非 3d） | NaNbO3、Nb2O5、Nb 掺杂 anatase/rutile/hematite/goethite、columbite、pyrochlore×3、niocalite、latrappite | Nb L2,3，~2300–2400 eV，SOLEIL LUCIA | 有能量列，较可靠 |

## 基准化合物谱清单

### Rutile TiO2（4 条 L 边 + 2 条 O-K）
- `nims_raw_data/9b267eea-9f16-4e50-841c-ae08512128ce/21020420.tey` 与 `.pey`：Ti L2,3，439.7–508.3 eV，Ritsumeikan-SR BL-11，2021-08，校准 TiO2@L3=458 eV，实测峰 458.0。NIMS-Terms。（另同目录有 .dat 扫描含 PEY/TEY/PFY 三通道，BL-11 主基准。）
- `fdd0d3e2-904f-4be1-b4bb-fae33e2bfc23/r-TiO2_Ti-L.tey`：SAGA-LS BL10，2017-12，未校准（实测峰 458.1）。CC-BY-NC-SA。
- `2b5af702-e59d-42a2-a357-65960a63eeef/r-TiO2_Ti-L.tey`：SAGA-LS BL12，2017-12，未校准（峰 458.1/460.9/463.5/465.8，全局最大 465.8，见"可疑"）。CC-BY-NC-SA。
- O-K 边（SAGA-LS，未校准）：`581e4a93-.../r-TiO2_O-K.tey`（BL12）、`0683259c-.../r-TiO2_O-K.tey`（BL10）。

### Anatase TiO2：0 条 L 边（全库空白）

### Hematite α-Fe2O3（2 条 BL-11 L 边 + 2 条 O-K + 1 条 CGS2024）
- `04fa9cbf-7cd8-4862-a9b3-54251ac83dea/21031109.tey` 与 `.pey`：Fe L2,3，680.8–804.0 eV，Ritsumeikan-SR BL-11，2021-08，校准 a-Fe2O3@L3=709.7 eV，实测命中。NIMS-Terms。
- `97686182-97b6-42e1-aeef-d4a9afd12244/21033010.tey`/`.pey`：Hematite O-K，509.8–624.1 eV，校准 pre-edge 529.4 eV。
- CGS2024：`zenodo/10823180_CGS2024-FeL-data.tar.gz` 内 `kkcalc_products/hematite_kkcalc_input.dat`（f2 吸收，690 eV 起，Lee et al. 2009；**标尺未校准**）。另有 lepidocrocite、fayalite、metallic_iron、iron_sulfate(_anhydrous) 同套。

### NiO（2 条 BL-11 L 边 + 2 条 SAGA-LS + 2 条 O-K）
- `0806fec7-4e87-471c-a85f-93abaca2e206/21033034.tey`/`.pey`：Ni L2,3，832.2–925.5 eV，Ritsumeikan-SR BL-11，2021-08，校准 NiO@L3=854 eV，实测 854.0。NIMS-Terms。
- `6d8d2c63-6e40-4da5-a720-cdfd19f98914/NiO_Ni-L.tey`：SAGA-LS BL10，2017-12，未校准（实测 853.9）。CC-BY-NC-SA。
- `c7c8a33f-e754-4b87-8c4b-49b463e72b54/NiO_Ni-L.tey`：SAGA-LS BL12，2017-12，未校准（实测 854.0）。CC-BY-NC-SA。
- O-K（SAGA-LS）：`bc96bfda-.../NiO_O-K.tey`（BL12）、`e3613acf-.../NiO_O-K.tey`（BL10）。

### CuO / Cu2O / Cu
- `e9f3e974-98d6-4702-9e56-3079f94483e5/21032604.tey`/`.pey`：CuO Cu L2,3，910.9–1004.1 eV，Ritsumeikan-SR BL-11，2021-08，校准 CuO@L3=931.1 eV，实测命中。NIMS-Terms。
- Cu2O：`zenodo/18142209_...001.zip` 内 `xas paper/Cu2O XAS.csv`。
- Cu 金属：同 zip 内 `xas paper/Cu Metal XAS.csv`（920–999.2 eV，含 L3 931 与 L2 951）；另有 `Cu_deconvolved_spectra/Cu Metal Deconvolved Spectrum.dm4` 及文献谱 CuS/Cu2S/CuFeS2/ZrCuSiAs(P)/LaCuSO/SeO/TeO csv。
- （K 边旁证：Puri-a `CuO_111.xdi`/`Cu2O_111.xdi`/`Cu_foil_111.xdi`，ESRF BM08-LISA，Si(111)；xasdb_canada Cu_canada.json 全套 K 边。）

## 其他数据源检索结果

- eelsdb_xas（20 个 XAS/MSA）：无 3d TM L2,3。含 Ga L3（21546）、P L3（21550）、S L3（21573/21574），其余 K 边。
- xasdb_canada（544 JSON）：无 3d TM L2,3（Element.edge 统计：K 边 33 个不同能量 + L1 14353 + L3 11564 各 1，其余 497 个元数据未填 edge）。
- xaslib（387 XDI，47 个 L 边）：Eu L3×22、W L3×9、Ce L3×2、Au L1/L2/L3×6、Pb L1/L2/L3×3、Pt L3×2；**无 Ti/V/Cr/Mn/Fe/Co/Ni/Cu L2,3**。
- nims_mdr/xdi（4257）：L 边仅重元素（Ta/Nd/Ba/Eu/Pb/Ce/Yb/Er/Ir/Pt/La/Tb/W/Re/Hg/Th），无 3d TM。

## 扩展路径评估（2026-12-25）

- **现有理论即可评分**：基准类 L 边谱共 17 条，已全部纳入
  `scripts/fp_xas_crosscheck_all.py`（14 条有理论：4 化合物 × BL-11 PEY/TEY
  + 6 独立留一 + CGS2024 hematite + zenodo CuO；LiCoO2 2 条无理论 SKIP）。
- **本地赝势可及的新理论目标**：Cu2O（d10）与 Cu 金属（d10）——Cu/O 赝势
  与数值轨道已在 PP_ORB，结构简单（cuprite Pn-3m / fcc），ABACUS+PBE 可跑；
  d10 闭壳层多重态计算简单（单一 2p5 3d10 末组态）。
- **被赝势阻塞**：LiCoO2（Co³⁺ d6 LS，需 Co ONCV PBE upf + 匹配数值轨道，
  本地 PP_ORB 无 Co；oncvpsp 源码在 /data/code/oncvpsp，SIAB 可生成轨道）。
- **新物理方向（无 3d 多重态理论或超出当前方法）**：Mn L 边（YbMnB4 稀释磁
  系统）、P L2,3、Nb L2,3（4d）、Fe L3 PEEM（金属 Fe + Fe-CN，金属态需
  不同处理）。K 边 XANES 大库（NIMS 数千条）待 K 边生产路径。
