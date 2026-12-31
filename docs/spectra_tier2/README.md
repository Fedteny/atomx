# 第二梯队实算与实验对照

2026-12-31 · [路线图](../EXCITED_STATE_SPECTRA_SOTA_AND_AGENT_PATH_zh.md) ·
[生成实验对照图](../../scripts/tier2_compare.py)

**Cu K 边加入 [10 K 独立铜箔扫描](heldout/README.md)后，同核 FEFF10 对照中高 k 窗的 R 有 17/17 项由 atomx 领先，全窗为 8/17。**
新增扫描的全窗排序随能零选择反转。靠近文件头标称值时，5–7 Å⁻¹ 的振幅不足抵消了谱形优势。
同一次扫描的两个能零、冷却差谱和单温结果存在关联，不能视为 17 次独立实验。
[加速后的重算](kgrid/README.md)和[四进程双温及十温重放](../p0_next/README.md)均保留逐项排序。[单中心偶极背景](background/README.md)令原 15 项的全窗 R 全部增大，保留平坦背景基线。

[温度与分窗残差](../p0_next/foil.md)将 100–293 K 八项全窗劣势定位到 3≤k<7 Å⁻¹。
[有限 1s 芯孔形状检验](../p0_next/hole.md)在同一光学损失模型下只能产生追平 293 K 中段所需最小改变量的 0.76%，保留原点孔核。

[内禀卫星卷积](satellites/README.md)降低了十温、冷却和两条 APS 扫描的两窗残差。
293 K 的带符号 k²χ 在 3–9 Å⁻¹ 的 r/R 为 0.98217/0.08240，7–9 Å⁻¹ 的 R 为 0.03966。
对照本次 FEFF10 的两个 R 分别为 0.15278、0.25717。给 FEFF10 也加[同一个核](satellites/feff_control.md)后为 0.06420、0.04680。
原 15 项同核比较中高 k 全部领先，全窗仅 7 项领先。没有重新拟合能量、振幅、展宽或晶格。

[有限动量色散与弯折](dispersion/README.md)构成此次基线。[新增 XASLIB #92](transfer/README.md)检验了另一条室温扫描。
[原子突然近似](sudden/README.md)和[两套中子力常数全阶检验](lattice_full/README.md)都出现单温改进、温差退步。
保留原默认值与反例。冷却振幅过低、内外禀干涉、体相收敛与跨材料表现仍待验证。

[正向入口](production/README.md)保留原电子档和线性热无序选项。
[互易求解](reciprocal/README.md)在 3/5、1/3 色散两温 61 点上分别加速 2.00、2.20 倍。计时未含上游自洽场或卫星卷积。
原[高 k 误差分解](diagnostics/README.md)和[最短共线族检验](bending/README.md)记录了改进前的振幅问题。
[扩大共线族](focus/README.md)和[内禀损失与干涉](loss/README.md)未通过联合检验。
Ni²⁺ 已接入[批量 Kramers–Heisenberg 接口](rixs/batched.md)。下图上排保留最初的 3/5 线性热无序结果。

![Cu 箔、温度差谱、Cu 和 hBN 两组实测芯损对照](comparison.png)

上排直接比较带符号的 k²χ 和 11 K 减 293 K，保留实验振幅。
下排按窗内面积归一。Cu L 使用固定锚点和关联低损，hBN 逐模型用实验首峰锚定。
下排的 r 和 R 衡量相对谱形，不能据此评价绝对能量或强度。

|任务|可复核结果|限制与下一项判据|
|---|---|---|
|[Cu K EXAFS](exafs/README.md)|补齐 8 Å 内 198596 条路径后 r 从 0.93848 回到 0.95862。再加入最短族弯折并重算[有限动量自能](dispersion/README.md)后为 0.96123。FEFF10 补全后为 0.95110|135→177 位点全阶最大变化 0.00473，有限路径仍变 0.01204。需继续检验体相、高 k 振幅和非谐无序|
|[NiO K EXAFS](exafs/nio/atomx/README.md)|11 温实验。300 K 弹性全阶变号匹配 6 次，加[寿命和虚部](exafs/nio/loss/README.md)后 2 次，再加色散后 0 次。静态 FEFF10 匹配 8 次|原始实验 k 权重未明，仅判符号。非磁 PBE 未加芯孔吸引势。同路径复核仍退步，下一步分开检验反铁磁基态与屏蔽芯孔|
|[EELS](eels/README.md)|Cu L 实测低损把 r 从 0.3155 提至 0.9010。hBN B K 的 BSE 使主峰间距更接近实验，细网格整谱 r 从 0.8412 降至 0.8313|零损镜像已解释约 80% 的 Cu 残差降幅。hBN 只验证粉末与光学极限，缺实验 Bethe 面和 Cu 芯激子|
|[XPS](xps/README.md)|9 分子 14 条 1s，主计算 MAE 0.116 eV、最大 0.371 eV。释放重原子 s 收缩后为 0.088、0.319 eV。Ne 有限核 DF、Breit 与差分 QED 合计低 1.006 eV|分子用 sf-X2C PBE0 ΔSCF，未套原子 QED。两组均未过最大误差 0.22 eV，仍缺固体芯位移|
|[Ni²⁺ RIXS](rixs/README.md)|同参 d⁸，atomx 与 EDRIXS 独立构造，四张偏振图最大相对二范数差 2.60×10⁻¹¹|仅代码一致性。Quanty 生成输入和 Lua 求和已检，未运行其原生求解器，未对外发布|
|[CeO₂ 多体 XAS](xas/README.md)|SPring-8 L₃ / L₂ r 为 0.894 / 0.876。沿用同一位移的 APS L₃ 只有 0.442|文献模型含参数，L₃ 有对齐。两实验峰位相差约 3.1 eV，未重新对齐。M₄,₅ 只验三项峰间距，不能唯一反演价态|

## 如何解释这些数字

- 先比实验。Cu 箔、NiO、XPS、CeO₂ 各自使用固定的实验定义和验收条件，
  不能合并为总分。RIXS 的两套实现独立，证据只覆盖指定哈密顿量和偏振约定。
- 分清热无序、电子多重散射和实测能损响应。扩大散射团簇时，单独提高热修正的半程却截断腿数，
  会丢失相消。四段失败完整保留，补全六段是一项追加检验。Cu K 的非局域交换诊断仍见
  [共同静电参照](../cu_k_solid/bare.md)，这里没有往 PBE 再叠加裸 Fock。
- 本轮用仓库 .venv 与现有已授权的外部程序。重放命令、原始数据出处、源与输入指纹分别见各专题。
  [NiO 截窗数据](exafs/nio/README.md#数据与复算)按 CC BY 4.0 附带，XASLIB [#91](heldout/README.md) 和 [#92](transfer/README.md) 按 CC0 附带。其余原始扫描与本地 NPZ 存档需按重放步骤读取或生成。Quanty 需要本机合法可用的可执行文件。

## 首轮实验交付核对

- 在 main 的 9ffb790c 工作树实跑，计算源码含未跟踪文件，各专题记录实际源码和输入身份。
  以下测试与跟踪状态记录的是首轮验证时的工作树。默认 457 项通过，相关回归 216 项通过，
  1 项严格预期失败为 NiO 300 K 全阶形状门，含 EDRIXS 独立实跑。
  Cu K 三组十温度共 30 条表列曲线从 CSV 与 ZIP 独立重算 r、R，与 JSON 一致至 10⁻¹³。
- 一次默认复跑在 Numba 保存 iterate_local_orbitals 索引时抛出 ReferenceError，
  记录 1 失败、6 错误。新 NUMBA_CACHE_DIR 下 457 项通过。仅将该函数旧的生成缓存
  移至本机 /tmp/axt2/old-compiler，普通环境再跑也通过。未修改求解器或容差。
- Ruff、差异空白与工作树内文件链接检查通过。只按 Git 已跟踪文件检查时仍报
  62 条引用，涉及本次和先前新建、尚未加入索引的文档。未为链接检查暂存文件。
  旧的 Cu K 和平行束记录保留各自模型与数据窗口，导航已补后续对照。
  新经验登记在[实验与路径验证](../AGENT_INSIGHTS.md)，未修改根级规则。

```bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
# EDRIXS_WHEEL 指向 RIXS 说明中冻结的 0.2.0 wheel
.venv/bin/python -m pytest -q
.venv/bin/python -m pytest -q -rsx tests/test_{tier2_*,real_space,closed_paths,cu_k_*,elnes_transport,core_elnes,excited_cu_score,architecture_boundaries,architecture_scientific_fidelity,electron_gas,many_pole,pyscf_adapter,dhf_nuclear_profile,frozen_score}.py
```
