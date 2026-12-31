# Kα 的辐射修正与空穴弛豫

## 预先约定

假设局域核吸引重叠对自能屏蔽的描述会影响双线重心，并可能掩盖分裂误差。固定 [原面板](../non_xas/xes.py)、球对称 Fermi 核、K/L₂/L₃ 三个独立优化的单空穴解、静态 Breit 和 Uehling。主对照用 Shabaev 模型算符**替换** Mohr 自能，再加一次 FMN Wichmann–Kroll 真空极化。单列两项增量和旁观电子重排，不按得分挑选组合。

120 为主网格，160 交叉检查。若基态账本、算符收缩或网格差超过门槛，停止推广。对 Mg、Ar、Ca、Zn、Kr 的全部十条线同时比较实验 MAE、最大绝对误差和分裂 MAE，三者均降才称改善。与 NIST 理论的比较沿用同一标准。线能、统计重心、分裂的最大网格变化要求小于 1 meV。Ne 只进入理论对照。限 4 个单线程进程，每进程预留 2 GiB，最大径向基维 160，逐元素计算并释放。

另以 [Nguyen 等式 (11) 第五项](https://doi.org/10.1016/j.radphyschem.2022.110644) 的有限核 Welton 比值作独立对照。固定同一核场、径向网格与 κ，参考态以 n−ℓ−1 选根并按同阶样条正 κ 的伪根规则修正。先验核对 Sommerfeld 能级相对差小于 10⁻³、归一化误差小于 10⁻⁷。分母过小不以截断或回退替代。以两网格的逐轨道屏蔽和跃迁差检查近核数值误差。

### 新增代码核查

旧算符在 Kr 120 的 K→L₂ 自能相对 Mohr 偏移约 +5.45 eV。先冻结该异常，再核查两个互相独立的问题。QEDMOD v7 的 pot_wav.f 在作用时对局域势和投影函数均除以 r。另一个待检验因素是 FSE 非对角元与类氢自旋轨道的相位。固定六种核电荷的点核 QEDMOD v7 外部输出，每 κ 取两个独立的动能平衡 Slater 测试函数，比较完整 2×2 块，包括符号。每块 Frobenius 相对差须小于 0.5%，另保留原流形恒等式。若不符，先查投影与相位，禁止依据实验误差选择符号。

修正同时影响通用算符，在六种 Kα 元素以外，另取公开范围两端 Z=3、120 和 Z=54、92 的点核做相同外部块检验。仍用相同两探针、相位约定、原核电荷和 0.5% 标准，不用于实验计分。若外码输入不适用则记录具体适用范围。

### 共享三孔态的验收

独立运行后再用同一次 DF 求解提供两组算符输入。36 个状态按元素和网格分给四个进程，进程内逐态释放。预期求解次数由 72 降为 36，要求两份逐态档案连同线位、系数哈希、残差和诊断量在同一环境完全相同。不同负载下的分开运行仅供成本参考，不换算加速倍数。

## 算符修正与独立验证

[QEDMOD v7 发行版](https://doi.org/10.17632/ct869v4gxn.1) 的 `f/potgen/se_pot.f` 写出 rV 和 ru。`common/integr.f` 的 sint 以 V=存储值/r 收缩，tint(−1) 将投影除以 r。`potuse/pot_wav.f` 第 42–68 行在作用到波函数时也将这些量除以 r。atomx 的径向 P、Q 以 dr 归一，故局域权为 exp(−cr)，投影权为 exp(−2Zr)。现已同步更正局域参考积分、任意态矩阵、全算符校准和作用。非相对论参考在 n=ℓ+1 时，密度正比于 r²ⁿ exp(−2Zr/n)，从而局域期望为 [(2Z/n)/(2Z/n+c)]²ⁿ⁺¹。

另一项错误涉及同 κ、不同 n 之间的相位。原求解器令最大系数为正，2s 与 3p 的第一瓣可与同 κ 的最低态反号。非对角 FSE 表以一致的内瓣为约定。只对投影流形 n≤3 的参考轨道，以第一节点内的 r=0.1/Z bohr 定向 P，并给 Q 乘相同符号。目标态保持原相位。用反转全部偶数 n 参考态、单独反转一个外部目标态两种试验验证了算符不变性与矩阵协变性。读取 Fortran 的小分量时另处理 Q 的基底符号。

用[独立探针](oracle.py)在每个 κ 取两条带动能平衡小分量的归一 Slater 径向函数，一条无节点，一条有节点。外部数据按原格 Simpson 积分，atomx 在独立对数格上收缩。以下为 s 通道完整 2×2 矩阵相对 Frobenius 误差，按倍数列出。

|版本|Z=10|Z=36|
|---|---:|---:|
|原实现 f2531681|47.13|58.64|
|只修正 dr 权重|267.54|324.08|
|只统一参考相位|0.2617|0.5892|
|两者同时修正|4.12×10⁻⁹|1.35×10⁻⁸|

六种核电荷的[30 个外部块](oracle.json)最大误差 5.75×10⁻⁸ 以内。[额外四种核电荷](limits.json)的最大误差为 Z=120 的 2.28×10⁻⁴。每个文件带原始输出 SHA-256。此处检验的是给定模型的矩阵元，点核与近原点误差仍限制其外推。

[旧 Ne 基态记录](../FP_XAS_L23_zh.md)中把与 Mohr 的 −24% 差异解释为模型本性，应撤回。按 [原测试](../../tests/test_qedmod.py) 的 ns=50、阶数 9、交换 hf 和 10⁻⁶ 收敛标准，修正后总自能为 0.01118804 Ha，局域版 0.01122929，Mohr 0.01208642。只在类氢校准空间验收会漏掉两个错误。使用两种 Shabaev 后端的旧结果均应复算。沿用原自动选择的 Kα 基线使用 Mohr，未作改写。

## 屏蔽来自哪些轨道

[实现](../../src/atomx/properties/transitions/kl_corrections.py)用同核、同基、同 nκ 的单电子参考。将 Mohr 的未屏蔽逐电子值乘以 ⟨∇²V核⟩多电子/⟨∇²V核⟩单电子。泊松方程给出 Fermi 形状，归一化常数在比值中约去。角动量通道共享单电子广义本征解。与原有取原点密度的前导对数 `welton` 后端分开，两者不叠加。两个基维下最大屏蔽比变化为 7.93×10⁻⁷。没有显式求解双电子辐射图，Shabaev 也仍使用点核 FSE 表。

对每壳的占据 q 和逐电子自能 s，精确恒等式 δ(qs)=δq·平均 s + 平均 q·δs，差分均为 K 孔减 L 孔。原始 [36 个孔态及逐线贡献](qed.json)按此分解。以 Kr KL₂ 为例，单位 eV。

|模型|占据项|轨道弛豫|其中占据不变的壳层|总自能贡献|
|---|---:|---:|---:|---:|
|Mohr|−12.76779|0.18127|0.08279|−12.58652|
|有限核 Welton|−12.62491|0.44830|0.20782|−12.17661|
|Shabaev|−12.62534|0.46482|0.21278|−12.16052|

Shabaev 相对 Mohr 的 +0.42600 eV 中，+0.28355 eV 来自轨道弛豫项的变化。表中旁观壳层已计入弛豫列。WK 另贡献 −0.01482 eV。Kr 的大部分修正共同作用于 KL₂ 和 KL₃，因而不会等量转化成分裂变化。

## 重放

指定独立临时目录。外码原件使用官方归档 SHA-256 `bba2b4c1d9ee116bc7870985e095fdde02709c080ebb462b1702961da72cc549` 构建的 potgen。下方最后一组命令仅在重生外部参考时需要，POTGEN 取可执行程序的绝对路径。

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
d=$(mktemp -d)
.venv/bin/python docs/nist_spin/qed.py --replay "$d/replay.json"
cmp "$d/replay.json" docs/nist_spin/qed.json
.venv/bin/python docs/nist_spin/qed.py --workers 4 --joint-breit "$d/breit.json" "$d/qed.json"
cmp "$d/qed.json" docs/nist_spin/qed.json
cmp "$d/breit.json" docs/nist_spin/breit.json
.venv/bin/python -m pytest -q tests/test_nist_spin_qed.py tests/test_qedmod.py tests/test_mcdhf_local_qed.py

for z in 3 10 12 18 20 30 36 54 92 120; do
    (cd "$d" && printf '%s\n0\nz%s.dat\n' "$z" "$z" | "$POTGEN")
done
.venv/bin/python docs/nist_spin/oracle.py "$d" "$d/oracle.json"
.venv/bin/python docs/nist_spin/oracle.py --limits "$d" "$d/limits.json"
cmp "$d/oracle.json" docs/nist_spin/oracle.json
cmp "$d/limits.json" docs/nist_spin/limits.json
```
