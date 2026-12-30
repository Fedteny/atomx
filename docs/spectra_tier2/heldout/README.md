# Cu K 边独立外推 · NSLS X11A 铜箔 10 K

**同核高 k 窗两次比较均领先，全窗排序随能零反转。** 依据[评分前固定的规则](protocol.md)，
要求两个能零、两个窗口的 R 和 Pearson r 同时占优，本次未通过。相对原始 FEFF10，
atomx 的两种输出均在两窗、两个能零下占优。仅新增一次独立扫描，无法据此宣称普遍超越 FEFF10。

![实测 k²χ、同核预测与各段对全窗差值的贡献](comparison.png)

## 样本与复现边界

[Matt Newville 上传的 XASLIB #91](https://www.xaslib.xrayabsorption.org/spectrum/91/)
来自 1992-09-15 的 NSLS X11A，Si(111) 单色器，10 K，约 12 μm、99.999% 的轧制退火铜箔。
透射测量无同步参考样，数据库只给出名义能量分辨率。按
[IXAS 数据许可 CC0](https://docs.xrayabsorption.org/xaslib/license.html)
保留 [XDI 原件](91_cu_metal_10K.xdi)。HyperXAS 镜像中有两份同哈希文件，只计一次。
该条扫描未进入[先前 15 项评分](../satellites/feff_control.md)。原温度序列来自
[Kuzmin 铜箔](https://doi.org/10.5281/zenodo.15127434)，最低温度 11 K，存档已提取
k²χ，E₀ 为 8981 eV。另两条 APS 扫描来自不同场站。本轮固定一次新测量的两种处理，
没有按结果改用其他扫描。

612 点直接取 mutrans。导数峰和最接近扫描头的实测点相差 2.429 eV；
扫描头标称 8980.0 eV，采样偏差 +0.009 eV。两次独立计算归一化台阶和三次样条，
[主流程](../../../scripts/cu_k_aps.py)与[独立最小二乘](../../../scripts/cu_k_transfer_validation.py)
的网格目标最大绝对差依次为 4.52×10⁻¹³ 和 6.55×10⁻¹³ Å⁻²。缺少外部能量标定，
实验残差不能用来选择更有利的能零。

## 相同窗口与核

全窗 3–9、高 k 窗 7–9 Å⁻¹，均包含端点。各列依次给出全窗 / 高 k 窗。
A 为预测相对实验的 k²χ 范数比。表中“同核”指双方分别对未加权 χ 施加
[固定点芯孔内禀卫星核](../satellites/protocol.md)，32 极点、0.01 eV。
FEFF10 加核仅是共同后处理的诊断，尚未证明与其固有自能、芯孔及干涉项自洽。

| 能零 | 预测 | R 越低越好 | r 越高越好 | A |
|---|---|---|---|---|
| 8977.580 eV | atomx 原始 | 0.271475 / 0.336743 | 0.896110 / 0.912662 | 1.1680 / 1.2905 |
| 导数峰 | FEFF10 原始 | 0.382178 / 0.391357 | 0.855914 / 0.882714 | 1.1939 / 1.2505 |
| | atomx 同核 | 0.137808 / 0.098712 | 0.941683 / 0.957128 | 0.7850 / 0.8725 |
| | FEFF10 同核 | 0.177772 / 0.142750 | 0.913526 / 0.936497 | 0.8028 / 0.8454 |
| 8980.009 eV | atomx 原始 | 0.113665 / 0.164258 | 0.962688 / 0.980404 | 1.1636 / 1.3164 |
| 扫描头邻点 | FEFF10 原始 | 0.152843 / 0.165491 | 0.950855 / 0.972528 | 1.1894 / 1.2756 |
| | atomx 同核 | 0.085911 / 0.032025 | 0.975456 / 0.989781 | 0.7821 / 0.8900 |
| | FEFF10 同核 | 0.079312 / 0.040848 | 0.975496 / 0.989636 | 0.7998 / 0.8624 |

按[带符号残差恒等式](../diagnostics/residuals.py)在每段分别计算振幅与方向项，
乘该段实验平方范数占比，三段和恰为全窗 ΔR（同核 atomx 减同核 FEFF10）。
方向项基于未去均值的向量夹角，包含相位和相对谱强，不能单独归因于非局域交换。

* 导数峰下，[3,5)、[5,7)、[7,9] 的贡献依次为 −0.006843、−0.012522、−0.020601。
  中段振幅项 +0.012870，方向项 −0.025391，后者足以抵消振幅差。
* 扫描头邻点下，三段依次为 −0.003509、+0.014044、−0.003937。中段两条预测均偏弱，
  A 分别为 0.6803 和 0.7417。振幅项 +0.017482 大于方向项的改善 0.003438，
  导致全窗 ΔR 转为 +0.006599。应优先核查此段损失再分配与路径干涉，
  仅凭这条扫描无法区分卫星模型、实验背景与相位误差。

## 数值核验和重放

[预测与观测归档](frozen.json)固定了 0–9 Å⁻¹ 每 0.1 的有符号 χ、两种 k²χ 目标、
实际源码及输入指纹、FF2X 分批信息。[报告](report.json)记录评分源码和各项结果。
基于 `7aaefde08262308ca00ff9dba4f15707eeb60488` 的独立源码副本，另加本目录和
[评估脚本](../../../scripts/cu_k_heldout.py)。CPU 4 单线程。沿用原电子结构和晶格，
343 K Debye 温度，重新计算 10 K 和 11 K，未另拟合热膨胀、能量偏移或振幅。

* atomx 177 位点，ℓ 上限 12，1929 通道全阶传播，2–6 段相关热修正和 60 类弯曲，
  最大求解残差 1.24×10⁻¹⁵。FEFF10 沿用已核对指纹的 8 Å SCF 电子振幅和路径表，
  逐温度经 RDINP、FF2X，以 1200 + 1159 类求和，核对索引、实际温度、S₀²=1 和原生网格。
  电子输入文件标题沿用 293 K，以 DEBYE 卡及每批输出报告的实际温度为准。
* 两个模型 11 K 与各自历史曲线的最大 |Δχ| 均为 0。10 K 对 11 K 最大 |Δχ|
  依次为 3.715×10⁻⁶ 和 3.731×10⁻⁶。上述核验覆盖低 k 卷积输入，不构成 XANES 验证。

仓库内离线检查无需 FEFF10 或 HyperXAS。脚本输出中的 `passed` 表示科学目标，
[测试](../../../tests/test_cu_k_heldout.py)将本次未通过的双能零门列为严格预期失败。

```bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
.venv/bin/python scripts/cu_k_heldout.py
.venv/bin/python -m pytest -q tests/test_cu_k_heldout.py
MPLBACKEND=Agg .venv/bin/python docs/spectra_tier2/heldout/figure.py
```

完整重建需在上述基线上加入此版评估脚本和目录。先按[完整路径重放](../exafs/README.md)
生成 `$WORK/complete/8`，准备已授权且指纹一致的 FEFF10 二进制与 HyperXAS 的
`webapp/xasnorm.py`。运行目录须与原始 FEFF10 工作区分开。重放会在临时目录写新分批，
不会改写源路径文件。新版本应先核对物理输入与谱差，其他数值库或源码版本可能改变摘要。

```bash
D=$(mktemp -d)
taskset -c 4 .venv/bin/python scripts/cu_k_satellite_predict.py "$D/live.npz" --temperatures 10 11
taskset -c 4 .venv/bin/python scripts/cu_k_heldout.py --prepare "$D/live.npz" \
    "$WORK/complete/8" "$HOME/code/feff10/bin/Seq" "$HOME/code/hyper-xas" > "$D/frozen.json"
cmp "$D/frozen.json" docs/spectra_tier2/heldout/frozen.json
```
