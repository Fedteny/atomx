# Cu K 逐温传播、实验差距与 Ne 参考态

**同一台机器、同一套物理输入、同一四进程入口下，十温完整预测由 52.15 s 降至 30.00 s。** 双温和十温的 CPU 时间也下降。弯折阶段超过十倍，Cu K 整链尚未达到十倍。未改变默认解法、实验能零或物理参数。

[配对计时](results.json) · [全阶传播](solve.md) · [弯折分解](bend.md) · [实验分窗](foil.md) · [有限芯孔](hole.md) · [Ne DF 与 MBPT2](df.md)

## 验收与代价

基线 `49d78939b6f1f224abfad9b24306205a8589246b` 包含[上轮的 MBPT、RPA、CI 及 Cu 优化](../p0_routes/README.md)。本轮仅三份生产文件有变动，分别是[互易求解](../../src/atomx/scattering/reciprocal.py)、[弯折](../../scripts/cu_k_bending.py)及[排程](../../scripts/cu_k_satellite_predict.py)。基线和候选的哈希均在配对记录中。按[预设规则](solve.md)测量，各行两对 A₁ B₁ B₂ A₂，墙钟和 CPU 列取各自中位数。提速为配对比中位数。阶段与完整入口的提速不可相乘。

|任务|墙钟 s，A → B|CPU s，A → B|配对提速|中位数|
|---|---:|---:|---:|---:|
|四核 11、293 K|13.078 → 9.441|51.796 → 36.624|1.394、1.377|1.385×|
|四核 11 至 293 K 十温|52.155 → 29.996|194.482 → 116.494|1.691、1.788|1.739×|
|仅弯折阶段，单核双温|2.656 → 0.081|见[逐次记录](bend.json)|见[验证](bend.md)|32.797×|

- Ryzen 9 9950X3D，Python 3.10.21，NumPy 2.2.6，SciPy 1.15.3，Numba 0.65.0。四核用 CPU 8–11，BLAS、Numba 各一线程。父进程预热首个 k，计时从重新读取紧凑电子表到压缩 NPZ 写完，包括四个子进程启动、角表准备、全部 91 点逐温求解、198596 条闭路、弯折及损失卷积。上游晶体自洽场、生成相移、首次 JIT 和事后实验评分均不计时。完整入口起止一分钟负载最高 6.26，CPU 秒/墙钟最低 3.72。每组仅两对。
- 内存增加。按父进程峰值加四倍最大子进程峰值，双温从 2087 升至 2458 MiB，十温从 2103 升至 3019 MiB。此保守估计含预热，各进程的峰值可能出现在不同时刻。预算为 6144 MiB。
- 双温和十温相对上轮的卷积前、后最大绝对差分别小于 2.43×10⁻¹⁶、1.64×10⁻¹⁶。原始复双精度方程的残差逐点相同，十温 910 次最大为 9.993×10⁻¹⁴ 以内，全程无回退。相对更早的[冻结双精度结果](live.json)卷积前、后分别在 8.84×10⁻¹⁴、1.76×10⁻¹⁴ 以内。每个温度保持 177 个位点、ℓ≤12、1929 个对称通道及完整传播。
- Ne 从零构建 Dirac–Fock 参考态至 MBPT2 的精确交换复用只得 1.065×，未过 1.2× 门。逐靶更新中只有 192/768 次源密度完全相同。另一个按轨道收缩的候选未通过驻定性差值门。保留现行生产算法和可重放的反例。

## 和实验相比

[17 项实测重评分](scores.json)包括十温、一个冷却差以及三条独立扫描的两个能零口径，彼此有关联。两窗六指标与冻结结果相比最大差 3.56×10⁻¹⁴ 以内。相对施加相同内禀核的 FEFF10，3–9 Å⁻¹ 的 R 较低 8/17，7–9 Å⁻¹ 较低 17/17。293 K 全窗 Atomx 为 0.082404，同核 FEFF10 为 0.064201，[原生 FEFF10](../spectra_tier2/README.md)为 0.15278。这次优化没有改变整谱的实验精度。

分段后，100–293 K 的八个全窗劣势都来自 3≤k<7 Å⁻¹。中段在 11 K 已有差距。十温全部 45 对温差中，Atomx 的全窗残差平方较小 43 对，高 k 较小 45 对。温差之间有相关性。固定 11 K 时，293 K 全窗的温变误差平方差为负，交叉差为正，后者使全窗排序反转。参考温度会改变分解，无法据此认定微观原因。

另以相同中性晶体势的 1s 大、小分量重算内禀损失权重，两边应用同一有限孔核。293 K 中段双方预测合计移动实测范数的 0.03943%，追平至少需 5.18638%。八温中段均未追平，保留点孔核。这个反例限于光学模型中的 1s 形状。下一项物理检验应区分有限动量屏蔽、内外禀干涉和非局域交换，保持原有中段、高 k、温差与跨光源检验。

## 重放

在本次提交的干净根目录执行，Linux CPU 编号按上述硬件。两份代码使用同一虚拟环境。绘制或复验全部实验仍需[本地原始输入](../cu_k_solid/README.md)。有限孔量级的独立复验可只用[仓库小表](hole.md)。不在输出目录放入实验参考数据。

```bash
set -e
export PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
V=$PWD/.venv/bin/python
D=$PWD/docs/p0_next
O=$(mktemp -d)
mkdir "$O/base"
git archive 49d78939b6f1f224abfad9b24306205a8589246b src scripts docs/p0_routes docs/spectra_tier2 | tar -x -C "$O/base"
(cd "$O/base" && taskset -c 8 "$V" "$D/solve.py" "$O/complex.npy" --base)
taskset -c 8 "$V" "$D/solve.py" "$O/complex.npy"
taskset -c 8-11 "$V" "$D/paired.py" "$O/ab" --base "$O/base"
taskset -c 8-11 "$V" -W error::RuntimeWarning scripts/cu_k_satellite_predict.py "$O/extra.npz" --workers 4 --refine --executor process --temperatures 10 11
"$V" docs/spectra_tier2/satellites/verify.py "$O/ab/ten-B1.npz" "$O/live.json"
"$V" docs/spectra_tier2/kgrid/score.py "$O/ab/ten-B1.npz" "$O/extra.npz" "$O/scores.json"
taskset -c 6 "$V" "$D/foil.py" | cmp - "$D/foil.json"
taskset -c 6 "$V" "$D/hole.py" | cmp - "$D/hole.json"
```

核对 `results.json` 各组 `guarded` 和 `passed`。跨平台应按各分支的数值门判断，文件逐字节比较用于本机重放。若共享编译缓存报错，切到独立空的 `NUMBA_CACHE_DIR` 重测正确性。计时需分别预热相同工作量。

### 文档与经验

同步更新[性能选型](../PERFORMANCE_PLAN.md)、[能力边界](../ARCHITECTURE_CAPABILITIES.md)和[光谱进度](../spectra_tier2/README.md)。原互易方程、接口和回退行为未变。已有报告保留其源码与历史实测。沿用[已有经验](../AGENT_INSIGHTS.md)的相位、逐腿阻尼和独立误差检查。跨温度可以共享角投影，残差和分解仍按当前矩阵验收。强相消时不能将两次三角乘法扣对角直接当成原序残差。该限制已落入局部测试，无新增通用规则。
