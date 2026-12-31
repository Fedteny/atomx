# P0 完整数值入口验收

对照提交为 `6a5a5b3e1c0f363e79755b6673bcbe1a3efa9526`。先剖析耗时最多的步骤，再消除重复运算。各条入口的提速目标均为十倍。保留默认容差、通道顺序与物理输入。用 [Ne MBPT2](mbpt.py)、[Ne RPA](rpa.py)、[C I CI](ci.py) 的 `prepare` 固定上游输入。方法计时覆盖 `call` 从读入准备好的参考态或轨道到返回完整结果的全部步骤。分别核验占据对、完整响应及强度和各对称块的全部根。数值和标识验收使用三个脚本预设的容差，id_ 前缀逐项相等。独立验收 [Cu K](cu.md) 以完整波数网格向前预测再评分。

原子三项各按 A₁ B₁ B₂ A₂ 用新进程切换原版和候选源码。固定一个物理核、单线程 BLAS 和 Numba、进程预算 2 GiB。计单次调用，先完成一次同物理预热，单列准备和首次调用。启动、导入、输出核对不计时。起止一分钟负载 ≤8，CPU 秒/墙钟 ≥0.85，两对均快且配对墙钟比中位数 ≥1.2 才认可。负载门未过只取正确性，空闲后复测一次。失配时停止并保留证据。

为区分计算内核和使用者实际耗时，预热与正式测量各从头准备一次，另报包含 DF、虚态或组态准备到完整输出的暖态端到端耗时。CI 同时测定更大的 O I 全谱作为第二规模。时间区间相邻，完整调用计入两段。以同一对的总墙钟逐对相除，不将方法倍数直接用于整条链。

增加 Na⁺ 的独立矩阵自能对照，使用 [原分支约定](mbpt.md)，同样计时。不将它计入 Ne MBPT2。

## 额外 Ne I 谱线检验

在取得上述联合基准之后，另加独立的事后诊断。先固定 NIST ASD 5.12 [Ne I 能级表](../../benchmarks/nist_asd/levels/asd.010000#L193-L199)中基态到最前两条 J=1 奇宇称 2p⁵3s 能级的相对能量 134459.2871、135888.7173 cm⁻¹。按升序取 G4 的前两个正极点，核查两根的非零 E1 强度、次序以及相应 2p₃/₂、2p₁/₂ 空穴到 s₁/₂ 粒子的 X²−Y² 总权重是否各超过 0.5。未通过的根只报排序误差，不调换、不改能零。盒中虚轨道编号不代表主量子数，该门也不能独立认定 3s。原版、候选沿用 G4 数值门，两边分类须一致。只报告误差和变化，不用该对照选择算法。

## 首调成本

日常编译缓存可能只命中一侧。另以 Ne MBPT2、Ne RPA、C I 各做独立空 Numba 缓存的 A₁ B₁ B₂ A₂，对应三个独立 CPU。每次新解释器和独立缓存，在上述 first 的 total_s 上应用相同的负载、CPU 和数值门。若首调退化，明确把新路径的收益限于复用场景。该诊断计入调用中触发的编译，排除 Python 进程启动和公共库导入。

## 结果与可用范围

[总览](../PERFORMANCE_PLAN.md) · [原子 ABBA 原始记录](results.json) · [空缓存](cold.json) · [Cu K 整链](cu_times.json) · [逐项实验指标](scores.json)

机器为 Ryzen 9 9950X3D，Python 3.10.21，NumPy 2.2.6，SciPy 1.15.3，Numba 0.65.0。每列墙钟取两次中位数，倍数取两次配对比的中位数。原子暖态最大负载 5.54 以内。此处整链包括重新构造原子参考和态空间，没有沿用上次求得的场或数值积分。编译内核和按纯角标签绑定的查找表可复用。峰值为进程峰值，包含第一次调用和编译时的分配。

|单核任务|方法 ms，A → B|方法倍数|端到端 ms，A → B|端到端两对|峰值 MiB，A → B|
|---|---:|---:|---:|---:|---:|
|[Ne MBPT2](mbpt.md)|1822.5 → 73.8|24.70×|2211.8 → 462.5|4.79、4.77|307 → 380|
|[Ne RPA](rpa.md)|1006.8 → 14.3|70.23×|1091.2 → 96.7|11.23、11.34|246 → 255|
|[C I CI](ci.md)|257.1 → 20.7|12.43×|275.7 → 41.2|6.73、6.63|261 → 282|
|[O I CI](ci.md)|1956.4 → 101.5|19.28×|2011.7 → 136.3|14.25、15.28|284 → 283|
|[Na⁺ 矩阵自能](mbpt.md)|116.8 → 74.4|1.57×|320.4 → 265.1|1.13、1.29|242 → 267|

- 全流程过十倍的是 Ne RPA 和 O I CI。Ne MBPT2 新方法用时仅占总耗时约 16%，继续优化同一收缩的回报有限。Na⁺ 的整链中位 1.21× 刚过 1.2 判据。修复旧径向适配接口前的一版为 1.16×，未通过。两次都比方法本身收益小，不能外推其整链收益。
- 各方法保持原数值门。Ne 总相关能最大变化 1.24×10⁻¹⁴ Ha，RPA 正极点 1.64×10⁻¹³ Ha 以内，91 个 E1 强度 3.39×10⁻¹³ 以内，C、O 全部 2226 个 CI 根的最大能差 4.27×10⁻¹⁴ Ha 以内。Na⁺ 极点逐项相等，Σ′ 最大差 3.26×10⁻¹⁹ 以内。完整残差、相位及有符号干涉检查见各分支。
- [空缓存对照](cold.py)整链中位数分别为 Ne MBPT2 8.31 → 7.39 s、Ne RPA 8.66 → 7.56 s、C I 9.36 → 9.45 s。三者均未达 1.2×。一次性小任务无法获得表中暖态收益，优先复用解释器和编译缓存。CI 的新路径可选，默认仍为 streamed。
- [Ne 事后观测](neon.json)的两条 E1 强度均非零。两侧对应空穴到 s 波的度量权重约 0.49778 和 0.49825，均未过 0.5。按序号与 ASD 相差 +10644 和 +12002 cm⁻¹，只是排序诊断。C I 的 ¹D₂ 偏高 1413 cm⁻¹，¹S₀ 排序候选的权重仅 0.48084，保留拒识。能级检验不等于强度谱验证。MBPT 相关能和自能缺少直接同量实验对照。
- [Cu K](cu.md)重提取十温、冷却差、APS 和独立 NSLS 箔谱，逐例比较同核 FEFF10。数值变化在原判据以内，完整能窗仍有 9 项未领先。没有借改变能零、展宽或态空间提高成绩。

## 重放

从本次发布提交导出两份干净快照。历史输入或实现变化后，先核对记录的源码、测量脚本和工作负载 SHA-256。使用 Linux、可用的 CPU 4–6 与 8–11。测量前确认负载，分别运行各命令。复算 Cu 实验还需[原始档案](../spectra_tier2/satellites/README.md)和 [NSLS 输入](../spectra_tier2/heldout/README.md)。

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
O=$(mktemp -d)
D=docs/p0_routes
mkdir "$O/base" "$O/candidate"
for arm in base candidate; do
    rev=HEAD
    if [ "$arm" = base ]; then rev=6a5a5b3e; fi
    git archive "$rev" src scripts docs/spectra_tier2/satellites/low.json docs/spectra_tier2/dispersion/ip16_32_tf.json docs/spectra_tier2/loss/poles.json | tar -x -C "$O/$arm"
done
.venv/bin/python "$D/paired.py" "$O/base" "$O/candidate" "$O/atoms"
.venv/bin/python "$D/cold.py" "$O/base" "$O/candidate" "$O/cold"
.venv/bin/python "$D/neon.py" "$O/base" "$O/candidate" "$O/neon.json"
.venv/bin/python "$D/cu.py" "$O/cu" --base "$O/base" --candidate "$O/candidate"
.venv/bin/python "$D/paths.py" "$O/base" "$O/candidate" "$O/paths"
```

[原子测量脚本](paired.py)同时检查首调与重复调用。CI 的逐项 NIST 残差和权重可按 [CI 说明](ci.md)从 `$O/atoms` 读取。Cu 两个基准均核对冻结的输入和预测源码。路径与实验分数的复算见 [Cu K 说明](cu.md)。

## 验证与文档范围

本次默认套件 480 项通过。扩展测试 281 项通过，4 项既有严格预期失败为 Ar 相关能、10 K 近表头能零的两窗目标、两种谐性温度替换的冷却差。未改容差。主集成者复核三条原子改动，RPA 贡献者另复核 Cu 调度和闭路。集成脚本和文档由集成者自审。更新[接口能力表](../ARCHITECTURE_CAPABILITIES.md)和[性能入口](../PERFORMANCE_PLAN.md)。保留旧 Cu 线程实验和原 AMBiT 对照的固定源码及历史数字。
