# Cu K 正向预测、精度和成本

[实验基线](../exafs/README.md) · [横向弯折与负结果](../bending/README.md) · [计时约定](protocol.md) · [Ni²⁺ 批量求和](../rixs/batched.md)

保留 177 位点、ℓ≤12、全部 198596 条有向闭合路径及团簇内的全阶传播。默认物理仍用线性路径长度涨落。可选横向积分仅替换最短共线族的 60 条有向贡献。比较前固定模型、k 网格和能零，S₀²=1，未拟合实验幅度或位移。

另有[内禀卫星预测入口](../satellites/README.md#重放)，从阈值重建 91 点，固定 1/3 色散和 60 条弯折。两种入口的 chi 定义不同，卫星入口的 chi 已包含弯折和内禀卷积。

## 直接预测

在仓库根目录使用现有 .venv。[正向入口](../../../scripts/tier2_cu_predict.py)可用[原紧凑相移档](ip16_32.json)或[Thomas–Fermi 档](../dispersion/ip16_32_tf.json)，不读实验谱、先前 χ 或 FEFF10 计算结果。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
D=docs/spectra_tier2/production
OUT=$(mktemp -d)
.venv/bin/python scripts/tier2_cu_predict.py "$D/ip16_32.json" "$OUT/cu.npz" --temperatures 11 293 --bending
```

当前默认采用[互易求解器](../reciprocal/README.md)，加 `--engine direct` 可复查原逐温算法。将上例的输入换为 `docs/spectra_tier2/dispersion/ip16_32_tf.json` 即可重放[新实验对照](../dispersion/README.md)。下文的原始剖析、计时与实验表均固定 3/5 色散。切换求解器不切换色散。

输出按温度与 k 排列。chi 是原六段协方差谱，delta_chi 是有符号的增量，combined 是两者之和。均为无量纲 χ。比较箔谱时乘 k²，不能把增量再加到 combined 上。不指定 --bending 则增量为零。文件另含逐阶热修正、单次与全阶传播、残差及来源。此例实际运行的[两温预测](forward.csv)和[指纹及偏差](forward.json)与先前独立路径替换的结果最大差 <7×10⁻¹⁷。

支持原 results.npz、其 ip16_32 紧凑导出以及 ip16_32_tf 紧凑档，逐文件校验 SHA-256。紧凑档取 61 点 k、传播动量、电子与芯孔消光、中心及近邻和体相三套 13 分波相移，与原始 NPZ 逐位相同。模型固定 3.615 Å 晶格和 343 K 德拜温度，11 K 与 293 K 共用电子结构。若要模拟热膨胀，必须重新生成几何与相移。

用 [Cu 全电子重放](../../cu_k_solid/replay.sh)得到本机的原始档后，可以复核紧凑档。跨编译器或上游源文件不同导致的档案身份变化需要独立校验，不能只替换摘要。

```bash
PYTHONPATH=src:. .venv/bin/python -c 'from scripts import tier2_cu_predict as p; assert p.export_json(p.bend.ARCHIVE) == p.COMPACT.read_bytes()'
```

## 从计算到实验

![Cu 箔室温和降温响应的高 k 实验对照与逐点残差变化](foil.png)

上排为[两温正向输出](forward.csv)、FEFF10 和同一实验，左侧是室温，右侧是 11 K 减 293 K。下排每根柱是该点对 ΔR（弯折减原模型）的贡献。绿色向下表示改善，橙色向上表示退步。柱高相加，左图为 −0.01976，右图为 +0.00101。室温的主要改善集中在 7.1–7.2 和 8.1–8.2 Å⁻¹，在温差谱里没有同样的收益。直接用[作图脚本](foil.py)和原实验 ZIP 重建。

|条件|原模型 R|加入弯折 R|FEFF10 R|
|---|---:|---:|---:|
|293 K，3–9 Å⁻¹|0.13509|0.12750|0.15278|
|293 K，7–9 Å⁻¹|0.30321|0.28345|0.25717|
|11 K，7–9 Å⁻¹|0.26407|0.25720|0.25544|
|11 K 减 293 K，3–9 Å⁻¹|0.24169|0.24161|0.29476|
|11 K 减 293 K，7–9 Å⁻¹|0.29356|0.29458|0.32739|
|APS 导数能零，3–9 Å⁻¹|0.40896|0.40145|0.47196|
|APS 文件能零，3–9 Å⁻¹|0.56727|0.55941|0.63949|

R 是有符号 k²χ 的残差平方和除以实验平方和，越小越好。293 K 全窗加入弯折后 r 从 0.95862 到 0.95997，R 相对原模型减少 5.62%，相对 FEFF10 减少 16.55%。十个温度的两个窗口均比原模型改善，但高 k 下 FEFF10 的 R 仍更小，温差谱的高 k 略有退步。只在共线族内积分中点的两个横向分量，保留原纵向阻尼一次。未模拟全晶体联动、势弛豫或非谐性。这些样本已经用过，不能推断跨材料或盲测表现。

### 原 3/5 色散在高 k 落后的原因

沿用[振幅与方向的对称分解](../diagnostics/README.md)，将 R 之差分成谱向量二范数差与余弦方向差的贡献。这里的方向指带符号谱向量的夹角，包含相位和相对峰高等变化，不能直接当作分波相移。下表各项独立取整。

|7–9 Å⁻¹，前者减后者|范数项|方向项|合计 ΔR|
|---|---:|---:|---:|
|293 K，弯折减原模型|−0.012825|−0.006938|−0.019762|
|293 K，弯折减 FEFF10|+0.047055|−0.020779|+0.026276|
|11 K，弯折减 FEFF10|+0.042201|−0.040442|+0.001759|
|11 K 减 293 K，弯折减原模型|+0.000754|+0.000258|+0.001012|

[分解程序](remaining.py)的[逐温结果](remaining.json)显示十温度和 APS 两种能零的单温高 k 均有相同方向的偏差。加入弯折后，方向仍优于 FEFF10，但范数过大，293 K 时计算振幅二范数为实测的 1.342 倍。对于温差谱，两项相对原模型却都变差。下一步可在固定几何下先检验内禀损失及其与光电子损失的干涉，再对照声子位移协方差。已有的电子消光和芯孔宽度不能重复施加。此分解无法唯一确定病因。

## 原逐温实现与重放

- [全阶传播](../../../src/atomx/scattering/real_space.py)对每个温度独立求解，将逐段阻尼放在立方对称投影前。仅对每行至多一个非零元的复 CSR 展开矩阵直接累加，保留相位、同位点零块和原 1929 维复稠密求解。累计待搬运行达到 512 MiB 才启用单线程编译核，这个阈值用于避免小问题首次编译。其他情形沿用分块实现。
- [闭路计算](../../../src/atomx/scattering/closed_paths.py)按完整的几何距离与散射类型分类。每条有向路径在中间顶点拆分，入射半程仅在此乘一次连接处散射矩阵，出射半程保留反向收缩顺序。最终做复双线性迹。按批次复用，不对弱项设阈值。closed_paths_temperatures 的输入只允许温度变化，按给定顺序返回独立结果。角向平移块仍限 512 MiB，半程波与振幅按 256 MiB 分批。闭路几何限四百万对，输出预算估算 512 MiB，均不代表进程峰值。
- [四段传输](../../../scripts/tier2_cu_transfer.py)在同一三进程池中计算各自的全阶传播及共享的路径阶段。[完整六段](../../../scripts/tier2_cu_six_temperatures.py)对十温只准备一次电子振幅。每温分别检查来源、逐阶和路径计数。首次复算过程中主进程还与三个工作进程同时处理短路径，最终版本把短路径任务一起放进池内。该调整不计为实测速比。
- [重放检查](verify.py)和[逐温结果](verification.json)记录实际源码。复用既有自洽 FEFF10 电子输入，重跑 7/8 Å 路径、FF2X 分批和十温度，未将漏掉 359 类的原生 8 Å 求和结果用于比较。首次重放后修正窄整数预算溢出、逐温对象内存估计和临时矩阵生命周期。[中间版本差异](interim.patch)保留首次代码。最终版本从冻结相移重算十温全阶传播，在十温中间谱写完后进程中断，核对输入后从这些文件继续计算六段路径和 FEFF10 分批求和。两次计算的 610 点谱表逐字节一致。校验程序还用交付版本重算十温完整路径，检查全阶传播、路径核和逐温输入指纹。与优化前原始归档比，610 点全阶加修正最大差 9.72×10⁻¹⁷ 以内，仅列举路径 1.81×10⁻¹⁶ 以内，评分最大差 6.67×10⁻¹⁶ 以内。独立 FEFF 曲线逐位一致。

按[原链路](../exafs/README.md#重放)在新目录顺序重建到六段结果，随后用下列命令核对。最终重放的 WORK 位于本机 /tmp/ax-prod/release，OUT 为 WORK/out。

```bash
export PYTHONPATH=src:.
D=docs/spectra_tier2/production
.venv/bin/python "$D/verify.py" "$WORK" "$A" "$OUT/check.json" --scores "$OUT/exafs"
.venv/bin/python "$D/foil.py"
```

## 原逐温求解器的性能测量

![Cu 293 K 算法用时与十温度两窗实验残差对比](performance.png)

|单线程 293 K|第一对 / s|第二对 / s|时间中位数 / s|配对速度比中位数|
|---|---:|---:|---:|---:|
|优化前|92.76|106.66|99.71|1|
|原逐温优化版|54.12|61.80|57.96|1.72×|
|原逐温优化版加 60 条弯折|57.16|66.15|61.65|1.62×|

同一物理模型节省 41.75 s，其中 8.85% 用于弯折积分和再次评分，合计仍节省 38.17% 的时间。每个独立进程自启动到核对完成的峰值驻留内存中位数从 749.0 MiB 升至 772.6 MiB，增加 3.15%。新版包含弯折，取数在十温度额外计算之前，无法分离弯折自身的峰值。

从冻结电子相移算到实验评分，包括全阶求解和闭合路径。预热编译和角积分，未计晶体自洽、光学响应、相移生成、磁盘和 FEFF10。两次附加积分的中位用时 3.70 s。在同机其他核有任务的条件下，固定逻辑核 8，AB BA 各次 CPU/墙钟 >0.99，起止一分钟平均负载均 ≤8。两对观察不能代表所有硬件和冷启动。一次额外的十温度路径计算用 12.30 s，未计逐温全阶传播。不要与[此前原型](../diagnostics/README.md)的独立计时混算。

[第一对原版](A1.json) / [新版](B1.json) · [第二对新版](B2.json) / [原版](A2.json) · [汇总](summary.json)。[配对程序](benchmark.py)在两边使用同一个计算驱动，A 载入[三个旧内核](old.patch)，B 采用逐温优化版。调用[汇总程序](summary.py)重算比值并画图。执行时还需原基线的 293 K 六段原档及本地 Cu 实验 ZIP。原档校验沿用 [ip16_32 的归档身份](../diagnostics/combined.json)。新算例和源身份不同的存档不替代历史数据。

```bash
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 NUMBA_NUM_THREADS=1
D=docs/spectra_tier2/production
A=docs/cu_k_solid/results.npz
ORIGINAL=/tmp/axt2
DEST=$(mktemp -d)
mkdir -p "$DEST/src"
cp -R src/atomx "$DEST/src/"
patch --batch --fuzz=0 -d "$DEST" -p1 < "$D/old.patch"
for name in A1 B1 B2 A2; do
    export PYTHONPATH=src:.
    if [ "${name%?}" = A ]; then export PYTHONPATH="$DEST/src:."; fi
    batch=""
    if [ "$name" = B2 ]; then batch=--batch; fi
    taskset -c 8 .venv/bin/python "$D/benchmark.py" "$A" "$ORIGINAL" "${name%?}" "$DEST/$name.json" $batch
done
export PYTHONPATH=src:.
.venv/bin/python "$D/summary.py" "$DEST"
```

### 原逐温算法的瓶颈

另用 [cProfile](profile_forward.py) 运行一次 293 K 含弯折的正向入口，包含紧凑输入和写盘，不含实验打分。三条输出与两温正向档逐点相同。[原始剖析结果](profile.json)通过负载检查。这次剖析共 57.34 s，三个阶段按同一分母计算。

|阶段|累计时间 / s|占比|
|---|---:|---:|
|热阻尼全阶传播|45.85|80.0%|
|六段内相关闭路|9.48|16.5%|
|60 条条件弯折|2.01|3.5%|

全阶传播内，构造传播矩阵 27.26 s，其中对称投影 13.11 s。61 次线性求解合计 14.96 s。全局平移块时间横跨多个阶段，不能再加到上表中。单次剖析不参与配对速度比。

后续[互易算法](../reciprocal/README.md)已按 k 逐点复用无热阻尼的平移块，再按温度施加各段的距离因子并分别投影和求解。这里 22 个代表接收站点与 177 个发射站点之间有 532 个不同的非零位移。每个 k 的复双精度平移块为 532 × 169² × 16 字节，约 232 MiB。一次缓存全部 61 点约需 13.8 GiB。现在实际只存 109 个代表位移的单点块。投影后再乘统一温度因子会混淆不同段长。

运行剖析时脚本将未使用的调用计数命名为 cc，随后仅改为 _cc 以通过静态检查，逆向替换可复原记录中的指纹。下列命令在以上环境中单独执行。

```bash
export PYTHONPATH=src:.
# 该剖析对原驱动的源码摘要有严格要求，单独恢复副本。
LEGACY=$(mktemp -d)
mkdir -p "$LEGACY/scripts" "$LEGACY/$D"
cp scripts/*.py "$LEGACY/scripts/"
cp "$D/ip16_32.json" "$LEGACY/$D/"
patch --batch --fuzz=0 -d "$LEGACY" -p1 < docs/spectra_tier2/reciprocal/original.patch
PYTHONPATH="${LEGACY}:src:." taskset -c 8 .venv/bin/python "$D/profile_forward.py" "$DEST/profile.json"
.venv/bin/python "$D/remaining.py" > "$DEST/remaining.json"
```

## 回归

默认测试 457 项通过。另跑以下 98 项，覆盖独立未分组闭路、跨 8192 类分批边界、重复站点、零温、不同分波相移、四段与六段相同部分、窄整数、正向输出、角表只读性、分块复振幅和独立 EDRIXS。EDRIXS 有三个弃用提示。另见 [Ni²⁺ 扩展回归](../rixs/batched.md)的 69 项检查。三组测试有重合，数量不相加。EDRIXS_WHEEL 使用[原协议](../rixs/README.md)中的本机 wheel。

```bash
.venv/bin/python -m pytest -q tests/test_{real_space,closed_paths,closed_paths_series,cu_k_debye,tier2_cu_shells,cu_k_bending,tier2_cu_predict,cu_k_aps,cu_k_solid,tier2_rixs,tier2_rixs_batch}.py
```
