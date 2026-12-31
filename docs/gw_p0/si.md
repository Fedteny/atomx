# Si 的绝对振子强度、非局域速度与实验介电谱

[原 44 带分析](../gw_dyson/q.md)中约 10% 的权重差有两个来源。对同一价电子哈密顿量，独立计算的非局域双对易子把目标从裸质量参照的 100% 降到约 94.9%。把显式空态截断从 40 提高到 120 eV，恢复了约 4.4–5.0 个百分点，达到修正后目标的 **99.26%–99.33%**。未给任何谱乘拟合常数。

## 有限动量

固定金刚石 Si 两原子原胞、100 Ry、PW-LDA、Γ 中心、4 条双占据带、48³ FFT、标量模守恒赝势、ABACUS v3.11.0-beta16，重新自洽时只将 44 带改为 160 带。7³ 和 14³ 的最高带最低能为 126.42、125.99 eV。空态能量均相对价带顶。两个网格四个动量重新截至 40 eV 时，与旧算头元损失最大绝对差为 $2.07\times10^{-5}$。保留原静态和 0–40 eV 的 321 点以及 $\eta=0.01$ Ha。

令 $Q=qB$ 为笛卡尔动量，$N_v=4$，$M_L=4\pi(8/\Omega)$。由密度平移在全空间的幺正性，动能贡献 $M_L$，局域势对易。占据态固定时的非局域项给出

$$
\frac{M_*}{M_L}=1+\frac{\sum_{kv}\langle u_{kv}|V_{\rm nl}(k+Q)+V_{\rm nl}(k-Q)-2V_{\rm nl}(k)|u_{kv}\rangle}{N_kN_v|Q|^2}.
$$

这里 $k$ 也取笛卡尔坐标。[赝势振子强度讨论](https://arxiv.org/pdf/physics/9802017#page=3)说明应检查这一项。[Si 投影子](si_projector.py)限于摘要锁定的 Si.pz-vbc.UPF 和对应原胞，参照 ABACUS 的 `vnl_pw_table.cpp`。实 s 和笛卡尔 p 三重态分别用 $\sqrt{4\pi/\Omega}$ 和 $\sqrt{12\pi/\Omega}$，对 $r\beta_l j_l$ 做 Simpson 积分，D 从 Ry 转为 Ha。径向表以 0.005 bohr⁻¹ 采样至 12，按 $p^2$ 插值，在原点解析延拓 $j_1/p$。折叠相位使用 $e^{2\pi i u\cdot\tau}$。每组抽取四点含跨区折叠，20 eV 内空态的 $(E_c-E_v)\rho-[H,\rho]$ 矩阵范数在仅动能时均超过 0.027 Ha，加入非局域项后最大 $1.83\times10^{-7}$ Ha。

下表为[显式两支头元](../../src/atomx/methods/gw_moments.py)的一阶矩，均以 $M_L$ 为单位。只合并有符号能量完全相等的项。

|网格|方向|动量 bohr⁻¹|40 eV|80 eV|120 eV|双对易子|
|---|---|---:|---:|---:|---:|---:|
|7³|[100]|0.52495|0.89255|0.92885|0.94211|0.94909|
|7³|[111]|0.45462|0.89359|0.93002|0.94234|0.94905|
|7³|[100]|0.34996|0.89810|0.93002|0.94251|0.94903|
|7³|[111]|0.30308|0.89830|0.93057|0.94261|0.94902|
|14³|[100]|0.52495|0.89264|0.92907|0.94218|0.94915|
|14³|[111]|0.45462|0.89370|0.93025|0.94241|0.94912|
|14³|[100]|0.34996|0.89821|0.93023|0.94259|0.94910|
|14³|[111]|0.30308|0.89844|0.93078|0.94269|0.94908|

[头元另算](si.py)提供互易体系的尾项估计。从单支总范数 $M_L/|Q|^2$ 扣掉占据到占据及已含空态权重后剩 $w$，以 $\bar E=(M_*-M_{\rm direct})/(2w)$ 构造正负频求积点。若基底完备且遗漏跃迁均在截断以上，Jensen 不等式约束静态介电增量在 $[2w/\bar E,2w/E_{\rm cut}]$。有限平面波误差尚在，不能把求积闭合当作独立验收或把质心当作物理峰。上述表格和全矩阵均未使用求积。

7³ 另算 18 场全矩阵，$|q+G|\le1.55$ bohr⁻¹，逆介电二阶系数取 $(M_1+M_0^2)_{00}$。0–40 eV 展宽窗含投影矩的 91.64%–92.33%。大动量按 [Schülke 等式 13](https://doi.org/10.1103/PhysRevB.52.11721) 的左右两翼中心，[100] 与 [111] 从旧算 20.115、19.399 变到 20.076、19.345 eV，图示均约 19 eV。小动量网格峰维持 18.875、18.000 eV，对照[实验色散拟合](https://arxiv.org/html/2510.07612v1)的 18.193、18.100 eV。[100] 偏高仍明显。14³ 此次只做头元。

## 同窗实验光学验收

沿用[原协议与全部 46 点](../non_xas/optics.md)的室温 [Aspnes–Studna](https://doi.org/10.1103/PhysRevB.27.985) 数据、展宽和 exciting 基线。8³ 与 12³ 共核验 113 个归档输入摘要。保留 32 带，`band_optics` 返回的 $ip$ 先除以 $i$ 再相干加上 $\partial_k V_{\rm nl}$。冻结态中心差分步长 $10^{-5}$ bohr⁻¹，速度最大差低于 $4.82\times10^{-11}$ 原子单位。R 为误差平方和与实测平方和之比，末列为 $\int\omega\epsilon_2d\omega$ 相对实验值。

|网格与方法|Re R / MAE|Im R / MAE|窗内积分比|
|---|---:|---:|---:|
|8³ exciting|0.44077 / 9.509|0.40159 / 9.021|—|
|8³ 裸动量|0.43535 / 9.850|0.41794 / 9.867|1.21278|
|8³ 非局域速度|0.39246 / 9.043|0.35559 / 8.327|1.02065|
|12³ exciting|0.23207 / 6.507|0.21153 / 6.147|—|
|12³ 裸动量|0.21352 / 6.619|0.20789 / 6.341|1.15628|
|12³ 非局域速度|0.21401 / 6.166|0.19372 / 5.847|0.97265|

两网格共八项，优于对应 exciting 的数量从 3 增至 8。12³ 实部 R 相对裸动量略差。**网格变化小于 5% 的门仍失败**。另用 14³、160 带、120 eV 显式截断，窗口比 1.16298 → 0.97816，虚部 MAE 5.732 → 5.237，最强样本仍在 3.70 eV，实验为 4.20 eV。光学极限的全投影振子强度比在 7³ 与 14³ 分别为 0.98223、0.94351，非局域目标约 0.949。这里直接取独立粒子极限，有限网格积分也会过冲。未加剪刀、局域场和电子空穴核。实验属开发数据，未证明独立泛化或全面领先。

## 实测耗时

[矩形收缩](../../src/atomx/methods/gw_moments_batch.py)只将占据态散布到平移后的米勒索引上，一次矩阵乘法生成一批场与空态的顶角。[批处理](si_batch.py)沿 $k\mapsto k+q$ 置换循环加载，每点只展开一次，正反跃迁分别收缩。不可约波函数正交性在展开前检查。相同分母的复矩阵留数按 $R^\dagger R$ 累加，每批最多 1024 个分母。7³ [100] 大动量共 384,896 项，78,332 个不同分母。四个方向的全场损失与对应参考路径、全场中的单头元诊断与独立头元路径最大差合计不超过 $5.16\times10^{-14}$。

固定这个大动量的 120 eV 问题。CPU 16 单线程，不同进程，文件缓存可复用。A 为原逐项算子，B 为批处理与同分母合并。墙钟含读盘、摘要、顶角、静态和动态解及残差，排除 Python 启动、额外五点对照与序列化。共享机器 ABBA + BAAB 均值 49.76 → 9.45 s，峰值负载达 18，超过 8 的门限。另于负载 2.32–2.99 时复核一次 ABBA，实测 30.892、7.632、7.622、30.465 s。CPU 时间 30.889、7.631、7.621、30.462 s，最大 RSS 836,756 KiB。**响应阶段平均 30.68 → 7.63 s，4.02 倍**。其中顶角阶段 20.20 → 6.32 s，频率求解 10.09 → 0.92 s。

7³、14³ 单独 SCF 墙钟为 87.37、562.27 s，CPU 时间 86.95、561.35 s，峰值 488,672、1,468,004 KiB。7³ 单动量加计一次 SCF 的分段估算为 118.05 → 95.00 s，约 1.24 倍，未达到端到端十倍。14³ 头元任务有同核竞争，不据此评估速度。[归档](si.json)保留高负载试验和只合并分母的 `perf` 对照。

## 重放与版本

基于 `42093800` 新增此单元。[离线检查](si_report.py)重算实验误差、窗内积分、方向峰位与路径差，核验驱动和物理源文件摘要。早期 `matrix` 与 `perf` 前两次的 `si_matrix.py` SHA-256 为 `c8e2455742bcef41fc27b5a6c74f18147d86a4336962a4a3a0fc1f7edc9258e3`，对应现版去掉 `builder` 关键字形参并直接调用其默认值 `fq.build_screening`。最终版已重测同一 [100] 直接路径。

```sh
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
.venv/bin/python -m docs.gw_p0.si_report
.venv/bin/python -m pytest -q -rx tests/test_gw_p0_si.py
```

完整重算另需旧 [44 带输入](../gw_dyson/q.md) 所在 `old`、原 `ab8` 与 `ab12` 外部快照根目录 `legacy` 和锁定的 `ABACUS` 可执行文件。`--pack` 会写入当前工作树的 `si.json`，只在单独副本中执行。

```sh
out=$PWD/.pytest_cache/si-replay
p=$PWD/.venv/bin/python
for n in 7 14; do
  folder=$out/s$n
  mkdir -p "$folder"
  cp "$old/s$n/STRU" "$old/s$n/KPT" "$old/s$n/Si.UPF" "$folder/"
  sed 's/nbands .*/nbands          160/' "$old/s$n/INPUT" >"$folder/INPUT"
  (cd "$folder" && /usr/bin/time -v "$ABACUS" >run.log 2>stats)
  "$p" -m docs.gw_p0.si_optical "$folder" "$n" >"$out/opt$n.json"
  for tag in 100 111 100_s 111_s; do
    "$p" -m docs.gw_p0.si "$folder" "$n" "$tag" >"$out/head${n}_$tag.json"
  done
done
for n in 8 12; do
  "$p" -m docs.gw_p0.si_optical "$legacy/ab$n" "$n" >"$out/opt$n.json"
done
for tag in 100 111 100_s 111_s; do
  for mode in matrix batch; do
    "$p" -m "docs.gw_p0.si_$mode" "$out/s7" "$tag" >"$out/${mode}_$tag.json"
  done
done
for key in abba baab perf recheck; do
  order='A B B A'
  if [ "$key" = baab ]; then order='B A A B'; fi
  i=0
  for method in $order; do
    i=$((i+1))
    dest="$out/${key}_$i.json"
    if [ "$method" = A ]; then
      "$p" -m docs.gw_p0.si_matrix "$out/s7" 100 --direct >"$dest"
    elif [ "$key" = perf ]; then
      "$p" -m docs.gw_p0.si_matrix "$out/s7" 100 >"$dest"
    else
      "$p" -m docs.gw_p0.si_batch "$out/s7" 100 >"$dest"
    fi
  done
done
"$p" -m docs.gw_p0.si_report --pack "$out" "$ABACUS"
```
