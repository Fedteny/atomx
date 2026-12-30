# Ni²⁺ L₂,₃ 同参 XAS 与 KH-RIXS 基准

下文保留首次独立实算的协议、结果和指纹。当前入口在同一协议上使用
[`prepare_core_kh` 和分块求和](batched.md)，该页另列复测、旧版重建及配对计时。

## 运行前约定

检验不同实现能否由同一组标量参数独立构造哈密顿量及跃迁算符，
并在**不调能零、不缩放谱强、不重排曲线**的条件下给出同一吸收谱与二维散射谱。
采用[冻结算例](case.json)，全部能量单位为 eV。孤立 3d⁸ 离子、立方晶场，
2p⁶3d⁸ 初末态 45 维，2p⁵3d⁹ 中间态 60 维。保留全部态、两壳 SOC、
完整 dd 和 pd Slater 积分。pp 设零。两个电子数组态均保留 pd 相互作用，
不扣满芯平均场。3d 轨道重心为零，2p 为 −830。此为数值对照，不作绝对边能预测。

- 取基态三重态等权混合，组内能差 <10⁻⁸，第四个态超出此门。全体本征值
  逐一升序比较，两个区块最大绝对误差均 ≤10⁻⁸ eV。不比较任意简并空间内的列向量。
- 球张量 C¹ 径向积分取 1，y=i(T₋₁+T₊₁)/√2，z=T₀。取 L=(z+iy)/√2、
  R=(z−iy)/√2，字母顺序入射、出射。发射使用厄米共轭。测 z 入射 XAS 及
  zz、zy、LL、LR 四个 RIXS 通道，后两者检验相干干涉。保留弹性峰。
  EDRIXS 偶极算符使用 Clebsch–Gordan 系数，转成 C¹ 时每个跃迁振幅乘
  √(2/5)，即 √(3/5) ⟨1 0,1 0|2 0⟩。禁止从结果反推比例。
- 入射 830–880，每 0.25 一点。能损 −0.5–8，每 0.05 一点。芯孔半高半宽 0.30，
  末态半高半宽 0.15，单位面积 Lorentz 线型。XAS 与各 RIXS 通道分别要求
  相对二范数误差 ≤10⁻⁷，最大绝对误差除以参考峰值 ≤10⁻⁷。各维度与轴固定，
  全部强度有限非负，LL 与 LR 差的范数应超过 LL 范数的 1%，以拒绝失去偏振信息的结果。
  以 atomx 为数值比较的分母。任一门失败先排查约定，保留失败记录，不调参。
- 一张四通道图 201×171×4 个 float64，约 1.05 MiB。单个稠密 105×105 复矩阵
  约 0.17 MiB。初版 atomx 每个入射点每个偏振分别调已有精确 KH，共 804 次双区块
  对角化。预估 Python 进程含依赖 <1 GiB，单线程。机器可用内存约 94 GiB。
- 三个目标引擎分别计入状态。只有实际运行并全部过门才算三方通过。没有安装或授权
  的软件保留输入和缺口。不把同一求解器派生的复算当作独立第三方通过。

## 运行结果

**atomx 与 EDRIXS 通过。Quanty 未运行，三方验收仍未完成。**
两块本征值最大绝对差分别为 4.55×10⁻¹² 和 6.37×10⁻¹² eV。
atomx 的第一激发能为 1.04749023 eV，离散网格上 XAS 最大值在 848.00 eV。
这个峰位随所选芯能级改变。此例没有晶格、浴场、电荷转移或实验数据，
不足以评价对 NiO 实验的准确度。

|通道|相对二范数差|最大点差 / 参考峰值|
|---|---:|---:|
|z-XAS|1.394×10⁻¹¹|1.507×10⁻¹¹|
|zz|1.914×10⁻¹¹|2.064×10⁻¹¹|
|zy|2.604×10⁻¹¹|4.563×10⁻¹¹|
|LL|1.032×10⁻¹¹|9.714×10⁻¹²|
|LR|1.641×10⁻¹¹|2.407×10⁻¹¹|

[入口](../../../scripts/tier2_rixs.py)在首次实算时调用
[core_spectra](../../../src/atomx/embedding/core_spectra.py) 的零浴场
`build_core_sector_mb`、`xas_sticks_blocked` 和
`xes_sticks_blocked(closure=False)`，后者保留逐中间态的 KH 分母。
此处两种 blocked 接口均返回**强度**，只卷积一次，禁止再平方。
基态三重态 z 吸收棒强度之和为 4/15。dd 沿用[多重态测试](../../../tests/test_charge_transfer_multiplet.py)
中的一组数值，pd 和 SOC 沿用本地 P0 基准，数值见[冻结输入](case.json)。
各引擎独立生成矩阵。共同条件仅包括模型、能量、算符与测量约定。

EDRIXS 采用 [0.2.0 官方发行包](https://pypi.org/project/edrixs/0.2.0/)
里的纯 Python 单价壳单芯壳接口 `ed_1v1c_py`、`xas_1v1c_py`、
`rixs_1v1c_py`，不加载编译后端。这三个入口在该版已标为弃用，故固定版本。
散射角参数 thin、thout、phi 全为 0，对应上述横向基底。仅对最低三态
传入 300 K 的 Boltzmann 权重以避免除以零，同能极限为等权，未布居其他态。
数值劈裂仍可带来浮点差异。算法背景见 [Wang 等](https://doi.org/10.1016/j.cpc.2019.04.018)。

[Quanty 输入](ni2.Quanty)由原生[算符和对角化](../../../scripts/tier2_rixs_quanty.lua)
及[显式 KH 求和](../../../scripts/tier2_rixs_kh.lua)组成。算符约定参考
Maurits W. Haverkort 的 [NiO 晶场示例](https://www.quanty.org/documentation/tutorials/nio_crystal_field/rixs_l23m45)
和 [Eigensystem 接口](https://www.quanty.org/documentation/language_reference/functions/eigensystem)，
本例重写了双组态能量、全谱导出与逐态求和。[网站许可](https://www.quanty.org/copyright)
说明归属要求，[程序下载](https://www.quanty.org/download)要求注册和登录。
本机未发现可执行文件，未分发程序，也未对其原生算符或对角化作通过声明。
独立用 texlua 解析生成文件，另用 EDRIXS 的本征态跃迁矩阵替代原生前端，测试
Lua 的 KH 求和及文件读回，最高相对二范数误差 2.38×10⁻¹¹。
这项测试仍共用 EDRIXS 的 ED 结果。

## 重放

[原始报告](report.json)记录首次比较、环境和源指纹。以下命令运行当前批量版，
对应[复测报告](batched_live.json)。脚本在新目录生成 `spectra.npz`，
包含 `incident`、`loss`、`channels`，以及每个实跑引擎前缀下的
`initial`、`intermediate`、`xas`、`rixs`。RIXS 轴依次为入射能、能损和通道。
从 PyPI 取得 `edrixs-0.2.0-cp311-cp311-manylinux2014_x86_64.whl`，
令环境变量 `EDRIXS_WHEEL` 指向该文件。驱动核对发行 SHA-256 并通过 zipimport
只读其中的 Python 模块，本次使用仓库 Python 3.10.21、NumPy、SciPy、Numba、
SymPy 和 Matplotlib。已在兼容环境安装 EDRIXS 0.2.0 时可省去 wheel 参数。

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
export MPLCONFIGDIR="$(mktemp -d)"
d="$(mktemp -d)"
.venv/bin/python scripts/tier2_rixs.py "$d/check" --edrixs-wheel "$EDRIXS_WHEEL" --lua "$(command -v texlua)"
.venv/bin/python -m pytest -q tests/test_tier2_rixs.py
```

可省去 `--lua` 跳过普通 Lua 复算。具备授权版本时，在新目录运行同一命令并加
`--quanty /path/to/Quanty`，仅在报告中 `three_engine_pass=true` 时视作三方通过。
[测试](../../../tests/test_tier2_rixs.py)另在两处入射能直接解复线性方程，
检查所有偏振、吸收与散射结果，以及对任意缩放、能零错位和偏振丢失的拒判。
本次四项通过，包含设置 `EDRIXS_WHEEL` 后的实跑测试和三条弃用提示。
