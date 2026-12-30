# Cu K 全阶传播的复对称直接求解对照

[事前约定](goal.txt) · [初测日志](timings.txt) · [重放日志](replay.txt) · [复测脚本](run.py) · [原始投影快照](snap.py)

固定 [ip16_32](../../production/ip16_32.json)、177 站点、ℓ≤12、293 K，保留全部
1929 个约化通道。在 k=3、6、9 Å⁻¹ 三点用原始完整投影生成矩阵。
时间只覆盖 k=6 Å⁻¹ 的单右端稠密 LAPACK 求解。每种方法先预热一次，
依次 A/B、B/A、A/B、B/A。每次都在计时前复制为可覆盖的 Fortran 布局，
不把矩阵生成、复制或校验计入耗时。

在复球谐基底，R 将 (ℓ,m) 换成 (ℓ,−m)，乘以 (−1)ᵐ。
互易性使 RU 为复对称矩阵。用原 D₄ₕ 展开矩阵 Q 构造 G=QᵀRQ/16，
转置不取共轭。Q 各代表元的系数为 1。G 每行仅一个非零元，852 行交换位置。
逐站逐 ℓ 的 b=√t 与 G 对易。将原约化方程
A x=f，A=I−b Uᵣ b 的两边左乘 G，得 S x=s，S=G A，s=G f。
两方法分别以通用复数 LU 和复对称主元分解求解同一 S。
后者只读上三角，使用 `zsysv_lwork` 查询的 123456 个复工作元素。
绝不将 S 当作厄米矩阵。

|测量|A，zgesv 中位数 / s|B，zsysv 中位数 / s|逐对 A/B 的中位数|
|---|---:|---:|---:|
|初测|0.16164|0.10032|1.611×|
|整理脚本后复测|0.16331|0.10091|1.616×|

AMD Ryzen 9 9950X3D，逻辑核 24 单线程，Python 3.10.21，NumPy 2.2.6，
SciPy 1.15.3。两次计时最大一分钟负载 4.16，每对 CPU 时间与墙钟比均大于
0.999。三点中 ‖S−Sᵀ‖/‖S‖ 最大 5.135×10⁻¹⁶，复对称解代回**原始 A**
的 ‖A y−f‖/max(1,‖f‖) 最大 3.149×10⁻¹⁶。原始 A 的通用解 x 与 y
经出射端收缩后的复振幅最大差 7.509×10⁻¹⁷，乘中心单位相位再取实部的
χ 误差不超过此值。这里未计项目主线的三角投影收益或开销，不能外推整谱加速。

## 重放

从仓库根目录运行。使用本目录中的原始传播快照和仓库的输入读取、角函数、
德拜例程，无需外部谱文件或 /tmp 下的准备工作。[初测输入指纹](inputs.sha256)
对应测量时的源码。后续若修改驱动，须先确认电子输入和角函数约定不变。

```bash
D=docs/spectra_tier2/reciprocal/solver
(cd "$D" && sha256sum -c SHA256SUMS)
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 NUMBA_CACHE_DIR="$(mktemp -d)"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
taskset -c 24 .venv/bin/python -u "$D/run.py"
```

脚本整理了函数、输入校验和计时负载门。初测按日志手工核对负载，
重放脚本仅在四对均过门时输出速度比。[反向补丁](original.patch)
可在临时目录还原初测脚本，已验证字节一致。

```bash
out="$(mktemp -d)"
patch --batch --fuzz=0 -o "$out/run.py" "$D/run.py" < "$D/original.patch"
echo "ee3ecb354ae537fbd8d3e10b9fa0a7b13b9f2cfac64c20800ca0a48cfaa3bed6  $out/run.py" | sha256sum -c -
cp "$D/snap.py" "$out/"
taskset -c 24 .venv/bin/python -u "$out/run.py"
```
