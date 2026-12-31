# 固定物理的中性场与双虚态优化

## 事先约定

基线 d1e0ec1a 的 [六元素 24 态](../nist_next/speed.md)，上一轮受控 47.265 s，均为空的进程内物理缓存。先导 cProfile 中 Kr 的 23.20 s 中性计算有 11.82 s 在 SCF，6.93 s 在双虚态。拟在固定 75 bohr、11 阶的同一核和闭壳层状态，先以较少的样条自洽，再将两分量投影到最终空间，仅作启动猜测。不能用投影能量代替最终收敛，不能使用此前保存的轨道。另一条改动是按角允许块共用 Slater 表的单边变换，激发与交换干涉后按无序虚态累加，不做能量剪枝。先在 Ne 和 Kr 核验，再验全六元素及四核端到端。预估每工作进程 2 GiB，四个单线程进程固定在 CPU 16–19。若不收敛或无加速，保留失败并停止推广。每个矩阵最大为 400 阶，按 κ 和多极流式计算。

- 每次重算中性 200 样条全正支，ℓ≤11，物理占据和列数不变。三孔 120 样条。原始 SCF 残差 ≤10⁻⁹ Ha、未阻尼更新 ≤10⁻⁸、正交门 10⁻⁷ 不变。每个态的各分量与冻结档案绝对差小于 10⁻⁸ Ha，光子能、重心和间隔小于 10⁻⁶ eV，主值、开放通道数、宽度和球平均减项分别核对。若初猜改变浮点路径，要在同一细网格按标签进行轨道 S 度量复核，不能假定两个解的指纹相同。
- 先导单核测量用 Kr，对照 A、B 两条路径分别计中性及双虚态阶段。整套从新进程启动、空物理缓存到实验评分及输出，ABBA 四次，Numba 编译缓存已预热，一分钟负载每次首尾均 <8 才报受控收益。报告真实耗时与未过门，不以核心函数倍数外推。

## 实测结论

**四核从 47.160 降至 35.735 秒，1.320 倍，节约 24.2% 的墙时。** 本轮 A 已经启用上轮的孔态交换复用。比较对象为同机实跑的 A，不串乘不同轮次的倍数。A、B 都从零求解 Ne、Mg、Ar、Ca、Zn、Kr 的中性场与 K、L₂、L₃ 共 24 态。最终计分排除 Ne 混峰，其余十条 Kα 的等权 MAE 为 0.39120444 eV，最大 1.05192342 eV，间隔 MAE 为 0.04750133 eV。对应 SRD 128 Theory 分别为 0.40030、0.73900、0.12780 eV。此面板是开发集，未超过全部三项门。未计入本轮独立研究的静态响应、多根发射或 Kβ。详见[实算档案](fast.json)。

|时间，秒|A₁|B₁|B₂|A₂|A 均值 / B 均值|
|---|---:|---:|---:|---:|---:|
|外部墙时，启动到退出|47.33|35.80|35.67|46.99|1.320|
|CPU 用户态与系统态之和|176.23|136.89|132.63|174.85|1.303|
|中性场 SCF，各元素工作时间和|55.148|27.770|27.314|54.738|1.995|
|全部自能，各元素工作时间和|49.132|36.251|35.755|48.964|1.362|
|另测 Kr 双虚态，单核同一组轨道|6.859|4.328|4.338|6.769|1.572|

整程包含数据读取、进程池、求解、评分和文件写入。正反配对 1.322 和 1.317 倍，首尾一分钟负载在 4.40–5.37，单进程峰值最多 1,561,224 KiB。另测的 Kr 在首尾负载 6.38、4.83 下共享虚态和卷积缓存，内部四段不含建场。先导 B 墙时 38.45 秒，负载从 13.45 降至 9.78，未纳入配对。阶段时间存在并行重叠，不可相加当作墙时。两对重复不足以给出跨机器置信区间。

18 个弛豫孔本轮未动，B 两轮各耗工作时间和 71.07 及 74.25 秒。即便消去全部中性与收缩成本，这些孔按现有实现均分四核也要约 18 秒。因此仅改中性场与双虚态不足以达到同一基线的 4.716 秒目标。据下面的拆分，下一步优先查孔态 DF 的交换和迭代，检查跨孔可共用的角结构和只依赖网格的径向因子。逐孔旋量、交换密度和开通道相位必须保留各自的物理身份。

## 算法和核验

- [分量投影](../../src/atomx/numerics/bspline/radial_seed.py)在目标求积点重建两个分量，去掉原点一个及外界两个样条，用加权最小二乘投影，并在每个 κ 内按原序 Cholesky 正交化。早期原型误以为所有网格大小分量的阶数差一，遇主任务同阶 11/11 时拒绝运行。现显式检验两种基组的阶数和填充。主任务始终使用同阶网格。[驱动](seed.py)每次重算 80 样条初猜，随后使用快照交换复用，在 200 样条上迭代至原门。细网格步数按上述元素顺序由 22、18、19、15、38、18 变成 2、2、3、3、3、3，表中 SCF 时间已含粗网格工作。
- [收缩](../../src/atomx/methods/compact_poles.py)在每个多极阶将四块 Dirac 径向矩阵合并，固定一条虚腿，先算一次左乘，再与另一腿允许的所有 κ 块相乘。按有序表取出正向和反向含符号振幅，先干涉后平方。对同 κ 的虚态全方阵乘半，同时处理对角和两次出现的非对角。两个占据标签交换后的总贡献相同，先恢复未平均总量，再按外腿简并度分别平均。2h1p 项用混合密度的多极直接势代替交换矩阵展开，保留原有开放通道、离散束缚态、主值和闭通道球形减项。
- [独立轨道比较](fast.py)中六个中性基态的总能最大差 1.82×10⁻¹² Ha，占据轨道最大能差 7.85×10⁻¹⁰ Ha，最大原生重叠度量距离 8.54×10⁻¹¹。全正支各块列数在重算时逐项核对。全部 18 个孔旋量与[采用同一交换收缩顺序的旧档](../nist_next/speed.json)逐字节一致。更早的 QED 档案使用另一收缩顺序，核对各物理分量，不能拿浮点指纹代替。自能各分量最大漂移 3.76×10⁻¹⁰ Ha。四次相对归档的光子、重心和间隔最大漂移 4.66×10⁻¹⁰ eV。
- [测试](../../tests/test_nist_response_fast.py)对一般带符号小分量、不同 κ 与不等列数检查逐项表和占据交换，用实算 Ne 的全正支小角空间检验 K 孔的 13 个开放通道与两组 2p 孔的零开放通道。重放拒绝指纹、评分、负载或通道漂移。未改变默认求解器和旧档生成脚本。

## 复算

[重放程序](timing.py)无参数时只读本轮档案。重算使用仓库根目录、同软件环境和空闲的四个逻辑核。先独立重算轨道比较和预热编译缓存。待一分钟负载低于门限后运行第二段，生成新的原始记录和汇总。计时阶段不能复用第一段的轨道。

```bash
export PYTHONPATH=src:. OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1
v=.venv/bin/python
d=$(mktemp -d)
mkdir "$d/measured"
for n in Ne Mg Ar Ca Zn Kr; do
  taskset -c 16 "$v" docs/nist_response/fast.py "$n" "$d/$n.json" || exit 1
done
```

```bash
for job in pairs a1-prior b1-compact b2-compact a2-prior; do
  f="$d/measured/$job"
  /usr/bin/time -f '%e %U %S %M' -o "$f.time" taskset -c 16-19 "$v" docs/nist_response/fast.py "${job#*-}" "$f.json" || exit 1
done
"$v" docs/nist_response/timing.py --input "$d" --output "$d/fast.json"
"$v" docs/nist_response/timing.py
```

## 追加检查 · 不能直接把中性场加速迁移到孔态

另起四个进程，各自单线程，固定 CPU 16–19。按 [speed.vacancy](../nist_next/speed.py) 的调用边界用 `perf_counter` 拆开每个任务。首段从构造母态到 `ke._state` 返回，含 DF、求解器内的静态修正和状态检查。第二段是 `breit.operators`，第三段为 `radiative_terms`。下表依次相加各元素三个孔的工作时间，单位为秒。每行末列只把方法替换成 [seed.solve](seed.py) 的 80→120 样条实现，不计入主结果。

|元素|原孔态求解和核验|磁作用及反冲|辐射后处理|投影后孔态求解和核验|
|---|---:|---:|---:|---:|
|Ne|3.222|0.107|0.475|3.961|
|Mg|3.953|0.169|0.424|4.923|
|Ar|9.343|0.346|0.559|10.073|
|Ca|7.640|0.445|0.489|9.977|
|Zn|19.555|0.928|0.674|21.109|
|Kr|19.476|1.569|0.718|22.494|
|总和|63.187|3.564|3.339|72.536|

首段占原三段合计的 90.15%。投影后 18 个孔的细网格均收敛于三步，但种子阶段合计已花 54.557 秒。用同一 `verify_vacancy` 核对各物理项，原解最大漂移 1.73×10⁻¹⁰ Ha，投影后 Kr L₂ 达 9.21×10⁻⁹ Ha，接近分项门。原路径还逐一复核 18 个旋量摘要。首尾负载为原解 3.39、3.75，投影 2.48、3.50。单次观察未见收益，停止推广，没有把这组试算计作受控配对。

可在前述单线程环境中按以下方式复核，分别以参数 `0` 和 `1` 执行。使用 Linux 的 fork 进程池，先将代码存为工作目录外的脚本。

```python
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter
import sys
from docs.nist_next import speed
from docs.nist_response import seed, timing
from docs.nist_p0.compare import read

project = bool(int(sys.argv[1]))
saved = read(timing.VACANCIES)[-1]["runs"][1]["result"]["stats"]
ref = read(speed.qed.HERE / "qed.json")["cases"]
mag = read(speed.qed.HERE / "breit.json")["cases"]


def probe(task):
    n, h = task
    z, m, c = speed.xes.PANEL[n]

    class Projection:
        def solve(self, *args, **kwargs):
            return seed.solve(n, h)[0]

    method = Projection() if project else speed.Method(m)
    t = perf_counter()
    r, d = speed.ke._state(z, speed.ke._parent(z, c), h, method, 120)
    a = perf_counter()
    op = speed.breit.operators(r, h, m * speed.breit.U_ME)
    b = perf_counter()
    d.update(speed.radiative_terms(r))
    end = perf_counter()
    d["spinor_sha256"] = speed.breit.spinor_hash(r.orbitals_by_subshell())
    if not project:
        assert d["spinor_sha256"] == saved[n]["holes"][h]["spinor_sha256"]
    _, err = speed.verify_vacancy(h, d, op, ref[n]["120"][h], mag[n]["120"]["states"][h])
    return n, h, a - t, b - a, end - b, err


if __name__ == "__main__":
    tasks = [(n, h) for n in reversed(speed.xes.PANEL) for h in speed.breit.HOLES]
    with ProcessPoolExecutor(4) as pool:
        print(list(pool.map(probe, tasks)))
```
