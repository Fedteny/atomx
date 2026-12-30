# 数值架构对照协议

基线为 `ca64b1ee3bfde2611c61e179843f68cd2bcb5378`。比较同一台机器、同一环境、固定单核、BLAS 与 Numba 每进程一个线程。先做一次完整调用定位热点，若主成本不在预期环节则停止该项或重新立项。禁止截断空间、调收敛阈值、改物理通道或更换实验评分。每进程上限预算 2 GiB，若预估超限停止。

1. B 样条 Dirac–Fock。假设按源轨道收缩远区库仑矩可以绕开稠密双重带循环。固定氩和 Ni²⁺ 的 [Ar] 3d₃/₂⁴ 3d₅/₂⁴，120 样条、7 阶、限制动能平衡、非局域 HF 和原迭代顺序，tol=1e−8，orbital_tolerance=1e−7，上限 100 步。先检验原版是否收敛。四个分量块逐元素按既有卷积测试，等分量 rtol=2e−13，混合 2e−12，atol=2e−12。两版均须收敛，总能与各轨道能最大差 ≤1e−8 Ha，规范相位后每条波函数的原 S 范数差 ≤1e−7。记录迭代数与实际残差。异号源、零填充、首尾支撑和高阶矩必须覆盖。若不同求和顺序导致个别体系失败，保留失败并限制适用范围。
2. 时域 RIXS。相同入射条件和末态时间才共享传播。SFC2 平台泵浦 σ=15，τ=150，T=355，dt=0.02，501 点能量损失、两个出射偏振。复振幅最大差 ≤1e−11 × max(1, max|A|)，强度最大差 ≤3e−11 × max(1, max|S|)，三重态质心差 ≤1e−10 eV。复振幅另以独立原公式及时间相关小例验收。
3. XFEL。固定仓库 Ne 原生 1 keV 表、原传播方程和种子。Radau 固定原时间网格、容差和计数器，逐点核对全部布居和计数。MC 保持随机流、批间顺序和所有输出字段完全一致。原速率生成不在计时内。

全流程对照采用分进程 A B B A，A 为基线，B 为候选。时间包括所列公开入口，剔除导入、JIT 和预热，另外标出首次调用。报告配对墙钟之比、CPU 秒和进程峰值 RSS。若每次测量起止一分钟负载均 ≤8 且 CPU/墙钟 ≥0.85，才给受控提速倍数。两对都更快才认可该工作负载的提速。负载失败时保留结果和运算量，停止计时，待机器空闲后按同一协议重试。

补测冷启动。普通测量的首次调用可能命中本地 Numba 磁盘缓存，因此另对氩、Ni²⁺ 和 MC 每个子进程分配全新缓存目录。沿用 A B B A 和相同负载门槛，比较第一次调用的原始墙钟和 CPU 秒，独立于上面的预热结论。计入首次 JIT，排除解释器启动和模块导入。相同进程的第二次调用再按原数值门槛复核。若首调慢，按实记录，不能据此改变热态计时。

## 固定输入与复算

本轮使用 Linux、CPU 10。采用仓库的 .venv。在含基线和本次提交的完整仓库执行，候选应填入实际发布的提交。不要用含其他研究改动的目录替代干净快照。脚本检查基线 Python 源、SFC2 程序和 Ne 表指纹，报告中列出候选改动的逐文件 SHA-256。输出目录必须是新路径。

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
O=$(mktemp -d)
V=$PWD/.venv/bin/python
mkdir "$O/base" "$O/candidate"
for entry in base:ca64b1ee candidate:HEAD ; do
    git archive "${entry#*:}" src scripts/rixs_sfc2_trrixs.py tests/data/ne_native_1000eV.json | tar -x -C "$O/${entry%:*}"
done
"$V" docs/numerical_routes/paired.py "$O/base" "$O/candidate" "$O/paired" --cpu 10
```

- 氩与 Ni²⁺ 使用 `DFSolver`，点核、TFDA 初势、批量 HF、原子单位，包含实例化到完整收敛。Ni²⁺ 固定 26 电子的显式 jj 占据。两个实现均保留相同的边界、负能支判定、全部本征矢和约束。S 取自同一径向工作空间，逐轨道比较规范相位后的有符号差。
- XFEL 读 `tests/data/ne_native_1000eV.json`，初态为 Ne，光子能量 1000 eV，通量积分 10²⁰ 光子/cm²。计时从已构造的速率图或编译表开始。Radau 采用 10 fs FWHM 高斯脉冲与原默认参数。MC 取 100000 条轨迹、16 时间箱、seed=7、批上限 10000。两者的寿命模型各自独立，只比较各自的新旧实现。
- 时域 RIXS 计时为 SFC2 脚本的 `spectrum()`，一个平台脉冲的完整双偏振谱，不含模型初始化与画图。时间单位为 eV⁻¹，强度以原模型为准。在候选快照单独运行下列命令，保留三档探针宽度、半步长和 13 个延迟点的既有物理验收。

```bash
(cd "$O/candidate" && "$V" scripts/rixs_sfc2_trrixs.py)
```

每个新进程依次调用两次。第二次用于对照数值与暖态耗时。RSS 为 Linux 进程截至第二次计算结束的高水位，包含导入、首次调用与可能的编译。普通运行时两份快照的磁盘缓存可能不同。下列补测只比较新缓存中的首次调用，仍使用上方相同的 O、V 和串行环境。参考输出为主运行的 A1。

```bash
"$V" - "$O" <<'PY'
from pathlib import Path
import json, os, subprocess, sys
import numpy as np
from docs.numerical_routes.paired import HERE, compare, digest

root = Path(sys.argv[1]).resolve()
folder = root/"cold"
folder.mkdir()
data = json.loads((root/"paired/results.json").read_text())
assert digest(HERE) == data["runner"]
results = {}
for case in ("argon", "nickel", "mc"):
    results[case] = []
    for i, arm in enumerate("ABBA"):
        work = root/("base" if arm == "A" else "candidate")
        target = folder/f"{case}{i}.npz"
        env = dict(os.environ, NUMBA_CACHE_DIR=str(target.with_suffix(".jit")), PYTHONHASHSEED="0")
        cmd = ["taskset", "-c", str(data["cpu"]), sys.executable, str(HERE), "--worker", case, arm, str(target)]
        row = json.loads(subprocess.check_output(cmd, env=env, cwd=work))
        with np.load(root/f"paired/{case}0.npz") as ref, np.load(target) as actual:
            compare(ref, actual)
        t = row["first"]
        print(case, arm, t, flush=True)
        results[case].append(dict(arm=arm, **t))
        (folder/"cold.json").write_text(json.dumps(results, indent=2)+"\n")
        if max(t["load"]) > 8 or t["cpu_s"]/t["wall_s"] < 0.85:
            raise SystemExit("uncontrolled cold load")
PY
```
