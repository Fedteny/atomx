# atomx 数据层：SQLite 数据库与迁移计划（2026-12-25）

目标：所有表格化的参考数据（reference tables）从 Python 代码中迁出，
存入单一 SQLite 数据库 `src/atomx/data/atomx.db`；代码只保留逻辑。
常量（CODATA 基本常数、约定系数如 `ACL`）留在代码里——它们是定义，
不是数据表。

## 架构

```
原始来源                        生成器（唯一写入方）              运行时（只读）
──────────────                ───────────────────              ─────────────
QEDMOD v7 fse_dat.f  ──┐
QEDMOD v7 wk.f       ──┼──► scripts_tmp/build_data_db.py ──► atomx/data/atomx.db
(NIST/FAC 等, 待迁)  ──┘      (meta 表记录 sha256/时间/条数)      │
                                                              ▼
                                            atomx/data/db.py（lru_cache 装载器）
                                                              ▼
                                            atomx/data/{fse_tables,wk_coeffs}.py
                                            （PEP 562 __getattr__ 惰性 shim，
                                              导出名字与旧硬编码模块完全一致）
```

设计要点：

* **DB 是唯一事实来源**；`meta` 表逐数据集记录来源路径、sha256、
  条目数、生成时间——可重放、可审计。
* **运行时只读**（SQLite URI `mode=ro`）；进程内每个数据集只从 DB
  物化一次（lru_cache），热路径看到的是内存 dict，不逐查询。
* **导入接口不变**：shim 模块用 PEP 562 module `__getattr__` 惰性加载，
  所有 `from atomx.data.fse_tables import FSE_PNT` 之类的消费者零改动。
* **生成器是唯一写入方**：重建 `python scripts_tmp/build_data_db.py`；
  校验 `python scripts_tmp/build_data_db.py --check`（DB vs 源逐项比对，
  要求 QEDMOD v7 checkout 在 `/data/code/qedmod`）。
* **逐位保真门**：迁移时新栈读出的值与旧硬编码值逐位一致（已实测
  fse 1918 条 + wk 271 条 identical）。
* DB 随包发布（hatchling 整个 `src/atomx` 目录入 wheel）。

## 已迁移

**Stage 1（2026-12-25）**

| 数据集 | 表 | 条目 | 来源 |
|---|---|---|---|
| FSE_PNT / FSE_FNS | `fse` | 1313 + 605 | QEDMOD v7 `fse_dat.f` |
| FMN WK 系数 (P/Q/F/A/S) | `wk_coeff` | 271 | QEDMOD v7 `wk.f` |

**Stage 2（2026-12-25）**

| 数据集 | 表 | 条目 | 来源 |
|---|---|---|---|
| Mohr/Indelicato F(Zα) + SD + Bethe-log | `mohr_se` | 876 | FAC 1.1.x `faclib/coulomb.c` |
| NIST TN 1467 Bethe logarithms (n≤200) | `nist_bethe_log` | 20100 | Jentschura & Mohr PDF（URL + sha256 88bc1448…，生成器下载并校验） |

`mohr_se` 键语义（`k1, k2, k3`）：`z_grid`(i,0,0)→Z；
`sd_z_grid`(j,0,0)→Z；`table`(n,kappa,Z)→F；`sd_table`(行,列,0)→F；
`bethe_log`(i,0,0)→ln k0。历史转录规则逐位还原：K/L 壳
`TABLE = round(_qed_se0 + _qed_se1, 5)`（源 5 位小数打印），
`_sd`/`_bethe` 全精度直取。解析器 `scripts_tmp/gen_mohr_se.py`。

`nist_bethe_log` 列：`n, l, value`（20100 = Σn, n=1..200）。
历史导入规则逐位还原：重建科学计数字符串 `float("±0.De±E")`——
mantissa×10**exp 的浮点乘法在 7457/20100 处差 1 ulp，已排除。
PDF 不入 git（>500KB pre-commit 门），缓存于 `scripts_tmp/sources/`
（已 gitignore），生成器下载后校验 sha256；离线可用
`ATOMX_NIST_PDF=<path>` 指向本地副本。解析器
`scripts_tmp/gen_nist_bethe_log.py`。

门：`tests/test_data_db.py`（结构 + FAC 源独立重读的锚点值 +
provenance）；`build_data_db.py --check` 全量比对（750 条位一致）。

**Stage 3（2026-12-25）**

| 数据集 | 表 | 条目 | 来源 |
|---|---|---|---|
| FG 拟合常数（7 名字） | `scalars` | 10 | FG PRA 72 052115 (2005) 文献转录 |
| 同位素属性（5 组） | `isotope_props` | 203 | 见下 |

`scalars`：`name PRIMARY KEY, value`——FG 低/高频拟合系数、WK 领头
系数等 10 个标量。无机器可读外部来源，生成器本身即转录记录，
provenance 记 "self-transcribed"，DB 为权威。

`isotope_props`：`group_name, isotope, prop, value REAL, value_text TEXT`。
数值 prop 存 `value`，文本 prop（`nuclear_moment ... name`）存
`value_text`，装载器按非空选择返回 float 或 str。组：

* `nuclear_structure`（18）：H/D/He-3 的 Zemach 半径与极化率；
* `hyperfine_preset`（12）：H/D/He-3 超精细阶梯预设
  （Karshenboim Phys. Rep. 422 (2005) rung 分解 + 经验调谐，语义见
  shim docstring）；
* `nuclear_rrms_fm` / `nuclear_mass`（10+10）：DBSR_HF `atoms_par`
  轻元素默认（Angeli & Marinova 2013 半径，Z≤10）；
* `nuclear_moment`（24×6=144）：Stone IAEA INDC(NDS)-0658 (2014) &
  -0794 (2019) + NIST ASD 的 I/μ/Q/质量/半径/名称；
* `default_isotope_A`（21）：每元素默认同位素（I≠0 最常见）。

Stage 3 全部 shim 化：`flambaum_ginges`（7 个名字 + TABLE dict）、
`nuclear_structure`、`hyperfine_presets`、`potentials/nuclear.py`
（`_nuclear_tables()` 惰性加载 rrms/mass）、
`properties/hyperfine/nuclear_moments.py`（`NUCLEAR_MOMENTS`/
`_DEFAULT_A` 经 PEP 562，访问函数显式 `db.load_isotope_props()`——
函数全局名查找不触发 `__getattr__`，与 `mohr_se.klamaq_f` 同坑）。

## 待迁移（按依赖热度排序）

迁移每一张表时：写源解析器（或还原旧生成器）→ `build_data_db.py`
加 source → 原模块改 shim → 逐位比对 → `--check` 扩覆盖 → 门测试。

`plasma/rates.py`、`properties/hyperfine/` 其余内嵌小表、以及任何
新引入的表格化参考数据——按同一模式登记进 builder。CODATA 基本
常数与约定系数（`ACL` 等）显式不做：它们是定义，不是数据表。

## 显式不做

* 不把 CODATA 基本常数（α、c、R∞…）搬进 DB：它们是单位系统的
  定义，属于代码。
* 不在热路径上逐行查询 DB：所有访问都经 lru_cache 物化器。
* 不引入 DB 以外的依赖：sqlite3 是标准库。
