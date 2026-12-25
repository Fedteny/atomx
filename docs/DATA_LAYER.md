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

## 待迁移（按依赖热度排序）

| 模块 | 内容 | 来源（生成器需复现的原始出处） | 消费者 |
|---|---|---|---|
| `data/nuclear_structure.py` | 每同位素 Zemach 半径/极化率 | CODATA 2022 + 文献值 | hyperfine 链 |
| `data/hyperfine_presets.py` | 超精细阶梯预设 | Karshenboim 综述 + CODATA | `methods/scf_observables.py` |
| `data/flambaum_ginges.py` | FG 拟合系数（7 个标量/小元组） | FG PRA 72 052115 (2005) | `qedmod/flambaum_ginges.py` |
| 散落的核参数 | `potentials/nuclear.py`、`plasma/rates.py`、`properties/hyperfine/*` 内嵌表 | 逐个登记 | — |

迁移每一张表时：写源解析器（或还原旧生成器）→ `build_data_db.py`
加 source → 原模块改 shim → 逐位比对 → `--check` 扩覆盖 → 门测试。
Stage 2 建议先做 `mohr_se` + `nist_bethe_log`（最大、最老、消费者
最广）；FG 标量与核结构参数优先级最低（体量小、语义是"定义性常数"）。

## 显式不做

* 不把 CODATA 基本常数（α、c、R∞…）搬进 DB：它们是单位系统的
  定义，属于代码。
* 不在热路径上逐行查询 DB：所有访问都经 lru_cache 物化器。
* 不引入 DB 以外的依赖：sqlite3 是标准库。
