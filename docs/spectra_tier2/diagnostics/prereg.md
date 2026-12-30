Frozen Ni2+ d8 Oh v1, scripts/tier2_rixs.atomx, all 201 incident x171 loss x4 polarizations zz,zy,LL,LR,
zero T complete three-state mixture; no line drops or normalization. A = unmodified atomx() including model build,
B = same atomx_model() build, identical E6,E5 block eigh once, transform each dipole once and batch KH over incident axis,
all 45 final x60 intermediate states; local variables die per call. Hypothesis repeated eigh plus sparse T setup dominates.
Require energies within 1e-8 eV, XAS and four channels relative L2 and max relative peak <1e-10 vs A, frozen nominal 1e-7
vs live-run EDRIXS archived spectra. Signed amplitudes (same fixed gauge) over all incoming frequencies, three grounds and
all four polarizations vs original expression back in determinant basis max abs <1e-11. No timing claim unless all pass.
Warm up both once; instrument A warm-up to separate eigensolver / sparse setup time, then remove instruments.
Measure 4 alternating pairs AB BA AB BA. Single-thread pinned to a sampled low-utilized logical CPU.
Load guards: 1min load <16 on 32 CPU at each start/end, process CPU/wall >=0.85 each run. Stop after 4 pairs,
if wall ratio median paired >2x and all pass, recommend shared batched API. Never claim whole software speed or cold
startup speed. Inputs and return arrays counted, no I/O or other engines timed.
Memory schematic at once, 4*60*45 complex128 matrices <0.17 MiB, denominator 201*60 complex128 <0.2 MiB,
batched amplitude per g 201*45 complex128 <0.14 MiB, maps 4*201*171 doubles <1.1 MiB; total process <1GiB expected,
memory available 97 GiB. Normalized incident, loss grid and hashes to be frozen in report.
