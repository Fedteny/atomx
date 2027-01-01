"""Replay the fixed continuum transport and bound-to-free RR comparisons."""
import csv
import hashlib
import json
import os
import platform
import resource
import subprocess
from pathlib import Path
from time import perf_counter, process_time
from unittest.mock import patch

import numba
import numpy as np
import scipy

import atomx.numerics.shooting.dirac_continuum as dc
from atomx import Atom
from atomx.constants import HARTREE_EV
from atomx.methods.hydrogenic_cross_sections import milne_rr_cross_section
from atomx.numerics.shooting.dirac_coulomb import dirac_coulomb_outgoing
from atomx.scattering.models import ContinuumModel
from atomx.scattering.radiative_recombination import rr_cross_section

ROOT = Path(__file__).resolve().parents[2]
FAC = ROOT / "benchmarks/results_fac_pi_rr.csv"
MODES = ("interval", "wide")
CONTROL = dict(eps_tol=1.e-10, r_max=40., n_grid=26515)
BATCH = dc.solve_dirac_continuum_many


def provenance():
    # Hash edited kernels and relevant direct dependencies even on a dirty tree.
    files = [Path(__file__).resolve(), FAC, ROOT/"tests/test_coulomb_tail_transport.py",
             ROOT/"src/atomx/scattering/radiative_recombination/__init__.py",
             ROOT/"src/atomx/methods/hydrogenic_cross_sections.py"]
    files.extend(ROOT/f"src/atomx/numerics/shooting/{name}.py" for name in (
        "dirac_integrator", "dirac_power_series", "dirac_continuum",
        "dirac_coulomb", "spline", "grid"))
    cpu = next(line.split(":", 1)[1].strip() for line in Path("/proc/cpuinfo").read_text().splitlines()
               if line.startswith("model name"))
    return dict(cpu=cpu, base=subprocess.check_output(["git", "rev-parse", "HEAD"],
                                             cwd=ROOT, text=True).strip(),
                sha256={str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                        for path in files},
                python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                numba=numba.__version__, affinity=sorted(os.sched_getaffinity(0)),
                threads={key: os.environ.get(key) for key in (
                    "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                    "NUMBA_NUM_THREADS")})


def waves():
    errors = []
    residuals = []
    pure_phase = []
    for z, charge in ((1., 1.), (26., 17.)):
        def potential(r, z=z, charge=charge):
            return -(charge+(z-charge)*np.exp(-r/.3))/r

        for kappa in (-1, 1, -2, 5):
            for energy in (.1, 10., 150., 7350.):
                baseline, trial = [
                    dc.solve_dirac_continuum_shooting(energy, kappa, potential,
                        Z_residual=charge, wide_tail=wide, **CONTROL) for wide in (False, True)]
                np.testing.assert_array_equal(baseline[0], trial[0])
                errors.append([np.max(np.abs(baseline[i]-trial[i]))/np.max(np.abs(baseline[i]))
                               for i in (1, 2)] +
                              [abs(np.angle(np.exp(1j*(baseline[3]-trial[3]))))])
                if z == charge:
                    pure_phase.append([abs(baseline[3]), abs(trial[3])])
                # Recover coefficients by solving a 2x2 system independently
                # of the production determinant and compare at both radii.
                coeffs = []
                r = trial[0]
                for j in (-(len(r)//10), -1):
                    pair = dirac_coulomb_outgoing(energy, kappa, charge, r[j])
                    rhs = [[baseline[c][j], trial[c][j]] for c in (1, 2)]
                    coeffs.append(np.linalg.solve(np.c_[pair.imag, pair.real], rhs))
                residuals.append(np.linalg.norm(coeffs[1]-coeffs[0], axis=0) /
                                 np.linalg.norm(coeffs[1], axis=0))
    maxima = np.max(errors, axis=0)
    if not np.all(maxima < 1.e-8) or not np.max(residuals) < 1.e-8:
        raise RuntimeError(f"wave/phase discrepancy {maxima}")
    return dict(control=CONTROL, cases=len(errors), p_relative=maxima[0],
                q_relative=maxima[1], phase_rad=maxima[2],
                max_residual=dict(zip(MODES, np.max(residuals, axis=0), strict=True)),
                max_h_phase_rad=dict(zip(MODES, np.max(pure_phase, axis=0), strict=True)))


def run(z, config, energies, g_initial, model, mode):
    # Force one worker on both sides while exercising the unmodified RR API.
    continuum_times = []

    def solver(*args, **kwargs):
        before = perf_counter()
        value = BATCH(*args, workers=1, wide_tail=mode == "wide", **kwargs)
        continuum_times.append(perf_counter()-before)
        return value

    dc._sgrid_cached.cache_clear()
    with patch.object(dc, "solve_dirac_continuum_many", solver):
        cpu = process_time()
        start = perf_counter()
        atom = Atom(Z=z, config=config, corrections="none", engine="bspline")
        atom.solve()
        scf = perf_counter()
        result = rr_cross_section(atom._result, energies, g_initial=g_initial,
                                  continuum_model=model, multipoles=("E1",))
        end = perf_counter()
        cpu = process_time()-cpu
    if len(continuum_times) != 1:
        raise RuntimeError("expected a single continuum batch")
    return result.sigma_total_cm2, dict(wall=end-start, cpu=cpu, ground=scf-start,
                                       rr=end-scf, continuum=continuum_times[0])


def measure(z, config, energies, g_initial, model, ref_cm2, ref_name, ref_gate):
    def evaluate(mode):
        return run(z, config, energies, g_initial, model, mode)

    spectra = {mode: evaluate(mode)[0] for mode in MODES}  # warm both paths
    difference = np.max(np.abs(spectra["wide"]/spectra["interval"]-1.))
    ref_errors = {mode: np.max(np.abs(sigma/ref_cm2-1.)) for mode, sigma in spectra.items()}
    if not difference < 1.e-8 or not max(ref_errors.values()) < ref_gate:
        raise RuntimeError(f"RR gate failed {difference} {ref_errors}")

    samples = {mode: [] for mode in MODES}
    load = [os.getloadavg()[0]]
    for _ in range(3):
        for mode in (*MODES, *reversed(MODES)):
            result, times = evaluate(mode)
            np.testing.assert_allclose(result, spectra[mode], atol=0., rtol=1.e-12)
            samples[mode].append(times)
            load.append(os.getloadavg()[0])
    medians = {mode: {key: np.median([s[key] for s in runs]) for key in runs[0]}
               for mode, runs in samples.items()}
    cpu_ratio = min(s["cpu"]/s["wall"] for runs in samples.values() for s in runs)
    return dict(z=z, config=config, g_initial=g_initial, energy_eV=energies.tolist(),
                model=repr(model), reference=ref_name, reference_cm2=ref_cm2.tolist(),
                sigma_cm2={mode: sigma.tolist() for mode, sigma in spectra.items()},
                max_relative=ref_errors, max_relative_change=difference,
                abba_seconds=samples, median_seconds=medians, load_1min=load,
                min_cpu_wall=cpu_ratio, load_ok=max(load) <= 8. and cpu_ratio >= .95,
                speedup=medians["interval"]["wall"]/medians["wide"]["wall"])


def main():
    with FAC.open(encoding="utf-8") as f:
        panel = [row for row in csv.DictReader(f) if row["case"].startswith("Fe25+")]
    if len(panel) != 6:
        raise RuntimeError("unexpected FAC K-shell panel")
    e_fe = np.array([float(row["E_eV"]) for row in panel])
    sigma_fe = 1.e-20*np.array([float(row["sigma_fac_1e20cm2"]) for row in panel])
    e_h = np.geomspace(20., 200., 24)
    record = dict(source=provenance(), waves=waves(),
                  fe=measure(26, "1s2", e_fe, 2., ContinuumModel.fac_residual_core(n_grid=8000),
                             sigma_fe, "sfac ILEV 0->1", .15),
                  h=measure(1, "1s1", e_h, 1., ContinuumModel.shooting(n_grid=26515),
                            milne_rr_cross_section(1, 1, e_h/HARTREE_EV), "Stobbe/Milne", .01))
    record["peak_rss_KiB"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    print(json.dumps(record, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
