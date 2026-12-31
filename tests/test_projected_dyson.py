"""Independent optical theorem and phase checks, without spectral fixtures."""

import numpy as np
import pytest
from numpy.testing import assert_allclose

from atomx.embedding.projected_dyson import projected_dyson


def test_complex_sources_against_full_space():
    rng = np.random.default_rng(987)
    matrix = rng.normal(size=(11, 7)) + 1j * rng.normal(size=(11, 7))
    d = matrix[:, :4]
    d[:, 3] = 1j * d[:, 0]  # redundant sources; do not invert their Gram
    f = np.linalg.qr(matrix[:, 4:])[0]
    w = np.column_stack((d, f))
    v = matrix[0, 4:]
    energy = np.linspace(-3, 2, 11)
    z = np.array([-0.8 + 0.17j, 2.1 + 0.21j])
    removed = np.array([0.2, 0.31])
    kernel = np.outer(v, v.conj())[None] / (z[:, None, None] - 1.0)
    g = w.conj().T @ (
        w[None]
        / (z[:, None, None] + 1j * removed[:, None, None] - energy[None, :, None])
    )
    result = projected_dyson(g, kernel, n_sources=4, removed=removed)
    for i, point in enumerate(z):
        # Direct full-space solve; the removed loss survives only outside F.
        eye = np.eye(len(energy))
        residual = point.imag * eye + removed[i] * (eye - f @ f.conj().T)
        h = np.diag(energy) + f @ kernel[i] @ f.conj().T
        wave = np.linalg.solve(point.real * eye - h + 1j * residual, d)
        a = f.conj().T @ wave
        loss = (kernel[i].conj().T - kernel[i]) / (2j)
        for out, ref in zip(
            result,
            (d.conj().T @ wave, wave.conj().T @ residual @ wave, a.conj().T @ loss @ a),
            strict=True,
        ):
            assert_allclose(out[i], ref, rtol=2e-11, atol=2e-11)
    # A general unitary change of scatterer basis must not affect any source pair.
    u = np.linalg.qr(matrix[:3, :3])[0]
    change = np.eye(7, dtype=complex)
    change[4:, 4:] = u
    rotated = projected_dyson(
        change.conj().T @ g @ change,
        u.conj().T @ kernel @ u,
        n_sources=4,
        removed=removed,
    )
    for left, right in zip(result, rotated, strict=True):
        assert_allclose(left, right, atol=2e-11, rtol=2e-11)


def test_uniform_continuum_rank_deficient_kernel():
    z = np.array([-0.8 + 0.23j, 0.12 + 0.15j, 1.14 + 0.27j])
    # Exact spectral integral of constant density on [-1,1]. D = -i F1.
    v = np.array([[1.0, 1j, 0.0], [-1j, 1.0, 0.0], [0.0, 0.0, 1.0]])
    line = (np.log(z + 1) - np.log(z - 1)) / 2
    g = line[:, None, None] * v
    out = projected_dyson(g, np.diag([0.27, 0.0]), n_sources=1)
    ref = line / (1 - 0.27 * line)
    assert_allclose(out.response[:, 0, 0], ref, rtol=2e-11)
    assert_allclose(out.host_loss[:, 0, 0], -ref.imag, rtol=2e-11)
    assert_allclose(out.kernel_loss, 0.0)


def test_exact_exhaustion_is_not_an_overdraft():
    energy = np.array([0.7, 1.1, -0.4, 0.0])
    g = np.ones((1, 2, 2), complex) / (energy[:, None, None] + 0.2j)
    result = projected_dyson(g, [[-0.4j]], n_sources=1, removed=0.2)
    ref = 1 / (energy + 0.4j)
    assert_allclose(result.response[:, 0, 0], ref, atol=2e-14)
    assert_allclose(result.host_loss, 0, atol=2e-14)
    assert_allclose(result.kernel_loss[:, 0, 0], -ref.imag, atol=2e-14)
    with pytest.raises(ValueError, match="host"):
        projected_dyson(g, [[-0.4j]], n_sources=1, removed=0.2 + 1e-12)


@pytest.mark.parametrize("rotate", [False, True])
def test_off_diagonal_overdraft_in_either_basis(rotate):
    # Loss - debit has an unstable direction, hidden in an off-diagonal.
    m = np.array([[1.0, 4e-11], [4e-11, 1.0]])
    g = -1j * np.tile(m, (2, 2))[None]
    if rotate:
        change = np.eye(4)
        change[2:, 2:] = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
        g = change.T @ g @ change
    with pytest.raises(ValueError, match="host"):
        projected_dyson(g, -0.001j * np.eye(2), n_sources=2, removed=1.0)


@pytest.mark.parametrize("sign", [-1, 1])
def test_reject_nearly_cancelled_scalar_solve(sign):
    # D=F, G0=-i. Both signs make I-G0*delta negligible next to its
    # operands, but the 1x1 condition number is one. A tiny overdraw
    # would become a macroscopic gain, even passing the optical theorem.
    g = -1j * np.ones((1, 2, 2))
    width = 1 + sign * 2.0**-48
    with pytest.raises(ArithmeticError, match="singular"):
        projected_dyson(g, [[0.0]], n_sources=1, removed=width)


def test_reject_amplified_host_overdraft_hidden_by_kernel_loss():
    # Amplified residual host loss is negative although the total is
    # passive: a positive new kernel cannot justify an overdrawn host.
    g = -1j * np.ones((1, 2, 2))
    with pytest.raises(ValueError, match="dressed host"):
        projected_dyson(g, [[-1j / 64]], n_sources=1, removed=1 + 2.0**-48)


def test_resolved_scalar_resonance_with_exact_debit():
    g = -1j * np.ones((1, 2, 2))
    out = projected_dyson(g, [[-1j / 1024]], n_sources=1, removed=1.0)
    assert_allclose(out.response, -1024j)
    assert_allclose(out.kernel_loss, 1024)
    assert_allclose(out.host_loss, 0)


def test_reject_advanced_gain_overdraw_and_singular_system():
    g = -1j * np.eye(3)[None]
    # Source normalization cannot hide an unphysical scatterer.
    wrong = g.copy()
    wrong[0, 0, 0] *= 1e14
    wrong[0, 1, 1] = 1j
    with pytest.raises(ValueError, match="host"):
        projected_dyson(wrong, np.eye(2), n_sources=1)
    with pytest.raises(ValueError, match="kernel"):
        projected_dyson(g, 1j * np.eye(2), n_sources=1)
    with pytest.raises(ValueError, match="host"):
        projected_dyson(g, np.eye(2), n_sources=1, removed=1.01)
    with pytest.raises(ArithmeticError, match="singular"):
        projected_dyson(np.eye(3)[None], np.eye(2), n_sources=1)


@pytest.mark.parametrize(
    "n,width",
    [(0, 0.0), (True, 0.0), (3, 0.0), (1, -0.2), (1, [0.1, 0.2]), (1, 1j), (1, np.nan)],
)
def test_invalid_parameters(n, width):
    with pytest.raises(ValueError):
        projected_dyson(-1j * np.eye(3)[None], np.eye(2), n_sources=n, removed=width)
