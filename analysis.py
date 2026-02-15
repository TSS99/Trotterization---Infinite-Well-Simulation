#!/usr/bin/env python3
"""
analysis.py — Accuracy Metrics, Convergence Analysis, and Optimization
=======================================================================

Provides fidelity, L2 error, norm/energy conservation checks,
convergence sweeps over grid size N and Trotter step count,
and adaptive parameter optimization to reach F > 0.99.
"""

import numpy as np
from math import pi, ceil, log2
import time as _timer

from physics import (eigenenergies, eigenstates, expansion_coefficients,
                     gaussian_wavepacket, continuum_to_statevector,
                     exact_psi_grid, statevector_to_density)
from trotter import (build_hamiltonian, pauli_decompose, pauli_perm_phases,
                     build_trotter_step_matrix, trotter_evolve,
                     exact_discrete_evolve)


# ── Core metrics ─────────────────────────────────────────────────────────

def fidelity(sv1: np.ndarray, sv2: np.ndarray) -> float:
    """State fidelity F = |⟨sv1|sv2⟩|²."""
    return float(np.abs(np.vdot(sv1, sv2)) ** 2)


def l2_error(sv1: np.ndarray, sv2: np.ndarray) -> float:
    """L2 norm error ||sv1 - sv2||₂."""
    return float(np.linalg.norm(sv1 - sv2))


def norm_check(sv: np.ndarray) -> float:
    """Return ||sv||² (should be ≈ 1.0)."""
    return float(np.linalg.norm(sv) ** 2)


def energy_expectation(sv: np.ndarray, H_mat: np.ndarray) -> float:
    """Compute ⟨ψ|H|ψ⟩."""
    return float(np.real(np.vdot(sv, H_mat @ sv)))


# ── Snapshot comparison ──────────────────────────────────────────────────

def compare_at_snapshots(sv0, H_mat, U_step, r_total,
                         snapshot_times, t_max, hbar,
                         H_eigvals=None, H_eigvecs=None):
    """
    Compare Trotter vs exact-discrete evolution at given snapshot times.

    Returns list of dicts with keys:
        t, step, sv_exact, sv_trotter, fidelity, l2_error,
        norm_exact, norm_trotter, energy_exact, energy_trotter
    """
    # Pre-diagonalize H_mat if not provided
    if H_eigvals is None or H_eigvecs is None:
        H_eigvals, H_eigvecs = np.linalg.eigh(H_mat)

    sv0_eig = H_eigvecs.T.conj() @ sv0

    # Pre-diagonalize U_step for intermediate access
    U_eigvals, U_eigvecs = np.linalg.eig(U_step)
    sv0_U = U_eigvecs.T.conj() @ sv0

    dt = t_max / r_total
    results = []

    for t_s in snapshot_times:
        # Exact discrete evolution
        phases_exact = np.exp(-1j * H_eigvals * t_s / hbar)
        sv_exact = H_eigvecs @ (phases_exact * sv0_eig)

        # Trotter evolution
        k_step = int(round(t_s / dt)) if t_s > 0 else 0
        k_step = min(k_step, r_total)
        sv_trotter = U_eigvecs @ (U_eigvals ** k_step * sv0_U)

        fid = fidelity(sv_exact, sv_trotter)
        l2 = l2_error(sv_exact, sv_trotter)

        results.append({
            't': t_s,
            'step': k_step,
            'sv_exact': sv_exact,
            'sv_trotter': sv_trotter,
            'fidelity': fid,
            'l2_error': l2,
            'norm_exact': norm_check(sv_exact),
            'norm_trotter': norm_check(sv_trotter),
            'energy_exact': energy_expectation(sv_exact, H_mat),
            'energy_trotter': energy_expectation(sv_trotter, H_mat),
        })

    return results


# ── Fidelity vs time series ─────────────────────────────────────────────

def fidelity_vs_time(sv0, H_mat, U_step, r_total, t_max, hbar,
                     n_samples=200):
    """
    Compute fidelity at many intermediate time points.

    Returns (times, fidelities, l2_errors)
    """
    H_eigvals, H_eigvecs = np.linalg.eigh(H_mat)
    sv0_H = H_eigvecs.T.conj() @ sv0

    U_eigvals, U_eigvecs = np.linalg.eig(U_step)
    sv0_U = U_eigvecs.T.conj() @ sv0

    dt = t_max / r_total
    steps = np.unique(np.linspace(0, r_total, n_samples).astype(int))
    times = steps * dt

    fids = []
    l2s = []
    for step in steps:
        t_s = step * dt
        sv_exact = H_eigvecs @ (np.exp(-1j * H_eigvals * t_s / hbar) * sv0_H)
        sv_trot = U_eigvecs @ (U_eigvals ** step * sv0_U)
        fids.append(fidelity(sv_exact, sv_trot))
        l2s.append(l2_error(sv_exact, sv_trot))

    return np.array(times), np.array(fids), np.array(l2s)


# ── Convergence vs Trotter steps ────────────────────────────────────────

def convergence_vs_r(sv0, H_mat, t_max, hbar,
                     labels, coeffs, n_qubits,
                     r_values, order=2):
    """
    Sweep over different numbers of Trotter steps r and report
    final-time fidelity and L2 error.

    Returns list of dicts with r, fidelity, l2_error, dt.
    """
    H_eigvals, H_eigvecs = np.linalg.eigh(H_mat)
    sv0_H = H_eigvecs.T.conj() @ sv0
    sv_exact_final = H_eigvecs @ (
        np.exp(-1j * H_eigvals * t_max / hbar) * sv0_H
    )

    pauli_data = [pauli_perm_phases(lab) for lab in labels]
    results = []

    for r in r_values:
        dt = t_max / r
        t0 = _timer.time()
        U_step = build_trotter_step_matrix(dt, labels, coeffs,
                                            n_qubits, hbar,
                                            pauli_data, order)
        sv_trot = trotter_evolve(sv0, U_step, r)
        elapsed = _timer.time() - t0

        fid = fidelity(sv_exact_final, sv_trot)
        l2 = l2_error(sv_exact_final, sv_trot)

        results.append({
            'r': r,
            'dt': dt,
            'fidelity': fid,
            'l2_error': l2,
            'time_s': elapsed,
        })
        print(f"  r={r:6d},  dt={dt:.3e},  F={fid:.8f},  "
              f"L2={l2:.3e},  time={elapsed:.2f}s")

    return results


# ── Convergence vs grid size N ───────────────────────────────────────────

def convergence_vs_N(N_values, L, m, hbar, t_max,
                     n_max_ref=30, order=2,
                     x0=None, sigma=None, k0=None,
                     r_per_N=None):
    """
    Sweep over grid sizes N and report fidelity of Trotter evolution
    against the continuum reference.

    Parameters
    ----------
    N_values  : list of grid sizes
    r_per_N   : dict or callable mapping N to r_steps (if None, auto-computed)

    Returns list of dicts with N, n_qubits, r, fidelity, l2_error.
    """
    from scipy.integrate import simpson

    # Compute reference solution at final time
    En = eigenenergies(n_max_ref, L, m, hbar)
    x_dense = np.linspace(0, L, 2001)

    def psi_init(x):
        return gaussian_wavepacket(x, L, x0, sigma, k0)

    cn = expansion_coefficients(psi_init, n_max_ref, L, n_pts=2001)

    results = []
    for N_val in N_values:
        n_q = int(ceil(log2(N_val)))
        N_eff = N_val  # number of interior grid points
        dx = L / (N_eff + 1)
        x_grid = np.array([(j + 1) * dx for j in range(N_eff)])

        # Build initial state on this grid
        psi_grid_init = psi_init(x_grid)
        sv0 = continuum_to_statevector(psi_grid_init, dx)

        # Pad statevector to 2^n_q
        N_pad = 2 ** n_q
        if len(sv0) < N_pad:
            sv0_pad = np.zeros(N_pad, dtype=complex)
            sv0_pad[:len(sv0)] = sv0
            sv0 = sv0_pad
            sv0 /= np.linalg.norm(sv0)

        # Build Hamiltonian
        H_mat = build_hamiltonian(N_eff, dx, m, hbar)

        # Pad Hamiltonian
        if N_eff < N_pad:
            H_pad = np.zeros((N_pad, N_pad), dtype=complex)
            H_pad[:N_eff, :N_eff] = H_mat
            for i in range(N_eff, N_pad):
                H_pad[i, i] = 1e6 * np.max(np.abs(np.diag(H_mat)))
            H_mat_full = H_pad
        else:
            H_mat_full = H_mat.astype(complex)

        # Compute number of Trotter steps
        H_norm = np.linalg.norm(H_mat_full, ord=2)
        if r_per_N is not None:
            if callable(r_per_N):
                r = r_per_N(N_val)
            else:
                r = r_per_N.get(N_val, max(100, int(H_norm * t_max / 0.5)))
        else:
            # Auto: ensure dt·||H|| ≤ 0.5
            r = max(100, int(ceil(H_norm * t_max / 0.5)))

        dt = t_max / r

        # Pauli decomposition and Trotter step
        try:
            labels, coeffs_pauli, nq = pauli_decompose(H_mat)
            pauli_data = [pauli_perm_phases(lab) for lab in labels]
            U_step = build_trotter_step_matrix(dt, labels, coeffs_pauli,
                                                nq, hbar, pauli_data, order)
            sv_trot = trotter_evolve(sv0, U_step, r)
        except Exception as e:
            print(f"  N={N_val}: FAILED — {e}")
            results.append({
                'N': N_val, 'n_qubits': n_q, 'r': r,
                'fidelity': 0.0, 'l2_error': float('inf'),
            })
            continue

        # Exact discrete reference at final time
        sv_exact = exact_discrete_evolve(sv0, H_mat_full, t_max, hbar)

        fid = fidelity(sv_exact, sv_trot)
        l2 = l2_error(sv_exact, sv_trot)

        results.append({
            'N': N_val,
            'n_qubits': n_q,
            'r': r,
            'dt': dt,
            'fidelity': fid,
            'l2_error': l2,
        })
        print(f"  N={N_val:4d},  n_q={n_q},  r={r:6d},  "
              f"F={fid:.6f},  L2={l2:.4e}")

    return results


# ── Adaptive optimization ────────────────────────────────────────────────

def adaptive_optimize(sv0, H_mat, t_max, hbar,
                      labels, coeffs, n_qubits,
                      target_fidelity=0.99, target_l2=0.01,
                      order=2,
                      r_start=100, r_max=50000):
    """
    Adaptively increase Trotter steps until accuracy targets are met.

    Returns (optimal_r, final_fidelity, final_l2).
    """
    H_eigvals, H_eigvecs = np.linalg.eigh(H_mat)
    sv0_H = H_eigvecs.T.conj() @ sv0
    sv_exact = H_eigvecs @ (np.exp(-1j * H_eigvals * t_max / hbar) * sv0_H)

    pauli_data = [pauli_perm_phases(lab) for lab in labels]

    r = r_start
    best_r, best_fid, best_l2 = r, 0.0, float('inf')

    print(f"\n{'r':>8s}  {'dt':>12s}  {'Fidelity':>12s}  {'L2 Error':>12s}")
    print("-" * 52)

    while r <= r_max:
        dt = t_max / r
        U_step = build_trotter_step_matrix(dt, labels, coeffs,
                                            n_qubits, hbar,
                                            pauli_data, order)
        sv_trot = trotter_evolve(sv0, U_step, r)
        fid = fidelity(sv_exact, sv_trot)
        l2 = l2_error(sv_exact, sv_trot)

        print(f"{r:8d}  {dt:12.4e}  {fid:12.8f}  {l2:12.4e}")

        if fid > best_fid:
            best_r, best_fid, best_l2 = r, fid, l2

        if fid >= target_fidelity and l2 <= target_l2:
            print(f"\n✓ Target achieved at r={r}: F={fid:.8f}, L2={l2:.4e}")
            return r, fid, l2

        # Increase r: double it, or increase by 50% for finer search
        if fid < 0.9:
            r = int(r * 2)
        elif fid < target_fidelity:
            r = int(r * 1.5)
        else:
            r = int(r * 1.2)  # L2 not met

    print(f"\n⚠ Max r={r_max} reached. Best: r={best_r}, "
          f"F={best_fid:.8f}, L2={best_l2:.4e}")
    return best_r, best_fid, best_l2


# ── Physics validation ───────────────────────────────────────────────────

def validate_physics(sv0, H_mat, U_step, r_total, t_max, hbar,
                     n_checkpoints=20):
    """
    Verify norm conservation and energy conservation during Trotter evolution.

    Returns dict with arrays: times, norms, energies
    """
    U_eigvals, U_eigvecs = np.linalg.eig(U_step)
    sv0_U = U_eigvecs.T.conj() @ sv0

    dt = t_max / r_total
    steps = np.linspace(0, r_total, n_checkpoints).astype(int)
    times = steps * dt
    norms = []
    energies = []

    for step in steps:
        sv = U_eigvecs @ (U_eigvals ** step * sv0_U)
        norms.append(norm_check(sv))
        energies.append(energy_expectation(sv, H_mat))

    return {
        'times': np.array(times),
        'norms': np.array(norms),
        'energies': np.array(energies),
    }
