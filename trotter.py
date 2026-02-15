#!/usr/bin/env python3
"""
trotter.py — Trotterized Hamiltonian Simulation on Grid
========================================================

Discretizes H = -ℏ²/(2m) d²/dx² on a grid using second-order finite differences,
decomposes into Pauli strings, and builds Trotter-step unitary matrices for
efficient statevector evolution.

Supports both first-order and second-order Trotter-Suzuki decomposition.
"""

import numpy as np
from math import pi
from functools import reduce
import time as _timer

from qiskit.quantum_info import Operator, SparsePauliOp


# ── Hamiltonian construction ─────────────────────────────────────────────

def build_kinetic_matrix(N: int, dx: float, m: float, hbar: float) -> np.ndarray:
    """
    Kinetic energy matrix T using second-order finite differences.

    T_ij = -ℏ²/(2m) × (d²/dx²)_ij

    On an N-point grid with spacing Δx:
        Diagonal:    +2 / Δx²
        Off-diag:    -1 / Δx²
    Multiplied by -ℏ²/(2m).
    """
    coeff = hbar ** 2 / (2.0 * m * dx ** 2)
    T = np.zeros((N, N), dtype=float)
    for i in range(N):
        T[i, i] = 2.0 * coeff
        if i > 0:
            T[i, i - 1] = -coeff
        if i < N - 1:
            T[i, i + 1] = -coeff
    return T


def build_hamiltonian(N: int, dx: float, m: float, hbar: float) -> np.ndarray:
    """
    Full Hamiltonian H = T + V  for the infinite well.

    V = 0 inside the well (boundary conditions already handled by the grid
    not including the wall points).
    """
    return build_kinetic_matrix(N, dx, m, hbar)


# ── Pauli decomposition ──────────────────────────────────────────────────

def pauli_decompose(H_mat: np.ndarray, tol: float = 1e-10):
    """
    Decompose Hermitian matrix H_mat into Pauli strings.

    Returns
    -------
    labels  : list of str   — Pauli labels (Qiskit convention, label[0] = qubit n-1)
    coeffs  : np.ndarray    — real coefficients
    n_qubits: int
    """
    N = H_mat.shape[0]
    n_qubits = int(np.ceil(np.log2(N)))
    N_pad = 2 ** n_qubits

    # Pad Hamiltonian if N < 2^n_qubits
    if N < N_pad:
        H_pad = np.zeros((N_pad, N_pad), dtype=complex)
        H_pad[:N, :N] = H_mat
        # Add large energy to padded states so they don't interfere
        for i in range(N, N_pad):
            H_pad[i, i] = 1e6 * np.max(np.abs(np.diag(H_mat)))
    else:
        H_pad = H_mat.astype(complex)

    op = SparsePauliOp.from_operator(Operator(H_pad), atol=tol)
    op = op.simplify(atol=tol)

    labels = [str(p) for p in op.paulis]
    coeffs = np.real(op.coeffs)  # H is Hermitian → real coefficients

    return labels, coeffs, n_qubits


# ── Pauli permutation/phase representation ───────────────────────────────

# Single-qubit gate matrices
_I2 = np.eye(2, dtype=complex)
_X = np.array([[0, 1], [1, 0]], dtype=complex)
_Y = np.array([[0, -1j], [1j, 0]], dtype=complex)
_Z = np.array([[1, 0], [0, -1]], dtype=complex)
_GATE_MAP = {'I': _I2, 'X': _X, 'Y': _Y, 'Z': _Z}


def pauli_perm_phases(label: str):
    """
    Compute (perm, phases) arrays for Pauli string P.

    P|j⟩ = phases[j] · |perm[j]⟩  for each j in 0..N-1.

    This representation allows O(N²) unitary construction instead of O(N³).
    """
    n_q = len(label)
    N = 2 ** n_q

    # Build per-qubit permutation and phase
    # Qiskit convention: label[0] = qubit n-1 (most significant)
    qubit_perm = []
    qubit_phase = []
    for ch in reversed(label):  # iterate qubit 0 … n-1
        if ch == 'I':
            qubit_perm.append(np.array([0, 1]))
            qubit_phase.append(np.array([1.0 + 0j, 1.0 + 0j]))
        elif ch == 'X':
            qubit_perm.append(np.array([1, 0]))
            qubit_phase.append(np.array([1.0 + 0j, 1.0 + 0j]))
        elif ch == 'Y':
            qubit_perm.append(np.array([1, 0]))
            qubit_phase.append(np.array([1j, -1j]))
        elif ch == 'Z':
            qubit_perm.append(np.array([0, 1]))
            qubit_phase.append(np.array([1.0 + 0j, -1.0 + 0j]))

    perm = np.zeros(N, dtype=int)
    phases = np.ones(N, dtype=complex)

    for j in range(N):
        p = 0
        for q in range(n_q):
            bit = (j >> q) & 1
            new_bit = qubit_perm[q][bit]
            p |= (new_bit << q)
            phases[j] *= qubit_phase[q][bit]
        perm[j] = p

    return perm, phases


# ── Apply Pauli to statevector ───────────────────────────────────────────

def apply_pauli_to_sv(label: str, sv: np.ndarray) -> np.ndarray:
    """
    Compute P|sv⟩ where P is a Pauli string, WITHOUT building the full matrix.

    Uses the (perm, phases) representation. O(N) per application.
    """
    perm, phases = pauli_perm_phases(label)
    return phases * sv[perm]


def apply_pauli_exp_to_sv(label: str, theta: float,
                          sv: np.ndarray) -> np.ndarray:
    """
    Apply exp(-iθP)|sv⟩ = cos(θ)|sv⟩ - i·sin(θ)·P|sv⟩.
    """
    c = np.cos(theta)
    s = np.sin(theta)
    Psv = apply_pauli_to_sv(label, sv)
    return c * sv - 1j * s * Psv


# ── Trotter step matrix construction ────────────────────────────────────

def build_trotter_step_matrix(dt: float, labels: list, coeffs: np.ndarray,
                              n_qubits: int, hbar: float,
                              pauli_data: list | None = None,
                              order: int = 2) -> np.ndarray:
    """
    Build U_step = product of exp(-i α_k P_k dt/ℏ) for one Trotter step.

    Parameters
    ----------
    dt         : time step
    labels     : Pauli labels
    coeffs     : Pauli coefficients
    n_qubits   : number of qubits
    hbar       : reduced Planck constant
    pauli_data : precomputed list of (perm, phases) for each Pauli term
    order      : 1 for first-order, 2 for second-order Trotter

    Returns
    -------
    U_step : (N, N) unitary matrix
    """
    N = 2 ** n_qubits
    M = len(labels)

    if pauli_data is None:
        pauli_data = [pauli_perm_phases(lab) for lab in labels]

    if order == 1:
        # First order:  Π_k exp(-i coeff_k P_k dt/ℏ)
        U = np.eye(N, dtype=complex)
        for k in range(M):
            theta = coeffs[k] * dt / hbar
            perm, phases = pauli_data[k]
            # exp(-iθP) applied to each column of U
            c, s = np.cos(theta), np.sin(theta)
            U_new = c * U - 1j * s * (phases[:, None] * U[perm, :])
            U = U_new
        return U

    elif order == 2:
        # Second order (symmetric):
        # Π_k exp(-i coeff_k P_k dt/(2ℏ)) × Π_k^rev exp(-i coeff_k P_k dt/(2ℏ))
        U = np.eye(N, dtype=complex)

        # Forward sweep with dt/2
        for k in range(M):
            theta = coeffs[k] * dt / (2.0 * hbar)
            perm, phases = pauli_data[k]
            c, s = np.cos(theta), np.sin(theta)
            U = c * U - 1j * s * (phases[:, None] * U[perm, :])

        # Reverse sweep with dt/2
        for k in range(M - 1, -1, -1):
            theta = coeffs[k] * dt / (2.0 * hbar)
            perm, phases = pauli_data[k]
            c, s = np.cos(theta), np.sin(theta)
            U = c * U - 1j * s * (phases[:, None] * U[perm, :])

        return U
    else:
        raise ValueError(f"Trotter order must be 1 or 2, got {order}")


# ── Full Trotter evolution ───────────────────────────────────────────────

def trotter_evolve(sv0: np.ndarray, U_step: np.ndarray, r: int,
                   return_intermediates: bool = False,
                   n_samples: int = 200):
    """
    Evolve sv0 through r Trotter steps.

    Parameters
    ----------
    sv0                  : initial statevector
    U_step               : unitary for one Trotter step
    r                    : number of steps
    return_intermediates : if True, return list of (step_index, sv) tuples
    n_samples            : number of intermediate snapshots (if return_intermediates)

    Returns
    -------
    If return_intermediates:
        list of (step_index, sv) pairs
    Else:
        final statevector after r steps
    """
    N = len(sv0)

    if return_intermediates:
        # Diagonalize U_step once, then evaluate at arbitrary step counts
        t0 = _timer.time()
        eigvals, eigvecs = np.linalg.eig(U_step)
        sv0_eig = eigvecs.T.conj() @ sv0
        t_diag = _timer.time() - t0

        sample_steps = np.unique(
            np.concatenate(([0, r], np.linspace(0, r, n_samples).astype(int)))
        )
        sample_steps.sort()

        results = []
        for step in sample_steps:
            sv = eigvecs @ (eigvals ** step * sv0_eig)
            results.append((int(step), sv))

        return results
    else:
        # Use matrix power for final state only
        if r <= 20:
            sv = sv0.copy()
            for _ in range(r):
                sv = U_step @ sv
            return sv
        else:
            return np.linalg.matrix_power(U_step, r) @ sv0


# ── Exact discrete evolution (via diagonalization of H_mat) ──────────────

def exact_discrete_evolve(sv0: np.ndarray, H_mat: np.ndarray,
                          t: float, hbar: float) -> np.ndarray:
    """
    Exact evolution under discretized H: exp(-iHt/ℏ)|sv0⟩.

    Uses pre-diagonalization for O(N²) per time point evaluation.
    """
    eigvals, eigvecs = np.linalg.eigh(H_mat)
    sv0_eig = eigvecs.T.conj() @ sv0
    phases = np.exp(-1j * eigvals * t / hbar)
    return eigvecs @ (phases * sv0_eig)


def exact_discrete_evolve_precomputed(sv0_eig: np.ndarray,
                                       eigvals: np.ndarray,
                                       eigvecs: np.ndarray,
                                       t: float, hbar: float) -> np.ndarray:
    """
    Exact evolution using pre-diagonalized Hamiltonian.
    """
    phases = np.exp(-1j * eigvals * t / hbar)
    return eigvecs @ (phases * sv0_eig)
