#!/usr/bin/env python3
"""
circuit.py — Qiskit Circuit Construction & Resource Counting
=============================================================

Builds Qiskit QuantumCircuit objects for Trotter steps using parity-gadget
decomposition of Pauli exponentials. These circuits are used for:
  1. Resource counting (CNOT, 1q gates, depth)
  2. Circuit diagram visualization

The actual time-critical evolution is done via dense matrix operations
in trotter.py for performance.
"""

import numpy as np
from math import pi
from qiskit import QuantumCircuit


def pauli_exp_circuit(label: str, theta: float, n_q: int) -> QuantumCircuit:
    """
    Build quantum circuit for exp(-iθP) using the CNOT-staircase parity gadget.

    For a Pauli string P = P_{n-1} ⊗ ... ⊗ P_0:
    1. Apply basis-change gates (H for X, Sdg+H for Y) on non-I qubits
    2. CNOT staircase to compute parity
    3. Rz(2θ) on last non-I qubit
    4. Reverse CNOT staircase
    5. Reverse basis-change gates

    Parameters
    ----------
    label : str — Pauli label (Qiskit convention: label[0] = qubit n-1)
    theta : float — rotation angle
    n_q   : int — total number of qubits
    """
    qc = QuantumCircuit(n_q)

    # Find non-identity qubit positions
    # Qiskit convention: label[0] = qubit n_q-1, label[-1] = qubit 0
    active_qubits = []
    for i, ch in enumerate(label):
        qubit = n_q - 1 - i  # map label position to qubit index
        if ch != 'I':
            active_qubits.append((qubit, ch))

    if not active_qubits:
        # All identity — just global phase
        qc.global_phase -= theta
        return qc

    # Sort by qubit index
    active_qubits.sort(key=lambda x: x[0])
    qubits = [q for q, _ in active_qubits]
    gates = [g for _, g in active_qubits]

    # Step 1: Basis change
    for q, g in zip(qubits, gates):
        if g == 'X':
            qc.h(q)
        elif g == 'Y':
            qc.sdg(q)
            qc.h(q)
        # Z and I need no basis change

    # Step 2: CNOT staircase
    for i in range(len(qubits) - 1):
        qc.cx(qubits[i], qubits[i + 1])

    # Step 3: Rz rotation on last active qubit
    qc.rz(2.0 * theta, qubits[-1])

    # Step 4: Reverse CNOT staircase
    for i in range(len(qubits) - 2, -1, -1):
        qc.cx(qubits[i], qubits[i + 1])

    # Step 5: Reverse basis change
    for q, g in zip(qubits, gates):
        if g == 'X':
            qc.h(q)
        elif g == 'Y':
            qc.h(q)
            qc.s(q)

    return qc


def build_trotter_step_circuit(dt: float, labels: list,
                                coeffs: np.ndarray,
                                n_qubits: int, hbar: float,
                                order: int = 2) -> QuantumCircuit:
    """
    Build one complete Trotter step as a QuantumCircuit.

    Parameters
    ----------
    dt       : time step
    labels   : Pauli labels
    coeffs   : Pauli coefficients
    n_qubits : number of qubits
    hbar     : reduced Planck constant
    order    : Trotter order (1 or 2)
    """
    qc = QuantumCircuit(n_qubits)
    M = len(labels)

    if order == 1:
        for k in range(M):
            theta = coeffs[k] * dt / hbar
            sub = pauli_exp_circuit(labels[k], theta, n_qubits)
            qc.compose(sub, inplace=True)

    elif order == 2:
        # Forward with dt/2
        for k in range(M):
            theta = coeffs[k] * dt / (2.0 * hbar)
            sub = pauli_exp_circuit(labels[k], theta, n_qubits)
            qc.compose(sub, inplace=True)
        # Reverse with dt/2
        for k in range(M - 1, -1, -1):
            theta = coeffs[k] * dt / (2.0 * hbar)
            sub = pauli_exp_circuit(labels[k], theta, n_qubits)
            qc.compose(sub, inplace=True)

    return qc


def build_multi_step_circuit(dt: float, labels: list,
                              coeffs: np.ndarray,
                              n_qubits: int, hbar: float,
                              n_steps: int = 3,
                              order: int = 2) -> QuantumCircuit:
    """
    Build circuit with n_steps Trotter steps (for visualization).
    Includes barriers between steps for clarity.
    """
    qc = QuantumCircuit(n_qubits, name="Trotter Evolution")
    step_qc = build_trotter_step_circuit(dt, labels, coeffs,
                                          n_qubits, hbar, order)
    for i in range(n_steps):
        qc.compose(step_qc, inplace=True)
        if i < n_steps - 1:
            qc.barrier()
    return qc


# ── Resource counting ────────────────────────────────────────────────────

def resource_counts(labels: list, coeffs: np.ndarray, n_qubits: int,
                    r: int, order: int = 2) -> dict:
    """
    Compute gate resource counts for the Trotterized simulation.

    Returns a dict with:
        n_qubits, n_terms, trotter_order, r_steps,
        cnot_per_step, oneq_per_step, depth_per_step,
        total_cnot, total_oneq, total_depth
    """
    M = len(labels)
    multiplier = 2 if order == 2 else 1  # second-order doubles the terms

    cnot_per_step = 0
    oneq_per_step = 0
    depth_per_step = 0

    for k in range(M):
        label = labels[k]
        # Count non-identity qubits
        active = sum(1 for c in label if c != 'I')
        n_xy = sum(1 for c in label if c in ('X', 'Y'))

        if active == 0:
            continue

        # CNOTs: 2*(active-1) per term (staircase + reverse)
        cnots = 0 if active <= 1 else 2 * (active - 1)
        # 1q gates: 2*n_xy (basis change + reverse) + 1 (Rz)
        oneq = 2 * n_xy + 1
        # Depth contribution
        d = (1 if n_xy > 0 else 0) + (2 * (active - 1) if active >= 2 else 0) + 1 + (1 if n_xy > 0 else 0)

        cnot_per_step += cnots * multiplier
        oneq_per_step += oneq * multiplier
        depth_per_step += d * multiplier

    return {
        'n_qubits': n_qubits,
        'n_terms': M,
        'trotter_order': order,
        'r_steps': r,
        'cnot_per_step': cnot_per_step,
        'oneq_per_step': oneq_per_step,
        'depth_per_step': depth_per_step,
        'total_cnot': r * cnot_per_step,
        'total_oneq': r * oneq_per_step,
        'total_depth': r * depth_per_step,
    }


def resource_scaling(labels: list, coeffs: np.ndarray,
                     N_values: list, r_values: list,
                     m: float, hbar: float, L: float,
                     order: int = 2) -> list:
    """
    Compute resource counts for multiple grid sizes N.

    For each N, rebuilds the Hamiltonian and Pauli decomposition.
    Returns list of resource dicts.
    """
    from trotter import build_hamiltonian, pauli_decompose

    results = []
    for N_val, r_val in zip(N_values, r_values):
        n_q = int(np.ceil(np.log2(N_val)))
        dx = L / (N_val + 1)
        H = build_hamiltonian(N_val, dx, m, hbar)
        labs, cfs, nq = pauli_decompose(H)
        res = resource_counts(labs, cfs, nq, r_val, order)
        res['N'] = N_val
        results.append(res)
    return results
