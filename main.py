#!/usr/bin/env python3
"""
=============================================================================
  Quantum Simulation: 1D Infinite Potential Well
  with Trotterized Circuit Evolution
=============================================================================

  Main orchestrator — runs the full simulation pipeline:

  1. Initialize Gaussian wavepacket in an infinite potential well
  2. Compute reference dynamics via eigenstate expansion (Simpson integration)
  3. Discretize Hamiltonian on grid, decompose into Pauli strings
  4. Build Trotter-step unitary (first or second order)
  5. Evolve and compare against exact reference at multiple time snapshots
  6. Run convergence analysis (vs Trotter steps r, vs grid size N)
  7. Adaptive optimization to achieve fidelity > 0.99
  8. Generate all plots and resource tables

  All user-adjustable parameters are in the section below.
=============================================================================
"""

import numpy as np
import sys
import os
import time as _timer
from math import pi, ceil, log2, sqrt
from scipy.integrate import simpson

# ── Local modules ────────────────────────────────────────────────────────
from physics import (
    eigenenergies, eigenstates, expansion_coefficients,
    reconstruction_error, gaussian_wavepacket,
    exact_psi_grid, exact_density_grid,
    continuum_to_statevector, statevector_to_density,
)
from trotter import (
    build_hamiltonian, pauli_decompose, pauli_perm_phases,
    build_trotter_step_matrix, trotter_evolve,
    exact_discrete_evolve,
)
from circuit import (
    build_trotter_step_circuit, build_multi_step_circuit,
    resource_counts,
)
from analysis import (
    fidelity, l2_error, norm_check, energy_expectation,
    compare_at_snapshots, fidelity_vs_time,
    convergence_vs_r, convergence_vs_N,
    adaptive_optimize, validate_physics,
)
from visualization import (
    plot_initial_state, plot_circuit_diagram,
    plot_probability_evolution, plot_exact_vs_circuit,
    plot_error_vs_time, plot_convergence_r,
    plot_convergence_N, plot_resource_scaling,
    plot_physics_validation, create_animation,
)


# ==========================================================================
#  USER-ADJUSTABLE PARAMETERS
# ==========================================================================

L       = 1.0          # Well length
m       = 1.0          # Particle mass
hbar    = 1.0          # Reduced Planck constant (ℏ)
N       = 32           # Number of interior grid points (baseline)
n_max_ref = 30         # Number of eigenstates for reference dynamics
order   = 2            # Trotter order: 1 (first-order) or 2 (second-order)

# Initial Gaussian wavepacket parameters
x0      = L / 2.0      # Center
sigma   = L / 10.0     # Width
k0      = 0            # Wave number

# Simulation time: at least 5 in natural units
#   E_1 = π²ℏ²/(2mL²) ≈ 4.93 for L=m=ℏ=1
#   revival time T_rev = 4mL²/(πℏ) ≈ 1.27
#   We simulate for a few revival periods
E1      = pi ** 2 * hbar ** 2 / (2 * m * L ** 2)
T_sim   = max(5.0, 10.0 / E1)  # ≥ 5 physical time units

# Number of time snapshots for comparison
n_snapshots = 9

# Trotter step parameters (initial)
dt_H_target = 0.5      # Target dt·||H|| product for stability
r_max_practical = 200000 # Max Trotter steps

# Convergence sweep: grid sizes
N_sweep = [8, 16, 32, 64]

# Convergence sweep: Trotter step counts (auto-generated below)
# r_sweep is computed automatically

# Output directory
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "output")
os.makedirs(OUT_DIR, exist_ok=True)

# Simpson integration grid points
simpson_grid_points = 2001

# ==========================================================================
#  SIMULATION BEGINS
# ==========================================================================

print("=" * 72)
print("  Quantum Simulation: 1D Infinite Potential Well")
print("  Trotterized Circuit Evolution")
print("=" * 72)
print()

# ── 1. GRID & INITIAL STATE ─────────────────────────────────────────────
print("─── 1. Grid & Initial State ─────────────────────────────────────")

n_qubits = int(ceil(log2(N)))
N_pad = 2 ** n_qubits  # padded size for qubit register
dx = L / (N + 1)
x_grid = np.array([(j + 1) * dx for j in range(N)])

print(f"  L = {L},  m = {m},  ℏ = {hbar}")
print(f"  N = {N} grid points,  n_qubits = {n_qubits},  N_pad = {N_pad}")
print(f"  Δx = {dx:.6f}")
print(f"  Grid: [{x_grid[0]:.4f}, ..., {x_grid[-1]:.4f}]")

# Dense grid for Simpson integration
x_dense = np.linspace(0, L, simpson_grid_points)

# Initial wavepacket
def psi_init_func(x):
    return gaussian_wavepacket(x, L, x0, sigma, k0)

psi_init_dense = psi_init_func(x_dense)
psi_init_grid = psi_init_func(x_grid)
sv0 = continuum_to_statevector(psi_init_grid, dx)

# Pad to 2^n_qubits
if len(sv0) < N_pad:
    sv0_full = np.zeros(N_pad, dtype=complex)
    sv0_full[:len(sv0)] = sv0
    sv0 = sv0_full
    sv0 /= np.linalg.norm(sv0)

print(f"  ||sv0|| = {np.linalg.norm(sv0):.12f}")
print(f"  x0 = {x0:.4f},  σ = {sigma:.4f},  k0 = {k0:.4f}")
print()

# ── 2. REFERENCE DYNAMICS ───────────────────────────────────────────────
print("─── 2. Reference Dynamics (Eigenstate Expansion) ────────────────")

phi_dense = eigenstates(n_max_ref, x_dense, L)
cn = expansion_coefficients(psi_init_func, n_max_ref, L, simpson_grid_points)
En = eigenenergies(n_max_ref, L, m, hbar)

# Reconstruction check
recon_err = reconstruction_error(cn, phi_dense, psi_init_dense, x_dense)
print(f"  n_max_ref = {n_max_ref}")
print(f"  Reconstruction error: {recon_err:.4e}")
if recon_err > 0.01:
    print("  ⚠ Consider increasing n_max_ref!")

# Check c_n convergence
cn_mag = np.abs(cn)
print(f"  |c_n| — max: {cn_mag.max():.6f},  "
      f"last 5 mean: {cn_mag[-5:].mean():.2e}")
print(f"  Σ|c_n|² = {np.sum(cn_mag**2):.8f}  (should ≈ 1)")

# Eigenstates on simulation grid
phi_grid = eigenstates(n_max_ref, x_grid, L)

# Verify reference at t=0
sv_ref0_cont = exact_psi_grid(0.0, cn, En, phi_grid, hbar)
sv_ref0 = continuum_to_statevector(sv_ref0_cont, dx)
if len(sv_ref0) < N_pad:
    tmp = np.zeros(N_pad, dtype=complex)
    tmp[:len(sv_ref0)] = sv_ref0
    sv_ref0 = tmp
    sv_ref0 /= np.linalg.norm(sv_ref0)
fid_init = fidelity(sv0, sv_ref0)
print(f"  Fidelity(sv0, ref_sv0) = {fid_init:.12f}")
print()

# ── 3. HAMILTONIAN & PAULI DECOMPOSITION ────────────────────────────────
print("─── 3. Hamiltonian & Pauli Decomposition ────────────────────────")

H_mat = build_hamiltonian(N, dx, m, hbar)

# Pad Hamiltonian for qubit space
if N < N_pad:
    H_pad = np.zeros((N_pad, N_pad), dtype=complex)
    H_pad[:N, :N] = H_mat
    big_E = 1e6 * np.max(np.abs(np.diag(H_mat)))
    for i in range(N, N_pad):
        H_pad[i, i] = big_E
    H_full = H_pad
else:
    H_full = H_mat.astype(complex)

H_norm = np.linalg.norm(H_full, ord=2)
print(f"  ||H|| = {H_norm:.4f}")

# Diagonalize for exact discrete evolution
print("  Diagonalizing H_full ...")
t_diag_start = _timer.time()
H_eigvals, H_eigvecs = np.linalg.eigh(H_full)
sv0_eig = H_eigvecs.T.conj() @ sv0
print(f"  Done in {_timer.time() - t_diag_start:.2f}s")

# Fidelity: continuum ref vs exact discrete at t=0
sv_exact0 = H_eigvecs @ (np.exp(-1j * H_eigvals * 0.0 / hbar) * sv0_eig)
print(f"  Fidelity(sv0, exact_discrete(0)) = {fidelity(sv0, sv_exact0):.12f}")

# Pauli decomposition
print("  Computing Pauli decomposition ...")
t_pauli_start = _timer.time()
labels, coeffs, nq_check = pauli_decompose(H_mat)
M = len(labels)
print(f"  {M} Pauli terms  ({_timer.time() - t_pauli_start:.2f}s)")

# Precompute perm/phases
print("  Precomputing Pauli matrix representations ...")
t_pp_start = _timer.time()
pauli_data = [pauli_perm_phases(lab) for lab in labels]
print(f"  Done in {_timer.time() - t_pp_start:.2f}s")

# Verify decomposition
H_recon = np.zeros((N_pad, N_pad), dtype=complex)
for k in range(M):
    perm, phases = pauli_data[k]
    for i in range(N_pad):
        H_recon[i, perm[i]] += coeffs[k] * phases[i]
decomp_err = np.linalg.norm(H_recon - H_full) / np.linalg.norm(H_full)
print(f"  Decomposition relative error: {decomp_err:.3e}")
del H_recon
print()

# ── 4. TROTTER STEP SIZING ──────────────────────────────────────────────
print("─── 4. Trotter Step Sizing ──────────────────────────────────────")

T_total = T_sim
r_needed = int(ceil(H_norm * T_total / dt_H_target))
if r_needed > r_max_practical:
    T_total = r_max_practical * dt_H_target / H_norm
    r_needed = r_max_practical
    print(f"  ⚠ Capped T_sim to {T_total:.4f} to stay within r_max={r_max_practical}")

r_main = r_needed
dt_main = T_total / r_main

print(f"  T_sim = {T_total:.6f}")
print(f"  r_main = {r_main}")
print(f"  dt = {dt_main:.6e}")
print(f"  dt·||H|| = {dt_main * H_norm:.4f}")
print()

# ── 5. BUILD TROTTER STEP ───────────────────────────────────────────────
print("─── 5. Building Trotter Step Matrix ─────────────────────────────")

t_build_start = _timer.time()
U_step = build_trotter_step_matrix(dt_main, labels, coeffs,
                                    n_qubits, hbar,
                                    pauli_data, order)
t_build = _timer.time() - t_build_start
print(f"  Built in {t_build:.2f}s")
print(f"  Unitarity check: ||U†U - I|| = "
      f"{np.linalg.norm(U_step.T.conj() @ U_step - np.eye(N_pad)):.3e}")
print()

# ── 6. SNAPSHOT COMPARISON ──────────────────────────────────────────────
print("─── 6. Snapshot Comparison ──────────────────────────────────────")

snapshot_times = np.linspace(0, T_total, n_snapshots)
snap_data = compare_at_snapshots(sv0, H_full, U_step, r_main,
                                  snapshot_times, T_total, hbar,
                                  H_eigvals, H_eigvecs)

print(f"\n{'Time':>10s}  {'Step':>6s}  {'Fidelity':>12s}  {'L2 Error':>12s}  "
      f"{'||ψ||²_exact':>12s}  {'||ψ||²_trot':>12s}  {'⟨H⟩_exact':>12s}  {'⟨H⟩_trot':>12s}")
print("-" * 98)
for snap in snap_data:
    print(f"{snap['t']:10.4f}  {snap['step']:6d}  {snap['fidelity']:12.8f}  "
          f"{snap['l2_error']:12.4e}  {snap['norm_exact']:12.8f}  "
          f"{snap['norm_trotter']:12.8f}  {snap['energy_exact']:12.4f}  "
          f"{snap['energy_trotter']:12.4f}")

min_fid = min(s['fidelity'] for s in snap_data)
max_l2 = max(s['l2_error'] for s in snap_data)
print(f"\n  Min fidelity: {min_fid:.8f}")
print(f"  Max L2 error: {max_l2:.4e}")
print()

# ── 7. ADAPTIVE OPTIMIZATION ────────────────────────────────────────────
print("─── 7. Adaptive Optimization ────────────────────────────────────")

if min_fid < 0.99 or max_l2 > 0.01:
    print("  Accuracy targets not met. Running adaptive optimization ...")
    opt_r, opt_fid, opt_l2 = adaptive_optimize(
        sv0, H_full, T_total, hbar,
        labels, coeffs, n_qubits,
        target_fidelity=0.99, target_l2=0.01,
        order=order, r_start=r_main, r_max=r_max_practical
    )
    # Rebuild with optimal r
    if opt_fid > min_fid:
        print(f"\n  Switching to optimized r = {opt_r}")
        r_main = opt_r
        dt_main = T_total / r_main
        U_step = build_trotter_step_matrix(dt_main, labels, coeffs,
                                            n_qubits, hbar,
                                            pauli_data, order)
        # Recompute snapshots
        snap_data = compare_at_snapshots(sv0, H_full, U_step, r_main,
                                          snapshot_times, T_total, hbar,
                                          H_eigvals, H_eigvecs)
        min_fid = min(s['fidelity'] for s in snap_data)
        max_l2 = max(s['l2_error'] for s in snap_data)
        print(f"  After optimization — Min F: {min_fid:.8f}, Max L2: {max_l2:.4e}")
else:
    print("  ✓ Accuracy targets already met!")
    print(f"    Min fidelity = {min_fid:.8f} (target > 0.99)")
    print(f"    Max L2 error = {max_l2:.4e} (target < 0.01)")
print()

# ── 8. CIRCUIT & RESOURCE COUNTING ──────────────────────────────────────
print("─── 8. Circuit Construction & Resources ─────────────────────────")

qc_step = build_trotter_step_circuit(dt_main, labels, coeffs,
                                      n_qubits, hbar, order)
qc_multi = build_multi_step_circuit(dt_main, labels, coeffs,
                                     n_qubits, hbar, 3, order)

print(f"  One Trotter step: {qc_step.size()} gates, depth = {qc_step.depth()}")
print(f"  3-step circuit:   {qc_multi.size()} gates, depth = {qc_multi.depth()}")

res = resource_counts(labels, coeffs, n_qubits, r_main, order)
print(f"\n  ╔══════════════════════════════════════════════════╗")
print(f"  ║            RESOURCE ANALYSIS                     ║")
print(f"  ╠══════════════════════════════════════════════════╣")
print(f"  ║  Qubits:        {res['n_qubits']:>8d}                       ║")
print(f"  ║  Pauli terms:   {res['n_terms']:>8d}                       ║")
print(f"  ║  Trotter order: {res['trotter_order']:>8d}                       ║")
print(f"  ║  Trotter steps: {res['r_steps']:>8d}                       ║")
print(f"  ╟──────────────────────────────────────────────────╢")
print(f"  ║  CNOT/step:     {res['cnot_per_step']:>8d}                       ║")
print(f"  ║  1q-gate/step:  {res['oneq_per_step']:>8d}                       ║")
print(f"  ║  Depth/step:    {res['depth_per_step']:>8d}                       ║")
print(f"  ╟──────────────────────────────────────────────────╢")
print(f"  ║  Total CNOT:    {res['total_cnot']:>8,d}                       ║")
print(f"  ║  Total 1q:      {res['total_oneq']:>8,d}                       ║")
print(f"  ║  Total depth:   {res['total_depth']:>8,d}                       ║")
print(f"  ╚══════════════════════════════════════════════════╝")
print()

# ── 9. FIDELITY VS TIME ─────────────────────────────────────────────────
print("─── 9. Fidelity vs Time ─────────────────────────────────────────")

t_fid_start = _timer.time()
times_fid, fids_arr, l2s_arr = fidelity_vs_time(
    sv0, H_full, U_step, r_main, T_total, hbar, n_samples=200)
t_fid = _timer.time() - t_fid_start
print(f"  Computed in {t_fid:.2f}s")
print(f"  Fidelity range: [{fids_arr.min():.8f}, {fids_arr.max():.8f}]")
print(f"  L2 error range: [{l2s_arr.min():.4e}, {l2s_arr.max():.4e}]")
print()

# ── 10. CONVERGENCE vs r ────────────────────────────────────────────────
print("─── 10. Convergence vs Trotter Steps r ──────────────────────────")

# Build sweep from geometric spacing
r_min_sweep = max(10, r_main // 20)
r_max_sweep = min(r_max_practical, r_main * 3)
r_sweep = sorted(set(
    [int(round(x)) for x in np.geomspace(r_min_sweep, r_max_sweep, 12)]
    + [r_main]
))
print(f"  r_sweep = {r_sweep}")

conv_r_data = convergence_vs_r(sv0, H_full, T_total, hbar,
                                labels, coeffs, n_qubits,
                                r_sweep, order)
print()

# ── 11. CONVERGENCE vs N ────────────────────────────────────────────────
print("─── 11. Convergence vs Grid Size N ──────────────────────────────")

conv_N_data = convergence_vs_N(
    N_sweep, L, m, hbar, T_total,
    n_max_ref=n_max_ref, order=order,
    x0=x0, sigma=sigma, k0=k0
)
print()

# ── 12. RESOURCE SCALING ────────────────────────────────────────────────
print("─── 12. Resource Scaling ────────────────────────────────────────")

resource_data = []
for nd in conv_N_data:
    nq_val = nd['n_qubits']
    N_val = nd['N']
    dx_val = L / (N_val + 1)
    H_tmp = build_hamiltonian(N_val, dx_val, m, hbar)
    labs_tmp, cfs_tmp, nq_tmp = pauli_decompose(H_tmp)
    r_val = nd.get('r', r_main)
    rc = resource_counts(labs_tmp, cfs_tmp, nq_tmp, r_val, order)
    rc['N'] = N_val
    resource_data.append(rc)
    print(f"  N={N_val:4d}: {rc['n_qubits']}q, {rc['n_terms']} terms, "
          f"CNOT/step={rc['cnot_per_step']}, total_CNOT={rc['total_cnot']:,}")
print()

# ── 13. PHYSICS VALIDATION ──────────────────────────────────────────────
print("─── 13. Physics Validation ─────────────────────────────────────")

phys_val = validate_physics(sv0, H_full, U_step, r_main, T_total, hbar)
norm_min = phys_val['norms'].min()
norm_max = phys_val['norms'].max()
E_mean = phys_val['energies'].mean()
E_var = (phys_val['energies'].max() - phys_val['energies'].min()) / abs(E_mean) * 100

print(f"  Norm range:   [{norm_min:.8f}, {norm_max:.8f}]  (target: 1.0)")
print(f"  ⟨H⟩ mean:     {E_mean:.6f}")
print(f"  ⟨H⟩ rel var:  {E_var:.4f}%  (target: < 1%)")
print()

# ── 14. GENERATE ALL PLOTS ──────────────────────────────────────────────
print("─── 14. Generating Plots ────────────────────────────────────────")

# Need x_grid for N physical points (not padded)
x_plot = x_grid[:N]

# 1. Initial state
plot_initial_state(x_plot, sv0[:N], dx, OUT_DIR)

# 2. Circuit diagram (Demo with N=8 for clean gate-level synthesis)
print("  Generating N=8 demo circuit for gate-level visualization...")
N_demo = 8
dx_demo = L / (N_demo + 1)
H_demo = build_hamiltonian(N_demo, dx_demo, m, hbar)
labs_demo, coeffs_demo, nq_demo = pauli_decompose(H_demo)
# Build one Trotter step (second order)
qc_demo = build_trotter_step_circuit(dt_main, labs_demo, coeffs_demo, 
                                     nq_demo, hbar, order)
plot_circuit_diagram(qc_demo, 1, OUT_DIR, labs_demo, coeffs_demo, nq_demo)

# 3. Probability evolution
plot_probability_evolution(x_plot, snap_data, dx, OUT_DIR)

# 4. Exact vs Circuit
plot_exact_vs_circuit(x_plot, snap_data, dx, OUT_DIR)

# 5. Error vs time
plot_error_vs_time(times_fid, fids_arr, l2s_arr, OUT_DIR)

# 6a. Convergence vs r
plot_convergence_r(conv_r_data, order, OUT_DIR)

# 6b. Convergence vs N
if len(conv_N_data) > 1:
    plot_convergence_N(conv_N_data, OUT_DIR)

# 7. Resource scaling
if len(resource_data) > 1:
    plot_resource_scaling(resource_data, OUT_DIR)

# 8. Physics validation
plot_physics_validation(phys_val, OUT_DIR)

print()

# ── 15. ANIMATION ───────────────────────────────────────────────────────
print("─── 15. Generating Animation (GIF) ──────────────────────────────")

# Generate dense snapshots for smooth animation
n_frames = 50
print(f"  Computing {n_frames} frames for smooth animation ...")
# Use linearly spaced times including start and end
anim_times = np.linspace(0, T_total, n_frames)
# Re-use comparison function to get exact vs trotter states at these times
anim_data = compare_at_snapshots(
    sv0, H_full, U_step, r_main, anim_times, T_total, hbar
)

create_animation(x_plot, anim_data, dx, OUT_DIR)
print()

# ── 16. FINAL SUMMARY ───────────────────────────────────────────────────
print("=" * 72)
print("  SIMULATION COMPLETE — SUMMARY")
print("=" * 72)
print(f"  System:          1D Infinite Potential Well, L = {L}")
print(f"  Grid:            N = {N},  n_qubits = {n_qubits}")
print(f"  Trotter order:   {order}")
print(f"  Trotter steps:   {r_main}")
print(f"  Time step dt:    {dt_main:.6e}")
print(f"  Simulation time: {T_total:.6f}")
print(f"  Min fidelity:    {min_fid:.8f}  {'✓' if min_fid >= 0.99 else '✗'}")
print(f"  Max L2 error:    {max_l2:.4e}  {'✓' if max_l2 <= 0.01 else '✗'}")
print(f"  Norm conserved:  [{norm_min:.6f}, {norm_max:.6f}]")
print(f"  Energy conserv:  {E_var:.4f}% variation")
print(f"  Output:          {OUT_DIR}/")
print("=" * 72)
