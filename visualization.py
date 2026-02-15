#!/usr/bin/env python3
"""
visualization.py — Publication-Quality Matplotlib Plots
========================================================

Generates all required visualizations:
    1. Initial state
    2. Circuit diagram (2-3 Trotter steps)
    3. Probability evolution (multi-panel)
    4. Exact vs Circuit comparison (6+ snapshots)
    5. Error vs time (fidelity & L2)
    6. Convergence plots (accuracy vs N, accuracy vs dt/r)
    7. Resource scaling (gates/qubits vs N)
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.animation import FuncAnimation, PillowWriter
import os

from physics import statevector_to_density


# ── Style setup ──────────────────────────────────────────────────────────

def _setup_style():
    plt.rcParams.update({
        'font.size': 11,
        'axes.titlesize': 13,
        'axes.labelsize': 12,
        'xtick.labelsize': 10,
        'ytick.labelsize': 10,
        'legend.fontsize': 9,
        'figure.dpi': 150,
        'savefig.dpi': 150,
        'savefig.bbox': 'tight',
    })


# ── 1. Initial state ─────────────────────────────────────────────────────

def plot_initial_state(x_grid, sv0, dx, out_dir):
    """Plot |ψ(x,0)|² on the discretized grid."""
    _setup_style()
    fig, ax = plt.subplots(figsize=(10, 5))

    density = statevector_to_density(sv0, dx)
    ax.fill_between(x_grid, density, alpha=0.3, color='#2196F3')
    ax.plot(x_grid, density, 'o-', color='#1565C0', markersize=3,
            linewidth=1.5, label=r'$|\psi(x,0)|^2$')

    ax.set_xlabel('Position $x$')
    ax.set_ylabel(r'Probability Density $|\psi(x)|^2$')
    ax.set_title('Initial State — Gaussian Wavepacket in Infinite Well')
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(x_grid[0] - 0.02, x_grid[-1] + 0.02)

    path = os.path.join(out_dir, 'initial_state.png')
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


# ── 2. Circuit diagram ──────────────────────────────────────────────────

def plot_circuit_diagram(qc, n_steps_show, out_dir,
                         labels=None, coeffs=None, n_qubits=None):
    """
    Draw a schematic circuit diagram showing gate-level synthesis.
    Uses Qiskit's matplotlib drawer.
    """
    _setup_style()
    print("  Generating gate-level circuit diagram...")

    try:
        # Try Qiskit's built-in drawing with gate-level detail
        # fold=-1 disables wrapping (wide image), fold=20 wraps
        # For gate synthesis, a wide image or moderate fold is meaningful.
        # We'll use fold=30 to make it readable in a document layout.
        style = {
            'fontsize': 9,
            'subfontsize': 8,
            'showindex': True,
            'backgroundcolor': '#FFFFFF'
        }
        fig = qc.draw(output='mpl', style=style, fold=40)
        
        path = os.path.join(out_dir, 'circuit_diagram.png')
        fig.savefig(path, dpi=150, bbox_inches='tight')
        plt.close(fig)
        print(f"  Saved {path}")
        return path
    except Exception as e:
        print(f"  ⚠ Failed to draw circuit with Qiskit MPL: {e}")
        # Fallback to text if MPL fails
        try:
            filename = os.path.join(out_dir, 'circuit_diagram.txt')
            print(f"  Attempting text drawer fallback -> {filename}")
            text_draw = qc.draw(output='text')
            with open(filename, 'w') as f:
                f.write(str(text_draw))
            print(f"  Saved {filename}")
        except Exception as e2:
            print(f"  ⚠ Text drawer also failed: {e2}")
        return None


# ── 3. Probability evolution ────────────────────────────────────────────

def plot_probability_evolution(x_grid, snapshot_data, dx, out_dir):
    """
    Multi-panel plot showing |ψ(x,t)|² (Trotter) at different times.
    """
    _setup_style()
    n_snap = len(snapshot_data)
    ncols = 3
    nrows = max(1, (n_snap + ncols - 1) // ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows),
                             squeeze=False)
    axes = axes.flatten()

    for idx, snap in enumerate(snapshot_data):
        ax = axes[idx]
        sv = snap['sv_trotter']
        density = statevector_to_density(sv, dx)

        ax.fill_between(x_grid, density, alpha=0.3, color='#FF9800')
        ax.plot(x_grid, density, '-', color='#E65100', linewidth=1.5)
        ax.set_title(f"t = {snap['t']:.4f}", fontsize=11)
        ax.set_xlabel('$x$')
        ax.set_ylabel(r"$|\psi|^2$")
        ax.grid(True, alpha=0.2)

    # Hide unused axes
    for idx in range(n_snap, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle('Probability Evolution (Trotter Circuit)', fontsize=14, y=1.02)
    fig.tight_layout()
    path = os.path.join(out_dir, 'probability_snapshots.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


# ── 4. Exact vs Circuit comparison ──────────────────────────────────────

def plot_exact_vs_circuit(x_grid, snapshot_data, dx, out_dir):
    """
    Multi-panel comparison of |ψ_exact(x,t)|² vs |ψ_circuit(x,t)|².
    """
    _setup_style()
    n_snap = len(snapshot_data)
    ncols = 3
    nrows = max(1, (n_snap + ncols - 1) // ncols)

    fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows),
                             squeeze=False)
    axes = axes.flatten()

    for idx, snap in enumerate(snapshot_data):
        ax = axes[idx]
        rho_exact = statevector_to_density(snap['sv_exact'], dx)
        rho_trot = statevector_to_density(snap['sv_trotter'], dx)

        ax.plot(x_grid, rho_exact, '-', color='#1565C0', linewidth=2.0,
                label='Exact', alpha=0.9)
        ax.plot(x_grid, rho_trot, '--', color='#E65100', linewidth=1.5,
                label='Trotter')
        ax.fill_between(x_grid, np.abs(rho_exact - rho_trot),
                        alpha=0.15, color='red', label='|Diff|')

        ax.set_title(f"t = {snap['t']:.4f}  |  F = {snap['fidelity']:.6f}",
                     fontsize=10)
        ax.set_xlabel('$x$')
        ax.set_ylabel(r"$|\psi|^2$")
        ax.legend(loc='upper right', fontsize=8)
        ax.grid(True, alpha=0.2)

    for idx in range(n_snap, len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle('Exact vs Trotter Circuit — Probability Density',
                 fontsize=14, y=1.02)
    fig.tight_layout()
    path = os.path.join(out_dir, 'exact_vs_circuit.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


# ── 5. Error vs time ────────────────────────────────────────────────────

def plot_error_vs_time(times, fidelities, l2_errors, out_dir):
    """Fidelity and L2 error vs time (two-panel)."""
    _setup_style()
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)

    # Fidelity
    ax1.plot(times, fidelities, '-', color='#2E7D32', linewidth=1.5)
    ax1.axhline(0.99, color='red', linestyle='--', alpha=0.5,
                label='Target F=0.99')
    ax1.set_ylabel('Fidelity $F$')
    ax1.set_title('Fidelity vs Time')
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(min(0.98, min(fidelities) - 0.005), 1.001)

    # L2 Error
    ax2.semilogy(times, l2_errors, '-', color='#C62828', linewidth=1.5)
    ax2.axhline(0.01, color='blue', linestyle='--', alpha=0.5,
                label='Target L2=0.01')
    ax2.set_xlabel('Time $t$')
    ax2.set_ylabel('L2 Error')
    ax2.set_title('L2 Error vs Time')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    path = os.path.join(out_dir, 'error_vs_time.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


# ── 6a. Convergence vs Trotter steps ────────────────────────────────────

def plot_convergence_r(conv_data, order, out_dir):
    """Plot fidelity and L2 error vs number of Trotter steps r."""
    _setup_style()
    r_vals = [d['r'] for d in conv_data]
    fids = [d['fidelity'] for d in conv_data]
    l2s = [d['l2_error'] for d in conv_data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.semilogx(r_vals, fids, 'o-', color='#1565C0', markersize=5)
    ax1.axhline(0.99, color='red', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Trotter Steps $r$')
    ax1.set_ylabel('Fidelity')
    ax1.set_title(f'Fidelity vs Trotter Steps (Order {order})')
    ax1.grid(True, alpha=0.3)

    ax2.loglog(r_vals, l2s, 's-', color='#C62828', markersize=5)
    ax2.axhline(0.01, color='blue', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Trotter Steps $r$')
    ax2.set_ylabel('L2 Error')
    ax2.set_title(f'L2 Error vs Trotter Steps (Order {order})')
    ax2.grid(True, alpha=0.3)

    # Add power-law fit line
    if len(r_vals) > 2:
        log_r = np.log(r_vals)
        log_l2 = np.log(l2s)
        mask = np.isfinite(log_l2)
        if np.sum(mask) > 2:
            p = np.polyfit(log_r[mask], log_l2[mask], 1)
            ax2.text(0.05, 0.95,
                     f'Slope ≈ {p[0]:.2f}  (expect -{order})',
                     transform=ax2.transAxes, fontsize=10,
                     verticalalignment='top',
                     bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    fig.tight_layout()
    path = os.path.join(out_dir, 'convergence_dt.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


# ── 6b. Convergence vs grid size N ──────────────────────────────────────

def plot_convergence_N(conv_N_data, out_dir):
    """Plot fidelity vs grid size N."""
    _setup_style()
    Ns = [d['N'] for d in conv_N_data]
    fids = [d['fidelity'] for d in conv_N_data]
    l2s = [d['l2_error'] for d in conv_N_data]
    nqs = [d['n_qubits'] for d in conv_N_data]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.semilogx(Ns, fids, 'o-', color='#2E7D32', markersize=6)
    ax1.axhline(0.99, color='red', linestyle='--', alpha=0.5)
    ax1.set_xlabel('Grid Points $N$')
    ax1.set_ylabel('Fidelity')
    ax1.set_title('Fidelity vs Grid Size')
    ax1.grid(True, alpha=0.3)
    for n, nq, f in zip(Ns, nqs, fids):
        ax1.annotate(f'{nq}q', (n, f), textcoords="offset points",
                     xytext=(0, 10), ha='center', fontsize=8, color='gray')

    ax2.loglog(Ns, l2s, 's-', color='#C62828', markersize=6)
    ax2.axhline(0.01, color='blue', linestyle='--', alpha=0.5)
    ax2.set_xlabel('Grid Points $N$')
    ax2.set_ylabel('L2 Error')
    ax2.set_title('L2 Error vs Grid Size')
    ax2.grid(True, alpha=0.3)

    fig.tight_layout()
    path = os.path.join(out_dir, 'convergence_N.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


# ── 7. Resource scaling ─────────────────────────────────────────────────

def plot_resource_scaling(resource_data, out_dir):
    """
    Plot gate counts and qubit numbers vs grid size N.
    """
    _setup_style()
    Ns = [d['N'] for d in resource_data]
    nqs = [d['n_qubits'] for d in resource_data]
    cnots = [d['total_cnot'] for d in resource_data]
    depths = [d['total_depth'] for d in resource_data]
    terms = [d['n_terms'] for d in resource_data]

    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

    # Qubits vs N
    axes[0, 0].plot(Ns, nqs, 'o-', color='#7B1FA2', markersize=6)
    axes[0, 0].set_xlabel('Grid Points $N$')
    axes[0, 0].set_ylabel('Qubits')
    axes[0, 0].set_title('Qubits Required')
    axes[0, 0].grid(True, alpha=0.3)

    # Pauli terms vs N
    axes[0, 1].loglog(Ns, terms, 's-', color='#00695C', markersize=6)
    axes[0, 1].set_xlabel('Grid Points $N$')
    axes[0, 1].set_ylabel('Pauli Terms')
    axes[0, 1].set_title('Hamiltonian Pauli Terms')
    axes[0, 1].grid(True, alpha=0.3)

    # Total CNOTs vs N
    axes[1, 0].loglog(Ns, cnots, 'D-', color='#E65100', markersize=6)
    axes[1, 0].set_xlabel('Grid Points $N$')
    axes[1, 0].set_ylabel('Total CNOT Gates')
    axes[1, 0].set_title('Total CNOT Count')
    axes[1, 0].grid(True, alpha=0.3)

    # Total depth vs N
    axes[1, 1].loglog(Ns, depths, '^-', color='#1565C0', markersize=6)
    axes[1, 1].set_xlabel('Grid Points $N$')
    axes[1, 1].set_ylabel('Total Circuit Depth')
    axes[1, 1].set_title('Total Circuit Depth')
    axes[1, 1].grid(True, alpha=0.3)

    fig.suptitle('Circuit Resource Scaling', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    path = os.path.join(out_dir, 'resource_scaling.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


# ── 8. Physics validation plots (norm + energy conservation) ────────────

def plot_physics_validation(validation_data, out_dir):
    """Plot norm and energy vs time to verify conservation laws."""
    _setup_style()
    t = validation_data['times']
    norms = validation_data['norms']
    energies = validation_data['energies']

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    ax1.plot(t, norms, 'o-', color='#1565C0', markersize=4)
    ax1.axhline(1.0, color='red', linestyle='--', alpha=0.5)
    ax1.set_ylabel(r'$\|\psi\|^2$')
    ax1.set_title('Norm Conservation')
    ax1.grid(True, alpha=0.3)
    ax1.set_ylim(0.999, 1.001)

    ax2.plot(t, energies, 's-', color='#2E7D32', markersize=4)
    ax2.axhline(energies[0], color='red', linestyle='--', alpha=0.5,
                label=f'$\\langle H \\rangle_0$ = {energies[0]:.4f}')
    ax2.set_xlabel('Time $t$')
    ax2.set_ylabel(r'$\langle H \rangle$')
    ax2.set_title('Energy Conservation')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    rel_var = (np.max(energies) - np.min(energies)) / np.abs(energies[0]) * 100
    ax2.text(0.05, 0.05,
             f'Relative variation: {rel_var:.4f}%',
             transform=ax2.transAxes, fontsize=10,
             bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    fig.tight_layout()
    path = os.path.join(out_dir, 'physics_validation.png')
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return path


# ── 9. Animation ────────────────────────────────────────────────────────

def create_animation(x_grid, frames_data, dx, out_dir,
                     filename='evolution_animation.gif', fps=10):
    """
    Generate a GIF animation showing the evolution of probability densities
    for Trotter vs Exact solutions over time.
    """
    _setup_style()
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Calculate limits to keep y-axis stable
    all_densities = []
    # Sample a few frames to estimate max density
    sample_indices = np.linspace(0, len(frames_data)-1, min(10, len(frames_data))).astype(int)
    for idx in sample_indices:
        f = frames_data[idx]
        all_densities.append(statevector_to_density(f['sv_exact'], dx))
    
    if all_densities:
        max_val = np.max(all_densities) * 1.2
    else:
        max_val = 1.0

    line_exact, = ax.plot([], [], '-', color='#1565C0', linewidth=2, label='Exact')
    line_trotter, = ax.plot([], [], '--', color='#E65100', linewidth=2, label='Trotter')
    
    time_text = ax.text(0.02, 0.95, '', transform=ax.transAxes, 
                        fontsize=12, fontweight='bold',
                        bbox=dict(facecolor='white', alpha=0.8, pad=5))

    ax.set_xlim(x_grid[0], x_grid[-1])
    ax.set_ylim(0, max_val)
    ax.set_xlabel('Position $x$')
    ax.set_ylabel(r'$|\psi(x,t)|^2$')
    ax.set_title('Quantum Probability Evolution')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)

    def init():
        line_exact.set_data([], [])
        line_trotter.set_data([], [])
        time_text.set_text('')
        return line_exact, line_trotter, time_text

    def update(frame):
        sv_exa = frame['sv_exact']
        sv_tro = frame['sv_trotter']
        t_val  = frame['t']
        
        rho_exa = statevector_to_density(sv_exa, dx)
        rho_tro = statevector_to_density(sv_tro, dx)
        
        line_exact.set_data(x_grid, rho_exa)
        line_trotter.set_data(x_grid, rho_tro)
        time_text.set_text(f"t = {t_val:.4f}")
        return line_exact, line_trotter, time_text

    print(f"  Generating animation with {len(frames_data)} frames ...")
    ani = FuncAnimation(fig, update, frames=frames_data,
                        init_func=init, blit=True)
    
    path = os.path.join(out_dir, filename)
    ani.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"  Saved {path}")
    return path
