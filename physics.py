#!/usr/bin/env python3
"""
physics.py — Exact Reference Dynamics for the 1-D Infinite Potential Well
=========================================================================

Eigenstates:   φ_n(x) = sqrt(2/L) sin(nπx/L)
Eigenvalues:   E_n    = n²π²ℏ²/(2mL²)

Time evolution: ψ(x,t) = Σ_n c_n φ_n(x) exp(-iE_n t/ℏ)

Simpson's rule is used for all integrals to compute expansion coefficients c_n.
"""

import numpy as np
from scipy.integrate import simpson
from math import sqrt, pi


# ── Eigenvalues & Eigenstates ─────────────────────────────────────────────

def eigenenergies(n_max: int, L: float, m: float, hbar: float) -> np.ndarray:
    """
    Return eigenvalues E_1 … E_{n_max} of the infinite well.

    E_n = n² π² ℏ² / (2 m L²)
    """
    ns = np.arange(1, n_max + 1)
    return (ns ** 2) * (pi ** 2) * (hbar ** 2) / (2.0 * m * L ** 2)


def eigenstates(n_max: int, x: np.ndarray, L: float) -> np.ndarray:
    """
    Evaluate φ_1(x) … φ_{n_max}(x) on the grid *x*.

    Returns array of shape (n_max, len(x)).
    """
    ns = np.arange(1, n_max + 1)[:, None]  # (n_max, 1)
    return np.sqrt(2.0 / L) * np.sin(ns * pi * x[None, :] / L)


# ── Initial-state helpers ────────────────────────────────────────────────

def gaussian_wavepacket(x: np.ndarray, L: float,
                        x0: float | None = None,
                        sigma: float | None = None,
                        k0: float | None = None) -> np.ndarray:
    """
    Gaussian wavepacket with boundary conditions enforced.

    ψ(x) = A exp(-(x-x₀)²/(2σ²)) exp(ik₀x)

    * x₀ defaults to L/2
    * σ  defaults to L/10
    * k₀ defaults to 3π/L  (gives a few oscillations)

    Boundary conditions ψ(0) = ψ(L) = 0 are enforced explicitly,
    then the state is renormalized.
    """
    if x0 is None:
        x0 = L / 2.0
    if sigma is None:
        sigma = L / 10.0
    if k0 is None:
        k0 = 3.0 * pi / L

    psi = np.exp(-((x - x0) ** 2) / (2.0 * sigma ** 2)) * np.exp(1j * k0 * x)

    # Enforce boundary conditions
    psi[0] = 0.0
    psi[-1] = 0.0

    # Normalize  (trapezoidal is fine here — Simpson used for c_n)
    norm = np.sqrt(np.trapezoid(np.abs(psi) ** 2, x))
    if norm > 0:
        psi /= norm
    return psi


# ── Expansion coefficients via Simpson integration ───────────────────────

def expansion_coefficients(psi_func, n_max: int, L: float,
                           n_pts: int = 2001) -> np.ndarray:
    """
    Compute c_n = ∫₀^L φ_n*(x) ψ(x,0) dx  using Simpson's rule on a
    dense grid of *n_pts* points (must be odd for Simpson).

    Parameters
    ----------
    psi_func : callable  x → ψ(x, 0)   (complex array)
    n_max    : number of eigenstates
    L        : well length
    n_pts    : grid points for Simpson integration (≥ 1000, forced odd)

    Returns
    -------
    cn : complex array of shape (n_max,)
    """
    if n_pts % 2 == 0:
        n_pts += 1  # Simpson needs odd number of points
    x_dense = np.linspace(0, L, n_pts)
    psi_vals = psi_func(x_dense)
    phi = eigenstates(n_max, x_dense, L)  # (n_max, n_pts)

    cn = np.zeros(n_max, dtype=complex)
    for n in range(n_max):
        integrand = phi[n] * psi_vals  # φ_n is real
        cn[n] = simpson(integrand, x=x_dense)
    return cn


def reconstruction_error(cn: np.ndarray, phi_dense: np.ndarray,
                         psi_dense: np.ndarray,
                         x_dense: np.ndarray) -> float:
    """
    Relative L2 reconstruction error of the eigenstate expansion at t=0.
    """
    psi_recon = np.sum(cn[:, None] * phi_dense, axis=0)
    err = np.sqrt(simpson(np.abs(psi_recon - psi_dense) ** 2, x=x_dense))
    ref = np.sqrt(simpson(np.abs(psi_dense) ** 2, x=x_dense))
    return err / ref if ref > 0 else err


# ── Exact time evolution ─────────────────────────────────────────────────

def exact_psi_grid(t: float, cn: np.ndarray, En: np.ndarray,
                   phi_grid: np.ndarray, hbar: float) -> np.ndarray:
    """
    Exact ψ(x_j, t) on the N-point simulation grid.

    ψ(x,t) = Σ_n c_n φ_n(x) exp(-i E_n t / ℏ)

    Parameters
    ----------
    t        : time
    cn       : expansion coefficients (n_max,)
    En       : eigenvalues (n_max,)
    phi_grid : eigenstates evaluated at grid points (n_max, N)
    hbar     : reduced Planck constant

    Returns
    -------
    psi : complex array of shape (N,)
    """
    phases = np.exp(-1j * En * t / hbar)
    return np.sum((cn * phases)[:, None] * phi_grid, axis=0)


def exact_density_grid(t, cn, En, phi_grid, hbar):
    """Return |ψ(x_j, t)|² on the simulation grid."""
    psi = exact_psi_grid(t, cn, En, phi_grid, hbar)
    return np.abs(psi) ** 2


# ── Statevector conversion ───────────────────────────────────────────────

def continuum_to_statevector(psi_vals: np.ndarray, dx: float) -> np.ndarray:
    """
    Convert continuous ψ(x_j) sampled on N grid points into a normalized
    N-dimensional statevector (probability amplitudes).

    The discrete amplitudes are  a_j = ψ(x_j) √Δx  so that Σ|a_j|² ≈ 1.
    The result is re-normalized to unit norm.
    """
    sv = psi_vals * np.sqrt(dx)
    norm = np.linalg.norm(sv)
    if norm > 0:
        sv /= norm
    return sv


def statevector_to_density(sv: np.ndarray, dx: float) -> np.ndarray:
    """Convert statevector back to |ψ(x)|² (probability density)."""
    return np.abs(sv) ** 2 / dx
