"""Packing generators for unit spheres (radius r=0.5, diameter d=1.0) in cubic PBC."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

RADIUS = 0.5
DIAMETER = 1.0
SPHERE_VOLUME = (4.0 / 3.0) * math.pi * (RADIUS ** 3)  # pi / 6
FCC_MAX_PHI = math.pi / (3.0 * math.sqrt(2.0))  # ~0.740480489693061

PackingMethod = Literal["random", "fcc_mc", "fcc_ideal"]


@dataclass
class PackingResult:
    coords: np.ndarray          # shape (N, 3) in [0, L)
    box_length: float           # cubic PBC box side L
    target_phi: float
    actual_phi: float
    method: str
    seed: int
    min_distance: float
    max_overlap: float
    jammed: bool = False
    note: str = ""


def box_length_for_phi(n_spheres: int, phi: float) -> float:
    """Compute cubic box side length L for N unit spheres (r=0.5) at packing fraction phi."""
    if n_spheres <= 0:
        raise ValueError("n_spheres must be positive")
    if phi <= 0.0:
        raise ValueError("phi must be positive")
    volume = (n_spheres * SPHERE_VOLUME) / phi
    return float(volume ** (1.0 / 3.0))


def phi_for_box_length(n_spheres: int, box_length: float) -> float:
    """Compute packing fraction phi for N unit spheres (r=0.5) in a cube of side L."""
    return float((n_spheres * SPHERE_VOLUME) / (box_length ** 3))


def wrap_coords(coords: np.ndarray, box_length: float) -> np.ndarray:
    """Wrap coordinates into [0, L)."""
    return np.mod(coords, box_length)


def min_pair_distance(coords: np.ndarray, box_length: float) -> float:
    """Return the minimum pairwise PBC distance among all spheres."""
    n = len(coords)
    if n < 2:
        return float("inf")
    wrapped = wrap_coords(coords, box_length)
    tree = cKDTree(wrapped, boxsize=box_length)
    dists, _ = tree.query(wrapped, k=2)
    return float(np.min(dists[:, 1]))


def fcc_lattice_coords(n_spheres: int, phi: float) -> tuple[np.ndarray, float]:
    """Generate an ideal cubic FCC lattice for N = 4 * m^3 spheres at packing fraction phi."""
    m_float = round((n_spheres / 4.0) ** (1.0 / 3.0))
    if 4 * (m_float ** 3) != n_spheres:
        raise ValueError(
            f"Ideal cubic FCC requires N = 4*m^3 (e.g., 32, 108, 256, 500), got N={n_spheres}."
        )
    if phi > FCC_MAX_PHI + 1e-12:
        raise ValueError(
            f"Requested phi={phi:.6f} exceeds FCC maximum {FCC_MAX_PHI:.6f}."
        )
    box_length = box_length_for_phi(n_spheres, phi)
    a = box_length / m_float
    basis = np.array(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.5, 0.5],
            [0.5, 0.0, 0.5],
            [0.5, 0.5, 0.0],
        ],
        dtype=np.float64,
    )
    pts = []
    for ix in range(m_float):
        for iy in range(m_float):
            for iz in range(m_float):
                origin = np.array([ix, iy, iz], dtype=np.float64)
                for b in basis:
                    pts.append((origin + b) * a)
    coords = wrap_coords(np.asarray(pts, dtype=np.float64), box_length)
    return coords, box_length


def _harmonic_energy_and_grad(
    flat_x: np.ndarray, n: int, box_length: float, target_d: float
) -> tuple[float, np.ndarray]:
    """Harmonic overlap potential U = 0.5 * sum_{r_ij < d} (d - r_ij)^2 and analytical gradient."""
    coords = np.mod(flat_x.reshape(n, 3), box_length)
    tree = cKDTree(coords, boxsize=box_length)
    pairs = tree.query_pairs(r=target_d, output_type="ndarray")
    if len(pairs) == 0:
        return 0.0, np.zeros_like(flat_x)

    i = pairs[:, 0]
    j = pairs[:, 1]
    diff = coords[i] - coords[j]
    diff -= box_length * np.round(diff / box_length)
    dist = np.linalg.norm(diff, axis=1)

    overlap = target_d - dist
    energy = 0.5 * float(np.sum(overlap * overlap))

    safe_dist = np.where(dist > 1e-12, dist, 1.0)
    # dU/d(x_i) = -(d - r_ij) * (x_i - x_j) / r_ij
    coeff = (-overlap / safe_dist)[:, None]
    f_ij = coeff * diff

    grad = np.zeros((n, 3), dtype=np.float64)
    np.add.at(grad, i, f_ij)
    np.add.at(grad, j, -f_ij)
    return energy, grad.ravel()


def relax_overlaps(
    coords: np.ndarray,
    box_length: float,
    target_d: float = DIAMETER,
    maxiter: int = 400,
    gtol: float = 1e-10,
) -> tuple[np.ndarray, float]:
    """Minimize harmonic overlaps in cubic PBC using L-BFGS-B."""
    n = len(coords)
    x0 = wrap_coords(coords, box_length).ravel()
    res = minimize(
        _harmonic_energy_and_grad,
        x0,
        args=(n, box_length, target_d),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": maxiter, "ftol": 1e-16, "gtol": gtol},
    )
    relaxed = wrap_coords(res.x.reshape(n, 3), box_length)
    return relaxed, float(res.fun)


def hard_sphere_mc_sweeps(
    coords: np.ndarray,
    box_length: float,
    rng: np.random.Generator,
    n_sweeps: int = 80,
    initial_step: float | None = None,
) -> np.ndarray:
    """Run hard-sphere NVT Monte Carlo sweeps in cubic PBC with adaptive step size."""
    n = len(coords)
    pos = wrap_coords(coords.copy(), box_length)
    if n_sweeps <= 0:
        return pos

    if initial_step is None:
        d_min = min_pair_distance(pos, box_length)
        gap = max(d_min - DIAMETER, 1e-4)
        step = min(0.5 * gap, 0.15)
    else:
        step = initial_step

    d2_min = (DIAMETER - 1e-12) ** 2

    for sweep in range(n_sweeps):
        accepted = 0
        order = rng.permutation(n)
        for idx in order:
            disp = rng.uniform(-step, step, size=3)
            trial = (pos[idx] + disp) % box_length
            diff = pos - trial
            diff -= box_length * np.round(diff / box_length)
            dist2 = np.einsum("ij,ij->i", diff, diff)
            dist2[idx] = float("inf")
            if float(np.min(dist2)) >= d2_min:
                pos[idx] = trial
                accepted += 1

        acc_rate = accepted / n
        if acc_rate > 0.45:
            step = min(step * 1.15, 0.35 * box_length)
        elif acc_rate < 0.25:
            step = max(step * 0.85, 1e-6)

    return pos


def generate_random_packing(
    n_spheres: int,
    target_phi: float,
    seed: int = 42,
    mc_sweeps: int = 40,
) -> PackingResult:
    """Generate a disordered non-overlapping packing via progressive compression + overlap relaxation.

    Starts from a random low-density configuration (phi=0.30) and compresses in small steps
    toward target_phi, relaxing harmonic overlaps at each step. If the system jams before
    reaching target_phi (typically around RCP ~0.635-0.64), the box is expanded just enough
    to eliminate all overlaps and the actual achieved packing fraction is reported.
    """
    rng = np.random.default_rng(seed)

    start_phi = min(0.30, target_phi)
    box_l = box_length_for_phi(n_spheres, start_phi)
    coords = rng.uniform(0.0, box_l, size=(n_spheres, 3))
    coords, _ = relax_overlaps(coords, box_l, target_d=DIAMETER, maxiter=300)

    # Progressive compression schedule
    phi_curr = start_phi
    if target_phi > start_phi:
        step_size = 0.02
        phi_steps: list[float] = []
        p = start_phi
        while p < target_phi - 1e-9:
            # Use finer steps above 0.58 near jamming
            dp = 0.008 if p >= 0.58 else step_size
            p = min(p + dp, target_phi)
            phi_steps.append(p)
    else:
        phi_steps = [target_phi]

    jammed = False
    last_good_coords = coords.copy()
    last_good_l = box_l
    last_good_phi = phi_curr

    for p_next in phi_steps:
        new_l = box_length_for_phi(n_spheres, p_next)
        scale = new_l / box_l
        trial_coords = wrap_coords(coords * scale, new_l)
        maxiter = 800 if p_next >= 0.60 else 400
        trial_coords, energy = relax_overlaps(
            trial_coords, new_l, target_d=DIAMETER, maxiter=maxiter
        )
        d_min = min_pair_distance(trial_coords, new_l)
        if d_min < DIAMETER - 1e-6:
            jitter = rng.normal(0.0, 1e-4, size=trial_coords.shape)
            trial_coords, energy = relax_overlaps(
                wrap_coords(trial_coords + jitter, new_l),
                new_l,
                target_d=DIAMETER,
                maxiter=1200,
            )
            d_min = min_pair_distance(trial_coords, new_l)

        if d_min < DIAMETER - 1e-6:
            # Jammed between last_good_phi and p_next: refine with bisection
            jammed = True
            lo_phi, hi_phi = last_good_phi, p_next
            coords = last_good_coords
            box_l = last_good_l
            for _ in range(4):
                mid_phi = 0.5 * (lo_phi + hi_phi)
                mid_l = box_length_for_phi(n_spheres, mid_phi)
                mid_coords = wrap_coords(coords * (mid_l / box_l), mid_l)
                mid_coords, _ = relax_overlaps(
                    mid_coords, mid_l, target_d=DIAMETER, maxiter=900
                )
                if min_pair_distance(mid_coords, mid_l) >= DIAMETER - 1e-6:
                    lo_phi = mid_phi
                    coords = mid_coords
                    box_l = mid_l
                else:
                    hi_phi = mid_phi
            break

        coords = trial_coords
        box_l = new_l
        phi_curr = p_next
        last_good_coords = coords.copy()
        last_good_l = box_l
        last_good_phi = phi_curr

    # Final strict non-overlap enforcement
    d_min = min_pair_distance(coords, box_l)
    note = ""
    if d_min < DIAMETER:
        # Scale box slightly so min_pair_distance == DIAMETER exactly (plus tiny epsilon)
        expand = (DIAMETER + 1e-9) / d_min
        coords = wrap_coords(coords * expand, box_l * expand)
        box_l = box_l * expand
        d_min = min_pair_distance(coords, box_l)
        actual_phi = phi_for_box_length(n_spheres, box_l)
        if target_phi - actual_phi > 1e-3:
            jammed = True
            note = (
                f"무작위 압축 한계(재밍) 도달: 목표 φ={target_phi:.4f} → "
                f"실제 φ={actual_phi:.4f} (겹침 0 보정)"
            )
    else:
        actual_phi = phi_for_box_length(n_spheres, box_l)

    # Brief MC equilibration when not jammed (gives true fluid/dense disordered structure)
    if not jammed and mc_sweeps > 0 and actual_phi < 0.63:
        coords = hard_sphere_mc_sweeps(coords, box_l, rng, n_sweeps=mc_sweeps)
        d_min = min_pair_distance(coords, box_l)

    max_overlap = max(0.0, DIAMETER - d_min)
    return PackingResult(
        coords=coords,
        box_length=box_l,
        target_phi=target_phi,
        actual_phi=actual_phi,
        method="random",
        seed=seed,
        min_distance=d_min,
        max_overlap=max_overlap,
        jammed=jammed,
        note=note,
    )


def generate_fcc_mc_packing(
    n_spheres: int,
    target_phi: float,
    seed: int = 42,
    mc_sweeps: int = 120,
) -> PackingResult:
    """Start from an ideal FCC lattice at target_phi and apply hard-sphere MC sweeps."""
    phi_clamped = min(target_phi, FCC_MAX_PHI)
    coords, box_l = fcc_lattice_coords(n_spheres, phi_clamped)
    rng = np.random.default_rng(seed)

    note = ""
    if target_phi > FCC_MAX_PHI + 1e-6:
        note = f"최대 FCC 충전율({FCC_MAX_PHI:.5f})로 조정됨"

    if mc_sweeps > 0 and phi_clamped < FCC_MAX_PHI - 1e-6:
        coords = hard_sphere_mc_sweeps(coords, box_l, rng, n_sweeps=mc_sweeps)

    d_min = min_pair_distance(coords, box_l)
    actual_phi = phi_for_box_length(n_spheres, box_l)
    return PackingResult(
        coords=coords,
        box_length=box_l,
        target_phi=target_phi,
        actual_phi=actual_phi,
        method="fcc_mc" if mc_sweeps > 0 else "fcc_ideal",
        seed=seed,
        min_distance=d_min,
        max_overlap=max(0.0, DIAMETER - d_min),
        jammed=False,
        note=note,
    )


def generate_packing(
    n_spheres: int,
    target_phi: float,
    method: PackingMethod = "random",
    seed: int = 42,
    mc_sweeps: int | None = None,
) -> PackingResult:
    """Unified entry point for generating a radius-0.5 unit-sphere packing."""
    if method == "random":
        sweeps = 100 if mc_sweeps is None else mc_sweeps
        return generate_random_packing(n_spheres, target_phi, seed=seed, mc_sweeps=sweeps)
    if method == "fcc_mc":
        sweeps = 120 if mc_sweeps is None else mc_sweeps
        return generate_fcc_mc_packing(n_spheres, target_phi, seed=seed, mc_sweeps=sweeps)
    if method == "fcc_ideal":
        return generate_fcc_mc_packing(n_spheres, target_phi, seed=seed, mc_sweeps=0)
    raise ValueError(f"Unknown packing method: {method}")
