"""Geometric analysis for unit-sphere (radius 0.5, diameter 1.0) packings in cubic PBC."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree
from scipy.special import sph_harm_y

from .generator import DIAMETER, PackingResult, wrap_coords


@dataclass
class PackingStats:
    n_spheres: int
    box_length: float
    target_phi: float
    actual_phi: float
    min_distance: float
    nn_distances: np.ndarray        # shape (N,)
    nn_mean: float
    nn_std: float
    nn_max: float
    contact_tol: float
    contact_pairs: np.ndarray       # shape (M, 2)
    contact_counts: np.ndarray      # shape (N,)
    mean_contacts: float
    near_contact_counts: np.ndarray  # within 1.05 * d
    mean_near_contacts: float
    rdf_r: np.ndarray
    rdf_g: np.ndarray
    q6_global: float
    t_motifs: list[tuple[int, int, int, int]]                # strict contact 4-cliques
    o_motifs: list[tuple[int, int, int, int, int, int]]      # strict contact octahedra
    qt_cavities: list[tuple[int, int, int, int]]             # quasi-regular T (edge <= 1.255)
    qo_cavities: list[tuple[int, int, int, int, int, int]]   # quasi-regular O (edge <= 1.255)


def compute_rdf(
    coords: np.ndarray,
    box_length: float,
    r_max: float | None = None,
    dr: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute the radial distribution function g(r) under cubic PBC."""
    n = len(coords)
    wrapped = wrap_coords(coords, box_length)
    max_allowed = 0.5 * box_length
    rmax = min(3.0, max_allowed) if r_max is None else min(r_max, max_allowed)

    edges = np.arange(0.8, rmax + dr, dr)
    centers = 0.5 * (edges[:-1] + edges[1:])

    tree = cKDTree(wrapped, boxsize=box_length)
    pairs = tree.query_pairs(r=rmax, output_type="ndarray")
    if len(pairs) == 0:
        return centers, np.zeros_like(centers)

    diff = wrapped[pairs[:, 0]] - wrapped[pairs[:, 1]]
    diff -= box_length * np.round(diff / box_length)
    dists = np.linalg.norm(diff, axis=1)

    counts, _ = np.histogram(dists, bins=edges)
    # Each undirected pair contributes 2 directed pairs
    shell_vol = (4.0 / 3.0) * math.pi * (edges[1:] ** 3 - edges[:-1] ** 3)
    rho = n / (box_length ** 3)
    expected = 0.5 * n * rho * shell_vol
    g_r = counts / np.maximum(expected, 1e-12)
    return centers, g_r


def compute_global_q6(
    coords: np.ndarray,
    box_length: float,
    cutoff: float = 1.25,
) -> float:
    """Compute the global Steinhardt bond-orientational order parameter Q6.

    For ideal FCC, Q6 ~ 0.5745; for ideal HCP, Q6 ~ 0.4848; for disordered fluid/RCP, Q6 ~ 0.0-0.05.
    """
    wrapped = wrap_coords(coords, box_length)
    tree = cKDTree(wrapped, boxsize=box_length)
    pairs = tree.query_pairs(r=cutoff, output_type="ndarray")
    if len(pairs) == 0:
        return 0.0

    diff = wrapped[pairs[:, 1]] - wrapped[pairs[:, 0]]
    diff -= box_length * np.round(diff / box_length)
    r = np.linalg.norm(diff, axis=1)
    valid = r > 1e-12
    diff = diff[valid]
    r = r[valid]
    if len(r) == 0:
        return 0.0

    # Include both directions (i->j and j->i); for even l=6, Y_6m(-v) = Y_6m(v)
    theta = np.arccos(np.clip(diff[:, 2] / r, -1.0, 1.0))  # polar angle [0, pi]
    phi = np.arctan2(diff[:, 1], diff[:, 0])               # azimuthal angle [-pi, pi]

    l = 6
    q_lm_sq_sum = 0.0
    for m in range(-l, l + 1):
        # scipy.special.sph_harm_y(n, m, theta, phi) uses theta=polar, phi=azimuthal
        y_vals = sph_harm_y(l, m, theta, phi)
        q_lm = np.mean(y_vals)
        q_lm_sq_sum += float(np.abs(q_lm) ** 2)

    return math.sqrt((4.0 * math.pi / (2 * l + 1)) * q_lm_sq_sum)


def detect_t_and_o_motifs(
    coords: np.ndarray,
    box_length: float,
    contact_pairs: np.ndarray,
    contact_tol: float = 0.01,
) -> tuple[list[tuple[int, int, int, int]], list[tuple[int, int, int, int, int, int]]]:
    """Detect contact T-motifs (regular tetrahedra) and O-motifs (regular octahedra) in PBC.

    - T-motif: 4-clique in the contact graph (all 6 pairs within d + contact_tol).
    - O-motif: 6-vertex K_{2,2,2} in the contact graph (12 contact edges) whose 3 opposite
      diagonal pairs have PBC distance close to sqrt(2) * d.
      Returned as (u, v, w1, w2, w3, w4) where (u, v), (w1, w3), (w2, w4) are opposite pairs
      and (w1, w2, w3, w4) form the equatorial 4-cycle.
    """
    n = len(coords)
    adj: list[set[int]] = [set() for _ in range(n)]
    for i, j in contact_pairs:
        ii, jj = int(i), int(j)
        adj[ii].add(jj)
        adj[jj].add(ii)

    # --- T-motifs: 4-cliques ---
    t_motifs: list[tuple[int, int, int, int]] = []
    for a in range(n):
        nbrs_a = sorted(x for x in adj[a] if x > a)
        for idx_b, b in enumerate(nbrs_a):
            common_ab = [x for x in nbrs_a[idx_b + 1:] if x in adj[b]]
            for idx_c, c in enumerate(common_ab):
                for d in common_ab[idx_c + 1:]:
                    if d in adj[c]:
                        t_motifs.append((a, b, c, d))

    # --- O-motifs: K_{2,2,2} with 3 diagonals near sqrt(2) ---
    sqrt2 = math.sqrt(2.0) * DIAMETER
    diag_tol = min(0.18, max(0.08, 3.0 * contact_tol))
    r_lo = max(DIAMETER + contact_tol + 1e-6, sqrt2 - diag_tol)
    r_hi = sqrt2 + diag_tol

    wrapped = wrap_coords(coords, box_length)
    tree = cKDTree(wrapped, boxsize=box_length)
    cand_diag_pairs = tree.query_pairs(r=r_hi, output_type="ndarray")

    def pbc_dist(p: int, q: int) -> float:
        diff = wrapped[p] - wrapped[q]
        diff -= box_length * np.round(diff / box_length)
        return float(np.linalg.norm(diff))

    o_seen: set[frozenset[int]] = set()
    o_motifs: list[tuple[int, int, int, int, int, int]] = []

    for pair in cand_diag_pairs:
        u, v = int(pair[0]), int(pair[1])
        if v in adj[u]:
            continue
        d_uv = pbc_dist(u, v)
        if not (r_lo <= d_uv <= r_hi):
            continue

        common = sorted(adj[u].intersection(adj[v]))
        if len(common) < 4:
            continue

        # Find an equatorial 4-cycle (w1, w2, w3, w4) in common with opposite pairs near sqrt(2)
        m = len(common)
        for i1 in range(m):
            w1 = common[i1]
            for i3 in range(i1 + 1, m):
                w3 = common[i3]
                if w3 in adj[w1]:
                    continue
                d_13 = pbc_dist(w1, w3)
                if not (r_lo <= d_13 <= r_hi):
                    continue
                # Candidates for w2, w4 must be adjacent to both w1 and w3 inside common
                eq_cands = [w for w in common if w != w1 and w != w3 and w in adj[w1] and w in adj[w3]]
                for j2 in range(len(eq_cands)):
                    w2 = eq_cands[j2]
                    for j4 in range(j2 + 1, len(eq_cands)):
                        w4 = eq_cands[j4]
                        if w4 in adj[w2]:
                            continue
                        d_24 = pbc_dist(w2, w4)
                        if not (r_lo <= d_24 <= r_hi):
                            continue
                        key = frozenset((u, v, w1, w2, w3, w4))
                        if key not in o_seen:
                            o_seen.add(key)
                            o_motifs.append((u, v, w1, w2, w3, w4))

    return t_motifs, o_motifs


def analyze_packing(
    result: PackingResult,
    contact_tol: float = 0.01,
    near_tol: float = 0.05,
    rdf_dr: float = 0.025,
) -> PackingStats:
    """Compute nearest-neighbor distances, contacts, g(r), Q6, and T/O motifs for a packing."""
    coords = wrap_coords(result.coords, result.box_length)
    n = len(coords)
    box_l = result.box_length

    tree = cKDTree(coords, boxsize=box_l)
    dists, _ = tree.query(coords, k=2)
    nn_dists = dists[:, 1]

    contact_pairs = tree.query_pairs(r=DIAMETER + contact_tol, output_type="ndarray")
    contact_counts = np.zeros(n, dtype=np.int32)
    if len(contact_pairs) > 0:
        np.add.at(contact_counts, contact_pairs[:, 0], 1)
        np.add.at(contact_counts, contact_pairs[:, 1], 1)

    near_pairs = tree.query_pairs(r=DIAMETER + near_tol, output_type="ndarray")
    near_counts = np.zeros(n, dtype=np.int32)
    if len(near_pairs) > 0:
        np.add.at(near_counts, near_pairs[:, 0], 1)
        np.add.at(near_counts, near_pairs[:, 1], 1)

    rdf_r, rdf_g = compute_rdf(coords, box_l, dr=rdf_dr)
    q6 = compute_global_q6(coords, box_l, cutoff=1.25)
    t_motifs, o_motifs = detect_t_and_o_motifs(coords, box_l, contact_pairs, contact_tol=contact_tol)

    # Quasi-regular T/O cavities (Anikeenko-Medvedev / Saadatfar et al. edge <= 1.255 * d)
    qr_tol = 0.255
    qr_pairs = tree.query_pairs(r=DIAMETER + qr_tol, output_type="ndarray")
    qt_cavities, qo_cavities = detect_t_and_o_motifs(coords, box_l, qr_pairs, contact_tol=qr_tol)

    return PackingStats(
        n_spheres=n,
        box_length=box_l,
        target_phi=result.target_phi,
        actual_phi=result.actual_phi,
        min_distance=float(np.min(nn_dists)),
        nn_distances=nn_dists,
        nn_mean=float(np.mean(nn_dists)),
        nn_std=float(np.std(nn_dists)),
        nn_max=float(np.max(nn_dists)),
        contact_tol=contact_tol,
        contact_pairs=contact_pairs,
        contact_counts=contact_counts,
        mean_contacts=float(np.mean(contact_counts)),
        near_contact_counts=near_counts,
        mean_near_contacts=float(np.mean(near_counts)),
        rdf_r=rdf_r,
        rdf_g=rdf_g,
        q6_global=q6,
        t_motifs=t_motifs,
        o_motifs=o_motifs,
        qt_cavities=qt_cavities,
        qo_cavities=qo_cavities,
    )
