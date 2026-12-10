"""Stateful progressive compression session with jamming detection and perturbation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from scipy.optimize import minimize

from .analysis import PackingStats, analyze_packing
from .generator import (
    DIAMETER,
    FCC_MAX_PHI,
    PackingResult,
    box_length_for_phi,
    hard_sphere_mc_sweeps,
    min_pair_distance,
    phi_for_box_length,
    relax_overlaps,
    wrap_coords,
)

PerturbStrength = Literal["weak", "medium", "strong", "shear"]


def _relax_sheared_box(
    coords: np.ndarray, box_l: float, gamma: float, maxiter: int = 120
) -> np.ndarray:
    """Relax harmonic overlaps in a triclinic sheared periodic cell H = [[L, 0, gamma*L], [0, L, 0], [0, 0, L]]."""
    n = len(coords)
    s0 = np.empty_like(coords)
    s0[:, 2] = coords[:, 2] / box_l
    s0[:, 1] = coords[:, 1] / box_l
    s0[:, 0] = (coords[:, 0] - gamma * coords[:, 2]) / box_l
    s0 = np.mod(s0, 1.0)
    iu, ju = np.triu_indices(n, k=1)

    def e_and_g(flat_s: np.ndarray) -> tuple[float, np.ndarray]:
        s = np.mod(flat_s.reshape(n, 3), 1.0)
        ds = s[:, None, :] - s[None, :, :]
        ds -= np.round(ds)
        dx = box_l * (ds[:, :, 0] + gamma * ds[:, :, 2])
        dy = box_l * ds[:, :, 1]
        dz = box_l * ds[:, :, 2]
        d2 = dx[iu, ju] ** 2 + dy[iu, ju] ** 2 + dz[iu, ju] ** 2
        mask = d2 < DIAMETER * DIAMETER
        if not np.any(mask):
            return 0.0, np.zeros_like(flat_s)
        ii, jj = iu[mask], ju[mask]
        d = np.sqrt(np.maximum(d2[mask], 1e-18))
        ov = DIAMETER - d
        energy = 0.5 * float(np.sum(ov * ov))
        c = -ov / d
        fx = c * dx[ii, jj]
        fy = c * dy[ii, jj]
        fz = c * dz[ii, jj]
        gsx = box_l * fx
        gsy = box_l * fy
        gsz = box_l * (gamma * fx + fz)
        grad = np.zeros((n, 3), dtype=np.float64)
        np.add.at(grad[:, 0], ii, gsx)
        np.add.at(grad[:, 0], jj, -gsx)
        np.add.at(grad[:, 1], ii, gsy)
        np.add.at(grad[:, 1], jj, -gsy)
        np.add.at(grad[:, 2], ii, gsz)
        np.add.at(grad[:, 2], jj, -gsz)
        return energy, grad.ravel()

    res = minimize(
        e_and_g, s0.ravel(), method="L-BFGS-B", jac=True, options={"maxiter": maxiter, "ftol": 1e-14}
    )
    s_opt = np.mod(res.x.reshape(n, 3), 1.0)
    out = np.empty_like(coords)
    out[:, 2] = s_opt[:, 2] * box_l
    out[:, 1] = s_opt[:, 1] * box_l
    out[:, 0] = np.mod((s_opt[:, 0] + gamma * s_opt[:, 2]) * box_l, box_l)
    return out


def _apply_cyclic_shear(
    coords: np.ndarray, box_l: float, gamma_max: float = 0.22, n_cycles: int = 3
) -> np.ndarray:
    """Apply oscillatory cyclic shear along alternating orthogonal planes, returning to cubic PBC."""
    c = coords.copy()
    gammas = [0.07, 0.14, gamma_max, 0.14, 0.07, 0.0, -0.07, -0.14, -gamma_max, -0.14, -0.07, 0.0]
    for cyc in range(n_cycles):
        perm = [cyc % 3, (cyc + 1) % 3, (cyc + 2) % 3]
        inv_perm = np.argsort(perm)
        c_p = c[:, perm]
        for g in gammas:
            c_p = _relax_sheared_box(c_p, box_l, g, maxiter=120)
        c = c_p[:, inv_perm]
    return wrap_coords(c, box_l)


@dataclass
class HistoryEntry:
    step: int
    event: str          # "init", "compress", "perturb"
    phi: float
    mean_contacts: float
    t_count: int
    o_count: int
    qt_count: int
    qo_count: int
    q6: float


class CompressionSession:
    """Interactive unit-sphere (r=0.5) compression session starting at phi=0.50 in cubic PBC."""

    def __init__(
        self,
        n_spheres: int = 108,
        initial_phi: float = 0.50,
        seed: int = 42,
        contact_tol: float = 0.01,
    ) -> None:
        self.n_spheres = n_spheres
        self.initial_phi = initial_phi
        self.seed = seed
        self.contact_tol = contact_tol

        self.rng = np.random.default_rng(seed)
        self.coords: np.ndarray = np.empty((0, 3), dtype=np.float64)
        self.box_length: float = 1.0
        self.phi: float = initial_phi
        self.step_count: int = 0
        self.perturb_count: int = 0
        self.jammed: bool = False
        self.status_message: str = ""
        self.history: list[HistoryEntry] = []

        self.reset(n_spheres=n_spheres, initial_phi=initial_phi, seed=seed, contact_tol=contact_tol)

    def reset(
        self,
        n_spheres: int | None = None,
        initial_phi: float | None = None,
        seed: int | None = None,
        contact_tol: float | None = None,
    ) -> PackingStats:
        """Initialize N non-overlapping unit spheres at initial_phi (default 0.50)."""
        if n_spheres is not None:
            self.n_spheres = n_spheres
        if initial_phi is not None:
            self.initial_phi = initial_phi
        if seed is not None:
            self.seed = seed
        if contact_tol is not None:
            self.contact_tol = contact_tol

        self.rng = np.random.default_rng(self.seed)
        self.box_length = box_length_for_phi(self.n_spheres, self.initial_phi)
        coords = self.rng.uniform(0.0, self.box_length, size=(self.n_spheres, 3))
        coords, _ = relax_overlaps(coords, self.box_length, target_d=DIAMETER, maxiter=400)

        # Ensure strict non-overlap and equilibrate slightly as a clean fluid at initial_phi
        d_min = min_pair_distance(coords, self.box_length)
        if d_min < DIAMETER:
            expand = (DIAMETER + 1e-9) / d_min
            coords = wrap_coords(coords * expand, self.box_length * expand)
            self.box_length *= expand

        coords = hard_sphere_mc_sweeps(coords, self.box_length, self.rng, n_sweeps=60)
        self.coords = coords
        self.phi = phi_for_box_length(self.n_spheres, self.box_length)
        self.step_count = 0
        self.perturb_count = 0
        self.jammed = False
        self.status_message = f"초기 배치 완료 (φ = {self.phi:.4f})"
        self.history = []

        stats = self.current_stats()
        self._record("init", stats)
        return stats

    def set_contact_tol(self, contact_tol: float) -> PackingStats:
        self.contact_tol = contact_tol
        return self.current_stats()

    def current_result(self) -> PackingResult:
        d_min = min_pair_distance(self.coords, self.box_length)
        return PackingResult(
            coords=self.coords,
            box_length=self.box_length,
            target_phi=self.phi,
            actual_phi=self.phi,
            method="interactive_compress",
            seed=self.seed,
            min_distance=d_min,
            max_overlap=max(0.0, DIAMETER - d_min),
            jammed=self.jammed,
            note=self.status_message,
        )

    def current_stats(self) -> PackingStats:
        return analyze_packing(self.current_result(), contact_tol=self.contact_tol)

    def _record(self, event: str, stats: PackingStats) -> None:
        self.history.append(
            HistoryEntry(
                step=self.step_count,
                event=event,
                phi=stats.actual_phi,
                mean_contacts=stats.mean_contacts,
                t_count=len(stats.t_motifs),
                o_count=len(stats.o_motifs),
                qt_count=len(stats.qt_cavities),
                qo_count=len(stats.qo_cavities),
                q6=stats.q6_global,
            )
        )

    def _try_compress_to(
        self, coords: np.ndarray, box_l: float, target_phi: float, maxiter: int = 900
    ) -> tuple[bool, np.ndarray, float, float]:
        """Try shrinking box to target_phi and removing overlaps without leaving overlaps."""
        new_l = box_length_for_phi(self.n_spheres, target_phi)
        trial = wrap_coords(coords * (new_l / box_l), new_l)
        trial, _ = relax_overlaps(trial, new_l, target_d=DIAMETER, maxiter=maxiter)
        d_min = min_pair_distance(trial, new_l)

        if d_min < DIAMETER - 1e-6:
            # One tiny jitter pass to escape saddle points
            jitter = self.rng.normal(0.0, 1e-4, size=trial.shape)
            trial, _ = relax_overlaps(
                wrap_coords(trial + jitter, new_l), new_l, target_d=DIAMETER, maxiter=maxiter + 300
            )
            d_min = min_pair_distance(trial, new_l)

        if d_min < DIAMETER - 1e-6:
            return False, coords, box_l, phi_for_box_length(self.n_spheres, box_l)

        if d_min < DIAMETER:
            expand = (DIAMETER + 1e-9) / d_min
            trial = wrap_coords(trial * expand, new_l * expand)
            new_l *= expand

        actual_phi = phi_for_box_length(self.n_spheres, new_l)
        return True, trial, new_l, actual_phi

    def compress_step(
        self, dphi: float = 0.01, min_dphi: float = 5e-4
    ) -> tuple[bool, PackingStats, str]:
        """Attempt one compression step of +dphi.

        If +dphi fails, halves the step down to min_dphi to land accurately on the true
        jamming boundary before triggering jammed=True.
        """
        if self.phi >= FCC_MAX_PHI - 1e-5:
            self.jammed = True
            self.status_message = f"이론 최대 충전율(φ ≈ {FCC_MAX_PHI:.4f})에 도달했습니다."
            return False, self.current_stats(), self.status_message

        step = dphi
        ok = False
        new_coords, new_l, new_phi = self.coords, self.box_length, self.phi

        while step >= min_dphi - 1e-12:
            target_phi = min(FCC_MAX_PHI, self.phi + step)
            if target_phi <= self.phi + 1e-7:
                break
            ok, new_coords, new_l, new_phi = self._try_compress_to(
                self.coords, self.box_length, target_phi
            )
            if ok:
                break
            step *= 0.5

        if not ok:
            self.jammed = True
            self.status_message = (
                f"재밍 도달! φ = {self.phi:.4f}에서 더 이상 압축 불가 — 퍼터베이션을 적용해 보세요."
            )
            return False, self.current_stats(), self.status_message

        self.coords = new_coords
        self.box_length = new_l
        self.phi = new_phi
        self.step_count += 1
        self.jammed = False
        if step < dphi - 1e-9:
            self.status_message = f"재밍 근접 미세 압축: φ = {self.phi:.4f} (+{step:.4f})"
        else:
            self.status_message = f"압축 성공: φ = {self.phi:.4f}"
        stats = self.current_stats()
        self._record("compress", stats)
        return True, stats, self.status_message

    def perturb(self, strength: PerturbStrength = "medium") -> tuple[bool, PackingStats, str]:
        """Apply perturbation to rearrange caged spheres and relieve jamming.

        - weak / medium / strong: temporary density relaxation + random kick + MC sweeps + re-compression.
        - shear: cyclic oscillatory shear (Saadatfar-style tapping/shear) along orthogonal planes,
          capable of breaking past 0.64 locking into partial/full crystallization.
        """
        prev_coords = self.coords.copy()
        prev_phi = self.phi

        if strength == "shear":
            shake_phi = max(0.50, prev_phi - 0.01)
            shake_l = box_length_for_phi(self.n_spheres, shake_phi)
            c_work = wrap_coords(self.coords * (shake_l / self.box_length), shake_l)
            c_work = _apply_cyclic_shear(c_work, shake_l, gamma_max=0.22, n_cycles=3)
            c_work, _ = relax_overlaps(c_work, shake_l, target_d=DIAMETER, maxiter=600)
            d_min = min_pair_distance(c_work, shake_l)
            if d_min < DIAMETER:
                expand = (DIAMETER + 1e-9) / d_min
                c_work = wrap_coords(c_work * expand, shake_l * expand)
                shake_l *= expand
        else:
            cfg = {
                "weak": (0.008, 100, 0.015),
                "medium": (0.025, 220, 0.035),
                "strong": (0.050, 420, 0.060),
            }
            if strength not in cfg:
                raise ValueError(f"Unknown perturbation strength: {strength}")
            drop_phi, mc_sweeps, kick_sigma = cfg[strength]

            shake_phi = max(0.46, prev_phi - drop_phi)
            shake_l = box_length_for_phi(self.n_spheres, shake_phi)
            c_work = wrap_coords(self.coords * (shake_l / self.box_length), shake_l)
            c_work = wrap_coords(
                c_work + self.rng.normal(0.0, kick_sigma, size=c_work.shape), shake_l
            )
            c_work, _ = relax_overlaps(c_work, shake_l, target_d=DIAMETER, maxiter=500)
            d_min = min_pair_distance(c_work, shake_l)
            if d_min < DIAMETER:
                expand = (DIAMETER + 1e-9) / d_min
                c_work = wrap_coords(c_work * expand, shake_l * expand)
                shake_l *= expand

            c_work = hard_sphere_mc_sweeps(c_work, shake_l, self.rng, n_sweeps=mc_sweeps)

        # Smoothly re-compress back toward prev_phi
        p_cur = phi_for_box_length(self.n_spheres, shake_l)
        l_cur = shake_l
        re_step = 0.004
        while p_cur < prev_phi - 1e-5:
            p_next = min(prev_phi, p_cur + re_step)
            ok, c_next, l_next, p_got = self._try_compress_to(c_work, l_cur, p_next, maxiter=900)
            if not ok:
                break
            c_work, l_cur, p_cur = c_next, l_next, p_got

        # Compute mean displacement (PBC) relative to previous state
        scale_prev = l_cur / self.box_length
        diff = c_work - wrap_coords(prev_coords * scale_prev, l_cur)
        diff -= l_cur * np.round(diff / l_cur)
        rms_disp = float(np.sqrt(np.mean(np.sum(diff * diff, axis=1))))

        self.coords = c_work
        self.box_length = l_cur
        self.phi = p_cur
        self.step_count += 1
        self.perturb_count += 1
        self.jammed = False
        label_map = {"weak": "약함", "medium": "보통", "strong": "강함", "shear": "전단 진동"}
        self.status_message = (
            f"퍼터베이션({label_map[strength]}) 완료: φ = {self.phi:.4f}, 평균 재배치 {rms_disp:.3f}"
        )
        stats = self.current_stats()
        self._record("perturb", stats)
        return True, stats, self.status_message
