"""Generate publication-quality figures for the Qaether research note."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from .generator import RADIUS
from .session import CompressionSession
from .viewer import (
    _SPHERE_DIFFUSE,
    _SPHERE_QUADS,
    _SPHERE_SPECULAR,
    _draw_box_wireframe,
    _unwrap_motif_coords,
)


def _setup_fonts() -> None:
    if sys.platform == "darwin":
        plt.rcParams["font.family"] = ["AppleGothic", "Apple SD Gothic Neo", "DejaVu Sans"]
    else:
        plt.rcParams["font.family"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def make_fig1_quantitative(data_path: Path, out_path: Path) -> None:
    records = json.loads(data_path.read_text(encoding="utf-8"))

    fig, axes = plt.subplots(2, 2, figsize=(11.5, 8.6), dpi=200)
    seed_colors = {42: "#1f77b4", 43: "#d62728", 44: "#2ca02c"}
    seed_markers = {42: "o", 43: "s", 44: "^"}

    # Panel (a): Quasi-regular qT/N and qO/N vs phi
    ax = axes[0, 0]
    phis_all = np.array([r["phi"] for r in records])
    qtn_all = np.array([r["qt_per_n"] for r in records])
    qon_all = np.array([r["qo_per_n"] for r in records])
    ax.scatter(phis_all, qtn_all, s=26, color="#0097a7", alpha=0.75, label="준정규 T / N")
    ax.scatter(phis_all, qon_all, s=26, color="#8e24aa", alpha=0.80, marker="s", label="준정규 O / N")
    ax.axvline(0.64, color="#555555", ls="--", lw=1.1, alpha=0.8)
    ax.axhline(2.0, color="#0097a7", ls=":", lw=0.9, alpha=0.6)
    ax.axhline(1.0, color="#8e24aa", ls=":", lw=0.9, alpha=0.6)
    ax.text(0.643, 1.32, "φ ≈ 0.64", fontsize=8.5, color="#444444")
    ax.set_title("(a) 충전율별 준정규 T / O 공동 밀도 (구당 개수)", fontsize=10.5, pad=8)
    ax.set_xlabel("충전율 φ", fontsize=9.5)
    ax.set_ylabel("공동 수 / N", fontsize=9.5)
    ax.set_xlim(0.49, 0.725)
    ax.set_ylim(-0.05, 2.30)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel (b): Quasi-regular T & O share (%) vs phi (Saadatfar Fig. 5c analogue)
    ax = axes[0, 1]
    t_sh = np.array([r["t_share"] * 100.0 for r in records if r["t_share"] is not None])
    o_sh = np.array([r["o_share"] * 100.0 for r in records if r["o_share"] is not None])
    p_sh = np.array([r["phi"] for r in records if r["t_share"] is not None])
    ax.scatter(p_sh, t_sh, s=26, color="#0097a7", alpha=0.75, label="T 비율 qT/(qT+qO)")
    ax.scatter(p_sh, o_sh, s=26, color="#8e24aa", alpha=0.80, marker="s", label="O 비율 qO/(qT+qO)")
    ax.axvline(0.64, color="#555555", ls="--", lw=1.1, alpha=0.8)
    ax.axhline(66.7, color="#0097a7", ls=":", lw=0.9, alpha=0.7)
    ax.axhline(33.3, color="#8e24aa", ls=":", lw=0.9, alpha=0.7)
    ax.text(0.502, 68.5, "이상 결정 T (66.7%)", fontsize=8, color="#006064")
    ax.text(0.502, 35.0, "이상 결정 O (33.3%)", fontsize=8, color="#6a1b9a")
    ax.set_title("(b) 준정규 T / O 구성비 (2:1 수렴)", fontsize=10.5, pad=8)
    ax.set_xlabel("충전율 φ", fontsize=9.5)
    ax.set_ylabel("구성비 (%)", fontsize=9.5)
    ax.set_xlim(0.49, 0.725)
    ax.set_ylim(-3, 105)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="center left")

    # Panel (c): Strict contact T & O motifs (delta=0.01) vs phi
    ax = axes[1, 0]
    ts_all = np.array([r["t_strict"] for r in records])
    os_all = np.array([r["o_strict"] for r in records])
    ax.scatter(phis_all, ts_all, s=28, color="#00838f", alpha=0.80, label="엄격 접촉 T-motif (≤1.01)")
    ax.scatter(phis_all, os_all, s=28, color="#ad1457", alpha=0.85, marker="D", label="엄격 접촉 O-motif (≤1.01)")
    ax.axvline(0.64, color="#555555", ls="--", lw=1.1, alpha=0.8)
    ax.axvline(0.70, color="#ad1457", ls=":", lw=1.0, alpha=0.7)
    ax.text(0.642, 92, "0.64 재밍", fontsize=8, color="#444444")
    ax.text(0.696, 76, "접촉 잠김\n(φ ≈ 0.71)", fontsize=8, color="#ad1457", ha="right")
    ax.set_title("(c) 엄격 접촉 T / O-motif 출현 (2단계 지연 잠김)", fontsize=10.5, pad=8)
    ax.set_xlabel("충전율 φ", fontsize=9.5)
    ax.set_ylabel("검출 개수 (N=108)", fontsize=9.5)
    ax.set_xlim(0.49, 0.725)
    ax.set_ylim(-4, 108)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="upper left")

    # Panel (d): Global Q6 vs phi by seed
    ax = axes[1, 1]
    for sd in (42, 43, 44):
        sub = [r for r in records if r["seed"] == sd]
        ax.scatter(
            [r["phi"] for r in sub],
            [r["q6"] for r in sub],
            s=28,
            color=seed_colors[sd],
            marker=seed_markers[sd],
            alpha=0.82,
            label=f"seed {sd}",
        )
    ax.axvline(0.64, color="#555555", ls="--", lw=1.1, alpha=0.8)
    ax.axhline(0.5745, color="#333333", ls=":", lw=0.9, alpha=0.7)
    ax.axhline(0.4848, color="#777777", ls=":", lw=0.9, alpha=0.7)
    ax.text(0.502, 0.583, "FCC (0.575)", fontsize=8, color="#333333")
    ax.text(0.502, 0.493, "HCP (0.485)", fontsize=8, color="#666666")
    ax.set_title("(d) 충전율별 전역 배향 질서도 Q6", fontsize=10.5, pad=8)
    ax.set_xlabel("충전율 φ", fontsize=9.5)
    ax.set_ylabel("Q6", fontsize=9.5)
    ax.set_xlim(0.49, 0.725)
    ax.set_ylim(0.0, 0.63)
    ax.grid(True, alpha=0.25)
    ax.legend(fontsize=8.5, loc="lower right")

    fig.suptitle(
        "반지름 0.5 단위구 비열적 점진 압축 + 전단 진동 결정화 (N=108, 3 seeds)",
        fontsize=12.5,
        fontweight="bold",
        y=0.985,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def _render_3d_panel(ax, coords: np.ndarray, box_l: float, init_l: float, qo_list, title: str) -> None:
    offset = 0.5 * (init_l - box_l)
    dcoords = coords + offset

    if init_l > box_l + 1e-4:
        _draw_box_wireframe(ax, init_l, offset=0.0, color="#aaaaaa", ls=":", lw=0.8, alpha=0.6)
    _draw_box_wireframe(ax, box_l, offset=offset, color="#222222", ls="-", lw=1.1, alpha=0.85)

    # Render unit spheres (translucent when O cavities present so internal O-motifs shine through)
    alpha_s = 0.22 if len(qo_list) > 0 else 0.72
    base_rgb = np.array([0.30, 0.55, 0.80])
    all_quads = (_SPHERE_QUADS[None, :, :, :] + dcoords[:, None, None, :]).reshape(-1, 4, 3)
    shaded = np.clip(
        base_rgb[None, None, :] * _SPHERE_DIFFUSE[None, :, None] + _SPHERE_SPECULAR[None, :, None],
        0.0,
        1.0,
    )
    fc = np.empty((len(dcoords), len(_SPHERE_QUADS), 4), dtype=np.float64)
    fc[:, :, :3] = shaded
    fc[:, :, 3] = alpha_s
    ax.add_collection3d(
        Poly3DCollection(all_quads, facecolors=fc.reshape(-1, 4), edgecolors="none", linewidths=0.0, antialiased=False)
    )

    # Render quasi-regular O cavities in purple
    if len(qo_list) > 0:
        oct_idx = [
            (0, 2, 3), (0, 3, 4), (0, 4, 5), (0, 5, 2),
            (1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 2),
        ]
        o_faces = []
        for motif in qo_list:
            pts = _unwrap_motif_coords(coords, motif, box_l) + offset
            for f0, f1, f2 in oct_idx:
                o_faces.append([pts[f0], pts[f1], pts[f2]])
        ax.add_collection3d(
            Poly3DCollection(
                o_faces,
                facecolors=(0.61, 0.15, 0.69, 0.40),
                edgecolors=(0.38, 0.06, 0.45, 0.85),
                linewidths=0.65,
            )
        )

    pad = RADIUS
    ax.set_xlim(-pad, init_l + pad)
    ax.set_ylim(-pad, init_l + pad)
    ax.set_zlim(-pad, init_l + pad)
    ax.set_box_aspect([1, 1, 1])
    ax.set_axis_off()
    ax.view_init(elev=22, azim=36)
    ax.set_title(title, fontsize=10, pad=4)


def make_fig2_3d_snapshots(out_path: Path) -> None:
    sess = CompressionSession(n_spheres=108, initial_phi=0.50, seed=43, contact_tol=0.01)
    init_l = sess.box_length
    snap1 = (sess.coords.copy(), sess.box_length, sess.current_stats())

    while sess.compress_step(0.01)[0]:
        pass
    snap2 = (sess.coords.copy(), sess.box_length, sess.current_stats())

    for _ in range(6):
        sess.perturb("shear")
        while sess.compress_step(0.005)[0]:
            pass
    snap3 = (sess.coords.copy(), sess.box_length, sess.current_stats())

    fig = plt.figure(figsize=(13.2, 4.6), dpi=200)
    panels = [
        (snap1, "① 초기 배치 (φ=0.5000)"),
        (snap2, "② 최초 재밍 (φ=0.6250)"),
        (snap3, "③ 전단 6회 후 결정화 (φ=0.7106)"),
    ]
    for i, ((c, bl, st), heading) in enumerate(panels, start=1):
        ax = fig.add_subplot(1, 3, i, projection="3d")
        sub = f"{heading}\n준정규 O={len(st.qo_cavities)}개, Q6={st.q6_global:.3f}"
        _render_3d_panel(ax, c, bl, init_l, st.qo_cavities, sub)

    fig.suptitle(
        "seed 43 (N=108): φ=0.50 출발 → 재밍 → 전단 진동에 따른 준정규 O-공동(보라) 급증",
        fontsize=11.5,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.92])
    fig.savefig(out_path, dpi=200)
    plt.close(fig)


def main() -> None:
    _setup_fonts()
    notes_dir = Path("Notes")
    notes_dir.mkdir(exist_ok=True)
    make_fig1_quantitative(
        Path("Code/packing/saadatfar_comparison_n108.json"),
        notes_dir / "fig1_to_transition.png",
    )
    make_fig2_3d_snapshots(notes_dir / "fig2_3d_comparison.png")
    print("Saved Notes/fig1_to_transition.png and Notes/fig2_3d_comparison.png")


if __name__ == "__main__":
    main()
