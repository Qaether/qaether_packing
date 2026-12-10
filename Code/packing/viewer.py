"""Interactive 3D Python viewer for progressive compression of radius-0.5 unit spheres."""

from __future__ import annotations

import math
import sys
import tkinter as tk
from tkinter import messagebox, ttk

import matplotlib
import numpy as np

matplotlib.use("TkAgg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from .analysis import PackingStats
from .generator import DIAMETER, RADIUS
from .session import CompressionSession


def _configure_matplotlib_fonts() -> None:
    """Configure Korean-capable fonts on macOS with safe fallback."""
    if sys.platform == "darwin":
        plt.rcParams["font.family"] = ["AppleGothic", "Apple SD Gothic Neo", "DejaVu Sans"]
    else:
        plt.rcParams["font.family"] = ["DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


def _build_uv_sphere_template(
    radius: float = RADIUS, nu: int = 20, nv: int = 12
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return smooth UV-sphere quad vertices (M, 4, 3) plus precomputed diffuse and specular shading."""
    u = np.linspace(0.0, 2.0 * math.pi, nu + 1)
    v = np.linspace(0.0, math.pi, nv + 1)
    x = radius * np.outer(np.cos(u), np.sin(v))
    y = radius * np.outer(np.sin(u), np.sin(v))
    z = radius * np.outer(np.ones_like(u), np.cos(v))

    quads = np.empty((nu * nv, 4, 3), dtype=np.float64)
    normals = np.empty((nu * nv, 3), dtype=np.float64)
    k = 0
    for i in range(nu):
        for j in range(nv):
            q = np.array(
                [
                    [x[i, j], y[i, j], z[i, j]],
                    [x[i + 1, j], y[i + 1, j], z[i + 1, j]],
                    [x[i + 1, j + 1], y[i + 1, j + 1], z[i + 1, j + 1]],
                    [x[i, j + 1], y[i, j + 1], z[i, j + 1]],
                ],
                dtype=np.float64,
            )
            quads[k] = q
            n = q.mean(axis=0)
            norm = float(np.linalg.norm(n))
            normals[k] = n / norm if norm > 1e-12 else np.array([0.0, 0.0, 1.0])
            k += 1

    light = np.array([0.45, -0.55, 0.70], dtype=np.float64)
    light /= np.linalg.norm(light)
    view = np.array([0.55, -0.55, 0.63], dtype=np.float64)
    view /= np.linalg.norm(view)
    half_v = light + view
    half_v /= np.linalg.norm(half_v)

    diffuse = 0.34 + 0.66 * np.clip(normals @ light, 0.0, 1.0)
    specular = 0.22 * (np.clip(normals @ half_v, 0.0, 1.0) ** 14)
    return quads, diffuse, specular


_SPHERE_QUADS, _SPHERE_DIFFUSE, _SPHERE_SPECULAR = _build_uv_sphere_template(RADIUS)


def _unwrap_motif_coords(
    coords: np.ndarray, indices: tuple[int, ...], box_l: float
) -> np.ndarray:
    """Unwrap motif vertices under PBC and shift so centroid lies inside [0, L)^3."""
    anchor = coords[indices[0]]
    pts = [anchor]
    for idx in indices[1:]:
        diff = coords[idx] - anchor
        diff -= box_l * np.round(diff / box_l)
        pts.append(anchor + diff)
    arr = np.asarray(pts, dtype=np.float64)
    centroid = np.mean(arr, axis=0)
    shift = -np.floor(centroid / box_l) * box_l
    return arr + shift


def _draw_box_wireframe(
    ax, box_l: float, offset: float = 0.0, color: str = "#444444", ls: str = "--", lw: float = 1.0, alpha: float = 1.0
) -> None:
    """Draw [offset, offset + L]^3 cell edges."""
    lo = offset
    hi = offset + box_l
    corners = np.array(
        [
            [lo, lo, lo], [hi, lo, lo], [hi, hi, lo], [lo, hi, lo],
            [lo, lo, hi], [hi, lo, hi], [hi, hi, hi], [lo, hi, hi],
        ],
        dtype=np.float64,
    )
    edge_idx = [
        (0, 1), (1, 2), (2, 3), (3, 0),
        (4, 5), (5, 6), (6, 7), (7, 4),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    segments = [(corners[a], corners[b]) for a, b in edge_idx]
    ax.add_collection3d(
        Line3DCollection(segments, colors=color, linewidths=lw, linestyles=ls, alpha=alpha)
    )


class UnitSpherePackingApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("단위구 점진 압축 · 재밍 · 퍼터베이션 뷰어")
        self.root.geometry("1200x880")

        self.session: CompressionSession | None = None
        self.initial_box_length: float = 1.0
        self.current_stats: PackingStats | None = None
        self.auto_running: bool = False
        self._after_id: str | None = None

        self._build_ui()
        self.reset_packing()

    def _build_ui(self) -> None:
        main = ttk.Frame(self.root, padding=8)
        main.pack(fill=tk.BOTH, expand=True)

        # Left control panel
        ctrl = ttk.Frame(main, width=320)
        ctrl.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 8))
        ctrl.pack_propagate(False)

        ttk.Label(ctrl, text="1. 초기 배치 (φ = 0.50)", font=("", 11, "bold")).pack(
            anchor=tk.W, pady=(0, 4)
        )

        row_n = ttk.Frame(ctrl)
        row_n.pack(fill=tk.X, pady=2)
        ttk.Label(row_n, text="구 개수 (N):").pack(side=tk.LEFT)
        self.var_n = tk.StringVar(value="108")
        ttk.Combobox(
            row_n, textvariable=self.var_n, values=["32", "64", "108", "256"], width=10
        ).pack(side=tk.RIGHT)

        row_seed = ttk.Frame(ctrl)
        row_seed.pack(fill=tk.X, pady=2)
        ttk.Label(row_seed, text="시드 (Seed):").pack(side=tk.LEFT)
        self.var_seed = tk.StringVar(value="42")
        ttk.Entry(row_seed, textvariable=self.var_seed, width=10).pack(side=tk.RIGHT)

        ttk.Button(ctrl, text="초기화 (φ = 0.50 배치)", command=self.reset_packing).pack(
            fill=tk.X, pady=(4, 6)
        )

        ttk.Separator(ctrl, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=5)
        ttk.Label(ctrl, text="2. 충전율 점진 압축", font=("", 11, "bold")).pack(
            anchor=tk.W, pady=(0, 4)
        )

        row_dphi = ttk.Frame(ctrl)
        row_dphi.pack(fill=tk.X, pady=2)
        ttk.Label(row_dphi, text="단계당 증가량 (Δφ):").pack(side=tk.LEFT)
        self.var_dphi = tk.StringVar(value="0.01")
        ttk.Combobox(
            row_dphi,
            textvariable=self.var_dphi,
            values=["0.002", "0.005", "0.01", "0.02"],
            width=10,
        ).pack(side=tk.RIGHT)

        btn_row = ttk.Frame(ctrl)
        btn_row.pack(fill=tk.X, pady=(4, 4))
        ttk.Button(btn_row, text="한 단계 압축 (+Δφ)", command=self.step_compress).pack(
            side=tk.LEFT, fill=tk.X, expand=True, padx=(0, 3)
        )
        self.btn_auto = ttk.Button(
            btn_row, text="연속 압축 시작", command=self.toggle_auto_compress
        )
        self.btn_auto.pack(side=tk.RIGHT, fill=tk.X, expand=True, padx=(3, 0))

        # Status / Jamming Alarm Banner
        self.alarm_label = tk.Label(
            ctrl,
            text="압축 대기 중",
            bg="#e8f5e9",
            fg="#1b5e20",
            font=("", 10, "bold"),
            wraplength=295,
            justify=tk.LEFT,
            padx=8,
            pady=6,
            relief=tk.GROOVE,
        )
        self.alarm_label.pack(fill=tk.X, pady=(4, 6))

        ttk.Separator(ctrl, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=5)
        ttk.Label(ctrl, text="3. 퍼터베이션 (재밍 해소 / 재배열)", font=("", 11, "bold")).pack(
            anchor=tk.W, pady=(0, 4)
        )

        row_p = ttk.Frame(ctrl)
        row_p.pack(fill=tk.X, pady=2)
        self.var_perturb = tk.StringVar(value="shear")
        for idx, (lbl, val) in enumerate(
            [("전단 진동", "shear"), ("약함", "weak"), ("보통", "medium"), ("강함", "strong")]
        ):
            ttk.Radiobutton(row_p, text=lbl, value=val, variable=self.var_perturb).grid(
                row=idx // 2, column=idx % 2, sticky="w", padx=4, pady=1
            )

        self.btn_perturb = ttk.Button(
            ctrl, text="퍼터베이션 적용", command=self.apply_perturbation
        )
        self.btn_perturb.pack(fill=tk.X, pady=(4, 6))

        ttk.Separator(ctrl, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=5)
        ttk.Label(ctrl, text="4. 시각화 옵션", font=("", 11, "bold")).pack(
            anchor=tk.W, pady=(0, 3)
        )

        row_tol = ttk.Frame(ctrl)
        row_tol.pack(fill=tk.X, pady=2)
        ttk.Label(row_tol, text="접촉 허용오차 (δ):").pack(side=tk.LEFT)
        self.var_tol = tk.StringVar(value="0.02")
        cb_tol = ttk.Combobox(
            row_tol,
            textvariable=self.var_tol,
            values=["0.001", "0.01", "0.02", "0.05"],
            width=10,
        )
        cb_tol.pack(side=tk.RIGHT)
        cb_tol.bind("<<ComboboxSelected>>", lambda _e: self._on_tol_change())

        row_ren = ttk.Frame(ctrl)
        row_ren.pack(fill=tk.X, pady=2)
        self.var_render = tk.StringVar(value="spheres")
        ttk.Radiobutton(
            row_ren, text="3D 단위구", value="spheres", variable=self.var_render, command=self.redraw_plots
        ).pack(side=tk.LEFT)
        ttk.Radiobutton(
            row_ren, text="중심점+접촉망", value="points", variable=self.var_render, command=self.redraw_plots
        ).pack(side=tk.LEFT, padx=8)

        row_col = ttk.Frame(ctrl)
        row_col.pack(fill=tk.X, pady=2)
        ttk.Label(row_col, text="색상 기준:").pack(side=tk.LEFT)
        self.var_color = tk.StringVar(value="contacts")
        cb_col = ttk.Combobox(
            row_col,
            textvariable=self.var_color,
            values=["contacts", "nn_dist", "uniform"],
            state="readonly",
            width=12,
        )
        cb_col.pack(side=tk.RIGHT)
        cb_col.bind("<<ComboboxSelected>>", lambda _e: self.redraw_plots())

        self.var_show_contacts = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            ctrl, text="접촉선 표시", variable=self.var_show_contacts, command=self.redraw_plots
        ).pack(anchor=tk.W, pady=1)

        row_motif_mode = ttk.Frame(ctrl)
        row_motif_mode.pack(fill=tk.X, pady=2)
        self.var_motif_mode = tk.StringVar(value="strict")
        ttk.Radiobutton(
            row_motif_mode,
            text="엄격 T/O (≤1+δ)",
            value="strict",
            variable=self.var_motif_mode,
            command=self.redraw_plots,
        ).pack(side=tk.LEFT)
        ttk.Radiobutton(
            row_motif_mode,
            text="준정규 T/O (≤1.255)",
            value="quasi",
            variable=self.var_motif_mode,
            command=self.redraw_plots,
        ).pack(side=tk.LEFT, padx=6)

        self.var_show_t = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            ctrl, text="T-motif 표시 (정사면체 · 청록)", variable=self.var_show_t, command=self.redraw_plots
        ).pack(anchor=tk.W, pady=1)

        self.var_show_o = tk.BooleanVar(value=True)
        ttk.Checkbutton(
            ctrl, text="O-motif 표시 (정팔면체 · 보라)", variable=self.var_show_o, command=self.redraw_plots
        ).pack(anchor=tk.W, pady=1)

        z_hdr = ttk.Frame(ctrl)
        z_hdr.pack(fill=tk.X, pady=(4, 0))
        ttk.Label(z_hdr, text="Z-단면 상한:").pack(side=tk.LEFT)
        self.var_zmax = tk.DoubleVar(value=1.0)
        self.lbl_zmax = ttk.Label(z_hdr, text="100%")
        self.lbl_zmax.pack(side=tk.RIGHT)
        ttk.Scale(
            ctrl, from_=0.20, to=1.0, variable=self.var_zmax, command=self._on_zslice_slider
        ).pack(fill=tk.X, pady=2)

        ttk.Separator(ctrl, orient=tk.HORIZONTAL).pack(fill=tk.X, pady=5)
        ttk.Label(ctrl, text="현재 상태 요약", font=("", 10, "bold")).pack(anchor=tk.W)
        self.txt_summary = tk.Text(ctrl, height=10, width=36, font=("Menlo", 10), state=tk.DISABLED)
        self.txt_summary.pack(fill=tk.BOTH, expand=True, pady=(3, 0))

        # Right 3D plot area
        right = ttk.Frame(main)
        right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        self.fig = Figure(figsize=(8.6, 8.2), dpi=100)
        self.fig.subplots_adjust(left=0.01, right=0.99, top=0.94, bottom=0.01)
        self.ax3d = self.fig.add_subplot(111, projection="3d")

        self.canvas = FigureCanvasTkAgg(self.fig, master=right)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        toolbar = NavigationToolbar2Tk(self.canvas, right)
        toolbar.update()

    def _set_alarm_banner(self, text: str, jammed: bool = False) -> None:
        if jammed:
            self.alarm_label.config(text=f"⚠ {text}", bg="#ffebee", fg="#b71c1c")
        else:
            self.alarm_label.config(text=text, bg="#e8f5e9", fg="#1b5e20")

    def _stop_auto(self) -> None:
        self.auto_running = False
        if self._after_id is not None:
            self.root.after_cancel(self._after_id)
            self._after_id = None
        self.btn_auto.config(text="연속 압축 시작")

    def reset_packing(self) -> None:
        self._stop_auto()
        try:
            n_spheres = int(self.var_n.get())
            seed = int(self.var_seed.get())
            tol = float(self.var_tol.get())
        except ValueError as exc:
            messagebox.showerror("입력 오류", str(exc))
            return

        self.session = CompressionSession(
            n_spheres=n_spheres, initial_phi=0.50, seed=seed, contact_tol=tol
        )
        self.initial_box_length = self.session.box_length
        self.current_stats = self.session.current_stats()
        self._set_alarm_banner(self.session.status_message, jammed=False)
        self._update_summary()
        self.redraw_plots()

    def _on_tol_change(self) -> None:
        if self.session is None:
            return
        try:
            tol = float(self.var_tol.get())
        except ValueError:
            return
        self.current_stats = self.session.set_contact_tol(tol)
        self._update_summary()
        self.redraw_plots()

    def _on_zslice_slider(self, val: str) -> None:
        self.lbl_zmax.config(text=f"{int(float(val) * 100)}%")
        if self.current_stats is not None:
            self.redraw_plots()

    def step_compress(self) -> bool:
        if self.session is None:
            return False
        try:
            dphi = float(self.var_dphi.get())
        except ValueError as exc:
            messagebox.showerror("입력 오류", str(exc))
            return False

        ok, stats, msg = self.session.compress_step(dphi=dphi)
        self.current_stats = stats
        self._set_alarm_banner(msg, jammed=not ok)
        self._update_summary()
        self.redraw_plots()

        if not ok:
            self._stop_auto()
            self.root.bell()
            messagebox.showwarning(
                "재밍 알람 (압축 한계)",
                f"{msg}\n\n"
                f"현재 φ = {stats.actual_phi:.4f}, 평균 접촉수 = {stats.mean_contacts:.2f}\n"
                "퍼터베이션을 적용해 재배열하거나 Δφ를 더 작게 줄여 보세요.",
            )
        return ok

    def toggle_auto_compress(self) -> None:
        if self.auto_running:
            self._stop_auto()
            return
        self.auto_running = True
        self.btn_auto.config(text="연속 압축 정지")
        self._auto_tick()

    def _auto_tick(self) -> None:
        if not self.auto_running:
            return
        ok = self.step_compress()
        if ok and self.auto_running:
            self._after_id = self.root.after(120, self._auto_tick)

    def apply_perturbation(self) -> None:
        if self.session is None:
            return
        self._stop_auto()
        strength = self.var_perturb.get()
        _, stats, msg = self.session.perturb(strength=strength)
        self.current_stats = stats
        self._set_alarm_banner(msg, jammed=False)
        self._update_summary()
        self.redraw_plots()

    def _update_summary(self) -> None:
        sess = self.session
        st = self.current_stats
        if sess is None or st is None:
            return
        qr_ratio = (
            f"{len(st.qt_cavities) / len(st.qo_cavities):.2f}:1"
            if len(st.qo_cavities) > 0
            else "-"
        )
        lines = [
            f"단계 / 퍼터베이션: {sess.step_count} / {sess.perturb_count}",
            f"구 개수 N        : {st.n_spheres}",
            f"현재 충전율 φ    : {st.actual_phi:.5f}",
            f"최소 중심 거리   : {st.min_distance:.6f}",
            f"평균 접촉수 <Z>  : {st.mean_contacts:.2f}",
            f"엄격 T / O       : {len(st.t_motifs)} / {len(st.o_motifs)}",
            f"준정규 T / O     : {len(st.qt_cavities)} / {len(st.qo_cavities)}",
            f"준정규 T:O 비율  : {qr_ratio}",
            f"배향 질서도 Q6   : {st.q6_global:.4f}",
        ]
        self.txt_summary.config(state=tk.NORMAL)
        self.txt_summary.delete("1.0", tk.END)
        self.txt_summary.insert("1.0", "\n".join(lines))
        self.txt_summary.config(state=tk.DISABLED)

    def redraw_plots(self) -> None:
        sess = self.session
        st = self.current_stats
        if sess is None or st is None:
            return

        coords = sess.coords
        box_l = sess.box_length
        init_l = max(self.initial_box_length, box_l)
        # Center the shrinking cube inside the fixed initial L0 viewport
        offset = 0.5 * (init_l - box_l)
        display_coords = coords + offset

        z_cut = self.var_zmax.get() * box_l
        mask = coords[:, 2] <= z_cut + 1e-9

        color_mode = self.var_color.get()
        if color_mode == "contacts":
            vals = st.contact_counts.astype(np.float64)
            vmax = max(12.0, float(np.max(vals)))
            colors = plt.cm.viridis(vals / max(vmax, 1e-9))
        elif color_mode == "nn_dist":
            vals = st.nn_distances
            vmax = max(1.08, float(np.percentile(vals, 95)))
            colors = plt.cm.plasma_r(np.clip((vals - 1.0) / max(vmax - 1.0, 1e-9), 0.0, 1.0))
        else:
            colors = np.tile(np.array([0.24, 0.52, 0.78, 1.0]), (len(coords), 1))

        # --- 3D View ---
        elev = self.ax3d.elev if hasattr(self.ax3d, "elev") else 24
        azim = self.ax3d.azim if hasattr(self.ax3d, "azim") else 38
        self.ax3d.cla()
        # Faint outer wireframe of initial phi=0.50 cube + solid shrinking current cube
        if init_l > box_l + 1e-4:
            _draw_box_wireframe(
                self.ax3d, init_l, offset=0.0, color="#aaaaaa", ls=":", lw=0.9, alpha=0.6
            )
        _draw_box_wireframe(
            self.ax3d, box_l, offset=offset, color="#222222", ls="-", lw=1.3, alpha=0.9
        )

        vis_idx = np.where(mask)[0]
        use_quasi = self.var_motif_mode.get() == "quasi"
        active_t = st.qt_cavities if use_quasi else st.t_motifs
        active_o = st.qo_cavities if use_quasi else st.o_motifs

        motifs_active = (
            (self.var_show_t.get() and len(active_t) > 0)
            or (self.var_show_o.get() and len(active_o) > 0)
        )
        sphere_alpha = 0.24 if motifs_active else 0.78

        if self.var_render.get() == "spheres" and len(vis_idx) <= 300:
            if len(vis_idx) > 0:
                vis_coords = display_coords[vis_idx]
                all_quads = (
                    _SPHERE_QUADS[None, :, :, :] + vis_coords[:, None, None, :]
                ).reshape(-1, 4, 3)
                base_rgb = colors[vis_idx, :3]
                shaded_rgb = np.clip(
                    base_rgb[:, None, :] * _SPHERE_DIFFUSE[None, :, None]
                    + _SPHERE_SPECULAR[None, :, None],
                    0.0,
                    1.0,
                )
                fc = np.empty((len(vis_idx), len(_SPHERE_QUADS), 4), dtype=np.float64)
                fc[:, :, :3] = shaded_rgb
                fc[:, :, 3] = sphere_alpha
                self.ax3d.add_collection3d(
                    Poly3DCollection(
                        all_quads,
                        facecolors=fc.reshape(-1, 4),
                        edgecolors="none",
                        linewidths=0.0,
                        antialiased=False,
                    )
                )
        else:
            self.ax3d.scatter(
                display_coords[vis_idx, 0],
                display_coords[vis_idx, 1],
                display_coords[vis_idx, 2],
                c=colors[vis_idx],
                s=90,
                depthshade=True,
                edgecolors="#222222",
                linewidths=0.4,
            )

        # T-motifs / quasi-regular T cavities
        if self.var_show_t.get() and len(active_t) > 0:
            t_faces = []
            tet_idx = [(0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)]
            for motif in active_t:
                pts = _unwrap_motif_coords(coords, motif, box_l)
                if np.mean(pts[:, 2]) <= z_cut + 1e-9:
                    dpts = pts + offset
                    for f0, f1, f2 in tet_idx:
                        t_faces.append([dpts[f0], dpts[f1], dpts[f2]])
            if t_faces:
                self.ax3d.add_collection3d(
                    Poly3DCollection(
                        t_faces,
                        facecolors=(0.0, 0.74, 0.83, 0.42),
                        edgecolors=(0.0, 0.42, 0.52, 0.90),
                        linewidths=0.9,
                    )
                )

        # O-motifs / quasi-regular O cavities
        if self.var_show_o.get() and len(active_o) > 0:
            o_faces = []
            oct_idx = [
                (0, 2, 3), (0, 3, 4), (0, 4, 5), (0, 5, 2),
                (1, 2, 3), (1, 3, 4), (1, 4, 5), (1, 5, 2),
            ]
            for motif in active_o:
                pts = _unwrap_motif_coords(coords, motif, box_l)
                if np.mean(pts[:, 2]) <= z_cut + 1e-9:
                    dpts = pts + offset
                    for f0, f1, f2 in oct_idx:
                        o_faces.append([dpts[f0], dpts[f1], dpts[f2]])
            if o_faces:
                self.ax3d.add_collection3d(
                    Poly3DCollection(
                        o_faces,
                        facecolors=(0.61, 0.15, 0.69, 0.36),
                        edgecolors=(0.40, 0.08, 0.48, 0.90),
                        linewidths=0.9,
                    )
                )

        # Contact lines
        if self.var_show_contacts.get() and len(st.contact_pairs) > 0:
            segs = []
            for i, j in st.contact_pairs:
                if not (mask[i] and mask[j]):
                    continue
                if np.linalg.norm(coords[i] - coords[j]) <= DIAMETER + st.contact_tol + 1e-6:
                    segs.append((display_coords[i], display_coords[j]))
            if segs:
                self.ax3d.add_collection3d(
                    Line3DCollection(segs, colors="#d62728", linewidths=1.1, alpha=0.65)
                )

        # Fixed camera bounds based on initial L0 so spheres keep constant size while cube shrinks!
        pad = RADIUS
        self.ax3d.set_xlim(-pad, init_l + pad)
        self.ax3d.set_ylim(-pad, init_l + pad)
        self.ax3d.set_zlim(-pad, init_l + pad)
        self.ax3d.set_box_aspect([1, 1, 1])
        self.ax3d.set_axis_off()
        self.ax3d.view_init(elev=elev, azim=azim)
        title_suffix = "  [재밍]" if sess.jammed else ""
        self.ax3d.set_title(
            f"φ = {st.actual_phi:.4f}{title_suffix}",
            fontsize=12,
            color="#b71c1c" if sess.jammed else "#111111",
        )

        self.canvas.draw_idle()


def main() -> None:
    if sys.platform == "darwin" and tk.TkVersion < 8.6:
        print(
            f"경고: 현재 Tk 버전({tk.TkVersion})은 macOS에서 빈 창 문제가 발생할 수 있습니다.\n"
            "프로젝트 가상환경(.venv/bin/python -m Code.packing.viewer)으로 실행해 주세요.",
            file=sys.stderr,
        )
        sys.exit(1)

    _configure_matplotlib_fonts()
    root = tk.Tk()
    UnitSpherePackingApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
