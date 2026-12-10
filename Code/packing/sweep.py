"""CLI sweep script for radius-0.5 unit-sphere packings across phi in [0.50, 0.7405]."""

from __future__ import annotations

import argparse
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .analysis import analyze_packing
from .generator import FCC_MAX_PHI, generate_packing


def run_sweep(n_spheres: int = 108, seed: int = 42, contact_tol: float = 0.01) -> None:
    phis = [0.50, 0.54, 0.58, 0.60, 0.62, 0.64, 0.68, 0.72, FCC_MAX_PHI]
    print(f"# 반지름 0.5 단위구 충전율 스캔 (N={n_spheres}, seed={seed}, δ={contact_tol})\n")

    for method, title in [("random", "무작위 압축 (Random Compression)"), ("fcc_mc", "FCC + MC 열교란")]:
        print(f"## {title}\n")
        print("| 목표 φ | 실제 φ | 셀 크기 L | 최소 거리 | 평균 최근접 거리 | 평균 접촉수 <Z> | 근접수 (δ=0.05) | 질서도 Q6 |")
        print("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for p in phis:
            res = generate_packing(n_spheres, p, method=method, seed=seed)
            st = analyze_packing(res, contact_tol=contact_tol)
            print(
                f"| {st.target_phi:.4f} | {st.actual_phi:.4f} | {st.box_length:.3f} | "
                f"{st.min_distance:.6f} | {st.nn_mean:.4f} | {st.mean_contacts:.2f} | "
                f"{st.mean_near_contacts:.2f} | {st.q6_global:.4f} |"
            )
        print()


def main() -> None:
    parser = argparse.ArgumentParser(description="Unit-sphere packing sweep (0.50 to 0.7405)")
    parser.add_argument("-n", "--num-spheres", type=int, default=108)
    parser.add_argument("-s", "--seed", type=int, default=42)
    parser.add_argument("--tol", type=float, default=0.01)
    args = parser.parse_args()
    run_sweep(n_spheres=args.num_spheres, seed=args.seed, contact_tol=args.tol)


if __name__ == "__main__":
    main()
