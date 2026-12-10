"""Multi-seed progressive compression + cyclic shear experiment vs. Saadatfar et al. (2017)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .session import CompressionSession


def run_single_seed(n_spheres: int = 108, seed: int = 42, shear_rounds: int = 12) -> list[dict]:
    sess = CompressionSession(n_spheres=n_spheres, initial_phi=0.50, seed=seed, contact_tol=0.01)
    records: list[dict] = []

    def log_state(phase: str, round_idx: int) -> dict:
        st = sess.current_stats()
        qt = len(st.qt_cavities)
        qo = len(st.qo_cavities)
        rec = {
            "seed": seed,
            "phase": phase,
            "round": round_idx,
            "phi": round(st.actual_phi, 5),
            "min_d": round(st.min_distance, 6),
            "mean_z": round(st.mean_contacts, 3),
            "t_strict": len(st.t_motifs),
            "o_strict": len(st.o_motifs),
            "qt": qt,
            "qo": qo,
            "qt_per_n": round(qt / n_spheres, 4),
            "qo_per_n": round(qo / n_spheres, 4),
            "to_ratio": round(qt / qo, 3) if qo > 0 else None,
            "t_share": round(qt / (qt + qo), 4) if (qt + qo) > 0 else None,
            "o_share": round(qo / (qt + qo), 4) if (qt + qo) > 0 else None,
            "q6": round(st.q6_global, 4),
        }
        records.append(rec)
        return rec

    log_state("init", 0)

    # Phase 1: Athermal progressive compression to initial jamming
    while True:
        ok, _, _ = sess.compress_step(dphi=0.01)
        if not ok:
            break
        log_state("compress", 0)
    jam0 = log_state("jam", 0)
    print(
        f"[seed={seed}] Initial jam: phi={jam0['phi']:.4f}, qT={jam0['qt']}, qO={jam0['qo']}, "
        f"strict T/O={jam0['t_strict']}/{jam0['o_strict']}, Q6={jam0['q6']:.4f}",
        flush=True,
    )

    # Phase 2: Repeated cyclic-shear perturbation + compression
    for r in range(1, shear_rounds + 1):
        sess.perturb("shear")
        while True:
            ok, _, _ = sess.compress_step(dphi=0.005)
            if not ok:
                break
        rec = log_state("shear_jam", r)
        ratio_s = f"{rec['to_ratio']:.2f}:1" if rec["to_ratio"] is not None else "-"
        print(
            f"[seed={seed}] Shear {r:2d}: phi={rec['phi']:.4f}, qT={rec['qt']:3d}, qO={rec['qo']:3d} "
            f"(T:O={ratio_s:>7s}), strict T/O={rec['t_strict']:2d}/{rec['o_strict']:2d}, Q6={rec['q6']:.4f}",
            flush=True,
        )

    return records


def summarize_and_compare(all_records: list[dict]) -> None:
    print("\n" + "=" * 86)
    print("구간별 집계 (N=108, 3 seeds 평균 — Saadatfar et al. 2017 비교)")
    print("=" * 86)

    bins = [
        (0.50, 0.54),
        (0.54, 0.58),
        (0.58, 0.62),
        (0.62, 0.64),
        (0.64, 0.66),
        (0.66, 0.68),
        (0.68, 0.70),
        (0.70, 0.75),
    ]
    print(
        "| φ 구간 | 표본수 | 평균 φ | 엄격 T / O | 준정규 T/N | 준정규 O/N | 준정규 T:O | O 비율 qO/(qT+qO) | Q6 |"
    )
    print("| --- | ---: | ---: | :---: | ---: | ---: | ---: | ---: | ---: |")
    for lo, hi in bins:
        sub = [r for r in all_records if lo <= r["phi"] < hi]
        if not sub:
            continue
        m_phi = np.mean([r["phi"] for r in sub])
        m_ts = np.mean([r["t_strict"] for r in sub])
        m_os = np.mean([r["o_strict"] for r in sub])
        m_qtn = np.mean([r["qt_per_n"] for r in sub])
        m_qon = np.mean([r["qo_per_n"] for r in sub])
        m_q6 = np.mean([r["q6"] for r in sub])
        tot_qt = sum(r["qt"] for r in sub)
        tot_qo = sum(r["qo"] for r in sub)
        ratio = f"{tot_qt / tot_qo:.2f}:1" if tot_qo > 0 else "∞"
        o_share = tot_qo / (tot_qt + tot_qo) if (tot_qt + tot_qo) > 0 else 0.0
        print(
            f"| {lo:.2f}–{hi:.2f} | {len(sub):2d} | {m_phi:.4f} | {m_ts:4.1f} / {m_os:3.1f} | "
            f"{m_qtn:.3f} | {m_qon:.3f} | {ratio:>7s} | {o_share*100:5.1f}% | {m_q6:.3f} |"
        )

    # Slope comparison below vs above phi = 0.64
    below = [r for r in all_records if r["phi"] <= 0.64]
    above = [r for r in all_records if r["phi"] > 0.64]
    if len(below) >= 2 and len(above) >= 2:
        s_qt_lo = float(np.polyfit([r["phi"] for r in below], [r["qt_per_n"] for r in below], 1)[0])
        s_qt_hi = float(np.polyfit([r["phi"] for r in above], [r["qt_per_n"] for r in above], 1)[0])
        s_qo_lo = float(np.polyfit([r["phi"] for r in below], [r["qo_per_n"] for r in below], 1)[0])
        s_qo_hi = float(np.polyfit([r["phi"] for r in above], [r["qo_per_n"] for r in above], 1)[0])
        print("\n[기울기 비교 (0.64 이하 vs. 0.64 초과)]")
        print(f"  d(qT/N)/dφ : {s_qt_lo:.2f} (≤0.64)  →  {s_qt_hi:.2f} (>0.64)")
        print(f"  d(qO/N)/dφ : {s_qo_lo:.2f} (≤0.64)  →  {s_qo_hi:.2f} (>0.64)")
        print(f"  도달 최고 φ : {max(r['phi'] for r in all_records):.4f}")
        print(f"  도달 최고 Q6: {max(r['q6'] for r in all_records):.4f}")


def main() -> None:
    t0 = time.perf_counter()
    all_records: list[dict] = []
    for seed in (42, 43, 44):
        all_records.extend(run_single_seed(n_spheres=108, seed=seed, shear_rounds=12))

    summarize_and_compare(all_records)
    out_path = Path("Code/packing/saadatfar_comparison_n108.json")
    out_path.write_text(json.dumps(all_records, indent=2), encoding="utf-8")
    print(f"\n완료 ({time.perf_counter() - t0:.1f}s), 결과 저장: {out_path}")


if __name__ == "__main__":
    main()
