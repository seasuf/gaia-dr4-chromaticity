#!/usr/bin/env python3
"""Minimal end-to-end examples for `gaia_chromaticity` (M-dwarf and extreme-blue modules).

Usage:
    python3 examples/run_example.py
    python3 examples/run_example.py --module m_dwarf
    python3 examples/run_example.py --module blue --data-dir /path/to/data
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

# Support running directly from an uninstalled source checkout
REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gaia_chromaticity import (  # noqa: E402
    BlueChromaticityCorrector,
    MDwarfChromaticityCorrector,
    compute_bary_day_j2015,
    verify_bundled_artifacts,
)


def _load_common_csv(csv_path: Path) -> tuple[list[dict[str, str]], dict[str, Any]]:
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    common: dict[str, Any] = {
        "source_id": rows[0]["source_id"],
        "transit_id": np.array([int(r["transit_id"]) for r in rows], dtype=np.int64),
        "obs_time_tcb": np.array([int(r["obs_time_tcb"]) for r in rows], dtype=np.int64),
        "obs_time_bary_corr": np.array(
            [float(r["obs_time_bary_corr"]) for r in rows], dtype=np.float64
        ),
        "al_mas": np.array([float(r["al_mas"]) for r in rows], dtype=np.float64),
        "nu_eff": np.array(
            [float(r["nu_eff_used_in_astrometry"]) for r in rows], dtype=np.float64
        ),
        "g_mag": float(rows[0]["g_mag"]),
        "ipd_frac_multi_peak": int(rows[0]["ipd_frac_multi_peak"]),
        "g_class": np.array([int(r["g_class"]) for r in rows], dtype=np.int32),
        "quality_mask": np.array(
            [r["quality_mask"].strip().lower() == "true" for r in rows], dtype=bool
        ),
    }
    return rows, common


def _print_result(title: str, result: Any) -> None:
    print(f"=== {title} Summary ===")
    print(json.dumps(result.to_dict(include_arrays=False, json_safe=True), indent=2))
    print(f"\n=== {title} Per-Epoch Output ===")
    print("idx  gr  fov   tau_raw   tau_clip  clip  template_mas  al_raw_mas  al_corr_mas")
    for i in range(result.n_transits):
        print(
            f"{i:3d}  {int(result.granule[i]):2d}  {int(result.fov[i]):3d}  "
            f"{result.tau_raw[i]:+8.4f}  {result.tau_clipped[i]:+8.4f}  "
            f"{str(bool(result.tau_was_clipped[i])):5s}  "
            f"{result.template_mas[i]:+12.6f}  "
            f"{result.al_uncorrected_mas[i]:+10.4f}  "
            f"{result.al_corrected_mas[i]:+11.6f}"
        )


def run_m_dwarf_example(data_dir: Path | None, verify_sha256: bool) -> int:
    csv_path = Path(__file__).resolve().parent / "example_m_dwarf_binary.csv"
    rows, star = _load_common_csv(csv_path)
    m_g = float(rows[0]["m_g"])
    parallax_mas = float(rows[0]["parallax_mas"])
    is_binary = rows[0].get("is_binary", "false").strip().lower() == "true"

    if verify_sha256:
        report = verify_bundled_artifacts("m_dwarf", data_dir=data_dir, strict=False)
        if not report["ok"]:
            print(
                f"Frozen M-dwarf artifacts failed verification in {report['data_dir']} "
                f"(missing={report['missing_files']}, mismatched={report['mismatched_files']}).",
                file=sys.stderr,
            )
            return 1

    corrector = MDwarfChromaticityCorrector(
        data_dir=data_dir,
        verify_sha256=verify_sha256,
    )
    result = corrector.correct(
        al_mas=star["al_mas"],
        transit_id=star["transit_id"],
        obs_time_tcb=star["obs_time_tcb"],
        obs_time_bary_corr=star["obs_time_bary_corr"],
        nu_eff_used_in_astrometry=star["nu_eff"],
        g_mag=star["g_mag"],
        m_g=m_g,
        parallax_mas=parallax_mas,
        ipd_frac_multi_peak=star["ipd_frac_multi_peak"],
        g_class=star["g_class"],
        quality_mask=star["quality_mask"],
        is_binary=is_binary,
        source_id=str(star["source_id"]),
    )

    bary_days = compute_bary_day_j2015(star["obs_time_tcb"], star["obs_time_bary_corr"])
    assert np.allclose(bary_days, result.bary_day_j2015)

    _print_result("M-Dwarf Binary (C_md_allsky_weighted_b3)", result)
    return 0


def run_blue_example(data_dir: Path | None, verify_sha256: bool) -> int:
    csv_path = Path(__file__).resolve().parent / "example_blue_single.csv"
    rows, star = _load_common_csv(csv_path)
    bp_rp = float(rows[0]["bp_rp"])

    if verify_sha256:
        report = verify_bundled_artifacts("blue", data_dir=data_dir, strict=False)
        if not report["ok"]:
            print(
                f"Frozen blue artifacts failed verification in {report['data_dir']} "
                f"(missing={report['missing_files']}, mismatched={report['mismatched_files']}).",
                file=sys.stderr,
            )
            return 1

    corrector = BlueChromaticityCorrector(
        data_dir=data_dir,
        verify_sha256=verify_sha256,
    )
    result = corrector.correct(
        al_mas=star["al_mas"],
        transit_id=star["transit_id"],
        obs_time_tcb=star["obs_time_tcb"],
        obs_time_bary_corr=star["obs_time_bary_corr"],
        nu_eff_used_in_astrometry=star["nu_eff"],
        g_mag=star["g_mag"],
        bp_rp=bp_rp,
        ipd_frac_multi_peak=star["ipd_frac_multi_peak"],
        g_class=star["g_class"],
        quality_mask=star["quality_mask"],
        source_id=str(star["source_id"]),
    )

    bary_days = compute_bary_day_j2015(star["obs_time_tcb"], star["obs_time_bary_corr"])
    assert np.allclose(bary_days, result.bary_day_j2015)

    _print_result("Extreme-Blue Single (C_bl_allsky_balanced)", result)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run minimal gaia_chromaticity examples (M-dwarf and extreme-blue)."
    )
    parser.add_argument(
        "--module",
        choices=["all", "m_dwarf", "blue"],
        default="all",
        help="Which example module(s) to run (default: all).",
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=None,
        help="Optional directory holding bundled frozen calibration artifacts.",
    )
    parser.add_argument(
        "--no-verify-sha256",
        action="store_true",
        help="Disable SHA-256 check (only for synthetic/testing artifacts).",
    )
    args = parser.parse_args(argv)
    verify = not args.no_verify_sha256

    if args.module in ("all", "m_dwarf"):
        rc = run_m_dwarf_example(args.data_dir, verify)
        if rc != 0:
            return rc
    if args.module == "all":
        print()
    if args.module in ("all", "blue"):
        rc = run_blue_example(args.data_dir, verify)
        if rc != 0:
            return rc
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
