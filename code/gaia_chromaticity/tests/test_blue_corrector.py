"""Comprehensive unit & integration test suite for `gaia_chromaticity`.

Runs cleanly with either stdlib `unittest` (`PYTHONPATH=src python3 -m unittest discover -s tests -v`)
or `pytest`.

- Uses a deterministic mock release bundle embedding exact Gaia DR4 Fig. B.3 boundaries
  and frozen `C_bl_allsky_balanced` coefficients for critical granules (`G05`, `G23`, `G29`)
  so the full suite passes independently of bundled file staging.
- Includes `TestLiveFrozenArtifactsParity`, which verifies the four bundled frozen files
  in `src/gaia_chromaticity/data/`.
"""
from __future__ import annotations

import csv
import io
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from typing import Any

import numpy as np

# Ensure src/ is importable when running `python3 -m unittest discover` without editable install
PKG_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PKG_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from gaia_chromaticity import (  # noqa: E402
    ArtifactIntegrityError,
    BLUE_NU_CLIP,
    BLUE_NU_REF,
    BlueChromaticityCorrector,
    BlueCorrectionResult,
    DATA_DIR,
    EXPECTED_BLUE_SHA256,
    FAILURE_BINARY_REQUIRES_PER_EPOCH_NU_EFF,
    FAILURE_BPRP_NOT_EXTREME_BLUE,
    FAILURE_CATALOG_RISK_FLAGGED,
    FAILURE_G_ABOVE_15P8_TRANSITION_OR_WC2,
    FAILURE_G_BELOW_13_WC0,
    FAILURE_HIGH_TAU_CLIP_FRAC,
    FAILURE_INSUFFICIENT_G02_G32_SUPPORT,
    FAILURE_IPD_NONZERO,
    FAILURE_IPD_NULL_OR_NAN,
    FAILURE_LOW_WC1_FRAC,
    FAILURE_NON_FINITE_INPUT,
    FAILURE_NU_ABOVE_1P89_OOD,
    FAILURE_NU_BELOW_1P79,
    J2015_NS,
    MDwarfChromaticityCorrector,
    NS_PER_DAY,
    OBMT_REF_REV,
    assign_granule_and_tau,
    bary_day_j2015_to_t_yr_j2017p5,
    clear_blue_corrector_cache,
    compute_bary_day_j2015,
    correct_blue_epoch_al,
    correct_m_dwarf_epoch_al,
    decode_ccd_row_from_transit_id,
    decode_fov_from_transit_id,
    obs_time_tcb_to_obmt_recv,
    obs_time_tcb_to_recv_day_j2015,
    sha256_file,
    validate_obs_time_tcb_int64,
    verify_bundled_artifacts,
)
from gaia_chromaticity.cli import main as cli_main  # noqa: E402

# Exact frozen critical-granule values from C_bl_allsky_balanced_metadata.json
REAL_CRITICAL_CELLS: dict[tuple[int, int], dict[str, float]] = {
    (5, 0): {
        "obmt_start": 2195.218,
        "obmt_stop": 2322.3,
        "tau_lo": -0.9820407823216215,
        "tau_hi": 0.9803180731235915,
        "c0": -0.049504943150217674,
        "ct": 0.0032198366114236095,
        "cnu": -0.06659654222040447,
    },
    (5, 1): {
        "obmt_start": 2195.218,
        "obmt_stop": 2322.3,
        "tau_lo": -0.9828177570406434,
        "tau_hi": 0.9832337526508964,
        "c0": 0.03323911796442646,
        "ct": 0.0020297909361896805,
        "cnu": 0.03500726474198485,
    },
    (23, 0): {
        "obmt_start": 6654.709,
        "obmt_stop": 6893.88,
        "tau_lo": -0.984446316497813,
        "tau_hi": 0.9789915886359672,
        "c0": -0.03737881792171824,
        "ct": 0.0035367693015478587,
        "cnu": -0.17865890690950118,
    },
    (23, 1): {
        "obmt_start": 6654.709,
        "obmt_stop": 6893.88,
        "tau_lo": -0.9843608225241591,
        "tau_hi": 0.9852335249522856,
        "c0": 0.033503462342897763,
        "ct": -0.010622131701851622,
        "cnu": 0.28951370393032144,
    },
    (29, 0): {
        "obmt_start": 8198.899,
        "obmt_stop": 8345.813,
        "tau_lo": -0.9800227695402293,
        "tau_hi": 0.9757713384780676,
        "c0": -0.08793123994876695,
        "ct": -0.02551755731765396,
        "cnu": -0.5793095897098549,
    },
    (29, 1): {
        "obmt_start": 8198.899,
        "obmt_stop": 8345.813,
        "tau_lo": -0.9784903389146119,
        "tau_hi": 0.9733517126620775,
        "c0": 0.05352821434311072,
        "ct": 0.027495618090203747,
        "cnu": 0.4944579180706561,
    },
}

REAL_BPRP_POLY3_DESC = [
    -22.168663615531297,
    -0.08689111050304668,
    -3.466595733229695,
    -0.16836723282451024,
]


def _obmt_to_tcb_ns(obmt: float) -> np.int64:
    """Inverse reception-time conversion returning exact int64 nanoseconds."""
    delta_ns = int(round((obmt - OBMT_REF_REV) / 4.0 * NS_PER_DAY))
    return np.int64(int(J2015_NS) + delta_ns)


def _make_transit_id(seq: int, fov: int, row: int = 3) -> np.int64:
    """Construct realistic 64-bit Gaia transit_id (> 2^53) with exact FoV & CCD row bits."""
    base = (100_000_000_000 + seq * 1337) << 16
    tid = base | ((fov & 1) << 15) | ((row & 7) << 12) | (seq & 0xFFF)
    return np.int64(tid)


def _build_mock_release_dir(target_dir: Path) -> dict[str, Any]:
    """Create a deterministic mock release bundle matching the exact v1.0 artifact schema
    and embedding real Fig. B.3 G05/G23/G29 boundaries & frozen coefficients."""
    target_dir.mkdir(parents=True, exist_ok=True)

    # Construct 32 strictly increasing non-overlapping intervals with realistic gaps
    # and exact real Fig. B.3 boundaries for G02/G03 (1696.000), G05, G23, G29.
    obmt_start = np.empty(32, dtype=np.float64)
    obmt_stop = np.empty(32, dtype=np.float64)

    # G01..G04 before G05 (2195.218)
    early = [
        (1078.000, 1443.000),  # G01
        (1445.000, 1696.000),  # G02 (exact Fig. B.3 G02/G03 boundary ~1696.000)
        (1696.000, 1945.000),  # G03
        (1950.000, 2190.000),  # G04 (5.218 rev gap before G05!)
        (2195.218, 2322.300),  # G05 (exact Fig. B.3)
    ]
    for idx, (s, e) in enumerate(early):
        obmt_start[idx] = s
        obmt_stop[idx] = e

    # G06..G22 linearly tiled between 2325.0 and 6650.0 (17 granules with explicit 2 rev gaps)
    edges_mid = np.linspace(2325.0, 6650.0, 18)
    for k in range(17):
        g_idx = 5 + k
        obmt_start[g_idx] = round(float(edges_mid[k]), 3)
        obmt_stop[g_idx] = round(float(edges_mid[k + 1]) - 2.0, 3)

    # G23 exact Fig. B.3
    obmt_start[22] = 6654.709
    obmt_stop[22] = 6893.880

    # G24..G28 between 6898.0 and 8195.0 (5 granules)
    edges_late1 = np.linspace(6898.0, 8195.0, 6)
    for k in range(5):
        g_idx = 23 + k
        obmt_start[g_idx] = round(float(edges_late1[k]), 3)
        obmt_stop[g_idx] = round(float(edges_late1[k + 1]) - 2.0, 3)

    # G29 exact Fig. B.3
    obmt_start[28] = 8198.899
    obmt_stop[28] = 8345.813

    # G30..G32 between 8350.0 and 9200.0
    edges_late2 = np.linspace(8350.0, 9200.0, 4)
    for k in range(3):
        g_idx = 29 + k
        obmt_start[g_idx] = round(float(edges_late2[k]), 3)
        obmt_stop[g_idx] = round(float(edges_late2[k + 1]) - 2.0, 3)

    agis_path = target_dir / "agis_intervals.csv"
    with agis_path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["granule", "obmt_start", "obmt_stop"])
        for j in range(32):
            w.writerow([j + 1, f"{obmt_start[j]:.3f}", f"{obmt_stop[j]:.3f}"])

    rng = np.random.default_rng(20261219)
    coef = np.zeros((32, 2, 3), dtype=np.float64)
    tau_bounds = np.zeros((32, 2, 2), dtype=np.float64)
    tau_bounds[0, :, :] = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float64)

    for j in range(1, 32):
        for fv in (0, 1):
            sign = -1.0 if fv == 0 else 1.0
            coef[j, fv, 0] = sign * (0.03 + 0.001 * j)
            coef[j, fv, 1] = sign * (0.01 + 0.0005 * j)
            coef[j, fv, 2] = sign * (0.20 + 0.01 * j)
            tau_bounds[j, fv, 0] = -0.96 - 0.02 * float(rng.random())
            tau_bounds[j, fv, 1] = 0.96 + 0.02 * float(rng.random())

    # Inject exact frozen values for G05, G23, G29
    for (g1, fv), rec in REAL_CRITICAL_CELLS.items():
        j = g1 - 1
        coef[j, fv, 0] = rec["c0"]
        coef[j, fv, 1] = rec["ct"]
        coef[j, fv, 2] = rec["cnu"]
        tau_bounds[j, fv, 0] = rec["tau_lo"]
        tau_bounds[j, fv, 1] = rec["tau_hi"]

    npz_path = target_dir / "C_bl_allsky_balanced.npz"
    np.savez(
        npz_path,
        C_bl_allsky_balanced=coef,
        coef=coef,
        tau_bounds=tau_bounds,
        obmt_start=obmt_start,
        obmt_stop=obmt_stop,
        granule_ids=np.arange(1, 33, dtype=np.int32),
        nu_ref=np.float64(BLUE_NU_REF),
        nu_clip=np.array(BLUE_NU_CLIP, dtype=np.float64),
        ridge=np.array([1.0, 80.0, 100.0], dtype=np.float64),
        version=np.array("v1.0"),
        config_name=np.array("L3_bal_vdown_cap10"),
        agis_intervals_sha256=np.array(sha256_file(agis_path)),
    )

    cells_list = []
    for j in range(32):
        for fv in (0, 1):
            cells_list.append(
                {
                    "granule": j + 1,
                    "fov": fv,
                    "active": j >= 1,
                    "obmt_start": float(obmt_start[j]),
                    "obmt_stop": float(obmt_stop[j]),
                    "tau_lo": float(tau_bounds[j, fv, 0]),
                    "tau_hi": float(tau_bounds[j, fv, 1]),
                    "c0_mas": float(coef[j, fv, 0]),
                    "ct_mas": float(coef[j, fv, 1]),
                    "cnu_mas_per_uminv": float(coef[j, fv, 2]),
                }
            )

    tb_path = target_dir / "C_bl_allsky_balanced_tau_bounds.json"
    tb_path.write_text(
        json.dumps(
            {
                "template_name": "C_bl_allsky_balanced",
                "version": "v1.0",
                "tau_bounds": tau_bounds.tolist(),
                "cells": cells_list,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    meta_path = target_dir / "C_bl_allsky_balanced_metadata.json"
    meta_path.write_text(
        json.dumps(
            {
                "template_name": "C_bl_allsky_balanced",
                "version": "v1.0",
                "config_name": "L3_bal_vdown_cap10",
                "bp_rp_poly3_diag_coeffs": {
                    "used_in_template": False,
                    "nu_ref": 1.80,
                    "degree": 3,
                    "coeffs_desc": REAL_BPRP_POLY3_DESC,
                },
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    return {
        "dir": target_dir,
        "coef": coef,
        "tau_bounds": tau_bounds,
        "obmt_start": obmt_start,
        "obmt_stop": obmt_stop,
        "npz_path": npz_path,
        "tb_path": tb_path,
        "agis_path": agis_path,
        "meta_path": meta_path,
    }


def _bundled_blue_artifacts_present() -> bool:
    return all((DATA_DIR / fname).is_file() for fname in EXPECTED_BLUE_SHA256)


def _reference_eval_new(
    coef: np.ndarray,
    tau_bounds: np.ndarray,
    gr0: np.ndarray,
    fov: np.ndarray,
    tau_recv: np.ndarray,
    nu_eff: np.ndarray,
) -> np.ndarray:
    """Independent reference evaluator for `C_bl_allsky_balanced`."""
    lo = tau_bounds[gr0, fov, 0]
    hi = tau_bounds[gr0, fov, 1]
    u_clip = np.clip(tau_recv, lo, hi)
    dnu = np.clip(nu_eff, 1.66, 1.90) - 1.80
    c = coef[gr0, fov]
    tp = c[:, 0] + c[:, 1] * u_clip + c[:, 2] * dnu
    return np.where(gr0 == 0, 0.0, tp)


class TestCoreTimeAndFov(unittest.TestCase):
    def test_exact_int64_reception_time_conversion(self) -> None:
        t0 = np.array([J2015_NS, J2015_NS + np.int64(86_400_000_000_000)], dtype=np.int64)
        rd = obs_time_tcb_to_recv_day_j2015(t0)
        ob = obs_time_tcb_to_obmt_recv(t0)
        np.testing.assert_array_equal(rd, np.array([0.0, 1.0]))
        np.testing.assert_allclose(ob, np.array([OBMT_REF_REV, OBMT_REF_REV + 4.0]), atol=0.0, rtol=0.0)

        # Nanosecond shift above 2^53 (float64 would collapse +1 ns to 0 ns at ~2e17!)
        t_pair = np.array([J2015_NS + np.int64(1), J2015_NS + np.int64(2)], dtype=np.int64)
        rd_pair = obs_time_tcb_to_recv_day_j2015(t_pair)
        self.assertGreater(rd_pair[1], rd_pair[0])
        self.assertAlmostEqual(float((rd_pair[1] - rd_pair[0]) * NS_PER_DAY), 1.0, places=9)

        # Array-protocol wrapper (astropy.table.Column / MaskedColumn fast path)
        class _SeriesLike:
            def __init__(self, arr: np.ndarray, mask: np.ndarray | None = None) -> None:
                self._arr = arr
                self.mask = mask

            def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
                arr = self._arr if dtype is None else self._arr.astype(dtype)
                return arr.copy() if copy else arr

        # pandas.Series exposes a callable `.mask(cond, ...)` method and `.isna()`
        class _PandasSeriesLike:
            def __init__(self, arr: np.ndarray, na: np.ndarray | None = None) -> None:
                self._arr = arr
                self._na = np.zeros(len(arr), dtype=bool) if na is None else np.asarray(na, dtype=bool)

            def mask(self, cond: Any, other: Any = None) -> "_PandasSeriesLike":
                return self

            def isna(self) -> np.ndarray:
                return self._na.copy()

            def to_numpy(self, dtype: Any = None, na_value: Any = None) -> np.ndarray:
                out = np.array(self._arr, dtype=dtype, copy=True) if dtype is not None else self._arr.copy()
                if na_value is not None and np.any(self._na):
                    out[self._na] = na_value
                return out

            def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
                arr = self._arr if dtype is None else self._arr.astype(dtype)
                return arr.copy() if copy else arr

        # ndarray subclass with non-callable `.mask` (like astropy.utils.masked.Masked)
        class _MaskedNdarraySubclass(np.ndarray):
            def __new__(cls, arr: np.ndarray, mask: np.ndarray) -> "_MaskedNdarraySubclass":
                obj = np.asarray(arr).view(cls)
                obj.mask = np.asarray(mask, dtype=bool)
                return obj

        np.testing.assert_array_equal(
            obs_time_tcb_to_recv_day_j2015(_SeriesLike(t0)),
            rd,
        )
        with self.assertRaises(TypeError):
            validate_obs_time_tcb_int64(_SeriesLike(np.array([1.7e17, 1.8e17], dtype=np.float64)))
        with self.assertRaises(ValueError):
            validate_obs_time_tcb_int64(_SeriesLike(t0, mask=np.array([False, True])))

        with self.subTest("pandas_callable_mask_method_accepted"):
            np.testing.assert_array_equal(
                obs_time_tcb_to_recv_day_j2015(_PandasSeriesLike(t0)),
                rd,
            )
            tids_pd = _PandasSeriesLike(
                np.array([_make_transit_id(1, 0), _make_transit_id(2, 1)], dtype=np.int64)
            )
            np.testing.assert_array_equal(decode_fov_from_transit_id(tids_pd), np.array([0, 1], dtype=np.int8))

        with self.subTest("pandas_isna_rejected_for_int64"):
            with self.assertRaises(ValueError):
                validate_obs_time_tcb_int64(_PandasSeriesLike(t0, na=np.array([False, True])))

        with self.subTest("astropy_masked_ndarray_subclass"):
            np.testing.assert_array_equal(
                obs_time_tcb_to_recv_day_j2015(_MaskedNdarraySubclass(t0, np.array([False, False]))),
                rd,
            )
            with self.assertRaises(ValueError):
                validate_obs_time_tcb_int64(_MaskedNdarraySubclass(t0, np.array([False, True])))

    def test_obs_time_tcb_rejects_floats_and_bools(self) -> None:
        with self.assertRaises(TypeError):
            validate_obs_time_tcb_int64(np.array([1.7e17, 1.8e17], dtype=np.float64))
        with self.assertRaises(TypeError):
            validate_obs_time_tcb_int64([1.7e17, 1.8e17])
        with self.assertRaises(TypeError):
            validate_obs_time_tcb_int64(np.array([True, False], dtype=bool))
        with self.assertRaises(TypeError):
            validate_obs_time_tcb_int64([True, 123])
        masked_tcb = np.ma.masked_array([int(J2015_NS), 0], mask=[False, True], dtype=np.int64)
        with self.assertRaises(ValueError):
            validate_obs_time_tcb_int64(masked_tcb)

    def test_barycentric_time_helper_strictly_separate(self) -> None:
        tcb = np.array([J2015_NS, J2015_NS + np.int64(86_400_000_000_000)], dtype=np.int64)
        bary_corr = np.array([432_000_000_000.0, -432_000_000_000.0], dtype=np.float64)  # +/-0.005 d
        bary_d = compute_bary_day_j2015(tcb, bary_corr)
        np.testing.assert_allclose(bary_d, np.array([0.005, 0.995]), atol=1e-15)
        t_yr = bary_day_j2015_to_t_yr_j2017p5(np.array([913.125, 913.125 + 365.25]))
        np.testing.assert_allclose(t_yr, np.array([0.0, 1.0]), atol=1e-15)

        # Masked obs_time_bary_corr MUST propagate as NaN rather than leaking dirty fill values
        dirty_ns = 245.12e9  # 245.12 s dirty unmasked payload
        with self.subTest("masked_array_bary_corr_preserves_mask_as_nan"):
            ma_corr = np.ma.masked_array([432_000_000_000.0, dirty_ns], mask=[False, True], dtype=np.float64)
            bd_ma = compute_bary_day_j2015(tcb, ma_corr)
            self.assertAlmostEqual(float(bd_ma[0]), 0.005, places=15)
            self.assertTrue(np.isnan(bd_ma[1]))

            bd_scalar_masked = compute_bary_day_j2015(tcb, np.ma.masked)
            self.assertTrue(np.all(np.isnan(bd_scalar_masked)))

            ty_ma = bary_day_j2015_to_t_yr_j2017p5(
                np.ma.masked_array([913.125, 99999.0], mask=[False, True], dtype=np.float64)
            )
            self.assertAlmostEqual(float(ty_ma[0]), 0.0, places=15)
            self.assertTrue(np.isnan(ty_ma[1]))

        with self.subTest("astropy_and_pandas_bary_corr_masks_preserve_nan"):
            class _MaskedColLike:
                def __init__(self, arr: np.ndarray, mask: np.ndarray) -> None:
                    self._arr = arr
                    self.mask = mask

                def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
                    arr = self._arr if dtype is None else self._arr.astype(dtype)
                    return arr.copy() if copy else arr

            class _PandasFloatLike:
                def __init__(self, arr: np.ndarray, na: np.ndarray) -> None:
                    self._arr = arr
                    self._na = np.asarray(na, dtype=bool)

                def mask(self, cond: Any, other: Any = None) -> "_PandasFloatLike":
                    return self

                def isna(self) -> np.ndarray:
                    return self._na.copy()

                def to_numpy(self, dtype: Any = None, na_value: Any = None) -> np.ndarray:
                    out = np.array(self._arr, dtype=dtype, copy=True) if dtype is not None else self._arr.copy()
                    if na_value is not None and np.any(self._na):
                        out[self._na] = na_value
                    return out

                def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
                    arr = self._arr if dtype is None else self._arr.astype(dtype)
                    return arr.copy() if copy else arr

            bd_col = compute_bary_day_j2015(
                tcb,
                _MaskedColLike(np.array([432_000_000_000.0, dirty_ns]), np.array([False, True])),
            )
            self.assertAlmostEqual(float(bd_col[0]), 0.005, places=15)
            self.assertTrue(np.isnan(bd_col[1]))

            bd_pd = compute_bary_day_j2015(
                tcb,
                _PandasFloatLike(np.array([432_000_000_000.0, dirty_ns]), np.array([False, True])),
            )
            self.assertAlmostEqual(float(bd_pd[0]), 0.005, places=15)
            self.assertTrue(np.isnan(bd_pd[1]))

        with self.subTest("end_to_end_pandas_series_and_masked_bary_in_correctors"):
            class _PandasSeriesSim:
                def __init__(self, arr: np.ndarray, na: np.ndarray | None = None) -> None:
                    self._arr = np.asarray(arr)
                    self._na = np.zeros(len(self._arr), dtype=bool) if na is None else np.asarray(na, dtype=bool)

                def mask(self, cond: Any, other: Any = None) -> "_PandasSeriesSim":
                    return self

                def isna(self) -> np.ndarray:
                    return self._na.copy()

                def to_numpy(self, dtype: Any = None, na_value: Any = None) -> np.ndarray:
                    out = np.array(self._arr, dtype=dtype, copy=True) if dtype is not None else self._arr.copy()
                    if na_value is not None and np.any(self._na):
                        out[self._na] = na_value
                    return out

                def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
                    arr = self._arr if dtype is None else self._arr.astype(dtype)
                    return arr.copy() if copy else arr

            obmts = np.linspace(2200.0, 2310.0, 8)
            tcb8 = np.array([_obmt_to_tcb_ns(ob) for ob in obmts], dtype=np.int64)
            tid8 = np.array([_make_transit_id(i + 1, i % 2) for i in range(8)], dtype=np.int64)
            al8 = np.linspace(-1.0, 1.0, 8, dtype=np.float64)
            bc8 = np.ma.masked_array([1e11] * 7 + [dirty_ns], mask=[False] * 7 + [True], dtype=np.float64)

            md = MDwarfChromaticityCorrector()
            res_md = md.correct(
                al_mas=_PandasSeriesSim(al8),
                transit_id=_PandasSeriesSim(tid8),
                obs_time_tcb=_PandasSeriesSim(tcb8),
                obs_time_bary_corr=bc8,
                nu_eff_used_in_astrometry=_PandasSeriesSim(np.full(8, 1.30)),
                g_mag=14.0,
                m_g=10.0,
                parallax_mas=2.0,
                ipd_frac_multi_peak=0,
            )
            self.assertEqual(res_md.mode, "apply")
            self.assertIsNotNone(res_md.bary_day_j2015)
            assert res_md.bary_day_j2015 is not None
            self.assertTrue(np.all(np.isfinite(res_md.bary_day_j2015[:7])))
            self.assertTrue(np.isnan(res_md.bary_day_j2015[7]))

            bl = BlueChromaticityCorrector()
            res_bl = bl.correct(
                al_mas=_PandasSeriesSim(al8),
                transit_id=_PandasSeriesSim(tid8),
                obs_time_tcb=_PandasSeriesSim(tcb8),
                obs_time_bary_corr=bc8,
                nu_eff_used_in_astrometry=_PandasSeriesSim(np.full(8, 1.83)),
                g_mag=14.5,
                bp_rp=-0.25,
                ipd_frac_multi_peak=0,
                g_class=_PandasSeriesSim(np.full(8, 2, dtype=np.int32)),
                quality_mask=_PandasSeriesSim(np.ones(8, dtype=bool)),
            )
            self.assertEqual(res_bl.mode, "apply")
            self.assertIsNotNone(res_bl.bary_day_j2015)
            assert res_bl.bary_day_j2015 is not None
            self.assertTrue(np.all(np.isfinite(res_bl.bary_day_j2015[:7])))
            self.assertTrue(np.isnan(res_bl.bary_day_j2015[7]))

        with self.subTest("pandas_nullable_int64_quality_mask_and_evaluate_raw_masks"):
            class _PandasNullableInt64Sim:
                """Mimics pandas 2.x nullable Int64 Series with pd.NA (float64 on __array__)."""

                def __init__(self, vals: list[int | None]) -> None:
                    self._vals = list(vals)
                    self._na = np.array([v is None for v in vals], dtype=bool)
                    self._f64 = np.array([np.nan if v is None else float(v) for v in vals], dtype=np.float64)

                def mask(self, cond: Any, other: Any = None) -> "_PandasNullableInt64Sim":
                    return self

                def isna(self) -> np.ndarray:
                    return self._na.copy()

                def to_numpy(self, dtype: Any = None, na_value: Any = None) -> np.ndarray:
                    if dtype is object:
                        out = np.empty(len(self._vals), dtype=object)
                        for idx, v in enumerate(self._vals):
                            out[idx] = na_value if v is None else v
                        return out
                    return self._f64.astype(dtype) if dtype is not None else self._f64.copy()

                def __array__(self, dtype: Any = None, copy: bool | None = None) -> np.ndarray:
                    arr = self._f64 if dtype is None else self._f64.astype(dtype)
                    return arr.copy() if copy else arr

            from gaia_chromaticity.blue import _parse_quality_mask

            qm = _parse_quality_mask(_PandasNullableInt64Sim([1, 0, None, 1]), 4)
            np.testing.assert_array_equal(qm, np.array([True, False, False, True]))
            with self.assertRaises(ValueError):
                _parse_quality_mask(_PandasNullableInt64Sim([1, 2, None]), 3)

            # Direct evaluate_raw preserves masks across both Blue and M-dwarf modules
            gr_m = np.ma.masked_array([5, 5, 5, 5], mask=[False, True, False, False])
            fv_m = np.ma.masked_array([0, 0, 1, 0], mask=[False, False, True, False])
            tr_m = np.ma.masked_array([0.1, 0.2, 0.3, 99.0], mask=[False, False, False, True])
            nu_b = np.ma.masked_array([1.83, 1.83, 1.83, 1.83], mask=[False, False, False, False])
            tp_b, tc_b, tw_b = BlueChromaticityCorrector().evaluate_raw(gr_m, fv_m, tr_m, nu_b)
            self.assertNotEqual(float(tp_b[0]), 0.0)
            np.testing.assert_array_equal(tp_b[1:], np.zeros(3))
            self.assertTrue(np.isnan(tc_b[3]))
            self.assertFalse(bool(tw_b[3]))

            nu_m = np.ma.masked_array([1.30, 1.30, 1.30, 1.30], mask=[False, False, False, False])
            tp_m, tc_m, _ = MDwarfChromaticityCorrector().evaluate_raw(gr_m, fv_m, tr_m, nu_m)
            self.assertNotEqual(float(tp_m[0]), 0.0)
            np.testing.assert_array_equal(tp_m[1:], np.zeros(3))
            self.assertTrue(np.isnan(tc_m[3]))

    def test_transit_id_fov_and_row_decoding_above_float64_precision(self) -> None:
        # Realistic > 2^53 transit_ids where float64 destroys bit 15 / bits 12..14
        tids = np.array(
            [
                _make_transit_id(1, fov=0, row=1),
                _make_transit_id(2, fov=1, row=7),
                _make_transit_id(3, fov=0, row=4),
                _make_transit_id(4, fov=1, row=2),
            ],
            dtype=np.int64,
        )
        np.testing.assert_array_equal(decode_fov_from_transit_id(tids), np.array([0, 1, 0, 1], dtype=np.int8))
        np.testing.assert_array_equal(decode_ccd_row_from_transit_id(tids), np.array([1, 7, 4, 2], dtype=np.int8))
        with self.assertRaises(TypeError):
            decode_fov_from_transit_id(tids.astype(np.float64))


class TestBlueCorrectorWithMockBundle(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmpdir = tempfile.TemporaryDirectory()
        cls.bundle = _build_mock_release_dir(Path(cls._tmpdir.name))
        cls.corrector = BlueChromaticityCorrector(
            data_dir=cls.bundle["dir"],
            verify_sha256=False,
        )

    @classmethod
    def tearDownClass(cls) -> None:
        clear_blue_corrector_cache()
        cls._tmpdir.cleanup()

    def _make_valid_star_inputs(self, n: int = 10) -> dict[str, Any]:
        obmts = [2210.0, 2258.5, 2308.0, 6655.4, 6710.0, 6774.3, 6845.0, 8220.0, 8272.5, 8325.0][:n]
        fovs = [0, 1, 0, 0, 1, 0, 1, 0, 1, 0][:n]
        tcb = np.array([_obmt_to_tcb_ns(ob) for ob in obmts], dtype=np.int64)
        tids = np.array([_make_transit_id(i + 1, f) for i, f in enumerate(fovs)], dtype=np.int64)
        al = np.linspace(-10.0, 10.0, len(obmts), dtype=np.float64)
        nu = np.full(len(obmts), 1.832, dtype=np.float64)
        g_class = np.full(len(obmts), 2, dtype=np.int32)
        return {
            "al_mas": al,
            "transit_id": tids,
            "obs_time_tcb": tcb,
            "nu_eff_used_in_astrometry": nu,
            "g_mag": 14.62,
            "bp_rp": -0.245,
            "ipd_frac_multi_peak": 0,
            "g_class": g_class,
        }

    def test_granule_edges_gaps_oob_and_g01_zeroed(self) -> None:
        obmt_start = self.bundle["obmt_start"]
        obmt_stop = self.bundle["obmt_stop"]
        # before G01, inside G01, exact G05 start, exact G05 stop (gap!), inside G23, after G32
        obmts = np.array(
            [
                obmt_start[0] - 5.0,       # before G01 -> granule 0
                obmt_start[0] + 100.0,     # G01 -> granule 1, template=0
                2195.218,                  # exact G05 start -> granule 5, tau_raw=-1.0
                2322.300,                  # exact G05 stop (gap before G06=2325) -> granule 0
                6774.0,                    # G23 interior
                obmt_stop[31] + 10.0,      # after G32 -> granule 0
            ],
            dtype=np.float64,
        )
        info = assign_granule_and_tau(obmts, obmt_start, obmt_stop)
        np.testing.assert_array_equal(info["granule"], np.array([0, 1, 5, 0, 23, 0], dtype=np.int16))
        np.testing.assert_array_equal(info["in_granule"], np.array([False, True, True, False, True, False]))
        self.assertTrue(np.isnan(info["tau_raw"][0]))
        self.assertTrue(np.isnan(info["tau_raw"][3]))
        self.assertTrue(np.isnan(info["tau_raw"][5]))
        self.assertAlmostEqual(float(info["tau_raw"][2]), -1.0, places=12)

        # Verify G01 and gaps get template_mas == 0.0 and G01 is NOT marked tau_was_clipped
        inp = self._make_valid_star_inputs(10)
        tcb_extra = np.concatenate(
            [
                np.array([_obmt_to_tcb_ns(obmt_start[0] + 50.0), _obmt_to_tcb_ns(2192.0)], dtype=np.int64),
                inp["obs_time_tcb"],
            ]
        )
        tids_extra = np.concatenate(
            [np.array([_make_transit_id(901, 0), _make_transit_id(902, 1)], dtype=np.int64), inp["transit_id"]]
        )
        al_extra = np.concatenate([np.array([5.0, -5.0]), inp["al_mas"]])
        res = self.corrector.correct(
            al_mas=al_extra,
            transit_id=tids_extra,
            obs_time_tcb=tcb_extra,
            nu_eff_used_in_astrometry=1.832,
            g_mag=14.62,
            bp_rp=-0.245,
            ipd_frac_multi_peak=0,
        )
        self.assertEqual(res.mode, "apply")
        self.assertFalse(res.recommend_keep_raw)
        self.assertEqual(int(res.granule[0]), 1)
        self.assertEqual(int(res.granule[1]), 0)
        self.assertEqual(float(res.template_mas[0]), 0.0)
        self.assertEqual(float(res.template_mas[1]), 0.0)
        self.assertFalse(bool(res.tau_was_clipped[0]))
        self.assertFalse(bool(res.tau_was_clipped[1]))
        self.assertEqual(res.n_g02_g32, 10)
        self.assertAlmostEqual(res.tau_clip_frac, 0.1, places=12)

    def test_exact_template_evaluation_and_apply_mode(self) -> None:
        inp = self._make_valid_star_inputs(10)
        res = self.corrector.correct(**inp)
        self.assertIsInstance(res, BlueCorrectionResult)
        self.assertEqual(res.mode, "apply")
        self.assertFalse(res.recommend_keep_raw)
        self.assertEqual(res.failure_codes, [])
        self.assertEqual(res.failure_reasons, [])
        self.assertEqual(res.n_transits, 10)
        self.assertEqual(res.n_g02_g32, 10)
        self.assertEqual(res.n_g05, 3)
        self.assertAlmostEqual(res.tau_clip_frac, 0.1, places=12)
        self.assertAlmostEqual(res.wc1_frac or 0.0, 1.0, places=12)
        self.assertEqual(res.nu_clipped_frac, 0.0)
        self.assertEqual(res.nu_ood_frac, 0.0)
        self.assertTrue(bool(res.tau_was_clipped[3]))  # G23 left edge obmt=6655.4

        expected_tp = _reference_eval_new(
            self.bundle["coef"],
            self.bundle["tau_bounds"],
            res.granule.astype(np.int64) - 1,
            res.fov.astype(np.int64),
            res.tau_raw,
            inp["nu_eff_used_in_astrometry"],
        )
        np.testing.assert_allclose(res.template_mas, expected_tp, atol=0.0, rtol=1e-15)
        np.testing.assert_allclose(res.al_corrected_mas, inp["al_mas"] - expected_tp, atol=0.0, rtol=1e-15)
        np.testing.assert_array_equal(res.al_corrected_mas, res.al_if_subtracted_mas)

        # Diagnostic bp_rp residual present from metadata poly3
        expected_bprp_ref = float(np.polyval(REAL_BPRP_POLY3_DESC, 1.832 - 1.80))
        self.assertAlmostEqual(res.bp_rp_resid_diag_mag or 0.0, -0.245 - expected_bprp_ref, places=12)

        # JSON serialization round-trip
        as_dict = res.to_dict(json_safe=True)
        dumped = json.dumps(as_dict, allow_nan=False)
        self.assertIn('"mode": "apply"', dumped)

    def test_bary_corr_never_alters_granule_tau_or_template(self) -> None:
        inp = self._make_valid_star_inputs(10)
        # Put first transit 0.005 OBMT rev inside G05 start; a +500s bary shift (+0.023 rev)
        # or -500s bary shift (-0.023 rev) would cross into the gap if erroneously added!
        inp["obs_time_tcb"][0] = _obmt_to_tcb_ns(2195.223)

        res_none = self.corrector.correct(**inp)
        res_huge_bary = self.corrector.correct(
            **inp,
            obs_time_bary_corr=np.full(10, -500_000_000_000.0, dtype=np.float64),
        )
        self.assertEqual(int(res_none.granule[0]), 5)
        np.testing.assert_array_equal(res_none.obmt_recv, res_huge_bary.obmt_recv)
        np.testing.assert_array_equal(res_none.granule, res_huge_bary.granule)
        np.testing.assert_array_equal(res_none.tau_raw, res_huge_bary.tau_raw)
        np.testing.assert_array_equal(res_none.tau_clipped, res_huge_bary.tau_clipped)
        np.testing.assert_array_equal(res_none.template_mas, res_huge_bary.template_mas)
        np.testing.assert_array_equal(res_none.al_corrected_mas, res_huge_bary.al_corrected_mas)
        self.assertIsNone(res_none.bary_day_j2015)
        self.assertIsNotNone(res_huge_bary.bary_day_j2015)

    def test_convenience_wrapper_and_obmt_override_and_quality_mask(self) -> None:
        inp = self._make_valid_star_inputs(10)
        res1 = correct_blue_epoch_al(
            **inp,
            data_dir=self.bundle["dir"],
            verify_sha256=False,
        )
        # Explicit obmt_recv diagnostic override matches obs_time_tcb path bit-for-bit
        obmt = obs_time_tcb_to_obmt_recv(inp["obs_time_tcb"])
        inp_obmt = {k: v for k, v in inp.items() if k != "obs_time_tcb"}
        res_obmt = self.corrector.correct(**inp_obmt, obmt_recv=obmt)
        self.assertEqual(res_obmt.time_input, "obmt_recv_override")
        np.testing.assert_array_equal(res1.template_mas, res_obmt.template_mas)

        # quality_mask=False zeroes template on masked epochs and ignores NaN on masked epochs
        qmask = np.ones(10, dtype=bool)
        qmask[0] = False
        al_with_masked_nan = inp["al_mas"].copy()
        al_with_masked_nan[0] = float("nan")
        res_q = self.corrector.correct(**{**inp, "al_mas": al_with_masked_nan, "quality_mask": qmask})
        self.assertEqual(res_q.mode, "apply")
        self.assertEqual(res_q.n_g02_g32, 9)
        self.assertEqual(float(res_q.template_mas[0]), 0.0)

    def test_all_failure_modes_safe_keep_raw(self) -> None:
        # 1. IPD_NULL_OR_NAN (None, NaN, "", "NULL", masked) -> hard rejected
        for bad_ipd in (None, float("nan"), float("inf"), "", "NULL", np.ma.masked):
            inp = self._make_valid_star_inputs(10)
            inp["ipd_frac_multi_peak"] = bad_ipd
            res = self.corrector.correct(**inp)
            self.assertEqual(res.mode, "rejected")
            self.assertTrue(res.recommend_keep_raw)
            self.assertIn(FAILURE_IPD_NULL_OR_NAN, res.failure_codes)
            np.testing.assert_array_equal(res.al_corrected_mas, res.al_uncorrected_mas)
            np.testing.assert_allclose(res.al_if_subtracted_mas, res.al_uncorrected_mas - res.template_mas)

        # bool ipd must raise TypeError (False != 0!)
        with self.assertRaises(TypeError):
            inp = self._make_valid_star_inputs(10)
            inp["ipd_frac_multi_peak"] = False
            self.corrector.correct(**inp)

        # 2. IPD_NONZERO -> hard rejected
        inp = self._make_valid_star_inputs(10)
        inp["ipd_frac_multi_peak"] = 1
        res = self.corrector.correct(**inp)
        self.assertEqual(res.mode, "rejected")
        self.assertTrue(res.recommend_keep_raw)
        self.assertIn(FAILURE_IPD_NONZERO, res.failure_codes)
        np.testing.assert_array_equal(res.al_corrected_mas, res.al_uncorrected_mas)

        # 3. BINARY_REQUIRES_PER_EPOCH_NU_EFF (scalar rejected; 1-D per-epoch accepted!)
        inp_bin_bad = self._make_valid_star_inputs(10)
        inp_bin_bad["nu_eff_used_in_astrometry"] = 1.832
        res_bin_bad = self.corrector.correct(**inp_bin_bad, is_binary=True)
        self.assertEqual(res_bin_bad.mode, "rejected")
        self.assertTrue(res_bin_bad.recommend_keep_raw)
        self.assertIn(FAILURE_BINARY_REQUIRES_PER_EPOCH_NU_EFF, res_bin_bad.failure_codes)
        np.testing.assert_array_equal(res_bin_bad.template_mas, np.zeros(10))
        np.testing.assert_array_equal(res_bin_bad.al_corrected_mas, res_bin_bad.al_uncorrected_mas)

        inp_bin_ok = self._make_valid_star_inputs(10)
        inp_bin_ok["nu_eff_used_in_astrometry"] = np.linspace(1.80, 1.88, 10)
        res_bin_ok = self.corrector.correct(**inp_bin_ok, is_binary=True)
        self.assertEqual(res_bin_ok.mode, "apply")
        self.assertFalse(res_bin_ok.recommend_keep_raw)

        # 4. G_BELOW_13_WC0 & G_ABOVE_15P8_TRANSITION_OR_WC2 (boundaries 13.0 and 15.8 pass)
        for g_ok in (13.0, 15.8):
            inp = self._make_valid_star_inputs(10)
            inp["g_mag"] = g_ok
            self.assertEqual(self.corrector.correct(**inp).mode, "apply")

        inp_bright = self._make_valid_star_inputs(10)
        inp_bright["g_mag"] = 12.99
        res_bright = self.corrector.correct(**inp_bright)
        self.assertEqual(res_bright.mode, "diagnostic_only")
        self.assertTrue(res_bright.recommend_keep_raw)
        self.assertIn(FAILURE_G_BELOW_13_WC0, res_bright.failure_codes)
        np.testing.assert_array_equal(res_bright.al_corrected_mas, res_bright.al_uncorrected_mas)

        for g_faint in (15.81, 15.95, 16.5):
            inp_faint = self._make_valid_star_inputs(10)
            inp_faint["g_mag"] = g_faint
            res_faint = self.corrector.correct(**inp_faint)
            self.assertEqual(res_faint.mode, "diagnostic_only")
            self.assertTrue(res_faint.recommend_keep_raw)
            self.assertIn(FAILURE_G_ABOVE_15P8_TRANSITION_OR_WC2, res_faint.failure_codes)
            np.testing.assert_array_equal(res_faint.al_corrected_mas, res_faint.al_uncorrected_mas)

        # 5. BPRP_NOT_EXTREME_BLUE (-0.10 fails, NaN fails, -0.1001 passes)
        for bad_bprp in (-0.10, 0.0, 0.45, float("nan"), None):
            inp = self._make_valid_star_inputs(10)
            inp["bp_rp"] = bad_bprp
            res = self.corrector.correct(**inp)
            self.assertEqual(res.mode, "diagnostic_only")
            self.assertTrue(res.recommend_keep_raw)
            self.assertIn(FAILURE_BPRP_NOT_EXTREME_BLUE, res.failure_codes)
            np.testing.assert_array_equal(res.al_corrected_mas, res.al_uncorrected_mas)

        # 6. NU_BELOW_1P79 & NU_ABOVE_1P89_OOD (no silent linear extrapolation outside [1.66, 1.90]!)
        inp_redder = self._make_valid_star_inputs(10)
        inp_redder["nu_eff_used_in_astrometry"] = 1.789
        res_redder = self.corrector.correct(**inp_redder)
        self.assertEqual(res_redder.mode, "diagnostic_only")
        self.assertTrue(res_redder.recommend_keep_raw)
        self.assertIn(FAILURE_NU_BELOW_1P79, res_redder.failure_codes)
        np.testing.assert_array_equal(res_redder.al_corrected_mas, res_redder.al_uncorrected_mas)

        inp_166 = self._make_valid_star_inputs(10)
        inp_166["nu_eff_used_in_astrometry"] = 1.66
        inp_150 = self._make_valid_star_inputs(10)
        inp_150["nu_eff_used_in_astrometry"] = 1.50
        res_166 = self.corrector.correct(**inp_166)
        res_150 = self.corrector.correct(**inp_150)
        self.assertIn(FAILURE_NU_BELOW_1P79, res_150.failure_codes)
        self.assertAlmostEqual(res_150.nu_clipped_frac, 1.0, places=12)
        np.testing.assert_array_equal(res_150.template_mas, res_166.template_mas)
        np.testing.assert_array_equal(res_150.al_corrected_mas, res_150.al_uncorrected_mas)

        inp_ood_190 = self._make_valid_star_inputs(10)
        inp_ood_190["nu_eff_used_in_astrometry"] = 1.90
        inp_ood_198 = self._make_valid_star_inputs(10)
        inp_ood_198["nu_eff_used_in_astrometry"] = 1.98
        res_190 = self.corrector.correct(**inp_ood_190)
        res_198 = self.corrector.correct(**inp_ood_198)
        self.assertEqual(res_198.mode, "diagnostic_only")
        self.assertTrue(res_198.recommend_keep_raw)
        self.assertIn(FAILURE_NU_ABOVE_1P89_OOD, res_198.failure_codes)
        self.assertAlmostEqual(res_198.nu_clipped_frac, 1.0, places=12)
        np.testing.assert_array_equal(res_198.al_corrected_mas, res_198.al_uncorrected_mas)
        # Diagnostic template MUST clip at 1.90 rather than linearly extrapolate to 1.98!
        np.testing.assert_array_equal(res_198.template_mas, res_190.template_mas)

        # 7. CATALOG_RISK_FLAGGED
        inp = self._make_valid_star_inputs(10)
        res_risk = self.corrector.correct(**inp, catalog_risk_flag=True)
        self.assertEqual(res_risk.mode, "diagnostic_only")
        self.assertTrue(res_risk.recommend_keep_raw)
        self.assertIn(FAILURE_CATALOG_RISK_FLAGGED, res_risk.failure_codes)
        np.testing.assert_array_equal(res_risk.al_corrected_mas, res_risk.al_uncorrected_mas)

        # 8. HIGH_TAU_CLIP_FRAC (put 4 of 10 transits outside [tau_lo, tau_hi] -> 0.40 > 0.25)
        inp_clip = self._make_valid_star_inputs(10)
        for k in (0, 1, 2, 3):
            inp_clip["obs_time_tcb"][k] = _obmt_to_tcb_ns(2195.30)  # tau ~ -0.9987 < tau_lo
        res_clip = self.corrector.correct(**inp_clip)
        self.assertEqual(res_clip.mode, "diagnostic_only")
        self.assertTrue(res_clip.recommend_keep_raw)
        self.assertGreater(res_clip.tau_clip_frac, 0.25)
        self.assertIn(FAILURE_HIGH_TAU_CLIP_FRAC, res_clip.failure_codes)
        np.testing.assert_array_equal(res_clip.al_corrected_mas, res_clip.al_uncorrected_mas)

        # 9. INSUFFICIENT_G02_G32_SUPPORT (< 6 active transits, and 0 transits)
        inp_short = self._make_valid_star_inputs(5)
        res_short = self.corrector.correct(**inp_short)
        self.assertEqual(res_short.mode, "diagnostic_only")
        self.assertTrue(res_short.recommend_keep_raw)
        self.assertIn(FAILURE_INSUFFICIENT_G02_G32_SUPPORT, res_short.failure_codes)

        res_empty = self.corrector.correct(
            al_mas=np.array([], dtype=np.float64),
            transit_id=np.array([], dtype=np.int64),
            obs_time_tcb=np.array([], dtype=np.int64),
            nu_eff_used_in_astrometry=np.array([], dtype=np.float64),
            g_mag=14.5,
            bp_rp=-0.25,
            ipd_frac_multi_peak=0,
        )
        self.assertEqual(res_empty.mode, "diagnostic_only")
        self.assertIn(FAILURE_INSUFFICIENT_G02_G32_SUPPORT, res_empty.failure_codes)

        # 10. LOW_WC1_FRAC
        inp_wc = self._make_valid_star_inputs(10)
        inp_wc["g_class"] = np.array([2, 2, 2, 1, 1, 1, 0, 0, 2, 2], dtype=np.int32)
        res_wc = self.corrector.correct(**inp_wc)
        self.assertEqual(res_wc.mode, "diagnostic_only")
        self.assertTrue(res_wc.recommend_keep_raw)
        self.assertAlmostEqual(res_wc.wc1_frac or 0.0, 0.5, places=12)
        self.assertIn(FAILURE_LOW_WC1_FRAC, res_wc.failure_codes)

        # 11. NON_FINITE_INPUT (al_mas NaN, g_mag NaN, nu_eff NaN)
        inp_nan = self._make_valid_star_inputs(10)
        inp_nan["al_mas"][2] = float("nan")
        res_nan = self.corrector.correct(**inp_nan)
        self.assertEqual(res_nan.mode, "diagnostic_only")
        self.assertTrue(res_nan.recommend_keep_raw)
        self.assertIn(FAILURE_NON_FINITE_INPUT, res_nan.failure_codes)
        self.assertEqual(float(res_nan.template_mas[2]), 0.0)
        np.testing.assert_array_equal(res_nan.al_corrected_mas, res_nan.al_uncorrected_mas)

        inp_nan_g = self._make_valid_star_inputs(10)
        inp_nan_g["g_mag"] = float("nan")
        res_nan_g = self.corrector.correct(**inp_nan_g)
        self.assertEqual(res_nan_g.mode, "diagnostic_only")
        self.assertIn(FAILURE_NON_FINITE_INPUT, res_nan_g.failure_codes)

        inp_nan_nu = self._make_valid_star_inputs(10)
        inp_nan_nu["nu_eff_used_in_astrometry"][4] = float("nan")
        res_nan_nu = self.corrector.correct(**inp_nan_nu)
        self.assertEqual(res_nan_nu.mode, "diagnostic_only")
        self.assertIn(FAILURE_NON_FINITE_INPUT, res_nan_nu.failure_codes)
        self.assertEqual(float(res_nan_nu.template_mas[4]), 0.0)


class TestIntegrityMDwarfAndCLI(unittest.TestCase):
    def test_mdwarf_frozen_module_loads(self) -> None:
        corrector = MDwarfChromaticityCorrector()
        self.assertEqual(corrector.info()["template_name"], "C_md_allsky_weighted_b3")
        self.assertEqual(corrector.info()["template_version"], "v1.0")
        self.assertTrue(corrector.info()["sha256_verified"])

    def test_sha256_integrity_failure_caught(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            _build_mock_release_dir(d)
            # Mock files do NOT match frozen SHA-256s -> strict verify must raise ArtifactIntegrityError
            with self.assertRaises(ArtifactIntegrityError):
                verify_bundled_artifacts("blue", data_dir=d, strict=True)
            with self.assertRaises(ArtifactIntegrityError):
                BlueChromaticityCorrector(data_dir=d, verify_sha256=True)

            # Removing a file raises FileNotFoundError
            (d / "C_bl_allsky_balanced.npz").unlink()
            with self.assertRaises(FileNotFoundError):
                verify_bundled_artifacts("blue", data_dir=d, strict=True)

    def test_nonzero_g01_or_mismatched_tau_bounds_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            bundle = _build_mock_release_dir(d)
            bad_coef = bundle["coef"].copy()
            bad_coef[0, 0, 0] = 0.01  # G01 MUST be 0.0
            np.savez(
                bundle["npz_path"],
                C_bl_allsky_balanced=bad_coef,
                coef=bad_coef,
                tau_bounds=bundle["tau_bounds"],
                obmt_start=bundle["obmt_start"],
                obmt_stop=bundle["obmt_stop"],
            )
            with self.assertRaises(ArtifactIntegrityError):
                BlueChromaticityCorrector(data_dir=d, verify_sha256=False)

    def test_cli_info_verify_and_blue_csv_end_to_end(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            mock_dir = d / "mock_data"
            _build_mock_release_dir(mock_dir)

            # `info --json`
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["info", "--data-dir", str(mock_dir), "--json"])
            self.assertEqual(rc, 0)
            info_doc = json.loads(buf.getvalue())
            self.assertEqual(info_doc["modules"]["blue"]["template_name"], "C_bl_allsky_balanced")
            self.assertEqual(info_doc["modules"]["m_dwarf"]["status"], "frozen")

            # `blue` on bundled examples/example_blue_single.csv
            ex_csv = PKG_ROOT / "examples" / "example_blue_single.csv"
            out_csv = d / "out_blue.csv"
            sum_json = d / "out_summary.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "blue",
                        "--input",
                        str(ex_csv),
                        "--output",
                        str(out_csv),
                        "--summary-json",
                        str(sum_json),
                        "--data-dir",
                        str(mock_dir),
                        "--no-verify-sha256",
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertTrue(out_csv.is_file())
            summary = json.loads(sum_json.read_text(encoding="utf-8"))
            self.assertEqual(summary["n_sources"], 1)
            self.assertEqual(summary["sources"][0]["mode"], "apply")
            self.assertFalse(summary["sources"][0]["recommend_keep_raw"])
            self.assertEqual(summary["sources"][0]["n_g02_g32"], 10)
            self.assertEqual(summary["sources"][0]["n_g05"], 3)
            self.assertAlmostEqual(summary["sources"][0]["tau_clip_frac"], 0.1, places=12)

            # NULL ipd_frac_multi_peak in CSV must be HARD REJECTED with untouched AL!
            null_ipd_csv = d / "null_ipd.csv"
            raw_lines = ex_csv.read_text(encoding="utf-8").splitlines()
            mod_lines = [raw_lines[0]]
            for line in raw_lines[1:]:
                parts = line.split(",")
                parts[8] = ""  # empty ipd_frac_multi_peak -> NULL
                mod_lines.append(",".join(parts))
            null_ipd_csv.write_text("\n".join(mod_lines) + "\n", encoding="utf-8")

            out_null_csv = d / "out_null_ipd.csv"
            sum_null_json = d / "out_null_summary.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "blue",
                        "-i",
                        str(null_ipd_csv),
                        "-o",
                        str(out_null_csv),
                        "--summary-json",
                        str(sum_null_json),
                        "--data-dir",
                        str(mock_dir),
                        "--no-verify-sha256",
                    ]
                )
            self.assertEqual(rc, 0)
            s_null = json.loads(sum_null_json.read_text(encoding="utf-8"))["sources"][0]
            self.assertEqual(s_null["mode"], "rejected")
            self.assertTrue(s_null["recommend_keep_raw"])
            self.assertIn(FAILURE_IPD_NULL_OR_NAN, s_null["failure_codes"])
            with out_null_csv.open("r", encoding="utf-8", newline="") as f:
                for row in csv.DictReader(f):
                    self.assertEqual(float(row["al_corrected_mas"]), float(row["al_uncorrected_mas"]))

            # Float obs_time_tcb in CSV must be rejected with non-zero exit code
            float_tcb_csv = d / "float_tcb.csv"
            mod_lines2 = [raw_lines[0]]
            for line in raw_lines[1:]:
                parts = line.split(",")
                parts[2] = f"{float(parts[2]):.1f}"
                mod_lines2.append(",".join(parts))
            float_tcb_csv.write_text("\n".join(mod_lines2) + "\n", encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "gaia_chromaticity",
                    "blue",
                    "-i",
                    str(float_tcb_csv),
                    "-o",
                    str(d / "should_fail.csv"),
                    "--data-dir",
                    str(mock_dir),
                    "--no-verify-sha256",
                ],
                env={**os.environ, "PYTHONPATH": str(SRC_DIR)},
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("exact int64", proc.stderr)

            # Multi-star CSV: 1 valid star (apply) + 1 OOD nu_eff=1.95 star (diagnostic_only)
            multi_csv = d / "multi_star.csv"
            multi_lines = [raw_lines[0]] + raw_lines[1:]
            for line in raw_lines[1:]:
                parts = line.split(",")
                parts[0] = "9000000000000000002"
                parts[5] = "1.9500"
                multi_lines.append(",".join(parts))
            multi_csv.write_text("\n".join(multi_lines) + "\n", encoding="utf-8")
            out_multi_csv = d / "out_multi.csv"
            sum_multi_json = d / "sum_multi.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(
                    [
                        "blue",
                        "-i",
                        str(multi_csv),
                        "-o",
                        str(out_multi_csv),
                        "--summary-json",
                        str(sum_multi_json),
                        "--data-dir",
                        str(mock_dir),
                        "--no-verify-sha256",
                    ]
                )
            self.assertEqual(rc, 0)
            sm = json.loads(sum_multi_json.read_text(encoding="utf-8"))
            self.assertEqual(sm["n_sources"], 2)
            self.assertEqual(sm["sources"][0]["mode"], "apply")
            self.assertEqual(sm["sources"][1]["mode"], "diagnostic_only")
            self.assertIn(FAILURE_NU_ABOVE_1P89_OOD, sm["sources"][1]["failure_codes"])

            # examples/run_example.py runs cleanly against mock_dir with --module blue --no-verify-sha256
            ex_script = PKG_ROOT / "examples" / "run_example.py"
            proc_ex = subprocess.run(
                [
                    sys.executable,
                    str(ex_script),
                    "--module",
                    "blue",
                    "--data-dir",
                    str(mock_dir),
                    "--no-verify-sha256",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc_ex.returncode, 0, msg=proc_ex.stderr)
            self.assertIn('"mode": "apply"', proc_ex.stdout)


@unittest.skipUnless(
    _bundled_blue_artifacts_present(),
    "Frozen blue artifacts not yet staged in src/gaia_chromaticity/data/",
)
class TestLiveFrozenArtifactsParity(unittest.TestCase):
    """Auto-activated when the 4 frozen blue files are bundled in `data/`."""

    def test_bundled_sha256_verification_and_cli_verify(self) -> None:
        report = verify_bundled_artifacts("blue", strict=True)
        self.assertTrue(report["ok"])
        for fname, expected in EXPECTED_BLUE_SHA256.items():
            self.assertEqual(report["files"][fname]["actual_sha256"], expected)

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["verify", "--module", "blue"])
        self.assertEqual(rc, 0)

    def test_live_critical_granule_parity_and_full_grid_eval(self) -> None:
        corr = BlueChromaticityCorrector(verify_sha256=True)

        # Verify exact G05, G23, G29 coefficients, tau_bounds, and Fig. B.3 boundaries
        for (g1, fv), rec in REAL_CRITICAL_CELLS.items():
            j = g1 - 1
            self.assertAlmostEqual(float(corr.obmt_start[j]), rec["obmt_start"], places=12)
            self.assertAlmostEqual(float(corr.obmt_stop[j]), rec["obmt_stop"], places=12)
            self.assertAlmostEqual(float(corr.tau_bounds[j, fv, 0]), rec["tau_lo"], places=12)
            self.assertAlmostEqual(float(corr.tau_bounds[j, fv, 1]), rec["tau_hi"], places=12)
            self.assertAlmostEqual(float(corr.coef[j, fv, 0]), rec["c0"], places=12)
            self.assertAlmostEqual(float(corr.coef[j, fv, 1]), rec["ct"], places=12)
            self.assertAlmostEqual(float(corr.coef[j, fv, 2]), rec["cnu"], places=12)

        # Bit-exact parity against independent reference across all 32 granules x 2 FoVs
        rng = np.random.default_rng(42)
        gr0 = np.repeat(np.arange(32, dtype=np.int64), 2)
        fov = np.tile(np.array([0, 1], dtype=np.int64), 32)
        tau = rng.uniform(-1.0, 1.0, size=64)
        nu = rng.uniform(1.60, 1.95, size=64)
        tp_pkg, _, _ = corr.evaluate_raw(gr0 + 1, fov, tau, nu)
        tp_ref = _reference_eval_new(corr.coef, corr.tau_bounds, gr0, fov, tau, nu)
        np.testing.assert_allclose(tp_pkg, tp_ref, atol=0.0, rtol=1e-15)
        self.assertEqual(float(tp_pkg[0]), 0.0)
        self.assertEqual(float(tp_pkg[1]), 0.0)

    def test_live_example_blue_single_runs_cleanly(self) -> None:
        ex_csv = PKG_ROOT / "examples" / "example_blue_single.csv"
        with tempfile.TemporaryDirectory() as td:
            out_csv = Path(td) / "live_out.csv"
            sum_json = Path(td) / "live_summary.json"
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = cli_main(["blue", "-i", str(ex_csv), "-o", str(out_csv), "--summary-json", str(sum_json)])
            self.assertEqual(rc, 0)
            s = json.loads(sum_json.read_text(encoding="utf-8"))["sources"][0]
            self.assertEqual(s["mode"], "apply")
            self.assertFalse(s["recommend_keep_raw"])
            self.assertEqual(s["n_g02_g32"], 10)
            self.assertEqual(s["n_g05"], 3)
            self.assertAlmostEqual(s["tau_clip_frac"], 0.1, places=12)

            # CLI missing-value parity with Python API for quality_mask and g_class
            with ex_csv.open("r", encoding="utf-8", newline="") as f:
                rdr = csv.DictReader(f)
                fields = list(rdr.fieldnames or [])
                base_rows = list(rdr)

            with self.subTest("cli_all_missing_quality_mask_matches_python_api"):
                qm_empty_csv = Path(td) / "qm_empty.csv"
                with qm_empty_csv.open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields)
                    w.writeheader()
                    for r in base_rows:
                        nr = dict(r)
                        nr["quality_mask"] = ""
                        w.writerow(nr)
                sj = Path(td) / "qm_empty.json"
                oc = Path(td) / "qm_empty_out.csv"
                with redirect_stdout(io.StringIO()):
                    rc_e = cli_main(["blue", "-i", str(qm_empty_csv), "-o", str(oc), "--summary-json", str(sj)])
                self.assertEqual(rc_e, 0)
                se = json.loads(sj.read_text(encoding="utf-8"))["sources"][0]
                self.assertEqual(se["mode"], "diagnostic_only")
                self.assertTrue(se["recommend_keep_raw"])
                self.assertEqual(se["n_g02_g32"], 0)

            with self.subTest("cli_single_missing_quality_mask_excludes_only_that_row"):
                qm_one_csv = Path(td) / "qm_one.csv"
                with qm_one_csv.open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields)
                    w.writeheader()
                    for idx_r, r in enumerate(base_rows):
                        nr = dict(r)
                        if idx_r == 0:
                            nr["quality_mask"] = ""
                        w.writerow(nr)
                sj = Path(td) / "qm_one.json"
                oc = Path(td) / "qm_one_out.csv"
                with redirect_stdout(io.StringIO()):
                    rc_o = cli_main(["blue", "-i", str(qm_one_csv), "-o", str(oc), "--summary-json", str(sj)])
                self.assertEqual(rc_o, 0)
                so = json.loads(sj.read_text(encoding="utf-8"))["sources"][0]
                self.assertEqual(so["mode"], "apply")
                self.assertEqual(so["n_g02_g32"], 9)
                with oc.open("r", encoding="utf-8", newline="") as f:
                    out_rows = list(csv.DictReader(f))
                self.assertEqual(float(out_rows[0]["template_mas"]), 0.0)
                self.assertEqual(float(out_rows[0]["al_corrected_mas"]), float(out_rows[0]["al_uncorrected_mas"]))

            with self.subTest("cli_all_missing_g_class_matches_python_api"):
                gc_empty_csv = Path(td) / "gc_empty.csv"
                with gc_empty_csv.open("w", encoding="utf-8", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=fields)
                    w.writeheader()
                    for r in base_rows:
                        nr = dict(r)
                        nr["g_class"] = ""
                        w.writerow(nr)
                sj = Path(td) / "gc_empty.json"
                oc = Path(td) / "gc_empty_out.csv"
                with redirect_stdout(io.StringIO()):
                    rc_g = cli_main(["blue", "-i", str(gc_empty_csv), "-o", str(oc), "--summary-json", str(sj)])
                self.assertEqual(rc_g, 0)
                sg = json.loads(sj.read_text(encoding="utf-8"))["sources"][0]
                self.assertEqual(sg["mode"], "diagnostic_only")
                self.assertTrue(sg["recommend_keep_raw"])
                self.assertIn(FAILURE_LOW_WC1_FRAC, sg["failure_codes"])


if __name__ == "__main__":
    unittest.main()
