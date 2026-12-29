"""Frozen `Blue_allsky_extreme` v1.0 corrector (`C_bl_allsky_balanced`).

Implements the user release API for Gaia DR4 extreme-blue empirical along-scan
(AL) chromaticity correction:

    t_p(j, f, tau, nu_eff) = c0[j, f]
                           + ct[j, f] * clip(tau, tau_lo[j, f], tau_hi[j, f])
                           + cnu[j, f] * (clip(nu_eff, 1.66, 1.90) - 1.80)

    al_corrected_mas = al_mas - t_p    (only when all applicability & quality gates pass)

Safety defaults
---------------
- Default applicability domain:
    * 13.0 <= G <= 15.8 (WC1 regime; G < 13.0 and G > 15.8 are diagnostic-only)
    * BP - RP < -0.10
    * 1.79 <= nu_eff_used_in_astrometry <= 1.89 um^-1 (nu_eff > 1.89 is OOD; no silent extrapolation)
    * ipd_frac_multi_peak == 0 (NULL/NaN/None or != 0 is HARD REJECTED)
    * catalog_risk_flag == False
    * Sufficient active G02..G32 support (default >= 6) and tau_clip_frac <= 0.25
    * If g_class is provided, WC1 (g_class == 2) fraction >= 0.80
    * If is_binary=True, per-epoch 1-D nu_eff_used_in_astrometry is mandatory (scalar rejected)
- Whenever `recommend_keep_raw` is `True` (`mode` in `{"diagnostic_only", "rejected"}`),
  `al_corrected_mas` equals `al_uncorrected_mas.copy()` (untouched!), while
  `al_if_subtracted_mas` is also provided for diagnostic inspection.
"""
from __future__ import annotations

import json
import math
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .core import (
    ArtifactIntegrityError,
    DATA_DIR,
    EXPECTED_BLUE_SHA256,
    WC1_G_CLASS,
    _to_float64_masked_as_nan,
    assign_granule_and_tau,
    compute_bary_day_j2015,
    decode_fov_from_transit_id,
    load_agis_intervals_csv,
    obs_time_tcb_to_obmt_recv,
    sanitize_json_value,
    sha256_file,
    verify_bundled_artifacts,
)

# Frozen model constants
BLUE_TEMPLATE_NAME: str = "C_bl_allsky_balanced"
BLUE_TEMPLATE_VERSION: str = "v1.0"
BLUE_CONFIG_NAME: str = "L3_bal_vdown_cap10"
BLUE_NU_REF: float = 1.80
BLUE_NU_CLIP: tuple[float, float] = (1.66, 1.90)

# Default applicability domain bounds
DEFAULT_DOMAIN_G: tuple[float, float] = (13.0, 15.8)
DEFAULT_DOMAIN_BPRP_MAX: float = -0.10  # strict: BP - RP < -0.10
DEFAULT_DOMAIN_NU: tuple[float, float] = (1.79, 1.89)
DEFAULT_TAU_CLIP_FRAC_MAX: float = 0.25
DEFAULT_MIN_G02_G32_TRANSITS: int = 6
DEFAULT_MIN_WC1_FRAC: float = 0.80

# Machine-readable applicability and quality failure reason codes
FAILURE_IPD_NULL_OR_NAN = "IPD_NULL_OR_NAN"
FAILURE_IPD_NONZERO = "IPD_NONZERO"
FAILURE_G_BELOW_13_WC0 = "G_BELOW_13_WC0"
FAILURE_G_ABOVE_15P8_TRANSITION_OR_WC2 = "G_ABOVE_15P8_TRANSITION_OR_WC2"
FAILURE_BPRP_NOT_EXTREME_BLUE = "BPRP_NOT_EXTREME_BLUE"
FAILURE_NU_BELOW_1P79 = "NU_BELOW_1P79"
FAILURE_NU_ABOVE_1P89_OOD = "NU_ABOVE_1P89_OOD"
FAILURE_CATALOG_RISK_FLAGGED = "CATALOG_RISK_FLAGGED"
FAILURE_BINARY_REQUIRES_PER_EPOCH_NU_EFF = "BINARY_REQUIRES_PER_EPOCH_NU_EFF"
FAILURE_HIGH_TAU_CLIP_FRAC = "HIGH_TAU_CLIP_FRAC"
FAILURE_INSUFFICIENT_G02_G32_SUPPORT = "INSUFFICIENT_G02_G32_SUPPORT"
FAILURE_LOW_WC1_FRAC = "LOW_WC1_FRAC"
FAILURE_NON_FINITE_INPUT = "NON_FINITE_INPUT"

HARD_REJECT_CODES: frozenset[str] = frozenset(
    {
        FAILURE_IPD_NULL_OR_NAN,
        FAILURE_IPD_NONZERO,
        FAILURE_BINARY_REQUIRES_PER_EPOCH_NU_EFF,
    }
)

_NULL_STRINGS: frozenset[str] = frozenset({"", "null", "none", "nan", "na", "n/a"})


def _to_float64_1d(values: Any, name: str) -> np.ndarray:
    """Convert a 1-D array-like (including MaskedArray / Astropy / pandas) to float64 with masked -> NaN."""
    arr = _to_float64_masked_as_nan(values)
    if arr.ndim != 1:
        raise ValueError(f"{name} must be a 1-D array, got ndim={arr.ndim}")
    return np.array(arr, dtype=np.float64, copy=True)


def _parse_quality_mask(quality_mask: Any, n: int) -> np.ndarray:
    """Validate optional 1-D boolean quality_mask."""
    if quality_mask is None:
        return np.ones(n, dtype=bool)
    extra_mask: np.ndarray | None = None
    if isinstance(quality_mask, np.ma.MaskedArray):
        raw = np.ma.asarray(quality_mask)
        if raw.ndim != 1 or len(raw) != n:
            raise ValueError(f"quality_mask must be 1-D of length {n}, got shape {raw.shape}")
        if raw.dtype == np.bool_:
            return np.ma.filled(raw, False).astype(bool)
        raw = np.ma.filled(raw, False)
    elif type(quality_mask) is not np.ndarray and not isinstance(quality_mask, (str, bytes)) and hasattr(quality_mask, "__array__"):
        isna_fn = getattr(quality_mask, "isna", None)
        has_na = False
        if callable(isna_fn):
            na = np.asarray(isna_fn(), dtype=bool)
            has_na = bool(np.any(na))
            extra_mask = na if extra_mask is None else (extra_mask | na)
        mask_attr = getattr(quality_mask, "mask", None)
        if mask_attr is not None and not callable(mask_attr):
            em = np.asarray(mask_attr, dtype=bool)
            extra_mask = em if extra_mask is None else (extra_mask | em)
        to_numpy_fn = getattr(quality_mask, "to_numpy", None)
        if has_na and callable(to_numpy_fn):
            try:
                raw = np.asarray(to_numpy_fn(dtype=object, na_value=None), dtype=object)
            except TypeError:
                raw = np.asarray(quality_mask)
        else:
            raw = np.asarray(quality_mask)
    else:
        raw = np.asarray(quality_mask)
    if raw.ndim != 1 or len(raw) != n:
        raise ValueError(f"quality_mask must be 1-D of length {n}, got shape {raw.shape}")
    if raw.dtype == object and extra_mask is not None and extra_mask.shape == raw.shape:
        out = np.zeros(n, dtype=bool)
        for i, (val, is_m) in enumerate(zip(raw.tolist(), extra_mask.tolist())):
            if is_m:
                out[i] = False
            elif isinstance(val, (bool, np.bool_)):
                out[i] = bool(val)
            elif isinstance(val, (int, np.integer)):
                ival = int(val)
                if ival not in (0, 1):
                    raise ValueError("Integer quality_mask values must be strictly 0 or 1")
                out[i] = bool(ival)
            else:
                raise TypeError(
                    f"quality_mask must be a 1-D boolean (or 0/1 integer) array, got element {val!r}"
                )
        return out
    if raw.dtype == np.bool_:
        out = raw.astype(bool, copy=True)
    elif np.issubdtype(raw.dtype, np.integer):
        valid = raw[~extra_mask] if (extra_mask is not None and extra_mask.shape == raw.shape) else raw
        if not np.all((valid == 0) | (valid == 1)):
            raise ValueError("Integer quality_mask values must be strictly 0 or 1")
        out = raw.astype(bool)
    else:
        raise TypeError(
            f"quality_mask must be a 1-D boolean (or 0/1 integer) array, got dtype={raw.dtype}"
        )
    if extra_mask is not None:
        if extra_mask.ndim == 0:
            if bool(extra_mask):
                out[...] = False
        else:
            out[extra_mask] = False
    return out


def _to_int64_1d_with_mask(values: Any, name: str, fill_value: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Convert 1-D integer-like array (including MaskedArray / Astropy / pandas) to (int64, is_masked)."""
    arr_f = _to_float64_1d(values, name)
    is_masked = ~np.isfinite(arr_f)
    out = np.full(arr_f.shape, fill_value, dtype=np.int64)
    valid = ~is_masked
    if np.any(valid):
        vals = arr_f[valid]
        if not np.all(vals == np.floor(vals)):
            raise ValueError(f"{name} must contain integer values")
        out[valid] = vals.astype(np.int64)
    return out, is_masked


def _parse_g_class(g_class: Any, n: int) -> np.ndarray | None:
    """Validate optional 1-D window-class array (`2 = WC1`; masked/NaN -> -1)."""
    if g_class is None:
        return None
    if getattr(getattr(g_class, "dtype", None), "name", None) == "boolean":
        raise TypeError("g_class must be integer window class codes (e.g. 2=WC1), not bool")
    if isinstance(g_class, np.ma.MaskedArray):
        if g_class.dtype == np.bool_:
            raise TypeError("g_class must be integer window class codes (e.g. 2=WC1), not bool")
        arr_f = np.ma.asarray(g_class, dtype=np.float64).filled(np.nan)
    else:
        arr_raw = np.asarray(g_class)
        if arr_raw.dtype == np.bool_:
            raise TypeError("g_class must be integer window class codes (e.g. 2=WC1), not bool")
        arr_f = _to_float64_masked_as_nan(g_class)
    if arr_f.ndim != 1 or len(arr_f) != n:
        raise ValueError(f"g_class must be 1-D of length {n}, got shape {arr_f.shape}")
    out = np.full(n, -1, dtype=np.int32)
    finite = np.isfinite(arr_f)
    if np.any(finite):
        vals = arr_f[finite]
        if not np.all(vals == np.floor(vals)):
            raise ValueError("g_class must contain integer window-class codes (e.g. 0, 1, 2)")
        out[finite] = vals.astype(np.int32)
    return out


def _parse_ipd_value(ipd: Any) -> tuple[bool, float | None]:
    """Parse `ipd_frac_multi_peak`, distinguishing NULL/NaN/None from finite numeric values.

    Returns `(is_null_or_nan, float_value_or_None)`. Raises TypeError for `bool`.
    """
    if isinstance(ipd, (bool, np.bool_)):
        raise TypeError(
            "ipd_frac_multi_peak must be a numeric count/fraction or None, not bool"
        )
    if ipd is None or ipd is np.ma.masked:
        return True, None
    if isinstance(ipd, str):
        s = ipd.strip().lower()
        if s in _NULL_STRINGS:
            return True, None
        try:
            v = float(s)
        except ValueError as exc:
            raise ValueError(f"Invalid ipd_frac_multi_peak string: {ipd!r}") from exc
        if not math.isfinite(v):
            return True, None
        return False, v
    if isinstance(ipd, (int, float, np.integer, np.floating)):
        v = float(ipd)
        if not math.isfinite(v):
            return True, None
        return False, v
    raise TypeError(
        f"ipd_frac_multi_peak must be int, float, or None; got {type(ipd).__name__}"
    )


def _parse_optional_scalar_float(val: Any, name: str) -> float | None:
    """Parse a scalar float/int (rejecting bool), returning None for None/masked/NaN/Inf."""
    if isinstance(val, (bool, np.bool_)):
        raise TypeError(f"{name} must be a numeric float/int, not bool")
    if val is None or val is np.ma.masked:
        return None
    if isinstance(val, str):
        s = val.strip().lower()
        if s in _NULL_STRINGS:
            return None
        v = float(s)
    elif isinstance(val, (int, float, np.integer, np.floating)):
        v = float(val)
    else:
        raise TypeError(f"{name} must be a scalar float/int or None, got {type(val).__name__}")
    return v if math.isfinite(v) else None


def _parse_tau_bounds_json(tb_doc: Any) -> tuple[np.ndarray, np.ndarray | None]:
    """Parse frozen `C_bl_allsky_balanced_tau_bounds.json` into `(32, 2, 2)` bounds
    and optional `(32, 2, 3)` cell coefficients (matching the frozen template schema)."""
    arr_from_matrix: np.ndarray | None = None
    arr_from_cells: np.ndarray | None = None
    coef_from_cells: np.ndarray | None = None

    if isinstance(tb_doc, dict):
        if "tau_bounds" in tb_doc:
            arr_from_matrix = np.asarray(tb_doc["tau_bounds"], dtype=np.float64)
        elif "C_bl_allsky_balanced" in tb_doc and isinstance(tb_doc["C_bl_allsky_balanced"], dict):
            sub = tb_doc["C_bl_allsky_balanced"]
            if "tau_bounds" in sub:
                arr_from_matrix = np.asarray(sub["tau_bounds"], dtype=np.float64)

        cells_list = None
        for key in ("cells", "per_cell", "granule_fov_cells", "cell_bounds"):
            if key in tb_doc and isinstance(tb_doc[key], list):
                cells_list = tb_doc[key]
                break
    elif isinstance(tb_doc, list):
        cells_list = tb_doc
    else:
        raise ArtifactIntegrityError(f"Unsupported tau_bounds JSON root type: {type(tb_doc)!r}")

    if cells_list is not None:
        arr_from_cells = np.zeros((32, 2, 2), dtype=np.float64)
        arr_from_cells[0, :, :] = np.array([[0.0, 1.0], [0.0, 1.0]], dtype=np.float64)
        has_coeffs = all(
            all(k in c for k in ("c0_mas", "ct_mas", "cnu_mas_per_uminv"))
            for c in cells_list
        )
        if has_coeffs:
            coef_from_cells = np.zeros((32, 2, 3), dtype=np.float64)

        fov_vals = {int(c["fov"]) for c in cells_list}
        if fov_vals == {0, 1}:
            fov_offset = 0
        elif fov_vals == {1, 2}:
            fov_offset = 1
        else:
            raise ArtifactIntegrityError(f"Unexpected fov values in tau_bounds JSON: {fov_vals}")

        seen_cells: set[tuple[int, int]] = set()
        for c in cells_list:
            g = int(c["granule"])
            f = int(c["fov"]) - fov_offset
            if not (1 <= g <= 32 and f in (0, 1)):
                raise ArtifactIntegrityError(f"Out-of-range cell {(g, f)} in tau_bounds JSON")
            if (g, f) in seen_cells:
                raise ArtifactIntegrityError(f"Duplicate cell {(g, f)} in tau_bounds JSON")
            seen_cells.add((g, f))
            arr_from_cells[g - 1, f, 0] = float(c["tau_lo"])
            arr_from_cells[g - 1, f, 1] = float(c["tau_hi"])
            if coef_from_cells is not None:
                coef_from_cells[g - 1, f, 0] = float(c["c0_mas"])
                coef_from_cells[g - 1, f, 1] = float(c["ct_mas"])
                coef_from_cells[g - 1, f, 2] = float(c["cnu_mas_per_uminv"])

        required_g2_g32 = {(g, f) for g in range(2, 33) for f in (0, 1)}
        if not required_g2_g32.issubset(seen_cells):
            missing = sorted(required_g2_g32 - seen_cells)
            raise ArtifactIntegrityError(f"Missing G02..G32 cells in tau_bounds JSON: {missing}")

    if arr_from_matrix is not None and arr_from_cells is not None:
        if arr_from_matrix.shape != (32, 2, 2):
            raise ArtifactIntegrityError(f"Unexpected tau_bounds shape: {arr_from_matrix.shape}")
        if not np.allclose(arr_from_matrix[1:], arr_from_cells[1:], atol=1e-12, rtol=0.0):
            raise ArtifactIntegrityError(
                "Inconsistency between 'tau_bounds' matrix and 'cells' list in tau_bounds JSON"
            )
        out = arr_from_matrix
    elif arr_from_matrix is not None:
        out = arr_from_matrix
    elif arr_from_cells is not None:
        out = arr_from_cells
    else:
        raise ArtifactIntegrityError("Missing 'tau_bounds' matrix or 'cells' list in tau_bounds JSON")

    if out.shape != (32, 2, 2) or not np.all(np.isfinite(out)):
        raise ArtifactIntegrityError(f"Invalid tau_bounds shape or non-finite values: {out.shape}")
    if not np.all(
        (out[1:, :, 0] >= -1.0 - 1e-12)
        & (out[1:, :, 1] <= 1.0 + 1e-12)
        & (out[1:, :, 0] < out[1:, :, 1])
    ):
        raise ArtifactIntegrityError(
            "Invalid G02..G32 tau_bounds ordering/range (require -1 <= tau_lo < tau_hi <= 1)"
        )
    return out, coef_from_cells


def _extract_bprp_poly3_diag(meta_doc: dict[str, Any]) -> np.ndarray | None:
    """Extract optional diagnostic-only cubic bp_rp(nu_eff - 1.80) coeffs from metadata JSON."""
    raw = meta_doc.get("bp_rp_poly3_diag_coeffs")
    if raw is None and isinstance(meta_doc.get("diagnostics"), dict):
        raw = meta_doc["diagnostics"].get("bp_rp_poly3_diag_coeffs")
    if raw is None:
        return None
    if isinstance(raw, dict):
        if "nu_ref" in raw and abs(float(raw["nu_ref"]) - BLUE_NU_REF) > 1e-12:
            raise ArtifactIntegrityError(
                f"Unexpected nu_ref={raw['nu_ref']} in bp_rp_poly3_diag_coeffs"
            )
        for k in ("coeffs_desc", "coeffs", "coefficients", "poly3_coeffs", "values"):
            if k in raw:
                raw = raw[k]
                break
        else:
            return None
    coeffs = np.asarray(raw, dtype=np.float64)
    if coeffs.shape != (4,) or not np.all(np.isfinite(coeffs)):
        return None
    return coeffs


@dataclass
class BlueCorrectionResult:
    """Structured result for one source corrected with `C_bl_allsky_balanced` v1.0.

    Safety invariant
    ----------------
    - When `recommend_keep_raw` is `False` (`mode == "apply"`):
        `al_corrected_mas == al_if_subtracted_mas == al_uncorrected_mas - template_mas`
    - When `recommend_keep_raw` is `True` (`mode in {"diagnostic_only", "rejected"}`):
        `al_corrected_mas == al_uncorrected_mas` (untouched!), while
        `al_if_subtracted_mas == al_uncorrected_mas - template_mas` is retained for inspection.
    """

    al_corrected_mas: np.ndarray
    al_uncorrected_mas: np.ndarray
    al_if_subtracted_mas: np.ndarray
    template_mas: np.ndarray
    granule: np.ndarray
    fov: np.ndarray
    in_granule: np.ndarray
    obmt_recv: np.ndarray
    tau_raw: np.ndarray
    tau_clipped: np.ndarray
    tau_was_clipped: np.ndarray
    n_transits: int
    n_g02_g32: int
    n_g05: int
    tau_clip_frac: float
    wc1_frac: float | None
    nu_clipped_frac: float
    nu_ood_frac: float
    mode: str
    failure_codes: list[str]
    failure_reasons: list[str]
    recommend_keep_raw: bool
    bary_day_j2015: np.ndarray | None = None
    source_id: str | None = None
    template_name: str = BLUE_TEMPLATE_NAME
    template_version: str = BLUE_TEMPLATE_VERSION
    time_input: str = "obs_time_tcb_int64"
    bp_rp_resid_diag_mag: float | None = None

    def to_dict(self, *, include_arrays: bool = True, json_safe: bool = False) -> dict[str, Any]:
        """Serialize result to a plain dictionary (optionally RFC-8259 JSON-safe)."""
        payload: dict[str, Any] = {
            "source_id": self.source_id,
            "template_name": self.template_name,
            "template_version": self.template_version,
            "time_input": self.time_input,
            "mode": self.mode,
            "recommend_keep_raw": bool(self.recommend_keep_raw),
            "failure_codes": list(self.failure_codes),
            "failure_reasons": list(self.failure_reasons),
            "n_transits": int(self.n_transits),
            "n_g02_g32": int(self.n_g02_g32),
            "n_g05": int(self.n_g05),
            "tau_clip_frac": float(self.tau_clip_frac),
            "wc1_frac": None if self.wc1_frac is None else float(self.wc1_frac),
            "nu_clipped_frac": float(self.nu_clipped_frac),
            "nu_ood_frac": float(self.nu_ood_frac),
            "bp_rp_resid_diag_mag": (
                None if self.bp_rp_resid_diag_mag is None else float(self.bp_rp_resid_diag_mag)
            ),
        }
        if include_arrays:
            payload.update(
                {
                    "al_corrected_mas": self.al_corrected_mas.tolist(),
                    "al_uncorrected_mas": self.al_uncorrected_mas.tolist(),
                    "al_if_subtracted_mas": self.al_if_subtracted_mas.tolist(),
                    "template_mas": self.template_mas.tolist(),
                    "granule": self.granule.tolist(),
                    "fov": self.fov.tolist(),
                    "in_granule": self.in_granule.tolist(),
                    "obmt_recv": self.obmt_recv.tolist(),
                    "tau_raw": self.tau_raw.tolist(),
                    "tau_clipped": self.tau_clipped.tolist(),
                    "tau_was_clipped": self.tau_was_clipped.tolist(),
                    "bary_day_j2015": (
                        None if self.bary_day_j2015 is None else self.bary_day_j2015.tolist()
                    ),
                }
            )
        return sanitize_json_value(payload) if json_safe else payload


class BlueChromaticityCorrector:
    """Safe user-facing corrector for the frozen `Blue_allsky_extreme` v1.0 template."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        npz_path: str | Path | None = None,
        tau_bounds_path: str | Path | None = None,
        agis_intervals_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
        verify_sha256: bool = True,
        tau_clip_frac_max: float = DEFAULT_TAU_CLIP_FRAC_MAX,
        min_g02_g32_transits: int = DEFAULT_MIN_G02_G32_TRANSITS,
        min_wc1_frac: float = DEFAULT_MIN_WC1_FRAC,
    ) -> None:
        if not (0.0 <= tau_clip_frac_max <= 1.0):
            raise ValueError(f"tau_clip_frac_max must be in [0, 1], got {tau_clip_frac_max}")
        if min_g02_g32_transits < 1:
            raise ValueError(f"min_g02_g32_transits must be >= 1, got {min_g02_g32_transits}")
        if not (0.0 <= min_wc1_frac <= 1.0):
            raise ValueError(f"min_wc1_frac must be in [0, 1], got {min_wc1_frac}")

        self.tau_clip_frac_max = float(tau_clip_frac_max)
        self.min_g02_g32_transits = int(min_g02_g32_transits)
        self.min_wc1_frac = float(min_wc1_frac)

        base_dir = Path(data_dir) if data_dir is not None else DATA_DIR
        self.data_dir = base_dir

        resolved_npz = Path(npz_path) if npz_path is not None else base_dir / f"{BLUE_TEMPLATE_NAME}.npz"
        resolved_tb = (
            Path(tau_bounds_path)
            if tau_bounds_path is not None
            else base_dir / f"{BLUE_TEMPLATE_NAME}_tau_bounds.json"
        )
        resolved_agis = (
            Path(agis_intervals_path)
            if agis_intervals_path is not None
            else base_dir / "agis_intervals.csv"
        )
        resolved_meta = (
            Path(metadata_path)
            if metadata_path is not None
            else base_dir / f"{BLUE_TEMPLATE_NAME}_metadata.json"
        )

        self.artifact_paths: dict[str, Path] = {
            "npz": resolved_npz,
            "tau_bounds_json": resolved_tb,
            "agis_intervals_csv": resolved_agis,
            "metadata_json": resolved_meta,
        }
        self.sha256_verified = bool(verify_sha256)

        if verify_sha256:
            if (
                npz_path is None
                and tau_bounds_path is None
                and agis_intervals_path is None
                and metadata_path is None
            ):
                verify_bundled_artifacts("blue", data_dir=base_dir, strict=True)
            else:
                self._verify_explicit_paths(
                    resolved_npz, resolved_tb, resolved_agis, resolved_meta
                )

        if not resolved_npz.is_file():
            raise FileNotFoundError(
                f"Missing template file: {resolved_npz}. "
                "Verify the bundled frozen calibration files in data/ or pass explicit paths."
            )
        if not resolved_agis.is_file():
            raise FileNotFoundError(f"Missing Fig. B.3 granule file: {resolved_agis}")

        obmt_start, obmt_stop = load_agis_intervals_csv(resolved_agis)

        tb_json_arr: np.ndarray | None = None
        coef_from_tb_json: np.ndarray | None = None
        if resolved_tb.is_file():
            tb_doc = json.loads(resolved_tb.read_text(encoding="utf-8"))
            tb_json_arr, coef_from_tb_json = _parse_tau_bounds_json(tb_doc)
        elif tau_bounds_path is not None or verify_sha256:
            raise FileNotFoundError(f"Missing tau_bounds JSON: {resolved_tb}")

        meta_doc: dict[str, Any] = {}
        bprp_poly3_diag: np.ndarray | None = None
        if resolved_meta.is_file():
            meta_doc = json.loads(resolved_meta.read_text(encoding="utf-8"))
            bprp_poly3_diag = _extract_bprp_poly3_diag(meta_doc)
        elif metadata_path is not None or verify_sha256:
            raise FileNotFoundError(f"Missing metadata JSON: {resolved_meta}")

        with np.load(resolved_npz, allow_pickle=False) as z:
            coeff_key = None
            for k in ("C_bl_allsky_balanced", "coef", "coeff", "coefficients", "C"):
                if k in z:
                    coeff_key = k
                    break
            if coeff_key is None:
                raise ArtifactIntegrityError(
                    f"No coefficient array found in {resolved_npz}; keys={list(z.keys())}"
                )
            coef = np.array(z[coeff_key], dtype=np.float64)

            if "C_bl_allsky_balanced" in z and "coef" in z:
                if not np.array_equal(z["C_bl_allsky_balanced"], z["coef"]):
                    raise ArtifactIntegrityError(
                        "Alias mismatch between 'C_bl_allsky_balanced' and 'coef' in NPZ"
                    )

            if "tau_bounds" in z:
                tau_bounds = np.array(z["tau_bounds"], dtype=np.float64)
                if tb_json_arr is not None:
                    if tau_bounds.shape != (32, 2, 2) or not np.allclose(
                        tau_bounds[1:], tb_json_arr[1:], atol=1e-12, rtol=0.0
                    ):
                        raise ArtifactIntegrityError(
                            "tau_bounds mismatch between .npz and tau_bounds JSON"
                        )
            elif tb_json_arr is not None:
                tau_bounds = tb_json_arr
            else:
                raise ArtifactIntegrityError(
                    f"No 'tau_bounds' found in {resolved_npz} or {resolved_tb}"
                )

            nu_ref = BLUE_NU_REF
            for rk in ("nu_ref", "bl_nu_ref"):
                if rk in z:
                    nr = float(np.asarray(z[rk]).item())
                    if abs(nr - BLUE_NU_REF) > 1e-12:
                        raise ArtifactIntegrityError(
                            f"Unexpected {rk}={nr} in {resolved_npz}; expected {BLUE_NU_REF}"
                        )
                    nu_ref = nr

            nu_clip = BLUE_NU_CLIP
            if "nu_clip" in z:
                nc = np.asarray(z["nu_clip"], dtype=np.float64).ravel()
                if nc.shape != (2,) or not np.allclose(nc, BLUE_NU_CLIP, atol=1e-12, rtol=0.0):
                    raise ArtifactIntegrityError(
                        f"Unexpected nu_clip={nc.tolist()} in {resolved_npz}; expected {list(BLUE_NU_CLIP)}"
                    )
                nu_clip = (float(nc[0]), float(nc[1]))

            if "obmt_start" in z and "obmt_stop" in z:
                if not (
                    np.allclose(z["obmt_start"], obmt_start, atol=1e-12, rtol=0.0)
                    and np.allclose(z["obmt_stop"], obmt_stop, atol=1e-12, rtol=0.0)
                ):
                    raise ArtifactIntegrityError(
                        "obmt_start/obmt_stop inside .npz disagree with agis_intervals.csv"
                    )

            if "agis_intervals_sha256" in z and verify_sha256:
                emb_sha = str(np.asarray(z["agis_intervals_sha256"]).item()).lower()
                actual_agis_sha = sha256_file(resolved_agis)
                if emb_sha != actual_agis_sha:
                    raise ArtifactIntegrityError(
                        f"NPZ agis_intervals_sha256={emb_sha} != actual {actual_agis_sha}"
                    )

            # Keep frozen .npz bytes untouched while reporting the public release version
            self.template_version = BLUE_TEMPLATE_VERSION
            self.config_name = (
                str(np.asarray(z["config_name"]).item()) if "config_name" in z else BLUE_CONFIG_NAME
            )

        if coef.shape != (32, 2, 3) or not np.all(np.isfinite(coef)):
            raise ArtifactIntegrityError(
                f"Invalid coefficient array shape or non-finite values: {coef.shape}"
            )
        if not np.array_equal(coef[0], np.zeros((2, 3), dtype=np.float64)):
            raise ArtifactIntegrityError(
                f"G01 coefficients must be identically 0.0; got {coef[0]}"
            )
        if tau_bounds.shape != (32, 2, 2) or not np.all(np.isfinite(tau_bounds)):
            raise ArtifactIntegrityError(
                f"Invalid tau_bounds shape or non-finite values: {tau_bounds.shape}"
            )
        if not np.all(
            (tau_bounds[1:, :, 0] >= -1.0 - 1e-12)
            & (tau_bounds[1:, :, 1] <= 1.0 + 1e-12)
            & (tau_bounds[1:, :, 0] < tau_bounds[1:, :, 1])
        ):
            raise ArtifactIntegrityError("Invalid G02..G32 tau_bounds ordering/range")
        if coef_from_tb_json is not None:
            if not np.allclose(coef, coef_from_tb_json, atol=1e-12, rtol=0.0):
                raise ArtifactIntegrityError(
                    "Coefficient mismatch between .npz and tau_bounds JSON cells"
                )

        self.coef: np.ndarray = coef
        self.tau_bounds: np.ndarray = tau_bounds
        self.obmt_start: np.ndarray = obmt_start
        self.obmt_stop: np.ndarray = obmt_stop
        self.nu_ref: float = nu_ref
        self.nu_clip: tuple[float, float] = nu_clip
        self.metadata: dict[str, Any] = meta_doc
        self.bp_rp_poly3_diag_coeffs: np.ndarray | None = bprp_poly3_diag
        self.actual_sha256: dict[str, str | None] = {
            "C_bl_allsky_balanced.npz": sha256_file(resolved_npz),
            "C_bl_allsky_balanced_tau_bounds.json": (
                sha256_file(resolved_tb) if resolved_tb.is_file() else None
            ),
            "C_bl_allsky_balanced_metadata.json": (
                sha256_file(resolved_meta) if resolved_meta.is_file() else None
            ),
            "agis_intervals.csv": sha256_file(resolved_agis),
        }

    @staticmethod
    def _verify_explicit_paths(
        npz_path: Path,
        tb_path: Path,
        agis_path: Path,
        meta_path: Path,
    ) -> None:
        checks = [
            ("C_bl_allsky_balanced.npz", npz_path),
            ("C_bl_allsky_balanced_tau_bounds.json", tb_path),
            ("agis_intervals.csv", agis_path),
            ("C_bl_allsky_balanced_metadata.json", meta_path),
        ]
        for key, p in checks:
            if not p.is_file():
                raise FileNotFoundError(f"Missing required frozen artifact {key}: {p}")
            actual = sha256_file(p)
            expected = EXPECTED_BLUE_SHA256[key]
            if actual != expected:
                raise ArtifactIntegrityError(
                    f"SHA-256 mismatch for {p} ({key}): expected={expected}, actual={actual}"
                )

    def info(self) -> dict[str, Any]:
        """Return release metadata, SHA-256 digests, and default applicability domain."""
        return {
            "module_name": "Blue_allsky_extreme",
            "template_name": BLUE_TEMPLATE_NAME,
            "template_version": self.template_version,
            "config_name": self.config_name,
            "sha256_verified": self.sha256_verified,
            "actual_sha256": dict(self.actual_sha256),
            "expected_sha256": dict(EXPECTED_BLUE_SHA256),
            "nu_ref": self.nu_ref,
            "nu_clip": list(self.nu_clip),
            "default_domain": {
                "g_mag": list(DEFAULT_DOMAIN_G),
                "bp_rp_lt": DEFAULT_DOMAIN_BPRP_MAX,
                "nu_eff": list(DEFAULT_DOMAIN_NU),
                "ipd_frac_multi_peak": 0,
                "window_class": f"WC1 (g_class == {WC1_G_CLASS})",
                "min_g02_g32_transits": self.min_g02_g32_transits,
                "tau_clip_frac_max": self.tau_clip_frac_max,
                "min_wc1_frac": self.min_wc1_frac,
            },
            "has_bp_rp_poly3_diag_coeffs": self.bp_rp_poly3_diag_coeffs is not None,
        }

    def evaluate_raw(
        self,
        granule: Any,
        fov: Any,
        tau_raw: Any,
        nu_eff: Any,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Low-level exact template evaluator for `C_bl_allsky_balanced`.

        Parameters
        ----------
        granule:
            1-D integer array of 1-based Fig. B.3 granules (`1..32`, or `0` for gap/OOB).
        fov:
            1-D integer array (`0 = PFoV/FoV1`, `1 = FFoV/FoV2`).
        tau_raw:
            1-D float64 within-granule phase `[-1, 1]` (or `NaN` for gap/OOB).
        nu_eff:
            1-D float64 effective wavenumber (`um^-1`).

        Returns
        -------
        `(template_mas, tau_clipped, tau_was_clipped)` where G01 (`granule == 1`) and
        gap/OOB (`granule == 0`) always evaluate to `0.0` with `tau_was_clipped = False`.
        """
        gr, gr_masked = _to_int64_1d_with_mask(granule, "granule", fill_value=0)
        fv, fv_masked = _to_int64_1d_with_mask(fov, "fov", fill_value=0)
        tr = _to_float64_1d(tau_raw, "tau_raw")
        nu = _to_float64_1d(nu_eff, "nu_eff")
        n = len(gr)
        if not (len(fv) == n and len(tr) == n and len(nu) == n):
            raise ValueError("Mismatched array lengths in evaluate_raw")
        fv_unmasked = fv[~fv_masked]
        if fv_unmasked.size > 0 and not np.all((fv_unmasked == 0) | (fv_unmasked == 1)):
            raise ValueError("fov values must be strictly 0 or 1")

        template_mas = np.zeros(n, dtype=np.float64)
        tau_clipped = tr.copy()
        tau_was_clipped = np.zeros(n, dtype=bool)

        active = (~gr_masked) & (~fv_masked) & (gr >= 2) & (gr <= 32) & np.isfinite(tr) & np.isfinite(nu)
        if np.any(active):
            j = gr[active] - 1
            f = fv[active]
            lo = self.tau_bounds[j, f, 0]
            hi = self.tau_bounds[j, f, 1]
            t_act = tr[active]
            clipped = (t_act < lo) | (t_act > hi)
            t_clip = np.clip(t_act, lo, hi)
            dnu = np.clip(nu[active], self.nu_clip[0], self.nu_clip[1]) - self.nu_ref
            c = self.coef[j, f]
            tp = c[:, 0] + c[:, 1] * t_clip + c[:, 2] * dnu
            template_mas[active] = tp
            tau_clipped[active] = t_clip
            tau_was_clipped[active] = clipped

        return template_mas, tau_clipped, tau_was_clipped

    def correct(
        self,
        *,
        al_mas: Any,
        transit_id: Any,
        nu_eff_used_in_astrometry: Any,
        g_mag: Any,
        bp_rp: Any,
        ipd_frac_multi_peak: Any,
        obs_time_tcb: Any | None = None,
        obs_time_bary_corr: Any | None = None,
        obmt_recv: Any | None = None,
        g_class: Any | None = None,
        quality_mask: Any | None = None,
        is_binary: bool = False,
        catalog_risk_flag: bool = False,
        source_id: int | str | None = None,
    ) -> BlueCorrectionResult:
        """Apply applicability and quality gates and evaluate `C_bl_allsky_balanced` v1.0.

        Reception time (`obs_time_tcb`, exact `int64` ns) is NEVER mixed with
        `obs_time_bary_corr`. If any applicability or quality gate fails,
        `recommend_keep_raw=True` and `al_corrected_mas` returns `al_mas.copy()`
        unchanged while `al_if_subtracted_mas` preserves the diagnostic subtraction.
        """
        if obs_time_tcb is not None and obmt_recv is not None:
            raise ValueError(
                "Pass either obs_time_tcb (canonical int64 ns) or obmt_recv (diagnostic override), not both."
            )
        if obs_time_tcb is None and obmt_recv is None:
            raise ValueError(
                "Must supply obs_time_tcb (exact int64 ns since J2010.0) or explicit obmt_recv override."
            )

        al_arr = _to_float64_1d(al_mas, "al_mas")
        n = int(al_arr.shape[0])

        fov = decode_fov_from_transit_id(transit_id)
        if fov.shape[0] != n:
            raise ValueError(
                f"transit_id length ({fov.shape[0]}) does not match al_mas length ({n})"
            )

        qmask = _parse_quality_mask(quality_mask, n)
        gclass_arr = _parse_g_class(g_class, n)

        # Strictly separated reception time vs optional barycentric time
        bary_day_j2015: np.ndarray | None = None
        if obs_time_tcb is not None:
            obmt_arr = obs_time_tcb_to_obmt_recv(obs_time_tcb)
            if obmt_arr.shape[0] != n:
                raise ValueError(
                    f"obs_time_tcb length ({obmt_arr.shape[0]}) does not match al_mas length ({n})"
                )
            time_input = "obs_time_tcb_int64"
            if obs_time_bary_corr is not None:
                bary_day_j2015 = compute_bary_day_j2015(obs_time_tcb, obs_time_bary_corr)
        else:
            obmt_arr = _to_float64_1d(obmt_recv, "obmt_recv")
            if obmt_arr.shape[0] != n:
                raise ValueError(
                    f"obmt_recv length ({obmt_arr.shape[0]}) does not match al_mas length ({n})"
                )
            time_input = "obmt_recv_override"
            if obs_time_bary_corr is not None:
                bc = _to_float64_masked_as_nan(obs_time_bary_corr)
                if bc.ndim == 1 and bc.shape[0] != n:
                    raise ValueError(
                        f"obs_time_bary_corr length ({bc.shape[0]}) does not match al_mas length ({n})"
                    )
                if bc.ndim > 1:
                    raise ValueError(f"obs_time_bary_corr must be scalar or 1-D, got ndim={bc.ndim}")

        # Parse nu_eff_used_in_astrometry (binaries REQUIRE per-epoch 1-D array)
        binary_flag = bool(is_binary)
        binary_scalar_rejected = False
        nu_arr: np.ndarray | None = None

        if isinstance(nu_eff_used_in_astrometry, (bool, np.bool_)):
            raise TypeError("nu_eff_used_in_astrometry must be numeric float or 1-D array, not bool")

        is_scalar_nu = (
            nu_eff_used_in_astrometry is None
            or isinstance(nu_eff_used_in_astrometry, (int, float, np.integer, np.floating, str))
            or (
                isinstance(nu_eff_used_in_astrometry, np.ndarray)
                and nu_eff_used_in_astrometry.ndim == 0
            )
        )
        if is_scalar_nu:
            if binary_flag:
                binary_scalar_rejected = True
                nu_arr = None
            else:
                nu_scalar = _parse_optional_scalar_float(
                    nu_eff_used_in_astrometry, "nu_eff_used_in_astrometry"
                )
                nu_val = float("nan") if nu_scalar is None else nu_scalar
                nu_arr = np.full(n, nu_val, dtype=np.float64)
        else:
            nu_arr = _to_float64_1d(nu_eff_used_in_astrometry, "nu_eff_used_in_astrometry")
            if nu_arr.shape[0] != n:
                raise ValueError(
                    f"nu_eff_used_in_astrometry length ({nu_arr.shape[0]}) does not match "
                    f"al_mas length ({n})"
                )

        # Assign Fig. B.3 reception-time granule (1..32; 0 if gap/OOB) and raw tau
        gr_info = assign_granule_and_tau(obmt_arr, self.obmt_start, self.obmt_stop)
        granule = gr_info["granule"]
        in_granule = gr_info["in_granule"]
        tau_raw = gr_info["tau_raw"]

        # Valid quality-passing epochs
        finite_al_obmt = np.isfinite(al_arr) & np.isfinite(obmt_arr)
        valid_geom = qmask & finite_al_obmt
        active_g02_g32_geom = valid_geom & in_granule & (granule >= 2)

        if nu_arr is not None:
            valid_eval_all = valid_geom & np.isfinite(nu_arr)
            active_eval = active_g02_g32_geom & np.isfinite(nu_arr)
        else:
            valid_eval_all = np.zeros(n, dtype=bool)
            active_eval = np.zeros(n, dtype=bool)

        # Evaluate tau bounds & template on active G02..G32 transits (G01/gap/masked -> 0.0)
        tau_clipped = tau_raw.copy()
        tau_was_clipped = np.zeros(n, dtype=bool)
        template_mas = np.zeros(n, dtype=np.float64)

        if np.any(active_g02_g32_geom):
            j_geom = granule[active_g02_g32_geom].astype(np.int64) - 1
            f_geom = fov[active_g02_g32_geom].astype(np.int64)
            lo_g = self.tau_bounds[j_geom, f_geom, 0]
            hi_g = self.tau_bounds[j_geom, f_geom, 1]
            t_g = tau_raw[active_g02_g32_geom]
            tau_was_clipped[active_g02_g32_geom] = (t_g < lo_g) | (t_g > hi_g)
            tau_clipped[active_g02_g32_geom] = np.clip(t_g, lo_g, hi_g)

        if np.any(active_eval) and nu_arr is not None:
            tp_act, tclip_act, twc_act = self.evaluate_raw(
                granule[active_eval],
                fov[active_eval],
                tau_raw[active_eval],
                nu_arr[active_eval],
            )
            template_mas[active_eval] = tp_act
            tau_clipped[active_eval] = tclip_act
            tau_was_clipped[active_eval] = twc_act

        # Support & clipping diagnostics
        support_mask = active_eval if nu_arr is not None else active_g02_g32_geom
        n_g02_g32 = int(np.sum(support_mask))
        n_g05 = int(np.sum(support_mask & (granule == 5)))
        n_geom_g02_g32 = int(np.sum(active_g02_g32_geom))
        tau_clip_frac = (
            float(np.mean(tau_was_clipped[active_g02_g32_geom]))
            if n_geom_g02_g32 > 0
            else 0.0
        )

        if nu_arr is not None and n_g02_g32 > 0:
            nu_act = nu_arr[active_eval]
            nu_clipped_frac = float(
                np.mean((nu_act < self.nu_clip[0]) | (nu_act > self.nu_clip[1]))
            )
            nu_ood_frac = float(
                np.mean((nu_act < DEFAULT_DOMAIN_NU[0]) | (nu_act > DEFAULT_DOMAIN_NU[1]))
            )
        else:
            nu_clipped_frac = 0.0
            nu_ood_frac = 0.0

        wc1_frac: float | None = None
        if gclass_arr is not None:
            wc_mask = support_mask if n_g02_g32 > 0 else valid_geom
            if np.any(wc_mask):
                wc1_frac = float(np.mean(gclass_arr[wc_mask] == WC1_G_CLASS))
            else:
                wc1_frac = 0.0

        # === Evaluate all applicability & quality gates ===
        failure_codes: list[str] = []
        failure_reasons: list[str] = []

        def _add_failure(code: str, detail: str) -> None:
            failure_codes.append(code)
            failure_reasons.append(f"{code}: {detail}")

        # 1. ipd_frac_multi_peak (HARD REJECT if NULL/NaN or != 0)
        ipd_is_null, ipd_val = _parse_ipd_value(ipd_frac_multi_peak)
        if ipd_is_null:
            _add_failure(
                FAILURE_IPD_NULL_OR_NAN,
                "ipd_frac_multi_peak is NULL/None/NaN; missing IPD is never treated as 0.",
            )
        elif ipd_val != 0.0:
            _add_failure(
                FAILURE_IPD_NONZERO,
                f"ipd_frac_multi_peak={ipd_val:g} != 0; multi-peak/blended source hard-rejected.",
            )

        # 2. Binary per-epoch nu_eff requirement (HARD REJECT if scalar)
        if binary_scalar_rejected:
            _add_failure(
                FAILURE_BINARY_REQUIRES_PER_EPOCH_NU_EFF,
                "is_binary=True requires a per-epoch 1-D nu_eff_used_in_astrometry array, "
                "not a scalar GaiaSource value.",
            )

        # 3. Non-finite inputs (g_mag or unmasked epoch al_mas / obmt_recv / nu_eff)
        g_val = _parse_optional_scalar_float(g_mag, "g_mag")
        nonfinite_parts: list[str] = []
        if g_val is None:
            nonfinite_parts.append("g_mag")
        if np.any(qmask & (~np.isfinite(al_arr))):
            nonfinite_parts.append("al_mas")
        if np.any(qmask & (~np.isfinite(obmt_arr))):
            nonfinite_parts.append("obmt_recv")
        if nu_arr is not None and np.any(qmask & (~np.isfinite(nu_arr))):
            nonfinite_parts.append("nu_eff_used_in_astrometry")
        if nonfinite_parts:
            _add_failure(
                FAILURE_NON_FINITE_INPUT,
                f"Non-finite input(s) encountered in unmasked data: {', '.join(nonfinite_parts)}.",
            )

        # 4. G magnitude applicability domain [13.0, 15.8]
        if g_val is not None:
            if g_val < DEFAULT_DOMAIN_G[0]:
                _add_failure(
                    FAILURE_G_BELOW_13_WC0,
                    f"g_mag={g_val:.4f} < {DEFAULT_DOMAIN_G[0]:.1f} (bright/WC0 regime outside default domain).",
                )
            elif g_val > DEFAULT_DOMAIN_G[1]:
                _add_failure(
                    FAILURE_G_ABOVE_15P8_TRANSITION_OR_WC2,
                    f"g_mag={g_val:.4f} > {DEFAULT_DOMAIN_G[1]:.1f} (transition/WC2 regime; diagnostic-only).",
                )

        # 5. BP - RP color applicability domain (< -0.10, strict)
        bprp_val = _parse_optional_scalar_float(bp_rp, "bp_rp")
        if bprp_val is None:
            _add_failure(
                FAILURE_BPRP_NOT_EXTREME_BLUE,
                "bp_rp is NULL/NaN; extreme-blue color criterion (BP - RP < -0.10) cannot be verified.",
            )
        elif bprp_val >= DEFAULT_DOMAIN_BPRP_MAX:
            _add_failure(
                FAILURE_BPRP_NOT_EXTREME_BLUE,
                f"bp_rp={bprp_val:.4f} >= {DEFAULT_DOMAIN_BPRP_MAX:.2f} (outside extreme-blue domain).",
            )

        # 6. nu_eff_used_in_astrometry domain [1.79, 1.89] (no silent extrapolation above 1.89!)
        if nu_arr is not None:
            nu_check_mask = active_eval if np.any(active_eval) else (qmask & np.isfinite(nu_arr))
            if np.any(nu_check_mask):
                nu_checked = nu_arr[nu_check_mask]
                nu_min = float(np.min(nu_checked))
                nu_max = float(np.max(nu_checked))
                if nu_min < DEFAULT_DOMAIN_NU[0]:
                    _add_failure(
                        FAILURE_NU_BELOW_1P79,
                        f"min nu_eff={nu_min:.5f} < {DEFAULT_DOMAIN_NU[0]:.2f} um^-1 "
                        "(below extreme-blue default domain).",
                    )
                if nu_max > DEFAULT_DOMAIN_NU[1]:
                    _add_failure(
                        FAILURE_NU_ABOVE_1P89_OOD,
                        f"max nu_eff={nu_max:.5f} > {DEFAULT_DOMAIN_NU[1]:.2f} um^-1 "
                        "(out-of-domain; no silent extrapolation — diagnostic template clipped at 1.90).",
                    )

        # 7. Catalog risk flag (NSS, ECL/CV/ELL/SYST, QSO/galaxy, resolved pairs)
        if bool(catalog_risk_flag):
            _add_failure(
                FAILURE_CATALOG_RISK_FLAGGED,
                "catalog_risk_flag=True; catalog-risk sources remain uncorrected / diagnostic-only.",
            )

        # 8. Active G02..G32 support
        if n_g02_g32 < self.min_g02_g32_transits:
            _add_failure(
                FAILURE_INSUFFICIENT_G02_G32_SUPPORT,
                f"n_g02_g32={n_g02_g32} < {self.min_g02_g32_transits} active G02..G32 transits.",
            )

        # 9. High tau clipping fraction
        if n_geom_g02_g32 > 0 and tau_clip_frac > self.tau_clip_frac_max:
            _add_failure(
                FAILURE_HIGH_TAU_CLIP_FRAC,
                f"tau_clip_frac={tau_clip_frac:.4f} > {self.tau_clip_frac_max:.4f} "
                "(large fraction of transits outside per-cell [tau_lo, tau_hi] support).",
            )

        # 10. Optional WC1 window-class fraction
        if wc1_frac is not None and wc1_frac < self.min_wc1_frac:
            _add_failure(
                FAILURE_LOW_WC1_FRAC,
                f"wc1_frac={wc1_frac:.4f} < {self.min_wc1_frac:.4f} (non-WC1 observations present; WC1 is g_class==2).",
            )

        # Mode & safe default output
        if any(code in HARD_REJECT_CODES for code in failure_codes):
            mode = "rejected"
            recommend_keep_raw = True
        elif failure_codes:
            mode = "diagnostic_only"
            recommend_keep_raw = True
        else:
            mode = "apply"
            recommend_keep_raw = False

        al_if_subtracted = al_arr - template_mas
        if recommend_keep_raw:
            al_corrected = al_arr.copy()
        else:
            al_corrected = al_if_subtracted.copy()

        # Optional strictly diagnostic bp_rp residual (never used in template!)
        bp_rp_resid_diag: float | None = None
        if (
            self.bp_rp_poly3_diag_coeffs is not None
            and bprp_val is not None
            and nu_arr is not None
            and np.any(valid_eval_all)
        ):
            nu_med = float(np.median(nu_arr[valid_eval_all]))
            bp_rp_ref = float(np.polyval(self.bp_rp_poly3_diag_coeffs, nu_med - self.nu_ref))
            bp_rp_resid_diag = bprp_val - bp_rp_ref

        return BlueCorrectionResult(
            al_corrected_mas=al_corrected,
            al_uncorrected_mas=al_arr,
            al_if_subtracted_mas=al_if_subtracted,
            template_mas=template_mas,
            granule=granule,
            fov=fov,
            in_granule=in_granule,
            obmt_recv=obmt_arr,
            tau_raw=tau_raw,
            tau_clipped=tau_clipped,
            tau_was_clipped=tau_was_clipped,
            n_transits=n,
            n_g02_g32=n_g02_g32,
            n_g05=n_g05,
            tau_clip_frac=tau_clip_frac,
            wc1_frac=wc1_frac,
            nu_clipped_frac=nu_clipped_frac,
            nu_ood_frac=nu_ood_frac,
            mode=mode,
            failure_codes=failure_codes,
            failure_reasons=failure_reasons,
            recommend_keep_raw=recommend_keep_raw,
            bary_day_j2015=bary_day_j2015,
            source_id=None if source_id is None else str(source_id),
            template_name=BLUE_TEMPLATE_NAME,
            template_version=self.template_version,
            time_input=time_input,
            bp_rp_resid_diag_mag=bp_rp_resid_diag,
        )


_CACHE_LOCK = threading.Lock()
_DEFAULT_CORRECTOR_CACHE: dict[tuple[Any, ...], BlueChromaticityCorrector] = {}


def _get_cached_blue_corrector(
    data_dir: str | Path | None,
    verify_sha256: bool,
    tau_clip_frac_max: float,
    min_g02_g32_transits: int,
    min_wc1_frac: float,
) -> BlueChromaticityCorrector:
    key = (
        None if data_dir is None else str(Path(data_dir).resolve()),
        bool(verify_sha256),
        float(tau_clip_frac_max),
        int(min_g02_g32_transits),
        float(min_wc1_frac),
    )
    with _CACHE_LOCK:
        inst = _DEFAULT_CORRECTOR_CACHE.get(key)
        if inst is None:
            inst = BlueChromaticityCorrector(
                data_dir=data_dir,
                verify_sha256=verify_sha256,
                tau_clip_frac_max=tau_clip_frac_max,
                min_g02_g32_transits=min_g02_g32_transits,
                min_wc1_frac=min_wc1_frac,
            )
            _DEFAULT_CORRECTOR_CACHE[key] = inst
        return inst


def clear_blue_corrector_cache() -> None:
    """Clear the module-level `BlueChromaticityCorrector` cache."""
    with _CACHE_LOCK:
        _DEFAULT_CORRECTOR_CACHE.clear()


def correct_blue_epoch_al(
    *,
    al_mas: Any,
    transit_id: Any,
    nu_eff_used_in_astrometry: Any,
    g_mag: Any,
    bp_rp: Any,
    ipd_frac_multi_peak: Any,
    obs_time_tcb: Any | None = None,
    obs_time_bary_corr: Any | None = None,
    obmt_recv: Any | None = None,
    g_class: Any | None = None,
    quality_mask: Any | None = None,
    is_binary: bool = False,
    catalog_risk_flag: bool = False,
    source_id: int | str | None = None,
    corrector: BlueChromaticityCorrector | None = None,
    data_dir: str | Path | None = None,
    verify_sha256: bool = True,
    tau_clip_frac_max: float = DEFAULT_TAU_CLIP_FRAC_MAX,
    min_g02_g32_transits: int = DEFAULT_MIN_G02_G32_TRANSITS,
    min_wc1_frac: float = DEFAULT_MIN_WC1_FRAC,
) -> BlueCorrectionResult:
    """One-call convenience wrapper for `BlueChromaticityCorrector.correct(...)`."""
    corr = (
        corrector
        if corrector is not None
        else _get_cached_blue_corrector(
            data_dir=data_dir,
            verify_sha256=verify_sha256,
            tau_clip_frac_max=tau_clip_frac_max,
            min_g02_g32_transits=min_g02_g32_transits,
            min_wc1_frac=min_wc1_frac,
        )
    )
    return corr.correct(
        al_mas=al_mas,
        transit_id=transit_id,
        nu_eff_used_in_astrometry=nu_eff_used_in_astrometry,
        g_mag=g_mag,
        bp_rp=bp_rp,
        ipd_frac_multi_peak=ipd_frac_multi_peak,
        obs_time_tcb=obs_time_tcb,
        obs_time_bary_corr=obs_time_bary_corr,
        obmt_recv=obmt_recv,
        g_class=g_class,
        quality_mask=quality_mask,
        is_binary=is_binary,
        catalog_risk_flag=catalog_risk_flag,
        source_id=source_id,
    )
