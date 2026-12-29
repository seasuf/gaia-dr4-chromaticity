#!/usr/bin/env python3
"""Unified multi-cohort verification & independent refit CLI for all Section 4 cohorts.

Covers all 4 validation cohorts (367 unique Gaia DR4 sources, 734 full-series
astrometric solutions & formal covariance matrices) directly from the archived
per-transit astrometry CSVs (`reproducibility/*_epochs.csv`), per-epoch RVS
velocities (`reproducibility/red_127_blind_rvs_epochs.csv`), analytical formal
covariance archives (`reproducibility/*_cov.npz`), and bundled frozen
`gaia_chromaticity` templates (`C_md_allsky_weighted_b3` and
`C_bl_allsky_balanced`):

  1. red127  : 127 sky-disjoint blind M-dwarf SB1s (254 12p orbits + RVS/RV12)
  2. blue31  : 31 sky-disjoint blind extreme-blue single stars (62 5p + 31 6p + 5-fold CV)
  3. red104  : 104 official-mask M-dwarf NssTwoBodyOrbit binaries (208 12p orbits)
  4. blue105 : 105 post-hoc official-mask extreme-blue binaries (210 12p orbits)

Modes:
  --mode verify  (default; ~4 s across all 367 sources; stdlib + NumPy only)
      Analytically verifies all 734 published full-series solutions, formal
      covariances, formal and residual/jitter-rescaled 1-sigma uncertainties,
      Campbell 3D geometric elements (a0, i, omega, Omega), blue_31 5-fold CV,
      red_127 RV12 scores, and all Section 4.2, 4.4, and 4.5 headline statistics.

  --mode refit   (requires SciPy for binary cohorts; supports --cohort / --source-id / --limit)
      Independently re-runs full-series fits from scratch directly from the
      archived per-transit epoch tables (`red127` unseeded 12p + RV-only + RV12;
      `blue31` 5p/6p + 5-fold temporal-group CV; `red104` unseeded 12p `raw` &
      `new`; `blue105` iterative-jitter 12p `raw` & `new`).
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

REPRO_DIR = Path(__file__).resolve().parent
RELEASE_DIR = REPRO_DIR.parent
TABLES_DIR = RELEASE_DIR / "tables"
PKG_SRC = RELEASE_DIR / "code" / "gaia_chromaticity" / "src"
PKG_DATA = PKG_SRC / "gaia_chromaticity" / "data"

for _p in (str(PKG_SRC), str(REPRO_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from gaia_chromaticity import BlueChromaticityCorrector, MDwarfChromaticityCorrector  # noqa: E402
import refit_red_127 as rf127  # noqa: E402

TAU = 2.0 * np.pi
J2017P5_MINUS_J2015_D = 913.125
OBMT_REF_REV = 1717.6256

PARAM_NAMES_12 = rf127.PARAM_NAMES
PARAM_NAMES_5 = ("da_star_mas", "ddec_mas", "plx_mas", "pmra_mas_yr", "pmdec_mas_yr")
EXPECTED_COUNTS = {"red127": 127, "blue31": 31, "red104": 104, "blue105": 105}


def _check(cond: bool, msg: str) -> None:
    """Runtime verification guard that cannot be stripped by `python -O`."""
    if not cond:
        raise RuntimeError(msg)


def _finite_float(val: str | float, label: str) -> float:
    x = float(val)
    _check(math.isfinite(x), f"Non-finite value for {label}: {val!r}")
    return x


def _safe_max_diff(cur: float, diff: float, label: str) -> float:
    _check(math.isfinite(diff), f"Non-finite comparison delta in {label}: {diff}")
    return diff if diff > cur else cur


def _validate_cohort_integrity(
    cohort: str,
    expected_n: int,
    rows: list[dict[str, str]],
    ep_by_sid: dict[str, list[dict[str, str]]],
    covz: object,
    dim: int,
) -> None:
    _check(len(rows) == expected_n, f"{cohort} expected {expected_n} rows, got {len(rows)}")
    row_sids = [r["source_id"] for r in rows]
    _check(len(set(row_sids)) == expected_n, f"{cohort} contains duplicate source_ids")
    cov_sids = [str(s) for s in covz["source_id"]]
    _check(
        len(cov_sids) == expected_n and cov_sids == row_sids,
        f"{cohort} NPZ source_id list ({len(cov_sids)}) does not match results table ({len(row_sids)})",
    )
    _check(
        set(ep_by_sid.keys()) == set(row_sids),
        f"{cohort} epochs source_id set ({len(ep_by_sid)}) does not match results table",
    )
    expected_params = list(PARAM_NAMES_5 if dim == 5 else PARAM_NAMES_12)
    _check(
        "param_names" in covz and [str(x) for x in covz["param_names"]] == expected_params,
        f"{cohort} NPZ param_names mismatch: {covz['param_names'].tolist() if 'param_names' in covz else 'missing'}",
    )
    _check(covz["dof"].shape == (expected_n,), f"{cohort} dof shape {covz['dof'].shape} != ({expected_n},)")
    _check(bool(np.all(np.asarray(covz["dof"]) > 0)), f"{cohort} NPZ dof contains non-positive values")
    for mode in ("raw", "new"):
        th_key = f"{mode}_theta{dim}"
        cov_key = f"{mode}_cov_formal"
        _check(covz[th_key].shape == (expected_n, dim), f"{cohort} {th_key} shape mismatch: {covz[th_key].shape}")
        _check(
            covz[cov_key].shape == (expected_n, dim, dim),
            f"{cohort} {cov_key} shape mismatch: {covz[cov_key].shape}",
        )
        aux_keys = [f"{mode}_chi2"]
        if dim == 12:
            aux_keys.extend([f"{mode}_jit_mas", f"{mode}_rescaled_scale", f"{mode}_fisher_cond"])
        for aux_k in aux_keys:
            _check(aux_k in covz, f"{cohort} NPZ missing {aux_k}")
            arr_a = np.asarray(covz[aux_k], dtype=float)
            _check(arr_a.shape == (expected_n,), f"{cohort} NPZ {aux_k} shape {arr_a.shape} != ({expected_n},)")
            _check(bool(np.all(np.isfinite(arr_a))), f"{cohort} NPZ {aux_k} contains non-finite values")


# ---------------------------------------------------------------------------
# Shared astrometric math helpers (stdlib + NumPy only)
# ---------------------------------------------------------------------------

def wilson_hilferty(chi2: float, dof: int) -> float:
    """Gaia DR4 Wilson-Hilferty cube-root F2 / gof transformation."""
    if dof <= 0 or not math.isfinite(chi2) or chi2 <= 0.0:
        return float("nan")
    return math.sqrt(4.5 * dof) * ((chi2 / dof) ** (1.0 / 3.0) + 2.0 / (9.0 * dof) - 1.0)


def ti_to_campbell_and_se(
    A: float, B: float, F: float, G: float, cov4: np.ndarray
) -> tuple[float, float, float, float, float, float]:
    """Convert Thiele-Innes (A, B, F, G) [mas] + 4x4 covariance to
    (a0_mas, se_a0_mas, inc_deg, se_inc_deg, arg_periastron_deg, pos_ascending_node_deg)
    using the canonical astrometric branch Omega in [0, 180) deg."""
    def _a0_inc(z: np.ndarray) -> tuple[float, float]:
        uu = 0.5 * float(np.dot(z, z))
        vv = float(z[0] * z[3] - z[1] * z[2])
        a0_v = math.sqrt(max(0.0, uu + math.sqrt(max(0.0, uu * uu - vv * vv))))
        cosi = max(-1.0, min(1.0, vv / (a0_v * a0_v) if a0_v > 0.0 else 1.0))
        return a0_v, math.degrees(math.acos(cosi))

    vec = np.array([A, B, F, G], dtype=float)
    a0, inc_deg = _a0_inc(vec)
    eps = 1e-7 * max(a0, 1e-4)
    g_a0 = np.zeros(4, dtype=float)
    g_inc = np.zeros(4, dtype=float)
    for k in range(4):
        vp = vec.copy()
        vp[k] += eps
        vm = vec.copy()
        vm[k] -= eps
        ap, ip = _a0_inc(vp)
        am, im = _a0_inc(vm)
        g_a0[k] = (ap - am) / (2.0 * eps)
        g_inc[k] = (ip - im) / (2.0 * eps)

    se_a0 = math.sqrt(max(0.0, float(g_a0 @ cov4 @ g_a0)))
    se_inc = math.sqrt(max(0.0, float(g_inc @ cov4 @ g_inc)))

    wpW = math.atan2(B - F, A + G)
    wmW = math.atan2(-B - F, A - G)
    Om = (0.5 * (wpW - wmW)) % TAU
    om = 0.5 * (wpW + wmW)
    if Om >= math.pi:
        Om -= math.pi
        om += math.pi
    om = om % TAU
    return a0, se_a0, inc_deg, se_inc, math.degrees(om), math.degrees(Om)


def _spearman_rho_numpy(x: np.ndarray, y: np.ndarray) -> float:
    """Exact tie-averaged Spearman rank correlation using pure NumPy."""
    def _ranks(a: np.ndarray) -> np.ndarray:
        order = np.argsort(a, kind="mergesort")
        s = a[order]
        r = np.empty(len(a), dtype=float)
        i = 0
        while i < len(a):
            j = i + 1
            while j < len(a) and s[j] == s[i]:
                j += 1
            r[order[i:j]] = 0.5 * (i + j - 1) + 1.0
            i = j
        return r

    rx = _ranks(np.asarray(x, dtype=float))
    ry = _ranks(np.asarray(y, dtype=float))
    rx -= rx.mean()
    ry -= ry.mean()
    return float((rx @ ry) / math.sqrt(float((rx @ rx) * (ry @ ry))))


def _read_grouped_epochs(path: Path) -> dict[str, list[dict[str, str]]]:
    by_sid: dict[str, list[dict[str, str]]] = {}
    with path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            by_sid.setdefault(r["source_id"], []).append(r)
    return by_sid


# ---------------------------------------------------------------------------
# Cohort 1: red_127 (delegates to refit_red_127.py)
# ---------------------------------------------------------------------------

def verify_red_127() -> int:
    with (TABLES_DIR / "red_127_blind_results.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ep = _read_grouped_epochs(REPRO_DIR / "red_127_blind_epochs.csv")
    rv = _read_grouped_epochs(REPRO_DIR / "red_127_blind_rvs_epochs.csv")
    covz = np.load(REPRO_DIR / "red_127_blind_12p_cov.npz")
    return rf127.run_verify(rows, ep, rv, covz, MDwarfChromaticityCorrector())


# ---------------------------------------------------------------------------
# Cohort 2: blue_31 (31 sky-disjoint blind extreme-blue single stars)
# ---------------------------------------------------------------------------

def _score_blue_31_star(
    erows: list[dict[str, str]], prow: dict[str, str], blue_corr: BlueChromaticityCorrector
) -> dict[str, object]:
    tids = np.array([int(r["transit_id"]) for r in erows], dtype=np.int64)
    obs_tcb = np.array([int(r["obs_time_tcb"]) for r in erows], dtype=np.int64)
    bary_d = np.array([float(r["bary_day_j2015"]) for r in erows], dtype=float)
    y = np.array([float(r["al_mas"]) for r in erows], dtype=float)
    err = np.array([float(r["sigma_al_mas"]) for r in erows], dtype=float)
    psi = np.array([float(r["psi_rad"]) for r in erows], dtype=float)
    pf = np.array([float(r["parallax_factor_al"]) for r in erows], dtype=float)
    cf = np.array([float(r["colour_factor_al"]) for r in erows], dtype=float)
    nu = np.array([float(r["nu_eff"]) for r in erows], dtype=float)

    cres = blue_corr.correct(
        al_mas=y,
        transit_id=tids,
        obs_time_tcb=obs_tcb,
        nu_eff_used_in_astrometry=nu,
        g_mag=float(prow["phot_g_mean_mag"]),
        bp_rp=float(prow["bp_rp_gs"]),
        ipd_frac_multi_peak=int(round(float(prow["ipd_frac_multi_peak"]))),
        is_binary=False,
    )
    _check(
        cres.mode == "apply" and not cres.recommend_keep_raw,
        f"blue_31 star {prow['source_id']} failed domain check: mode={cres.mode}",
    )
    tp_new = cres.template_mas

    n = len(y)
    t_yr = (bary_d - J2017P5_MINUS_J2015_D) / 365.25
    sn, cs = np.sin(psi), np.cos(psi)
    X5 = np.column_stack((sn, cs, pf, sn * t_yr, cs * t_yr))
    X6 = np.column_stack((X5, cf))
    inv_e = 1.0 / err

    Jw5 = X5 * inv_e[:, None]
    cov5 = np.linalg.inv(Jw5.T @ Jw5)
    cov5 = 0.5 * (cov5 + cov5.T)
    se5 = np.sqrt(np.diag(cov5))

    beta_raw = np.linalg.lstsq(Jw5, y * inv_e, rcond=None)[0]
    beta_new = np.linalg.lstsq(Jw5, (y - tp_new) * inv_e, rcond=None)[0]
    beta_st6 = np.linalg.lstsq(X6 * inv_e[:, None], y * inv_e, rcond=None)[0]

    chi_raw_full = float(np.sum(((y - X5 @ beta_raw) * inv_e) ** 2))
    chi_new_full = float(np.sum((((y - tp_new) - X5 @ beta_new) * inv_e) ** 2))
    chi_st6_full = float(np.sum(((y - X6 @ beta_st6) * inv_e) ** 2))

    # 5-fold temporal-group CV (>4 d visibility-period gap)
    grp = np.r_[0, np.cumsum(np.diff(bary_d) > 4.0)]
    fold_ids = grp % 5
    te_raw = np.empty(n, dtype=float)
    te_new = np.empty(n, dtype=float)
    te_st6 = np.empty(n, dtype=float)
    for k in range(5):
        te_m = fold_ids == k
        tr_m = ~te_m
        Jw5_tr = X5[tr_m] * inv_e[tr_m, None]
        Jw6_tr = X6[tr_m] * inv_e[tr_m, None]
        p_raw = np.linalg.lstsq(Jw5_tr, y[tr_m] * inv_e[tr_m], rcond=None)[0]
        p_new = np.linalg.lstsq(Jw5_tr, (y[tr_m] - tp_new[tr_m]) * inv_e[tr_m], rcond=None)[0]
        p_st6 = np.linalg.lstsq(Jw6_tr, y[tr_m] * inv_e[tr_m], rcond=None)[0]
        te_raw[te_m] = y[te_m] - X5[te_m] @ p_raw
        te_new[te_m] = (y[te_m] - tp_new[te_m]) - X5[te_m] @ p_new
        te_st6[te_m] = y[te_m] - X6[te_m] @ p_st6

    return {
        "n": n,
        "tp_rms_uas": float(np.sqrt(np.mean(tp_new**2)) * 1000.0),
        "cov5": cov5,
        "se5": se5,
        "beta_raw": beta_raw,
        "beta_new": beta_new,
        "raw_full_chi2": chi_raw_full,
        "new_full_chi2": chi_new_full,
        "static_full_chi2": chi_st6_full,
        "raw_full_gof": wilson_hilferty(chi_raw_full, n - 5),
        "new_full_gof": wilson_hilferty(chi_new_full, n - 5),
        "raw_cv_chi2": float(np.sum((te_raw * inv_e) ** 2)),
        "new_cv_chi2": float(np.sum((te_new * inv_e) ** 2)),
        "static_cv_chi2": float(np.sum((te_st6 * inv_e) ** 2)),
        "raw_cv_rms_mas": float(np.sqrt(np.mean(te_raw**2))),
        "new_cv_rms_mas": float(np.sqrt(np.mean(te_new**2))),
        "static_cv_rms_mas": float(np.sqrt(np.mean(te_st6**2))),
    }


def verify_blue_31() -> int:
    with (TABLES_DIR / "blue_31_holdout_results.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ep_by_sid = _read_grouped_epochs(REPRO_DIR / "blue_31_holdout_epochs.csv")
    covz = np.load(REPRO_DIR / "blue_31_holdout_5p_cov.npz")
    _validate_cohort_integrity("blue_31", EXPECTED_COUNTS["blue31"], rows, ep_by_sid, covz, 5)
    blue_corr = BlueChromaticityCorrector()

    max_chi_diff = 0.0
    max_cv_diff = 0.0
    max_cov_rel = 0.0
    max_se_rel = 0.0
    max_derived_diff = 0.0

    dchi_raw_list: list[float] = []
    dchi_st_list: list[float] = []
    drms_raw_list: list[float] = []
    drms_st_list: list[float] = []
    gof_raw_list: list[float] = []
    gof_new_list: list[float] = []

    for idx, row in enumerate(rows):
        sid = row["source_id"]
        _check(str(covz["source_id"][idx]) == sid, f"blue_31 source_id order mismatch at idx={idx}")
        sc = _score_blue_31_star(ep_by_sid[sid], row, blue_corr)
        _check(sc["n"] - 5 == int(covz["dof"][idx]), f"blue_31 dof mismatch for {sid}")

        for mode, beta_calc in (("raw", sc["beta_raw"]), ("new", sc["beta_new"])):
            th_pub = np.array([_finite_float(row[f"{mode}_full_{p}"], f"blue_31 {sid} {mode}_full_{p}") for p in PARAM_NAMES_5], dtype=float)
            th_cov = np.asarray(covz[f"{mode}_theta5"][idx], dtype=float)
            _check(bool(np.all(np.isfinite(th_cov))), f"blue_31 {sid} {mode}_theta5 contains non-finite values")
            _check(bool(np.allclose(beta_calc, th_pub, rtol=0.0, atol=1e-11)), f"blue_31 {mode} theta5 mismatch for {sid}")
            _check(bool(np.allclose(th_pub, th_cov, rtol=0.0, atol=1e-12)), f"blue_31 {mode} covz theta5 mismatch for {sid}")
            pub_chi2 = _finite_float(row[f"{mode}_full_chi2"], f"blue_31 {sid} {mode}_full_chi2")
            npz_chi2 = _finite_float(covz[f"{mode}_chi2"][idx], f"blue_31 {sid} npz {mode}_chi2")
            max_chi_diff = _safe_max_diff(max_chi_diff, abs(sc[f"{mode}_full_chi2"] - pub_chi2), f"blue_31 {sid} {mode} chi2")
            max_chi_diff = _safe_max_diff(max_chi_diff, abs(sc[f"{mode}_full_chi2"] - npz_chi2), f"blue_31 {sid} npz {mode} chi2")

            pub_gof = _finite_float(row[f"{mode}_full_gof"], f"blue_31 {sid} {mode}_full_gof")
            max_derived_diff = _safe_max_diff(max_derived_diff, abs(sc[f"{mode}_full_gof"] - pub_gof), f"blue_31 {sid} {mode}_full_gof")

            ref_cov = np.asarray(covz[f"{mode}_cov_formal"][idx], dtype=float)
            _check(bool(np.all(np.isfinite(ref_cov))), f"blue_31 {sid} {mode}_cov_formal contains non-finite values")
            _check(bool(np.all(np.diag(ref_cov) > 0.0)), f"blue_31 {sid} {mode}_cov_formal non-positive diagonal")
            cov_scale = np.sqrt(np.outer(np.diag(ref_cov), np.diag(ref_cov)))
            max_cov_rel = _safe_max_diff(
                max_cov_rel,
                float(np.max(np.abs(sc["cov5"] - ref_cov) / np.maximum(cov_scale, 1e-30))),
                f"blue_31 {sid} {mode} cov5",
            )
            se_pub = np.array([_finite_float(row[f"{mode}_full_se_{p}"], f"blue_31 {sid} {mode}_full_se_{p}") for p in PARAM_NAMES_5], dtype=float)
            max_se_rel = _safe_max_diff(
                max_se_rel,
                float(np.max(np.abs(sc["se5"] - se_pub) / np.maximum(se_pub, 1e-30))),
                f"blue_31 {sid} {mode} se5",
            )

        for m in ("raw", "static", "new"):
            pub_cv = _finite_float(row[f"{m}_cv_chi2"], f"blue_31 {sid} {m}_cv_chi2")
            max_cv_diff = _safe_max_diff(max_cv_diff, abs(sc[f"{m}_cv_chi2"] - pub_cv), f"blue_31 {sid} {m}_cv_chi2")
            pub_cv_rms = _finite_float(row[f"{m}_cv_rms_mas"], f"blue_31 {sid} {m}_cv_rms_mas")
            max_derived_diff = _safe_max_diff(max_derived_diff, abs(sc[f"{m}_cv_rms_mas"] - pub_cv_rms), f"blue_31 {sid} {m}_cv_rms_mas")

        # Verify derived CV delta columns directly against recomputed 5-fold CV values
        dchi_r = float(sc["raw_cv_chi2"]) - float(sc["new_cv_chi2"])
        dchi_s = float(sc["static_cv_chi2"]) - float(sc["new_cv_chi2"])
        drms_r = (float(sc["raw_cv_rms_mas"]) - float(sc["new_cv_rms_mas"])) * 1000.0
        drms_s = (float(sc["static_cv_rms_mas"]) - float(sc["new_cv_rms_mas"])) * 1000.0
        max_derived_diff = _safe_max_diff(max_derived_diff, abs(dchi_r - _finite_float(row["new_vs_raw_cv_dchi2_sum"], f"blue_31 {sid} new_vs_raw_cv_dchi2_sum")), f"blue_31 {sid} dchi_r")
        max_derived_diff = _safe_max_diff(max_derived_diff, abs(dchi_s - _finite_float(row["new_vs_static_cv_dchi2_sum"], f"blue_31 {sid} new_vs_static_cv_dchi2_sum")), f"blue_31 {sid} dchi_s")
        max_derived_diff = _safe_max_diff(max_derived_diff, abs(drms_r - _finite_float(row["new_vs_raw_cv_drms_uas"], f"blue_31 {sid} new_vs_raw_cv_drms_uas")), f"blue_31 {sid} drms_r")
        max_derived_diff = _safe_max_diff(max_derived_diff, abs(drms_s - _finite_float(row["new_vs_static_cv_drms_uas"], f"blue_31 {sid} new_vs_static_cv_drms_uas")), f"blue_31 {sid} drms_s")

        dchi_raw_list.append(dchi_r)
        dchi_st_list.append(dchi_s)
        drms_raw_list.append(drms_r)
        drms_st_list.append(drms_s)
        gof_raw_list.append(float(sc["raw_full_gof"]))
        gof_new_list.append(float(sc["new_full_gof"]))

    _check(max_chi_diff < 1e-9, f"blue_31 full chi2 mismatch: {max_chi_diff}")
    _check(max_cv_diff < 1e-9, f"blue_31 CV chi2 mismatch: {max_cv_diff}")
    _check(max_cov_rel < 1e-10, f"blue_31 cov5 mismatch: {max_cov_rel}")
    _check(max_se_rel < 1e-10, f"blue_31 se5 mismatch: {max_se_rel}")
    _check(max_derived_diff < 1e-8, f"blue_31 derived column mismatch: {max_derived_diff}")

    dchi_raw = np.array(dchi_raw_list, dtype=float)
    dchi_st = np.array(dchi_st_list, dtype=float)
    drms_raw = np.array(drms_raw_list, dtype=float)
    drms_st = np.array(drms_st_list, dtype=float)
    gof_raw = np.array(gof_raw_list, dtype=float)
    gof_new = np.array(gof_new_list, dtype=float)
    n_rows = len(rows)

    print(f"=== VERIFY PASSED: blue_31 ({n_rows}/{EXPECTED_COUNTS['blue31']} blind extreme-blue singles, {2 * n_rows} 5p solutions & 5-fold CV) ===")
    print(f"  max |full chi2 diff|     = {max_chi_diff:.2e}, max |5-fold CV chi2 diff| = {max_cv_diff:.2e}")
    print(f"  max |cov5 scaled rel|    = {max_cov_rel:.2e}, max |se5 rel diff|        = {max_se_rel:.2e}")
    print(
        f"  5-fold CV wins: {int((dchi_raw > 0).sum())}/{n_rows} vs raw (med dchi2={np.median(dchi_raw):+.2f}, dRMS={np.median(drms_raw):+.2f} uas), "
        f"{int((dchi_st > 0).sum())}/{n_rows} vs static (med dchi2={np.median(dchi_st):+.2f}, dRMS={np.median(drms_st):+.2f} uas)"
    )
    print(
        f"  Full-series 5p gof: median {np.median(gof_raw):.2f} -> {np.median(gof_new):.2f}, "
        f"gof >= 4: {int((gof_raw >= 4.0).sum())}/{n_rows} -> {int((gof_new >= 4.0).sum())}/{n_rows}"
    )
    return n_rows


# ---------------------------------------------------------------------------
# Cohort 3: red_104 (104 official-mask M-dwarf NssTwoBodyOrbit binaries)
# ---------------------------------------------------------------------------

def verify_red_104() -> list[dict[str, str]]:
    with (TABLES_DIR / "red_104_official_refits.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ep_by_sid = _read_grouped_epochs(REPRO_DIR / "red_104_official_epochs.csv")
    covz = np.load(REPRO_DIR / "red_104_official_12p_cov.npz")
    _validate_cohort_integrity("red_104", EXPECTED_COUNTS["red104"], rows, ep_by_sid, covz, 12)

    coef = np.load(PKG_DATA / "C_md_allsky_weighted_b3.npz")["coefficients"]
    gs = json.loads((PKG_DATA / "granule_boundaries_b3.json").read_text(encoding="utf-8"))["granules"]
    beg = np.array([float(g["obmt_beg"]) for g in gs])
    end = np.array([float(g["obmt_end"]) for g in gs])

    max_tp_diff = 0.0
    max_chi_diff = 0.0
    max_cov_rel = 0.0
    max_se_rel = 0.0
    max_derived_diff = 0.0

    for idx, row in enumerate(rows):
        sid = row["source_id"]
        _check(str(covz["source_id"][idx]) == sid, f"red_104 source_id order mismatch at idx={idx}")
        erows = ep_by_sid[sid]
        t_rec = np.array([float(r["t_rec_j2017p5_d"]) for r in erows], dtype=float)
        t_orb = np.array([float(r["t_bary_j2017p5_d"]) for r in erows], dtype=float)
        fov = np.array([int(r["fov"]) for r in erows], dtype=np.int64)
        y = np.array([float(r["al_mas"]) for r in erows], dtype=float)
        err = np.array([float(r["sigma_al_masked_mas"]) for r in erows], dtype=float)
        adj = np.array([float(r["template_mas"]) for r in erows], dtype=float)
        psi = np.array([float(r["psi_rad"]) for r in erows], dtype=float)
        pf = np.array([float(r["parallax_factor_al"]) for r in erows], dtype=float)
        nu_vals = [float(r["nu_eff"]) for r in erows if r["nu_eff"].strip()]

        # Analytically re-verify template_mas from bundled C_md_allsky_weighted_b3
        ob = OBMT_REF_REV + 4.0 * (t_rec + J2017P5_MINUS_J2015_D)
        g_idx = np.clip(np.searchsorted(beg, ob, side="right") - 1, 0, 31)
        g_idx = np.where(ob < beg[0], 0, g_idx)
        g_idx = np.where(ob >= end[-1], 31, g_idx)
        tau = np.clip(2.0 * (ob - beg[g_idx]) / (end[g_idx] - beg[g_idx]) - 1.0, -1.0, 1.0)
        nu_med = float(np.clip(np.median(nu_vals), 1.24, 1.36))
        adj_re = coef[g_idx, fov, 0] + coef[g_idx, fov, 1] * tau + coef[g_idx, fov, 2] * (nu_med - 1.31)
        max_tp_diff = _safe_max_diff(max_tp_diff, float(np.max(np.abs(adj_re - adj))) * 1000.0, f"red_104 {sid} template")

        sn, cs = np.sin(psi), np.cos(psi)
        dof = len(y) - 12
        _check(dof == int(row["df"]) == int(covz["dof"][idx]), f"red_104 dof mismatch for {sid}")

        recomp_chi: dict[str, float] = {}
        recomp_gof: dict[str, float] = {}
        recomp_e: dict[str, float] = {}
        for mode, a_vec in (("raw", np.zeros_like(y)), ("new", adj)):
            th = np.array([
                _finite_float(row[f"{mode}_da_star_mas"], f"red_104 {sid} {mode}_da_star_mas"),
                _finite_float(row[f"{mode}_ddec_mas"], f"red_104 {sid} {mode}_ddec_mas"),
                _finite_float(row[f"{mode}_plx_mas"], f"red_104 {sid} {mode}_plx_mas"),
                _finite_float(row[f"{mode}_pmra_mas_yr"], f"red_104 {sid} {mode}_pmra_mas_yr"),
                _finite_float(row[f"{mode}_pmdec_mas_yr"], f"red_104 {sid} {mode}_pmdec_mas_yr"),
                _finite_float(row[f"{mode}_ti_a_mas"], f"red_104 {sid} {mode}_ti_a_mas"),
                _finite_float(row[f"{mode}_ti_b_mas"], f"red_104 {sid} {mode}_ti_b_mas"),
                _finite_float(row[f"{mode}_ti_f_mas"], f"red_104 {sid} {mode}_ti_f_mas"),
                _finite_float(row[f"{mode}_ti_g_mas"], f"red_104 {sid} {mode}_ti_g_mas"),
                _finite_float(row[f"{mode}_p"], f"red_104 {sid} {mode}_p"),
                _finite_float(row[f"{mode}_e"], f"red_104 {sid} {mode}_e"),
                _finite_float(row[f"{mode}_tp_d"], f"red_104 {sid} {mode}_tp_d"),
            ], dtype=float)
            th_cov = np.asarray(covz[f"{mode}_theta12"][idx], dtype=float)
            _check(bool(np.all(np.isfinite(th_cov))), f"red_104 {sid} {mode}_theta12 contains non-finite values")
            _check(bool(np.allclose(th, th_cov, rtol=0.0, atol=1e-12)), f"red_104 {mode} theta12 mismatch for {sid}")

            y_pred, _ = rf127.model_12p(th, t_orb, sn, cs, pf)
            resid = y - a_vec - y_pred
            chi2 = float(np.sum((resid / err) ** 2))
            pub_chi2 = _finite_float(row[f"{mode}_chi2"], f"red_104 {sid} {mode}_chi2")
            npz_chi2 = _finite_float(covz[f"{mode}_chi2"][idx], f"red_104 {sid} npz {mode}_chi2")
            max_chi_diff = _safe_max_diff(max_chi_diff, abs(chi2 - pub_chi2), f"red_104 {sid} {mode} chi2")
            max_chi_diff = _safe_max_diff(max_chi_diff, abs(chi2 - npz_chi2), f"red_104 {sid} npz {mode} chi2")

            gof_v = wilson_hilferty(chi2, dof)
            rms_v = float(np.sqrt(np.mean(resid ** 2)))
            max_derived_diff = _safe_max_diff(max_derived_diff, abs(gof_v - _finite_float(row[f"{mode}_gof"], f"red_104 {sid} {mode}_gof")), f"red_104 {sid} {mode}_gof")
            max_derived_diff = _safe_max_diff(max_derived_diff, abs(rms_v - _finite_float(row[f"{mode}_rms_mas"], f"red_104 {sid} {mode}_rms_mas")), f"red_104 {sid} {mode}_rms_mas")
            recomp_chi[mode] = chi2
            recomp_gof[mode] = gof_v
            recomp_e[mode] = float(th[10])

            Jw = rf127.jacobian_12p(th, t_orb, sn, cs, pf, err)
            cov = np.linalg.inv(Jw.T @ Jw)
            cov = 0.5 * (cov + cov.T)
            ref_cov = np.asarray(covz[f"{mode}_cov_formal"][idx], dtype=float)
            _check(bool(np.all(np.isfinite(ref_cov))), f"red_104 {sid} {mode}_cov_formal contains non-finite values")
            _check(bool(np.all(np.diag(ref_cov) > 0.0)), f"red_104 {sid} {mode}_cov_formal non-positive diagonal")
            cov_scale = np.sqrt(np.outer(np.diag(ref_cov), np.diag(ref_cov)))
            max_cov_rel = _safe_max_diff(
                max_cov_rel,
                float(np.max(np.abs(cov - ref_cov) / np.maximum(cov_scale, 1e-30))),
                f"red_104 {sid} {mode} cov12",
            )

            se = np.sqrt(np.diag(cov))
            pub_fse = np.array([_finite_float(row[f"{mode}_formal_se_{p}"], f"red_104 {sid} {mode}_formal_se_{p}") for p in PARAM_NAMES_12], dtype=float)
            fse_rel = float(np.max(np.abs(se - pub_fse) / np.maximum(pub_fse, 1e-30)))
            _check(math.isfinite(fse_rel) and fse_rel < 1e-9, f"red_104 {mode} formal SE mismatch for {sid}: {fse_rel}")

            a0, se_a0, inc_d, se_inc, om_d, Om_d = ti_to_campbell_and_se(th[5], th[6], th[7], th[8], cov[5:9, 5:9])
            jit = _finite_float(row[f"{mode}_jit_mas"], f"red_104 {sid} {mode}_jit_mas")
            cov_jit = _finite_float(covz[f"{mode}_jit_mas"][idx], f"red_104 {sid} covz {mode}_jit_mas")
            _check(abs(jit - cov_jit) < 1e-12, f"red_104 {mode} jitter mismatch for {sid}")
            Jw_j = rf127.jacobian_12p(th, t_orb, sn, cs, pf, np.hypot(err, jit))
            cov_j = np.linalg.inv(Jw_j.T @ Jw_j)
            cov_j = 0.5 * (cov_j + cov_j.T)
            se_j = np.sqrt(np.diag(cov_j))
            _, se_a0_j, _, se_inc_j, _, _ = ti_to_campbell_and_se(th[5], th[6], th[7], th[8], cov_j[5:9, 5:9])
            rsc = math.sqrt(max(1.0, chi2 / dof))
            pub_rsc = _finite_float(row[f"{mode}_rescaled_scale"], f"red_104 {sid} {mode}_rescaled_scale")
            npz_rsc = _finite_float(covz[f"{mode}_rescaled_scale"][idx], f"red_104 {sid} npz {mode}_rescaled_scale")
            _check(abs(rsc - pub_rsc) < 1e-12, f"red_104 {mode} rescaled_scale mismatch for {sid}")
            _check(abs(rsc - npz_rsc) < 1e-12, f"red_104 npz {mode} rescaled_scale mismatch for {sid}")

            for diff_val, lbl in (
                (abs(a0 - _finite_float(row[f"{mode}_a0_mas"], f"red_104 {sid} {mode}_a0_mas")) / max(a0, 1e-30), "a0"),
                (abs(se_a0_j - _finite_float(row[f"{mode}_a0_err_mas"], f"red_104 {sid} {mode}_a0_err_mas")) / max(se_a0_j, 1e-30), "a0_err"),
                (abs(se_a0_j - _finite_float(row[f"{mode}_se_a0_mas"], f"red_104 {sid} {mode}_se_a0_mas")) / max(se_a0_j, 1e-30), "se_a0"),
                (abs(se_j[2] - _finite_float(row[f"{mode}_plx_err_mas"], f"red_104 {sid} {mode}_plx_err_mas")) / max(se_j[2], 1e-30), "plx_err"),
                (abs(se_j[2] - _finite_float(row[f"{mode}_se_plx_mas"], f"red_104 {sid} {mode}_se_plx_mas")) / max(se_j[2], 1e-30), "se_plx"),
                (abs(se_j[3] - _finite_float(row[f"{mode}_se_pmra_mas_yr"], f"red_104 {sid} {mode}_se_pmra_mas_yr")) / max(se_j[3], 1e-30), "se_pmra"),
                (abs(se_j[4] - _finite_float(row[f"{mode}_se_pmdec_mas_yr"], f"red_104 {sid} {mode}_se_pmdec_mas_yr")) / max(se_j[4], 1e-30), "se_pmdec"),
                (abs(se_j[9] - _finite_float(row[f"{mode}_se_p_d"], f"red_104 {sid} {mode}_se_p_d")) / max(se_j[9], 1e-30), "se_p"),
                (abs(se_j[10] - _finite_float(row[f"{mode}_se_e"], f"red_104 {sid} {mode}_se_e")) / max(se_j[10], 1e-30), "se_e"),
                (abs(se_inc_j - _finite_float(row[f"{mode}_se_inc_deg"], f"red_104 {sid} {mode}_se_inc_deg")) / max(se_inc_j, 1e-30), "se_inc"),
                (abs((a0 / se_a0_j) - _finite_float(row[f"{mode}_sig"], f"red_104 {sid} {mode}_sig")) / max(a0 / se_a0_j, 1e-30), "sig"),
                (abs(inc_d - _finite_float(row[f"{mode}_inc_deg"], f"red_104 {sid} {mode}_inc_deg")) / 180.0, "inc"),
            ):
                max_se_rel = _safe_max_diff(max_se_rel, diff_val, f"red_104 {sid} {mode} {lbl}")
            _check(abs(om_d - _finite_float(row[f"{mode}_arg_periastron_deg"], f"red_104 {sid} {mode}_arg_periastron_deg")) < 1e-9, f"red_104 {mode} omega mismatch for {sid}")
            _check(abs(Om_d - _finite_float(row[f"{mode}_pos_ascending_node_deg"], f"red_104 {sid} {mode}_pos_ascending_node_deg")) < 1e-9, f"red_104 {mode} Omega mismatch for {sid}")

        max_derived_diff = _safe_max_diff(max_derived_diff, abs((recomp_chi["raw"] - recomp_chi["new"]) - _finite_float(row["delta_chi2_raw_minus_new"], f"red_104 {sid} delta_chi2_raw_minus_new")), f"red_104 {sid} delta_chi2")
        max_derived_diff = _safe_max_diff(max_derived_diff, abs((recomp_gof["raw"] - recomp_gof["new"]) - _finite_float(row["delta_gof_raw_minus_new"], f"red_104 {sid} delta_gof_raw_minus_new")), f"red_104 {sid} delta_gof")
        max_derived_diff = _safe_max_diff(max_derived_diff, abs((recomp_e["new"] - recomp_e["raw"]) - _finite_float(row["delta_e"], f"red_104 {sid} delta_e")), f"red_104 {sid} delta_e")

    _check(max_tp_diff < 1e-10, f"red_104 template diff: {max_tp_diff} uas")
    _check(max_chi_diff < 1e-8, f"red_104 chi2 mismatch: {max_chi_diff}")
    _check(max_cov_rel < 1e-9, f"red_104 cov12 mismatch: {max_cov_rel}")
    _check(max_se_rel < 1e-8, f"red_104 jit se/sig/Campbell mismatch: {max_se_rel}")
    _check(max_derived_diff < 1e-7, f"red_104 derived column mismatch: {max_derived_diff}")

    ind = [r for r in rows if r["in_domain_42"] == "True"]
    _check(len(ind) == 42, f"red_104 expected 42 in-domain sources, got {len(ind)}")
    gof_r = np.array([float(r["raw_gof"]) for r in ind])
    gof_n = np.array([float(r["new_gof"]) for r in ind])
    sig_r = np.array([float(r["raw_sig"]) for r in ind])
    sig_n = np.array([float(r["new_sig"]) for r in ind])
    j_r = (gof_r < 4.0) & (sig_r > 10.0)
    j_n = (gof_n < 4.0) & (sig_n > 10.0)
    n_rows = len(rows)

    print(f"=== VERIFY PASSED: red_104 ({n_rows}/{EXPECTED_COUNTS['red104']} official-mask M-dwarf binaries, {2 * n_rows} 12p orbits & covariances) ===")
    print(f"  max |template diff|      = {max_tp_diff:.2e} uas, max |chi2 diff| = {max_chi_diff:.2e}")
    print(f"  max |cov12 scaled rel|   = {max_cov_rel:.2e}, max |se12/Campbell rel| = {max_se_rel:.2e}")
    print(
        f"  In-domain {len(ind)}: {int((gof_n < gof_r).sum())}/{len(ind)} improved, median gof {np.median(gof_r):.2f} -> {np.median(gof_n):.2f}, "
        f"median sig {np.median(sig_r):.1f} -> {np.median(sig_n):.1f}, "
        f"joint cut (gof<4 & sig>10) {int(j_r.sum())}/{len(ind)} -> {int(j_n.sum())}/{len(ind)} (gof<4 alone: {int((gof_r < 4.0).sum())}/{len(ind)} -> {int((gof_n < 4.0).sum())}/{len(ind)})"
    )
    return rows


# ---------------------------------------------------------------------------
# Cohort 4: blue_105 (105 post-hoc official-mask extreme-blue binaries)
# ---------------------------------------------------------------------------

def verify_blue_105() -> list[dict[str, str]]:
    with (TABLES_DIR / "blue_105_binaries_posthoc.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ep_by_sid = _read_grouped_epochs(REPRO_DIR / "blue_105_official_epochs.csv")
    covz = np.load(REPRO_DIR / "blue_105_official_12p_cov.npz")
    _validate_cohort_integrity("blue_105", EXPECTED_COUNTS["blue105"], rows, ep_by_sid, covz, 12)
    blue_corr = BlueChromaticityCorrector()

    max_tp_rms_diff = 0.0
    max_chi_diff = 0.0
    max_cov_rel = 0.0
    max_se_rel = 0.0
    max_sig_diff = 0.0
    max_derived_diff = 0.0

    for idx, row in enumerate(rows):
        sid = row["source_id"]
        _check(str(covz["source_id"][idx]) == sid, f"blue_105 source_id order mismatch at idx={idx}")
        erows = ep_by_sid[sid]
        tids = np.array([int(r["transit_id"]) for r in erows], dtype=np.int64)
        obs_tcb = np.array([int(r["obs_time_tcb"]) for r in erows], dtype=np.int64)
        t_orb = np.array([float(r["t_bary_j2017p5_d"]) for r in erows], dtype=float)
        y = np.array([float(r["al_mas"]) for r in erows], dtype=float)
        err = np.array([float(r["sigma_al_masked_mas"]) for r in erows], dtype=float)
        psi = np.array([float(r["psi_rad"]) for r in erows], dtype=float)
        pf = np.array([float(r["parallax_factor_al"]) for r in erows], dtype=float)
        nu = np.array([float(r["nu_eff"]) for r in erows], dtype=float)

        cres = blue_corr.correct(
            al_mas=y,
            transit_id=tids,
            obs_time_tcb=obs_tcb,
            nu_eff_used_in_astrometry=nu,
            g_mag=float(row["phot_g_mean_mag"]),
            bp_rp=float(row["bp_rp"]),
            ipd_frac_multi_peak=int(round(float(row["ipd_gs"]))),
            is_binary=True,
        )
        if row["in_default_domain"] == "True":
            _check(
                cres.mode == "apply" and not cres.recommend_keep_raw,
                f"blue_105 in-domain star {sid} failed domain check: mode={cres.mode}",
            )
        elif row["solution_type"] == "Orbital":
            _check(cres.recommend_keep_raw, f"blue_105 out-of-domain Orbital star {sid} was not gated")
        tp_new = cres.template_mas
        max_tp_rms_diff = _safe_max_diff(
            max_tp_rms_diff,
            abs(float(np.sqrt(np.mean(tp_new**2)) * 1000.0) - _finite_float(row["new_tp_rms_uas"], f"blue_105 {sid} new_tp_rms_uas")),
            f"blue_105 {sid} template rms",
        )

        sn, cs = np.sin(psi), np.cos(psi)
        dof = len(y) - 12
        _check(dof == int(row["raw_full_dof"]) == int(covz["dof"][idx]), f"blue_105 dof mismatch for {sid}")

        recomp_gof: dict[str, float] = {}
        for mode, a_vec in (("raw", np.zeros_like(y)), ("new", tp_new)):
            th_csv = np.array([
                _finite_float(row[f"{mode}_full_da_star_mas"], f"blue_105 {sid} {mode}_full_da_star_mas"),
                _finite_float(row[f"{mode}_full_ddec_mas"], f"blue_105 {sid} {mode}_full_ddec_mas"),
                _finite_float(row[f"{mode}_full_plx_mas"], f"blue_105 {sid} {mode}_full_plx_mas"),
                _finite_float(row[f"{mode}_full_pmra_mas_yr"], f"blue_105 {sid} {mode}_full_pmra_mas_yr"),
                _finite_float(row[f"{mode}_full_pmdec_mas_yr"], f"blue_105 {sid} {mode}_full_pmdec_mas_yr"),
                _finite_float(row[f"{mode}_full_ti_a_mas"], f"blue_105 {sid} {mode}_full_ti_a_mas"),
                _finite_float(row[f"{mode}_full_ti_b_mas"], f"blue_105 {sid} {mode}_full_ti_b_mas"),
                _finite_float(row[f"{mode}_full_ti_f_mas"], f"blue_105 {sid} {mode}_full_ti_f_mas"),
                _finite_float(row[f"{mode}_full_ti_g_mas"], f"blue_105 {sid} {mode}_full_ti_g_mas"),
                _finite_float(row[f"{mode}_full_P_d"], f"blue_105 {sid} {mode}_full_P_d"),
                _finite_float(row[f"{mode}_full_e"], f"blue_105 {sid} {mode}_full_e"),
                _finite_float(row[f"{mode}_full_tp_d"], f"blue_105 {sid} {mode}_full_tp_d"),
            ], dtype=float)
            th = np.asarray(covz[f"{mode}_theta12"][idx], dtype=float)
            _check(bool(np.all(np.isfinite(th))), f"blue_105 {sid} {mode}_theta12 contains non-finite values")
            non_plx = [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            _check(bool(np.allclose(th_csv[non_plx], th[non_plx], rtol=0.0, atol=1e-12)), f"blue_105 {mode} theta12 mismatch for {sid}")
            _check(abs(th_csv[2] - th[2]) < 1e-6, f"blue_105 {mode} parallax mismatch for {sid}")

            y_pred, _ = rf127.model_12p(th, t_orb, sn, cs, pf)
            resid = y - a_vec - y_pred
            chi2 = float(np.sum((resid / err) ** 2))
            pub_chi2 = _finite_float(row[f"{mode}_full_chi2"], f"blue_105 {sid} {mode}_full_chi2")
            npz_chi2 = _finite_float(covz[f"{mode}_chi2"][idx], f"blue_105 {sid} npz {mode}_chi2")
            max_chi_diff = _safe_max_diff(max_chi_diff, abs(chi2 - pub_chi2), f"blue_105 {sid} {mode} chi2")
            max_chi_diff = _safe_max_diff(max_chi_diff, abs(chi2 - npz_chi2), f"blue_105 {sid} npz {mode} chi2")

            gof_v = wilson_hilferty(chi2, dof)
            rms_v = float(np.sqrt(np.mean(resid ** 2)))
            max_derived_diff = _safe_max_diff(max_derived_diff, abs(gof_v - _finite_float(row[f"{mode}_full_gof"], f"blue_105 {sid} {mode}_full_gof")), f"blue_105 {sid} {mode}_full_gof")
            max_derived_diff = _safe_max_diff(max_derived_diff, abs(rms_v - _finite_float(row[f"{mode}_full_rms_mas"], f"blue_105 {sid} {mode}_full_rms_mas")), f"blue_105 {sid} {mode}_full_rms_mas")
            recomp_gof[mode] = gof_v

            Jw = rf127.jacobian_12p(th, t_orb, sn, cs, pf, err)
            cov = np.linalg.inv(Jw.T @ Jw)
            cov = 0.5 * (cov + cov.T)
            ref_cov = np.asarray(covz[f"{mode}_cov_formal"][idx], dtype=float)
            _check(bool(np.all(np.isfinite(ref_cov))), f"blue_105 {sid} {mode}_cov_formal contains non-finite values")
            _check(bool(np.all(np.diag(ref_cov) > 0.0)), f"blue_105 {sid} {mode}_cov_formal non-positive diagonal")
            cov_scale = np.sqrt(np.outer(np.diag(ref_cov), np.diag(ref_cov)))
            max_cov_rel = _safe_max_diff(
                max_cov_rel,
                float(np.max(np.abs(cov - ref_cov) / np.maximum(cov_scale, 1e-30))),
                f"blue_105 {sid} {mode} cov12",
            )

            se = np.sqrt(np.diag(cov))
            pub_fse = np.array([_finite_float(row[f"{mode}_full_formal_se_{p}"], f"blue_105 {sid} {mode}_full_formal_se_{p}") for p in PARAM_NAMES_12], dtype=float)
            max_se_rel = _safe_max_diff(
                max_se_rel,
                float(np.max(np.abs(se - pub_fse) / np.maximum(pub_fse, 1e-30))),
                f"blue_105 {sid} {mode} formal_se",
            )

            a0, se_a0, inc_d, _, om_d, Om_d = ti_to_campbell_and_se(th[5], th[6], th[7], th[8], cov[5:9, 5:9])
            jit = _finite_float(row[f"{mode}_full_jit_mas"], f"blue_105 {sid} {mode}_full_jit_mas")
            npz_jit = _finite_float(covz[f"{mode}_jit_mas"][idx], f"blue_105 {sid} npz {mode}_jit_mas")
            _check(abs(jit - npz_jit) < 1e-12, f"blue_105 npz {mode} jitter mismatch for {sid}")
            rsc = math.sqrt(max(1.0, chi2 / dof))
            pub_rsc = _finite_float(row[f"{mode}_full_rescaled_scale"], f"blue_105 {sid} {mode}_full_rescaled_scale")
            npz_rsc = _finite_float(covz[f"{mode}_rescaled_scale"][idx], f"blue_105 {sid} npz {mode}_rescaled_scale")
            _check(abs(rsc - pub_rsc) < 1e-12, f"blue_105 {mode} rescaled_scale mismatch for {sid}")
            _check(abs(rsc - npz_rsc) < 1e-12, f"blue_105 npz {mode} rescaled_scale mismatch for {sid}")
            Jw_j = rf127.jacobian_12p(th, t_orb, sn, cs, pf, np.hypot(err, jit))
            cov_j = np.linalg.inv(Jw_j.T @ Jw_j)
            cov_j = 0.5 * (cov_j + cov_j.T)
            se_j = np.sqrt(np.diag(cov_j))
            _, se_a0_j, _, se_inc_j, _, _ = ti_to_campbell_and_se(th[5], th[6], th[7], th[8], cov_j[5:9, 5:9])

            for diff_val, lbl in (
                (abs(a0 - _finite_float(row[f"{mode}_full_a0_mas"], f"blue_105 {sid} {mode}_full_a0_mas")) / max(a0, 1e-30), "a0"),
                (abs(se_a0 - _finite_float(row[f"{mode}_full_formal_se_a0_mas"], f"blue_105 {sid} {mode}_full_formal_se_a0_mas")) / max(se_a0, 1e-30), "formal_se_a0"),
                (abs(se_a0_j - _finite_float(row[f"{mode}_full_se_a0_mas"], f"blue_105 {sid} {mode}_full_se_a0_mas")) / max(se_a0_j, 1e-30), "se_a0"),
                (abs(se_j[2] - _finite_float(row[f"{mode}_full_se_plx_mas"], f"blue_105 {sid} {mode}_full_se_plx_mas")) / max(se_j[2], 1e-30), "se_plx"),
                (abs(se_j[3] - _finite_float(row[f"{mode}_full_se_pmra_mas_yr"], f"blue_105 {sid} {mode}_full_se_pmra_mas_yr")) / max(se_j[3], 1e-30), "se_pmra"),
                (abs(se_j[4] - _finite_float(row[f"{mode}_full_se_pmdec_mas_yr"], f"blue_105 {sid} {mode}_full_se_pmdec_mas_yr")) / max(se_j[4], 1e-30), "se_pmdec"),
                (abs(se_j[9] - _finite_float(row[f"{mode}_full_se_p_d"], f"blue_105 {sid} {mode}_full_se_p_d")) / max(se_j[9], 1e-30), "se_p"),
                (abs(se_j[10] - _finite_float(row[f"{mode}_full_se_e"], f"blue_105 {sid} {mode}_full_se_e")) / max(se_j[10], 1e-30), "se_e"),
                (abs(se_inc_j - _finite_float(row[f"{mode}_full_se_inc_deg"], f"blue_105 {sid} {mode}_full_se_inc_deg")) / max(se_inc_j, 1e-30), "se_inc"),
            ):
                max_se_rel = _safe_max_diff(max_se_rel, diff_val, f"blue_105 {sid} {mode} {lbl}")
            sig_v = a0 / se_a0_j
            pub_sig = _finite_float(row[f"{mode}_full_sig"], f"blue_105 {sid} {mode}_full_sig")
            max_sig_diff = _safe_max_diff(max_sig_diff, abs(sig_v - pub_sig), f"blue_105 {sid} {mode} sig")
            expected_gate = (gof_v < 4.0) and (sig_v > 10.0)
            pub_gate_str = row[f"{mode}_full_dual_gate"]
            _check(pub_gate_str in ("True", "False"), f"blue_105 {sid} invalid {mode}_full_dual_gate={pub_gate_str!r}")
            _check(
                (pub_gate_str == "True") == expected_gate,
                f"blue_105 {sid} {mode}_full_dual_gate={pub_gate_str} disagrees with gof={gof_v:.4f}, sig={sig_v:.4f}",
            )
            _check(abs(inc_d - _finite_float(row[f"{mode}_full_inc_deg"], f"blue_105 {sid} {mode}_full_inc_deg")) < 1e-9, f"blue_105 {mode} inc mismatch for {sid}")
            _check(abs(om_d - _finite_float(row[f"{mode}_full_arg_periastron_deg"], f"blue_105 {sid} {mode}_full_arg_periastron_deg")) < 1e-9, f"blue_105 {mode} omega mismatch for {sid}")
            _check(abs(Om_d - _finite_float(row[f"{mode}_full_pos_ascending_node_deg"], f"blue_105 {sid} {mode}_full_pos_ascending_node_deg")) < 1e-9, f"blue_105 {mode} Omega mismatch for {sid}")

        max_derived_diff = _safe_max_diff(
            max_derived_diff,
            abs((recomp_gof["raw"] - recomp_gof["new"]) - _finite_float(row["new_vs_raw_full_dgof"], f"blue_105 {sid} new_vs_raw_full_dgof")),
            f"blue_105 {sid} new_vs_raw_full_dgof",
        )

    _check(max_tp_rms_diff < 1e-10, f"blue_105 template rms diff: {max_tp_rms_diff} uas")
    _check(max_chi_diff < 1e-4, f"blue_105 chi2 mismatch: {max_chi_diff}")
    _check(max_cov_rel < 1e-9, f"blue_105 cov12 mismatch: {max_cov_rel}")
    _check(max_se_rel < 1e-6, f"blue_105 se/Campbell mismatch: {max_se_rel}")
    _check(max_sig_diff < 1e-4, f"blue_105 sig mismatch: {max_sig_diff}")
    _check(max_derived_diff < 1e-4, f"blue_105 derived column mismatch: {max_derived_diff}")

    ind = [r for r in rows if r["in_default_domain"] == "True"]
    _check(len(ind) == 91, f"blue_105 expected 91 in-domain sources, got {len(ind)}")
    ub = [r for r in ind if r["nu_band"] == "ultrablue_1p85_1p89"]
    alpha_all = np.median([_finite_float(r["alpha_new_1p"], f"blue_105 {r['source_id']} alpha_new_1p") for r in ind])
    alpha_ub = np.median([_finite_float(r["alpha_new_1p"], f"blue_105 {r['source_id']} alpha_new_1p") for r in ub])
    gof_r = np.array([float(r["raw_full_gof"]) for r in ind])
    gof_n = np.array([float(r["new_full_gof"]) for r in ind])
    j_r = np.array([r["raw_full_dual_gate"] == "True" for r in ind])
    j_n = np.array([r["new_full_dual_gate"] == "True" for r in ind])
    n_rows = len(rows)

    print(f"=== VERIFY PASSED: blue_105 ({n_rows}/{EXPECTED_COUNTS['blue105']} post-hoc blue binaries, {2 * n_rows} 12p orbits & covariances) ===")
    print(f"  max |template rms diff|  = {max_tp_rms_diff:.2e} uas, max |chi2 diff| = {max_chi_diff:.2e}")
    print(f"  max |cov12 scaled rel|   = {max_cov_rel:.2e}, max |sig diff|  = {max_sig_diff:.2e}")
    print(
        f"  In-domain {len(ind)}: median alpha_new={alpha_all:.3f} (ultrablue N={len(ub)}: {alpha_ub:.3f}), "
        f"{int((gof_n < gof_r).sum())}/{len(ind)} improved, median gof {np.median(gof_r):.2f} -> {np.median(gof_n):.2f}, "
        f"joint cut {int(j_r.sum())}/{len(ind)} -> {int(j_n.sum())}/{len(ind)}"
    )
    return rows


def verify_section_4_5_scaling(red_rows: list[dict[str, str]], blue_rows: list[dict[str, str]]) -> None:
    r42 = [r for r in red_rows if r["in_domain_42"] == "True"]
    b91 = [r for r in blue_rows if r["in_default_domain"] == "True"]
    _check(len(r42) == 42 and len(b91) == 91, f"Section 4.5 expected 42 red + 91 blue, got {len(r42)} + {len(b91)}")

    a0_r = np.array([float(r["raw_a0_mas"]) * 1000.0 for r in r42])
    a0_b = np.array([float(r["raw_full_a0_mas"]) * 1000.0 for r in b91])
    a0_all = np.concatenate([a0_r, a0_b])

    de_all = np.concatenate([
        np.array([abs(float(r["delta_e"])) for r in r42]),
        np.array([abs(float(r["new_full_e"]) - float(r["raw_full_e"])) for r in b91]),
    ])

    def _rel_df(a0_raw, plx_raw, p_raw, a0_new, plx_new, p_new):
        f_r = ((a0_raw / plx_raw) ** 3) / ((p_raw / 365.25) ** 2)
        f_n = ((a0_new / plx_new) ** 3) / ((p_new / 365.25) ** 2)
        return abs(f_n - f_r) / f_r

    df_all = np.concatenate([
        np.array([
            _rel_df(
                float(r["raw_a0_mas"]), float(r["raw_plx_mas"]), float(r["raw_p"]),
                float(r["new_a0_mas"]), float(r["new_plx_mas"]), float(r["new_p"]),
            )
            for r in r42
        ]),
        np.array([
            _rel_df(
                float(r["raw_full_a0_mas"]), float(r["raw_full_plx_mas"]), float(r["raw_full_P_d"]),
                float(r["new_full_a0_mas"]), float(r["new_full_plx_mas"]), float(r["new_full_P_d"]),
            )
            for r in b91
        ]),
    ])

    rms_red_cut = 100.0 * (
        1.0 - float(np.median([float(r["new_rms_mas"]) / float(r["raw_rms_mas"]) for r in r42]))
    )
    rms_blue_cut = 100.0 * (
        1.0 - float(np.median([float(r["new_full_rms_mas"]) / float(r["raw_full_rms_mas"]) for r in b91]))
    )
    se_red_cut = 100.0 * (
        1.0 - float(np.median([float(r["new_a0_err_mas"]) / float(r["raw_a0_err_mas"]) for r in r42]))
    )
    se_blue_cut = 100.0 * (
        1.0 - float(np.median([float(r["new_full_se_a0_mas"]) / float(r["raw_full_se_a0_mas"]) for r in b91]))
    )

    rho_e = _spearman_rho_numpy(a0_all, de_all)
    rho_f = _spearman_rho_numpy(a0_all, df_all)

    print(f"=== VERIFY PASSED: Section 4.5 Orbit-Precision & Amplitude-Scaling ({len(r42) + len(b91)} in-domain binaries) ===")
    print(
        f"  a0,raw medians: red={np.median(a0_r)/1000.0:.2f} mas, blue={np.median(a0_b):.0f} uas, "
        f"min={np.min(a0_all):.1f} uas"
    )
    print(
        f"  Residual rms tightening: red={rms_red_cut:.1f}%, blue={rms_blue_cut:.1f}% | "
        f"se(a0) tightening: red={se_red_cut:.1f}%, blue={se_blue_cut:.1f}%"
    )
    print(f"  Spearman rank correlations vs a0,raw: rho(|de|)={rho_e:.2f}, rho(|df_ph|/f_ph)={rho_f:.2f}")


# ---------------------------------------------------------------------------
# Independent Refit Mode (--mode refit)
# ---------------------------------------------------------------------------

def _select_rows(
    rows: list[dict[str, str]],
    source_ids: list[str] | None,
    limit: int | None,
    *,
    allow_missing: bool = False,
) -> list[dict[str, str]]:
    if limit is not None and limit <= 0:
        raise SystemExit(f"--limit must be a positive integer, got {limit}")
    sel = rows
    if source_ids:
        wanted = set(source_ids)
        sel = [r for r in sel if r["source_id"] in wanted]
        if not allow_missing:
            missing = wanted - {r["source_id"] for r in sel}
            if missing:
                raise SystemExit(f"Requested source_id(s) not found in cohort: {sorted(missing)}")
    elif limit is not None:
        sel = sel[:limit]
    return sel


def refit_blue_31(source_ids: list[str] | None, limit: int | None, *, allow_missing: bool = False) -> set[str]:
    with (TABLES_DIR / "blue_31_holdout_results.csv").open("r", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))
    rows = _select_rows(all_rows, source_ids, limit, allow_missing=allow_missing)
    if not rows:
        return set()
    ep_by_sid = _read_grouped_epochs(REPRO_DIR / "blue_31_holdout_epochs.csv")
    blue_corr = BlueChromaticityCorrector()
    print(f"Running independent 5p/6p + 5-fold temporal-group CV refit on {len(rows)}/{len(all_rows)} blue_31 star(s)...")
    for row in rows:
        sid = row["source_id"]
        sc = _score_blue_31_star(ep_by_sid[sid], row, blue_corr)
        print(
            f"  {sid}: raw_gof={sc['raw_full_gof']:.3f} -> new_gof={sc['new_full_gof']:.3f}, "
            f"CV dchi2(raw-new)={sc['raw_cv_chi2'] - sc['new_cv_chi2']:+.2f} "
            f"(pub={float(row['new_vs_raw_cv_dchi2_sum']):+.2f}), "
            f"dchi2(static-new)={sc['static_cv_chi2'] - sc['new_cv_chi2']:+.2f} "
            f"(pub={float(row['new_vs_static_cv_dchi2_sum']):+.2f})"
        )
    return {r["source_id"] for r in rows}


def refit_red_104(source_ids: list[str] | None, limit: int | None, *, allow_missing: bool = False) -> set[str]:
    with (TABLES_DIR / "red_104_official_refits.csv").open("r", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))
    rows = _select_rows(all_rows, source_ids, limit, allow_missing=allow_missing)
    if not rows:
        return set()
    ep_by_sid = _read_grouped_epochs(REPRO_DIR / "red_104_official_epochs.csv")
    print(f"Running independent unseeded 10-3000 d 12p refit on {len(rows)}/{len(all_rows)} red_104 binary(ies)...")
    for row in rows:
        sid = row["source_id"]
        erows = ep_by_sid[sid]
        t = np.array([float(r["t_bary_j2017p5_d"]) for r in erows], dtype=float)
        y = np.array([float(r["al_mas"]) for r in erows], dtype=float)
        err = np.array([float(r["sigma_al_masked_mas"]) for r in erows], dtype=float)
        adj = np.array([float(r["template_mas"]) for r in erows], dtype=float)
        psi = np.array([float(r["psi_rad"]) for r in erows], dtype=float)
        pf = np.array([float(r["parallax_factor_al"]) for r in erows], dtype=float)
        sn, cs = np.sin(psi), np.cos(psi)
        x5 = np.column_stack((sn, cs, pf, t * sn / 365.25, t * cs / 365.25))
        v = NS(n=len(y), t=t, sn=sn, cs=cs, pf=pf, x5=x5, cf=np.zeros_like(y), y=y, err=err)

        r_fit = rf127.fit_binary_unseeded(v, np.zeros_like(y), static=False)
        n_fit = rf127.fit_binary_unseeded(v, adj, static=False)
        dof = len(y) - 12
        print(
            f"  {sid} (in_domain={row['in_domain_42']}): "
            f"raw_gof={wilson_hilferty(r_fit.chi, dof):.2f} (pub={float(row['raw_gof']):.2f}) -> "
            f"new_gof={wilson_hilferty(n_fit.chi, dof):.2f} (pub={float(row['new_gof']):.2f}), "
            f"P_new={n_fit.p:.3f}d, e_new={n_fit.e:.4f}, a0_new={n_fit.a0:.4f}mas"
        )
    return {r["source_id"] for r in rows}


def _solve_jitter_brent(resid: np.ndarray, err: np.ndarray, dof: int) -> float:
    from scipy.optimize import brentq

    if dof <= 0 or len(resid) == 0:
        return 0.0
    goal = dof * (1.0 - 2.0 / (9.0 * dof)) ** 3
    r2 = np.asarray(resid, dtype=float) ** 2
    e2 = np.asarray(err, dtype=float) ** 2
    if float(np.sum(r2 / e2)) <= goal:
        return 0.0
    hi = float(np.sqrt(np.sum(r2) / goal)) + 1e-6
    while float(np.sum(r2 / (e2 + hi * hi))) > goal:
        hi *= 2.0
    return float(brentq(lambda j: float(np.sum(r2 / (e2 + j * j)) - goal), 0.0, hi, xtol=1e-12))


def _fit_blue_105_vp_jitter(
    t: np.ndarray, P0: float, e0: float, x5: np.ndarray, sn: np.ndarray, cs: np.ndarray,
    y: np.ndarray, err: np.ndarray, adj: np.ndarray
) -> tuple[float, float, float, float, float]:
    """Iterative-jitter variable-projection 12p fit around catalog P0 (no fitted parameters seeded)."""
    from scipy.optimize import least_squares

    e_max = 0.995 if e0 >= 0.92 else 0.95
    e_c = min(max(e0, 0.0), e_max - 1e-4)
    r_c = e_c / math.sqrt(max(e_max * e_max - e_c * e_c, 1e-12))
    starts = [
        np.array([0.0, 0.0, 0.0]),
        *[np.array([r_c * math.cos(ph), r_c * math.sin(ph), 0.0]) for ph in np.linspace(0.0, TAU, 8, endpoint=False)],
    ]
    yy = y - adj
    dof = len(t) - 12

    def _design(q: np.ndarray) -> tuple[np.ndarray, float, float]:
        norm = math.sqrt(1.0 + float(q[0]) ** 2 + float(q[1]) ** 2)
        h, k = e_max * float(q[0]) / norm, e_max * float(q[1]) / norm
        p = P0 * math.exp(float(q[2]))
        u = rf127.solve_kepler_shifted(TAU * t / p, h, k)
        cu, su = np.cos(u), np.sin(u)
        e2 = h * h + k * k
        d = (h * su + k * cu) / (1.0 + math.sqrt(max(1.0 - e2, 1e-15)))
        xo, yo = cu - h - k * d, su + k - h * d
        return np.column_stack((x5, xo * cs, yo * cs, xo * sn, yo * sn)), p, math.sqrt(e2)

    def _solve_at_jitter(q_init: np.ndarray, j_in: float, tol: float = 1e-11):
        sig = np.hypot(err, j_in)
        lo, hi = [-np.inf, -np.inf, math.log(0.7)], [np.inf, np.inf, math.log(1.3)]

        def _res(q: np.ndarray) -> np.ndarray:
            X, _, _ = _design(q)
            a = np.linalg.lstsq(X / sig[:, None], yy / sig, rcond=None)[0]
            return (yy - X @ a) / sig

        z = least_squares(_res, q_init, bounds=(lo, hi), xtol=tol, ftol=tol, gtol=tol, max_nfev=500)
        X, p_v, e_v = _design(z.x)
        a = np.linalg.lstsq(X / sig[:, None], yy / sig, rcond=None)[0]
        resid = yy - X @ a
        _, sv, _ = np.linalg.svd(a[5:9].reshape(2, 2))
        return z.x, resid, float(np.sum((resid / err) ** 2)), p_v, e_v, float(sv[0])

    best = None
    for q_st in starts:
        cand = _solve_at_jitter(q_st, 0.0, tol=1e-9)
        if best is None or cand[2] < best[2]:
            best = cand
    q_cur, resid, chi2, p_v, e_v, a0_v = best
    j_cur = 0.0
    for _ in range(15):
        j_next = _solve_jitter_brent(resid, err, dof)
        if abs(j_next - j_cur) < 2e-8:
            break
        j_cur = j_next
        q_cur, resid, chi2, p_v, e_v, a0_v = _solve_at_jitter(q_cur, j_cur, tol=1e-11)
    return chi2, wilson_hilferty(chi2, dof), p_v, e_v, a0_v


def refit_blue_105(source_ids: list[str] | None, limit: int | None, *, allow_missing: bool = False) -> set[str]:
    with (TABLES_DIR / "blue_105_binaries_posthoc.csv").open("r", encoding="utf-8", newline="") as f:
        all_rows = list(csv.DictReader(f))
    rows = _select_rows(all_rows, source_ids, limit, allow_missing=allow_missing)
    if not rows:
        return set()
    ep_by_sid = _read_grouped_epochs(REPRO_DIR / "blue_105_official_epochs.csv")
    blue_corr = BlueChromaticityCorrector()
    print(f"Running independent iterative-jitter 12p refit on {len(rows)}/{len(all_rows)} blue_105 binary(ies)...")
    for row in rows:
        sid = row["source_id"]
        erows = ep_by_sid[sid]
        tids = np.array([int(r["transit_id"]) for r in erows], dtype=np.int64)
        obs_tcb = np.array([int(r["obs_time_tcb"]) for r in erows], dtype=np.int64)
        t = np.array([float(r["t_bary_j2017p5_d"]) for r in erows], dtype=float)
        y = np.array([float(r["al_mas"]) for r in erows], dtype=float)
        err = np.array([float(r["sigma_al_masked_mas"]) for r in erows], dtype=float)
        psi = np.array([float(r["psi_rad"]) for r in erows], dtype=float)
        pf = np.array([float(r["parallax_factor_al"]) for r in erows], dtype=float)
        nu = np.array([float(r["nu_eff"]) for r in erows], dtype=float)

        cres = blue_corr.correct(
            al_mas=y,
            transit_id=tids,
            obs_time_tcb=obs_tcb,
            nu_eff_used_in_astrometry=nu,
            g_mag=float(row["phot_g_mean_mag"]),
            bp_rp=float(row["bp_rp"]),
            ipd_frac_multi_peak=int(round(float(row["ipd_gs"]))),
            is_binary=True,
        )
        sn, cs = np.sin(psi), np.cos(psi)
        x5 = np.column_stack((sn, cs, pf, sn * (t / 365.25), cs * (t / 365.25)))
        P0, e0 = float(row["P_cat"]), float(row["e_cat"])

        _, gof_r, _, _, _ = _fit_blue_105_vp_jitter(t, P0, e0, x5, sn, cs, y, err, np.zeros_like(y))
        _, gof_n, p_n, e_n, a0_n = _fit_blue_105_vp_jitter(t, P0, e0, x5, sn, cs, y, err, cres.template_mas)
        print(
            f"  {sid} (in_domain={row['in_default_domain']}): "
            f"raw_gof={gof_r:.2f} (pub={float(row['raw_full_gof']):.2f}) -> "
            f"new_gof={gof_n:.2f} (pub={float(row['new_full_gof']):.2f}), "
            f"P_new={p_n:.3f}d, e_new={e_n:.4f}, a0_new={a0_n:.4f}mas"
        )
    return {r["source_id"] for r in rows}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("verify", "refit"), default="verify")
    ap.add_argument("--cohort", choices=("all", "red127", "blue31", "red104", "blue105"), default="all")
    ap.add_argument("--source-id", action="append", default=None, help="Restrict refit to specific source_id(s)")
    ap.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Restrict refit to first N sources per cohort (must be >= 1; omit to refit all sources)",
    )
    args = ap.parse_args()
    if args.limit is not None and args.limit <= 0:
        ap.error("--limit must be a positive integer")

    if args.mode == "verify":
        n_verified = 0
        if args.cohort in ("all", "red127"):
            n_verified += verify_red_127()
        if args.cohort in ("all", "blue31"):
            n_verified += verify_blue_31()
        red_rows = verify_red_104() if args.cohort in ("all", "red104") else []
        blue_rows = verify_blue_105() if args.cohort in ("all", "blue105") else []
        n_verified += len(red_rows) + len(blue_rows)
        if args.cohort == "all":
            expected_total = sum(EXPECTED_COUNTS.values())
            _check(n_verified == expected_total, f"Total verified sources {n_verified} != {expected_total}")
            verify_section_4_5_scaling(red_rows, blue_rows)
            print(
                f"\nALL 4 VALIDATION COHORTS ({n_verified}/{expected_total} SOURCES, "
                f"{2 * n_verified}/{2 * expected_total} SOLUTIONS & COVARIANCES) VERIFIED."
            )
        return

    cross_cohort_ids = (args.cohort == "all") and bool(args.source_id)
    matched_ids: set[str] = set()

    if args.cohort in ("all", "red127"):
        with (TABLES_DIR / "red_127_blind_results.csv").open("r", encoding="utf-8", newline="") as f:
            all_r127 = list(csv.DictReader(f))
        r127 = _select_rows(all_r127, args.source_id, args.limit, allow_missing=cross_cohort_ids)
        if r127:
            print(f"Selected {len(r127)}/{len(all_r127)} red_127 source(s) for independent refit.")
            rf127.run_refit(
                r127,
                _read_grouped_epochs(REPRO_DIR / "red_127_blind_epochs.csv"),
                _read_grouped_epochs(REPRO_DIR / "red_127_blind_rvs_epochs.csv"),
                MDwarfChromaticityCorrector(),
            )
            matched_ids.update(r["source_id"] for r in r127)
    if args.cohort in ("all", "blue31"):
        matched_ids.update(refit_blue_31(args.source_id, args.limit, allow_missing=cross_cohort_ids))
    if args.cohort in ("all", "red104"):
        matched_ids.update(refit_red_104(args.source_id, args.limit, allow_missing=cross_cohort_ids))
    if args.cohort in ("all", "blue105"):
        matched_ids.update(refit_blue_105(args.source_id, args.limit, allow_missing=cross_cohort_ids))

    if cross_cohort_ids:
        missing = set(args.source_id or []) - matched_ids
        if missing:
            raise SystemExit(f"Requested source_id(s) not found in any cohort: {sorted(missing)}")


if __name__ == "__main__":
    main()
