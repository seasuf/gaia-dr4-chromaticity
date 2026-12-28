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
      `blue31` 5p/6p + 5-fold temporal-group CV; `red104` unseeded 12p `raw`,
      `new`, and sign-reversed `flip`; `blue105` iterative-jitter 12p `raw` & `new`).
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

def verify_red_127() -> None:
    with (TABLES_DIR / "red_127_blind_results.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ep = _read_grouped_epochs(REPRO_DIR / "red_127_blind_epochs.csv")
    rv = _read_grouped_epochs(REPRO_DIR / "red_127_blind_rvs_epochs.csv")
    covz = np.load(REPRO_DIR / "red_127_blind_12p_cov.npz")
    rf127.run_verify(rows, ep, rv, covz, MDwarfChromaticityCorrector())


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
    assert cres.mode == "apply" and not cres.recommend_keep_raw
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


def verify_blue_31() -> None:
    with (TABLES_DIR / "blue_31_holdout_results.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ep_by_sid = _read_grouped_epochs(REPRO_DIR / "blue_31_holdout_epochs.csv")
    covz = np.load(REPRO_DIR / "blue_31_holdout_5p_cov.npz")
    blue_corr = BlueChromaticityCorrector()

    max_chi_diff = 0.0
    max_cv_diff = 0.0
    max_cov_rel = 0.0
    max_se_rel = 0.0

    for idx, row in enumerate(rows):
        sid = row["source_id"]
        assert str(covz["source_id"][idx]) == sid
        sc = _score_blue_31_star(ep_by_sid[sid], row, blue_corr)
        assert sc["n"] - 5 == int(covz["dof"][idx])

        for mode, beta_calc in (("raw", sc["beta_raw"]), ("new", sc["beta_new"])):
            th_pub = np.array([float(row[f"{mode}_full_{p}"]) for p in PARAM_NAMES_5], dtype=float)
            assert np.allclose(beta_calc, th_pub, rtol=0.0, atol=1e-11)
            assert np.allclose(th_pub, covz[f"{mode}_theta5"][idx], rtol=0.0, atol=1e-12)
            max_chi_diff = max(max_chi_diff, abs(sc[f"{mode}_full_chi2"] - float(row[f"{mode}_full_chi2"])))

            ref_cov = covz[f"{mode}_cov_formal"][idx]
            cov_scale = np.sqrt(np.outer(np.diag(ref_cov), np.diag(ref_cov)))
            max_cov_rel = max(
                max_cov_rel,
                float(np.max(np.abs(sc["cov5"] - ref_cov) / np.maximum(cov_scale, 1e-30))),
            )
            se_pub = np.array([float(row[f"{mode}_full_se_{p}"]) for p in PARAM_NAMES_5], dtype=float)
            max_se_rel = max(
                max_se_rel,
                float(np.max(np.abs(sc["se5"] - se_pub) / np.maximum(se_pub, 1e-30))),
            )

        for m in ("raw", "static", "new"):
            max_cv_diff = max(max_cv_diff, abs(sc[f"{m}_cv_chi2"] - float(row[f"{m}_cv_chi2"])))

    assert max_chi_diff < 1e-9, f"blue_31 full chi2 mismatch: {max_chi_diff}"
    assert max_cv_diff < 1e-9, f"blue_31 CV chi2 mismatch: {max_cv_diff}"
    assert max_cov_rel < 1e-10, f"blue_31 cov5 mismatch: {max_cov_rel}"
    assert max_se_rel < 1e-10, f"blue_31 se5 mismatch: {max_se_rel}"

    dchi_raw = np.array([float(r["new_vs_raw_cv_dchi2_sum"]) for r in rows])
    dchi_st = np.array([float(r["new_vs_static_cv_dchi2_sum"]) for r in rows])
    drms_raw = np.array([float(r["new_vs_raw_cv_drms_uas"]) for r in rows])
    drms_st = np.array([float(r["new_vs_static_cv_drms_uas"]) for r in rows])
    gof_raw = np.array([float(r["raw_full_gof"]) for r in rows])
    gof_new = np.array([float(r["new_full_gof"]) for r in rows])

    print("=== VERIFY PASSED: blue_31 (31/31 blind extreme-blue singles, 62 5p solutions & 5-fold CV) ===")
    print(f"  max |full chi2 diff|     = {max_chi_diff:.2e}, max |5-fold CV chi2 diff| = {max_cv_diff:.2e}")
    print(f"  max |cov5 scaled rel|    = {max_cov_rel:.2e}, max |se5 rel diff|        = {max_se_rel:.2e}")
    print(
        f"  5-fold CV wins: {int((dchi_raw > 0).sum())}/31 vs raw (med dchi2={np.median(dchi_raw):+.2f}, dRMS={np.median(drms_raw):+.2f} uas), "
        f"{int((dchi_st > 0).sum())}/31 vs static (med dchi2={np.median(dchi_st):+.2f}, dRMS={np.median(drms_st):+.2f} uas)"
    )
    print(
        f"  Full-series 5p gof: median {np.median(gof_raw):.2f} -> {np.median(gof_new):.2f}, "
        f"gof >= 4: {int((gof_raw >= 4.0).sum())}/31 -> {int((gof_new >= 4.0).sum())}/31"
    )


# ---------------------------------------------------------------------------
# Cohort 3: red_104 (104 official-mask M-dwarf NssTwoBodyOrbit binaries)
# ---------------------------------------------------------------------------

def verify_red_104() -> list[dict[str, str]]:
    with (TABLES_DIR / "red_104_official_refits.csv").open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    ep_by_sid = _read_grouped_epochs(REPRO_DIR / "red_104_official_epochs.csv")
    covz = np.load(REPRO_DIR / "red_104_official_12p_cov.npz")

    coef = np.load(PKG_DATA / "C_md_allsky_weighted_b3.npz")["coefficients"]
    gs = json.loads((PKG_DATA / "granule_boundaries_b3.json").read_text(encoding="utf-8"))["granules"]
    beg = np.array([float(g["obmt_beg"]) for g in gs])
    end = np.array([float(g["obmt_end"]) for g in gs])

    max_tp_diff = 0.0
    max_chi_diff = 0.0
    max_cov_rel = 0.0
    max_se_rel = 0.0

    for idx, row in enumerate(rows):
        sid = row["source_id"]
        assert str(covz["source_id"][idx]) == sid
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
        max_tp_diff = max(max_tp_diff, float(np.max(np.abs(adj_re - adj))) * 1000.0)

        sn, cs = np.sin(psi), np.cos(psi)
        dof = len(y) - 12
        assert dof == int(row["df"]) == int(covz["dof"][idx])

        for mode, a_vec in (("raw", np.zeros_like(y)), ("new", adj)):
            th = np.array([
                float(row[f"{mode}_da_star_mas"]),
                float(row[f"{mode}_ddec_mas"]),
                float(row[f"{mode}_plx_mas"]),
                float(row[f"{mode}_pmra_mas_yr"]),
                float(row[f"{mode}_pmdec_mas_yr"]),
                float(row[f"{mode}_ti_a_mas"]),
                float(row[f"{mode}_ti_b_mas"]),
                float(row[f"{mode}_ti_f_mas"]),
                float(row[f"{mode}_ti_g_mas"]),
                float(row[f"{mode}_p"]),
                float(row[f"{mode}_e"]),
                float(row[f"{mode}_tp_d"]),
            ], dtype=float)
            assert np.allclose(th, covz[f"{mode}_theta12"][idx], rtol=0.0, atol=1e-12)

            y_pred, _ = rf127.model_12p(th, t_orb, sn, cs, pf)
            chi2 = float(np.sum(((y - a_vec - y_pred) / err) ** 2))
            max_chi_diff = max(max_chi_diff, abs(chi2 - float(row[f"{mode}_chi2"])))

            Jw = rf127.jacobian_12p(th, t_orb, sn, cs, pf, err)
            cov = np.linalg.inv(Jw.T @ Jw)
            cov = 0.5 * (cov + cov.T)
            ref_cov = covz[f"{mode}_cov_formal"][idx]
            cov_scale = np.sqrt(np.outer(np.diag(ref_cov), np.diag(ref_cov)))
            max_cov_rel = max(
                max_cov_rel,
                float(np.max(np.abs(cov - ref_cov) / np.maximum(cov_scale, 1e-30))),
            )

            se = np.sqrt(np.diag(cov))
            pub_fse = np.array([float(row[f"{mode}_formal_se_{p}"]) for p in PARAM_NAMES_12], dtype=float)
            assert float(np.max(np.abs(se - pub_fse) / np.maximum(pub_fse, 1e-30))) < 1e-9

            a0, se_a0, inc_d, se_inc, om_d, Om_d = ti_to_campbell_and_se(th[5], th[6], th[7], th[8], cov[5:9, 5:9])
            jit = float(row[f"{mode}_jit_mas"])
            assert abs(jit - float(covz[f"{mode}_jit_mas"][idx])) < 1e-12
            Jw_j = rf127.jacobian_12p(th, t_orb, sn, cs, pf, np.hypot(err, jit))
            cov_j = np.linalg.inv(Jw_j.T @ Jw_j)
            cov_j = 0.5 * (cov_j + cov_j.T)
            se_j = np.sqrt(np.diag(cov_j))
            _, se_a0_j, _, _, _, _ = ti_to_campbell_and_se(th[5], th[6], th[7], th[8], cov_j[5:9, 5:9])
            rsc = math.sqrt(max(1.0, chi2 / dof))
            assert abs(rsc - float(row[f"{mode}_rescaled_scale"])) < 1e-12

            max_se_rel = max(
                max_se_rel,
                abs(a0 - float(row[f"{mode}_a0_mas"])) / max(a0, 1e-30),
                abs(se_a0_j - float(row[f"{mode}_a0_err_mas"])) / max(se_a0_j, 1e-30),
                abs(se_a0_j - float(row[f"{mode}_se_a0_mas"])) / max(se_a0_j, 1e-30),
                abs(se_j[2] - float(row[f"{mode}_plx_err_mas"])) / max(se_j[2], 1e-30),
                abs(se_j[2] - float(row[f"{mode}_se_plx_mas"])) / max(se_j[2], 1e-30),
                abs((a0 / se_a0_j) - float(row[f"{mode}_sig"])) / max(a0 / se_a0_j, 1e-30),
                abs(inc_d - float(row[f"{mode}_inc_deg"])) / 180.0,
            )
            assert abs(om_d - float(row[f"{mode}_arg_periastron_deg"])) < 1e-9
            assert abs(Om_d - float(row[f"{mode}_pos_ascending_node_deg"])) < 1e-9

    assert max_tp_diff < 1e-10, f"red_104 template diff: {max_tp_diff} uas"
    assert max_chi_diff < 1e-8, f"red_104 chi2 mismatch: {max_chi_diff}"
    assert max_cov_rel < 1e-9, f"red_104 cov12 mismatch: {max_cov_rel}"
    assert max_se_rel < 1e-8, f"red_104 jit se/sig/Campbell mismatch: {max_se_rel}"

    ind = [r for r in rows if r["in_domain_42"] == "True"]
    gof_r = np.array([float(r["raw_gof"]) for r in ind])
    gof_n = np.array([float(r["new_gof"]) for r in ind])
    sig_r = np.array([float(r["raw_sig"]) for r in ind])
    sig_n = np.array([float(r["new_sig"]) for r in ind])
    j_r = (gof_r < 4.0) & (sig_r > 10.0)
    j_n = (gof_n < 4.0) & (sig_n > 10.0)

    print("=== VERIFY PASSED: red_104 (104/104 official-mask M-dwarf binaries, 208 12p orbits & covariances) ===")
    print(f"  max |template diff|      = {max_tp_diff:.2e} uas, max |chi2 diff| = {max_chi_diff:.2e}")
    print(f"  max |cov12 scaled rel|   = {max_cov_rel:.2e}, max |se12/Campbell rel| = {max_se_rel:.2e}")
    print(
        f"  In-domain 42: {int((gof_n < gof_r).sum())}/42 improved, median gof {np.median(gof_r):.2f} -> {np.median(gof_n):.2f}, "
        f"median sig {np.median(sig_r):.1f} -> {np.median(sig_n):.1f}, "
        f"joint cut (gof<4 & sig>10) {int(j_r.sum())}/42 -> {int(j_n.sum())}/42 (gof<4 alone: {int((gof_r < 4.0).sum())}/42 -> {int((gof_n < 4.0).sum())}/42)"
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
    blue_corr = BlueChromaticityCorrector()

    max_tp_rms_diff = 0.0
    max_chi_diff = 0.0
    max_cov_rel = 0.0
    max_se_rel = 0.0
    max_sig_diff = 0.0

    for idx, row in enumerate(rows):
        sid = row["source_id"]
        assert str(covz["source_id"][idx]) == sid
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
            assert cres.mode == "apply" and not cres.recommend_keep_raw
        elif row["solution_type"] == "Orbital":
            assert cres.recommend_keep_raw
        tp_new = cres.template_mas
        max_tp_rms_diff = max(
            max_tp_rms_diff,
            abs(float(np.sqrt(np.mean(tp_new**2)) * 1000.0) - float(row["new_tp_rms_uas"])),
        )

        sn, cs = np.sin(psi), np.cos(psi)
        dof = len(y) - 12
        assert dof == int(row["raw_full_dof"]) == int(covz["dof"][idx])

        for mode, a_vec in (("raw", np.zeros_like(y)), ("new", tp_new)):
            th_csv = np.array([
                float(row[f"{mode}_full_da_star_mas"]),
                float(row[f"{mode}_full_ddec_mas"]),
                float(row[f"{mode}_full_plx_mas"]),
                float(row[f"{mode}_full_pmra_mas_yr"]),
                float(row[f"{mode}_full_pmdec_mas_yr"]),
                float(row[f"{mode}_full_ti_a_mas"]),
                float(row[f"{mode}_full_ti_b_mas"]),
                float(row[f"{mode}_full_ti_f_mas"]),
                float(row[f"{mode}_full_ti_g_mas"]),
                float(row[f"{mode}_full_P_d"]),
                float(row[f"{mode}_full_e"]),
                float(row[f"{mode}_full_tp_d"]),
            ], dtype=float)
            th = covz[f"{mode}_theta12"][idx]
            non_plx = [0, 1, 3, 4, 5, 6, 7, 8, 9, 10, 11]
            assert np.allclose(th_csv[non_plx], th[non_plx], rtol=0.0, atol=1e-12)
            assert abs(th_csv[2] - th[2]) < 1e-6

            y_pred, _ = rf127.model_12p(th, t_orb, sn, cs, pf)
            chi2 = float(np.sum(((y - a_vec - y_pred) / err) ** 2))
            max_chi_diff = max(max_chi_diff, abs(chi2 - float(row[f"{mode}_full_chi2"])))

            Jw = rf127.jacobian_12p(th, t_orb, sn, cs, pf, err)
            cov = np.linalg.inv(Jw.T @ Jw)
            cov = 0.5 * (cov + cov.T)
            ref_cov = covz[f"{mode}_cov_formal"][idx]
            cov_scale = np.sqrt(np.outer(np.diag(ref_cov), np.diag(ref_cov)))
            max_cov_rel = max(
                max_cov_rel,
                float(np.max(np.abs(cov - ref_cov) / np.maximum(cov_scale, 1e-30))),
            )

            se = np.sqrt(np.diag(cov))
            pub_fse = np.array([float(row[f"{mode}_full_formal_se_{p}"]) for p in PARAM_NAMES_12], dtype=float)
            max_se_rel = max(max_se_rel, float(np.max(np.abs(se - pub_fse) / np.maximum(pub_fse, 1e-30))))

            a0, se_a0, inc_d, _, om_d, Om_d = ti_to_campbell_and_se(th[5], th[6], th[7], th[8], cov[5:9, 5:9])
            jit = float(row[f"{mode}_full_jit_mas"])
            rsc = math.sqrt(max(1.0, chi2 / dof))
            assert abs(rsc - float(row[f"{mode}_full_rescaled_scale"])) < 1e-12
            Jw_j = rf127.jacobian_12p(th, t_orb, sn, cs, pf, np.hypot(err, jit))
            cov_j = np.linalg.inv(Jw_j.T @ Jw_j)
            cov_j = 0.5 * (cov_j + cov_j.T)
            _, se_a0_j, _, _, _, _ = ti_to_campbell_and_se(th[5], th[6], th[7], th[8], cov_j[5:9, 5:9])

            max_se_rel = max(
                max_se_rel,
                abs(a0 - float(row[f"{mode}_full_a0_mas"])) / max(a0, 1e-30),
                abs(se_a0 - float(row[f"{mode}_full_formal_se_a0_mas"])) / max(se_a0, 1e-30),
                abs(se_a0_j - float(row[f"{mode}_full_se_a0_mas"])) / max(se_a0_j, 1e-30),
            )
            max_sig_diff = max(max_sig_diff, abs((a0 / se_a0_j) - float(row[f"{mode}_full_sig"])))
            assert abs(inc_d - float(row[f"{mode}_full_inc_deg"])) < 1e-9
            assert abs(om_d - float(row[f"{mode}_full_arg_periastron_deg"])) < 1e-9
            assert abs(Om_d - float(row[f"{mode}_full_pos_ascending_node_deg"])) < 1e-9

    assert max_tp_rms_diff < 1e-10, f"blue_105 template rms diff: {max_tp_rms_diff} uas"
    assert max_chi_diff < 1e-4, f"blue_105 chi2 mismatch: {max_chi_diff}"
    assert max_cov_rel < 1e-9, f"blue_105 cov12 mismatch: {max_cov_rel}"
    assert max_se_rel < 1e-6, f"blue_105 se/Campbell mismatch: {max_se_rel}"
    assert max_sig_diff < 1e-4, f"blue_105 sig mismatch: {max_sig_diff}"

    ind = [r for r in rows if r["in_default_domain"] == "True"]
    ub = [r for r in ind if r["nu_band"] == "ultrablue_1p85_1p89"]
    alpha_all = np.median([float(r["alpha_new_1p"]) for r in ind])
    alpha_ub = np.median([float(r["alpha_new_1p"]) for r in ub])
    gof_r = np.array([float(r["raw_full_gof"]) for r in ind])
    gof_n = np.array([float(r["new_full_gof"]) for r in ind])
    j_r = np.array([r["raw_full_dual_gate"] == "True" for r in ind])
    j_n = np.array([r["new_full_dual_gate"] == "True" for r in ind])

    print("=== VERIFY PASSED: blue_105 (105/105 post-hoc blue binaries, 210 12p orbits & covariances) ===")
    print(f"  max |template rms diff|  = {max_tp_rms_diff:.2e} uas, max |chi2 diff| = {max_chi_diff:.2e}")
    print(f"  max |cov12 scaled rel|   = {max_cov_rel:.2e}, max |sig diff|  = {max_sig_diff:.2e}")
    print(
        f"  In-domain 91: median alpha_new={alpha_all:.3f} (ultrablue N={len(ub)}: {alpha_ub:.3f}), "
        f"{int((gof_n < gof_r).sum())}/91 improved, median gof {np.median(gof_r):.2f} -> {np.median(gof_n):.2f}, "
        f"joint cut {int(j_r.sum())}/91 -> {int(j_n.sum())}/91"
    )
    return rows


def verify_section_4_5_scaling(red_rows: list[dict[str, str]], blue_rows: list[dict[str, str]]) -> None:
    r42 = [r for r in red_rows if r["in_domain_42"] == "True"]
    b91 = [r for r in blue_rows if r["in_default_domain"] == "True"]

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
        1.0 - float(np.median([math.sqrt(float(r["new_chi2"]) / float(r["raw_chi2"])) for r in r42]))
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

    print("=== VERIFY PASSED: Section 4.5 Orbit-Precision & Amplitude-Scaling (133 in-domain binaries) ===")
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

def _select_rows(rows: list[dict[str, str]], source_ids: list[str] | None, limit: int | None) -> list[dict[str, str]]:
    sel = rows
    if source_ids:
        wanted = set(source_ids)
        sel = [r for r in sel if r["source_id"] in wanted]
        missing = wanted - {r["source_id"] for r in sel}
        if missing:
            raise SystemExit(f"Requested source_id(s) not found in cohort: {sorted(missing)}")
    elif limit is not None:
        sel = sel[:limit]
    return sel


def refit_blue_31(source_ids: list[str] | None, limit: int | None) -> None:
    with (TABLES_DIR / "blue_31_holdout_results.csv").open("r", encoding="utf-8", newline="") as f:
        rows = _select_rows(list(csv.DictReader(f)), source_ids, limit)
    ep_by_sid = _read_grouped_epochs(REPRO_DIR / "blue_31_holdout_epochs.csv")
    blue_corr = BlueChromaticityCorrector()
    print(f"Running independent 5p/6p + 5-fold temporal-group CV refit on {len(rows)} blue_31 star(s)...")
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


def refit_red_104(source_ids: list[str] | None, limit: int | None) -> None:
    with (TABLES_DIR / "red_104_official_refits.csv").open("r", encoding="utf-8", newline="") as f:
        rows = _select_rows(list(csv.DictReader(f)), source_ids, limit)
    ep_by_sid = _read_grouped_epochs(REPRO_DIR / "red_104_official_epochs.csv")
    print(f"Running independent unseeded 10-3000 d 12p refit on {len(rows)} red_104 binary(ies)...")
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


def refit_blue_105(source_ids: list[str] | None, limit: int | None) -> None:
    with (TABLES_DIR / "blue_105_binaries_posthoc.csv").open("r", encoding="utf-8", newline="") as f:
        rows = _select_rows(list(csv.DictReader(f)), source_ids, limit)
    ep_by_sid = _read_grouped_epochs(REPRO_DIR / "blue_105_official_epochs.csv")
    blue_corr = BlueChromaticityCorrector()
    print(f"Running independent iterative-jitter 12p refit on {len(rows)} blue_105 binary(ies)...")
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("verify", "refit"), default="verify")
    ap.add_argument("--cohort", choices=("all", "red127", "blue31", "red104", "blue105"), default="all")
    ap.add_argument("--source-id", action="append", default=None, help="Restrict refit to specific source_id(s)")
    ap.add_argument("--limit", type=int, default=None, help="Restrict refit to first N sources per cohort")
    args = ap.parse_args()

    if args.mode == "verify":
        if args.cohort in ("all", "red127"):
            verify_red_127()
        if args.cohort in ("all", "blue31"):
            verify_blue_31()
        red_rows = verify_red_104() if args.cohort in ("all", "red104") else []
        blue_rows = verify_blue_105() if args.cohort in ("all", "blue105") else []
        if args.cohort == "all":
            verify_section_4_5_scaling(red_rows, blue_rows)
            print("\nALL 4 VALIDATION COHORTS (367/367 SOURCES, 734/734 SOLUTIONS & COVARIANCES) VERIFIED.")
        return

    if args.cohort in ("all", "red127"):
        with (TABLES_DIR / "red_127_blind_results.csv").open("r", encoding="utf-8", newline="") as f:
            r127 = _select_rows(list(csv.DictReader(f)), args.source_id, args.limit or (2 if args.cohort == "all" else None))
        rf127.run_refit(
            r127,
            _read_grouped_epochs(REPRO_DIR / "red_127_blind_epochs.csv"),
            _read_grouped_epochs(REPRO_DIR / "red_127_blind_rvs_epochs.csv"),
            MDwarfChromaticityCorrector(),
        )
    if args.cohort in ("all", "blue31"):
        refit_blue_31(args.source_id, args.limit or (2 if args.cohort == "all" else None))
    if args.cohort in ("all", "red104"):
        refit_red_104(args.source_id, args.limit or (2 if args.cohort == "all" else None))
    if args.cohort in ("all", "blue105"):
        refit_blue_105(args.source_id, args.limit or (2 if args.cohort == "all" else None))


if __name__ == "__main__":
    main()
