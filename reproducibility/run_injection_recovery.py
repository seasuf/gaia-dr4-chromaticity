#!/usr/bin/env python3
"""Deterministic offline 12-parameter ground-truth orbit injection-recovery benchmark.

Reads ONLY archived release inputs:
  - reproducibility/red_76_bright_single_epochs.csv (76 sky-disjoint G <= 14.5 M-dwarf singles)
  - reproducibility/blue_76_bright_single_epochs.csv (76 sky-disjoint G <= 14.5, plx > 0.10 mas extreme-blue singles)
  - code/gaia_chromaticity/src (frozen v1.0.1 package templates)

Evaluates seeded local 12-parameter Keplerian refits with Gaia-NSS additive quadrature
jitter propagation (j >= 0 solving Wilson-Hilferty gof = 0) across three channels:
  - raw:      uncorrected DR4 epoch AL positions
  - template: frozen zero-parameter template subtraction (-t_p; manuscript: corrected)
  - flip:     wrong-sign control (+t_p)

Writes figures/data/injection_recovery_g145_summary.json for Figure 8 panels (c) and (d).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import pathlib
import sys
from collections import defaultdict

import numpy as np
from scipy.optimize import brentq, least_squares

REPRO_DIR = pathlib.Path(__file__).resolve().parent
RELEASE_DIR = REPRO_DIR.parent
FIG_DATA_DIR = RELEASE_DIR / "figures" / "data"

sys.path.insert(0, str(RELEASE_DIR / "code" / "gaia_chromaticity" / "src"))
sys.path.insert(0, str(REPRO_DIR))

import refit_red_127 as rf127
import verify_and_refit_all as vr
from gaia_chromaticity import BlueChromaticityCorrector, MDwarfChromaticityCorrector

TAU = 2.0 * math.pi
AMPLITUDES_UAS = [100.0, 150.0, 250.0, 500.0, 1200.0]
E_MAX = 0.92
E_BOUNDARY_THRESH = 0.91
JITTER_TOL = 1e-5
JITTER_MAX_ITER = 15
COVARIANCE_METHOD = "direct_svd_physical_hk_lnP_analytical_jacobian"


def _check(cond: bool, msg: str) -> None:
    """Runtime verification guard that cannot be stripped by `python -O`."""
    if not cond:
        raise RuntimeError(msg)


def solve_nss_jitter(resid: np.ndarray, err: np.ndarray, dof: int) -> float:
    """Exact Gaia-NSS additive quadrature jitter j >= 0 solving Wilson-Hilferty gof = 0."""
    if dof <= 0:
        return 0.0
    target = dof * ((1.0 - 2.0 / (9.0 * dof)) ** 3)
    r2 = resid * resid
    e2 = err * err
    if float(np.sum(r2 / e2)) <= target:
        return 0.0
    hi = max(float(np.std(resid)) * 4.0, 1.0)
    while float(np.sum(r2 / (e2 + hi * hi))) > target:
        hi *= 2.0
    return float(brentq(lambda j: float(np.sum(r2 / (e2 + j * j))) - target, 0.0, hi, xtol=1e-7))


def load_red_76(md_corr: MDwarfChromaticityCorrector) -> list[dict]:
    by_sid: dict[str, list[dict]] = defaultdict(list)
    with (REPRO_DIR / "red_76_bright_single_epochs.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            by_sid[r["source_id"]].append(r)
    stars = []
    for sid in sorted(by_sid.keys(), key=int):
        erows = by_sid[sid]
        g_cat = float(erows[0]["g_mag"])
        plx_cat = float(erows[0]["parallax_cat_mas"])
        tids = np.array([int(r["transit_id"]) for r in erows], dtype=np.int64)
        tcbs = np.array([int(r["obs_time_tcb"]) for r in erows], dtype=np.int64)
        tbds = np.array([float(r["t_bary_j2017p5_d"]) for r in erows], dtype=float)
        ys = np.array([float(r["al_mas"]) for r in erows], dtype=float)
        errs = np.array([float(r["sigma_al_mas"]) for r in erows], dtype=float)
        psis = np.array([float(r["psi_rad"]) for r in erows], dtype=float)
        pfs = np.array([float(r["parallax_factor_al"]) for r in erows], dtype=float)
        nus = np.array([float(r["nu_eff"]) for r in erows], dtype=float)
        cres = md_corr.correct(
            al_mas=ys, transit_id=tids, obs_time_tcb=tcbs, nu_eff_used_in_astrometry=nus,
            g_mag=g_cat, parallax_mas=plx_cat, ipd_frac_multi_peak=0, is_binary=False,
        )
        _check(not cres.recommend_keep_raw, f"Red star {sid} failed domain check")
        tp = cres.al_uncorrected_mas - cres.al_corrected_mas
        sn, cs = np.sin(psis), np.cos(psis)
        X5 = np.column_stack((sn, cs, pfs, sn * (tbds / 365.25), cs * (tbds / 365.25)))
        b5_r = np.linalg.lstsq(X5 / errs[:, None], ys / errs, rcond=None)[0]
        b5_c = np.linalg.lstsq(X5 / errs[:, None], (ys - tp) / errs, rcond=None)[0]
        _check(float(b5_c[2]) > 0.10, f"Red star {sid} non-positive 5p parallax {b5_c[2]}")
        stars.append({
            "sid": sid, "g": g_cat, "plx0": float(b5_c[2]),
            "t": tbds, "y": ys, "err": errs, "tp": tp, "sn": sn, "cs": cs, "X5": X5,
            "med_err_uas": float(np.median(errs)) * 1e3,
            "rms_raw_uas": float(np.sqrt(np.mean((ys - X5 @ b5_r) ** 2))) * 1e3,
            "rms_new_uas": float(np.sqrt(np.mean((ys - tp - X5 @ b5_c) ** 2))) * 1e3,
        })
    _check(len(stars) == 76, f"Expected 76 red stars, got {len(stars)}")
    return stars


def load_blue_76(bl_corr: BlueChromaticityCorrector) -> list[dict]:
    by_sid: dict[str, list[dict]] = defaultdict(list)
    with (REPRO_DIR / "blue_76_bright_single_epochs.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            by_sid[r["source_id"]].append(r)
    stars = []
    for sid in sorted(by_sid.keys(), key=int):
        erows = by_sid[sid]
        g_cat = float(erows[0]["g_mag"])
        bp_rp_cat = float(erows[0]["bp_rp_cat"])
        tids = np.array([int(r["transit_id"]) for r in erows], dtype=np.int64)
        tcbs = np.array([int(r["obs_time_tcb"]) for r in erows], dtype=np.int64)
        tbds = np.array([float(r["t_bary_j2017p5_d"]) for r in erows], dtype=float)
        ys = np.array([float(r["al_mas"]) for r in erows], dtype=float)
        errs = np.array([float(r["sigma_al_mas"]) for r in erows], dtype=float)
        psis = np.array([float(r["psi_rad"]) for r in erows], dtype=float)
        pfs = np.array([float(r["parallax_factor_al"]) for r in erows], dtype=float)
        nus = np.array([float(r["nu_eff"]) for r in erows], dtype=float)
        cres = bl_corr.correct(
            al_mas=ys, transit_id=tids, obs_time_tcb=tcbs, nu_eff_used_in_astrometry=nus,
            g_mag=g_cat, bp_rp=bp_rp_cat, ipd_frac_multi_peak=0, is_binary=False,
        )
        _check(not cres.recommend_keep_raw, f"Blue star {sid} failed domain check")
        tp = cres.al_uncorrected_mas - cres.al_corrected_mas
        sn, cs = np.sin(psis), np.cos(psis)
        X5 = np.column_stack((sn, cs, pfs, sn * (tbds / 365.25), cs * (tbds / 365.25)))
        b5_r = np.linalg.lstsq(X5 / errs[:, None], ys / errs, rcond=None)[0]
        b5_c = np.linalg.lstsq(X5 / errs[:, None], (ys - tp) / errs, rcond=None)[0]
        _check(float(b5_c[2]) > 0.10, f"Blue star {sid} non-positive 5p parallax {b5_c[2]}")
        stars.append({
            "sid": sid, "g": g_cat, "plx0": float(b5_c[2]),
            "vflag": erows[0]["phot_variable_flag"],
            "t": tbds, "y": ys, "err": errs, "tp": tp, "sn": sn, "cs": cs, "X5": X5,
            "med_err_uas": float(np.median(errs)) * 1e3,
            "rms_raw_uas": float(np.sqrt(np.mean((ys - X5 @ b5_r) ** 2))) * 1e3,
            "rms_new_uas": float(np.sqrt(np.mean((ys - tp - X5 @ b5_c) ** 2))) * 1e3,
        })
    _check(len(stars) == 76, f"Expected 76 bright blue stars, got {len(stars)}")
    return stars


def fit_12p_nss_cov(star: dict, y_inj: np.ndarray, adj: np.ndarray, p_seed: float) -> dict:
    t, err, sn, cs, X5 = star["t"], star["err"], star["sn"], star["cs"], star["X5"]
    yy = y_inj - adj
    dof = len(t) - 12
    e_max = E_MAX

    def design(q: np.ndarray) -> tuple[np.ndarray, float, float]:
        norm = math.sqrt(1.0 + float(q[0]) ** 2 + float(q[1]) ** 2)
        h, k = e_max * float(q[0]) / norm, e_max * float(q[1]) / norm
        p = p_seed * math.exp(float(q[2]))
        u = rf127.solve_kepler_shifted(TAU * t / p, h, k)
        cu, su = np.cos(u), np.sin(u)
        e2 = h * h + k * k
        d = (h * su + k * cu) / (1.0 + math.sqrt(max(1.0 - e2, 1e-15)))
        xo, yo = cu - h - k * d, su + k - h * d
        return np.column_stack((X5, xo * cs, xo * sn, yo * cs, yo * sn)), p, math.sqrt(e2)

    starts = [np.array([0.0, 0.0, 0.0]), np.array([0.2, 0.0, 0.03]), np.array([-0.15, 0.15, -0.03])]
    lo, hi = [-np.inf, -np.inf, math.log(0.70)], [np.inf, np.inf, math.log(1.40)]

    def solve_j(q0: np.ndarray, j_val: float, max_nfev: int = 120):
        sig = np.hypot(err, j_val)
        inv_s = 1.0 / sig

        def res_fn(q: np.ndarray) -> np.ndarray:
            X, _, _ = design(q)
            Xw = X * inv_s[:, None]
            yw = yy * inv_s
            return yw - Xw @ np.linalg.lstsq(Xw, yw, rcond=None)[0]

        z = least_squares(res_fn, q0, bounds=(lo, hi), xtol=1e-6, ftol=1e-6, gtol=1e-6, max_nfev=max_nfev)
        X, p_v, e_v = design(z.x)
        beta = np.linalg.lstsq(X * inv_s[:, None], yy * inv_s, rcond=None)[0]
        resid = yy - X @ beta
        return z.x, beta, resid, float(np.sum((resid / err) ** 2)), p_v, e_v, bool(z.success)

    best = min((solve_j(q0, 0.0) for q0 in starts), key=lambda c: c[3])
    q_cur, beta, resid, _, p_v, e_v, converged = best
    j_cur = 0.0
    jitter_converged = False
    for _ in range(JITTER_MAX_ITER):
        j_next = solve_nss_jitter(resid, err, dof)
        if abs(j_next - j_cur) < JITTER_TOL:
            j_cur = j_next
            jitter_converged = True
            break
        j_cur = j_next
        q_cur, beta, resid, _, p_v, e_v, converged = solve_j(q_cur, j_cur)

    # If the inner solver hit max_nfev=120 or the outer jitter loop has not converged,
    # resume with a larger inner evaluation cap and re-verify outer jitter consistency.
    if (not converged) or (not jitter_converged):
        if not converged:
            q_cur, beta, resid, _, p_v, e_v, converged = solve_j(q_cur, j_cur, max_nfev=600)
        jitter_converged = False
        for _ in range(JITTER_MAX_ITER):
            j_next = solve_nss_jitter(resid, err, dof)
            if abs(j_next - j_cur) < JITTER_TOL:
                j_cur = j_next
                jitter_converged = True
                break
            j_cur = j_next
            q_cur, beta, resid, _, p_v, e_v, converged = solve_j(q_cur, j_cur, max_nfev=600)

    j_check = solve_nss_jitter(resid, err, dof)
    jitter_converged = jitter_converged and (abs(j_check - j_cur) < JITTER_TOL)
    joint_converged = bool(converged and jitter_converged)
    _check(
        joint_converged,
        f"Injection 12p fit did not jointly converge for star {star['sid']} "
        f"(p_seed={p_seed:.3f} d, opt={converged}, dj={abs(j_check - j_cur):.2e})",
    )

    # Exact analytical 12-parameter Jacobian in physical (h, k, ln P) coordinates + direct SVD of JW
    norm = math.sqrt(1.0 + float(q_cur[0]) ** 2 + float(q_cur[1]) ** 2)
    h = e_max * float(q_cur[0]) / norm
    k = e_max * float(q_cur[1]) / norm
    e2 = h * h + k * k
    e_v = math.sqrt(e2)
    b = math.sqrt(max(1.0 - e2, 1e-15))
    z_ang = TAU * t / p_v
    u = rf127.solve_kepler_shifted(z_ang, h, k)
    cu, su = np.cos(u), np.sin(u)
    d = (h * su + k * cu) / (1.0 + b)
    xo, yo = cu - h - k * d, su + k - h * d

    denom = 1.0 - h * cu + k * su
    du_dh = su / denom
    du_dk = cu / denom
    du_dlnP = -z_ang / denom

    hc_ks = h * cu - k * su
    dd_dh = (su + hc_ks * du_dh + d * (h / b)) / (1.0 + b)
    dd_dk = (cu + hc_ks * du_dk + d * (k / b)) / (1.0 + b)
    dd_dlnP = (hc_ks * du_dlnP) / (1.0 + b)

    dxo_dh = -su * du_dh - 1.0 - k * dd_dh
    dyo_dh = cu * du_dh - d - h * dd_dh
    dxo_dk = -su * du_dk - d - k * dd_dk
    dyo_dk = cu * du_dk + 1.0 - h * dd_dk
    dxo_dlnP = -su * du_dlnP - k * dd_dlnP
    dyo_dlnP = cu * du_dlnP - h * dd_dlnP

    A, B, F, G = float(beta[5]), float(beta[6]), float(beta[7]), float(beta[8])
    c_x = A * cs + B * sn
    c_y = F * cs + G * sn

    J = np.empty((len(t), 12), dtype=float)
    J[:, :5] = X5
    J[:, 5] = xo * cs
    J[:, 6] = xo * sn
    J[:, 7] = yo * cs
    J[:, 8] = yo * sn
    J[:, 9] = c_x * dxo_dh + c_y * dyo_dh
    J[:, 10] = c_x * dxo_dk + c_y * dyo_dk
    J[:, 11] = c_x * dxo_dlnP + c_y * dyo_dlnP

    sig_eff = np.hypot(err, j_cur)
    JW = J / sig_eff[:, None]
    _check(bool(np.all(np.isfinite(JW))), f"Non-finite weighted Jacobian for star {star['sid']}")
    _, s_vals, vt = np.linalg.svd(JW, full_matrices=False)
    rcond = max(JW.shape) * np.finfo(float).eps
    rank = int(np.sum(s_vals > rcond * s_vals[0])) if (s_vals.size > 0 and s_vals[0] > 0.0) else 0
    cond_J = float(s_vals[0] / s_vals[-1]) if (rank == 12 and s_vals[-1] > 0.0) else float("inf")
    rank_deficient = (rank < 12) or (not math.isfinite(cond_J))
    near_e_boundary = bool(e_v >= E_BOUNDARY_THRESH)

    if rank_deficient:
        # Never silently truncate unconstrained directions: report NaN linear SEs and count explicitly
        a0_fit, _, _, _, _, _ = vr.ti_to_campbell_and_se(A, B, F, G, np.zeros((4, 4), dtype=float))
        se_a0 = float("nan")
        se_P = float("nan")
        se_e = float("nan")
    else:
        cov12 = (vt.T / (s_vals ** 2)) @ vt
        cov12 = 0.5 * (cov12 + cov12.T)
        _check(bool(np.all(np.isfinite(cov12))), f"Non-finite covariance for star {star['sid']}")
        _check(bool(np.all(np.diag(cov12) > 0.0)), f"Non-positive covariance diagonal for star {star['sid']}")
        a0_fit, se_a0, _, _, _, _ = vr.ti_to_campbell_and_se(A, B, F, G, cov12[5:9, 5:9])
        se_P = p_v * math.sqrt(max(0.0, float(cov12[11, 11])))
        if e_v > 1e-12:
            ge = np.array([h / e_v, k / e_v], dtype=float)
            se_e = math.sqrt(max(0.0, float(ge @ cov12[9:11, 9:11] @ ge)))
        else:
            se_e = math.sqrt(max(0.0, float(np.max(np.linalg.eigvalsh(cov12[9:11, 9:11])))))

    return {
        "P": p_v,
        "se_P": se_P,
        "e": e_v,
        "se_e": se_e,
        "a0": a0_fit,
        "se_a0": se_a0,
        "plx": float(beta[2]),
        "converged": joint_converged,
        "near_e_boundary": near_e_boundary,
        "rank_deficient": rank_deficient,
    }


def star_bootstrap_diff_ci(raw_mat: np.ndarray, tpl_mat: np.ndarray, seed: int, n_boot: int = 2000) -> list[float]:
    """95% cluster-bootstrap CI over stars for median(raw) - median(template)."""
    n_stars = raw_mat.shape[0]
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n_stars, size=(n_boot, n_stars))
    diffs = np.median(raw_mat[idx].reshape(n_boot, -1), axis=1) - np.median(tpl_mat[idx].reshape(n_boot, -1), axis=1)
    return [float(np.percentile(diffs, 2.5)), float(np.percentile(diffs, 97.5))]


def run_cohort(stars: list[dict], nrep: int) -> dict:
    tiers = []
    n_stars = len(stars)
    for a0_uas in AMPLITUDES_UAS:
        a0_true = a0_uas / 1000.0
        res: dict[str, list[dict]] = {"raw": [], "template": [], "flip": []}
        for idx_s, st in enumerate(stars):
            for rep in range(nrep):
                rng = np.random.default_rng(91000 + idx_s * 61 + rep * 23 + int(a0_uas))
                p_true = float(np.exp(rng.uniform(math.log(100.0), math.log(1200.0))))
                e_true = float(rng.uniform(0.05, 0.35))
                inc = math.acos(float(rng.uniform(-1.0, 1.0)))
                om = float(rng.uniform(0.0, TAU))
                Om = float(rng.uniform(0.0, math.pi))
                phi0 = float(rng.uniform(0.0, TAU))
                ci, co, so, cO, sO = math.cos(inc), math.cos(om), math.sin(om), math.cos(Om), math.sin(Om)
                A = a0_true * (co * cO - so * sO * ci)
                B = a0_true * (co * sO + so * cO * ci)
                F = a0_true * (-so * cO - co * sO * ci)
                G = a0_true * (-so * sO + co * cO * ci)
                M = (TAU * st["t"] / p_true + phi0) % TAU
                E = M + e_true * np.sin(M)
                for _ in range(7):
                    E = E - (E - e_true * np.sin(E) - M) / (1.0 - e_true * np.cos(E))
                Xo = np.cos(E) - e_true
                Yo = math.sqrt(1.0 - e_true * e_true) * np.sin(E)
                y_inj = st["y"] + (A * Xo + F * Yo) * st["cs"] + (B * Xo + G * Yo) * st["sn"]
                f0 = (a0_true / st["plx0"]) ** 3 / ((p_true / 365.25) ** 2)
                for key, adj in [("raw", np.zeros_like(y_inj)), ("template", st["tp"]), ("flip", -st["tp"])]:
                    fo = fit_12p_nss_cov(st, y_inj, adj, p_true)
                    ff = (fo["a0"] / fo["plx"]) ** 3 / ((fo["P"] / 365.25) ** 2)
                    res[key].append({
                        "de": abs(fo["e"] - e_true),
                        "de_signed": fo["e"] - e_true,
                        "da_pct": 100.0 * abs(fo["a0"] - a0_true) / a0_true,
                        "da_signed_pct": 100.0 * (fo["a0"] - a0_true) / a0_true,
                        "dp_pct": 100.0 * abs(fo["P"] - p_true) / p_true,
                        "df_pct": 100.0 * abs(ff - f0) / abs(f0),
                        "in1s_a0": (math.isfinite(fo["se_a0"]) and abs(fo["a0"] - a0_true) <= fo["se_a0"]),
                        "in1s_P": (math.isfinite(fo["se_P"]) and abs(fo["P"] - p_true) <= fo["se_P"]),
                        "in1s_e": (math.isfinite(fo["se_e"]) and abs(fo["e"] - e_true) <= fo["se_e"]),
                        "se_a0_uas": fo["se_a0"] * 1000.0 if math.isfinite(fo["se_a0"]) else float("nan"),
                        "converged": fo["converged"],
                        "near_e_boundary": fo["near_e_boundary"],
                        "rank_deficient": fo["rank_deficient"],
                    })

        tier_entry: dict[str, object] = {"a0_true_uas": a0_uas, "n_trials": n_stars * nrep}
        for key in ("raw", "template", "flip"):
            arr_de = np.array([x["de"] for x in res[key]])
            arr_de_s = np.array([x["de_signed"] for x in res[key]])
            arr_da = np.array([x["da_pct"] for x in res[key]])
            arr_da_s = np.array([x["da_signed_pct"] for x in res[key]])
            arr_dp = np.array([x["dp_pct"] for x in res[key]])
            arr_df = np.array([x["df_pct"] for x in res[key]])
            arr_se = np.array([x["se_a0_uas"] for x in res[key]])
            n_near_eb = int(sum(x["near_e_boundary"] for x in res[key]))
            n_rank_def = int(sum(x["rank_deficient"] for x in res[key]))
            n_conv = int(sum(x["converged"] for x in res[key]))
            valid_se = arr_se[np.isfinite(arr_se)]
            se_med = float(np.median(valid_se)) if valid_se.size > 0 else None
            valid_cov = [x for x in res[key] if not x["rank_deficient"]]
            cov_a0 = 100.0 * float(np.mean([x["in1s_a0"] for x in valid_cov])) if valid_cov else None
            cov_P = 100.0 * float(np.mean([x["in1s_P"] for x in valid_cov])) if valid_cov else None
            cov_e = 100.0 * float(np.mean([x["in1s_e"] for x in valid_cov])) if valid_cov else None
            tier_entry[key] = {
                "de_med": float(np.median(arr_de)),
                "de_q25": float(np.percentile(arr_de, 25)),
                "de_q75": float(np.percentile(arr_de, 75)),
                "de_signed_med": float(np.median(arr_de_s)),
                "da_pct_med": float(np.median(arr_da)),
                "da_pct_q25": float(np.percentile(arr_da, 25)),
                "da_pct_q75": float(np.percentile(arr_da, 75)),
                "da_signed_pct_med": float(np.median(arr_da_s)),
                "dp_pct_med": float(np.median(arr_dp)),
                "dp_pct_q25": float(np.percentile(arr_dp, 25)),
                "dp_pct_q75": float(np.percentile(arr_dp, 75)),
                "df_pct_med": float(np.median(arr_df)),
                "df_pct_q25": float(np.percentile(arr_df, 25)),
                "df_pct_q75": float(np.percentile(arr_df, 75)),
                "se_a0_uas_med": se_med,
                "cov1s_a0_pct": cov_a0,
                "cov1s_P_pct": cov_P,
                "cov1s_e_pct": cov_e,
                "eccentricity_limit": E_MAX,
                "eccentricity_boundary_threshold": E_BOUNDARY_THRESH,
                "n_near_e_boundary": n_near_eb,
                "near_e_boundary_pct": 100.0 * float(n_near_eb) / float(len(res[key])),
                "n_rank_deficient": n_rank_def,
                "n_converged": n_conv,
                "covariance_method": COVARIANCE_METHOD,
            }

        da_raw = np.array([x["da_pct"] for x in res["raw"]])
        da_tpl = np.array([x["da_pct"] for x in res["template"]])
        da_flp = np.array([x["da_pct"] for x in res["flip"]])
        de_raw = np.array([x["de"] for x in res["raw"]])
        de_tpl = np.array([x["de"] for x in res["template"]])
        de_flp = np.array([x["de"] for x in res["flip"]])

        tier_entry["paired"] = {
            "win_da_vs_raw_pct": 100.0 * float(np.mean(da_tpl < da_raw)),
            "win_de_vs_raw_pct": 100.0 * float(np.mean(de_tpl < de_raw)),
            "win_da_vs_flip_pct": 100.0 * float(np.mean(da_tpl < da_flp)),
            "win_de_vs_flip_pct": 100.0 * float(np.mean(de_tpl < de_flp)),
            "delta_da_pct_med": float(np.median(da_raw) - np.median(da_tpl)),
            "delta_da_pct_boot95": star_bootstrap_diff_ci(
                da_raw.reshape(n_stars, nrep), da_tpl.reshape(n_stars, nrep), seed=71000 + int(a0_uas)
            ),
            "delta_de_med": float(np.median(de_raw) - np.median(de_tpl)),
            "delta_de_boot95": star_bootstrap_diff_ci(
                de_raw.reshape(n_stars, nrep), de_tpl.reshape(n_stars, nrep), seed=81000 + int(a0_uas)
            ),
        }
        tiers.append(tier_entry)

    return {
        "n_stars": n_stars,
        "n_rep_per_star": nrep,
        "n_trials_per_tier": n_stars * nrep,
        "med_g": float(np.median([s["g"] for s in stars])),
        "med_sigma_tr_uas": float(np.median([s["med_err_uas"] for s in stars])),
        "rms_5p_raw_med_uas": float(np.median([s["rms_raw_uas"] for s in stars])),
        "rms_5p_new_med_uas": float(np.median([s["rms_new_uas"] for s in stars])),
        "n_5p_improved": int(sum(s["rms_new_uas"] < s["rms_raw_uas"] for s in stars)),
        "tiers": tiers,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--output",
        type=pathlib.Path,
        default=FIG_DATA_DIR / "injection_recovery_g145_summary.json",
        help="Output JSON summary path (default: figures/data/injection_recovery_g145_summary.json)",
    )
    args = ap.parse_args()

    md_corr = MDwarfChromaticityCorrector()
    bl_corr = BlueChromaticityCorrector()
    red_stars = load_red_76(md_corr)
    blue_stars = load_blue_76(bl_corr)

    summary = {
        "protocol": {
            "g_mag_cut": "<= 14.50",
            "p_true_d_loguniform": [100.0, 1200.0],
            "e_true_uniform": [0.05, 0.35],
            "cos_inc_uniform": [-1.0, 1.0],
            "solver": "seeded_local_12p_gaia_nss_jitter_gof0",
            "p_search_bounds_rel": [0.70, 1.40],
            "eccentricity_limit": E_MAX,
            "eccentricity_boundary_threshold": E_BOUNDARY_THRESH,
            "jitter_tol_mas": JITTER_TOL,
            "covariance_method": COVARIANCE_METHOD,
            "amplitudes_uas": AMPLITUDES_UAS,
            "seed_formula": "91000 + idx_s * 61 + rep * 23 + int(a0_uas)",
        },
        "red_g145": run_cohort(red_stars, nrep=2),
        "blue_g145": run_cohort(blue_stars, nrep=2),
    }

    out_path = args.output
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"Wrote {out_path}")
    for key in ("red_g145", "blue_g145"):
        c = summary[key]
        print(f"\n=== {key}: N={c['n_stars']} (trials/tier={c['n_trials_per_tier']}), med G={c['med_g']:.2f}, "
              f"med sigma_tr={c['med_sigma_tr_uas']:.1f} uas, 5p RMS {c['rms_5p_raw_med_uas']:.1f}->{c['rms_5p_new_med_uas']:.1f} ({c['n_5p_improved']}/{c['n_stars']}) ===")
        for t in c["tiers"]:
            r, tp, fl, pr = t["raw"], t["template"], t["flip"], t["paired"]
            print(f"  {t['a0_true_uas']:6.0f} uas | de {r['de_med']:.4f}->{tp['de_med']:.4f}/{fl['de_med']:.4f} (win={pr['win_de_vs_raw_pct']:.1f}%, CI=[{pr['delta_de_boot95'][0]:+.4f},{pr['delta_de_boot95'][1]:+.4f}]) | "
                  f"da {r['da_pct_med']:5.2f}%->{tp['da_pct_med']:5.2f}%/{fl['da_pct_med']:6.2f}% (win={pr['win_da_vs_raw_pct']:.1f}%, CI=[{pr['delta_da_pct_boot95'][0]:+.2f},{pr['delta_da_pct_boot95'][1]:+.2f}]%, signed {r['da_signed_pct_med']:+.1f}%->{tp['da_signed_pct_med']:+.1f}%) | "
                  f"df {r['df_pct_med']:5.1f}%->{tp['df_pct_med']:5.1f}%/{fl['df_pct_med']:5.1f}% | "
                  f"cov_a0/P/e={tp['cov1s_a0_pct']:.0f}/{tp['cov1s_P_pct']:.0f}/{tp['cov1s_e_pct']:.0f}% (se_a0 {r['se_a0_uas_med']:.1f}->{tp['se_a0_uas_med']:.1f}; "
                  f"ebnd={tp['n_near_e_boundary']}/{t['n_trials']}, rdef={tp['n_rank_deficient']}, conv={tp['n_converged']})")


if __name__ == "__main__":
    main()
