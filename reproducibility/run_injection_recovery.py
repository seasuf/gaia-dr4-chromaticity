#!/usr/bin/env python3
"""Deterministic offline 12-parameter ground-truth orbit injection-recovery benchmark.

Reads ONLY archived release_apjs inputs:
  - reproducibility/red_76_bright_single_epochs.csv (76 sky-disjoint G <= 14.5 M-dwarf singles)
  - reproducibility/blue_76_bright_single_epochs.csv (76 sky-disjoint G <= 14.5, plx > 0.10 mas extreme-blue singles)
  - code/gaia_chromaticity/src (frozen v1.0.0 templates)

Evaluates seeded local 12-parameter Keplerian refits with Gaia-NSS additive quadrature
jitter propagation (j >= 0 solving Wilson-Hilferty gof = 0) across three channels:
  - raw:      uncorrected DR4 epoch AL positions
  - template: frozen zero-parameter template subtraction (-t_p)
  - flip:     wrong-sign control (+t_p)

Writes figures/data/injection_recovery_g145_summary.json for Figure 8 panels (c) and (d).
"""
from __future__ import annotations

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
        assert not cres.recommend_keep_raw, f"Red star {sid} failed domain check"
        tp = cres.al_uncorrected_mas - cres.al_corrected_mas
        sn, cs = np.sin(psis), np.cos(psis)
        X5 = np.column_stack((sn, cs, pfs, sn * (tbds / 365.25), cs * (tbds / 365.25)))
        b5_r = np.linalg.lstsq(X5 / errs[:, None], ys / errs, rcond=None)[0]
        b5_c = np.linalg.lstsq(X5 / errs[:, None], (ys - tp) / errs, rcond=None)[0]
        assert float(b5_c[2]) > 0.10, f"Red star {sid} non-positive 5p parallax {b5_c[2]}"
        stars.append({
            "sid": sid, "g": g_cat, "plx0": float(b5_c[2]),
            "t": tbds, "y": ys, "err": errs, "tp": tp, "sn": sn, "cs": cs, "X5": X5,
            "med_err_uas": float(np.median(errs)) * 1e3,
            "rms_raw_uas": float(np.sqrt(np.mean((ys - X5 @ b5_r) ** 2))) * 1e3,
            "rms_new_uas": float(np.sqrt(np.mean((ys - tp - X5 @ b5_c) ** 2))) * 1e3,
        })
    assert len(stars) == 76, f"Expected 76 red stars, got {len(stars)}"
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
        assert not cres.recommend_keep_raw, f"Blue star {sid} failed domain check"
        tp = cres.al_uncorrected_mas - cres.al_corrected_mas
        sn, cs = np.sin(psis), np.cos(psis)
        X5 = np.column_stack((sn, cs, pfs, sn * (tbds / 365.25), cs * (tbds / 365.25)))
        b5_r = np.linalg.lstsq(X5 / errs[:, None], ys / errs, rcond=None)[0]
        b5_c = np.linalg.lstsq(X5 / errs[:, None], (ys - tp) / errs, rcond=None)[0]
        assert float(b5_c[2]) > 0.10, f"Blue star {sid} non-positive 5p parallax {b5_c[2]}"
        stars.append({
            "sid": sid, "g": g_cat, "plx0": float(b5_c[2]),
            "vflag": erows[0]["phot_variable_flag"],
            "t": tbds, "y": ys, "err": errs, "tp": tp, "sn": sn, "cs": cs, "X5": X5,
            "med_err_uas": float(np.median(errs)) * 1e3,
            "rms_raw_uas": float(np.sqrt(np.mean((ys - X5 @ b5_r) ** 2))) * 1e3,
            "rms_new_uas": float(np.sqrt(np.mean((ys - tp - X5 @ b5_c) ** 2))) * 1e3,
        })
    assert len(stars) == 76, f"Expected 76 bright blue stars, got {len(stars)}"
    return stars


def fit_12p_nss_cov(star: dict, y_inj: np.ndarray, adj: np.ndarray, p_seed: float) -> dict:
    t, err, sn, cs, X5 = star["t"], star["err"], star["sn"], star["cs"], star["X5"]
    yy = y_inj - adj
    dof = len(t) - 12
    e_max = 0.92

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

    def solve_j(q0: np.ndarray, j_val: float):
        sig = np.hypot(err, j_val)
        inv_s = 1.0 / sig

        def res_fn(q: np.ndarray) -> np.ndarray:
            X, _, _ = design(q)
            Xw = X * inv_s[:, None]
            yw = yy * inv_s
            return yw - Xw @ np.linalg.lstsq(Xw, yw, rcond=None)[0]

        z = least_squares(res_fn, q0, bounds=(lo, hi), xtol=1e-6, ftol=1e-6, gtol=1e-6, max_nfev=120)
        X, p_v, e_v = design(z.x)
        beta = np.linalg.lstsq(X * inv_s[:, None], yy * inv_s, rcond=None)[0]
        resid = yy - X @ beta
        return z.x, beta, resid, float(np.sum((resid / err) ** 2)), p_v, e_v

    best = min((solve_j(q0, 0.0) for q0 in starts), key=lambda c: c[3])
    q_cur, beta, resid, _, p_v, e_v = best
    j_cur = 0.0
    for _ in range(5):
        j_next = solve_nss_jitter(resid, err, dof)
        if abs(j_next - j_cur) < 1e-5:
            j_cur = j_next
            break
        j_cur = j_next
        q_cur, beta, resid, _, p_v, e_v = solve_j(q_cur, j_cur)

    sig_eff = np.hypot(err, j_cur)
    th0 = np.concatenate([beta, q_cur])

    def model_12(th: np.ndarray) -> np.ndarray:
        X, _, _ = design(th[9:12])
        return X @ th[:9]

    J = np.zeros((len(t), 12))
    J[:, :9] = design(q_cur)[0]
    for kk in range(3):
        dq = 1e-6
        tp_v = th0.copy(); tp_v[9 + kk] += dq
        tm_v = th0.copy(); tm_v[9 + kk] -= dq
        J[:, 9 + kk] = (model_12(tp_v) - model_12(tm_v)) / (2.0 * dq)
    JW = J / sig_eff[:, None]
    cov12 = np.linalg.pinv(JW.T @ JW)
    A, B, F, G = float(beta[5]), float(beta[6]), float(beta[7]), float(beta[8])
    a0_fit, se_a0, _, _, _, _ = vr.ti_to_campbell_and_se(A, B, F, G, cov12[5:9, 5:9])
    se_P = p_v * math.sqrt(max(0.0, float(cov12[11, 11])))

    def _e_of_q(qq: list[float]) -> float:
        nm = math.sqrt(1.0 + float(qq[0]) ** 2 + float(qq[1]) ** 2)
        return e_max * math.hypot(float(qq[0]), float(qq[1])) / nm

    ge = np.array([
        (_e_of_q([q_cur[0] + 1e-6, q_cur[1]]) - _e_of_q([q_cur[0] - 1e-6, q_cur[1]])) / 2e-6,
        (_e_of_q([q_cur[0], q_cur[1] + 1e-6]) - _e_of_q([q_cur[0], q_cur[1] - 1e-6])) / 2e-6,
    ])
    se_e = math.sqrt(max(0.0, float(ge @ cov12[9:11, 9:11] @ ge)))
    return {"P": p_v, "se_P": se_P, "e": e_v, "se_e": se_e, "a0": a0_fit, "se_a0": se_a0, "plx": float(beta[2])}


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
                        "in1s_a0": abs(fo["a0"] - a0_true) <= fo["se_a0"],
                        "in1s_P": abs(fo["P"] - p_true) <= fo["se_P"],
                        "in1s_e": abs(fo["e"] - e_true) <= fo["se_e"],
                        "se_a0_uas": fo["se_a0"] * 1000.0,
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
                "se_a0_uas_med": float(np.median(arr_se)),
                "cov1s_a0_pct": 100.0 * float(np.mean([x["in1s_a0"] for x in res[key]])),
                "cov1s_P_pct": 100.0 * float(np.mean([x["in1s_P"] for x in res[key]])),
                "cov1s_e_pct": 100.0 * float(np.mean([x["in1s_e"] for x in res[key]])),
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
            "amplitudes_uas": AMPLITUDES_UAS,
            "seed_formula": "91000 + idx_s * 61 + rep * 23 + int(a0_uas)",
        },
        "red_g145": run_cohort(red_stars, nrep=2),
        "blue_g145": run_cohort(blue_stars, nrep=2),
    }

    out_path = FIG_DATA_DIR / "injection_recovery_g145_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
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
                  f"cov_a0/P/e={tp['cov1s_a0_pct']:.0f}/{tp['cov1s_P_pct']:.0f}/{tp['cov1s_e_pct']:.0f}% (raw a0={r['cov1s_a0_pct']:.0f}%, se_a0 {r['se_a0_uas_med']:.1f}->{tp['se_a0_uas_med']:.1f})")


if __name__ == "__main__":
    main()
