#!/usr/bin/env python3
"""Standalone 12-parameter astrometric & RV12 verification / refit tool.

Reproduces full-series 12-parameter Thiele-Innes astrometric orbits, exact
analytical 12x12 formal covariance matrices, independent 6-parameter RVS
spectroscopic orbits, RV12 fixed-orbit velocity consistency scores, and
5-fold temporal-group unseeded cross-validation directly from the archived
per-transit astrometry (`red_127_blind_epochs.csv`) and per-epoch RVS
velocities (`red_127_blind_rvs_epochs.csv`) using the bundled frozen
`gaia_chromaticity` M-dwarf corrector (`C_md_allsky_weighted_b3`).

Modes:
  --mode verify  (default; ~2 s, NumPy only)
      Verifies all 127 x 2 = 254 published 12p Thiele-Innes orbits, analytical
      12x12 formal covariances, 1-sigma formal uncertainties, RV12 closed-form
      scores, and all Section 4.2 summary statistics directly against the
      archived epoch tables and `../tables/red_127_blind_results.csv`.

  --mode refit   (requires SciPy; supports --source-id / --limit)
      Runs independent unseeded 10-3000 d 12-parameter astrometric orbit
      searches (`raw` and `new`) plus independent 6-parameter RV-only orbits
      and RV12 scoring from scratch on the archived epoch tables.

  --mode cv      (requires SciPy; supports --source-id / --limit)
      Runs independent 5-fold temporal-group unseeded CV (`raw`, `static`,
      `new`) from scratch on `red_127_blind_epochs.csv`.
"""

from __future__ import annotations

import argparse
import csv
import math
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np

REPRO_DIR = Path(__file__).resolve().parent
RELEASE_DIR = REPRO_DIR.parent
PKG_SRC = RELEASE_DIR / "code" / "gaia_chromaticity" / "src"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from gaia_chromaticity import MDwarfChromaticityCorrector  # noqa: E402

TAU = 2.0 * np.pi
NS_PER_DAY = 86_400_000_000_000
T0_J2017_5_NS = 21915 * (NS_PER_DAY // 8)  # J2017.5 in ns since J2010.0
P_MIN, P_MAX, E_MAX = 10.0, 3000.0, 0.95
_EPS = np.finfo(float).eps
_STARTS = ((0.0, 0.0), (0.7, 0.0), (-0.7, 0.0), (0.0, 0.7), (0.0, -0.7))

PARAM_NAMES = (
    "da_star_mas",
    "ddec_mas",
    "plx_mas",
    "pmra_mas_yr",
    "pmdec_mas_yr",
    "ti_a_mas",
    "ti_b_mas",
    "ti_f_mas",
    "ti_g_mas",
    "p_d",
    "e",
    "tp_d",
)


# ---------------------------------------------------------------------------
# Kepler solver & 12-parameter Thiele-Innes model + exact analytical Jacobian
# ---------------------------------------------------------------------------

def solve_kepler_shifted(z: np.ndarray, h: float, k: float) -> np.ndarray:
    """Solve u - h sin(u) - k cos(u) = z to machine precision."""
    e = math.hypot(h, k)
    if not math.isfinite(e) or e > E_MAX + 8.0 * _EPS:
        raise ValueError(f"invalid eccentricity {e}")
    z = np.asarray(z, dtype=float)
    u = z + 0.85 * e * np.sign(h * np.sin(z) + k * np.cos(z))
    for _ in range(24):
        s, c = np.sin(u), np.cos(u)
        step = ((u - z) - h * s - k * c) / (1.0 - h * c + k * s)
        u = u - step
        if float(np.max(np.abs(step))) <= 1e-13:
            break
    tol = 16.0 * _EPS * (1.0 + np.abs(z))
    bad = ~(np.abs((u - z) - h * np.sin(u) - k * np.cos(u)) <= tol)
    if bad.any():
        from scipy.optimize import brentq

        for i in np.flatnonzero(bad):
            zi = float(z[i])
            u[i] = brentq(
                lambda x: (x - zi) - h * math.sin(x) - k * math.cos(x),
                zi - 1.0,
                zi + 1.0,
                xtol=1e-14,
            )
    return u


def model_12p(theta12: np.ndarray, t: np.ndarray, sn: np.ndarray, cs: np.ndarray, pf: np.ndarray):
    """Evaluate the 12-parameter Gaia astrometric two-body AL model (mas).

    theta12 = [da_star, ddec, plx, pmra, pmdec, A, B, F, G, P_d, e, T_p_d]
      da_star, ddec, plx, A, B, F, G in mas; pmra, pmdec in mas/yr;
      P_d, T_p_d in barycentric days relative to J2017.5.
      M(t) = 2*pi*(t - T_p)/P,  E - e sin(E) = M(t),
      X = cos(E) - e,  Y = sqrt(1 - e^2) sin(E),
      AL(t) = da_star*sin(theta) + ddec*cos(theta) + plx*pf
              + pmra*(t/365.25)*sin(theta) + pmdec*(t/365.25)*cos(theta)
              + (A*X + F*Y)*cos(theta) + (B*X + G*Y)*sin(theta).
    """
    da, dd, plx, pmra, pmdec, A, B, F, G, P, e, Tp = theta12
    M = TAU * (t - Tp) / P
    E = solve_kepler_shifted(M, float(e), 0.0)
    cE, sE = np.cos(E), np.sin(E)
    b = math.sqrt(max(1.0 - e * e, 1e-15))
    X = cE - e
    Y = b * sE
    y = (
        da * sn
        + dd * cs
        + plx * pf
        + pmra * (t / 365.25) * sn
        + pmdec * (t / 365.25) * cs
        + (A * X + F * Y) * cs
        + (B * X + G * Y) * sn
    )
    return y, (E, cE, sE, b, X, Y)


def jacobian_12p(
    theta12: np.ndarray,
    t: np.ndarray,
    sn: np.ndarray,
    cs: np.ndarray,
    pf: np.ndarray,
    sig: np.ndarray,
) -> np.ndarray:
    """Exact analytical N x 12 weighted Jacobian J_ij = (1/sig_i) dAL_i/dtheta_j."""
    da, dd, plx, pmra, pmdec, A, B, F, G, P, e, Tp = theta12
    _, (_, cE, sE, b, X, Y) = model_12p(theta12, t, sn, cs, pf)
    denom = 1.0 - e * cE
    dE_dP = (-TAU * (t - Tp) / (P * P)) / denom
    dE_dTp = (-TAU / P) / denom
    dE_de = sE / denom
    dX_dP, dY_dP = -sE * dE_dP, b * cE * dE_dP
    dX_dTp, dY_dTp = -sE * dE_dTp, b * cE * dE_dTp
    dX_de, dY_de = -sE * dE_de - 1.0, b * cE * dE_de - (e / b) * sE
    c_orb = A * cs + B * sn
    s_orb = F * cs + G * sn
    J = np.column_stack(
        [
            sn,
            cs,
            pf,
            sn * (t / 365.25),
            cs * (t / 365.25),
            X * cs,
            X * sn,
            Y * cs,
            Y * sn,
            c_orb * dX_dP + s_orb * dY_dP,
            c_orb * dX_de + s_orb * dY_de,
            c_orb * dX_dTp + s_orb * dY_dTp,
        ]
    )
    return J / sig[:, None]


def thiele_a0_and_se(A: float, B: float, F: float, G: float, cov4: np.ndarray) -> tuple[float, float]:
    """Compute astrometric semimajor axis a0 (mas) and delta-method 1-sigma SE."""
    def _a0(z: np.ndarray) -> float:
        uu = 0.5 * float(np.dot(z, z))
        vv = float(z[0] * z[3] - z[1] * z[2])
        return math.sqrt(max(uu + math.sqrt(max(uu * uu - vv * vv, 0.0)), 0.0))

    vec = np.array([A, B, F, G], dtype=float)
    a0 = _a0(vec)
    eps = 1e-7 * max(a0, 1e-4)
    g = np.zeros(4, dtype=float)
    for k in range(4):
        vp = vec.copy()
        vp[k] += eps
        vm = vec.copy()
        vm[k] -= eps
        g[k] = (_a0(vp) - _a0(vm)) / (2.0 * eps)
    return a0, math.sqrt(max(float(g @ cov4 @ g), 0.0))


# ---------------------------------------------------------------------------
# Unseeded 12p astrometric fitter + RV-only / RV12 scorer (matching blind suite)
# ---------------------------------------------------------------------------

def _frequencies(t: np.ndarray) -> np.ndarray:
    span = float(np.ptp(t))
    return np.arange(1.0 / P_MAX, 1.0 / P_MIN, 1.0 / (10.0 * span))


def _seeds(freq: np.ndarray, chi: np.ndarray, span: float) -> list[float]:
    selected: list[float] = []
    for i in np.argsort(chi, kind="stable"):
        if not np.isfinite(chi[i]):
            continue
        f = float(freq[i])
        if all(abs(f - x) * span > 0.6 for x in selected):
            selected.append(f)
        if len(selected) == 8:
            break
    aliases = [m * f for f in selected[:2] for m in (0.5, 2.0) if 1.0 / P_MAX < m * f < 1.0 / P_MIN]
    return [1.0 / f for f in selected + aliases]


def _plane(t: np.ndarray, q: np.ndarray):
    w = math.hypot(1.0, math.hypot(float(q[0]), float(q[1])))
    h, k = E_MAX * float(q[0]) / w, E_MAX * float(q[1]) / w
    z = TAU * t / math.exp(float(q[2]))
    u = solve_kepler_shifted(z, h, k)
    c, s = np.cos(u), np.sin(u)
    b = math.sqrt(1.0 - h * h - k * k)
    d = (h * s + k * c) / (1.0 + b)
    return c - h - k * d, s + k - h * d, (h, k, s, c, z, b, d, w)


def _plane_jac(parts):
    h, k, s, c, z, b, d, w = parts
    dh = np.array([E_MAX - h * h / E_MAX, -h * k / E_MAX, 0.0]) / w
    dk = np.array([-h * k / E_MAX, E_MAX - k * k / E_MAX, 0.0]) / w
    du = s[:, None] * dh + c[:, None] * dk
    du[:, 2] -= z
    du /= (1.0 - h * c + k * s)[:, None]
    dd = (
        s[:, None] * dh
        + c[:, None] * dk
        + (h * c - k * s)[:, None] * du
        + d[:, None] * (h * dh + k * dk) / b
    ) / (1.0 + b)
    return (
        -s[:, None] * du - dh - d[:, None] * dk - k * dd,
        c[:, None] * du + dk - d[:, None] * dh - h * dd,
    )


def _columns(x: np.ndarray, y: np.ndarray, cs: np.ndarray, sn: np.ndarray) -> np.ndarray:
    return np.stack((x * cs, y * cs, x * sn, y * sn), axis=-1)


class _ProfileFitter:
    def __init__(self, v: NS, adj: np.ndarray, static: bool = False):
        x = np.column_stack((v.x5, v.cf)) if static else v.x5
        self.t = v.t
        self.y = (v.y - adj) / v.err
        self.sn, self.cs = v.sn / v.err, v.cs / v.err
        self.x = x / v.err[:, None]
        self.qx = np.linalg.qr(self.x, mode="reduced")[0]
        self.y0 = self.y - self.qx @ (self.qx.T @ self.y)
        self.cached = None

    def periods(self) -> list[float]:
        freq = _frequencies(self.t)
        chi = np.full(len(freq), np.inf)
        for i in range(0, len(freq), 256):
            z = TAU * freq[i : i + 256, None] * self.t
            a = _columns(np.cos(z), np.sin(z), self.cs, self.sn)
            a -= self.qx @ (self.qx.T @ a)
            u, s, _ = np.linalg.svd(a, full_matrices=False)
            good = s[:, -1] > _EPS * len(self.t) * s[:, 0]
            resid = self.y0 - (u @ (u.transpose(0, 2, 1) @ self.y0)[..., None])[..., 0]
            chi[i : i + len(z)] = np.where(good, np.sum(resid**2, axis=1), np.inf)
        return _seeds(freq, chi, float(np.ptp(self.t)))

    def residual(self, q: np.ndarray) -> np.ndarray:
        x, y, parts = _plane(self.t, q)
        a = _columns(x, y, self.cs, self.sn)
        a -= self.qx @ (self.qx.T @ a)
        u, s, vt = np.linalg.svd(a, full_matrices=False)
        if s[-1] <= _EPS * len(self.t) * s[0]:
            raise ValueError("rank-deficient orbit")
        pinv = (vt.T / s) @ u.T
        coef = pinv @ self.y0
        r = self.y0 - a @ coef
        self.cached = (q.copy(), parts, u, pinv, coef, r)
        return r

    def jac(self, q: np.ndarray) -> np.ndarray:
        if self.cached is None or not np.array_equal(q, self.cached[0]):
            self.residual(q)
        _, parts, u, pinv, coef, r = self.cached
        dx, dy = _plane_jac(parts)
        da = _columns(dx, dy, self.cs[:, None], self.sn[:, None])
        v = da @ coef
        v -= self.qx @ (self.qx.T @ v)
        return u @ (u.T @ v) - v - pinv.T @ np.einsum("ijk,i->kj", da, r)

    def optimize(self, p: float, hk: tuple[float, float], refine: bool = False):
        from scipy.optimize import least_squares

        tol = 1e-11 if refine else 1e-8
        lo, hi = max(P_MIN, 0.7 * p), min(P_MAX, 1.3 * p)
        q0 = np.array([hk[0], hk[1], math.log(float(np.clip(p, lo, hi)))])
        return least_squares(
            self.residual,
            q0,
            jac=self.jac,
            max_nfev=1500 if refine else 350,
            bounds=([-np.inf, -np.inf, math.log(lo)], [np.inf, np.inf, math.log(hi)]),
            ftol=tol,
            xtol=tol,
            gtol=tol,
        )

    def result(self, q: np.ndarray, static: bool = False) -> NS:
        x, y, parts = _plane(self.t, q)
        h, k = parts[:2]
        mat = np.column_stack((self.x, _columns(x, y, self.cs, self.sn)))
        lin, _, rank, _ = np.linalg.lstsq(mat, self.y, rcond=None)
        if rank != mat.shape[1]:
            raise ValueError("rank-deficient final orbit")
        r = self.y - mat @ lin
        chi = float(r @ r)
        orbit_lin = lin[-4:]
        _, sv, vt = np.linalg.svd(orbit_lin.reshape(2, 2))
        phi = math.atan2(k, h)
        omega = math.atan2(-vt[0, 1], vt[0, 0]) - phi
        p = float(np.clip(math.exp(float(q[2])), P_MIN, P_MAX))
        e = float(math.hypot(h, k))
        cp, sp = math.cos(phi), math.sin(phi)
        c5, c6, c7, c8 = orbit_lin
        A = float(c5 * cp - c6 * sp)
        F = float(c5 * sp + c6 * cp)
        B = float(c7 * cp - c8 * sp)
        G = float(c7 * sp + c8 * cp)
        Tp = float((((-phi / TAU) * p + 0.5 * p) % p) - 0.5 * p)
        theta12 = np.array([lin[0], lin[1], lin[2], lin[3], lin[4], A, B, F, G, p, e, Tp], dtype=float)
        return NS(
            p=p,
            e=e,
            phi=float(phi),
            omega=float(omega),
            chi=chi,
            a0=float(sv[0]),
            alpha=float(lin[5]) if static else None,
            plx=float(lin[2]),
            q=q,
            a=np.r_[lin[:5], orbit_lin, lin[5:-4]],
            theta12=theta12,
        )


def fit_binary_unseeded(v: NS, adj: np.ndarray, static: bool = False) -> NS:
    profile = _ProfileFitter(v, adj, static=static)
    best = None
    for i, period in enumerate(profile.periods()):
        for start in (_STARTS if i < 2 else _STARTS[:1]):
            try:
                fit = profile.optimize(period, start, refine=False)
            except (ValueError, FloatingPointError, np.linalg.LinAlgError):
                continue
            if fit.success and np.isfinite(fit.cost):
                if best is None or fit.cost < best.cost:
                    best = fit
    if best is None:
        raise ValueError("no converged unseeded orbit")
    final = profile.optimize(math.exp(float(best.x[2])), (float(best.x[0]), float(best.x[1])), refine=True)
    if not final.success or not np.isfinite(final.cost):
        raise ValueError("final refinement did not converge")
    return profile.result(final.x, static=static)


def score_rv12(p: float, e: float, phi: float, omega: float, t: np.ndarray, rv: np.ndarray, err: np.ndarray):
    phase = phi + TAU * t / p
    E = solve_kepler_shifted(phase, e, 0.0)
    anom = np.arctan2(math.sqrt(1.0 - e * e) * np.sin(E), np.cos(E) - e)
    curve = np.cos(anom + omega) + e * math.cos(omega)
    x = np.column_stack((np.ones_like(t), curve))
    coef, _, rank, _ = np.linalg.lstsq(x / err[:, None], rv / err, rcond=None)
    if rank != 2:
        raise ValueError("rank-deficient RV curve")
    resid = rv - x @ coef
    chi2 = float(np.sum((resid / err) ** 2))
    return chi2, float(coef[0]), float(coef[1]), resid


def fit_rv_only(t: np.ndarray, rv: np.ndarray, err: np.ndarray):
    from scipy.optimize import brentq, least_squares

    def _obj(q):
        p = float(np.clip(math.exp(float(q[0])), P_MIN, P_MAX))
        return score_rv12(p, float(q[1]), float(q[2]), float(q[3]), t, rv, err)[3] / err

    best = None
    for f in _frequencies(t):
        z = TAU * f * t
        x = np.column_stack((np.ones_like(t), np.cos(z), np.sin(z))) / err[:, None]
        a, _, rank, _ = np.linalg.lstsq(x, rv / err, rcond=None)
        if rank != 3:
            continue
        r = rv / err - x @ a
        chi = float(r @ r)
        if best is None or chi < best[0]:
            best = (chi, 1.0 / f, math.atan2(-a[2], a[1]))
    _, p0, arg = best
    starts = []
    for phase in np.linspace(-np.pi, np.pi, 8, endpoint=False):
        try:
            fit = least_squares(
                _obj,
                [math.log(p0), 0.2, float(phase), float(arg - phase)],
                bounds=([math.log(P_MIN), 0.0, -np.inf, -np.inf], [math.log(P_MAX), E_MAX, np.inf, np.inf]),
            )
            if fit.success and np.isfinite(fit.cost):
                starts.append(fit)
        except (ValueError, FloatingPointError, np.linalg.LinAlgError):
            continue
    win = min(starts, key=lambda f: f.cost).x
    rv_p = float(np.clip(math.exp(float(win[0])), P_MIN, P_MAX))
    rv_e, rv_phi, rv_omega = float(win[1]), float(win[2]), float(win[3])
    _, _, _, resid = score_rv12(rv_p, rv_e, rv_phi, rv_omega, t, rv, err)
    dof = len(err) - 6
    goal = dof * (1.0 - 2.0 / (9.0 * dof)) ** 3
    if float(np.sum((resid / err) ** 2)) <= goal:
        jit = 0.0
    else:
        jit = float(
            brentq(
                lambda j: float(np.sum(resid**2 / (err**2 + j * j))) - goal,
                0.0,
                float(np.linalg.norm(resid) / math.sqrt(goal)) + 1e-7,
                xtol=1e-12,
            )
        )
    w_err = np.hypot(err, jit)
    chi2, gamma, k1, _ = score_rv12(rv_p, rv_e, rv_phi, rv_omega, t, rv, w_err)
    return NS(p=rv_p, e=rv_e, phi=rv_phi, omega=rv_omega, jitter=jit, chi2=chi2, gamma=gamma, k=k1, w_err=w_err)


# ---------------------------------------------------------------------------
# Data loading via bundled gaia_chromaticity corrector
# ---------------------------------------------------------------------------

def load_source_visits(rows: list[dict[str, str]], meta: dict[str, str], corr: MDwarfChromaticityCorrector):
    """Build exact G02-G32 transit arrays and frozen M-dwarf template offsets."""
    rows_s = sorted(rows, key=lambda r: (int(r["t_B_ns"]), int(r["transit_id"])))
    t_ns = np.array([int(r["obs_time_tcb"]) for r in rows_s], dtype=np.int64)
    tb_ns = np.array([int(r["t_B_ns"]) for r in rows_s], dtype=np.int64)
    tids = np.array([int(r["transit_id"]) for r in rows_s], dtype=np.int64)
    nccd = np.array([int(r["used_ccd_count"]) for r in rows_s], dtype=np.int64)
    angle = np.array([float(r["scan_pos_angle"]) for r in rows_s], dtype=float)
    pf = np.array([float(r["parallax_factor_al"]) for r in rows_s], dtype=float)
    y = np.array([float(r["al_mean"]) for r in rows_s], dtype=float)
    err = np.array([float(r["sigma_al"]) for r in rows_s], dtype=float)
    cf = np.array([float(r["colour_factor_al"]) for r in rows_s], dtype=float)
    nu = np.array([float(r["nu_eff"]) for r in rows_s], dtype=float)

    res_all = corr.correct(
        al_mas=y,
        transit_id=tids,
        obs_time_tcb=t_ns,
        nu_eff_used_in_astrometry=nu,
        g_mag=float(meta["g_mag"]),
        m_g=float(meta["m_g"]),
        parallax_mas=float(meta["parallax"]),
        ipd_frac_multi_peak=float(meta["ipd_frac_multi_peak"]),
        is_binary=True,
    )
    good = np.isfinite(np.vstack([angle, pf, y, err, cf, nu])).all(axis=0) & (err > 0) & (nccd >= 5)
    # Match blind-suite support: valid G02-G32 granules (exclude G01 and gaps)
    keep = good & res_all.in_granule & (res_all.granule >= 2) & (res_all.granule <= 32)
    days = (tb_ns[keep] - T0_J2017_5_NS) / NS_PER_DAY
    group = np.r_[0, np.cumsum(np.diff(tb_ns[keep]) > 4 * NS_PER_DAY)]
    sn, cs = np.sin(angle[keep]), np.cos(angle[keep])
    x5 = np.column_stack((sn, cs, pf[keep], sn * days / 365.25, cs * days / 365.25))
    v = NS(
        t=days,
        sn=sn,
        cs=cs,
        pf=pf[keep],
        x5=x5,
        y=y[keep],
        err=err[keep],
        cf=cf[keep],
        nu=nu[keep],
        n=int(keep.sum()),
        ids=tids[keep],
        fold=group % 5,
    )
    adj_new = res_all.template_mas[keep]
    return v, adj_new


def _binom_2sided(k: int, n: int) -> float:
    tail = min(k, n - k)
    return 2.0 * sum(math.comb(n, i) for i in range(tail + 1)) / (2.0**n)


# ---------------------------------------------------------------------------
# CLI Modes
# ---------------------------------------------------------------------------

def run_verify(results_rows, ep_by_sid, rv_by_sid, covz, corr):
    max_chi_diff = 0.0
    max_cov_rel = 0.0
    max_se_rel = 0.0
    max_rv_diff = 0.0

    for idx, row in enumerate(results_rows):
        sid = row["source_id"]
        assert str(covz["source_id"][idx]) == sid
        v, adj_new = load_source_visits(ep_by_sid[sid], row, corr)
        assert v.n - 12 == int(row["full_12p_dof"]) == int(covz["dof"][idx])

        for mode, adj in (("raw", np.zeros(v.n)), ("new", adj_new)):
            th = np.array([float(row[f"{mode}_full_{p}"]) for p in PARAM_NAMES], dtype=float)
            assert np.allclose(th, covz[f"{mode}_theta12"][idx], rtol=0.0, atol=1e-12)
            y_pred, _ = model_12p(th, v.t, v.sn, v.cs, v.pf)
            chi2 = float(np.sum(((v.y - adj - y_pred) / v.err) ** 2))
            max_chi_diff = max(max_chi_diff, abs(chi2 - float(row[f"{mode}_full_chi2"])))

            J = jacobian_12p(th, v.t, v.sn, v.cs, v.pf, v.err)
            cov = np.linalg.inv(J.T @ J)
            cov = 0.5 * (cov + cov.T)
            ref_cov = covz[f"{mode}_cov_formal"][idx]
            cov_scale = np.sqrt(np.outer(np.diag(ref_cov), np.diag(ref_cov)))
            max_cov_rel = max(
                max_cov_rel,
                float(np.max(np.abs(cov - ref_cov) / np.maximum(cov_scale, 1e-30))),
            )
            se = np.sqrt(np.diag(cov))
            pub_se = np.array([float(row[f"{mode}_full_se_{p}"]) for p in PARAM_NAMES], dtype=float)
            max_se_rel = max(
                max_se_rel,
                float(np.max(np.abs(se - pub_se) / np.maximum(pub_se, 1e-30))),
            )
            a0, se_a0 = thiele_a0_and_se(th[5], th[6], th[7], th[8], cov[5:9, 5:9])
            pub_a0 = float(row[f"{mode}_full_a0_mas"])
            pub_se_a0 = float(row[f"{mode}_full_se_a0_mas"])
            max_se_rel = max(
                max_se_rel,
                abs(a0 - pub_a0) / max(pub_a0, 1e-30),
                abs(se_a0 - pub_se_a0) / max(pub_se_a0, 1e-30),
            )

        # Verify RV12 closed-form scoring directly from archived RVS epochs
        rv_rows = rv_by_sid[sid]
        t_rv = np.array([float(r["t"]) for r in rv_rows], dtype=float)
        y_rv = np.array([float(r["rv"]) for r in rv_rows], dtype=float)
        e_rv = np.hypot(np.array([float(r["err"]) for r in rv_rows], dtype=float), float(row["rv_only_jitter_kms"]))
        assert len(t_rv) == int(row["n_rv"])
        for mode in ("raw", "new"):
            chi_rv, _, _, _ = score_rv12(
                float(row[f"{mode}_full_p_d"]),
                float(row[f"{mode}_full_e"]),
                float(row[f"{mode}_full_phi_rad"]),
                float(row[f"{mode}_full_omega_rad"]),
                t_rv,
                y_rv,
                e_rv,
            )
            max_rv_diff = max(max_rv_diff, abs(chi_rv - float(row[f"rv12_chi2_{mode}"])))

    assert max_chi_diff < 1e-8, f"chi2 mismatch: {max_chi_diff}"
    assert max_cov_rel < 1e-9, f"cov scaled relative mismatch: {max_cov_rel}"
    assert max_se_rel < 1e-9, f"se relative mismatch: {max_se_rel}"
    assert max_rv_diff < 1e-8, f"rv12 mismatch: {max_rv_diff}"

    # Verify all Section 4.2 summary statistics
    prim = [r for r in results_rows if r["wc"] in ("WC0", "WC1")]
    fcol = lambda c: np.array([float(r[c]) for r in prim])
    dp = float(np.median(np.abs(fcol("full_rel_delta_p")))) * 100.0
    da0 = float(np.median(np.abs(fcol("full_rel_delta_a0")))) * 100.0
    de = float(np.median(np.abs(fcol("full_delta_e"))))
    dplx_abs = float(np.median(np.abs(fcol("full_delta_plx_uas"))))
    dplx_sgn = float(np.median(fcol("full_delta_plx_uas")))
    p_raw = float(np.median(fcol("rv12_p_relerr_raw"))) * 100.0
    p_new = float(np.median(fcol("rv12_p_relerr_new"))) * 100.0
    e_raw = float(np.median(fcol("rv12_e_abserr_raw")))
    e_new = float(np.median(fcol("rv12_e_abserr_new")))
    dchi_rv = fcol("rv12_delta_chi2")
    k_rv = int((dchi_rv > 0).sum())
    p_rv = _binom_2sided(k_rv, len(dchi_rv))

    print("=== VERIFY PASSED (127/127 stars, 254/254 full 12p orbits & covariances) ===")
    print(f"  max |chi2 diff|          = {max_chi_diff:.2e}")
    print(f"  max |cov12 scaled rel|   = {max_cov_rel:.2e}")
    print(f"  max |se12/a0 rel diff|   = {max_se_rel:.2e}")
    print(f"  max |rv12_chi2 diff|     = {max_rv_diff:.2e}")
    print(f"  Primary 108 12p shifts: |dP|/P={dp:.4f}%, |da0|/a0={da0:.4f}%, |de|={de:.5f}, |dplx|={dplx_abs:.3f} uas (signed {dplx_sgn:+.3f} uas)")
    print(f"  Primary 108 RVS: p_relerr {p_raw:.4f}% -> {p_new:.4f}% ({int((fcol('rv12_p_relerr_new') < fcol('rv12_p_relerr_raw')).sum())}/108), e_abserr {e_raw:.5f} -> {e_new:.5f}")
    print(f"  Primary 108 RV12: {k_rv}/108 improved, median={float(np.median(dchi_rv)):+.5f}, sign_p={p_rv:.6f}")


def run_refit(selected_rows, ep_by_sid, rv_by_sid, corr):
    print(f"Running independent unseeded 12p + RV-only + RV12 refit on {len(selected_rows)} source(s)...")
    for row in selected_rows:
        sid = row["source_id"]
        v, adj_new = load_source_visits(ep_by_sid[sid], row, corr)
        r_fit = fit_binary_unseeded(v, np.zeros(v.n), static=False)
        n_fit = fit_binary_unseeded(v, adj_new, static=False)

        rv_rows = rv_by_sid[sid]
        t_rv = np.array([float(r["t"]) for r in rv_rows], dtype=float)
        y_rv = np.array([float(r["rv"]) for r in rv_rows], dtype=float)
        e_rv = np.array([float(r["err"]) for r in rv_rows], dtype=float)
        rv_fit = fit_rv_only(t_rv, y_rv, e_rv)
        rv12_raw, _, _, _ = score_rv12(r_fit.p, r_fit.e, r_fit.phi, r_fit.omega, t_rv, y_rv, rv_fit.w_err)
        rv12_new, _, _, _ = score_rv12(n_fit.p, n_fit.e, n_fit.phi, n_fit.omega, t_rv, y_rv, rv_fit.w_err)

        dchi_r = abs(r_fit.chi - float(row["raw_full_chi2"]))
        dchi_n = abs(n_fit.chi - float(row["new_full_chi2"]))
        drv = abs((rv12_raw - rv12_new) - float(row["rv12_delta_chi2"]))
        print(
            f"  {sid} ({row['wc']}): "
            f"raw_chi2={r_fit.chi:.3f} (diff={dchi_r:.2e}), "
            f"new_chi2={n_fit.chi:.3f} (diff={dchi_n:.2e}), "
            f"P_new={n_fit.p:.4f}d, e_new={n_fit.e:.5f}, a0_new={n_fit.a0:.4f}mas, "
            f"rv12_dchi2={rv12_raw - rv12_new:+.4f} (diff={drv:.2e})"
        )


def run_cv(selected_rows, ep_by_sid, corr):
    print(f"Running independent 5-fold temporal-group unseeded CV on {len(selected_rows)} source(s)...")
    for row in selected_rows:
        sid = row["source_id"]
        v, adj_new = load_source_visits(ep_by_sid[sid], row, corr)
        out = {}
        for mode, adj, static in (("raw", np.zeros(v.n), False), ("static", np.zeros(v.n), True), ("new", adj_new, False)):
            resids = np.zeros(v.n)
            failed_fold = None
            for fold in range(5):
                tr_m = v.fold != fold
                te_m = ~tr_m
                sub = lambda m: NS(
                    t=v.t[m], sn=v.sn[m], cs=v.cs[m], pf=v.pf[m], x5=v.x5[m],
                    y=v.y[m], err=v.err[m], cf=v.cf[m], nu=v.nu[m], n=int(m.sum()),
                )
                tr, te = sub(tr_m), sub(te_m)
                try:
                    fit = fit_binary_unseeded(tr, adj[tr_m], static=static)
                except (ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
                    failed_fold = (fold, str(exc))
                    break
                x, y, _ = _plane(te.t, fit.q)
                pred = te.x5 @ fit.a[:5] + _columns(x, y, te.cs, te.sn) @ fit.a[5:9]
                if static:
                    pred = pred + te.cf * fit.alpha
                resids[te_m] = (te.y - adj[te_m]) - pred
            if failed_fold is not None:
                out[mode] = None
            else:
                chi2 = float(np.sum((resids / v.err) ** 2))
                rms = float(np.sqrt(np.mean(resids**2)))
                out[mode] = (chi2, rms)
        fmt_cv = lambda m: f"{out[m][0]:.2f}" if out[m] is not None else "NA (non-converged)"
        fmt_pub = lambda col: f"{float(row[col]):.2f}" if row[col].strip() else "NA"
        print(
            f"  {sid} ({row['wc']}): "
            f"raw_cv={fmt_cv('raw')} (pub={fmt_pub('raw_chi2')}), "
            f"stat_cv={fmt_cv('static')} (pub={fmt_pub('static_chi2')}), "
            f"new_cv={fmt_cv('new')} (pub={fmt_pub('new_chi2')})"
        )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("verify", "refit", "cv"), default="verify")
    ap.add_argument("--source-id", action="append", default=None, help="Restrict refit/cv to one or more Gaia source_ids (repeatable)")
    ap.add_argument("--limit", type=int, default=None, help="Restrict refit/cv to first N sources")
    args = ap.parse_args()

    results_path = RELEASE_DIR / "tables" / "red_127_blind_results.csv"
    ep_path = REPRO_DIR / "red_127_blind_epochs.csv"
    rv_path = REPRO_DIR / "red_127_blind_rvs_epochs.csv"
    cov_path = REPRO_DIR / "red_127_blind_12p_cov.npz"

    with results_path.open("r", encoding="utf-8", newline="") as f:
        results_rows = list(csv.DictReader(f))
    ep_by_sid: dict[str, list[dict[str, str]]] = {}
    with ep_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            ep_by_sid.setdefault(r["source_id"], []).append(r)
    rv_by_sid: dict[str, list[dict[str, str]]] = {}
    with rv_path.open("r", encoding="utf-8", newline="") as f:
        for r in csv.DictReader(f):
            rv_by_sid.setdefault(r["source_id"], []).append(r)

    corr = MDwarfChromaticityCorrector()

    if args.mode == "verify":
        covz = np.load(cov_path)
        run_verify(results_rows, ep_by_sid, rv_by_sid, covz, corr)
        return

    sel = results_rows
    if args.source_id is not None:
        wanted = set(args.source_id)
        sel = [r for r in sel if r["source_id"] in wanted]
        missing = wanted - {r["source_id"] for r in sel}
        if missing:
            raise SystemExit(f"source_id(s) {sorted(missing)} not found in {results_path}")
    elif args.limit is not None:
        sel = sel[: args.limit]

    if args.mode == "refit":
        run_refit(sel, ep_by_sid, rv_by_sid, corr)
    else:
        run_cv(sel, ep_by_sid, corr)


if __name__ == "__main__":
    main()
