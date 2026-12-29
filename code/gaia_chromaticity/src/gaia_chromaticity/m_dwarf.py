"""Frozen red-end M-dwarf v1.0 corrector.

The production model is ``C_md_allsky_weighted_b3``.  Reception time is used
for granule/tau assignment, while barycentric time is exposed separately for
astrometric or orbital work.  The red template does not tau-clip predictions.
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from .blue import (
    _parse_g_class,
    _parse_ipd_value,
    _parse_optional_scalar_float,
    _parse_quality_mask,
    _to_float64_1d,
    _to_int64_1d_with_mask,
)
from .core import (
    ArtifactIntegrityError,
    DATA_DIR,
    EXPECTED_MD_SHA256,
    WC1_G_CLASS,
    assign_granule_and_tau,
    compute_bary_day_j2015,
    decode_fov_from_transit_id,
    obs_time_tcb_to_obmt_recv,
    sha256_file,
    verify_bundled_artifacts,
)

MD_TEMPLATE_NAME = "C_md_allsky_weighted_b3"
MD_TEMPLATE_VERSION = "v1.0"
MD_NU_REF = 1.31
MD_NU_CLIP = (1.24, 1.36)
MD_DOMAIN_G = (9.5, 15.8)
MD_CORE_G = 13.05
MD_MIN_MG = 7.5
MD_MIN_PARALLAX_MAS = 1.0
MD_MIN_G02_G32_TRANSITS = 6
MD_GAP_MODE = "fixed_red_no_clip"

M_DWARF_MODULE_STATUS = "frozen"

FAILURE_IPD_NULL_OR_NAN = "IPD_NULL_OR_NAN"
FAILURE_IPD_NONZERO = "IPD_NONZERO"
FAILURE_NON_FINITE_INPUT = "NON_FINITE_INPUT"
FAILURE_G_OUT_OF_DOMAIN = "G_OUT_OF_DOMAIN"
FAILURE_MG_OR_PARALLAX_OUT_OF_DOMAIN = "MG_OR_PARALLAX_OUT_OF_DOMAIN"
FAILURE_MG_OR_PARALLAX_MISSING = "MG_OR_PARALLAX_MISSING"
FAILURE_NU_OUT_OF_DOMAIN = "NU_OUT_OF_DOMAIN"
FAILURE_CATALOG_RISK_FLAGGED = "CATALOG_RISK_FLAGGED"
FAILURE_INSUFFICIENT_G02_G32_SUPPORT = "INSUFFICIENT_G02_G32_SUPPORT"
FAILURE_BINARY_REQUIRES_PER_EPOCH_NU_EFF = "BINARY_REQUIRES_PER_EPOCH_NU_EFF"
FAILURE_WC0_WARNING = "WC0_OUTSIDE_CORE"

HARD_REJECT_CODES = frozenset({FAILURE_IPD_NULL_OR_NAN, FAILURE_IPD_NONZERO, FAILURE_BINARY_REQUIRES_PER_EPOCH_NU_EFF})


def _load_boundaries(path: Path) -> tuple[np.ndarray, np.ndarray]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    rows = doc.get("granules") if isinstance(doc, dict) else None
    if not isinstance(rows, list) or len(rows) != 32:
        raise ArtifactIntegrityError("granule_boundaries_b3.json must contain 32 granules")
    start = np.full(32, np.nan, dtype=np.float64)
    stop = np.full(32, np.nan, dtype=np.float64)
    for row in rows:
        g = int(str(row["id"]).lstrip("Gg"))
        if not 1 <= g <= 32:
            raise ArtifactIntegrityError(f"Invalid red granule id {row['id']!r}")
        start[g - 1] = float(row["obmt_beg"])
        stop[g - 1] = float(row["obmt_end"])
    if not np.all(np.isfinite(start)) or not np.all(np.isfinite(stop)) or not np.all(start < stop):
        raise ArtifactIntegrityError("Invalid red granule boundary values")
    return start, stop


@dataclass
class MDwarfCorrectionResult:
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
    template_name: str = MD_TEMPLATE_NAME
    template_version: str = MD_TEMPLATE_VERSION
    time_input: str = "obs_time_tcb_int64"

    def to_dict(self, *, include_arrays: bool = True, json_safe: bool = False) -> dict[str, Any]:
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
        }
        if include_arrays:
            payload.update({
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
                "bary_day_j2015": None if self.bary_day_j2015 is None else self.bary_day_j2015.tolist(),
            })
        if json_safe:
            from .core import sanitize_json_value
            return sanitize_json_value(payload)
        return payload


class MDwarfChromaticityCorrector:
    """Safe corrector for the frozen red-end M-dwarf template.

    WC0 targets in ``9.5 <= G < 13.05`` are corrected with an explicit warning
    mode because they are a validation/application layer outside the WC1 core.
    Other domain failures keep the raw AL values and expose the diagnostic
    subtraction separately.
    """

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        npz_path: str | Path | None = None,
        tau_bounds_path: str | Path | None = None,
        agis_intervals_path: str | Path | None = None,
        granule_boundaries_path: str | Path | None = None,
        metadata_path: str | Path | None = None,
        verify_sha256: bool = True,
        tau_clip_frac_max: float = 0.0,
        min_g02_g32_transits: int = MD_MIN_G02_G32_TRANSITS,
        min_wc1_frac: float = 0.0,
    ) -> None:
        if min_g02_g32_transits < 1:
            raise ValueError("min_g02_g32_transits must be >= 1")
        base = Path(data_dir) if data_dir is not None else DATA_DIR
        resolved_npz = Path(npz_path) if npz_path is not None else base / f"{MD_TEMPLATE_NAME}.npz"
        resolved_bounds = Path(granule_boundaries_path) if granule_boundaries_path is not None else (
            Path(agis_intervals_path) if agis_intervals_path is not None else base / "granule_boundaries_b3.json"
        )
        resolved_meta = Path(metadata_path) if metadata_path is not None else base / f"{MD_TEMPLATE_NAME}_metadata.json"
        self.data_dir = base
        self.artifact_paths = {"npz": resolved_npz, "granule_boundaries_json": resolved_bounds, "metadata_json": resolved_meta}
        self.sha256_verified = bool(verify_sha256)
        if verify_sha256:
            if npz_path is None and tau_bounds_path is None and agis_intervals_path is None and granule_boundaries_path is None and metadata_path is None:
                verify_bundled_artifacts("m_dwarf", data_dir=base, strict=True)
            else:
                for name, path in (("C_md_allsky_weighted_b3.npz", resolved_npz), ("granule_boundaries_b3.json", resolved_bounds), ("C_md_allsky_weighted_b3_metadata.json", resolved_meta)):
                    if not path.is_file():
                        raise FileNotFoundError(f"Missing required red artifact {name}: {path}")
                    actual = sha256_file(path)
                    if actual != EXPECTED_MD_SHA256[name]:
                        raise ArtifactIntegrityError(f"SHA-256 mismatch for {path}: expected={EXPECTED_MD_SHA256[name]}, actual={actual}")
        if not resolved_npz.is_file() or not resolved_bounds.is_file():
            raise FileNotFoundError("Missing frozen red template or granule boundaries")
        self.obmt_start, self.obmt_stop = _load_boundaries(resolved_bounds)
        meta = json.loads(resolved_meta.read_text(encoding="utf-8")) if resolved_meta.is_file() else {}
        with np.load(resolved_npz, allow_pickle=False) as z:
            if "coefficients" not in z or "tau_bounds" not in z:
                raise ArtifactIntegrityError("Red NPZ must contain coefficients and tau_bounds")
            coef = np.asarray(z["coefficients"], dtype=np.float64)
            tb = np.asarray(z["tau_bounds"], dtype=np.float64)
            nu_spec = np.asarray(z.get("nu_spec", np.array([1.24, 1.36, 1.31])), dtype=np.float64).ravel()
            if coef.shape != (32, 2, 3) or not np.all(np.isfinite(coef)):
                raise ArtifactIntegrityError(f"Invalid red coefficient shape {coef.shape}")
            if not np.array_equal(coef[0], np.zeros((2, 3), dtype=np.float64)):
                raise ArtifactIntegrityError("Red G01 coefficients must be zero")
            if tb.shape != (32, 2, 2) or not np.all(np.isfinite(tb)):
                raise ArtifactIntegrityError(f"Invalid red tau_bounds shape {tb.shape}")
            if nu_spec.shape != (3,) or not np.all(np.isfinite(nu_spec)):
                raise ArtifactIntegrityError("Invalid red nu_spec")
            self.coef = coef
            self.tau_bounds = tb
            self.nu_clip = (float(nu_spec[0]), float(nu_spec[1]))
            self.nu_ref = float(nu_spec[2])
        if abs(self.nu_clip[0] - MD_NU_CLIP[0]) > 1e-12 or abs(self.nu_clip[1] - MD_NU_CLIP[1]) > 1e-12 or abs(self.nu_ref - MD_NU_REF) > 1e-12:
            raise ArtifactIntegrityError("Red model nu_spec differs from frozen release constants")
        self.metadata = meta
        self.tau_clip_frac_max = float(tau_clip_frac_max)
        self.min_g02_g32_transits = int(min_g02_g32_transits)
        self.min_wc1_frac = float(min_wc1_frac)
        self.actual_sha256 = {name: sha256_file(path) for name, path in (("C_md_allsky_weighted_b3.npz", resolved_npz), ("granule_boundaries_b3.json", resolved_bounds), ("C_md_allsky_weighted_b3_metadata.json", resolved_meta)) if path.is_file()}

    def info(self) -> dict[str, Any]:
        return {
            "module_name": "M_dwarf",
            "template_name": MD_TEMPLATE_NAME,
            "template_version": MD_TEMPLATE_VERSION,
            "sha256_verified": self.sha256_verified,
            "actual_sha256": dict(self.actual_sha256),
            "expected_sha256": dict(EXPECTED_MD_SHA256),
            "nu_ref": self.nu_ref,
            "nu_clip": list(self.nu_clip),
            "tau_bounds_mode": MD_GAP_MODE,
            "default_domain": {"g_mag": list(MD_DOMAIN_G), "core_g_mag": MD_CORE_G, "m_g_gt": MD_MIN_MG, "parallax_mas_gt": MD_MIN_PARALLAX_MAS, "nu_eff": list(self.nu_clip), "ipd_frac_multi_peak": 0, "active_granules": "G02..G32"},
        }

    def evaluate_raw(self, granule: Any, fov: Any, tau_raw: Any, nu_eff: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        gr, gr_masked = _to_int64_1d_with_mask(granule, "granule", fill_value=0)
        fv, fv_masked = _to_int64_1d_with_mask(fov, "fov", fill_value=0)
        tau = _to_float64_1d(tau_raw, "tau_raw")
        nu = _to_float64_1d(nu_eff, "nu_eff")
        if not (len(gr) == len(fv) == len(tau) == len(nu)):
            raise ValueError("evaluate_raw arrays must be 1-D and have equal lengths")
        fv_unmasked = fv[~fv_masked]
        if fv_unmasked.size > 0 and not np.all((fv_unmasked == 0) | (fv_unmasked == 1)):
            raise ValueError("fov values must be 0 or 1")
        out = np.zeros(len(gr), dtype=np.float64)
        active = (~gr_masked) & (~fv_masked) & (gr >= 2) & (gr <= 32) & np.isfinite(tau) & np.isfinite(nu)
        if np.any(active):
            j = gr[active] - 1
            f = fv[active]
            c = self.coef[j, f]
            dnu = np.clip(nu[active], self.nu_clip[0], self.nu_clip[1]) - self.nu_ref
            out[active] = c[:, 0] + c[:, 1] * tau[active] + c[:, 2] * dnu
        return out, tau.copy(), np.zeros(len(gr), dtype=bool)

    def correct(
        self, *, al_mas: Any, transit_id: Any, nu_eff_used_in_astrometry: Any,
        g_mag: Any, bp_rp: Any = None, ipd_frac_multi_peak: Any = None,
        obs_time_tcb: Any | None = None, obs_time_bary_corr: Any | None = None,
        obmt_recv: Any | None = None, g_class: Any | None = None,
        quality_mask: Any | None = None, is_binary: bool = False,
        catalog_risk_flag: bool = False, m_g: Any | None = None,
        parallax_mas: Any | None = None, source_id: int | str | None = None,
    ) -> MDwarfCorrectionResult:
        if (obs_time_tcb is None) == (obmt_recv is None):
            raise ValueError("Pass exactly one of obs_time_tcb or obmt_recv")
        al = _to_float64_1d(al_mas, "al_mas")
        n = len(al)
        fov = decode_fov_from_transit_id(transit_id)
        if len(fov) != n:
            raise ValueError("transit_id length does not match al_mas")
        qmask = _parse_quality_mask(quality_mask, n)
        gclass = _parse_g_class(g_class, n)
        if obs_time_tcb is not None:
            obmt = obs_time_tcb_to_obmt_recv(obs_time_tcb)
            if len(obmt) != n:
                raise ValueError("obs_time_tcb length does not match al_mas")
            bary = compute_bary_day_j2015(obs_time_tcb, obs_time_bary_corr) if obs_time_bary_corr is not None else None
            time_input = "obs_time_tcb_int64"
        else:
            obmt = _to_float64_1d(obmt_recv, "obmt_recv")
            if len(obmt) != n:
                raise ValueError("obmt_recv length does not match al_mas")
            bary = None
            time_input = "obmt_recv_override"
        binary = bool(is_binary)
        if binary and (np.asarray(nu_eff_used_in_astrometry).ndim == 0):
            nu = None
        elif np.asarray(nu_eff_used_in_astrometry).ndim == 0:
            scalar = _parse_optional_scalar_float(nu_eff_used_in_astrometry, "nu_eff_used_in_astrometry")
            nu = np.full(n, np.nan if scalar is None else scalar, dtype=np.float64)
        else:
            nu = _to_float64_1d(nu_eff_used_in_astrometry, "nu_eff_used_in_astrometry")
            if len(nu) != n:
                raise ValueError("nu_eff_used_in_astrometry length does not match al_mas")
        grinfo = assign_granule_and_tau(obmt, self.obmt_start, self.obmt_stop)
        granule, ing, tau = grinfo["granule"], grinfo["in_granule"], grinfo["tau_raw"]
        finite = np.isfinite(al) & np.isfinite(obmt)
        # Non-finite values in quality-approved epochs are a safety failure.
        # They must not disappear silently from the support count while the
        # caller receives an apparently applicable correction.
        invalid_geom = qmask & (~np.isfinite(al) | ~np.isfinite(obmt))
        geom = qmask & finite
        active_geom = geom & ing & (granule >= 2) & (granule <= 32)
        active = active_geom & (np.isfinite(nu) if nu is not None else False)
        invalid_nu = active_geom & (~np.isfinite(nu)) if nu is not None else np.zeros(n, dtype=bool)
        template = np.zeros(n, dtype=np.float64)
        if nu is not None and np.any(active):
            template[active], _, _ = self.evaluate_raw(granule[active], fov[active], tau[active], nu[active])
        support = active
        n_support = int(np.sum(support))
        n_g05 = int(np.sum(support & (granule == 5)))
        nu_clip_frac = float(np.mean((nu[support] < self.nu_clip[0]) | (nu[support] > self.nu_clip[1]))) if n_support else 0.0
        nu_ood_frac = float(np.mean((nu[support] < self.nu_clip[0]) | (nu[support] >= self.nu_clip[1]))) if n_support else 0.0
        wc1_frac = float(np.mean(gclass[support] == WC1_G_CLASS)) if gclass is not None and n_support else None
        codes: list[str] = []
        reasons: list[str] = []
        def fail(code: str, detail: str) -> None:
            codes.append(code); reasons.append(f"{code}: {detail}")
        ipd_null, ipd_val = _parse_ipd_value(ipd_frac_multi_peak)
        if ipd_null: fail(FAILURE_IPD_NULL_OR_NAN, "ipd_frac_multi_peak is NULL/NaN")
        elif ipd_val != 0.0: fail(FAILURE_IPD_NONZERO, "ipd_frac_multi_peak must equal 0")
        gval = _parse_optional_scalar_float(g_mag, "g_mag")
        mgval = _parse_optional_scalar_float(m_g, "m_g")
        pval = _parse_optional_scalar_float(parallax_mas, "parallax_mas")
        if np.any(invalid_geom): fail(FAILURE_NON_FINITE_INPUT, "quality-approved al_mas or obmt_recv contains NaN/Inf")
        if np.any(invalid_nu): fail(FAILURE_NON_FINITE_INPUT, "active G02..G32 nu_eff contains NaN/Inf")
        if gval is None or not np.isfinite(gval): fail(FAILURE_NON_FINITE_INPUT, "g_mag is missing or non-finite")
        elif not (MD_DOMAIN_G[0] <= gval <= MD_DOMAIN_G[1]): fail(FAILURE_G_OUT_OF_DOMAIN, f"g_mag={gval} outside {MD_DOMAIN_G}")
        # The M-dwarf domain requires both a valid parallax and M_G > 7.5.
        # If an explicit M_G is absent, derive it from the already-required
        # apparent G and parallax so the gate remains usable without silently
        # trusting one of the two conditions alone.
        effective_mg = mgval
        if effective_mg is None and pval is not None and pval > 0 and gval is not None and np.isfinite(gval):
            effective_mg = gval + 5.0 * np.log10(pval) - 10.0
        if pval is None or effective_mg is None or not np.isfinite(effective_mg):
            fail(FAILURE_MG_OR_PARALLAX_MISSING, "supply parallax_mas and m_g, or valid g_mag plus parallax_mas for M_G")
        else:
            if pval <= MD_MIN_PARALLAX_MAS or effective_mg <= MD_MIN_MG:
                fail(FAILURE_MG_OR_PARALLAX_OUT_OF_DOMAIN, f"M_G={effective_mg:.6g} or parallax={pval:.6g} is outside the M-dwarf domain")
        if binary and nu is None: fail(FAILURE_BINARY_REQUIRES_PER_EPOCH_NU_EFF, "binary targets require per-epoch nu_eff")
        if nu is None or n_support == 0 or np.any((nu[support] < self.nu_clip[0]) | (nu[support] >= self.nu_clip[1])): fail(FAILURE_NU_OUT_OF_DOMAIN, "nu_eff outside [1.24, 1.36)")
        if catalog_risk_flag: fail(FAILURE_CATALOG_RISK_FLAGGED, "catalog-risk source is diagnostic-only")
        if n_support < self.min_g02_g32_transits: fail(FAILURE_INSUFFICIENT_G02_G32_SUPPORT, f"only {n_support} active G02..G32 transits")
        if gval is not None and MD_DOMAIN_G[0] <= gval < MD_CORE_G and not any(c in HARD_REJECT_CODES for c in codes): fail(FAILURE_WC0_WARNING, "WC0 validation/application layer outside WC1 core")
        hard = any(c in HARD_REJECT_CODES for c in codes)
        blocking = any(c not in {FAILURE_WC0_WARNING} and c not in HARD_REJECT_CODES for c in codes)
        if hard:
            mode = "rejected"; keep = True
        elif blocking:
            mode = "diagnostic_only"; keep = True
        elif FAILURE_WC0_WARNING in codes:
            mode = "apply_warning"; keep = False
        else:
            mode = "apply"; keep = False
        corrected = al.copy() if keep else al - template
        return MDwarfCorrectionResult(
            al_corrected_mas=corrected, al_uncorrected_mas=al.copy(), al_if_subtracted_mas=al - template,
            template_mas=template, granule=granule, fov=fov, in_granule=ing, obmt_recv=obmt,
            tau_raw=tau, tau_clipped=tau.copy(), tau_was_clipped=np.zeros(n, dtype=bool),
            n_transits=n, n_g02_g32=n_support, n_g05=n_g05, tau_clip_frac=0.0,
            wc1_frac=wc1_frac, nu_clipped_frac=nu_clip_frac, nu_ood_frac=nu_ood_frac,
            mode=mode, failure_codes=codes, failure_reasons=reasons, recommend_keep_raw=keep,
            bary_day_j2015=bary, source_id=None if source_id is None else str(source_id), time_input=time_input,
        )


_CACHE: dict[tuple[str, bool, int], MDwarfChromaticityCorrector] = {}
_CACHE_LOCK = threading.RLock()


def _get_cached_md_corrector(*, data_dir: str | Path | None, verify_sha256: bool, min_g02_g32_transits: int) -> MDwarfChromaticityCorrector:
    key = (str(data_dir) if data_dir is not None else "<bundled>", bool(verify_sha256), int(min_g02_g32_transits))
    with _CACHE_LOCK:
        if key not in _CACHE:
            _CACHE[key] = MDwarfChromaticityCorrector(data_dir=data_dir, verify_sha256=verify_sha256, min_g02_g32_transits=min_g02_g32_transits)
        return _CACHE[key]


def clear_m_dwarf_corrector_cache() -> None:
    with _CACHE_LOCK:
        _CACHE.clear()


def correct_m_dwarf_epoch_al(*, al_mas: Any, transit_id: Any, nu_eff_used_in_astrometry: Any, g_mag: Any, bp_rp: Any = None, ipd_frac_multi_peak: Any = None, obs_time_tcb: Any | None = None, obs_time_bary_corr: Any | None = None, obmt_recv: Any | None = None, g_class: Any | None = None, quality_mask: Any | None = None, is_binary: bool = False, catalog_risk_flag: bool = False, m_g: Any | None = None, parallax_mas: Any | None = None, source_id: int | str | None = None, corrector: MDwarfChromaticityCorrector | None = None, data_dir: str | Path | None = None, verify_sha256: bool = True, min_g02_g32_transits: int = MD_MIN_G02_G32_TRANSITS) -> MDwarfCorrectionResult:
    corr = corrector if corrector is not None else _get_cached_md_corrector(data_dir=data_dir, verify_sha256=verify_sha256, min_g02_g32_transits=min_g02_g32_transits)
    return corr.correct(al_mas=al_mas, transit_id=transit_id, nu_eff_used_in_astrometry=nu_eff_used_in_astrometry, g_mag=g_mag, bp_rp=bp_rp, ipd_frac_multi_peak=ipd_frac_multi_peak, obs_time_tcb=obs_time_tcb, obs_time_bary_corr=obs_time_bary_corr, obmt_recv=obmt_recv, g_class=g_class, quality_mask=quality_mask, is_binary=is_binary, catalog_risk_flag=catalog_risk_flag, m_g=m_g, parallax_mas=parallax_mas, source_id=source_id)
