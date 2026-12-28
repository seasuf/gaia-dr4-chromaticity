"""Stdlib-only CLI for `gaia_chromaticity`.

Subcommands
-----------
- `m_dwarf` : Apply `C_md_allsky_weighted_b3` v1.0 safely to an epoch-astrometry CSV
- `blue`    : Apply `C_bl_allsky_balanced` v1.0 safely to an epoch-astrometry CSV
- `verify`  : Verify bundled frozen artifact SHA-256 checksums against `DATA_MANIFEST.json`
- `info`    : Display release version, applicability domains, module status, and metadata
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from .blue import (
    BLUE_CONFIG_NAME,
    BLUE_TEMPLATE_NAME,
    BLUE_TEMPLATE_VERSION,
    BlueChromaticityCorrector,
    DEFAULT_DOMAIN_BPRP_MAX,
    DEFAULT_DOMAIN_G,
    DEFAULT_DOMAIN_NU,
    DEFAULT_MIN_G02_G32_TRANSITS,
    DEFAULT_MIN_WC1_FRAC,
    DEFAULT_TAU_CLIP_FRAC_MAX,
)
from .core import (
    DATA_DIR,
    EXPECTED_BLUE_SHA256,
    EXPECTED_MD_SHA256,
    PACKAGE_VERSION,
    load_data_manifest,
    sanitize_json_value,
    verify_bundled_artifacts,
)
from .m_dwarf import (
    MD_CORE_G,
    MD_DOMAIN_G,
    MD_MIN_G02_G32_TRANSITS,
    MD_MIN_MG,
    MD_MIN_PARALLAX_MAS,
    MD_NU_CLIP,
    MD_TEMPLATE_NAME,
    MD_TEMPLATE_VERSION,
    MDwarfChromaticityCorrector,
)

_NULL_TOKENS: frozenset[str] = frozenset({"", "null", "none", "nan", "na", "n/a"})

_OUTPUT_FIELDNAMES: list[str] = [
    "source_id",
    "transit_id",
    "obs_time_tcb",
    "obmt_recv",
    "bary_day_j2015",
    "granule",
    "fov",
    "in_granule",
    "tau_raw",
    "tau_clipped",
    "tau_was_clipped",
    "al_uncorrected_mas",
    "template_mas",
    "al_corrected_mas",
    "al_if_subtracted_mas",
    "n_g05",
    "tau_clip_frac",
    "mode",
    "recommend_keep_raw",
    "failure_codes",
]


def _parse_strict_int_token(raw: str, col_name: str, row_idx: int) -> int:
    """Parse an exact base-10 integer string (rejecting float/scientific notation)."""
    s = raw.strip()
    if not s:
        raise ValueError(f"Row {row_idx}: empty required integer column {col_name!r}")
    if any(ch in s for ch in (".", "e", "E")):
        raise ValueError(
            f"Row {row_idx}: column {col_name!r} has non-integer float value {raw!r}; "
            "exact int64 integer is required to preserve nanosecond/bit precision."
        )
    try:
        return int(s, 10)
    except ValueError as exc:
        raise ValueError(
            f"Row {row_idx}: invalid integer value {raw!r} in column {col_name!r}"
        ) from exc


def _parse_float_or_nan(raw: str) -> float:
    s = raw.strip()
    if s.lower() in _NULL_TOKENS:
        return float("nan")
    return float(s)


def _parse_bool_token(raw: str, col_name: str, row_idx: int) -> bool:
    s = raw.strip().lower()
    if s in ("true", "1", "yes"):
        return True
    if s in ("false", "0", "no"):
        return False
    raise ValueError(f"Row {row_idx}: invalid boolean value {raw!r} in column {col_name!r}")


def _resolve_col(fieldnames: list[str], candidates: tuple[str, ...]) -> str | None:
    lookup = {c.strip(): c for c in fieldnames}
    for cand in candidates:
        if cand in lookup:
            return lookup[cand]
    return None


def _parse_star_scalar_from_rows(
    rows: list[tuple[int, dict[str, str]]],
    col: str | None,
    cli_override: str | None,
    name: str,
    *,
    allow_null: bool = False,
) -> Any:
    if cli_override is not None:
        if cli_override.strip().lower() in _NULL_TOKENS:
            return None
        return float(cli_override)
    if col is None:
        if allow_null:
            return None
        raise ValueError(
            f"Missing required column/flag for {name!r} (pass via CSV column or CLI option)."
        )
    vals: list[str] = [r[col].strip() for _, r in rows]
    null_present = any(v.lower() in _NULL_TOKENS for v in vals)
    non_empty = {v for v in vals if v.lower() not in _NULL_TOKENS}
    if not non_empty:
        return None
    if null_present:
        raise ValueError(
            f"Conflicting NULL and non-NULL values in star-level column {name!r} within one source group"
        )
    if len(non_empty) > 1:
        # Check numerical equality before flagging conflict
        num_vals = [float(v) for v in non_empty]
        if max(num_vals) - min(num_vals) > 1e-9:
            raise ValueError(
                f"Conflicting star-level {name!r} values within one source group: {sorted(non_empty)}"
            )
    return float(next(iter(non_empty)))


def _fmt_float(v: float) -> str:
    if not math.isfinite(v):
        return ""
    return f"{v:.10g}"


def _read_and_group_csv(
    in_path: Path,
    source_id_override: str | None,
) -> tuple[list[str], dict[str, list[tuple[int, dict[str, str]]]]]:
    if not in_path.is_file():
        raise FileNotFoundError(f"Input CSV not found: {in_path}")

    with in_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None:
            raise ValueError(f"Input CSV has no header row: {in_path}")
        fieldnames = list(reader.fieldnames)
        indexed_rows = [(idx, row) for idx, row in enumerate(reader, start=2)]

    if not indexed_rows:
        raise ValueError(f"Input CSV contains 0 data rows: {in_path}")

    col_sid = _resolve_col(fieldnames, ("source_id",))
    groups: dict[str, list[tuple[int, dict[str, str]]]] = {}
    for row_idx, row in indexed_rows:
        if source_id_override is not None and col_sid is None:
            sid_key = str(source_id_override)
        elif col_sid is not None and row[col_sid].strip():
            sid_key = row[col_sid].strip()
        else:
            sid_key = str(source_id_override) if source_id_override is not None else "unknown_source"
        groups.setdefault(sid_key, []).append((row_idx, row))
    return fieldnames, groups


def _parse_common_group_inputs(
    g_rows: list[tuple[int, dict[str, str]]],
    *,
    col_tid: str,
    col_al: str,
    col_tcb: str | None,
    col_obmt: str | None,
    col_bary: str | None,
    col_gclass: str | None,
    col_qmask: str | None,
    col_bin: str | None,
    col_risk: str | None,
    col_nu: str | None,
    use_obmt_recv: bool,
    nu_eff_override: str | None,
    is_binary_override: bool,
    catalog_risk_override: bool,
) -> dict[str, Any]:
    tids = np.array(
        [_parse_strict_int_token(r[col_tid], col_tid, ridx) for ridx, r in g_rows],
        dtype=np.int64,
    )
    al_vals = np.array([_parse_float_or_nan(r[col_al]) for _, r in g_rows], dtype=np.float64)

    obs_tcb_arr: np.ndarray | None = None
    obmt_arr: np.ndarray | None = None
    if use_obmt_recv:
        assert col_obmt is not None
        obmt_arr = np.array(
            [_parse_float_or_nan(r[col_obmt]) for _, r in g_rows], dtype=np.float64
        )
    else:
        assert col_tcb is not None
        obs_tcb_arr = np.array(
            [_parse_strict_int_token(r[col_tcb], col_tcb, ridx) for ridx, r in g_rows],
            dtype=np.int64,
        )

    bary_corr_arr: np.ndarray | None = None
    if col_bary is not None:
        raw_b = [r[col_bary].strip() for _, r in g_rows]
        if any(v.lower() not in _NULL_TOKENS for v in raw_b):
            bary_corr_arr = np.array([_parse_float_or_nan(v) for v in raw_b], dtype=np.float64)

    gclass_arr: np.ndarray | None = None
    if col_gclass is not None:
        raw_gc = [r[col_gclass].strip() for _, r in g_rows]
        if any(v.lower() not in _NULL_TOKENS for v in raw_gc):
            gclass_arr = np.array(
                [
                    -1
                    if v.lower() in _NULL_TOKENS
                    else _parse_strict_int_token(v, col_gclass, ridx)
                    for (ridx, _), v in zip(g_rows, raw_gc)
                ],
                dtype=np.int32,
            )

    qmask_arr: np.ndarray | None = None
    if col_qmask is not None:
        raw_qm = [r[col_qmask].strip() for _, r in g_rows]
        if any(v.lower() not in _NULL_TOKENS for v in raw_qm):
            qmask_arr = np.array(
                [_parse_bool_token(v, col_qmask, ridx) for (ridx, _), v in zip(g_rows, raw_qm)],
                dtype=bool,
            )

    is_binary = bool(is_binary_override)
    if not is_binary and col_bin is not None:
        raw_bin = [r[col_bin].strip() for _, r in g_rows if r[col_bin].strip()]
        if raw_bin:
            is_binary = any(_parse_bool_token(v, col_bin, g_rows[0][0]) for v in raw_bin)

    catalog_risk = bool(catalog_risk_override)
    if not catalog_risk and col_risk is not None:
        raw_risk = [r[col_risk].strip() for _, r in g_rows if r[col_risk].strip()]
        if raw_risk:
            catalog_risk = any(_parse_bool_token(v, col_risk, g_rows[0][0]) for v in raw_risk)

    nu_input: Any
    if nu_eff_override is not None:
        nu_input = float(nu_eff_override)
    elif col_nu is not None:
        nu_input = np.array(
            [_parse_float_or_nan(r[col_nu]) for _, r in g_rows], dtype=np.float64
        )
    else:
        raise ValueError(
            "Missing 'nu_eff_used_in_astrometry' column in CSV (or pass --nu-eff for single stars)"
        )

    return {
        "transit_id": tids,
        "al_mas": al_vals,
        "obs_time_tcb": obs_tcb_arr,
        "obmt_recv": obmt_arr,
        "obs_time_bary_corr": bary_corr_arr,
        "g_class": gclass_arr,
        "quality_mask": qmask_arr,
        "is_binary": is_binary,
        "catalog_risk_flag": catalog_risk,
        "nu_eff_used_in_astrometry": nu_input,
    }


def _append_result_rows(
    out_rows: list[dict[str, Any]],
    *,
    sid_key: str,
    tids: np.ndarray,
    obs_tcb_arr: np.ndarray | None,
    res: Any,
) -> None:
    codes_str = ";".join(res.failure_codes)
    for i in range(res.n_transits):
        out_rows.append(
            {
                "source_id": sid_key,
                "transit_id": int(tids[i]),
                "obs_time_tcb": "" if obs_tcb_arr is None else int(obs_tcb_arr[i]),
                "obmt_recv": _fmt_float(float(res.obmt_recv[i])),
                "bary_day_j2015": (
                    ""
                    if res.bary_day_j2015 is None
                    else _fmt_float(float(res.bary_day_j2015[i]))
                ),
                "granule": int(res.granule[i]),
                "fov": int(res.fov[i]),
                "in_granule": str(bool(res.in_granule[i])).lower(),
                "tau_raw": _fmt_float(float(res.tau_raw[i])),
                "tau_clipped": _fmt_float(float(res.tau_clipped[i])),
                "tau_was_clipped": str(bool(res.tau_was_clipped[i])).lower(),
                "al_uncorrected_mas": _fmt_float(float(res.al_uncorrected_mas[i])),
                "template_mas": _fmt_float(float(res.template_mas[i])),
                "al_corrected_mas": _fmt_float(float(res.al_corrected_mas[i])),
                "al_if_subtracted_mas": _fmt_float(float(res.al_if_subtracted_mas[i])),
                "n_g05": int(res.n_g05),
                "tau_clip_frac": _fmt_float(float(res.tau_clip_frac)),
                "mode": res.mode,
                "recommend_keep_raw": str(bool(res.recommend_keep_raw)).lower(),
                "failure_codes": codes_str,
            }
        )


def _print_verify_report(report: dict[str, Any]) -> None:
    print(
        f"gaia_chromaticity v{PACKAGE_VERSION} | verify module={report['module']} "
        f"({report['module_name']}, status={report['status']})"
    )
    print(f"data_dir: {report['data_dir']}")
    for fname, info in report["files"].items():
        if info["match"]:
            tag = "OK"
        elif not info["exists"]:
            tag = "MISSING"
        else:
            tag = "MISMATCH"
        print(f"  [{tag:8s}] {fname}")
        print(f"             expected: {info['expected_sha256']}")
        if info["exists"]:
            print(f"             actual  : {info['actual_sha256']}")
    print(f"overall_ok: {report['ok']}")


def _cmd_verify(args: argparse.Namespace) -> int:
    if args.module == "all":
        rep_md = verify_bundled_artifacts(
            module="m_dwarf",
            data_dir=args.data_dir,
            strict=False,
        )
        rep_bl = verify_bundled_artifacts(
            module="blue",
            data_dir=args.data_dir,
            strict=False,
        )
        overall_ok = bool(rep_md["ok"] and rep_bl["ok"])
        combined = {
            "package_version": PACKAGE_VERSION,
            "ok": overall_ok,
            "modules": {
                "m_dwarf": rep_md,
                "blue": rep_bl,
            },
        }
        if args.json:
            print(json.dumps(sanitize_json_value(combined), indent=2))
        else:
            _print_verify_report(rep_md)
            _print_verify_report(rep_bl)
            print(f"all_modules_ok: {overall_ok}")
        return 0 if overall_ok else 1

    report = verify_bundled_artifacts(
        module=args.module,
        data_dir=args.data_dir,
        strict=False,
    )
    if args.json:
        print(json.dumps(sanitize_json_value(report), indent=2))
    else:
        _print_verify_report(report)
    return 0 if report["ok"] else 1


def _cmd_info(args: argparse.Namespace) -> int:
    data_dir = Path(args.data_dir) if args.data_dir is not None else DATA_DIR
    manifest = load_data_manifest(data_dir)
    verify_blue = verify_bundled_artifacts("blue", data_dir=data_dir, strict=False)
    verify_red = verify_bundled_artifacts("m_dwarf", data_dir=data_dir, strict=False)

    blue_live_meta: dict[str, Any] | None = None
    blue_meta_path = data_dir / f"{BLUE_TEMPLATE_NAME}_metadata.json"
    if blue_meta_path.is_file():
        raw_meta = json.loads(blue_meta_path.read_text(encoding="utf-8"))
        blue_live_meta = {
            "created_utc": raw_meta.get("created_utc"),
            "training_pool_summary": raw_meta.get("training_pool_summary"),
            "coefficient_stats_g02_g32": raw_meta.get("coefficient_stats_g02_g32"),
            "cell_support_summary": {
                k: v
                for k, v in raw_meta.get("cell_support_summary", {}).items()
                if k != "critical_granules"
            },
        }

    md_live_meta: dict[str, Any] | None = None
    md_meta_path = data_dir / f"{MD_TEMPLATE_NAME}_metadata.json"
    if md_meta_path.is_file():
        raw_md_meta = json.loads(md_meta_path.read_text(encoding="utf-8"))
        md_live_meta = {
            "fit_utc": raw_md_meta.get("fit_utc"),
            "training_pool": raw_md_meta.get("training_pool"),
            "sources": raw_md_meta.get("sources"),
            "training_scoreable_visits": raw_md_meta.get("training_scoreable_visits"),
            "granule_source": raw_md_meta.get("granule_source"),
            "nu_range": raw_md_meta.get("nu_range"),
        }

    payload = {
        "package_name": "gaia_chromaticity",
        "package_version": PACKAGE_VERSION,
        "freeze_date_utc": manifest.get("freeze_date_utc"),
        "data_dir": str(data_dir),
        "modules": {
            "m_dwarf": {
                "module_name": "M_dwarf",
                "template_name": MD_TEMPLATE_NAME,
                "template_version": MD_TEMPLATE_VERSION,
                "status": "frozen",
                "bundled_artifacts_verified": verify_red["ok"],
                "missing_files": verify_red["missing_files"],
                "mismatched_files": verify_red["mismatched_files"],
                "expected_sha256": dict(EXPECTED_MD_SHA256),
                "default_domain": {
                    "g_mag": list(MD_DOMAIN_G),
                    "core_g_mag": MD_CORE_G,
                    "m_g_gt": MD_MIN_MG,
                    "parallax_mas_gt": MD_MIN_PARALLAX_MAS,
                    "nu_eff": list(MD_NU_CLIP),
                    "ipd_frac_multi_peak": 0,
                    "min_g02_g32_transits": MD_MIN_G02_G32_TRANSITS,
                },
                "live_metadata": md_live_meta,
            },
            "blue": {
                "module_name": "Blue_allsky_extreme",
                "template_name": BLUE_TEMPLATE_NAME,
                "template_version": BLUE_TEMPLATE_VERSION,
                "config_name": BLUE_CONFIG_NAME,
                "status": "frozen",
                "bundled_artifacts_verified": verify_blue["ok"],
                "missing_files": verify_blue["missing_files"],
                "mismatched_files": verify_blue["mismatched_files"],
                "expected_sha256": dict(EXPECTED_BLUE_SHA256),
                "default_domain": {
                    "g_mag": list(DEFAULT_DOMAIN_G),
                    "bp_rp_lt": DEFAULT_DOMAIN_BPRP_MAX,
                    "nu_eff": list(DEFAULT_DOMAIN_NU),
                    "ipd_frac_multi_peak": 0,
                    "window_class": "WC1 (g_class == 2)",
                    "tau_clip_frac_max": DEFAULT_TAU_CLIP_FRAC_MAX,
                    "min_g02_g32_transits": DEFAULT_MIN_G02_G32_TRANSITS,
                    "min_wc1_frac": DEFAULT_MIN_WC1_FRAC,
                },
                "live_metadata": blue_live_meta,
            },
        },
    }

    if args.json:
        print(json.dumps(sanitize_json_value(payload), indent=2))
    else:
        print(f"gaia_chromaticity v{PACKAGE_VERSION} (freeze_date={payload['freeze_date_utc']})")
        print(f"data_dir: {payload['data_dir']}")
        print(
            f"M_dwarf: {MD_TEMPLATE_NAME} {MD_TEMPLATE_VERSION} "
            f"| status=frozen | artifacts_verified={verify_red['ok']}"
        )
        print(
            "  Default domain: "
            f"{MD_DOMAIN_G[0]} <= G <= {MD_DOMAIN_G[1]} (WC1 core G >= {MD_CORE_G}; WC0 apply_warning), "
            f"M_G > {MD_MIN_MG}, parallax_mas > {MD_MIN_PARALLAX_MAS}, "
            f"{MD_NU_CLIP[0]} <= nu_eff < {MD_NU_CLIP[1]}, ipd_frac_multi_peak == 0"
        )
        if md_live_meta and md_live_meta.get("sources"):
            print(
                f"  Training pool: {md_live_meta.get('sources')} sources, "
                f"{md_live_meta.get('training_scoreable_visits')} G02..G32 transits"
            )
        print(
            f"Blue_allsky_extreme: {BLUE_TEMPLATE_NAME} {BLUE_TEMPLATE_VERSION} "
            f"({BLUE_CONFIG_NAME}) | status=frozen | artifacts_verified={verify_blue['ok']}"
        )
        print(
            "  Default domain: "
            f"{DEFAULT_DOMAIN_G[0]} <= G <= {DEFAULT_DOMAIN_G[1]}, "
            f"BP-RP < {DEFAULT_DOMAIN_BPRP_MAX}, "
            f"{DEFAULT_DOMAIN_NU[0]} <= nu_eff <= {DEFAULT_DOMAIN_NU[1]}, "
            "ipd_frac_multi_peak == 0, WC1 (g_class == 2)"
        )
        if blue_live_meta and blue_live_meta.get("training_pool_summary"):
            tps = blue_live_meta["training_pool_summary"]
            print(
                f"  Training pool: {tps.get('n_sources')} sources, "
                f"{tps.get('n_transits_g02_g32_kept')}/{tps.get('n_transits_g02_g32_total')} G02..G32 transits kept"
            )
    return 0


def _cmd_blue(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_path = Path(args.output)
    corrector = BlueChromaticityCorrector(
        data_dir=args.data_dir,
        verify_sha256=not args.no_verify_sha256,
        tau_clip_frac_max=args.tau_clip_frac_max,
        min_g02_g32_transits=args.min_g02_g32,
        min_wc1_frac=args.min_wc1_frac,
    )

    fieldnames, groups = _read_and_group_csv(in_path, args.source_id)

    col_tcb = _resolve_col(fieldnames, ("obs_time_tcb",))
    col_obmt = _resolve_col(fieldnames, ("obmt_recv",))
    col_bary = _resolve_col(fieldnames, ("obs_time_bary_corr",))
    col_tid = _resolve_col(fieldnames, ("transit_id",))
    col_al = _resolve_col(fieldnames, ("al_mas", "centroid_pos_al", "y_al"))
    col_nu = _resolve_col(fieldnames, ("nu_eff_used_in_astrometry", "nu_eff_epoch", "nu_eff"))
    col_g = _resolve_col(fieldnames, ("g_mag", "phot_g_mean_mag", "G"))
    col_bprp = _resolve_col(fieldnames, ("bp_rp", "BP_RP", "bp_rp_gs"))
    col_ipd = _resolve_col(fieldnames, ("ipd_frac_multi_peak",))
    col_gclass = _resolve_col(fieldnames, ("g_class",))
    col_qmask = _resolve_col(fieldnames, ("quality_mask",))
    col_bin = _resolve_col(fieldnames, ("is_binary",))
    col_risk = _resolve_col(fieldnames, ("catalog_risk_flag",))

    if col_tid is None:
        raise ValueError("Input CSV must contain 'transit_id' column")
    if col_al is None:
        raise ValueError("Input CSV must contain 'al_mas' (or 'centroid_pos_al') column")
    if args.use_obmt_recv:
        if col_obmt is None:
            raise ValueError("--use-obmt-recv requires an 'obmt_recv' column in the input CSV")
    else:
        if col_tcb is None:
            raise ValueError(
                "Input CSV must contain exact int64 'obs_time_tcb' column "
                "(or pass --use-obmt-recv with an 'obmt_recv' column for diagnostic override)"
            )

    out_rows: list[dict[str, Any]] = []
    star_summaries: list[dict[str, Any]] = []

    for sid_key, g_rows in groups.items():
        common = _parse_common_group_inputs(
            g_rows,
            col_tid=col_tid,
            col_al=col_al,
            col_tcb=col_tcb,
            col_obmt=col_obmt,
            col_bary=col_bary,
            col_gclass=col_gclass,
            col_qmask=col_qmask,
            col_bin=col_bin,
            col_risk=col_risk,
            col_nu=col_nu,
            use_obmt_recv=args.use_obmt_recv,
            nu_eff_override=args.nu_eff,
            is_binary_override=args.is_binary,
            catalog_risk_override=args.catalog_risk_flag,
        )

        g_val = _parse_star_scalar_from_rows(g_rows, col_g, args.g_mag, "g_mag", allow_null=True)
        bprp_val = _parse_star_scalar_from_rows(g_rows, col_bprp, args.bp_rp, "bp_rp", allow_null=True)
        ipd_val = _parse_star_scalar_from_rows(
            g_rows, col_ipd, args.ipd, "ipd_frac_multi_peak", allow_null=True
        )

        res = corrector.correct(
            al_mas=common["al_mas"],
            transit_id=common["transit_id"],
            nu_eff_used_in_astrometry=common["nu_eff_used_in_astrometry"],
            g_mag=g_val,
            bp_rp=bprp_val,
            ipd_frac_multi_peak=ipd_val,
            obs_time_tcb=common["obs_time_tcb"],
            obs_time_bary_corr=common["obs_time_bary_corr"],
            obmt_recv=common["obmt_recv"],
            g_class=common["g_class"],
            quality_mask=common["quality_mask"],
            is_binary=common["is_binary"],
            catalog_risk_flag=common["catalog_risk_flag"],
            source_id=sid_key,
        )

        _append_result_rows(
            out_rows,
            sid_key=sid_key,
            tids=common["transit_id"],
            obs_tcb_arr=common["obs_time_tcb"],
            res=res,
        )
        star_summaries.append(res.to_dict(include_arrays=False, json_safe=True))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_OUTPUT_FIELDNAMES)
        writer.writeheader()
        writer.writerows(out_rows)

    summary_doc = {
        "package_version": PACKAGE_VERSION,
        "module_name": "Blue_allsky_extreme",
        "template_name": BLUE_TEMPLATE_NAME,
        "template_version": corrector.template_version,
        "input_csv": str(in_path),
        "output_csv": str(out_path),
        "n_sources": len(star_summaries),
        "n_rows": len(out_rows),
        "sources": star_summaries,
    }
    if args.summary_json is not None:
        s_path = Path(args.summary_json)
        s_path.parent.mkdir(parents=True, exist_ok=True)
        s_path.write_text(json.dumps(sanitize_json_value(summary_doc), indent=2) + "\n", encoding="utf-8")

    for s in star_summaries:
        print(
            f"source_id={s['source_id']} mode={s['mode']} "
            f"recommend_keep_raw={s['recommend_keep_raw']} "
            f"n_g02_g32={s['n_g02_g32']}/{s['n_transits']} n_g05={s['n_g05']} "
            f"tau_clip_frac={s['tau_clip_frac']:.3f} "
            f"failures={s['failure_codes']}"
        )
    return 0


def _cmd_m_dwarf(args: argparse.Namespace) -> int:
    in_path = Path(args.input)
    out_path = Path(args.output)
    corrector = MDwarfChromaticityCorrector(
        data_dir=args.data_dir,
        verify_sha256=not args.no_verify_sha256,
        min_g02_g32_transits=args.min_g02_g32,
    )

    fieldnames, groups = _read_and_group_csv(in_path, args.source_id)

    col_tcb = _resolve_col(fieldnames, ("obs_time_tcb",))
    col_obmt = _resolve_col(fieldnames, ("obmt_recv",))
    col_bary = _resolve_col(fieldnames, ("obs_time_bary_corr",))
    col_tid = _resolve_col(fieldnames, ("transit_id",))
    col_al = _resolve_col(fieldnames, ("al_mas", "centroid_pos_al", "y_al"))
    col_nu = _resolve_col(fieldnames, ("nu_eff_used_in_astrometry", "nu_eff_epoch", "nu_eff"))
    col_g = _resolve_col(fieldnames, ("g_mag", "phot_g_mean_mag", "G"))
    col_mg = _resolve_col(fieldnames, ("m_g", "M_G"))
    col_plx = _resolve_col(fieldnames, ("parallax_mas", "parallax"))
    col_bprp = _resolve_col(fieldnames, ("bp_rp", "BP_RP", "bp_rp_gs"))
    col_ipd = _resolve_col(fieldnames, ("ipd_frac_multi_peak",))
    col_gclass = _resolve_col(fieldnames, ("g_class",))
    col_qmask = _resolve_col(fieldnames, ("quality_mask",))
    col_bin = _resolve_col(fieldnames, ("is_binary",))
    col_risk = _resolve_col(fieldnames, ("catalog_risk_flag",))

    if col_tid is None:
        raise ValueError("Input CSV must contain 'transit_id' column")
    if col_al is None:
        raise ValueError("Input CSV must contain 'al_mas' (or 'centroid_pos_al') column")
    if args.use_obmt_recv:
        if col_obmt is None:
            raise ValueError("--use-obmt-recv requires an 'obmt_recv' column in the input CSV")
    else:
        if col_tcb is None:
            raise ValueError(
                "Input CSV must contain exact int64 'obs_time_tcb' column "
                "(or pass --use-obmt-recv with an 'obmt_recv' column for diagnostic override)"
            )

    out_rows: list[dict[str, Any]] = []
    star_summaries: list[dict[str, Any]] = []

    for sid_key, g_rows in groups.items():
        common = _parse_common_group_inputs(
            g_rows,
            col_tid=col_tid,
            col_al=col_al,
            col_tcb=col_tcb,
            col_obmt=col_obmt,
            col_bary=col_bary,
            col_gclass=col_gclass,
            col_qmask=col_qmask,
            col_bin=col_bin,
            col_risk=col_risk,
            col_nu=col_nu,
            use_obmt_recv=args.use_obmt_recv,
            nu_eff_override=args.nu_eff,
            is_binary_override=args.is_binary,
            catalog_risk_override=args.catalog_risk_flag,
        )

        g_val = _parse_star_scalar_from_rows(g_rows, col_g, args.g_mag, "g_mag", allow_null=True)
        mg_val = _parse_star_scalar_from_rows(g_rows, col_mg, args.m_g, "m_g", allow_null=True)
        plx_val = _parse_star_scalar_from_rows(
            g_rows, col_plx, args.parallax_mas, "parallax_mas", allow_null=True
        )
        bprp_val = _parse_star_scalar_from_rows(g_rows, col_bprp, None, "bp_rp", allow_null=True)
        ipd_val = _parse_star_scalar_from_rows(
            g_rows, col_ipd, args.ipd, "ipd_frac_multi_peak", allow_null=True
        )

        res = corrector.correct(
            al_mas=common["al_mas"],
            transit_id=common["transit_id"],
            nu_eff_used_in_astrometry=common["nu_eff_used_in_astrometry"],
            g_mag=g_val,
            m_g=mg_val,
            parallax_mas=plx_val,
            bp_rp=bprp_val,
            ipd_frac_multi_peak=ipd_val,
            obs_time_tcb=common["obs_time_tcb"],
            obs_time_bary_corr=common["obs_time_bary_corr"],
            obmt_recv=common["obmt_recv"],
            g_class=common["g_class"],
            quality_mask=common["quality_mask"],
            is_binary=common["is_binary"],
            catalog_risk_flag=common["catalog_risk_flag"],
            source_id=sid_key,
        )

        _append_result_rows(
            out_rows,
            sid_key=sid_key,
            tids=common["transit_id"],
            obs_tcb_arr=common["obs_time_tcb"],
            res=res,
        )
        star_summaries.append(res.to_dict(include_arrays=False, json_safe=True))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=_OUTPUT_FIELDNAMES)
        writer.writeheader()
        writer.writerows(out_rows)

    summary_doc = {
        "package_version": PACKAGE_VERSION,
        "module_name": "M_dwarf",
        "template_name": MD_TEMPLATE_NAME,
        "template_version": MD_TEMPLATE_VERSION,
        "input_csv": str(in_path),
        "output_csv": str(out_path),
        "n_sources": len(star_summaries),
        "n_rows": len(out_rows),
        "sources": star_summaries,
    }
    if args.summary_json is not None:
        s_path = Path(args.summary_json)
        s_path.parent.mkdir(parents=True, exist_ok=True)
        s_path.write_text(json.dumps(sanitize_json_value(summary_doc), indent=2) + "\n", encoding="utf-8")

    for s in star_summaries:
        print(
            f"source_id={s['source_id']} mode={s['mode']} "
            f"recommend_keep_raw={s['recommend_keep_raw']} "
            f"n_g02_g32={s['n_g02_g32']}/{s['n_transits']} n_g05={s['n_g05']} "
            f"failures={s['failure_codes']}"
        )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gaia-chromaticity",
        description=(
            "Gaia DR4 empirical epoch AL chromaticity correction tool v1.0.0 "
            "(M_dwarf C_md_allsky_weighted_b3 + Blue_allsky_extreme C_bl_allsky_balanced)."
        ),
    )
    parser.add_argument(
        "--version",
        "-V",
        action="version",
        version=f"%(prog)s {PACKAGE_VERSION}",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # verify
    p_ver = sub.add_parser("verify", help="Verify bundled frozen artifact SHA-256 checksums.")
    p_ver.add_argument(
        "--module",
        default="all",
        choices=["all", "blue", "m_dwarf"],
        help="Module to verify (default: all).",
    )
    p_ver.add_argument("--data-dir", type=Path, default=None, help="Override bundled data directory.")
    p_ver.add_argument("--json", action="store_true", help="Print JSON output.")
    p_ver.set_defaults(func=_cmd_verify)

    # info
    p_info = sub.add_parser("info", help="Print release metadata, SHA-256 anchors, and applicability domains.")
    p_info.add_argument("--data-dir", type=Path, default=None, help="Override bundled data directory.")
    p_info.add_argument("--json", action="store_true", help="Print JSON output.")
    p_info.set_defaults(func=_cmd_info)

    # m_dwarf
    p_md = sub.add_parser(
        "m_dwarf",
        help="Correct epoch AL positions in a CSV with frozen C_md_allsky_weighted_b3 v1.0.",
    )
    p_md.add_argument("--input", "-i", required=True, help="Input epoch-astrometry CSV path.")
    p_md.add_argument("--output", "-o", required=True, help="Output corrected CSV path.")
    p_md.add_argument("--summary-json", default=None, help="Optional per-source summary JSON path.")
    p_md.add_argument("--data-dir", type=Path, default=None, help="Override bundled data directory.")
    p_md.add_argument(
        "--no-verify-sha256",
        action="store_true",
        help="Disable SHA-256 verification (for synthetic/testing templates only).",
    )
    p_md.add_argument("--source-id", default=None, help="Override source_id when omitted from CSV.")
    p_md.add_argument("--g-mag", default=None, help="Override star G magnitude.")
    p_md.add_argument("--m-g", default=None, help="Override star absolute magnitude M_G.")
    p_md.add_argument("--parallax-mas", default=None, help="Override star parallax in mas.")
    p_md.add_argument("--ipd", default=None, help="Override star ipd_frac_multi_peak.")
    p_md.add_argument(
        "--nu-eff",
        default=None,
        help="Scalar nu_eff override (single stars only; rejected when --is-binary is set).",
    )
    p_md.add_argument("--is-binary", action="store_true", help="Mark target as binary (requires per-epoch nu_eff).")
    p_md.add_argument(
        "--catalog-risk",
        "--catalog-risk-flag",
        dest="catalog_risk_flag",
        action="store_true",
        help="Flag target as catalog-risk (diagnostic-only).",
    )
    p_md.add_argument(
        "--use-obmt-recv",
        action="store_true",
        help="Diagnostic override: read 'obmt_recv' column directly instead of exact int64 'obs_time_tcb'.",
    )
    p_md.add_argument(
        "--min-g02-g32",
        type=int,
        default=MD_MIN_G02_G32_TRANSITS,
        help=f"Minimum active G02..G32 transits required (default: {MD_MIN_G02_G32_TRANSITS}).",
    )
    p_md.set_defaults(func=_cmd_m_dwarf)

    # blue
    p_blue = sub.add_parser(
        "blue",
        help="Correct epoch AL positions in a CSV with frozen C_bl_allsky_balanced v1.0.",
    )
    p_blue.add_argument("--input", "-i", required=True, help="Input epoch-astrometry CSV path.")
    p_blue.add_argument("--output", "-o", required=True, help="Output corrected CSV path.")
    p_blue.add_argument("--summary-json", default=None, help="Optional per-source summary JSON path.")
    p_blue.add_argument("--data-dir", type=Path, default=None, help="Override bundled data directory.")
    p_blue.add_argument(
        "--no-verify-sha256",
        action="store_true",
        help="Disable SHA-256 verification (for synthetic/testing templates only).",
    )
    p_blue.add_argument("--source-id", default=None, help="Override source_id when omitted from CSV.")
    p_blue.add_argument("--g-mag", default=None, help="Override star G magnitude.")
    p_blue.add_argument("--bp-rp", default=None, help="Override star BP - RP color.")
    p_blue.add_argument("--ipd", default=None, help="Override star ipd_frac_multi_peak.")
    p_blue.add_argument(
        "--nu-eff",
        default=None,
        help="Scalar nu_eff override (single stars only; rejected when --is-binary is set).",
    )
    p_blue.add_argument("--is-binary", action="store_true", help="Mark target as binary (requires per-epoch nu_eff).")
    p_blue.add_argument(
        "--catalog-risk",
        "--catalog-risk-flag",
        dest="catalog_risk_flag",
        action="store_true",
        help="Flag target as catalog-risk (diagnostic-only).",
    )
    p_blue.add_argument(
        "--use-obmt-recv",
        action="store_true",
        help="Diagnostic override: read 'obmt_recv' column directly instead of exact int64 'obs_time_tcb'.",
    )
    p_blue.add_argument(
        "--tau-clip-frac-max",
        type=float,
        default=DEFAULT_TAU_CLIP_FRAC_MAX,
        help=f"Maximum allowed tau clipping fraction (default: {DEFAULT_TAU_CLIP_FRAC_MAX}).",
    )
    p_blue.add_argument(
        "--min-g02-g32",
        type=int,
        default=DEFAULT_MIN_G02_G32_TRANSITS,
        help=f"Minimum active G02..G32 transits required (default: {DEFAULT_MIN_G02_G32_TRANSITS}).",
    )
    p_blue.add_argument(
        "--min-wc1-frac",
        type=float,
        default=DEFAULT_MIN_WC1_FRAC,
        help=f"Minimum WC1 (g_class==2) fraction when g_class is present (default: {DEFAULT_MIN_WC1_FRAC}).",
    )
    p_blue.set_defaults(func=_cmd_blue)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
