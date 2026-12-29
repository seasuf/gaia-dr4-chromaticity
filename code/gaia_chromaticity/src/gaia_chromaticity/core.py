"""Core time-scale, granule/tau mapping, FoV decoding, and SHA-256 integrity helpers.

Time-scale separation
---------------------
- Reception time (`obs_time_tcb`, exact `int64` nanoseconds since J2010.0, WITHOUT
  `obs_time_bary_corr`) is used exclusively to compute `recv_day_j2015`, `obmt_recv`,
  Fig. B.3 granule assignment, and within-granule phase `tau`.
- Barycentric time (`t_B = obs_time_tcb + obs_time_bary_corr`) is exposed strictly as
  a separate helper (`compute_bary_day_j2015`) for astrophysical / orbital tasks and is
  NEVER used for granule or `tau` evaluation.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Sequence

import numpy as np

PACKAGE_VERSION = "1.0.1"

# Exact reception / barycentric time-scale constants
J2015_NS: np.int64 = np.int64(182625) * np.int64(864_000_000_000)  # 1826.25 * 8.64e13 ns
NS_PER_DAY: float = 86_400_000_000_000.0
OBMT_REF_REV: float = 1717.6256
J2017P5_MINUS_J2015_D: float = 913.125
WC1_G_CLASS: int = 2

DATA_DIR: Path = Path(__file__).resolve().parent / "data"
DATA_MANIFEST_FILENAME: str = "DATA_MANIFEST.json"

# Hardcoded cryptographic anchors for frozen bundled release artifacts
EXPECTED_BLUE_SHA256: dict[str, str] = {
    "C_bl_allsky_balanced.npz": (
        "8f60adcdda8d84accbdd646023166752390e6b9cf00239f1785984dc61681b61"
    ),
    "C_bl_allsky_balanced_tau_bounds.json": (
        "c9241a685e65088926b416993b7cc9173aeb1c1dd21254f75d4a1e2ead1fa2e5"
    ),
    "C_bl_allsky_balanced_metadata.json": (
        "ee31e3d59e97071d28333fc47f232f2ae0ff6c51e7c9b3389c448445d0275ea9"
    ),
    "agis_intervals.csv": (
        "1687bded33af627471f6fa45b18f3db995ccf7f8fda25823904681de7c9036f6"
    ),
}

EXPECTED_MD_SHA256: dict[str, str] = {
    "C_md_allsky_weighted_b3.npz": (
        "acde6b510202110e6bb3f49545b0fc92836621f0d79330ccb0e0ee9a8b637132"
    ),
    "granule_boundaries_b3.json": (
        "13a30d98c4c825c36355bb1ccd2c8c7ad4fe14f741a0999097cfce358b6c5fb3"
    ),
    "C_md_allsky_weighted_b3_metadata.json": (
        "f16696ff0b99e6458ce0d94d3134f9910a28c9e3884ba709374649a87775533b"
    ),
}

EXPECTED_AGIS_FIGB3_SHA256: str = EXPECTED_BLUE_SHA256["agis_intervals.csv"]


class ArtifactIntegrityError(RuntimeError):
    """Raised when a frozen calibration artifact fails SHA-256 or schema verification."""


def sha256_file(path: str | Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    p = Path(path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_data_manifest(data_dir: str | Path | None = None) -> dict[str, Any]:
    """Load `DATA_MANIFEST.json` from `data_dir` (defaulting to bundled package `data/`)."""
    base = Path(data_dir) if data_dir is not None else DATA_DIR
    manifest_path = base / DATA_MANIFEST_FILENAME
    if not manifest_path.is_file():
        manifest_path = DATA_DIR / DATA_MANIFEST_FILENAME
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing data manifest: {manifest_path}")
    return json.loads(manifest_path.read_text(encoding="utf-8"))


def verify_bundled_artifacts(
    module: str = "blue",
    data_dir: str | Path | None = None,
    *,
    strict: bool = True,
) -> dict[str, Any]:
    """Verify SHA-256 digests of frozen release artifacts for `module`.

    Parameters
    ----------
    module:
        `"blue"` (frozen `C_bl_allsky_balanced` v1.0) or `"m_dwarf"` (frozen
        `C_md_allsky_weighted_b3` v1.0).
    data_dir:
        Directory containing the staged artifacts. Defaults to bundled `data/`.
    strict:
        If `True`, raise `FileNotFoundError` when any required artifact is missing
        and `ArtifactIntegrityError` when any SHA-256 digest mismatches.
    """
    mod_key = module.strip().lower()
    base = Path(data_dir) if data_dir is not None else DATA_DIR
    manifest = load_data_manifest(base)
    modules_cfg = manifest.get("modules", {})
    if mod_key not in modules_cfg:
        raise ValueError(
            f"Unknown module {module!r}; expected one of {sorted(modules_cfg.keys())}"
        )

    mod_cfg = modules_cfg[mod_key]
    status = str(mod_cfg.get("status", "unknown"))
    manifest_files: dict[str, dict[str, Any]] = dict(mod_cfg.get("files", {}))

    # Cross-check manifest against hardcoded cryptographic anchors for frozen modules
    anchored_map = (
        EXPECTED_BLUE_SHA256
        if mod_key == "blue"
        else EXPECTED_MD_SHA256
        if mod_key == "m_dwarf"
        else None
    )
    if anchored_map is not None:
        for fname, anchored_hex in anchored_map.items():
            man_hex = str(manifest_files.get(fname, {}).get("sha256", "")).lower()
            if man_hex != anchored_hex:
                raise ArtifactIntegrityError(
                    f"DATA_MANIFEST.json SHA-256 mismatch vs frozen lock anchor for {fname}: "
                    f"manifest={man_hex!r}, expected={anchored_hex!r}"
                )

    file_results: dict[str, dict[str, Any]] = {}
    missing_files: list[str] = []
    mismatched_files: list[str] = []

    for fname, meta in manifest_files.items():
        expected_hex = str(meta["sha256"]).lower()
        fpath = base / fname
        exists = fpath.is_file()
        actual_hex = sha256_file(fpath) if exists else None
        matched = bool(exists and actual_hex == expected_hex)
        if not exists:
            missing_files.append(fname)
        elif not matched:
            mismatched_files.append(fname)
        file_results[fname] = {
            "path": str(fpath),
            "exists": exists,
            "expected_sha256": expected_hex,
            "actual_sha256": actual_hex,
            "match": matched,
            "role": meta.get("role", ""),
        }

    all_present = len(missing_files) == 0
    all_matched = all_present and len(mismatched_files) == 0
    ok = all_matched and (status == "frozen")

    report = {
        "module": mod_key,
        "module_name": mod_cfg.get("module_name"),
        "template_name": mod_cfg.get("template_name"),
        "template_version": mod_cfg.get("template_version"),
        "status": status,
        "data_dir": str(base),
        "ok": ok,
        "all_present": all_present,
        "all_matched": all_matched,
        "missing_files": missing_files,
        "mismatched_files": mismatched_files,
        "files": file_results,
    }

    if strict:
        if status != "frozen":
            raise NotImplementedError(
                f"Module {mod_key!r} is not frozen (status={status!r})."
            )
        if missing_files:
            raise FileNotFoundError(
                f"Missing frozen {mod_key!r} artifact(s) in {base}: {missing_files}. "
                "Verify that the bundled frozen calibration files are present before running."
            )
        if mismatched_files:
            details = "; ".join(
                f"{fn}: expected={file_results[fn]['expected_sha256']} "
                f"actual={file_results[fn]['actual_sha256']}"
                for fn in mismatched_files
            )
            raise ArtifactIntegrityError(
                f"SHA-256 verification failed in {base}: {details}"
            )

    return report


def _to_float64_masked_as_nan(values: Any) -> np.ndarray:
    """Convert numeric scalar or array-like to float64, mapping masked/NA entries to NaN.

    Preserves missing-value masks from NumPy ``MaskedArray``, Astropy
    ``MaskedColumn`` / ``Masked`` (non-callable ``.mask``), and
    ``pandas.Series`` / nullable ExtensionArrays (callable ``.isna()``) without
    leaking underlying unmasked fill values.
    """
    if values is np.ma.masked:
        return np.asarray(np.nan, dtype=np.float64)
    if isinstance(values, np.ma.MaskedArray):
        arr = np.ma.asarray(values, dtype=np.float64)
        return np.array(arr.filled(np.nan), dtype=np.float64, copy=True)
    if type(values) is not np.ndarray and not isinstance(values, (str, bytes)) and hasattr(values, "__array__"):
        isna_fn = getattr(values, "isna", None)
        na_mask: np.ndarray | None = None
        if callable(isna_fn):
            na_mask = np.asarray(isna_fn(), dtype=bool)
        mask_attr = getattr(values, "mask", None)
        explicit_mask: np.ndarray | None = None
        if mask_attr is not None and not callable(mask_attr):
            explicit_mask = np.asarray(mask_attr, dtype=bool)

        to_numpy_fn = getattr(values, "to_numpy", None)
        if na_mask is not None and callable(to_numpy_fn):
            try:
                arr = np.array(
                    to_numpy_fn(dtype=np.float64, na_value=np.nan),
                    dtype=np.float64,
                    copy=True,
                )
            except TypeError:
                arr = np.array(to_numpy_fn(dtype=np.float64), dtype=np.float64, copy=True)
        else:
            arr = np.array(values, dtype=np.float64, copy=True)

        for m in (na_mask, explicit_mask):
            if m is None:
                continue
            if arr.ndim == 0:
                if bool(np.any(m)):
                    arr = np.asarray(np.nan, dtype=np.float64)
            elif m.ndim == 0:
                if bool(m):
                    arr[...] = np.nan
            else:
                arr[m] = np.nan
        return arr
    return np.asarray(values, dtype=np.float64)


def _validate_exact_int64_1d(values: Any, name: str) -> np.ndarray:
    """Strictly validate a 1-D exact integer array convertible to `int64` without precision loss.

    Rejects booleans, floating-point values, masked arrays with missing entries,
    non-1D arrays, and out-of-range integers.
    """
    if isinstance(values, np.ma.MaskedArray):
        if np.ma.is_masked(values):
            raise ValueError(
                f"{name} contains masked/missing entries; filter masked rows before "
                f"passing exact int64 {name}."
            )
        values = np.asarray(values.data)
    elif type(values) is not np.ndarray and not isinstance(values, (str, bytes)) and hasattr(values, "__array__"):
        isna_fn = getattr(values, "isna", None)
        if callable(isna_fn) and np.any(np.asarray(isna_fn(), dtype=bool)):
            raise ValueError(
                f"{name} contains masked/missing entries; filter masked rows before "
                f"passing exact int64 {name}."
            )
        mask_attr = getattr(values, "mask", None)
        if mask_attr is not None and not callable(mask_attr) and np.any(np.asarray(mask_attr, dtype=bool)):
            raise ValueError(
                f"{name} contains masked/missing entries; filter masked rows before "
                f"passing exact int64 {name}."
            )
        values = np.asarray(values)
    if isinstance(values, np.ndarray):
        if values.ndim != 1:
            raise ValueError(f"{name} must be a 1-D array, got ndim={values.ndim}")
        if values.dtype == np.bool_:
            raise TypeError(f"{name} must be exact int64 integers, not bool")
        if np.issubdtype(values.dtype, np.floating):
            raise TypeError(
                f"{name} must be exact int64 integers (not floating-point {values.dtype}); "
                "float64 loses precision on 64-bit Gaia timestamps/IDs."
            )
        if np.issubdtype(values.dtype, np.integer):
            if values.size > 0 and values.dtype == np.uint64:
                if int(np.max(values)) > np.iinfo(np.int64).max:
                    raise OverflowError(f"{name} contains uint64 values exceeding int64 max")
            return values.astype(np.int64, copy=False)
        if values.dtype == object:
            py_vals = values.tolist()
        else:
            raise TypeError(
                f"{name} must be exact int64 integers, got unsupported dtype {values.dtype}"
            )
    elif isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a 1-D sequence of exact int64 integers, not {type(values).__name__}")
    elif isinstance(values, Sequence) or hasattr(values, "__iter__"):
        py_vals = list(values)
    else:
        raise TypeError(
            f"{name} must be a 1-D sequence/ndarray of exact int64 integers, got {type(values).__name__}"
        )

    i64_min = int(np.iinfo(np.int64).min)
    i64_max = int(np.iinfo(np.int64).max)
    out = np.empty(len(py_vals), dtype=np.int64)
    for idx, item in enumerate(py_vals):
        if isinstance(item, (bool, np.bool_)):
            raise TypeError(f"{name}[{idx}] is bool ({item!r}); exact int64 integer required")
        if not isinstance(item, (int, np.integer)):
            raise TypeError(
                f"{name}[{idx}] has non-integer type {type(item).__name__} ({item!r}); "
                "exact int64 integer required (float loses nanosecond/bit precision)."
            )
        ival = int(item)
        if ival < i64_min or ival > i64_max:
            raise OverflowError(f"{name}[{idx}]={ival} outside int64 range")
        out[idx] = ival
    return out


def validate_obs_time_tcb_int64(obs_time_tcb: Any) -> np.ndarray:
    """Validate reception time `obs_time_tcb` as exact 1-D `int64` nanoseconds since J2010.0."""
    arr = _validate_exact_int64_1d(obs_time_tcb, "obs_time_tcb")
    # Guard against int64 underflow on `raw_ns - J2015_NS`
    if arr.size > 0 and int(np.min(arr)) < int(np.iinfo(np.int64).min) + int(J2015_NS):
        raise OverflowError("obs_time_tcb contains value too negative for safe int64 J2015 subtraction")
    return arr


def obs_time_tcb_to_recv_day_j2015(obs_time_tcb: Any) -> np.ndarray:
    """Convert exact `int64` `obs_time_tcb` (ns since J2010.0) to reception days since J2015.0.

    Integer subtraction `obs_time_tcb - J2015_NS` is performed in `int64`
    BEFORE casting to `float64` to preserve full nanosecond precision.
    """
    raw_ns = validate_obs_time_tcb_int64(obs_time_tcb)
    return (raw_ns - J2015_NS).astype(np.float64) / NS_PER_DAY


def recv_day_j2015_to_obmt_recv(recv_day_j2015: Any) -> np.ndarray:
    """Convert reception days since J2015.0 to reception-time OBMT revolutions."""
    rd = _to_float64_masked_as_nan(recv_day_j2015)
    return OBMT_REF_REV + 4.0 * rd


def obs_time_tcb_to_obmt_recv(obs_time_tcb: Any) -> np.ndarray:
    """Convert exact `int64` `obs_time_tcb` (ns) directly to reception-time OBMT revolutions."""
    return recv_day_j2015_to_obmt_recv(obs_time_tcb_to_recv_day_j2015(obs_time_tcb))


def compute_bary_day_j2015(
    obs_time_tcb: Any,
    obs_time_bary_corr: Any,
) -> np.ndarray:
    """Compute barycentric days since J2015.0 (`t_B = obs_time_tcb + obs_time_bary_corr`).

    Barycentric time is strictly separated from reception time and must be
    used ONLY for astrophysical / astrometric / orbital modeling — NEVER for Gaia granule
    or within-granule phase `tau` assignment. Masked/NA entries in
    `obs_time_bary_corr` propagate as `NaN`.
    """
    recv_day = obs_time_tcb_to_recv_day_j2015(obs_time_tcb)
    bary_corr = _to_float64_masked_as_nan(obs_time_bary_corr)
    if bary_corr.ndim == 0:
        bary_corr = np.broadcast_to(bary_corr, recv_day.shape)
    elif bary_corr.ndim != 1 or bary_corr.shape != recv_day.shape:
        raise ValueError(
            f"obs_time_bary_corr shape {bary_corr.shape} does not match obs_time_tcb shape {recv_day.shape}"
        )
    return recv_day + bary_corr / NS_PER_DAY


def bary_day_j2015_to_t_yr_j2017p5(bary_day_j2015: Any) -> np.ndarray:
    """Convert barycentric days since J2015.0 to Julian years since J2017.5 (for 5p/orbit fits)."""
    bd = _to_float64_masked_as_nan(bary_day_j2015)
    return (bd - J2017P5_MINUS_J2015_D) / 365.25


def decode_fov_from_transit_id(transit_id: Any) -> np.ndarray:
    """Decode Gaia Field of View from exact `int64` `transit_id`: `(transit_id >> 15) & 1`.

    Returns `int8` array where `0 = PFoV (FoV1)` and `1 = FFoV (FoV2)`.
    """
    tid = _validate_exact_int64_1d(transit_id, "transit_id")
    return ((tid >> np.int64(15)) & np.int64(1)).astype(np.int8)


def decode_ccd_row_from_transit_id(transit_id: Any) -> np.ndarray:
    """Decode Gaia AF CCD row (1..7) from exact `int64` `transit_id`: `(transit_id >> 12) & 7`."""
    tid = _validate_exact_int64_1d(transit_id, "transit_id")
    return ((tid >> np.int64(12)) & np.int64(7)).astype(np.int8)


def load_agis_intervals_csv(agis_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Load Fig. B.3 32-granule reception-time OBMT intervals using stdlib `csv` + NumPy."""
    p = Path(agis_path)
    if not p.is_file():
        raise FileNotFoundError(f"Missing Fig. B.3 agis_intervals.csv: {p}")

    starts: list[float] = []
    stops: list[float] = []
    with p.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "obmt_start" not in reader.fieldnames or "obmt_stop" not in reader.fieldnames:
            raise ArtifactIntegrityError(
                f"{p} must contain 'obmt_start' and 'obmt_stop' columns; found {reader.fieldnames}"
            )
        for row in reader:
            starts.append(float(row["obmt_start"]))
            stops.append(float(row["obmt_stop"]))

    start = np.asarray(starts, dtype=np.float64)
    stop = np.asarray(stops, dtype=np.float64)
    if start.shape != (32,) or stop.shape != (32,):
        raise ArtifactIntegrityError(
            f"Expected 32 granules in {p}, got shapes {start.shape} and {stop.shape}"
        )
    if not (
        np.all(np.isfinite(start))
        and np.all(np.isfinite(stop))
        and np.all(stop > start)
        and np.all(np.diff(start) > 0.0)
    ):
        raise ArtifactIntegrityError(f"Invalid obmt_start / obmt_stop ordering in {p}")
    return start, stop


def assign_granule_and_tau(
    obmt_recv: Any,
    obmt_start: np.ndarray,
    obmt_stop: np.ndarray,
) -> dict[str, np.ndarray]:
    """Assign Fig. B.3 reception-time granule (`1..32`, or `0` if gap/OOB) and raw phase `tau`.

    Parameters
    ----------
    obmt_recv:
        1-D float64 array of reception-time OBMT revolutions (NEVER barycentric!).
    obmt_start, obmt_stop:
        Length-32 float64 arrays of Fig. B.3 granule start/stop boundaries (half-open `[start, stop)`).

    Returns
    -------
    dict with keys:
        - `granule`: `int16` array (`1..32` inside a granule; `0` if gap, before G01, after G32, or non-finite)
        - `in_granule`: `bool` array
        - `before_g01`: `bool` array
        - `after_g32`: `bool` array
        - `in_gap`: `bool` array
        - `tau_raw`: `float64` array (`[-1, +1)` inside a granule; `NaN` outside any granule)
    """
    ob = _to_float64_masked_as_nan(obmt_recv)
    if ob.ndim != 1:
        raise ValueError(f"obmt_recv must be 1-D, got ndim={ob.ndim}")
    start = np.asarray(obmt_start, dtype=np.float64)
    stop = np.asarray(obmt_stop, dtype=np.float64)
    if start.shape != (32,) or stop.shape != (32,):
        raise ValueError(f"Expected (32,) granule bounds, got {start.shape}, {stop.shape}")

    n = ob.shape[0]
    finite = np.isfinite(ob)
    granule = np.zeros(n, dtype=np.int16)
    in_granule = np.zeros(n, dtype=bool)
    before_g01 = np.zeros(n, dtype=bool)
    after_g32 = np.zeros(n, dtype=bool)
    in_gap = np.zeros(n, dtype=bool)
    tau_raw = np.full(n, np.nan, dtype=np.float64)

    if np.any(finite):
        ob_f = ob[finite]
        gr0 = np.clip(np.searchsorted(start, ob_f, side="right") - 1, 0, 31)
        in_gr_f = (ob_f >= start[gr0]) & (ob_f < stop[gr0])
        bef_f = ob_f < start[0]
        aft_f = ob_f >= stop[-1]
        gap_f = (~in_gr_f) & (~bef_f) & (~aft_f)

        gr_1based = np.where(in_gr_f, gr0 + 1, 0).astype(np.int16)
        tau_f = np.full(ob_f.shape[0], np.nan, dtype=np.float64)
        if np.any(in_gr_f):
            g_ok = gr0[in_gr_f]
            span = stop[g_ok] - start[g_ok]
            tau_in = 2.0 * (ob_f[in_gr_f] - start[g_ok]) / span - 1.0
            tau_f[in_gr_f] = np.clip(tau_in, -1.0, 1.0)

        granule[finite] = gr_1based
        in_granule[finite] = in_gr_f
        before_g01[finite] = bef_f
        after_g32[finite] = aft_f
        in_gap[finite] = gap_f
        tau_raw[finite] = tau_f

    return {
        "granule": granule,
        "in_granule": in_granule,
        "before_g01": before_g01,
        "after_g32": after_g32,
        "in_gap": in_gap,
        "tau_raw": tau_raw,
    }


def sanitize_json_value(obj: Any) -> Any:
    """Recursively convert NumPy/Path types to RFC-8259 JSON-safe values (NaN/Inf -> None)."""
    if obj is None or isinstance(obj, (bool, str, int)):
        return obj
    if isinstance(obj, np.bool_):
        return bool(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, Path):
        return str(obj)
    if isinstance(obj, np.ndarray):
        return [sanitize_json_value(x) for x in obj.tolist()]
    if isinstance(obj, dict):
        return {str(k): sanitize_json_value(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize_json_value(x) for x in obj]
    raise TypeError(f"Unsupported type for JSON serialization: {type(obj)!r}")
