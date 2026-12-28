# `gaia_chromaticity`

Public release (`v1.0.0`) of the empirical *Gaia* DR4 epoch along-scan (AL) chromaticity correction package accompanying the *Astrophysical Journal Supplement Series* (ApJS) manuscript:

> **Empirical Chromaticity Templates for *Gaia* DR4 Epoch Astrometry: Calibration, Binary-Orbit Validation, and Software**  
> You Wu, Jiao Li, and Chao Liu (Corresponding authors: You Wu, `wuyou@nao.cas.cn`; Chao Liu, `liuchao@nao.cas.cn`)

- **Scope**: Models and subtracts empirical transit-level AL chromaticity residuals for extreme-color stars in *Gaia* DR4 epoch astrometry. It does **not** replace official *Gaia* DPAC global recalibration, nor does it guarantee orbital parameter accuracy gains on arbitrary binaries. Both the red M-dwarf module and the extreme-blue module are bundled as frozen templates.
- **Minimal dependencies**: Pure Python (`>=3.9`) + `numpy` (`>=1.21`) core. The command-line interface (CLI) and SHA-256 integrity checks use only the Python standard library (`csv`, `json`, `hashlib`, `argparse`).

## Release Modules

| Module | Object Class | Frozen Template | Training Pool | Status |
|---|---|---|---|---|
| `M_dwarf` | Red-end M dwarfs (WC0/WC1) | `C_md_allsky_weighted_b3` (`v1.0`) | 3,448 clean WC1 M dwarfs (147 L2 / 1,765 L4; 280,085 G02–G32 transits) | **Frozen** |
| `Blue_allsky_extreme` | Extreme-blue stars (WC1) | `C_bl_allsky_balanced` (`v1.0`, `L3_bal_vdown_cap10`) | 2,805 clean WC1 extreme-blue stars (154 L2 / 1,408 L4; 224,696 kept G02–G32 transits) | **Frozen** |

---

## Model Specification & Strict Time-Scale Separation

For active *Gaia* DR4 AGIS Effect 5 granules `G02..G32` (`j = 1..31`) and Field of View `f = (transit_id >> 15) & 1` (`0 = PFoV/FoV1`, `1 = FFoV/FoV2`), each frozen 192-parameter (`32 × 2 × 3`) linear template evaluates the AL chromatic residual (in `mas`) at fixed unit amplitude:

$$t_p(j, f, \tau, \nu_{\mathrm{eff}}) = c_0[j, f] + c_\tau[j, f]\,\tilde{\tau} + c_\nu[j, f]\,\bigl(\tilde{\nu}_{\mathrm{eff}} - \nu_{\mathrm{ref}}\bigr)$$

- **M-dwarf module (`C_md_allsky_weighted_b3`)**: $\nu_{\mathrm{ref}} = 1.31\,\mu\mathrm{m}^{-1}$, $\tilde{\nu}_{\mathrm{eff}} = \mathrm{clip}(\nu_{\mathrm{eff}}, 1.24, 1.36)$, and unclipped reception-time phase $\tilde{\tau} = \tau \in [-1, +1]$ mapped onto `granule_boundaries_b3.json`.
- **Extreme-blue module (`C_bl_allsky_balanced`)**: $\nu_{\mathrm{ref}} = 1.80\,\mu\mathrm{m}^{-1}$, $\tilde{\nu}_{\mathrm{eff}} = \mathrm{clip}(\nu_{\mathrm{eff}}, 1.66, 1.90)$, and mandatory per-cell $[p_{01}, p_{99}]$ clipped phase $\tilde{\tau} = \mathrm{clip}(\tau, \tau_{\mathrm{lo}}[j, f], \tau_{\mathrm{hi}}[j, f])$ mapped onto `agis_intervals.csv` and `C_bl_allsky_balanced_tau_bounds.json`.
- **Sign & Units**: `template_mas` is in `mas`; the corrected AL position is `al_corrected_mas = al_mas - template_mas` (applied only when all applicability and quality gates pass).
- **Inactive Granules & Inter-Granule Gaps**: `G01` (`j = 0`) is fixed identically to `[0.0, 0.0, 0.0]` (`template_mas = 0.0`). Transits falling in inter-granule gaps or outside `G01..G32` receive `granule = 0`, `in_granule = False`, `tau_raw = NaN`, and `template_mas = 0.0`.
- **Reception Time ONLY for Granule / $\tau$**:
  - `obs_time_tcb` **must** be exact `int64` nanoseconds since J2010.0 (`float` arrays are rejected to prevent nanosecond precision loss; use explicit `obmt_recv` only as a diagnostic override).
  - `recv_day_j2015 = (obs_time_tcb_i64 - 182625 * 864_000_000_000).astype(float64) / 86_400_000_000_000.0`
  - `obmt_recv = 1717.6256 + 4.0 * recv_day_j2015`
  - Mapped onto the independently redigitized *Gaia* DR4 Figure B.3 32-granule boundaries (`granule_boundaries_b3.json` for M dwarfs; `agis_intervals.csv` for extreme-blue stars; vector-PDF approximations, not DPAC-certified).
  - `obs_time_bary_corr` is **never** added when computing granules or $\tau$.
- **Barycentric Time**: Exposed strictly separately via `compute_bary_day_j2015(obs_time_tcb, obs_time_bary_corr)` (and `bary_day_j2015_to_t_yr_j2017p5(...)`) for astrophysical, astrometric, and orbital fitting.

---

## Applicability Domains & Safe-Failure Behavior

### M-Dwarf Module (`M_dwarf`)

- **Core WC1 domain (`mode == "apply"`, `recommend_keep_raw == False`)**:
  - `13.05 <= g_mag <= 15.80`
  - `m_g > 7.5` **and** `parallax_mas > 1.0` mas (if `m_g` is omitted, `M_G = G + 5 log10(parallax_mas) - 10` is derived from valid `g_mag` and positive `parallax_mas`; missing or invalid `parallax_mas`/`M_G` keeps raw AL)
  - `1.24 <= nu_eff_used_in_astrometry < 1.36` $\mu\mathrm{m}^{-1}$ across all active transits
  - `ipd_frac_multi_peak == 0` (exact zero)
  - `catalog_risk_flag == False`
  - Active `G02..G32` transits $\ge 6$ (`min_g02_g32_transits`)
  - For binaries (`is_binary=True`): `nu_eff_used_in_astrometry` **must** be a per-epoch 1-D array (scalar `GaiaSource` values are hard-rejected)
- **Bright WC0 layer (`mode == "apply_warning"`, `recommend_keep_raw == False`)**:
  - `9.5 <= g_mag < 13.05` with all other core criteria satisfied applies the correction and emits `WC0_OUTSIDE_CORE` in `res.failure_codes`.

### Extreme-Blue Module (`Blue_allsky_extreme`)

- **Default WC1 domain (`mode == "apply"`, `recommend_keep_raw == False`)**:
  - `13.0 <= g_mag <= 15.8` (WC1 regime)
  - `bp_rp < -0.10` (strict inequality)
  - `1.79 <= nu_eff_used_in_astrometry <= 1.89` $\mu\mathrm{m}^{-1}$ across all active transits
  - `ipd_frac_multi_peak == 0` (exact zero)
  - `catalog_risk_flag == False`
  - If `g_class` is provided: WC1 (`g_class == 2`) fraction $\ge 0.80$ (`min_wc1_frac`)
  - Active `G02..G32` transits $\ge 6$ (`min_g02_g32_transits`) and `tau_clip_frac <= 0.25` (`tau_clip_frac_max`)
  - For binaries (`is_binary=True`): `nu_eff_used_in_astrometry` **must** be a per-epoch 1-D array (scalar `GaiaSource` values are hard-rejected)

### Complete Catalog of All 18 Machine-Readable `res.failure_codes`

Whenever any blocking or hard-rejection gate fails (`mode` is `"diagnostic_only"` or `"rejected"`), `res.recommend_keep_raw` is `True` and **`res.al_corrected_mas` equals `res.al_uncorrected_mas.copy()` (untouched)** while `res.al_if_subtracted_mas` retains the proposed subtraction for diagnostic inspection.

| # | Failure Code | Module(s) | Mode | Trigger |
|---:|---|---|---|---|
| 1 | `IPD_NULL_OR_NAN` | Both | `rejected` | `ipd_frac_multi_peak` is `None`/NULL/`NaN` (missing IPD is never treated as 0) |
| 2 | `IPD_NONZERO` | Both | `rejected` | `ipd_frac_multi_peak != 0` |
| 3 | `BINARY_REQUIRES_PER_EPOCH_NU_EFF` | Both | `rejected` | `is_binary=True` with scalar `nu_eff_used_in_astrometry` |
| 4 | `G_BELOW_13_WC0` | `Blue_allsky_extreme` | `diagnostic_only` | `g_mag < 13.0` (bright/WC0 blue stars) |
| 5 | `G_ABOVE_15P8_TRANSITION_OR_WC2` | `Blue_allsky_extreme` | `diagnostic_only` | `g_mag > 15.8` (`(15.8, 16.0]` transition and WC2 blue stars) |
| 6 | `BPRP_NOT_EXTREME_BLUE` | `Blue_allsky_extreme` | `diagnostic_only` | `bp_rp >= -0.10` or `None`/`NaN` |
| 7 | `NU_BELOW_1P79` | `Blue_allsky_extreme` | `diagnostic_only` | Minimum active `nu_eff < 1.79` $\mu\mathrm{m}^{-1}$ |
| 8 | `NU_ABOVE_1P89_OOD` | `Blue_allsky_extreme` | `diagnostic_only` | Maximum active `nu_eff > 1.89` $\mu\mathrm{m}^{-1}$ (no silent extrapolation; diagnostic template clipped at `1.90`) |
| 9 | `HIGH_TAU_CLIP_FRAC` | `Blue_allsky_extreme` | `diagnostic_only` | `tau_clip_frac > tau_clip_frac_max` (default `0.25`) |
| 10 | `LOW_WC1_FRAC` | `Blue_allsky_extreme` | `diagnostic_only` | `g_class` supplied and fraction with `g_class == 2` `< min_wc1_frac` (default `0.80`) |
| 11 | `G_OUT_OF_DOMAIN` | `M_dwarf` | `diagnostic_only` | `g_mag < 9.5` or `g_mag > 15.8` |
| 12 | `MG_OR_PARALLAX_MISSING` | `M_dwarf` | `diagnostic_only` | `parallax_mas` missing/non-finite, or `m_g` omitted and cannot be derived from finite `g_mag` and positive `parallax_mas` |
| 13 | `MG_OR_PARALLAX_OUT_OF_DOMAIN` | `M_dwarf` | `diagnostic_only` | `parallax_mas <= 1.0` mas or effective `M_G <= 7.5` (blocks red giants and distant/luminous red stars) |
| 14 | `NU_OUT_OF_DOMAIN` | `M_dwarf` | `diagnostic_only` | No valid active `nu_eff`, or any active transit has `nu_eff < 1.24` or `nu_eff >= 1.36` $\mu\mathrm{m}^{-1}$ |
| 15 | `CATALOG_RISK_FLAGGED` | Both | `diagnostic_only` | `catalog_risk_flag=True` (NSS multiplicity, ECL/CV/ELL/SYST, QSO/galaxy, resolved pairs) |
| 16 | `INSUFFICIENT_G02_G32_SUPPORT` | Both | `diagnostic_only` | Fewer than `min_g02_g32_transits` (default `6`) active `G02..G32` transits |
| 17 | `NON_FINITE_INPUT` | Both | `diagnostic_only` | Missing/non-finite `g_mag` or non-finite unmasked `al_mas` / `obmt_recv` / `nu_eff` |
| 18 | `WC0_OUTSIDE_CORE` | `M_dwarf` | `apply_warning` | `9.5 <= g_mag < 13.05` bright WC0 layer (correction applied with `recommend_keep_raw=False` unless another blocking or hard-rejection code is present) |

---

## Frozen Artifact SHA-256 Verification

All seven frozen calibration artifacts are bundled in `src/gaia_chromaticity/data/` and cryptographically verified against hardcoded anchors in `core.py`, `DATA_MANIFEST.json`, and `PACKAGE_LOCK.sha256`:

| Module | File | Frozen SHA-256 |
|---|---|---|
| `M_dwarf` | `C_md_allsky_weighted_b3.npz` | `acde6b510202110e6bb3f49545b0fc92836621f0d79330ccb0e0ee9a8b637132` |
| `M_dwarf` | `granule_boundaries_b3.json` | `13a30d98c4c825c36355bb1ccd2c8c7ad4fe14f741a0999097cfce358b6c5fb3` |
| `M_dwarf` | `C_md_allsky_weighted_b3_metadata.json` | `f16696ff0b99e6458ce0d94d3134f9910a28c9e3884ba709374649a87775533b` |
| `Blue_allsky_extreme` | `C_bl_allsky_balanced.npz` | `8f60adcdda8d84accbdd646023166752390e6b9cf00239f1785984dc61681b61` |
| `Blue_allsky_extreme` | `C_bl_allsky_balanced_tau_bounds.json` | `c9241a685e65088926b416993b7cc9173aeb1c1dd21254f75d4a1e2ead1fa2e5` |
| `Blue_allsky_extreme` | `C_bl_allsky_balanced_metadata.json` | `ee31e3d59e97071d28333fc47f232f2ae0ff6c51e7c9b3389c448445d0275ea9` |
| `Blue_allsky_extreme` | `agis_intervals.csv` | `1687bded33af627471f6fa45b18f3db995ccf7f8fda25823904681de7c9036f6` |

Verify bundled checksums at any time:

```bash
python3 -m gaia_chromaticity verify
python3 -m gaia_chromaticity verify --module m_dwarf
python3 -m gaia_chromaticity verify --module blue
python3 -m gaia_chromaticity info
```

---

## Installation & Quickstart

```bash
pip install .
```

### Python API — Red M-Dwarf Module

```python
from gaia_chromaticity import (
    MDwarfChromaticityCorrector,
    compute_bary_day_j2015,
    correct_m_dwarf_epoch_al,
)

corrector = MDwarfChromaticityCorrector()  # verifies all 3 frozen M-dwarf SHA-256 digests

res = corrector.correct(
    al_mas=al_mas,                                  # 1-D float64 (mas)
    transit_id=transit_id,                          # 1-D exact int64
    obs_time_tcb=obs_time_tcb,                      # 1-D exact int64 (ns since J2010.0)
    obs_time_bary_corr=obs_time_bary_corr,          # optional, NEVER used for granule/tau
    nu_eff_used_in_astrometry=nu_eff_epoch,         # 1-D array (mandatory if is_binary=True) or scalar
    g_mag=14.2,
    m_g=10.1,                                       # optional if g_mag & parallax_mas are valid
    parallax_mas=15.1,
    ipd_frac_multi_peak=0,
    g_class=g_class,                                # optional (2 = WC1)
    quality_mask=quality_mask,                      # optional bool mask
    is_binary=True,
    catalog_risk_flag=False,
)

al_for_fit = res.al_corrected_mas  # untouched raw AL if res.recommend_keep_raw
bary_days = compute_bary_day_j2015(obs_time_tcb, obs_time_bary_corr)
```

### Python API — Extreme-Blue Module

```python
from gaia_chromaticity import (
    BlueChromaticityCorrector,
    compute_bary_day_j2015,
    correct_blue_epoch_al,
)

corrector = BlueChromaticityCorrector()  # verifies all 4 frozen blue SHA-256 digests

res = corrector.correct(
    al_mas=al_mas,                                  # 1-D float64 (mas)
    transit_id=transit_id,                          # 1-D exact int64
    obs_time_tcb=obs_time_tcb,                      # 1-D exact int64 (ns since J2010.0)
    obs_time_bary_corr=obs_time_bary_corr,          # optional, NEVER used for granule/tau
    nu_eff_used_in_astrometry=nu_eff_epoch,         # 1-D array (mandatory if is_binary=True) or scalar
    g_mag=14.62,
    bp_rp=-0.245,
    ipd_frac_multi_peak=0,
    g_class=g_class,                                # optional (2 = WC1)
    quality_mask=quality_mask,                      # optional bool mask
    is_binary=False,
    catalog_risk_flag=False,
)

al_for_fit = res.al_corrected_mas  # untouched raw AL if res.recommend_keep_raw
bary_days = compute_bary_day_j2015(obs_time_tcb, obs_time_bary_corr)
```

### Preparing Transit-Level Inputs from Raw *Gaia* DR4 Epoch Tables

Raw *Gaia* DR4 `EpochAstrometryGoldenSample` and DataLink `EPOCH_ASTROMETRY` rows store per-CCD vectors (`centroid_pos_al`, `centroid_pos_error_al`, `obs_time_tcb`, `used_by_agis_al`) for each field-of-view transit, whereas `gaia_chromaticity` operates on 1-D transit-level arrays (`1 element = 1 transit`; `numpy.ndarray`, `pandas.Series`, or `astropy.table.Column`):

1. Filter to unblended, single-peak transits (`not multipeak and not blended`, or apply the official `EPOCH_FLAGS_NSS` transit mask when refitting published NSS solutions).
2. Within each transit, keep CCD measurements with `used_by_agis_al == True` and finite positive `centroid_pos_error_al` (e.g., $\ge 5$ CCDs for uniform single-star/SB1 fits, or all NSS-retained CCDs under `EPOCH_FLAGS_NSS`).
3. Form the inverse-variance weighted transit centroid `al_mas = sum(w * y) / sum(w)` (`w = 1 / err**2`), select an AGIS-used CCD's exact `int64` `obs_time_tcb` (e.g., `ns_used[len(ns_used) // 2]`; the nine AF CCDs span $\sim 40\,\mathrm{s} \approx 1.8 \times 10^{-4}\,\mathrm{rev}$, affecting $t_p$ by $< 0.01\,\mu\mathrm{as}$), and pass the transit's exact `int64` `transit_id` and per-transit `nu_eff_used_in_astrometry` (plus `obs_time_bary_corr` if barycentric timestamps are needed).

### CLI Usage (`m_dwarf`, `blue`, `verify`, `info`)

```bash
# Verify all bundled frozen SHA-256 checksums
python3 -m gaia_chromaticity verify

# Print release metadata and applicability domains for both modules
python3 -m gaia_chromaticity info

# Correct an M-dwarf epoch-astrometry CSV (supports --g-mag, --m-g, --parallax-mas, --ipd, --is-binary, --catalog-risk)
python3 -m gaia_chromaticity m_dwarf \
    --input examples/example_m_dwarf_binary.csv \
    --output corrected_m_dwarf_binary.csv \
    --summary-json corrected_m_dwarf_binary_summary.json

# Correct an extreme-blue epoch-astrometry CSV (supports --g-mag, --bp-rp, --ipd, --is-binary, --catalog-risk)
python3 -m gaia_chromaticity blue \
    --input examples/example_blue_single.csv \
    --output corrected_blue_single.csv \
    --summary-json corrected_blue_single_summary.json

# Run both bundled Python examples
python3 examples/run_example.py
```

### Running the Test Suite & Integrity Lock

```bash
shasum -a 256 -c PACKAGE_LOCK.sha256
PYTHONPATH=src python3 -m unittest discover -s tests -v
PYTHONPATH=src python3 -O -m unittest discover -s tests -v
```
