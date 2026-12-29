# Empirical Chromaticity Templates for *Gaia* DR4 Epoch Astrometry

Community data and software release (`v1.0.1`) accompanying the *Astrophysical Journal Supplement Series* (ApJS) manuscript:

> **Empirical Chromaticity Templates for *Gaia* DR4 Epoch Astrometry: Calibration, Binary-Orbit Validation, and Software**  
> You Wu, Jiao Li, and Chao Liu  
> Corresponding authors: You Wu (`wuyou@nao.cas.cn`), Chao Liu (`liuchao@nao.cas.cn`)  
> Zenodo archive (all versions / latest `v1.0.1`): [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25728821.svg)](https://doi.org/10.5281/zenodo.25728821)

This self-contained repository distributes the MIT-licensed Python package `gaia_chromaticity` (`v1.0.1`), the two SHA-256-locked 192-parameter empirical along-scan (AL) chromaticity templates (`C_md_allsky_weighted_b3` for M dwarfs and `C_bl_allsky_balanced` for extreme-blue stars), all eight frozen machine-readable companion CSV tables (including complete 12-parameter Thiele–Innes + Campbell orbital solutions and unified $1\sigma$ formal & *Gaia*-NSS excess-jitter uncertainties for all binary validation cohorts), a per-epoch reproducibility, covariance, and injection–recovery bundle covering all 367 Section 4 validation sources plus 76 M-dwarf and 76 extreme-blue bright ($G \le 14.5$) sky-disjoint single stars (`reproducibility/`, $N = 512$ unique sources, with 7 bright blue singles shared with `blue_31`), and standalone observational/benchmark summaries plus the deterministic figure script to regenerate all eight publication figures offline.

---

## Repository Layout

```text
.
├── CITATION.cff                     # Standard Citation File Format (CFF 1.2.0) metadata
├── LICENSE                          # MIT license
├── README.md                        # Top-level release overview & quickstart
├── RELEASE_MANIFEST.md              # SHA-256 digests for all templates, 8 CSV tables, figure script & 8 summary files, and reproducibility/
├── code/
│   └── gaia_chromaticity/           # Installable pure-Python + NumPy package (v1.0.1)
│       ├── LICENSE
│       ├── PACKAGE_LOCK.sha256      # Cryptographic lock for all package source, data, doc, example, and test files
│       ├── README.md                # Full API, CLI, and 18 failure-code documentation
│       ├── pyproject.toml
│       ├── examples/
│       │   ├── example_m_dwarf_binary.csv
│       │   ├── example_blue_single.csv
│       │   └── run_example.py
│       ├── src/gaia_chromaticity/   # Core package & bundled frozen data/ artifacts
│       └── tests/                   # Automated unit & CLI test suite
├── tables/
│   ├── README.md                    # Schema & manuscript mapping for all 8 companion CSV tables
│   ├── agis_32_granules.csv         # 32 rows (9 cols)   — Section 2.1, Table 4, Table A1
│   ├── red_pool_4487_manifest.csv   # 4,487 rows (14 cols) — Table 1, Table 4, Figure 3(a)
│   ├── blue_pool_3064_manifest.csv  # 3,064 rows (15 cols) — Table 1, Table 4, Figure 3(b)
│   ├── training_source_ids_2805.csv # 2,805 rows (10 cols) — Table 1, Table 4, Figure 5(a)
│   ├── red_127_blind_results.csv    # 127 rows (143 cols) — Table 1, Table 2, Table 4, Section 4.2 (12p+SE & RVS/RV12), Figures 3(a) & 4(a), Table A2
│   ├── blue_31_holdout_results.csv  # 31 rows (98 cols)  — Table 1, Table 2, Table 4, Section 4.2 (5p+SE & 5-fold CV), Figures 3(b), 4(b), & 5(a)
│   ├── blue_105_binaries_posthoc.csv# 105 rows (178 cols) — Table 1, Table 4, Sections 4.4–4.5 (12p+Campbell+SE), Figures 3(b), 5, 6(b), 7, 8(a)–(b)
│   └── red_104_official_refits.csv  # 104 rows (156 cols) — Table 1, Table 4, Sections 4.4–4.5 (12p+Campbell+SE), Figures 6(a) & 8(a)–(b)
├── reproducibility/
│   ├── README.md                    # 5p/12p Thiele–Innes & Campbell equations, covariance conventions & CLI usage
│   ├── verify_and_refit_all.py      # Unified verifier & refit runner across all 4 cohorts (367 sources, 734 solutions)
│   ├── refit_red_127.py             # Dedicated red_127 verifier & unseeded 12p / RV-only / RV12 / 5-fold CV runner
│   ├── red_127_blind_epochs.csv     # 11,117 per-transit Gaia DR4 astrometry rows (127/127 sources)
│   ├── red_127_blind_rvs_epochs.csv # 5,453 per-epoch Gaia DR4 RVS velocity & error rows (127/127 sources)
│   ├── red_127_blind_12p_cov.npz    # Exact 12x12 formal covariance matrices for 127 x 2 = 254 orbits
│   ├── blue_31_holdout_epochs.csv   # 2,316 per-transit G02–G32 astrometry rows (31/31 sources)
│   ├── blue_31_holdout_5p_cov.npz   # Exact 5x5 formal covariance matrices for 31 x 2 = 62 single-star solutions
│   ├── red_104_official_epochs.csv  # 8,543 official-mask (t_d >= -945.39 d) per-transit astrometry rows (104/104 sources)
│   ├── red_104_official_12p_cov.npz # Exact 12x12 formal covariance matrices for 104 x 2 = 208 orbits
│   ├── blue_105_official_epochs.csv # 8,186 official-mask (t_d >= -945.39 d) per-transit astrometry rows (105/105 sources)
│   ├── blue_105_official_12p_cov.npz# Exact 12x12 formal covariance matrices for 105 x 2 = 210 orbits
│   ├── red_76_bright_single_epochs.csv  # 4,944 per-transit astrometry rows (76 bright G <= 14.5 sky-disjoint M-dwarf singles)
│   ├── blue_76_bright_single_epochs.csv # 5,719 per-transit astrometry rows (76 bright G <= 14.5, plx > 0.10 sky-disjoint blue singles)
│   └── run_injection_recovery.py    # Deterministic G <= 14.5 12p ground-truth injection-recovery benchmark (Figure 8c-d)
└── figures/
    ├── make_figures.py              # Standalone deterministic generator for all 8 ApJS figures
    └── data/                        # 8 frozen observational & benchmark summary files (JSON/CSV)
```

---

## Installation

Requires Python `>=3.9` and NumPy `>=1.21` (optional `matplotlib` is only needed if regenerating the eight figures via `figures/make_figures.py`, and optional `scipy` is only needed for `--mode refit` / `--mode cv` nonlinear binary optimization in `reproducibility/`):

```bash
pip install ./code/gaia_chromaticity
```

---

## Quickstart

### Python API — Red M Dwarfs (`M_dwarf`)

```python
from gaia_chromaticity import MDwarfChromaticityCorrector, compute_bary_day_j2015

corr = MDwarfChromaticityCorrector()  # verifies bundled SHA-256 digests
res = corr.correct(
    al_mas=al,
    transit_id=tid,                   # exact int64
    obs_time_tcb=t_ns,                # exact int64 reception ns since J2010.0
    obs_time_bary_corr=bary_corr_ns,  # optional; NEVER used for granule/tau
    nu_eff_used_in_astrometry=nu_ep,  # per-epoch 1-D array (required for binaries)
    g_mag=14.2,
    m_g=10.1,
    parallax_mas=15.1,
    ipd_frac_multi_peak=0,
    is_binary=True,
)
al_fit = res.al_corrected_mas  # untouched raw AL if res.recommend_keep_raw
bary_days = compute_bary_day_j2015(t_ns, bary_corr_ns)
```

### Python API — Extreme-Blue Stars (`Blue_allsky_extreme`)

```python
from gaia_chromaticity import BlueChromaticityCorrector, compute_bary_day_j2015

corr = BlueChromaticityCorrector()    # verifies bundled SHA-256 digests
res = corr.correct(
    al_mas=al,
    transit_id=tid,                   # exact int64
    obs_time_tcb=t_ns,                # exact int64 reception ns since J2010.0
    obs_time_bary_corr=bary_corr_ns,  # optional; NEVER used for granule/tau
    nu_eff_used_in_astrometry=nu_ep,
    g_mag=14.62,
    bp_rp=-0.245,
    ipd_frac_multi_peak=0,
    is_binary=False,
)
al_fit = res.al_corrected_mas  # untouched raw AL if res.recommend_keep_raw
```

### Preparing Transit-Level Inputs from Raw *Gaia* DR4 Epoch Tables

In raw *Gaia* DR4 `EpochAstrometryGoldenSample` and DataLink `EPOCH_ASTROMETRY` tables, each transit row stores variable-length per-CCD arrays (`centroid_pos_al`, `centroid_pos_error_al`, `obs_time_tcb`, `used_by_agis_al`). Build the 1-D transit-level inputs (`1 element = 1 transit`) before calling `.correct(...)`:

1. Keep unblended, single-peak transits (`not multipeak and not blended`, or apply the published `EPOCH_FLAGS_NSS` transit mask when refitting catalog NSS orbits).
2. Within each kept transit, select CCDs with `used_by_agis_al == True` and finite positive `centroid_pos_error_al` (e.g., $\ge 5$ CCDs for single-star/SB1 fits, or all NSS-retained CCDs under official NSS masks).
3. Compute the inverse-variance weighted transit centroid `al_mas = sum(w * y) / sum(w)` with `w = 1 / err**2`, take an AGIS-used CCD's exact `int64` `obs_time_tcb` (e.g., `ns_used[len(ns_used) // 2]`; the nine AF CCDs span only $\sim 40\,\mathrm{s} \approx 1.8 \times 10^{-4}\,\mathrm{rev}$, shifting the template by $< 0.01\,\mu\mathrm{as}$), and pass the transit's exact `int64` `transit_id` and per-transit `nu_eff_used_in_astrometry` (plus scalar `obs_time_bary_corr` if barycentric days are also desired).

### Command-Line Interface (CLI)

```bash
# Verify all 7 bundled frozen template & boundary SHA-256 digests
python3 -m gaia_chromaticity verify
python3 -m gaia_chromaticity info

# Correct an M-dwarf epoch-astrometry CSV
python3 -m gaia_chromaticity m_dwarf \
    --input code/gaia_chromaticity/examples/example_m_dwarf_binary.csv \
    --output corrected_m_dwarf.csv \
    --summary-json corrected_m_dwarf_summary.json

# Correct an extreme-blue epoch-astrometry CSV
python3 -m gaia_chromaticity blue \
    --input code/gaia_chromaticity/examples/example_blue_single.csv \
    --output corrected_blue.csv \
    --summary-json corrected_blue_summary.json
```

Whenever any applicability or quality gate fails (`mode` in `{"diagnostic_only", "rejected"}`), `recommend_keep_raw` is `True` and `al_corrected_mas` equals `al_uncorrected_mas` unchanged while `al_if_subtracted_mas` preserves the diagnostic subtraction. See [`code/gaia_chromaticity/README.md`](code/gaia_chromaticity/README.md) for all 18 machine-readable failure codes and full API details.

---

## Verification & Offline Figure Regeneration

Run from the root of this release checkout (no network access or external directories required):

```bash
# 1. Verify package cryptographic lock and run unit/CLI tests (including -O)
(cd code/gaia_chromaticity && shasum -a 256 -c PACKAGE_LOCK.sha256)
PYTHONPATH=code/gaia_chromaticity/src python3 -m unittest discover -s code/gaia_chromaticity/tests -v
PYTHONPATH=code/gaia_chromaticity/src python3 -O -m unittest discover -s code/gaia_chromaticity/tests -v
PYTHONPATH=code/gaia_chromaticity/src python3 -m gaia_chromaticity verify
PYTHONPATH=code/gaia_chromaticity/src python3 -m gaia_chromaticity info

# 2. Verify all 4 validation cohorts (367 sources, 734 solutions & covariances) and Section 4 stats
python3 reproducibility/verify_and_refit_all.py --mode verify
python3 reproducibility/refit_red_127.py --mode verify
# Optional (requires SciPy): independently re-run refits, 5-fold CV, or G <= 14.5 injection-recovery from scratch
python3 reproducibility/verify_and_refit_all.py --mode refit --cohort all --limit 2
python3 reproducibility/run_injection_recovery.py --output /tmp/injection_recovery_check.json

# 3. Run bundled Python examples for both modules
python3 code/gaia_chromaticity/examples/run_example.py

# 4. Regenerate all 8 publication figures (vector PDF + 300 dpi PNG)
SOURCE_DATE_EPOCH=0 python3 figures/make_figures.py
# Optional: write figures to an alternate output directory
OUT_DIR=/tmp/gaia_chromaticity_figs SOURCE_DATE_EPOCH=0 python3 figures/make_figures.py
```

---

## License & Citation

Released under the MIT License (see [`LICENSE`](LICENSE) and [`CITATION.cff`](CITATION.cff)).
