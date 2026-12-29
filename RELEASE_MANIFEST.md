# Release Manifest — `gaia_chromaticity` (`v1.0.1`) & Companion ApJS Data

Manuscript: **Empirical Chromaticity Templates for *Gaia* DR4 Epoch Astrometry: Calibration, Binary-Orbit Validation, and Software**  
Authors: You Wu, Jiao Li, and Chao Liu (Corresponding authors: You Wu, `wuyou@nao.cas.cn`; Chao Liu, `liuchao@nao.cas.cn`)  
Journal: *The Astrophysical Journal Supplement Series* (ApJS)  
Citation metadata: [`CITATION.cff`](CITATION.cff) (`067b5fe0d03818c348fdc3899ed65dc08f6bfdbebd75f1b43da9011c15544de6`)

This manifest binds the released Python package (`gaia_chromaticity v1.0.1`), the seven bundled calibration artifacts, all **eight** frozen machine-readable companion CSV tables, the eight standalone observational and benchmark summary files used (together with the companion CSV tables and bundled templates) to regenerate all eight publication figures offline, and the standalone per-epoch reproducibility, analytical covariance, and injection–recovery bundle (`reproducibility/`, covering all 367 Section 4 validation sources [734 full-series solutions] plus 76 M-dwarf and 76 Galactic-field extreme-blue bright $G \le 14.5$ sky-disjoint singles for Section 4.5 / Figure 8(c)–(d), $N = 512$ unique sources, with 7 bright blue singles shared with `blue_31`).

---

## 1. Released Calibration Modules (`code/gaia_chromaticity/`)

| Module | Template | Training Pool | Status | Package Lock |
|---|---|---|---|---|
| `M_dwarf` | `C_md_allsky_weighted_b3` (`v1.0`) | 3,448 clean WC1 M dwarfs (147 L2 / 1,765 L4; 280,085 G02–G32 transits) | Frozen | `code/gaia_chromaticity/PACKAGE_LOCK.sha256` |
| `Blue_allsky_extreme` | `C_bl_allsky_balanced` (`v1.0`) | 2,805 clean WC1 extreme-blue stars (154 L2 / 1,408 L4; 224,696 kept G02–G32 transits) | Frozen | `code/gaia_chromaticity/PACKAGE_LOCK.sha256` |

### Bundled Calibration Artifacts (`code/gaia_chromaticity/src/gaia_chromaticity/data/`)

| File | Module | SHA-256 |
|---|---|---|
| `C_md_allsky_weighted_b3.npz` | `M_dwarf` | `acde6b510202110e6bb3f49545b0fc92836621f0d79330ccb0e0ee9a8b637132` |
| `granule_boundaries_b3.json` | `M_dwarf` | `13a30d98c4c825c36355bb1ccd2c8c7ad4fe14f741a0999097cfce358b6c5fb3` |
| `C_md_allsky_weighted_b3_metadata.json` | `M_dwarf` | `f16696ff0b99e6458ce0d94d3134f9910a28c9e3884ba709374649a87775533b` |
| `C_bl_allsky_balanced.npz` | `Blue_allsky_extreme` | `8f60adcdda8d84accbdd646023166752390e6b9cf00239f1785984dc61681b61` |
| `C_bl_allsky_balanced_tau_bounds.json` | `Blue_allsky_extreme` | `c9241a685e65088926b416993b7cc9173aeb1c1dd21254f75d4a1e2ead1fa2e5` |
| `C_bl_allsky_balanced_metadata.json` | `Blue_allsky_extreme` | `ee31e3d59e97071d28333fc47f232f2ae0ff6c51e7c9b3389c448445d0275ea9` |
| `agis_intervals.csv` | `Blue_allsky_extreme` | `1687bded33af627471f6fa45b18f3db995ccf7f8fda25823904681de7c9036f6` |

---

## 2. Frozen Companion CSV Tables (`tables/`)

All eight companion tables are distributed as frozen release outputs. Every *Gaia* `source_id` is stored as an exact 64-bit integer string.

| File | Rows (Cols) | ApJS Manuscript Usage | SHA-256 |
|---|---:|---|---|
| `tables/agis_32_granules.csv` | 32 (9) | Table 4, Section 2.1, Table A1 (Appendix A) | `dd871f11026551ffd3637f565888fecb04a79e16c734ae8939904270d73b99b7` |
| `tables/red_pool_4487_manifest.csv` | 4,487 (14) | Table 1, Table 4, Figure 3(a) | `7fbd75613e516995356a72dadf4f9777ff9b6d174653957aa9cda7ba00eccc87` |
| `tables/blue_pool_3064_manifest.csv` | 3,064 (15) | Table 1, Table 4, Figure 3(b) | `93af880c1241988e9aa8b1f71483c2348c4db2ea43d050af2886034ea1420935` |
| `tables/training_source_ids_2805.csv` | 2,805 (10) | Table 1, Table 4, Figure 5(a) | `bdbcee2b589c920f48e1ff86db562c79f7f99fbf47350ed3c4ed1c3382dc7161` |
| `tables/red_127_blind_results.csv` | 127 (143) | Table 1, Table 2, Table 4, Section 4.2 (full 12p Thiele–Innes + 1σ errors & RVS/RV12), Figure 3(a), Figure 4(a), Table A2 | `f85d954d26a5e9b10706140556a2569f55b3a47b06cb80881db82246485e2385` |
| `tables/blue_31_holdout_results.csv` | 31 (98) | Table 1, Table 2, Table 4, Section 4.2 (full 5p + 1σ errors & 5-fold CV), Figure 3(b), Figure 4(b), Figure 5(a) | `19f0a37af4d82f8267e5dbcf59770f4422655073f7c0b310ea726188dc1251fa` |
| `tables/blue_105_binaries_posthoc.csv` | 105 (178) | Table 1, Table 4, Sections 4.4–4.5 (full 12p + Campbell + formal/jitter 1σ errors), Figure 3(b), Figures 5, 6(b), 7, 8(a)–(b) | `17860e4ad960f9ccd31fcdc52f988f39c897c240130d7b911b5582f4fd617c07` |
| `tables/red_104_official_refits.csv` | 104 (156) | Table 1, Table 4, Sections 4.4–4.5 (full 12p + Campbell + formal/jitter 1σ errors), Figure 6(a), Figure 8(a)–(b) | `982d7920a37e32412f0d6671d46f870ca0acbeaff3044663041d983880f4f0e2` |

---

## 3. Standalone Figure Generator & Summary Inputs (`figures/`)

Deterministic figure generator (`figures/make_figures.py`) and bundled observational summaries (`figures/data/`) enabling offline, self-contained regeneration of all eight publication figures (Figures 3, 4, 5, 6, and 8 read directly from `tables/*.csv`; pre-rendered vector PDFs and 300 dpi PNGs generated with `SOURCE_DATE_EPOCH=0` are included in `figures/`, with all eight PDFs matching the manuscript figures byte-for-byte):

| File | ApJS Manuscript Usage | SHA-256 |
|---|---|---|
| `figures/make_figures.py` | Figures 1–8 offline deterministic generator | `bd94e7b814caa18885a258593aaba6b7b40e33086a3226aa0287501957e1b8f2` |
| `figures/data/granule_32_summary.json` | Figure 1(a) | `af3f0e446ff0d3c182a52de832de0c62d3766d76141c754714a24c99344121af` |
| `figures/data/bright_gate_summary.json` | Figure 1(b) | `963977c9515619bf2c2360e263f801b3d1fd8258b8e538e7caf4469828a64808` |
| `figures/data/g02_g06_zoom_data.json` | Figure 2 | `4e07c6d8308ed24228febbafbeec1baed14b9dcc447ea447448060a7a7b9627d` |
| `figures/data/redder_sdb_35_photometry.csv` | Figure 5(a) | `a69aa5cc6380f71eecdd0a342487038c89ba8d671a9fd68727a7adb8e03ad34c` |
| `figures/data/red_late_expanded_bins.csv` | Section 2.2 (archived late-mission WC1 M-dwarf vs. red-giant summary bins) | `8b414880401833e33cd4de08ff16866eee0f18d8cf74fcb6a398b606e8835216` |
| `figures/data/red_matched_md_rg_bins.csv` | Section 2.2 (archived matched M-dwarf vs. red-giant contrast bins) | `60702751efcfbca5988973ad1f63d66a79e285c654348722eaf8561d7e6cc7cf` |
| `figures/data/case_epoch_residuals.json` | Figure 7 | `6e64e74b5eaaee6742775da9ae646907e572b061abed938639f866b5e22c2b35` |
| `figures/data/injection_recovery_g145_summary.json` | Figure 8(c)–(d), Section 4.5 ($G \le 14.5$ single-star 12p injection–recovery benchmark) | `aed050885ba91c8382bd817e9679219b625f3cf6660735259cd26bdf3dd3386a` |

---

## 4. Multi-Cohort Per-Epoch Reproducibility & Injection–Recovery Bundle (`reproducibility/`)

Per-transit astrometry (`40,825` transit rows across `512` unique sources: `30,162` rows across the `367` validation sources plus `4,944` rows across `76` bright $G \le 14.5$ sky-disjoint M-dwarf singles and `5,719` rows across `76` bright $G \le 14.5$, $\varpi > 0.10\,\mathrm{mas}$ sky-disjoint extreme-blue singles [7 shared with `blue_31` + 69 newly archived]), per-epoch RVS radial velocities (`5,453` RV rows), exact analytical formal covariance matrices (`734` solutions across `367` unique sources), and standalone CLI runners enabling complete independent verification, refitting across all four Section 4 validation cohorts (`red_127`, `blue_31`, `red_104`, and `blue_105`), and offline regeneration of the Section 4.5 / Figure 8(c)–(d) ground-truth injection–recovery benchmark:

| File | Scope | SHA-256 |
|---|---|---|
| `reproducibility/verify_and_refit_all.py` | Unified verifier (`--mode verify`, stdlib + NumPy) & refit runner (`--mode refit`) for all 4 cohorts (`367` sources, `734` solutions) | `20192ed441c8c3b1cfe0208e28e02a13febfd76ddefc5cad7e0ae90fb57559df` |
| `reproducibility/refit_red_127.py` | Dedicated `red_127` verify / unseeded 12p+RV12 refit / 5-fold CV script | `a310e9fa7393f9e0995d0c11e4a7a22acdb793805927a20ead6c2560b3c2a164` |
| `reproducibility/red_127_blind_epochs.csv` | 11,117 per-transit astrometry rows (`127/127` sources; `11,068` scored G02–G32 transits) | `83bcd18bfda4a79354c2e606003723bd9f2e798d879cff2ceedf1f0477aeadb0` |
| `reproducibility/red_127_blind_rvs_epochs.csv` | 5,453 per-epoch RVS radial-velocity rows (`127/127` sources) | `c93e2f19b55abf827de2ac3bc05f3504933aabeef3cd8074726c0b73ea384c7d` |
| `reproducibility/red_127_blind_12p_cov.npz` | Exact $12 \times 12$ formal covariances `(127, 12, 12)` for `raw` & `new` + full $\boldsymbol{\theta}_{12}$, $\chi^2$, `dof`, Fisher condition numbers | `29d7dec230210a579dd93a8bd384d0e4fcdae70bde1c2bf723d5d64efc99a9fb` |
| `reproducibility/blue_31_holdout_epochs.csv` | 2,316 per-transit G02–G32 astrometry rows (`31/31` sources) | `6efaba43982bf3007a1bc9cb2a991b3e1965379a8b84eb8f0779a9caa67aa258` |
| `reproducibility/blue_31_holdout_5p_cov.npz` | Exact $5 \times 5$ formal covariances `(31, 5, 5)` for `raw` & `new` + full $\boldsymbol{\theta}_5$, $\chi^2$, `dof` | `b6cf6fe9d247a8b931495b317877d98ad84964db10f2c8d6ccb21d26ffa901b5` |
| `reproducibility/red_104_official_epochs.csv` | 8,543 official-mask ($t_{\mathrm{d}} \ge -945.39\,\mathrm{d}$) per-transit astrometry rows (`104/104` sources) | `155e56c9ef3b237d9fe03ce0df11dec29cfe69f0f66ba77c9c4bc2fb458be38c` |
| `reproducibility/red_104_official_12p_cov.npz` | Exact $12 \times 12$ formal covariances `(104, 12, 12)` for `raw` & `new` + $\boldsymbol{\theta}_{12}$, `jit_mas`, `rescaled_scale`, $\chi^2$, `dof`, Fisher condition numbers | `32d5b9c64061b2a30647a69082031b6ec04288decab2770adce681175034e83e` |
| `reproducibility/blue_105_official_epochs.csv` | 8,186 official-mask ($t_{\mathrm{d}} \ge -945.39\,\mathrm{d}$) per-transit astrometry rows (`105/105` sources) | `57eb8a8538ef8cba1ad7d056ab5ef58f6c9d280e4aac47736f4025883f98d524` |
| `reproducibility/blue_105_official_12p_cov.npz` | Exact $12 \times 12$ formal covariances `(105, 12, 12)` for `raw` & `new` + $\boldsymbol{\theta}_{12}$, `jit_mas`, `rescaled_scale`, $\chi^2$, `dof`, Fisher condition numbers | `eb3d36dae9501a26aad31236c81e29f4b030ae05d1585a83011fb8481059372f` |
| `reproducibility/red_76_bright_single_epochs.csv` | 4,944 per-transit astrometry rows for 76 sky-disjoint bright ($G \le 14.5$) M-dwarf singles (zero overlap with training or validation cohorts) | `9bd5d5b25f329a88d31bb8167782261ca75697bb20f4e7d006277492148436e6` |
| `reproducibility/blue_76_bright_single_epochs.csv` | 5,719 per-transit astrometry rows for 76 sky-disjoint bright ($13.0 \le G \le 14.5$, $\varpi > 0.10\,\mathrm{mas}$) Galactic-field extreme-blue singles (zero ID/L4/L5 overlap with `frozen_2805`, zero overlap with `blue_105`; 7 shared with `blue_31` + 69 newly archived) | `2cc59fe26b814a3ed2196c35fc7a4007a4745ae6fa2a53d4a7e2d38029668045` |
| `reproducibility/run_injection_recovery.py` | Deterministic offline $G \le 14.5$ single-star 12p injection–recovery runner (regenerates `figures/data/injection_recovery_g145_summary.json`) | `03ceed58b1b8f5047537b886228da2a9d4556188dc08bf72ee0caf86dc735d82` |
| `reproducibility/README.md` | Schema, 5p & 12p Thiele–Innes / Campbell equations, covariance conventions, CLI usage | `a4cb9f3c2c52f9e34a66774644f23345b8c4cf463f886d0232b88c79658daf35` |

---

## 5. Holdout Isolation, Refit & Convergence Summary

*(Terminology note: the manuscript's `corrected` model label corresponds to the frozen literal `new` prefix in the CSV/NPZ archives and the `template` key in `figures/data/injection_recovery_g145_summary.json`.)*

- **M-dwarf blind holdout (`tables/red_127_blind_results.csv`, $N = 127$; Table 2, Figure 4(a), Table A2):**
  - **Isolation:** 0 `source_id`, 0 HEALPix L4, and 0 L5 overlap with the 3,448-star M-dwarf training pool.
  - **Cohorts:** 108 primary WC0+WC1 systems (47 WC0 + 61 WC1; 94 clean + 14 catalog-flagged multi-star systems) and 19 bright gated ($G < 12$) systems evaluated separately.
  - **Convergence & secondary checks:** The frozen M-dwarf template (`corrected` / CSV `new`) converged on **108/108** primary systems and **19/19** gated systems. On the primary `static -> corrected` (CSV `new`) comparison, **107/108** systems are paired (`100/107` wins, median $\Delta\chi^2 = +119.71$, 95% L4-cluster CI $[+109.65, +141.31]$, median $\Delta\mathrm{RMS} = +12.70\,\mu\mathrm{as}$), because one deliberately retained flagged WC0 multi-star system (`Gaia DR4 5139404526921251840`, carrying `nss_multiplicity` and `nss_resolved_pair_reverse`) failed to converge in `static` fold 2 (also `both` fold 2 and `swap` fold 3; all-target worst/best-case median bounds $[+119.33, +121.76]$). One clean WC1 binary (`4409929349881553408`) failed to converge in `both` and `center` fold 0. All five baseline/ablation fold non-convergences are recorded verbatim in the `failures` column of `tables/red_127_blind_results.csv`, alongside all 127 complete full-series 12-parameter Thiele–Innes orbit vectors and $1\sigma$ formal uncertainties (`raw_full_*`, `new_full_*`, `full_12p_dof`, `full_*`; paired with exact $12 \times 12$ covariances and per-epoch astrometry/RVS tables in `reproducibility/`) and independent RVS/RV12 checks (`n_rv`, `rv_only_*`, `rv12_*`; primary 108/108: $|\Delta P|/P = 0.019\%$, $|\Delta a_0|/a_0 = 0.54\%$, $|\Delta e| = 0.0089$, $|\Delta\varpi| = 4.8\,\mu\mathrm{as}$ [signed $-0.2\,\mu\mathrm{as}$]; RV12 `68/108` improved, median $+0.0862$, sign-test $p = 0.0091$; RVS period error $0.206\% \to 0.180\%$, eccentricity error $0.0787 \to 0.0783$).
- **Extreme-blue blind holdout (`tables/blue_31_holdout_results.csv`, $N = 31$; Table 2, Figure 4(b)):**
  - **Isolation:** 0 `source_id`, 0 HEALPix L4, and 0 L5 overlap with the 2,805-star extreme-blue training pool; 16 L2 / 27 L4 cells.
  - **Scope & results:** Covers $\nu_{\mathrm{eff}} \in [1.7906, 1.8401]\,\mu\mathrm{m}^{-1}$; wins **31/31** vs `raw` (median $\Delta\chi^2 = +26.02$, $\Delta\mathrm{RMS} = +10.76\,\mu\mathrm{as}$) and **29/31** vs `static` (median $\Delta\chi^2 = +15.30$, $\Delta\mathrm{RMS} = +7.45\,\mu\mathrm{as}$), with complete 5-parameter astrometric vectors, $1\sigma$ formal errors, per-transit astrometry, and $5 \times 5$ covariances archived in `reproducibility/`. Support across $[1.85, 1.89]\,\mu\mathrm{m}^{-1}$ is established via internal L4 CV ($N = 642$) and post-hoc binaries ($N = 16$).
- **Independent official-mask red orbital refits (`tables/red_104_official_refits.csv`, $N = 104$; Table 1, Table 4, Sections 4.4–4.5, Figures 6(a) & 8(a)–(b)):**
  - **Cohort:** Stratified diagnostic sample of 104 published M-dwarf `NssTwoBodyOrbit` solutions (`103` `Elliptical` + `1` `Faceon`; 38 L2 / 100 L4 cells; 8,543 official-mask transits; `source_id`-disjoint from training and blind holdouts), comprising 42 validated in-domain ($G \le 15.8$, $1.24 \le \nu_{\mathrm{eff}} < 1.36\,\mu\mathrm{m}^{-1}$, $P \le 3000\,\mathrm{d}$), 49 diagnostic WC2 ($G \ge 16$), and 13 additional edge/long-period diagnostic systems, with complete 12-parameter Thiele–Innes vectors, Campbell angles $(i, \omega, \Omega)$, formal and unified *Gaia*-NSS iterative-jitter $1\sigma$ uncertainties, per-transit astrometry, and $12 \times 12$ covariances archived in `reproducibility/`.
  - **Results:** Overall **90/104** improve (**89/103** for $P \le 3000\,\mathrm{d}$); within the validated domain ($N = 42$), **41/42** improve (median $\mathrm{gof}$: $5.52 \to 2.40$), doubling survival under the manuscript's unified joint quality cut ($\mathrm{gof} < 4$ and $\mathrm{sig} > 10$) from **14/42 to 28/42** ($+15/{-}1$; under the single-threshold $\mathrm{gof} < 4$ cut alone, survival rises from **14/42 to 29/42**, $+15/{-}0$, exact two-sided McNemar $p_2 = 6.1 \times 10^{-5}$), whereas the sign-reversed control improves **0/104**.
- **Extreme-blue post-hoc binary benchmark (`tables/blue_105_binaries_posthoc.csv`, $N = 105$; Table 1, Table 4, Sections 4.4–4.5, Figures 5, 6(b), 7, 8(a)–(b)):**
  - Strictly post-hoc (not a blind holdout): 91 in-domain `Orbital` binaries (0 `source_id` overlap; 43 L4-disjoint, 48 L4-overlap; joint-cut ($\mathrm{gof} < 4$, $\mathrm{sig} > 10$) survival $44 \to 78/91$ [$+35/{-}1$, McNemar $p_2 = 1.08 \times 10^{-9}$], CV $83/91$ vs `static`) plus 10 out-of-domain `Orbital` and 4 `OrbitalAlternative` binaries, with complete 12-parameter Thiele–Innes vectors, Campbell angles $(i, \omega, \Omega)$, formal and *Gaia*-NSS iterative-jitter $1\sigma$ uncertainties, per-transit astrometry, and $12 \times 12$ covariances archived in `reproducibility/`. Across all 133 in-domain official-mask binaries (`42` red + `91` blue; $a_{0,\mathrm{raw}} \ge 289\,\mu\mathrm{as}$, median $1.70\,\mathrm{mas}$ red / $582\,\mu\mathrm{as}$ blue), median orbital residual rms narrows by $14\%\text{--}16\%$, parameter uncertainties tighten by $\sim 15\%$, and parameter shifts grow steeply toward smaller orbits ($|\Delta e|$ Spearman $\rho = -0.56$, $p = 2.4 \times 10^{-12}$; $|\Delta f_{\mathrm{ph}}|/f_{\mathrm{ph}}$ Spearman $\rho = -0.49$, $p = 2.3 \times 10^{-9}$; Figure 8(a)–(b)).
- **Bright ($G \le 14.5$) single-star 12-parameter ground-truth injection–recovery benchmark (`reproducibility/red_76_bright_single_epochs.csv`, `reproducibility/blue_76_bright_single_epochs.csv`, `reproducibility/run_injection_recovery.py`, `figures/data/injection_recovery_g145_summary.json`; Section 4.5, Figure 8(c)–(d)):**
  - **Isolation:** 76 sky-disjoint $G \le 14.5$ M-dwarf single stars (zero `source_id`, HEALPix L4, and L5 overlap with the 3,448-star red training pool; zero `source_id` overlap with all four validation cohorts; 76/76 improve in 5p residual rms, median $64.2 \to 50.6\,\mu\mathrm{as}$) and 76 sky-disjoint $G \le 14.5$, $\varpi > 0.10\,\mathrm{mas}$ Galactic-field extreme-blue single stars (zero `source_id`, HEALPix L4, and L5 overlap with the 2,805-star blue training pool; zero overlap with `blue_105`; 76/76 improve in 5p residual rms, median $80.8 \to 61.5\,\mu\mathrm{as}$).
  - **Results:** Seeded local 12-parameter Keplerian refits with *Gaia*-NSS iterative-jitter propagation across $a_{0,\mathrm{true}} \in \{100, 150, 250, 500, 1200\}\,\mu\mathrm{as}$ (`152` orbits/tier in each color) yield consistent median `corrected` (JSON `template`) `< raw << flip` true error ordering across all five tiers in eccentricity and semimajor axis (paired win rates $55\%\text{--}66\%$ vs. `raw`; median unsigned fractional $a_0$ error reduced from $16.6\% \to 11.7\%$ red [nearby M-dwarf $f_{\mathrm{ph}}$ error $56.7\% \to 36.3\%$] and $23.0\% \to 14.2\%$ blue at $150\,\mu\mathrm{as}$, and $46.7\% \to 25.4\%$ [$f_{\mathrm{ph}}$: $204\% \to 90\%$] and $72.7\% \to 45.4\%$ at $100\,\mu\mathrm{as}$; signed low-SNR $a_0$ bias reduced from $+15.9\% \to +10.3\%$ red and $+21.7\% \to +14.1\%$ blue at $150\,\mu\mathrm{as}$, and $+46.7\% \to +24.4\%$ and $+72.7\% \to +45.4\%$ at $100\,\mu\mathrm{as}$). Over $250\text{--}1200\,\mu\mathrm{as}$, template subtraction tightens median jitter-propagated $\sigma_{a_0}$ by $18\%\text{--}30\%$ while maintaining near-nominal $1\sigma$ uncertainty coverage ($66\%\text{--}72\%$ red, $62\%\text{--}74\%$ blue across $(a_0, P, e)$; direct-SVD covariance in physical $(h, k, \ln P)$ coordinates with $4{,}560/4{,}560$ jointly converged, full-rank solutions).

---

## 6. Verification Commands (Clean Release Checkout)

```bash
# 1. Cryptographic lock and unit/CLI tests (including -O)
(cd code/gaia_chromaticity && shasum -a 256 -c PACKAGE_LOCK.sha256)
PYTHONPATH=code/gaia_chromaticity/src python3 -m unittest discover -s code/gaia_chromaticity/tests -v
PYTHONPATH=code/gaia_chromaticity/src python3 -O -m unittest discover -s code/gaia_chromaticity/tests -v
PYTHONPATH=code/gaia_chromaticity/src python3 -m gaia_chromaticity verify
PYTHONPATH=code/gaia_chromaticity/src python3 -m gaia_chromaticity info

# 2. Verify all 4 validation cohorts (367 sources, 734 solutions & covariances) and Section 4 stats
python3 reproducibility/verify_and_refit_all.py --mode verify
python3 reproducibility/refit_red_127.py --mode verify
# Optional (requires SciPy; reference env Python 3.12 / NumPy 2.5.5 / SciPy 1.18.1 for byte-exact JSON; pass --output to avoid overwriting the locked file)
python3 reproducibility/run_injection_recovery.py --output /tmp/injection_recovery_check.json

# 3. Standalone offline regeneration of all 8 publication figures (no external directories required)
SOURCE_DATE_EPOCH=0 python3 figures/make_figures.py
```
