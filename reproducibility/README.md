# Multi-Cohort Per-Epoch Reproducibility, Covariance & Injection–Recovery Bundle (`N = 512` Sources)

This self-contained directory supplements the four validation tables in [`../tables/`](../tables/) (`red_127_blind_results.csv`, `blue_31_holdout_results.csv`, `red_104_official_refits.csv`, and `blue_105_binaries_posthoc.csv`) and the Section 4.5 single-star injection–recovery benchmark with the exact per-transit *Gaia* DR4 astrometry (`40,825` transit rows across `512` unique sources: `30,162` rows across the `367` validation sources plus `4,944` rows across `76` bright $G \le 14.5$ sky-disjoint M-dwarf singles and `5,719` rows across `76` bright $G \le 14.5$, $\varpi > 0.10\,\mathrm{mas}$ sky-disjoint extreme-blue singles [7 shared with `blue_31` + 69 newly archived]), per-epoch RVS radial velocities (`5,453` RV rows), full analytical formal covariance matrices (`734` solutions across `367` unique sources), and standalone CLI scripts needed to verify every published solution to numerical precision, independently re-run single-star and 12-parameter orbital refits, and reproduce the deterministic Figure 8(c)–(d) ground-truth injection–recovery summary offline using the bundled `gaia_chromaticity` package. In these frozen schemas, the manuscript's `corrected` model label corresponds to the literal `new` prefix in CSV/NPZ archives and the `template` key in `injection_recovery_g145_summary.json`.

---

## Contents

| File | Rows / Shape | Cohort & Scope |
|---|---:|---|
| `verify_and_refit_all.py` | CLI script | Unified verifier (`--mode verify`, Python stdlib + NumPy only) and independent refit runner (`--mode refit`, SciPy for binary cohorts) covering all **4** validation cohorts (`367` sources, `734` solutions) plus Section 4.2, 4.4, and 4.5 headline statistics. |
| `refit_red_127.py` | CLI script | Dedicated verifier, unseeded 10–3000 d 12-parameter + 6-parameter RV-only + RV12 refit runner, and 5-fold temporal-group unseeded CV runner for the 127-star red blind M-dwarf SB1 holdout. |
| `red_127_blind_epochs.csv` | 11,117 rows (127 sources) | Per-transit *Gaia* DR4 astrometric inputs for `red_127_blind_results.csv` (`source_id`, `transit_id`, `obs_time_tcb`, `obs_time_bary_corr`, `t_B_ns`, `fov`, `nu_eff`, `scan_pos_angle`, `parallax_factor_al`, `colour_factor_al`, `al_mean`, `sigma_al`, `used_ccd_count`, `multipeak`, `blended`, `g_mag`, `g_class`). Filtering to `used_ccd_count >= 5`, finite positive `sigma_al`, and `G02–G32` granules yields the exact `11,068` scored transits (`9,494` primary + `1,574` gated). |
| `red_127_blind_rvs_epochs.csv` | 5,453 rows (127 sources) | Validated *Gaia* DR4 `RvsEpochParametersSingle` per-epoch radial velocities (`source_id`, `t` [barycentric days rel. to J2017.5], `rv` [km s$^{-1}$], `err` [km s$^{-1}$]). |
| `red_127_blind_12p_cov.npz` | `(127, 12, 12)` × 2 | Exact full-series $12 \times 12$ formal covariance matrices $\boldsymbol{\Sigma}_{\mathrm{formal}} = (\boldsymbol{J}^{\mathrm{T}}\boldsymbol{J})^{-1}$ for `raw` and `new`, with `source_id`, `param_names`, `raw_theta12`, `new_theta12`, `raw_chi2`, `new_chi2`, `dof` ($n - 12$), and Fisher condition numbers. |
| `blue_31_holdout_epochs.csv` | 2,316 rows (31 sources) | Per-transit scored `G02–G32` *Gaia* DR4 astrometry for `blue_31_holdout_results.csv` (`source_id`, `transit_id`, `obs_time_tcb`, `obs_time_bary_corr`, `recv_day_j2015`, `bary_day_j2015`, `fov`, `g_class`, `n_ccd`, `al_mas`, `sigma_al_mas`, `psi_rad`, `parallax_factor_al`, `colour_factor_al`, `nu_eff`, `ra0_deg`, `dec0_deg`). |
| `blue_31_holdout_5p_cov.npz` | `(31, 5, 5)` × 2 | Exact full-series $5 \times 5$ formal covariance matrices for `raw` and `new` 5-parameter single-star solutions (`[\Delta\alpha^*, \Delta\delta, \varpi, \mu_{\alpha^*}, \mu_\delta]`), with `source_id`, `param_names`, `dof` ($n - 5$), `raw_theta5`, `new_theta5`, `raw_chi2`, and `new_chi2`. |
| `red_104_official_epochs.csv` | 8,543 rows (104 sources) | Official `EPOCH_FLAGS_NSS`-masked ($t_{\mathrm{d}} \ge -945.39\,\mathrm{d}$, $\mathrm{OBMT} \ge 1588.57\,\mathrm{rev}$) per-transit *Gaia* DR4 astrometry for `red_104_official_refits.csv` (`source_id`, `solution_id`, `transit_id`, `obs_time_tcb`, `obs_time_bary_corr`, `t_rec_j2017p5_d`, `t_bary_j2017p5_d`, `fov`, `n_ccd`, `al_mas`, `sigma_al_formal_mas`, `tuwe_scale`, `sigma_al_masked_mas`, `template_mas`, `psi_rad`, `parallax_factor_al`, `nu_eff`, `ra0_deg`, `dec0_deg`). |
| `red_104_official_12p_cov.npz` | `(104, 12, 12)` × 2 | Exact $12 \times 12$ formal covariance matrices (at `sigma_al_masked_mas = sigma_al_formal_mas * tuwe_scale`) for `raw` and `new`, together with `raw_theta12`, `new_theta12`, *Gaia*-NSS excess-jitter terms `raw_jit_mas` and `new_jit_mas`, auxiliary multiplicative scales `raw_rescaled_scale` and `new_rescaled_scale` ($\sqrt{\max(1, \chi^2/\mathrm{df})}$), `raw_chi2`, `new_chi2`, `dof`, and Fisher condition numbers. |
| `blue_105_official_epochs.csv` | 8,186 rows (105 sources) | Official `EPOCH_FLAGS_NSS`-masked ($t_{\mathrm{d}} \ge -945.39\,\mathrm{d}$, $\mathrm{OBMT} \ge 1588.57\,\mathrm{rev}$) per-transit *Gaia* DR4 astrometry for `blue_105_binaries_posthoc.csv` (`source_id`, `solution_id`, `solution_type`, `transit_id`, `obs_time_tcb`, `obs_time_bary_corr`, `recv_day_j2015`, `bary_day_j2015`, `t_bary_j2017p5_d`, `fov`, `g_class`, `n_ccd`, `al_mas`, `sigma_al_formal_mas`, `tuwe_scale`, `sigma_al_masked_mas`, `psi_rad`, `parallax_factor_al`, `colour_factor_al`, `nu_eff`, `ra0_deg`, `dec0_deg`). |
| `blue_105_official_12p_cov.npz` | `(105, 12, 12)` × 2 | Exact $12 \times 12$ formal covariance matrices (at `sigma_al_masked_mas`) for `raw` and `new`, together with `raw_theta12`, `new_theta12`, *Gaia*-NSS excess-jitter terms `raw_jit_mas` and `new_jit_mas`, auxiliary multiplicative scales `raw_rescaled_scale` and `new_rescaled_scale` ($\sqrt{\max(1, \chi^2/\mathrm{dof})}$), `raw_chi2`, `new_chi2`, `dof`, and Fisher condition numbers. |
| `red_76_bright_single_epochs.csv` | 4,944 rows (76 sources) | Sky-disjoint bright ($G \le 14.5$) M-dwarf single-star per-transit *Gaia* DR4 astrometry for Section 4.5 / Figure 8(c)–(d) ground-truth injection–recovery (`source_id`, `g_mag`, `parallax_cat_mas`, `nu_eff_cat`, `transit_id`, `obs_time_tcb`, `t_bary_j2017p5_d`, `al_mas`, `sigma_al_mas`, `psi_rad`, `parallax_factor_al`, `nu_eff`; zero `source_id` / HEALPix L4 / L5 overlap with the red training pool and zero `source_id` overlap with all four validation cohorts). |
| `blue_76_bright_single_epochs.csv` | 5,719 rows (76 sources) | Sky-disjoint bright ($13.0 \le G \le 14.5$, $\varpi > 0.10\,\mathrm{mas}$) Galactic-field extreme-blue single-star per-transit *Gaia* DR4 astrometry for Section 4.5 / Figure 8(c)–(d) ground-truth injection–recovery (`source_id`, `g_mag`, `bp_rp_cat`, `parallax_cat_mas`, `nu_eff_cat`, `phot_variable_flag`, `transit_id`, `obs_time_tcb`, `t_bary_j2017p5_d`, `al_mas`, `sigma_al_mas`, `psi_rad`, `parallax_factor_al`, `nu_eff`; zero `source_id` / HEALPix L4 / L5 overlap with the 2,805-star blue training pool and zero overlap with `blue_105`; includes the 7 $\varpi > 0.10\,\mathrm{mas}$ $G \le 14.5$ members of `blue_31` plus 69 clean non-NSS, non-risk Galactic-field singles from the 95 sparsest high/mid-latitude DR4 shards). |
| `run_injection_recovery.py` | CLI script | Deterministic offline 12-parameter Keplerian injection–recovery benchmark (`raw`, `template`, `flip`) with *Gaia*-NSS additive quadrature jitter propagation on the `76` bright M-dwarf singles (`152` orbits/tier) and `76` bright extreme-blue singles (`152` orbits/tier) across $a_{0,\mathrm{true}} \in \{100, 150, 250, 500, 1200\}\,\mu\mathrm{as}$; regenerates `../figures/data/injection_recovery_g145_summary.json` (requires SciPy). |

---

## Astrometric Parameterization, Campbell Angles, and Uncertainty Conventions

All four cohorts use $\mathrm{J2017.5}$ ($2739.375\,\mathrm{d}$ after $\mathrm{J2010.0}$, $913.125\,\mathrm{d}$ after $\mathrm{J2015.0}$) as the astrometric reference epoch for proper motions ($t / 365.25$) and periastron epoch $T_{\mathrm{p}} \in [-P/2, P/2)$, with scan position angle $\psi$ measured East of North (`+X` North = $\Delta\delta$, `+Y` East = $\Delta\alpha^*$).

### 5-Parameter Single-Star Basis (`blue_31`)

$$\boldsymbol{\theta}_5 = \bigl[\Delta\alpha^*,\; \Delta\delta,\; \varpi,\; \mu_{\alpha^*},\; \mu_\delta\bigr], \qquad \mathrm{AL}(t) = \Delta\alpha^*\sin\psi + \Delta\delta\cos\psi + \varpi\,p_{\mathrm{AL}} + \mu_{\alpha^*}\frac{t}{365.25}\sin\psi + \mu_\delta\frac{t}{365.25}\cos\psi.$$

### 12-Parameter Two-Body Thiele–Innes & Campbell Basis (`red_127`, `red_104`, `blue_105`)

$$\boldsymbol{\theta}_{12} = \bigl[\Delta\alpha^*,\; \Delta\delta,\; \varpi,\; \mu_{\alpha^*},\; \mu_\delta,\; A,\; B,\; F,\; G,\; P,\; e,\; T_{\mathrm{p}}\bigr]$$

with units `mas` ($\Delta\alpha^*, \Delta\delta, \varpi, A, B, F, G$), `mas/yr` ($\mu_{\alpha^*}, \mu_\delta$), `days` ($P$, $T_{\mathrm{p}} \in [-P/2, P/2)$), and dimensionless $e$:

$$M(t) = \frac{2\pi(t - T_{\mathrm{p}})}{P}, \quad E - e\sin E = M(t), \quad X = \cos E - e, \quad Y = \sqrt{1 - e^2}\sin E$$
$$\mathrm{AL}(t) = \Delta\alpha^*\sin\psi + \Delta\delta\cos\psi + \varpi\,p_{\mathrm{AL}} + \mu_{\alpha^*}\frac{t}{365.25}\sin\psi + \mu_\delta\frac{t}{365.25}\cos\psi + (A X + F Y)\cos\psi + (B X + G Y)\sin\psi.$$

The derived Campbell geometric elements $(a_0, i, \omega, \Omega)$ use the standard *Gaia* DR4 visual-binary convention with ascending node restricted to the canonical astrometric branch $\Omega \in [0^\circ, 180^\circ)$ (`pos_ascending_node_deg`) and $\omega \in [0^\circ, 360^\circ)$ (`arg_periastron_deg`), absorbing the pure-astrometry $(\omega, \Omega) \leftrightarrow (\omega + 180^\circ, \Omega + 180^\circ)$ degeneracy:

$$A = a_0(\cos\omega\cos\Omega - \sin\omega\sin\Omega\cos i), \qquad B = a_0(\cos\omega\sin\Omega + \sin\omega\cos\Omega\cos i),$$
$$F = a_0(-\sin\omega\cos\Omega - \cos\omega\sin\Omega\cos i), \qquad G = a_0(-\sin\omega\sin\Omega + \cos\omega\cos\Omega\cos i).$$

### Uncertainty Conventions Across Tables

Every `.npz` archive stores the pure analytical formal covariance $\boldsymbol{\Sigma}_{\mathrm{formal}} = (\boldsymbol{J}^{\mathrm{T}}\boldsymbol{J})^{-1}$ at the cohort's transit uncertainty $\sigma_i$ (`sigma_al` for `red_127`/`blue_31`; official-mask `sigma_al_masked_mas = sigma_al_formal_mas * tuwe_scale` for `red_104`/`blue_105`, where `tuwe_scale = catalogue_tuwe` if `tuwe_uncertainty_rescaled == True` else `1.0`), and every CSV table reports the corresponding pure formal $1\sigma$ standard errors (`*_full_se_*` or `*_formal_se_*`). For **both** official-mask NSS binary cohorts (`red_104` and `blue_105`), the primary post-fit parameter uncertainties (`*_se_*`, plus `*_plx_err_mas` and `*_a0_err_mas` in `red_104`) and orbital significances (`*_sig = a_0 / \sigma_{a_0}`) are unified on the official *Gaia*-NSS additive quadrature excess-jitter convention $\sigma_{i,\mathrm{jit}} = \sqrt{\sigma_i^2 + j^2}$, where $j \ge 0$ (`*_jit_mas` / `*_full_jit_mas`) solves $F_2 = 0$, i.e., $\sum r_i^2 / \sigma_{i,\mathrm{jit}}^2 = \mathrm{df}\,(1 - \frac{2}{9\,\mathrm{df}})^3$ whenever $\chi^2$ exceeds that goal (and $j = 0$ otherwise). Both tables and `.npz` archives also record the auxiliary multiplicative scale $s = \sqrt{\max(1, \chi^2/\mathrm{df})}$ (`*_rescaled_scale` / `*_full_rescaled_scale`) for optional reduced-$\chi^2$ covariance scaling ($s^2\,\boldsymbol{\Sigma}_{\mathrm{formal}}$).

---

## Commands

```bash
# 1. Unified fast verification of ALL 4 cohorts (367 sources, 734 solutions & covariances)
#    plus Section 4.2, 4.4, and 4.5 headline statistics (~4 s; stdlib + NumPy only)
python3 reproducibility/verify_and_refit_all.py --mode verify

# Verify a single cohort ({all, red127, blue31, red104, blue105})
python3 reproducibility/verify_and_refit_all.py --mode verify --cohort blue105

# 2. Independently re-run full-series fits from scratch on any cohort (requires SciPy for binaries)
python3 reproducibility/verify_and_refit_all.py --mode refit --cohort all --limit 2
python3 reproducibility/verify_and_refit_all.py --mode refit --cohort red104 --source-id 27871799426063872
python3 reproducibility/verify_and_refit_all.py --mode refit --cohort blue105 --source-id 75783121685634816
python3 reproducibility/verify_and_refit_all.py --mode refit --cohort blue31 --limit 5

# 3. Dedicated red_127 unseeded 12p + RV-only + RV12 refit or 5-fold temporal-group CV (requires SciPy)
python3 reproducibility/refit_red_127.py --mode verify
python3 reproducibility/refit_red_127.py --mode refit --source-id 45679386670867584
python3 reproducibility/refit_red_127.py --mode cv --source-id 45679386670867584

# 4. Deterministic G <= 14.5 single-star 12p injection-recovery benchmark (~55 s; requires SciPy)
#    Pass --output to avoid overwriting the locked figures/data/injection_recovery_g145_summary.json
#    Reference environment for byte-exact JSON reproduction: Python 3.12, NumPy 2.5.5, SciPy 1.18.1
python3 reproducibility/run_injection_recovery.py --output /tmp/injection_recovery_check.json
```

`--mode verify` evaluates all 734 archived solutions analytically (correlation-scaled covariance relative differences $< 10^{-10}$ across x86_64/arm64 BLAS/LAPACK implementations). In `--mode refit` and `--mode cv`, independent nonlinear optimization terminates at finite solver tolerances (`1e-11` on astrometric parameters, yielding $|\Delta\chi^2_{\mathrm{ast}}| \lesssim 10^{-8}$ on red cohorts and $\lesssim 10^{-4}$ on iterative-jitter `blue_105`, with $\lesssim 2 \times 10^{-3}$ finite-tolerance variation when evaluated on external RVS epochs in `rv12_delta_chi2`), and known baseline fold non-convergences recorded in `failures` (such as `static` fold 2 on `5139404526921251840`) are reported as `NA (non-converged)` without aborting batch runs. Across different NumPy/SciPy versions (e.g., NumPy 1.26 / SciPy 1.13 vs. NumPy 2.5 / SciPy 1.18), `run_injection_recovery.py` preserves all paper medians, uncertainties, and coverages while individual low-SNR paired win counts may differ by $\pm 1/152$ trial.
