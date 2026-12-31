# Nocturnal PV module temperature and tropical sky emissivity

Code and result files for *Identifiability limits of sky emissivity inferred from nocturnal photovoltaic module temperatures: implications for radiative cooling design* (T. Saengsuwan, C. Naunchan, N. Suttaduke, T. Kaewpia).

The module is not a substitute for a pyrgeometer: sky emissivity is inferred through a calibrated energy balance, and its absolute level is not established. All comparisons are agreement with reference products.

## What this repository contains

Code (`scripts/`), posterior draws, outputs of the synthetic tests and the available result files that support the reported tables (`work_part*.zip`, `tables/`). The result files are packed in `work_part1.zip`, `work_part2.zip`, ... (each below 25 MB); unzip all parts in the repository root, which creates `work/`, before running any script. `results_manifest.csv` lists, for every table and figure, the output files, the source scripts, the inputs needed to regenerate them, the access level and how far the values can be checked:

| Level | Meaning |
|---|---|
| recomputable from stored outputs | every data value follows from more basic stored outputs (posterior draws, per-replicate outputs, hourly synthetic series, daily regimes) |
| partly recomputable from stored outputs | some values as above, the others are stored only (named in the `note` column) |
| stored values only | the values are in a result file but cannot be recomputed without the restricted input |
| redrawable from stored outputs | figure redrawn by the named script from stored files |
| no data output | descriptive, or plotted from restricted series that are not included |

The rooftop station records, the hourly and 5-min series derived from them and the station forcing of the synthetic series are not included; they are available from the corresponding author on reasonable request, subject to the permission of the data owner (see `DATA_MANIFEST.md`).

Without them:

- `34_verify_results.py` recomputes the posterior summaries, the parameter-recovery scores, the synthetic scores and the interval recalibration from the stored outputs and compares them with the result files (`verification_report.csv`);
- `25_uncertainty_recalibration.py` repeats the interval recalibration from the stored hourly synthetic outputs (k, s_cal, coverage and widths); the strata by wind and conductance and the real-data part need station data and are skipped. The synthetic outputs themselves cannot be regenerated, because their simulation is driven by the station forcing;
- `11a`, `11d`, `11e`, `11f`, `11g` and `11i` redraw Figs. 1, 7, 9, 10, 12, S2 and the graphical abstract; `11c` redraws Fig. 4 and then stops;
- the calibration, the retrieval, the evaluation and the other figures cannot be rerun.

The ERA5 steps expect the file names of the authors' downloads, which must be adapted to a new download.

## Setup

Python 3.13; `pip install -r requirements.txt`. Unzip all `work_part*.zip` files in the repository root (together they create `work/`), then run the scripts from `scripts/`. Paths can be set by environment variables:

| Variable | Default | Content |
|---|---|---|
| `M1_ROOT` | parent of `scripts/` | repository root |
| `M1_DATA` | `../Data_1` | ERA5 downloads |
| `M1_STATION` | `../metro_data` | rooftop station exports (not public) |
| `EARTHDATA_TOKEN_FILE` | `../earthdata_token.txt` | Earthdata bearer token for `23_merra2_download.py` (never commit it) |

## Steps

| Step | Script | Output |
|---|---|---|
| 1 | `01_load_station.py` | `work/station_5min.pkl` (columns matched by name) |
| 2 | `02_era5_site.py` | `work/era5_site_hourly.pkl` |
| 3 | `03a_clock_check.py`, `03_preprocess.py` | clock offset, tilt fit, screening, `work/hourly.pkl` |
| 3b | `03b_channel_check.py` | clock and tilt fits with the two irradiance channels exchanged (`work/stats_channel_check.json`; Section 2.1, Table S36); the adopted values of step 3 are kept |
| 4 | `04_regimes.py` | monsoon regimes (GMM + BIC) |
| 5 | `05_fit_bayes.py fwd` / `rev`, `05b_model_comparison.py` | Stage 1 posteriors (NumPyro NUTS), variants M0–M4 |
| 6 | `06_recovery_test.py` (shards via `REP0`/`REP1`; `06c_recovery_launcher.py`) | parameter-recovery test, 200 replicates |
| 6d | `06d_end_to_end.py` (`VARIANT=base2` reps 0–50; `VARIANT=wideC` reps 0–10) | end-to-end synthetic test of the retrieved emissivity |
| 7 | `07_ekf_retrieval.py fwd` / `rev` (`ETA_H` for drift sensitivity) | Stage 2 EKF + RTS retrieval |
| 8 | `08_validation.py fwd` / `rev` | metrics, benchmarks, clear-sky check, open-loop prediction |
| 9 | `09_sobol.py` | Sobol indices |
| 10 | `10a_tcwv_national.py`, `10_upscaling.py` | national maps |
| 11 | `11a`–`11f_*.py` | figures |
| 12 | `16_power_download.py`, `17_second_reference.py` | CERES SYN1deg reference, triple collocation, national transfer check |
| 13 | `22_reviewer_checks.py` | flux units, leakage audit, stratified scores, night-block bootstrap, one-step prediction |
| 13d | `27_identifiability.py` (after `FIT_TAG=_wideprior C_PRIOR_SD=1 A_H_SD=8 B_H_SD=5 py 05_fit_bayes.py fwd`) | contraction, sensitivity of the closing emissivity, alternative priors |
| 13e | `28_regime_sensitivity.py prepare`, then `REGIME_COL=regime_K3 FIT_TAG=_K3 py 05_fit_bayes.py fwd` (also K5, K6, `pooled`), then `28_regime_sensitivity.py score` | regime and cloud-treatment ablations |
| 13f | `24b_collocation_sensitivity.py`; `06d_end_to_end.py` with `VARIANT=struct` (reps 0–9 and 25–34) and `VARIANT=fluxlik` (reps 0–9), `VARIANT=ar1` (reps 0–9); real-data refits `LIK=flux FIT_TAG=_fluxlik` and `LIK=ar1 FIT_TAG=_ar1 py 05_fit_bayes.py fwd` (before `27_identifiability.py`) | collocation under correlated CERES–MERRA-2 errors; structural-mismatch, heat-balance-space and AR(1)-residual tests (Tables S4, S5, S11, S16 and S39) |
| 13g | `29_linearisation_check.py` | exact temperature departure against R/G of Eq. (9) (Table S3) |
| 13h | `30_station_drift_check.py` | station minus ERA5, year on year, and the equivalent closing emissivity (Table S1) |
| 13i | `31_identifiability_map.py` | parameter stability between splits, identifiability map, level versus anomaly, residual structure (Tables S8, S13, S14 and S45) |
| 13j | `32_anomaly_variants.py` | level and within-night anomaly under model error (Tables S15 and S46) |
| 13k | `35_identified_set.py`, `36_profile_set.py` (`NSOB=4000`), `11g_fig_identified_set.py` | local information (SVD), law-free and profile-likelihood identified sets, reliability half-width, radiative-cooling bounds (Section 3.6, Fig. 10, Table 11, Tables S25–S27) |
| 13l | `37_idset_extensions.py` (after 36), `38_fair_benchmark.py` | multi-start bounds, night-block bootstrap threshold, wider admissible ranges, value of external information, measurement requirements (Tables S40 and S41); classical formulas refitted to ERA5 (Table 9); 37 also refines the likelihood-set ends in `profile_summary.json`, so rerun 11g and 13s after it |
| 13m | `39b_era5_strd_timeseries.py <station>` (station = DAR, ISH or COC) (ERA5 downwelling longwave from the CDS point time series; needs a free CDS account, key in the environment variables `CDSAPI_URL`/`CDSAPI_KEY`, never in the repository), then `39_bsrn_validation.py` (after 37 and 38; uses `bench_forms.py`), `11h_fig_bsrn.py`; full reruns of 37, 38 and 39 on 2026-12-09 reproduced every listed output byte for byte (`work/verification_rerun.csv`, SHA-256) | external check of the frozen pooled law against BSRN pyrgeometers (Darwin, Ishigakijima, Cocos Island; PANGAEA files in `Data/`, listed with DOIs and QC counts in `bsrn_files.csv`; ERA5 via the Open-Meteo archive API, cached in `Data/open_meteo_era5/`; CERES SYN1deg via NASA POWER, cached in `Data/power_bsrn/`): station-balanced metrics, night-block bootstrap per station, strong benchmarks, envelope coverage, cooling-area error, air-temperature and timing sensitivity (Section 3.7, Fig. 11, Tables S28–S30) |
| 13n | `40_identifiability_limits.py` (after 37; writes the hypotheses to `work/round6_hypotheses.json` before any result; bounds of the mean emissivity and of the cooling potential are searched separately, the tolerance set of the data-volume runs by its own search; also writes `idlim_sets.json` for Table 11 and Fig. 10d, so rerun 11g after it), `11i_fig_limits.py` | width of the identified level against the RMSE tolerance in both calibration directions, effect of the number of nights (random and stratified night blocks), design-area half-range against the accuracy of sensor offset and convection (Section 3.8, Fig. 12, Tables S31–S34) |
| 13o | `TILT_DEG=16.5 FIT_TAG=_tilt165 py 05_fit_bayes.py fwd`, then `41_fs_sensitivity.py`; `42_clock_sensitivity.py -5` (reruns steps 3–5 in a separate copy, `sandbox_clock-5/`, through `M1_ROOT` and `M1_CLOCK_MIN`; the adopted outputs are not touched) | sensitivity of the calibration to the sky view factor and clock correction obtained with the irradiance channels exchanged (Table S36) |
| 13p | `43_combined_confirmation.py` (after 40 and 42) | clock correction (−5 min) and sky view factor (16.5°) from the exchanged irradiance channels applied together: Year 1 refit, profiled sample (36) and a subset of 40 in `sandbox_clock-5_fs/`, the same subset on the adopted files (`idlim_*_subset`); the sandbox results are copied to `work/idlim_*_combined.*` so that 34 can rebuild the table (Table S35) |
| 13c | `25_uncertainty_recalibration.py` | calibration-error term from end-to-end replicates 0–24, assessed on 25–49 and on the real hold-out period |
| 13b | `23_merra2_download.py`, `24_merra2_reference.py` | MERRA-2 (Earthdata Cloud OPeNDAP; token file needed), third reference, extended collocation, national check against MERRA-2 |
| 14 | `12_tables.py` | `tables/summary.json` |
| 15 | `34_verify_results.py` (no station data needed) | `verification_report.csv` |

Fixed settings: training Year 1 = 1 Sep 2024 – 31 Aug 2025 (local time), hold-out period (Year 2) = 1 Sep 2025 – 20 Oct 2026, and the
reverse split. Random seeds are set in each script (NUTS keys 2024/2025; recovery 11 + shard start; end-to-end 5000 + replicate).

Changes relative to the original methodology text (all reported in the manuscript):

- Logger clock corrected by −20 min (found from clear-sky irradiance timing).
- Record length is 780 days (783 daily files include duplicates); 224,640 records.
- Back-sheet longwave exchange with the roof deck added to Eq. (2).
- Effective cloud fraction `N_eff = lcc + c_m (tcc − lcc)` replaces tcc.
- Effective condensation parameter `f_dew` added to the latent term.
- Convective priors centred on Faiman (2008) module heat-loss factors.
- Random-walk variance of the residual emissivity fixed (0.01 per hour); only `q_T` estimated.
- NumPyro/JAX used instead of PyMC/FilterPy; EKF+RTS implemented directly in JAX.
