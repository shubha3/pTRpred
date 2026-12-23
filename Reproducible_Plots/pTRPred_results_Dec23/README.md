# pTRPred — configurable lead-time and sensitivity analysis

Two independent, runnable post-processing scripts. The original plotting style
and the original scores have not been changed. No new model fitting or score
training is required. Python 3.10+, for different target tempertures which can be tuned.

```bash
pip install -r requirements.txt
python plot_lead_time.py --degree 50 60 70 --significance 0.3
python sensitivity_analysis.py
```

## 1. Figure 5: temperature landmarks

```bash
python plot_lead_time.py --degree 50 60 70 --significance 0.3 \
    --out outputs/lead
# Any other cutoff or score threshold:
python plot_lead_time.py --degree 55 65 --significance 0.4 --out outputs/custom_lead
```

- `degree` is the temperature landmark in °C, not a detector input.
- `significance` is the score threshold c, not a p-value. The first crossing
  satisfies score >= c. It is the first crossing over the exported record.
- For a reference observation, use the first recorded temperature >= degree.
  Signed lead = (reference index - first detection index) × 0.1 seconds.
  The histogram includes **only expert-positive tests with a strictly positive
  lead**. A same-index or later alert is not an early detection. No upper
  lead-time filter is applied; the axis extends if necessary.
- Every test is audited in the AllTests CSV; PositiveCohort contains every
  expert-positive test reaching the landmark **within the score export**,
  including late and missed alarms. A reference after the truncated export is
  separate from a genuinely unreached reference. The 9 undecided tests remain
  in the all-test audit, not in the positive cohort.
- The original historical Temperature export is used:
  `T_result.zip`, column `detected_value_rt`, window100. **No additional
  moving average** is applied. Historical generation settings were inferred
  from score quantization (compatible with slope lengths 5–100 and MA 21);
  exact historical MA alignment/length is unverified. See
  `inputs/legacy_temperature_config.json`. This is not the causal-grid
  Temperature setting 30–60 / h=30 / c=0.1 used separately in the previous
  peak-based evaluation.

### Reference results at c=0.3

| Reference °C | All observed | Positive full-record reached | Positive observed | Positive reference outside export | Early | At/after | No crossing | Mean early seconds | Median early seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 50 | 94 | 79 | 79 | 0 | 71 | 7 | 1 | 11.625 | 10.6 |
| 60 | 83 | 72 | 72 | 0 | 71 | 0 | 1 | 16.530 | 14.6 |
| 70 | 69 | 66 | 62 | 4 | 61 | 0 | 1 | 19.698 | 14.7 |

Full-record 70°C eligibility is 74 tests (66 positives). The historical score
export includes the 70°C crossing for 69 tests (62 positives); the remaining
5 full-record crossings (4 positives and 1 nonpositive) are not available in
the export. To obtain those lead times, original full-length temperature and
aligned score trajectories are required. Do not infer a crossing time from
the temperature maximum. The table above describes the exported cohort.

The 60°C scores exactly reproduce the prior 72-positive/71-early cohort.
Plots retain the original dark-blue 10-second bins, red dashed mean and gold
solid median, font sizes, axis labels, and no titles. Optional
`--annotate-counts` adds cohort counts (off by default).

Outputs: PDFs/PNGs and per-cell CSVs for each landmark; `reference_summary.csv`
and `reference_by_severity.csv`.

## 2. Window-range / threshold sensitivity

```bash
# All cached windows, 20 thresholds, both feature windows, h=15/30/60
python sensitivity_analysis.py

# Manuscript-aligned feature window and smoothing window:
python sensitivity_analysis.py --methods T PCA SVD KPCA ARIMA ARIMAX \
    --feature-windows 200 --h 30 --out outputs/sensitivity_h30

# Specific window ranges and arbitrary score thresholds:
python sensitivity_analysis.py --methods T KPCA ARIMAX \
    --lowers 20 30 50 --uppers 60 75 100 --h 30 \
    --feature-windows 200 --thresholds .1 .15 .2 .25 .3 .35 .4 \
    --out outputs/custom_sensitivity

# Alternative classification definition (all records, any threshold crossing):
python sensitivity_analysis.py --protocol full_record --h 30 \
    --feature-windows 200 --out outputs/full_record
```

### Settings / cached grid

- Segment lengths: single scale (30,30), plus all 30 combinations of lower
  bounds {10,20,30,40,50} and upper bounds {60,75,100,125,150,200}.
  The interval includes every integer slope length.
- Feature windows: SVD/PCA and KPCA 200 (primary) or 50 (sensitivity); distinct
  from slope segment lengths and moving-average windows.
- Smoothing h = 15,30,60 observations (h=30 primary).
- Default thresholds c = 0.05,0.10,...,1.00. You can specify arbitrary
  thresholds in (0,1] **without retraining**, because score maxima are retained.
- Past-only trailing slope voting, MAD threshold k=3, history 200 slopes,
  minimum 30 past slopes; ARIMA/ARIMAX use prefix 200. The saved numerical
  score peaks were computed in the preceding causal replay. Their actual grid
  is in `inputs/grid_settings.csv` and score arrays in
  `inputs/grid_score_peaks.npz` (explicit row/column identifiers).
- SVD uses the largest eigenvalue of the standardized covariance matrix:
  lambda_1 = sigma_1^2/(w_f-1). For this definition, PCA's leading covariance
  eigenvalue is mathematically identical. PCA tables are an explicitly marked
  **alias**, not an independently tested PCA projection model. No claim of
  separate empirical evidence is made.
- ARIMA is included as an additional comparison. ARIMA and ARIMAX are different
  model sources; T is the direct temperature signal.
- The script **evaluates existing per-cell peak scores**, rather than
  recomputing the raw detector for new window sizes. New slope ranges or
  feature / smoothing windows outside this cache require rerunning the
  underlying detector first. This avoids accidentally reporting interpolated
  or invented window settings.

### Evaluation policy (default)

`--protocol peak1000_low60`: among expert-positive tests with full-record
max temperature >=60°C, require at least one crossing strictly before the first
maximum-temperature index and no more than 1,000 observations before it.
For the 10 positive tests with maximum below 60°C, any full-record crossing
qualifies as TP (previously agreed exception). For negatives, any full-record
alarm is FP. Label=2 is undecided and excluded from classification denominators.

Alternatives: `strict_peak1000` removes the exception; `full_record` treats
any full-record alert on a positive as TP. Neither is the Figure 5 lead-time
rule. The full-record maxima used in this script come from the full causal
replay, not the historical T_result archive.

All definitive n=109 (82 positive/27 negative); Soteria n=15
(1 positive/14 negative; 1 undecided); NoSoteria n=94
(81 positive/13 negative; 8 undecided). Soteria Control is kept in NoSoteria.

### Output files

One method directory per method, with one table per slope range and scope:
e.g. `outputs/sensitivity/SVD/20_75Perf_DF_Category_Soteria.csv`,
`.../20_75Perf_DF_Category_NoSoteria.csv`, and
`.../20_75Perf_DF_Category_All.csv`. Each row is one actual feature window /
h / threshold combination. Columns carry TP, FP, TN, FN, n_positive,
n_negative, n_undecided, accuracy, sensitivity, specificity, FPR, prevalence,
precision, and peak-window/low-temperature-exception TP counts.
Undefined rates (zero denominator) are NaN, not zero.

`Sensitivity_All_Strata.csv.gz` is the combined table including all individual
cell groups, all severities, and severity within Soteria or NoSoteria.
`Sensitivity_Overall_Soteria_NoSoteria.csv` is the simpler combined table.
`Best_Settings_all_h_All_Ties.csv` and `Best_Settings_h30_All_Ties.csv`
retain all accuracy-maximizing ties per method/source/group; they are in-sample
descriptive tuning results, not independent validation.

The default run evaluates 16,740 method/config/threshold combinations,
including 3,720 PCA aliases, and 518,940 stratified rows. The 13,020 actual
source configurations × thresholds correspond to 7 source signals and
31 × 3 × 20 parameter choices per signal. Each confusion matrix reconciles
to the relevant subgroup count, and Soteria + NoSoteria and the seven
severity levels partition the full sample.

### Verification

Compared the default grid against the previously calculated causal
`low60_any_alarm` results (39,060 non-alias method/grid/scope rows):
TP, FP, TN, FN, positive, negative and undecided counts all match exactly.
The Figure 5 60°C per-cell signed lead times all match the prior 72-test file.
