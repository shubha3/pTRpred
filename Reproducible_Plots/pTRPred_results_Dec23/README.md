# pTRPred — Grid Results

The aligned results for the 5 methods(Temperature, SVD, KPCA, ARIMA and ARIMAX) across different hyperparameter combinations. The original plotting style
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

