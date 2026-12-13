# IF-Stack: Intuitionistic Fuzzy-Weighted Stacking Ensemble for IoT Intrusion Detection

Reference implementation of **IF-Stack**, an intuitionistic fuzzy-weighted stacking
ensemble for explainable multi-class intrusion detection in IoT networks.

> Taha, A. *An Intuitionistic Fuzzy-Weighted Stacking Ensemble for Explainable
> Multi-Class Intrusion Detection in IoT Networks.*

## Method

Each numeric feature is min-max scaled on the **training partition only** and treated
as a membership degree `mu`. Five intuitionistic (IFS) and interval type-2 (IT2FS)
fuzzy descriptors are derived:

```
mu,  nu = 1 - mu^2,  pi = 1 - mu - nu = mu^2 - mu,  mu - delta,  mu + delta   (delta = 0.05)
```

A decision tree is invariant to monotone transforms of a single feature, so `nu` and
`mu +/- delta` are redundant for tree ensembles; the **hesitation** `pi = mu^2 - mu`
is non-monotone and therefore adds genuinely new information.

IF-Stack combines three base learners:

- **XGBoost** on the original features,
- **LightGBM** on the original features,
- **IFGB** (gradient boosting) on the fuzzy descriptors,

via a logistic-regression meta-learner that additionally receives the **mean
intuitionistic hesitation** as an uncertainty weight (the "fuzzy-weighted" step).
Out-of-fold predictions are used for meta-training to prevent leakage.

## Leakage-free protocol

All preprocessing (median imputation, min-max scaling, categorical encoding,
fuzzification) is fit on the training rows of each split and applied to the test rows.
Evaluation uses **10 repeated stratified 80/20 splits** with macro-averaged metrics and
paired significance tests (paired t-test / Wilcoxon). The label is **never** fuzzified.

## Datasets

The method is evaluated on four public benchmarks (download from the original sources):

| Dataset | Reference |
|---|---|
| CIC-IoT2023 (34-class) | https://www.unb.ca/cic/datasets/iotdataset-2023.html |
| NF-UNSW-NB15-v2 | https://staff.itee.uq.edu.au/marius/NIDS_datasets/ |
| TON_IoT | https://research.unsw.edu.au/projects/toniot-datasets |
| X-IIoTID | https://ieee-dataport.org/documents/x-iiotid-connectivity-agnostic-and-device-agnostic-intrusion-detection-dataset |

## Installation

```bash
pip install -r requirements.txt
```

## Usage

```bash
# generic: any tabular IDS CSV with a label column
python ifstack.py path/to/dataset.csv LABEL_COLUMN --cap 1500 --splits 10

# example (TON_IoT): drop identifier columns and cap classes at 1500
python ifstack.py Train_Test_Network.csv type \
    --drop src_ip dst_ip dns_query http_uri label --cap 1500 --min-class 1
```

The script prints the macro-averaged accuracy/precision/recall/F1 of IF-Stack and the
five baselines (XGBoost, LightGBM, GBM, AdaBoost, IFGB), together with the per-baseline
macro-F1 improvement of IF-Stack and paired t-test p-values.

## Results summary (macro-F1, %)

| Dataset | XGBoost | LightGBM | GBM | AdaBoost | IFGB | **IF-Stack** |
|---|---|---|---|---|---|---|
| CIC-IoT2023 (34-cls) | 86.30 | 86.20 | 86.42 | 84.37 | 86.72 | **86.84** |
| NF-UNSW-NB15-v2 | 73.44 | 73.42 | 72.58 | 65.53 | 73.58 | **73.75** |
| TON_IoT | 97.86 | 97.88 | 97.47 | 96.74 | 97.89 | **97.92** |
| X-IIoTID | 96.77 | 96.88 | 96.58 | 94.99 | 96.77 | **97.00** |

IF-Stack attains the highest macro-F1 on all four datasets. A SHAP analysis shows that
the fuzzy-derived descriptors carry about 65% of the model's attributed importance, with
hesitation (`pi`) the single most informative descriptor type.

## Requirements

Python 3.9+, numpy, pandas, scipy, scikit-learn, xgboost, lightgbm, shap (optional, for
explainability).

## License

MIT License — see [LICENSE](LICENSE).
