# Credit Decision Prediction: End-to-End Machine Learning Project

**Course:** Machine Learning (AIN3101), Fall 2026, School of AI & Data Management, Badr University in Assiut
**Author:** Abdelrahman Omran Mohammed (individual project)

## What this project does
Binary classification on **two credit datasets** with **three different model families**. Each model is tuned and then compared fairly (same split, same preprocessing, same metrics). A K-Means study is included as a bonus.

| Dataset | Task | Rows | Source / license |
|---|---|---|---|
| Loan Approval (`train_u6lujuX_CVtuZ9i.csv`) | Predict whether a loan application is approved | 614 | Loan Prediction Problem Dataset, Analytics Vidhya practice problem. No open license is stated by the provider; used for non-commercial coursework. |
| Default of Credit Card Clients (`default_of_credit_card_clients.csv`) | Predict default on the next payment | 30,000 | UCI Machine Learning Repository, Yeh & Lien (2009), CC BY 4.0 |

| Family | Model | Tuned with GridSearchCV (5-fold, scoring = F1) |
|---|---|---|
| Linear | Logistic Regression | `C` |
| Tree ensemble | Random Forest | `n_estimators`, `max_depth`, `min_samples_leaf` |
| Instance-based | k-NN | `n_neighbors`, `weights` |

**Evaluation:** accuracy, precision, recall, F1, confusion matrix (plus ROC-AUC), computed on the same stratified 80/20 split for every model.
**Extras:** train/CV/test bias-variance check, K-Means (inertia, silhouette, 2-D PCA plot), and a supplementary comparison with boosting models and decision-threshold tuning on Credit Default.

## Folder structure
```
data/        raw CSV files + cleaned versions written by the code
results/     all figures (.png) and tables (.csv), plus the run log
report/      the scientific report (PDF) and the script that builds it
loan_credit_ml_project.ipynb   main notebook (open in Jupyter or Colab, then Run All)
loan_credit_ml_project.py      the same code as a script
extended_comparison.py         supplementary experiment (boosting models, thresholds)
plot_extended.py               draws the figure of the supplementary experiment
requirements.txt
```

## How to run
```bash
pip install -r requirements.txt
python loan_credit_ml_project.py     # main experiment (or open the .ipynb and Run All)
python extended_comparison.py        # optional supplementary experiment
```
Keep both CSV files inside `data/`. Everything is seeded (`random_state=42`), so the results are reproducible. The main run takes roughly 5 to 10 minutes on one CPU core, mostly the Random Forest search on the 30,000-row dataset. The notebook has no saved outputs, so run it once before presenting it.

To rebuild the report PDF (optional, needs `reportlab` and `pillow`):
```bash
cd report
python build_report.py "Your Name"
```

## Design notes
* Imputation, scaling and encoding live inside a scikit-learn `Pipeline`, so nothing is fitted on test data (no leakage).
* 80/20 split with `stratify=y` because both targets are imbalanced (68.7% approved, 22.1% default).
* The test set is used once, for the final comparison. Hyper-parameters are selected by cross-validation on the training set only.
* In the supplementary experiment the decision threshold is chosen from out-of-fold training predictions, never from the test set.
