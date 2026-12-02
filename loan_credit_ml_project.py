# %% [markdown]
# # End-to-End Machine Learning Project: Credit Decision Prediction
# **Course:** Machine Learning (AIN3101), Fall 2026 | Badr University in Assiut
#
# **Task:** Binary classification on two credit-related datasets, using three different families of models.
#
# | | Dataset 1: Loan Approval | Dataset 2: Credit Card Default |
# |---|---|---|
# | Question | Will a loan application be approved? | Will a client default next month? |
# | Target | `Loan_Status` (Y = 1) | `dpnm` (default = 1) |
# | Size | 614 rows, 12 features | 30,000 rows, 23 features |
# | Source | Loan Prediction Problem Dataset (Analytics Vidhya / Kaggle) | UCI ML Repository, Yeh & Lien (2009), CC BY 4.0 |
#
# **Methods (3 different families):** Logistic Regression (linear), Random Forest (tree ensemble), k-Nearest Neighbors (instance-based).
# **Bonus:** K-Means clustering (unsupervised) on both datasets.
#
# **Pipeline:** 1 setup, 2 load and inspect, 3 EDA, 4 cleaning and preparation, 5 tuned models, 6 comparison, 7 bias/variance, 8 K-Means bonus, 9 summary.

# %% [markdown]
# ## 1. Setup

# %%
import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, silhouette_score)

warnings.filterwarnings("ignore")
sns.set_style("whitegrid")

RANDOM_STATE = 42      # one seed everywhere, for reproducibility
TEST_SIZE = 0.2        # 80/20 split
CV_FOLDS = 5           # cross-validation folds used for tuning (training set only)
N_JOBS = -1

os.makedirs("data", exist_ok=True)
os.makedirs("results", exist_ok=True)


def save_fig(name):
    plt.tight_layout()
    plt.savefig(f"results/{name}.png", dpi=200)
    plt.show()

# %% [markdown]
# ## 2. Problem Definition, Loading and Inspection
# Both datasets are **binary classification** problems in the credit domain, so every method, split and metric can be applied identically to both.
#
# * **Loan Approval:** inputs are applicant demographics, income, loan amount, term, credit history and property area. Target: approved (1) or rejected (0). This dataset has missing values and categorical text columns.
# * **Credit Card Default:** inputs are credit limit, demographics, six months of repayment status, bill amounts and payment amounts. Target: default next month (1) or not (0). It is large, numeric, imbalanced, and has no missing values.

# %%
def find_file(name):
    for folder in ["data", ".", "/content", "/mnt/user-data/uploads"]:
        p = os.path.join(folder, name)
        if os.path.exists(p):
            return p
    raise FileNotFoundError(f"'{name}' not found. Put it inside the data/ folder.")


def load_loan():
    df = pd.read_csv(find_file("train_u6lujuX_CVtuZ9i.csv"))
    df = df.drop(columns=["Loan_ID"])                       # identifier, not predictive
    df["Dependents"] = df["Dependents"].replace("3+", "3").astype(float)
    df["target"] = (df["Loan_Status"] == "Y").astype(int)   # approved = 1
    return df.drop(columns=["Loan_Status"])


def load_credit():
    df = pd.read_csv(find_file("default_of_credit_card_clients.csv"))
    df = df.drop(columns=["ID"]).rename(columns={"dpnm": "target"})   # default = 1
    # Undocumented category codes are merged into "others"
    df["EDUCATION"] = df["EDUCATION"].replace({0: 4, 5: 4, 6: 4})
    df["MARRIAGE"] = df["MARRIAGE"].replace({0: 3})
    return df


# Feature groups decide the preprocessing of each column
CONFIG = {
    "Loan Approval": dict(
        loader=load_loan,
        numeric=["ApplicantIncome", "CoapplicantIncome", "LoanAmount", "Loan_Amount_Term"],
        ordinal=["Dependents", "Credit_History"],      # small discrete numeric, imputed with mode
        categorical=["Gender", "Married", "Education", "Self_Employed", "Property_Area"],
        pos_label="Approved",
    ),
    "Credit Default": dict(
        loader=load_credit,
        numeric=["LIMIT_BAL", "AGE"] + [f"PAY_{i}" for i in range(1, 7)]
                + [f"BILL_AMT{i}" for i in range(1, 7)] + [f"PAY_AMT{i}" for i in range(1, 7)],
        ordinal=[],
        categorical=["SEX", "EDUCATION", "MARRIAGE"],
        pos_label="Default",
    ),
}

data = {}
for name, cfg in CONFIG.items():
    df = cfg["loader"]()
    data[name] = df
    print(f"===== {name}: {df.shape[0]} rows, {df.shape[1]} columns (incl. target) =====")
    print(df.head(3).to_string(), "\n")
    miss = df.isnull().sum()
    print("Missing values:", miss[miss > 0].to_dict() if miss.sum() else "none")
    print("Target distribution (%):", (df["target"].value_counts(normalize=True) * 100).round(1).to_dict(), "\n")

# %% [markdown]
# ## 3. Exploratory Data Analysis

# %%
# Loan Approval
df = data["Loan Approval"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
sns.countplot(data=df, x="target", hue="target", legend=False, palette="Set2", ax=ax[0])
ax[0].set_title("Loan status (1 = approved)")
sns.countplot(data=df, x="Credit_History", hue="target", palette="Set1", ax=ax[1])
ax[1].set_title("Approval by credit history")
sns.boxplot(data=df, x="target", y="LoanAmount", hue="target", legend=False, palette="Set2", ax=ax[2])
ax[2].set_title("Loan amount by status (outliers visible)")
save_fig("eda_loan")

# Credit Default
df = data["Credit Default"]
fig, ax = plt.subplots(1, 3, figsize=(15, 4))
sns.countplot(data=df, x="target", hue="target", legend=False, palette="Set2", ax=ax[0])
ax[0].set_title("Default next month (1 = default)")
sns.boxplot(data=df, x="target", y="LIMIT_BAL", hue="target", legend=False, palette="Set2", ax=ax[1])
ax[1].set_title("Credit limit by default status")
df.groupby("PAY_1")["target"].mean().plot(kind="bar", color="teal", ax=ax[2])
ax[2].set_title("Default rate by last repayment status (PAY_1)")
ax[2].set_ylabel("Default rate")
save_fig("eda_credit")

# %% [markdown]
# ## 4. Data Cleaning and Preparation
# For each dataset: handle missing values, encode categories, scale features, split into train/test.
#
# * **Imputation:** median for continuous columns, mode for discrete/categorical columns.
# * **Encoding:** one-hot for categorical columns. **Scaling:** `StandardScaler` for numeric columns.
# * **Split:** 80/20, `stratify=y` (both targets are imbalanced), the same `random_state` for every method.
# * **No data leakage:** imputers, scalers and encoders are inside a scikit-learn `Pipeline`, so they are fitted on training data only (and only on the training folds during cross-validation).

# %%
def build_preprocessor(cfg):
    parts = [("num", Pipeline([("imp", SimpleImputer(strategy="median")),
                               ("sc", StandardScaler())]), cfg["numeric"])]
    if cfg["ordinal"]:
        parts.append(("ord", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                       ("sc", StandardScaler())]), cfg["ordinal"]))
    if cfg["categorical"]:
        parts.append(("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                                       ("oh", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
                      cfg["categorical"]))
    return ColumnTransformer(parts)


splits = {}
for name, cfg in CONFIG.items():
    df = data[name]
    # Save the structurally cleaned dataset (recoded columns, 0/1 target) for the repository
    out = f"data/{name.lower().replace(' ', '_')}_clean.csv"
    df.to_csv(out, index=False)
    X, y = df.drop(columns=["target"]), df["target"]
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=TEST_SIZE, stratify=y,
                                              random_state=RANDOM_STATE)
    splits[name] = (X_tr, X_te, y_tr, y_te)
    print(f"{name}: train {X_tr.shape}, test {X_te.shape}, "
          f"positive rate train/test = {y_tr.mean():.3f}/{y_te.mean():.3f}  -> saved {out}")

# %% [markdown]
# ## 5. Three ML Methods with Hyper-parameter Tuning
# Three models from different families, each wrapped in the same pipeline and tuned with `GridSearchCV` (5-fold stratified CV on the training set, scoring = **F1** of the positive class, because accuracy is misleading on imbalanced targets).
#
# | Family | Model | Tuned hyper-parameters |
# |---|---|---|
# | Linear | Logistic Regression | `C` (inverse regularization strength) |
# | Tree ensemble | Random Forest | `n_estimators`, `max_depth`, `min_samples_leaf` |
# | Instance-based | k-NN | `n_neighbors`, `weights` |
#
# The test set is never used for tuning.

# %%
def make_models():
    return {
        "Logistic Regression": (LogisticRegression(max_iter=2000, random_state=RANDOM_STATE),
                                {"clf__C": [0.01, 0.1, 1, 10, 100]}),
        "Random Forest": (RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=N_JOBS),
                          {"clf__n_estimators": [100, 200],
                           "clf__max_depth": [5, 10, 20],
                           "clf__min_samples_leaf": [1, 5]}),
        "k-NN": (KNeighborsClassifier(n_jobs=N_JOBS),
                 {"clf__n_neighbors": [3, 5, 11, 21, 31],
                  "clf__weights": ["uniform", "distance"]}),
    }


def evaluate(model, X, y):
    pred = model.predict(X)
    return {
        "Accuracy": accuracy_score(y, pred),
        "Precision": precision_score(y, pred, zero_division=0),
        "Recall": recall_score(y, pred, zero_division=0),
        "F1": f1_score(y, pred, zero_division=0),
        "ROC_AUC": roc_auc_score(y, model.predict_proba(X)[:, 1]),
    }, pred


cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
rows, conf_mats = [], {}

for name, cfg in CONFIG.items():
    X_tr, X_te, y_tr, y_te = splits[name]
    for mname, (clf, grid) in make_models().items():
        pipe = Pipeline([("prep", build_preprocessor(cfg)), ("clf", clf)])
        search = GridSearchCV(pipe, grid, cv=cv, scoring="f1", n_jobs=N_JOBS, refit=True)
        t0 = time.time()
        search.fit(X_tr, y_tr)
        secs = time.time() - t0
        test_m, pred = evaluate(search.best_estimator_, X_te, y_te)
        train_m, _ = evaluate(search.best_estimator_, X_tr, y_tr)
        conf_mats[(name, mname)] = confusion_matrix(y_te, pred)
        rows.append({"Dataset": name, "Model": mname,
                     **{k: round(v, 4) for k, v in test_m.items()},
                     "Train_F1": round(train_m["F1"], 4),
                     "CV_F1": round(search.best_score_, 4),
                     "Tuning_sec": round(secs, 1),
                     "Best_params": {k.replace("clf__", ""): v for k, v in search.best_params_.items()}})
        print(f"[{name}] {mname}: test F1={test_m['F1']:.4f}, acc={test_m['Accuracy']:.4f} "
              f"| best={rows[-1]['Best_params']} ({secs:.0f}s)")

results = pd.DataFrame(rows)
results.to_csv("results/results_all.csv", index=False)

# %% [markdown]
# ## 6. Fair Comparison (same split, same metrics)
# One table and one figure per dataset. Positive class: *Approved* (Loan) and *Default* (Credit).

# %%
metric_cols = ["Accuracy", "Precision", "Recall", "F1", "ROC_AUC"]
for name in CONFIG:
    sub = results[results["Dataset"] == name].set_index("Model")
    print(f"\n===== {name}: test-set comparison =====")
    print(sub[metric_cols].to_string())
    sub[metric_cols].to_csv(f"results/comparison_{name.lower().replace(' ', '_')}.csv")

    fig, ax = plt.subplots(1, 2, figsize=(15, 4.5), gridspec_kw={"width_ratios": [1.4, 1]})
    sub[["Accuracy", "Precision", "Recall", "F1"]].plot(kind="bar", ax=ax[0], width=0.8, colormap="viridis")
    ax[0].set_title(f"{name}: metrics by model (test set)")
    ax[0].set_ylim(0, 1.18)
    ax[0].set_ylabel("Score")
    ax[0].tick_params(axis="x", rotation=0)
    ax[0].grid(axis="x", visible=False)
    ax[0].legend(loc="upper center", ncol=4)
    sns.barplot(x=sub.index, y=sub["F1"], hue=sub.index, legend=False, palette="Set2", ax=ax[1])
    for i, v in enumerate(sub["F1"]):
        ax[1].text(i, v + 0.01, f"{v:.3f}", ha="center")
    ax[1].set_ylim(0, 1.1)
    ax[1].set_title("F1 score (positive class)")
    save_fig(f"comparison_{name.lower().replace(' ', '_')}")

    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for a, m in zip(ax, sub.index):
        sns.heatmap(conf_mats[(name, m)], annot=True, fmt="d", cmap="Blues", cbar=False, ax=a,
                    xticklabels=["Pred 0", "Pred 1"], yticklabels=["Actual 0", "Actual 1"])
        a.set_title(f"{m}")
    fig.suptitle(f"{name}: confusion matrices (test set)", y=1.02)
    save_fig(f"confusion_{name.lower().replace(' ', '_')}")

# %% [markdown]
# ## 7. Bias / Variance Check
# Comparing train F1, cross-validation F1 and test F1 shows over-fitting (large train-test gap) or under-fitting (all scores low).

# %%
bv = results[["Dataset", "Model", "Train_F1", "CV_F1", "F1"]].rename(columns={"F1": "Test_F1"})
bv["Train_minus_Test"] = (bv["Train_F1"] - bv["Test_F1"]).round(4)
print(bv.to_string(index=False))
bv.to_csv("results/bias_variance.csv", index=False)

fig, ax = plt.subplots(1, 2, figsize=(14, 4.5), sharey=True)
for a, name in zip(ax, CONFIG):
    s = bv[bv["Dataset"] == name].set_index("Model")[["Train_F1", "CV_F1", "Test_F1"]]
    s.plot(kind="bar", ax=a, colormap="coolwarm")
    a.set_title(name)
    a.set_ylim(0, 1.05)
    a.tick_params(axis="x", rotation=0)
    a.set_ylabel("F1")
fig.suptitle("Train vs. CV vs. Test F1")
save_fig("bias_variance")

# %% [markdown]
# ## 8. Bonus: K-Means Clustering
# Unsupervised customer segmentation on both datasets (labels are **not** used to fit; they are only used afterwards to describe the clusters). Evaluated with **inertia**, the **silhouette score** (sample of 5,000 points for speed), and a **2-D PCA cluster plot**.

# %%
cluster_rows = []
for name, cfg in CONFIG.items():
    df = data[name]
    Xs = build_preprocessor(cfg).fit_transform(df.drop(columns=["target"]))
    inertias, sils = {}, {}
    for k in range(1, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
        inertias[k] = km.inertia_
        if k >= 2:
            sils[k] = silhouette_score(Xs, km.labels_, sample_size=5000, random_state=RANDOM_STATE)
    best_k = max(sils, key=sils.get)
    km = KMeans(n_clusters=best_k, n_init=10, random_state=RANDOM_STATE).fit(Xs)
    emb = PCA(n_components=2, random_state=RANDOM_STATE).fit_transform(Xs)

    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    ax[0].plot(list(inertias), list(inertias.values()), "o-", color="darkorange")
    ax[0].set_title("Elbow (inertia vs. K)"); ax[0].set_xlabel("K"); ax[0].set_ylabel("Inertia")
    ax[1].plot(list(sils), list(sils.values()), "o-", color="seagreen")
    ax[1].set_title("Silhouette score vs. K"); ax[1].set_xlabel("K"); ax[1].set_ylabel("Silhouette")
    sc = ax[2].scatter(emb[:, 0], emb[:, 1], c=km.labels_, cmap="viridis", s=8, alpha=0.6)
    ax[2].set_title(f"Clusters in 2-D PCA space (K = {best_k})")
    ax[2].set_xlabel("PC 1"); ax[2].set_ylabel("PC 2")
    fig.colorbar(sc, ax=ax[2], label="cluster")
    fig.suptitle(f"K-Means on {name}")
    save_fig(f"kmeans_{name.lower().replace(' ', '_')}")

    profile = df.assign(cluster=km.labels_).groupby("cluster")["target"].agg(["size", "mean"])
    profile.columns = ["size", f"{cfg['pos_label'].lower()}_rate"]
    print(f"\n{name}: best K by silhouette = {best_k}, silhouette = {sils[best_k]:.4f}, "
          f"inertia = {inertias[best_k]:.1f}")
    print(profile.round(3).to_string())
    cluster_rows.append({"Dataset": name, "Best_K": best_k, "Silhouette": round(sils[best_k], 4),
                         "Inertia": round(inertias[best_k], 1)})

pd.DataFrame(cluster_rows).to_csv("results/kmeans_summary.csv", index=False)

# %% [markdown]
# ## 9. Summary

# %%
print("Best model per dataset (by test F1):")
for name in CONFIG:
    sub = results[results["Dataset"] == name].sort_values("F1", ascending=False)
    top = sub.iloc[0]
    print(f"  {name}: {top['Model']}  F1={top['F1']:.4f}  Acc={top['Accuracy']:.4f}  "
          f"Prec={top['Precision']:.4f}  Rec={top['Recall']:.4f}")
print("\nAll tables are in results/*.csv and all figures in results/*.png")
