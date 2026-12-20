# %% 1. Setup and reproducibility
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                             accuracy_score, balanced_accuracy_score, f1_score,
                             confusion_matrix, classification_report)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
DATA = Path("student_gaming_data.csv")
OUT = Path("visualizations")
RESULTS = Path("results")
OUT.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep", font_scale=1.05)
plt.rcParams.update({"figure.dpi": 120, "savefig.dpi": 170,
                     "axes.spines.top": False, "axes.spines.right": False})
FEATURES = ["gaming_hours", "study_hours", "sleep_hours"]
TARGET = "academic_score"
PASS_MARK = 50  # Project-defined threshold; not an institutional grading rule.
DATA_SOURCE = "Synthetic demonstration"  # Change only if replacing data with genuine observations.

def save_chart(fig, filename):
    fig.tight_layout()
    fig.savefig(OUT / filename, bbox_inches="tight")
    plt.show()
    plt.close(fig)

# %% 2. Data acquisition (reproducible simulation)
def generate_dataset(n=750, seed=SEED):
    """Generate fictional records; no real students or clinical addiction labels."""
    rng = np.random.default_rng(seed)
    gaming = np.clip(rng.gamma(2.1, 1.35, n), 0, 9)
    study = np.clip(3.9 - .18 * gaming + rng.normal(0, 1.05, n), .2, 8)
    sleep = np.clip(7.7 - .19 * gaming + rng.normal(0, .85, n), 3.5, 10)
    # Deliberately assumed relationships and noise; not learned from real students.
    score = np.clip(56 + 5.2 * (study - 3) + 2.5 * (sleep - 7)
                    - 1.8 * (gaming - 2) - .45 * np.maximum(gaming - 4, 0)**2
                    + rng.normal(0, 10, n), 0, 100)
    df = pd.DataFrame({"student_id": [f"S{i:04d}" for i in range(1, n+1)],
                       "gaming_hours": gaming.round(2), "study_hours": study.round(2),
                       "sleep_hours": sleep.round(2), "academic_score": score.round(1)})
    # Inject realistic data-quality exercises; never pretend these are observed errors.
    for col in FEATURES:
        df.loc[rng.choice(n, 12, replace=False), col] = np.nan
    df.loc[rng.choice(n, 5, replace=False), TARGET] = np.nan
    df.loc[0, "gaming_hours"] = 27  # impossible
    df.loc[1, "sleep_hours"] = -2  # impossible
    df = pd.concat([df, df.iloc[10:16]], ignore_index=True)
    return df

if not DATA.exists():
    generate_dataset().to_csv(DATA, index=False)
raw = pd.read_csv(DATA)
required = {"student_id", *FEATURES, TARGET}
if not required.issubset(raw.columns):
    raise ValueError(f"CSV is missing columns: {required - set(raw.columns)}")
print("Data source:", DATA_SOURCE)
print("Raw shape:", raw.shape)
print(raw.head().to_string(index=False))
print("\nRaw missing values:\n", raw.isna().sum())

# %% 3. Data cleaning and preparation
df = raw[["student_id", *FEATURES, TARGET]].copy()
n_raw = len(df)
df = df.drop_duplicates(subset="student_id", keep="first").copy()
n_duplicates = n_raw - len(df)
for col in FEATURES + [TARGET]:
    df[col] = pd.to_numeric(df[col], errors="coerce")
invalid = {}
for col in FEATURES:
    mask = df[col].notna() & ~df[col].between(0, 24)
    invalid[col] = int(mask.sum())
    df.loc[mask, col] = np.nan
mask = df[TARGET].notna() & ~df[TARGET].between(0, 100)
invalid[TARGET] = int(mask.sum())
df.loc[mask, TARGET] = np.nan
# Rows with impossible total daily hours cannot be valid daily time allocations.
impossible_total = df[FEATURES].notna().all(axis=1) & (df[FEATURES].sum(axis=1) > 24)
n_impossible_total = int(impossible_total.sum())
df = df.loc[~impossible_total].copy()
n_missing_target = int(df[TARGET].isna().sum())
df = df.dropna(subset=[TARGET]).reset_index(drop=True)
df["pass_flag"] = (df[TARGET] >= PASS_MARK).astype(int)
audit = pd.DataFrame({
    "measure": ["raw rows", "duplicate IDs removed", "impossible daily totals removed",
                "missing/invalid target rows removed", "clean rows retained",
                "invalid feature values set to missing"] + [f"missing {c}" for c in FEATURES],
    "value": [n_raw, n_duplicates, n_impossible_total, n_missing_target, len(df),
              sum(invalid[c] for c in FEATURES)] + [int(df[c].isna().sum()) for c in FEATURES]})
audit.to_csv(RESULTS / "cleaning_audit.csv", index=False)
df.to_csv(RESULTS / "cleaned_data.csv", index=False)
print(audit.to_string(index=False))
print("\nSummary statistics:")
print(df[FEATURES + [TARGET]].describe().round(2).to_string())

# %% 4. Exploratory data analysis
# Pairwise complete observations for correlations; no global imputation.
corr = df[FEATURES + [TARGET]].corr()
corr.to_csv(RESULTS / "correlations.csv")
labels = {"gaming_hours": "Gaming (h/day)", "study_hours": "Study (h/day)",
          "sleep_hours": "Sleep (h/day)", TARGET: "Academic score (%)"}
fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
colors = ["#6D4AD0", "#168A90", "#DA8B36"]
for ax, col, color in zip(axes, FEATURES, colors):
    sns.regplot(data=df, x=col, y=TARGET, ax=ax, ci=None,
                scatter_kws={"alpha": .30, "s": 14}, line_kws={"color": "#25354E"}, color=color)
    ax.set(title=f"r = {corr.loc[col, TARGET]:.2f}", xlabel=labels[col])
    ax.set_ylabel("Academic score (%)" if col == FEATURES[0] else "")
fig.suptitle("Daily habits and academic scores | simulated records", fontsize=14, fontweight="bold")
save_chart(fig, "01_habits_vs_scores.png")

fig, ax = plt.subplots(figsize=(6, 4.4))
sns.heatmap(corr.rename(index=labels, columns=labels), annot=True, fmt=".2f",
            vmin=-1, vmax=1, center=0, cmap="vlag", linewidths=.5, square=True, ax=ax)
ax.set_title("Pearson correlation matrix")
ax.tick_params(axis="x", rotation=25)
ax.tick_params(axis="y", rotation=0)
save_chart(fig, "02_correlation_heatmap.png")

df["gaming_group"] = pd.cut(df["gaming_hours"], [-.01, 2, 4, 24],
                            labels=["Low (0–2 h)", "Moderate (>2–4 h)", "High (>4 h)"])
groups = df.groupby("gaming_group", observed=True)[TARGET].agg(["count", "mean", "std"]).reset_index()
groups.to_csv(RESULTS / "gaming_groups.csv", index=False)
fig, ax = plt.subplots(figsize=(7, 4))
sns.boxplot(data=df, x="gaming_group", y=TARGET, color="#A99AE2", ax=ax)
ax.set(xlabel="Gaming time group (hours/day)", ylabel="Academic score (%)",
       title="Score distribution by gaming time")
for i, row in groups.iterrows():
    ax.text(i, 2, f"n={row['count']}", ha="center", color="#25354E", fontsize=9)
ax.set_ylim(0, 103)
save_chart(fig, "03_gaming_groups.png")
print("\nCorrelations with score:\n", corr[TARGET].round(3))
print("\nGaming groups:\n", groups.round(2).to_string(index=False))

# %% 5. Model design and fair held-out evaluation
# One common 80/20 split. Stratify pass status to preserve class balance.
X = df[FEATURES]
y = df[TARGET]
train_idx, test_idx = train_test_split(np.arange(len(df)), test_size=.2, random_state=SEED,
                                      stratify=df["pass_flag"])
X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
yc_train, yc_test = df["pass_flag"].iloc[train_idx], df["pass_flag"].iloc[test_idx]
models = {
    "Mean baseline": (DummyRegressor(strategy="mean"), FEATURES),
    "Gaming-only linear": (LinearRegression(), ["gaming_hours"]),
    "All-habits linear": (LinearRegression(), FEATURES),
    "Random forest": (RandomForestRegressor(n_estimators=150, min_samples_leaf=8,
                                             random_state=SEED, n_jobs=-1), FEATURES)
}
reg_rows, predictions, fitted = [], {}, {}
for name, (estimator, cols) in models.items():
    pipeline = make_pipeline(SimpleImputer(strategy="median"), estimator)
    pipeline.fit(X_train[cols], y_train)
    pred = pipeline.predict(X_test[cols])
    predictions[name] = pred
    fitted[name] = pipeline
    reg_rows.append({"model": name, "MAE": mean_absolute_error(y_test, pred),
                     "RMSE": np.sqrt(mean_squared_error(y_test, pred)),
                     "R2": r2_score(y_test, pred)})
reg_metrics = pd.DataFrame(reg_rows)
reg_metrics.to_csv(RESULTS / "regression_metrics.csv", index=False)
pd.DataFrame({"student_id": df.iloc[test_idx]["student_id"].to_numpy(),
              "actual_score": y_test.to_numpy(), **predictions}).to_csv(
                  RESULTS / "test_predictions.csv", index=False)
coef = pd.Series(fitted["All-habits linear"][-1].coef_, index=FEATURES, name="coefficient")
coef.to_csv(RESULTS / "linear_coefficients.csv")
print(f"Training records: {len(train_idx)} | Test records: {len(test_idx)}")
print(reg_metrics.round(3).to_string(index=False))
print("\nAdjusted linear coefficients (score points per additional hour):")
print(coef.round(3).to_string())

# %% 6. Classification: predict score at or above the project threshold
classifiers = {
    "Majority baseline": DummyClassifier(strategy="most_frequent"),
    "Logistic regression": LogisticRegression(max_iter=1000, random_state=SEED)
}
class_rows, class_preds = [], {}
for name, estimator in classifiers.items():
    pipeline = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), estimator)
    pipeline.fit(X_train, yc_train)
    pred = pipeline.predict(X_test)
    class_preds[name] = pred
    class_rows.append({"model": name, "accuracy": accuracy_score(yc_test, pred),
                       "balanced_accuracy": balanced_accuracy_score(yc_test, pred),
                       "macro_F1": f1_score(yc_test, pred, average="macro", zero_division=0)})
class_metrics = pd.DataFrame(class_rows)
class_metrics.to_csv(RESULTS / "classification_metrics.csv", index=False)
cm = confusion_matrix(yc_test, class_preds["Logistic regression"], labels=[0, 1])
pd.DataFrame(cm, index=["Actual <50", "Actual >=50"], columns=["Pred <50", "Pred >=50"]).to_csv(
    RESULTS / "confusion_matrix.csv")
print(class_metrics.round(3).to_string(index=False))
print(classification_report(yc_test, class_preds["Logistic regression"], labels=[0,1],
                            target_names=["Below 50", "50 or above"], zero_division=0))

# %% 7. Model visualizations
best = reg_metrics.loc[reg_metrics["RMSE"].idxmin(), "model"]
fig, axes = plt.subplots(1, 2, figsize=(10, 4.1))
axes[0].barh(reg_metrics["model"], reg_metrics["RMSE"], color=["#A8B1BF","#A99AE2","#167E87","#3067A1"])
axes[0].invert_yaxis()
axes[0].set(xlabel="Held-out RMSE (score points)", title="Regression comparison (lower is better)")
for i, val in enumerate(reg_metrics["RMSE"]):
    axes[0].text(val+.18, i, f"{val:.2f}", va="center", fontsize=9)
axes[0].set_xlim(0, reg_metrics["RMSE"].max()*1.23)
axes[1].scatter(y_test, predictions[best], alpha=.52, color="#3067A1", s=20)
axes[1].plot([0,100], [0,100], "--", color="#DA8B36", linewidth=1.6)
axes[1].set(xlabel="Actual score (%)", ylabel="Predicted score (%)", title=f"Actual vs predicted: {best}",
            xlim=(0,100), ylim=(0,100))
save_chart(fig, "04_regression_evaluation.png")

fig, ax = plt.subplots(figsize=(5.2, 3.8))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
            xticklabels=["Below 50", "50 or above"], yticklabels=["Below 50","50 or above"], ax=ax)
ax.set(title="Logistic regression | held-out test", xlabel="Predicted score group", ylabel="Actual score group")
save_chart(fig, "05_confusion_matrix.png")

# %% 8. Interpret results and summarize reproducibility
game_rmse = reg_metrics.loc[reg_metrics.model == "Gaming-only linear", "RMSE"].iloc[0]
all_rmse = reg_metrics.loc[reg_metrics.model == "All-habits linear", "RMSE"].iloc[0]
print("\nResearch question: Does adding study and sleep improve prediction beyond gaming alone?")
print(f"Gaming-only RMSE: {game_rmse:.2f}; all-habits linear RMSE: {all_rmse:.2f}.")
print(f"RMSE reduction: {(game_rmse-all_rmse)/game_rmse:.1%}.")
print("These outcomes recover assumptions built into a simulated dataset, not evidence about real students.")
print("Gaming hours are exposure only, not a medical diagnosis of gaming addiction.")
print("Outputs saved to", OUT, "and", RESULTS)
