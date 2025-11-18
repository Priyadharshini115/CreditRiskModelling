import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, f1_score, confusion_matrix, classification_report

from xgboost import XGBClassifier

import shap
from lime.lime_tabular import LimeTabularExplainer

import matplotlib.pyplot as plt


RANDOM_STATE = 42
DATA_PATH = "dataset.csv"


# 1. Load and clean data
df = pd.read_csv(DATA_PATH)

# Drop id column if present
if "Unnamed: 0" in df.columns:
    df = df.drop(columns=["Unnamed: 0"])

# Basic cleaning
df = df[df["age"] >= 18]

num_cols = [c for c in df.columns if c != "SeriousDlqin2yrs"]

# Clip some extreme values
df["RevolvingUtilizationOfUnsecuredLines"] = df["RevolvingUtilizationOfUnsecuredLines"].clip(0, 1)
df["DebtRatio"] = df["DebtRatio"].clip(0, 5)
for col in ["NumberOfTime30-59DaysPastDueNotWorse",
            "NumberOfTimes90DaysLate",
            "NumberOfTime60-89DaysPastDueNotWorse"]:
    df[col] = df[col].clip(0, 10)

# Impute missing numeric values with median
df[num_cols] = df[num_cols].fillna(df[num_cols].median())

print("Data shape after cleaning:", df.shape)
print(df.head())


# 2. Train / test split and scaling
target_col = "SeriousDlqin2yrs"
feature_names = [c for c in df.columns if c != target_col]

X = df[feature_names].copy()
y = df[target_col].copy()

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("Train shape:", X_train.shape, "Test shape:", X_test.shape)
print("Default rate in train:", y_train.mean())
print("Default rate in test:", y_test.mean())


# 3. Train XGBoost model
pos_rate = y_train.mean()
neg_rate = 1 - pos_rate
scale_pos_weight = neg_rate / pos_rate

model = XGBClassifier(
    n_estimators=400,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    reg_lambda=1.0,
    objective="binary:logistic",
    eval_metric="logloss",
    tree_method="hist",
    scale_pos_weight=scale_pos_weight,
    random_state=RANDOM_STATE,
    n_jobs=-1,
)

model.fit(X_train_scaled, y_train)

y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
y_pred = (y_pred_proba >= 0.5).astype(int)

auc = roc_auc_score(y_test, y_pred_proba)
f1 = f1_score(y_test, y_pred)

print("\n=== Model performance (XGBoost) ===")
print("AUC:", round(auc, 4))
print("F1 score:", round(f1, 4))
print("\nConfusion matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification report:\n", classification_report(y_test, y_pred))

# 4. SHAP global interpretability
print("\nComputing SHAP values...")

shap.initjs()
explainer = shap.TreeExplainer(model)
shap_values = explainer.shap_values(X_test_scaled)

# Global summary plot - beeswarm
plt.figure()
shap.summary_plot(shap_values, X_test_scaled, feature_names=feature_names, show=False)
plt.tight_layout()
plt.savefig("shap_summary_beeswarm.png", dpi=200)
plt.close()

# Global bar plot
plt.figure()
shap.summary_plot(
    shap_values, X_test_scaled, feature_names=feature_names, plot_type="bar", show=False
)
plt.tight_layout()
plt.savefig("shap_feature_importance_bar.png", dpi=200)
plt.close()

print("Saved SHAP plots: shap_summary_beeswarm.png, shap_feature_importance_bar.png")


# 5. Pick three customer profiles for LIME
probs = y_pred_proba

non_default_idx = np.where((y_test.values == 0) & (probs < 0.1))[0][0]

default_idx = np.where((y_test.values == 1) & (probs > 0.8))[0][0]

borderline_idx = np.argmin(np.abs(probs - 0.5))

print("\nSelected indices for LIME:")
print("Non-default idx:", non_default_idx)
print("Default idx:", default_idx)
print("Borderline idx:", borderline_idx)


# 6. LIME local explanations
lime_explainer = LimeTabularExplainer(
    X_train_scaled,
    feature_names=feature_names,
    class_names=["no_default", "default"],
    discretize_continuous=True,
    random_state=RANDOM_STATE,
)

def explain_case(idx, label):
    instance = X_test_scaled[idx]
    exp = lime_explainer.explain_instance(
        instance,
        model.predict_proba,
        num_features=8,
        labels=[1],
    )

    local_list = exp.as_list(label=1)
    return local_list

cases = {
    "non_default": non_default_idx,
    "default": default_idx,
    "borderline": borderline_idx,
}

lime_rows = []

for case_name, idx in cases.items():
    print(f"\n--- LIME explanation for {case_name} case (index {idx}) ---")
    local_exp = explain_case(idx, label=1)
    for term, weight in local_exp:
        print(term, " -> ", round(weight, 4))
        lime_rows.append(
            {
                "case_type": case_name,
                "test_index": int(idx),
                "term": term,
                "weight": float(weight),
                "true_label": int(y_test.values[idx]),
                "predicted_prob_default": float(probs[idx]),
            }
        )

lime_df = pd.DataFrame(lime_rows)
lime_df.to_csv("lime_explanations_three_cases.csv", index=False)
print("\nSaved LIME explanations to lime_explanations_three_cases.csv")

# Also save the feature values of those three customers
selected = []
for case_name, idx in cases.items():
    row = X_test.iloc[idx].copy()
    row["case_type"] = case_name
    row["true_label"] = int(y_test.values[idx])
    row["predicted_prob_default"] = float(probs[idx])
    selected.append(row)

selected_df = pd.DataFrame(selected)
selected_df.to_csv("three_cases_feature_values.csv", index=False)
print("Saved three case feature values to three_cases_feature_values.csv")