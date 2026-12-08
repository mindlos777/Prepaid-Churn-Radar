"""
Two-model churn predictor (Cell2Cell dataset)

Model A (customer model) : plan, billing, handset, demographics  -> churn probability
Model B (network model)  : dropped/blocked/unanswered calls, care calls -> churn probability
Combiner                 : logistic regression on A + B scores   -> final churn risk

Run:  python churn_model.py cell2celltrain.csv
"""
import sys
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split

DATA = sys.argv[1] if len(sys.argv) > 1 else "data/cell2celltrain.csv"

df = pd.read_csv(DATA)
y = (df["Churn"] == "Yes").astype(int)

#Pick columns for each model
total_calls = (df["PeakCallsInOut"] + df["OffPeakCallsInOut"]).replace(0, np.nan)
for c in ["DroppedCalls", "BlockedCalls", "UnansweredCalls", "DroppedBlockedCalls"]:
    df[c + "Rate"] = df[c] / total_calls

NETWORK_COLS = ["DroppedCalls", "BlockedCalls", "UnansweredCalls",
                "DroppedBlockedCalls", "CustomerCareCalls", "RoamingCalls",
                "DroppedCallsRate", "BlockedCallsRate", "UnansweredCallsRate",
                "DroppedBlockedCallsRate"]

# Dropped on purpose:
#  - CustomerID / Churn : identifier and the answer
#  - ServiceArea        : 747 categories, too many for a basic model
#  - Retention columns  : they happen AFTER a customer has decided to leave
DROP_COLS = ["CustomerID", "Churn", "ServiceArea",
             "RetentionCalls", "RetentionOffersAccepted", "MadeCallToRetentionTeam"]

CUSTOMER_COLS = [c for c in df.columns if c not in DROP_COLS + NETWORK_COLS]
ALL_COLS = CUSTOMER_COLS + NETWORK_COLS


def get_features(cols):
    X = df[cols].copy()
    for c in X.select_dtypes(exclude="number").columns:  # text -> category
        X[c] = X[c].astype("category")
    return X


X_customer = get_features(CUSTOMER_COLS)
X_network = get_features(NETWORK_COLS)
X_all = get_features(ALL_COLS)


def make_model():
    # Handles missing values and text categories by itself, so no cleaning code needed
    return HistGradientBoostingClassifier(
        max_iter=150, learning_rate=0.05, max_depth=4,
        categorical_features="from_dtype", random_state=42)


# Train/test split
train_idx, test_idx = train_test_split(
    df.index, test_size=0.2, stratify=y, random_state=42)
y_train, y_test = y.loc[train_idx], y.loc[test_idx]

# Out-of-fold predictions (no cheating)
# Each customer's score comes from a model that never saw that customer.
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
oof_A = cross_val_predict(make_model(), X_customer.loc[train_idx], y_train,
                          cv=cv, method="predict_proba")[:, 1]
oof_B = cross_val_predict(make_model(), X_network.loc[train_idx], y_train,
                          cv=cv, method="predict_proba")[:, 1]

#Train final models + combiner
model_A = make_model().fit(X_customer.loc[train_idx], y_train)
model_B = make_model().fit(X_network.loc[train_idx], y_train)
combiner = LogisticRegression().fit(np.column_stack([oof_A, oof_B]), y_train)

model_all = make_model().fit(X_all.loc[train_idx], y_train)  # one-big-model baseline

# Test scores
A_test = model_A.predict_proba(X_customer.loc[test_idx])[:, 1]
B_test = model_B.predict_proba(X_network.loc[test_idx])[:, 1]
final_test = combiner.predict_proba(np.column_stack([A_test, B_test]))[:, 1]
all_test = model_all.predict_proba(X_all.loc[test_idx])[:, 1]


def top10_capture(y_true, score):
    """Share of all churners found in the 10% of customers with the highest risk."""
    n = int(len(y_true) * 0.10)
    top = np.argsort(score)[::-1][:n]
    return y_true.values[top].sum() / y_true.sum()


results = pd.DataFrame({
    "model": ["Customer model (A)", "Network model (B)",
              "Combined A + B", "One big model (baseline)"],
    "AUC": [roc_auc_score(y_test, s) for s in (A_test, B_test, final_test, all_test)],
    "Top 10% captures": [top10_capture(y_test, s) for s in (A_test, B_test, final_test, all_test)],
}).round(3)
results["Lift vs random"] = (results["Top 10% captures"] / 0.10).round(2)

print(results.to_string(index=False))
print("\nCombiner weights (A, B):", combiner.coef_.round(2))
results.to_csv("results.csv", index=False)

# Does worse service mean more churn? (simple table)
quartile = pd.qcut(df["DroppedBlockedCallsRate"], 4, labels=["best", "2nd", "3rd", "worst"])
print("\nChurn rate by dropped/blocked-call rate (best -> worst service):")
print((y.groupby(quartile, observed=True).mean() * 100).round(1).astype(str).add("%").to_string())

# ---------------------------------------------- 7. Driver tag for the riskiest 10%
net_pct = pd.Series(B_test).rank(pct=True).values
cust_pct = pd.Series(A_test).rank(pct=True).values
driver = np.where(net_pct - cust_pct > 0.2, "Network",
                  np.where(cust_pct - net_pct > 0.2, "Plan / customer", "Both"))
risky = final_test >= np.quantile(final_test, 0.90)
driver = np.where(risky, driver, "Lower risk")

scored = pd.DataFrame({
    "CustomerID": df.loc[test_idx, "CustomerID"].values,
    "churned": y_test.values,
    "customer_score": A_test.round(3),
    "network_score": B_test.round(3),
    "final_risk": final_test.round(3),
    "driver": driver,
})
scored.sort_values("final_risk", ascending=False).to_csv("scored_customers.csv", index=False)
print("\nDrivers in the riskiest 10%:")
print(scored.loc[risky, "driver"].value_counts().to_string())

# ------------------------------------------------------- 8. Save models + a chart
joblib.dump({"customer_model": model_A, "network_model": model_B, "combiner": combiner,
             "customer_cols": CUSTOMER_COLS, "network_cols": NETWORK_COLS},
            "churn_models.joblib")

plt.figure(figsize=(7, 3.5))
plt.barh(results["model"], results["AUC"], color="#4C72B0")
plt.xlim(0.5, max(results["AUC"]) + 0.05)
plt.xlabel("AUC (higher is better, 0.5 = guessing)")
plt.title("Churn prediction on held-out customers")
plt.tight_layout()
plt.savefig("results.png", dpi=150)
print("\nSaved: results.csv, scored_customers.csv, churn_models.joblib, results.png")
