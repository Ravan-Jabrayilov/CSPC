import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import (
    mean_squared_error, mean_absolute_error, r2_score,
    confusion_matrix, accuracy_score, precision_score, recall_score, f1_score,
)
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier, export_text
from sklearn.inspection import permutation_importance

os.makedirs("results", exist_ok=True)

# A2. Clean and look
df = pd.read_csv("data/concrete.csv")
print("Duplicates:", df.duplicated().sum())
print("Missing:\n", df.isna().sum())
df = df.drop_duplicates().reset_index(drop=True)
X = df.drop(columns="strength")
y = df["strength"]
print(df.describe().round(2))

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
axes[0].scatter(df["cement"], y, alpha=0.4, s=15)
axes[0].set_xlabel("cement (kg/m3)"); axes[0].set_ylabel("strength (MPa)")
axes[1].scatter(df["age"], y, alpha=0.4, s=15)
axes[1].set_xlabel("age (days)"); axes[1].set_ylabel("strength (MPa)")
plt.tight_layout(); plt.savefig("results/A2_scatter.png", dpi=150); plt.close()

# A3. Split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"\nSplit: train={len(X_train)}, test={len(X_test)}")

# A4. Linear regression
model = LinearRegression()
model.fit(X_train, y_train)
y_tr_pred = model.predict(X_train)
y_pred = model.predict(X_test)

n, p = X_train.shape
r2_tr = r2_score(y_train, y_tr_pred)
r2_adj = 1 - (1 - r2_tr) * (n - 1) / (n - p - 1)

print("\nA4. Linear Regression:")
print("Intercept:", round(model.intercept_, 4))
print(pd.Series(model.coef_, index=X.columns).round(5))
print({
    "train_RMSE": round(np.sqrt(mean_squared_error(y_train, y_tr_pred)), 4),
    "test_RMSE": round(np.sqrt(mean_squared_error(y_test, y_pred)), 4),
    "test_MAE": round(mean_absolute_error(y_test, y_pred), 4),
    "train_R2": round(r2_tr, 4),
    "train_adj_R2": round(r2_adj, 4),
    "test_R2": round(r2_score(y_test, y_pred), 4),
})

plt.figure(figsize=(6, 4))
plt.scatter(X_test["age"], y_test - y_pred, alpha=0.5, s=18)
plt.axhline(0, color="red", linestyle="--")
plt.xscale("log"); plt.xlabel("age (days)"); plt.ylabel("residual (MPa)")
plt.tight_layout(); plt.savefig("results/A4_residuals.png", dpi=150); plt.close()

# A5. Polynomial regression
poly_rows = []
for d in [1, 2, 3, 4]:
    poly = make_pipeline(PolynomialFeatures(degree=d, include_bias=False), StandardScaler(), LinearRegression())
    poly.fit(X_train, y_train)
    p_d = poly[0].n_output_features_
    r2_d = r2_score(y_train, poly.predict(X_train))
    poly_rows.append({
        "degree": d, "p": p_d,
        "train_RMSE": np.sqrt(mean_squared_error(y_train, poly.predict(X_train))),
        "test_RMSE": np.sqrt(mean_squared_error(y_test, poly.predict(X_test))),
        "train_R2": r2_d, "train_adj_R2": 1 - (1 - r2_d) * (n - 1) / (n - p_d - 1),
        "test_R2": r2_score(y_test, poly.predict(X_test)),
    })
print("\nA5. Polynomial Regression:\n", pd.DataFrame(poly_rows).round(4).to_string(index=False))

# A6. Classification: KNN and Decision Tree
y_class = (df["strength"] >= 40).astype(int)
Xc_train, Xc_test, c_train, c_test = train_test_split(
    X, y_class, test_size=0.2, random_state=42, stratify=y_class
)

k_list = [1, 3, 5, 7, 15, 25, 51, 101]
knn_tr, knn_te = [], []
for k in k_list:
    knn = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))
    knn.fit(Xc_train, c_train)
    knn_tr.append(knn.score(Xc_train, c_train))
    knn_te.append(knn.score(Xc_test, c_test))

plt.figure(figsize=(6, 4))
plt.plot(k_list, knn_tr, "o-", label="Train")
plt.plot(k_list, knn_te, "s-", label="Test")
plt.xscale("log"); plt.xlabel("K"); plt.ylabel("Accuracy"); plt.legend()
plt.tight_layout(); plt.savefig("results/A6_knn.png", dpi=150); plt.close()

K = 7
knn_best = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K))
knn_best.fit(Xc_train, c_train)
knn_unscaled = KNeighborsClassifier(n_neighbors=K)
knn_unscaled.fit(Xc_train, c_train)
print(f"\nA6. KNN (K={K}): scaled={knn_best.score(Xc_test, c_test):.4f}, unscaled={knn_unscaled.score(Xc_test, c_test):.4f}")

splits = []
for rs in [0, 1, 2, 3, 4]:
    Xtr, Xte, ctr, cte = train_test_split(X, y_class, test_size=0.2, random_state=rs, stratify=y_class)
    m = make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=K))
    m.fit(Xtr, ctr)
    splits.append(m.score(Xte, cte))
print("5 splits:", np.round(splits, 4), "std:", round(np.std(splits), 4))

depths = [1, 2, 3, 4, 5, 6, 8, None]
tree_rows = []
for d in depths:
    dt = DecisionTreeClassifier(criterion="entropy", max_depth=d, min_samples_leaf=1, random_state=0)
    dt.fit(Xc_train, c_train)
    tree_rows.append({"depth": str(d), "leaves": dt.get_n_leaves(), "train_acc": dt.score(Xc_train, c_train), "test_acc": dt.score(Xc_test, c_test)})
tree_df = pd.DataFrame(tree_rows)
print("\nA6. Decision Tree:\n", tree_df.round(4).to_string(index=False))

plt.figure(figsize=(6, 4))
plt.plot(range(len(depths)), tree_df["train_acc"], "o-", label="Train")
plt.plot(range(len(depths)), tree_df["test_acc"], "s-", label="Test")
plt.xticks(range(len(depths)), tree_df["depth"]); plt.xlabel("max_depth"); plt.ylabel("Accuracy"); plt.legend()
plt.tight_layout(); plt.savefig("results/A6_tree.png", dpi=150); plt.close()

tree_best = DecisionTreeClassifier(criterion="entropy", max_depth=4, min_samples_leaf=1, random_state=0)
tree_best.fit(Xc_train, c_train)
print("\nTop 2 levels of tree:\n", export_text(tree_best, feature_names=list(X.columns), max_depth=2))

# A7. The metrics that matter
metrics_rows = []
for name, clf in [(f"KNN (K={K})", knn_best), ("Tree (depth=4)", tree_best)]:
    c_pred = clf.predict(Xc_test)
    tn, fp, fn, tp = confusion_matrix(c_test, c_pred).ravel()
    metrics_rows.append({
        "Model": name, "TP": tp, "FP": fp, "FN": fn, "TN": tn,
        "Accuracy": accuracy_score(c_test, c_pred),
        "Precision": precision_score(c_test, c_pred),
        "Recall": recall_score(c_test, c_pred),
        "F1": f1_score(c_test, c_pred),
    })
metrics_df = pd.DataFrame(metrics_rows)
metrics_df.to_csv("results/A_metrics.csv", index=False)
print("\nA7. Metrics:\n", metrics_df.round(4).to_string(index=False))

p_hat = knn_best.predict_proba(Xc_test)[:, 1]
for t in [0.3, 0.5, 0.7, 0.9]:
    pred_t = (p_hat >= t).astype(int)
    print(f"t={t}: CM={confusion_matrix(c_test, pred_t).ravel().tolist()}, P={precision_score(c_test, pred_t, zero_division=0):.3f}, R={recall_score(c_test, pred_t, zero_division=0):.3f}")

# A8. Feature importance
std_lin = make_pipeline(StandardScaler(), LinearRegression())
std_lin.fit(X_train, y_train)
perm_knn = permutation_importance(knn_best, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0)
perm_tree = permutation_importance(tree_best, Xc_test, c_test, scoring="f1", n_repeats=20, random_state=0)

imp_df = pd.DataFrame({
    "Raw_Coef": model.coef_,
    "Std_Coef": std_lin[-1].coef_,
    "Tree_Imp": tree_best.feature_importances_,
    "KNN_Perm": perm_knn.importances_mean,
    "Tree_Perm": perm_tree.importances_mean,
}, index=X.columns)
print("\nA8. Feature Importance:\n", imp_df.round(4))

imp_df[["Std_Coef", "Tree_Imp", "KNN_Perm"]].plot.bar(subplots=True, layout=(1, 3), figsize=(12, 3.5), legend=False)
plt.tight_layout(); plt.savefig("results/A8_importance.png", dpi=150); plt.close()

# Bonus — let physics choose the features
X_log = X.assign(age=np.log(X["age"]))
X1_tr, X1_te, y1_tr, y1_te = train_test_split(X_log, y, test_size=0.2, random_state=42)
m1 = LinearRegression().fit(X1_tr, y1_tr)
print(f"\nBonus log(age) test R2: {r2_score(y1_te, m1.predict(X1_te)):.4f}")

X_wb = X_log.assign(w_b=X_log["water"] / (X_log["cement"] + X_log["slag"] + X_log["ash"])).drop(columns="water")
X2_tr, X2_te, y2_tr, y2_te = train_test_split(X_wb, y, test_size=0.2, random_state=42)
m2 = LinearRegression().fit(X2_tr, y2_tr)
print(f"Bonus log(age)+w/b test R2: {r2_score(y2_te, m2.predict(X2_te)):.4f}")