import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score

V2_PATH = "data/gsm8k_tr_features_v2.parquet"
VLLM_PATH = "data/gsm8k_tr_vllm.parquet"
N_SPLITS = 5
SEED = 42
SAVE_CSV = "data/baseline_results.csv"

def build_random_forest():
    return RandomForestClassifier(
        n_estimators=400,
        max_depth=6,
        max_features="sqrt",
        min_samples_leaf=1,
        random_state=SEED,
        n_jobs=-1      
    )

def compute_topk_auroc(X, y, cv, k):
    aucs = []

    for train_idx, test_idx in cv.split(X, y):
        selector = build_random_forest().fit(X[train_idx], y[train_idx])

        if k < X.shape[1]:
            topk_idx = np.argsort(selector.feature_importances_)[-k:]
            model = build_random_forest().fit(X[train_idx][:, topk_idx], y[train_idx])
            preds = model.predict_proba(X[test_idx][:, topk_idx])[:, 1]
        else:
            preds = selector.predict_proba(X[test_idx])[:, 1]

        aucs.append(roc_auc_score(y[test_idx], preds))

    return np.array(aucs)

def main():
    v2 = pd.read_parquet(V2_PATH)
    vllm = pd.read_parquet(VLLM_PATH)

    a_ent = [c for c in v2.columns if c.startswith("a_") and c.endswith("_ent")]

    df = pd.merge(v2[["idx"] + a_ent], vllm[["idx", "label"]], on="idx", how="inner")
    y = df["label"].astype(int).values
    X = df[a_ent].fillna(0.0).values

    total_heads = len(a_ent)
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)

    k_values = [5, 10, 20, 50, 100, total_heads]
    results = []

    for k in k_values:
        aucs = compute_topk_auroc(X, y, cv, k)
        mean_auc = aucs.mean()
        std_auc = aucs.std()

        label = f"{k} Heads" if k < total_heads else f"All ({k})"
        results.append({
            "Head_Count": label,
            "AUROC": round(mean_auc, 3),
            "STD": round(std_auc, 3)
        })

    if SAVE_CSV:
        pd.DataFrame(results).to_csv(SAVE_CSV, index=False)

if __name__ == "__main__":
    main()
